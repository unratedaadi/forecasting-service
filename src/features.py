"""Feature engineering for daily demand forecasting.

Leakage contract: every lag/rolling feature describing day *t* uses only
information available before day *t* (``shift(1)`` before rolling). Calendar
and holiday features describe day *t* itself but are knowable in advance, so
they are legitimate at any forecast horizon. Price/promo are treated as
*planned* values: in training they are the observed price/promo of day *t*;
when forecasting the future we assume the last known price and no promotion
(unless the caller passes explicit promo dates via the API).

Holiday dates come from an explicit override when supplied (e.g. the M5
calendar events, stored in the model bundle), else from an ``is_holiday``
column in the input, else from the built-in calendar in ``src.config``.

The same feature logic is used in training and in recursive multi-step
forecasting (``make_forecast_row``), which is the single most important
correctness property of the system.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.config import SERIES_KEYS, holiday_dates

LAG_FEATURES = ["sales_lag_1", "sales_lag_7", "sales_lag_14", "sales_lag_28"]
ROLLING_FEATURES = ["roll7_mean", "roll30_mean", "roll7_std",
                    "lag1_minus_lag7", "roll7_vs_roll30"]
CALENDAR_FEATURES = ["dow", "dow_sin", "dow_cos", "is_weekend",
                     "month", "month_sin", "month_cos", "day_of_month",
                     "week_of_year", "is_holiday", "days_to_holiday"]
PRICE_FEATURES = ["price", "price_change_1d", "promo"]
STATIC_FEATURES = ["store_code", "product_code", "region_code", "category_code"]

FEATURE_COLUMNS = (LAG_FEATURES + ROLLING_FEATURES + CALENDAR_FEATURES
                   + PRICE_FEATURES + STATIC_FEATURES)
CATEGORICAL_FEATURES = list(STATIC_FEATURES)


def _holiday_array(start: pd.Timestamp, end: pd.Timestamp, holidays=None) -> np.ndarray:
    if holidays is not None:
        vals = sorted({pd.Timestamp(h).normalize() for h in holidays})
        return np.array(vals, dtype="datetime64[ns]")
    hol = np.array(sorted(holiday_dates(start.date(), (end + pd.Timedelta(days=370)).date())),
                   dtype="datetime64[ns]")
    return hol


def derive_holiday_dates(df: pd.DataFrame) -> tuple:
    """Holiday dates flagged in a dataframe's ``is_holiday`` column (if any)."""
    if df is None or "is_holiday" not in df.columns or "date" not in df.columns:
        return ()
    flagged = df.loc[pd.to_numeric(df["is_holiday"], errors="coerce") == 1, "date"]
    return tuple(sorted({pd.Timestamp(d).date() for d in flagged.dropna()}))


def calendar_features(dates: pd.Series, holidays=None) -> pd.DataFrame:
    """Calendar + holiday features for a series of timestamps.

    ``holidays`` optionally supplies the holiday/event dates (e.g. from the
    M5 calendar); when omitted, the built-in calendar in ``src.config`` is
    used.
    """
    dates = pd.to_datetime(dates)
    out = pd.DataFrame(index=dates.index)
    dow = dates.dt.dayofweek
    month = dates.dt.month
    out["dow"] = dow.astype(float)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    out["is_weekend"] = (dow >= 5).astype(float)
    out["month"] = month.astype(float)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    out["day_of_month"] = dates.dt.day.astype(float)
    out["week_of_year"] = dates.dt.isocalendar().week.astype(float)

    hol = _holiday_array(dates.min(), dates.max(), holidays)
    stamps = dates.to_numpy(dtype="datetime64[ns]")
    if len(hol) == 0:
        out["days_to_holiday"] = 30.0
        out["is_holiday"] = 0.0
        return out
    idx = np.searchsorted(hol, stamps)
    days_to = np.full(len(stamps), 999.0)
    valid = idx < len(hol)
    days_to[valid] = (hol[idx[valid]] - stamps[valid]) / np.timedelta64(1, "D")
    out["days_to_holiday"] = np.clip(days_to, 0, 30).astype(float)
    out["is_holiday"] = (days_to == 0).astype(float)
    return out


def ensure_daily_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex every series onto the full daily calendar.

    Missing calendar days (common in real extracts) become 0-sales rows with
    the last known price, so lag features line up with real elapsed days.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    full_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")

    pieces = []
    for keys, group in df.groupby(SERIES_KEYS, sort=True):
        g = group.set_index("date").reindex(full_dates)
        g["store_id"], g["product_id"] = keys
        for col in ("store_name", "region", "product_name", "category"):
            if col in g.columns:
                g[col] = g[col].ffill().bfill()
        g["units_sold"] = g["units_sold"].fillna(0.0)
        if "price" in g.columns:
            g["price"] = g["price"].ffill().bfill()
        if "promo" in g.columns:
            g["promo"] = g["promo"].fillna(0)
        g.index.name = "date"
        pieces.append(g.reset_index())

    out = pd.concat(pieces, ignore_index=True)
    return out.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)


def add_static_codes(df: pd.DataFrame, mappings: dict | None = None):
    """Encode store/product/region/category as integer codes.

    Returns (df, mappings). Pass existing mappings at prediction time so
    codes stay consistent with training.
    """
    out = df.copy()
    mappings = mappings or {}
    specs = [("store_code", "store_id"), ("product_code", "product_id"),
             ("region_code", "region"), ("category_code", "category")]
    for code_col, src_col in specs:
        if src_col not in out.columns:
            out[code_col] = 0
            mappings.setdefault(code_col, {})
            continue
        if code_col not in mappings or not mappings[code_col]:
            values = sorted(out[src_col].dropna().unique().tolist(), key=lambda v: str(v))
            mappings[code_col] = {v: i for i, v in enumerate(values)}
        mapping = mappings[code_col]
        out[code_col] = out[src_col].map(mapping).fillna(-1).astype(int)
    return out, mappings


def build_features(df: pd.DataFrame, mappings: dict | None = None,
                   holiday_dates_override=None):
    """Build the training/forecasting feature matrix from a cleaned daily panel.

    Returns (features_df, mappings). Rows in the first 28 days of each series
    have NaN lag_28 and are dropped from *training* by the caller; they are
    kept here so the panel stays complete.

    Holiday dates are taken from ``holiday_dates_override`` if given, else
    from an ``is_holiday`` column in the input (e.g. M5 calendar events),
    else from the built-in calendar in ``src.config``.
    """
    provided_holidays = (
        tuple(sorted({pd.Timestamp(h).date() for h in holiday_dates_override}))
        if holiday_dates_override is not None else derive_holiday_dates(df))
    out = ensure_daily_panel(df)
    out, mappings = add_static_codes(out, mappings)

    grouped = out.groupby(SERIES_KEYS, sort=False)["units_sold"]
    out["sales_lag_1"] = grouped.shift(1)
    out["sales_lag_7"] = grouped.shift(7)
    out["sales_lag_14"] = grouped.shift(14)
    out["sales_lag_28"] = grouped.shift(28)

    shifted = grouped.shift(1)
    # Rolling on already-shifted values == rolling window ending yesterday.
    tmp = out.copy()
    tmp["_shifted"] = shifted
    roll_group = tmp.groupby(SERIES_KEYS, sort=False)["_shifted"]
    out["roll7_mean"] = roll_group.transform(lambda s: s.rolling(7, min_periods=1).mean())
    out["roll30_mean"] = roll_group.transform(lambda s: s.rolling(30, min_periods=1).mean())
    out["roll7_std"] = roll_group.transform(lambda s: s.rolling(7, min_periods=2).std())
    out["roll7_std"] = out["roll7_std"].fillna(0.0)

    out["lag1_minus_lag7"] = out["sales_lag_1"] - out["sales_lag_7"]
    out["roll7_vs_roll30"] = out["roll7_mean"] / out["roll30_mean"].replace(0, np.nan)
    out["roll7_vs_roll30"] = out["roll7_vs_roll30"].fillna(1.0)

    out = out.drop(columns=[c for c in CALENDAR_FEATURES if c in out.columns])
    cal = calendar_features(out["date"],
                            holidays=provided_holidays or None).reset_index(drop=True)
    out = pd.concat([out.reset_index(drop=True), cal], axis=1)

    price_group = out.groupby(SERIES_KEYS, sort=False)["price"]
    out["price_change_1d"] = price_group.pct_change().fillna(0.0).clip(-0.9, 5.0)

    out["units_sold"] = out["units_sold"].astype(float)
    return out, mappings


def make_forecast_row(
    history: np.ndarray,
    target_date: date,
    static_codes: dict,
    last_price: float,
    promo: int = 0,
    price: float | None = None,
    holiday_dates_override=None,
) -> dict:
    """Build one feature row for `target_date` from a series' sales history.

    `history` must end the day before `target_date` and contain actuals
    followed by already-forecast values during recursion. This mirrors
    ``build_features`` exactly.
    """
    hist = np.asarray(history, dtype=float)
    if len(hist) < 28:
        raise ValueError("Need at least 28 days of history to build lag features")

    roll7 = hist[-7:]
    roll30 = hist[-30:]
    if price is None:
        price = float(last_price) * (0.80 if promo else 1.0)
    price_change = (price - hist_price(last_price)) / last_price if last_price else 0.0

    cal = _calendar_for_date(target_date, holiday_dates_override)
    row = {
        "sales_lag_1": float(hist[-1]),
        "sales_lag_7": float(hist[-7]),
        "sales_lag_14": float(hist[-14]),
        "sales_lag_28": float(hist[-28]),
        "roll7_mean": float(np.mean(roll7)),
        "roll30_mean": float(np.mean(roll30)),
        "roll7_std": float(np.std(roll7, ddof=1)) if len(roll7) > 1 else 0.0,
        "lag1_minus_lag7": float(hist[-1] - hist[-7]),
        "roll7_vs_roll30": float(np.mean(roll7) / np.mean(roll30)) if np.mean(roll30) else 1.0,
        "price": float(price),
        "price_change_1d": float(np.clip(price_change, -0.9, 5.0)),
        "promo": int(promo),
    }
    for col in CALENDAR_FEATURES:
        row[col] = float(cal[col])
    for col in STATIC_FEATURES:
        row[col] = int(static_codes.get(col, -1))
    return row


def hist_price(last_price: float) -> float:
    return float(last_price)


_CALENDAR_CACHE: dict[tuple, dict] = {}


def _normalize_holidays(holidays) -> tuple | None:
    if holidays is None:
        return None
    return tuple(sorted({pd.Timestamp(h).date() for h in holidays}))


def _calendar_for_date(target: date, holidays=None) -> dict:
    """Cached calendar features for one date (recursion revisits dates a lot)."""
    hol_key = _normalize_holidays(holidays)
    key = (target, hol_key)
    if key not in _CALENDAR_CACHE:
        cal = calendar_features(pd.Series([pd.Timestamp(target)]), holidays=hol_key)
        _CALENDAR_CACHE[key] = {c: float(cal[c].iloc[0]) for c in CALENDAR_FEATURES}
    return _CALENDAR_CACHE[key]


def days_ahead(start: date, horizon: int) -> list[date]:
    return [start + timedelta(days=i) for i in range(horizon)]
