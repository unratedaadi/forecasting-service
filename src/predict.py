"""Recursive multi-step forecasting and champion-model serving.

Forecasting further than one day requires feeding predictions back in as
lags/rolling inputs. ``recursive_forecast_batch`` does this for many series
at once (one batched model call per horizon step), guaranteeing training and
serving use identical feature logic via ``features.make_forecast_row``.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import CHAMPION_BUNDLE, SERIES_KEYS
from src.features import FEATURE_COLUMNS, make_forecast_row
from src.models import predict_batch


@dataclass
class SeriesMeta:
    store_id: int
    product_id: int
    store_name: str
    region: str
    product_name: str
    category: str
    static_codes: dict
    history: list = field(default_factory=list)   # sales tail, ends at last_date
    last_date: str = ""
    last_price: float = 0.0
    volatility_scale: float = 1.0

    @property
    def key(self) -> tuple:
        return (self.store_id, self.product_id)


def build_series_meta(features_df: pd.DataFrame, tail_days: int = 120) -> dict[tuple, SeriesMeta]:
    """Index every series with the tail needed to forecast recursively."""
    metas: dict[tuple, SeriesMeta] = {}
    raw_std: dict[tuple, float] = {}
    for (store_id, product_id), group in features_df.groupby(SERIES_KEYS, sort=True):
        g = group.sort_values("date")
        tail = g.tail(tail_days)
        hist = tail["units_sold"].to_numpy(dtype=float)
        roll7_std = float(np.std(hist[-7:], ddof=1)) if len(hist) >= 7 else 0.0
        raw_std[(int(store_id), int(product_id))] = roll7_std
        last = g.iloc[-1]
        metas[(int(store_id), int(product_id))] = SeriesMeta(
            store_id=int(store_id), product_id=int(product_id),
            store_name=str(last.get("store_name", "")),
            region=str(last.get("region", "")),
            product_name=str(last.get("product_name", "")),
            category=str(last.get("category", "")),
            static_codes={c: int(last[c]) for c in
                          ("store_code", "product_code", "region_code", "category_code")
                          if c in g.columns},
            history=hist.tolist(),
            last_date=str(pd.Timestamp(last["date"]).date()),
            last_price=float(last["price"]) if "price" in g.columns else 0.0,
        )
    median_std = float(np.median(list(raw_std.values()))) if raw_std else 1.0
    for key, meta in metas.items():
        ratio = raw_std[key] / median_std if median_std > 0 else 1.0
        meta.volatility_scale = float(np.clip(ratio, 0.6, 1.8))
    return metas


def _halfwidth(bundle: dict | None, step: int, scale: float) -> float:
    if not bundle or not bundle.get("interval_halfwidth_by_step"):
        return 0.0
    hw = bundle["interval_halfwidth_by_step"]
    if step < len(hw):
        base = float(hw[step])
    else:
        base = float(hw[-1]) * np.sqrt((step + 1) / len(hw))
    return base * scale


def _resolve_holidays(bundle: dict | None, override) -> tuple | None:
    """Holiday dates for forecast rows: explicit override first, then bundle."""
    source = override
    if source is None and bundle:
        source = bundle.get("holiday_dates") or None
    if source is None:
        return None
    return tuple(sorted({pd.Timestamp(h).date() for h in source}))


def recursive_forecast_batch(
    predict_fn,
    metas: list[SeriesMeta],
    horizon: int,
    bundle: dict | None = None,
    promo_dates_by_series: dict[tuple, set[date]] | None = None,
    holiday_dates_override=None,
) -> pd.DataFrame:
    """Forecast all given series `horizon` days ahead, recursively."""
    promo_dates_by_series = promo_dates_by_series or {}
    holidays = _resolve_holidays(bundle, holiday_dates_override)
    histories = {m.key: list(m.history) for m in metas}
    rows: list[dict] = []

    for step in range(horizon):
        feature_rows = []
        targets: dict[tuple, date] = {}
        for meta in metas:
            target = date.fromisoformat(meta.last_date) + timedelta(days=step + 1)
            targets[meta.key] = target
            promos = promo_dates_by_series.get(meta.key, set())
            feature_rows.append(make_forecast_row(
                np.asarray(histories[meta.key], dtype=float),
                target_date=target,
                static_codes=meta.static_codes,
                last_price=meta.last_price,
                promo=1 if target in promos else 0,
                holiday_dates_override=holidays,
            ))
        X = pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS)
        preds = np.clip(np.asarray(predict_fn(X), dtype=float), 0.0, None)

        for meta, pred in zip(metas, preds):
            histories[meta.key].append(float(pred))
            hw = _halfwidth(bundle, step, meta.volatility_scale)
            rows.append({
                "date": targets[meta.key],
                "store_id": meta.store_id, "product_id": meta.product_id,
                "store_name": meta.store_name, "region": meta.region,
                "product_name": meta.product_name, "category": meta.category,
                "step": step + 1,
                "prediction": round(float(pred), 2),
                "lower_bound": round(max(0.0, float(pred) - hw), 2),
                "upper_bound": round(float(pred) + hw, 2),
            })
    return pd.DataFrame(rows)


def load_bundle(path: str | Path = CHAMPION_BUNDLE) -> dict:
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"Champion bundle at {path} is malformed")
    return bundle


def make_predict_fn(bundle: dict):
    model_name, estimator = bundle["model_name"], bundle["model"]
    universes = bundle.get("categorical_universes")
    return lambda X: predict_batch(model_name, estimator, X, universes)


def metas_from_bundle(bundle: dict) -> dict[tuple, SeriesMeta]:
    out = {}
    for rec in bundle.get("series_meta", []):
        meta = SeriesMeta(**rec)
        out[meta.key] = meta
    return out


def forecast_series(bundle: dict, meta: SeriesMeta, horizon: int,
                    promo_dates: set[date] | None = None) -> pd.DataFrame:
    promos = {meta.key: promo_dates} if promo_dates else {}
    return recursive_forecast_batch(
        make_predict_fn(bundle), [meta], horizon, bundle=bundle,
        promo_dates_by_series=promos)


def forecast_all_series(bundle: dict, horizon: int) -> pd.DataFrame:
    metas = list(metas_from_bundle(bundle).values())
    if not metas:
        raise ValueError("Bundle contains no series metadata; retrain the model")
    return recursive_forecast_batch(make_predict_fn(bundle), metas, horizon, bundle=bundle)


def growth_summary(forecast_df: pd.DataFrame, features_df: pd.DataFrame) -> pd.DataFrame:
    """Expected demand growth: forecast total vs trailing actual total,
    over the same number of days, per series."""
    horizon = forecast_df["step"].max()
    hist = features_df.sort_values("date")
    recent = hist.groupby(SERIES_KEYS).tail(int(horizon))
    actual_totals = recent.groupby(SERIES_KEYS)["units_sold"].sum()
    fc_totals = forecast_df.groupby(SERIES_KEYS)["prediction"].sum()

    names = (hist.groupby(SERIES_KEYS)
             .agg(store_name=("store_name", "last"), region=("region", "last"),
                  product_name=("product_name", "last"), category=("category", "last"))
             .reset_index())
    out = names.set_index(SERIES_KEYS).join(
        actual_totals.rename("actual_last_period"), how="inner")
    out = out.join(fc_totals.rename("forecast_next_period"), how="left")
    out["growth_pct"] = ((out["forecast_next_period"] - out["actual_last_period"])
                         / out["actual_last_period"].replace(0, np.nan) * 100.0)
    out["avg_daily_forecast"] = out["forecast_next_period"] / horizon
    return out.reset_index().sort_values("growth_pct", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Forecast with the champion model.")
    parser.add_argument("--store-id", type=int, required=True)
    parser.add_argument("--product-id", type=int, required=True)
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--bundle", default=str(CHAMPION_BUNDLE))
    args = parser.parse_args()

    bundle = load_bundle(args.bundle)
    metas = metas_from_bundle(bundle)
    key = (args.store_id, args.product_id)
    if key not in metas:
        raise SystemExit(f"Unknown series store={args.store_id} product={args.product_id}")
    fc = forecast_series(bundle, metas[key], args.horizon)
    print(json.dumps({
        "store_id": args.store_id, "product_id": args.product_id,
        "forecast": [{"date": str(r.date), "prediction": r.prediction,
                      "lower_bound": r.lower_bound, "upper_bound": r.upper_bound}
                     for r in fc.itertuples()],
        "model_version": bundle.get("version"),
    }, indent=2))


if __name__ == "__main__":
    main()
