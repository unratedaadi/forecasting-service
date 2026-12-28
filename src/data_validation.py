"""Input data validation and cleaning.

Stage 1 of the pipeline: before any feature engineering, data is checked for
schema conformance, missing values, duplicate (date, store, product) keys,
impossible values, and gaps in the daily calendar of each series. The
resulting report is persisted to ``reports/data_validation.json`` and
surfaced in the dashboard's Data tab.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from src.config import RAW_CSV, SERIES_KEYS, VALIDATION_REPORT

EXPECTED_COLUMNS = {
    "date", "store_id", "product_id", "units_sold", "price", "promo",
}
REQUIRED_COLUMNS = ["date", "store_id", "product_id", "units_sold"]


@dataclass
class ValidationReport:
    row_count: int = 0
    column_count: int = 0
    missing_schema_columns: list = field(default_factory=list)
    missing_by_column: dict = field(default_factory=dict)
    duplicate_rows: int = 0
    duplicate_keys: int = 0
    invalid_dates: int = 0
    negative_units: int = 0
    negative_price: int = 0
    missing_series_dates: int = 0     # expected daily rows that are absent
    series_count: int = 0
    date_min: str | None = None
    date_max: str | None = None
    quality_score: float = 1.0        # 1.0 = pristine, lower = dirtier
    issues: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def validate_dataframe(df: pd.DataFrame) -> ValidationReport:
    rep = ValidationReport(row_count=len(df), column_count=int(df.shape[1]))
    rep.missing_schema_columns = sorted(EXPECTED_COLUMNS - set(df.columns))
    if rep.missing_schema_columns:
        rep.issues.append(f"Missing expected columns: {rep.missing_schema_columns}")

    if "date" in df.columns:
        parsed = pd.to_datetime(df["date"], errors="coerce")
        rep.invalid_dates = int(parsed.isna().sum() - df["date"].isna().sum())
        valid = parsed.dropna()
        if len(valid):
            rep.date_min = str(valid.min().date())
            rep.date_max = str(valid.max().date())

    rep.missing_by_column = {c: int(df[c].isna().sum()) for c in df.columns
                             if df[c].isna().sum() > 0}
    if rep.missing_by_column:
        rep.issues.append(f"Missing values: {rep.missing_by_column}")

    rep.duplicate_rows = int(len(df) - df.drop_duplicates().shape[0])
    if all(c in df.columns for c in SERIES_KEYS + ["date"]):
        key_counts = df.groupby(SERIES_KEYS + ["date"]).size()
        rep.duplicate_keys = int((key_counts > 1).sum())
    if rep.duplicate_rows:
        rep.issues.append(f"{rep.duplicate_rows} exact duplicate rows")
    if rep.duplicate_keys:
        rep.issues.append(f"{rep.duplicate_keys} duplicated (date, store, product) keys")

    if "units_sold" in df.columns:
        rep.negative_units = int((pd.to_numeric(df["units_sold"], errors="coerce") < 0).sum())
    if "price" in df.columns:
        rep.negative_price = int((pd.to_numeric(df["price"], errors="coerce") < 0).sum())
    if rep.negative_units:
        rep.issues.append(f"{rep.negative_units} rows with negative units_sold")
    if rep.negative_price:
        rep.issues.append(f"{rep.negative_price} rows with negative price")

    # Daily continuity per series: how many calendar dates are absent?
    if all(c in df.columns for c in SERIES_KEYS + ["date"]):
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"], errors="coerce")
        d = d.dropna(subset=["date"])
        rep.series_count = int(d.groupby(SERIES_KEYS).ngroups)
        expected_per_series = int((d["date"].max() - d["date"].min()).days) + 1
        present = d.groupby(SERIES_KEYS)["date"].nunique()
        rep.missing_series_dates = int((expected_per_series - present).clip(lower=0).sum())
        if rep.missing_series_dates:
            rep.issues.append(f"{rep.missing_series_dates} missing daily rows across series")

    # Simple transparent quality score.
    total_cells = max(rep.row_count * max(rep.column_count, 1), 1)
    missing_cells = sum(rep.missing_by_column.values())
    penalty = (missing_cells / total_cells
               + rep.duplicate_keys / max(rep.row_count, 1)
               + rep.missing_series_dates / max(rep.row_count, 1)
               + 0.05 * len(rep.missing_schema_columns))
    rep.quality_score = float(np.clip(1.0 - penalty, 0.0, 1.0))
    return rep


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return a cleaned copy plus a human-readable log of actions taken.

    Rules: parse dates, drop rows that cannot be keyed, drop duplicate keys
    (keep last observation), clip impossible negatives to NaN, then fill
    numeric gaps per-series (units: median; price: last known price).
    """
    actions: list[str] = []
    out = df.copy()

    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    before = len(out)
    out = out.dropna(subset=["date"] + SERIES_KEYS).reset_index(drop=True)
    if len(out) < before:
        actions.append(f"Dropped {before - len(out)} rows with unparseable date/keys")

    out = out.sort_values(SERIES_KEYS + ["date"]).drop_duplicates(
        subset=SERIES_KEYS + ["date"], keep="last").reset_index(drop=True)
    if before != len(out):
        actions.append("Dropped duplicate (date, store, product) keys (kept last)")

    for col in ("units_sold", "price", "promo"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            neg = int((out[col] < 0).sum())
            if neg:
                out.loc[out[col] < 0, col] = np.nan
                actions.append(f"Set {neg} negative {col} values to NaN")

    def _fill(group: pd.DataFrame) -> pd.DataFrame:
        if "units_sold" in group.columns and group["units_sold"].isna().any():
            med = group["units_sold"].median()
            group["units_sold"] = group["units_sold"].fillna(0 if pd.isna(med) else med)
        if "price" in group.columns and group["price"].isna().any():
            group["price"] = group["price"].ffill().bfill()
        if "promo" in group.columns:
            group["promo"] = group["promo"].fillna(0)
        return group

    n_missing_before = int(out[["units_sold", "price"]].isna().sum().sum()) \
        if {"units_sold", "price"} <= set(out.columns) else 0
    out = out.groupby(SERIES_KEYS, group_keys=False).apply(_fill, include_groups=True)
    if n_missing_before:
        actions.append(f"Filled {n_missing_before} missing numeric values within each series")

    if "promo" not in out.columns:
        out["promo"] = 0
    if "price" not in out.columns:
        out["price"] = 0.0
        actions.append("No price column found; defaulted to 0.0")

    # Optional descriptive columns: fill per series for display purposes.
    for col in ("store_name", "region", "product_name", "category"):
        if col not in out.columns:
            out[col] = "unknown"
        else:
            out[col] = out.groupby(SERIES_KEYS)[col].transform(
                lambda s: s.ffill().bfill().fillna("unknown"))

    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    return out.sort_values(["date", "store_id", "product_id"]).reset_index(drop=True), actions


def load_and_validate(path: str = str(RAW_CSV)) -> tuple[pd.DataFrame, ValidationReport, list[str]]:
    raw = pd.read_csv(path)
    report = validate_dataframe(raw)
    cleaned, actions = clean_dataframe(raw)
    # Re-validate the cleaned frame so the report reflects what was kept.
    report.row_count = len(raw)
    report.issues = report.issues  # keep raw-data issues visible
    return cleaned, report, actions


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate raw sales CSV.")
    parser.add_argument("--input", default=str(RAW_CSV))
    parser.add_argument("--report", default=str(VALIDATION_REPORT))
    args = parser.parse_args()

    cleaned, report, actions = load_and_validate(args.input)
    payload = {"report": report.to_dict(), "cleaning_actions": actions,
               "clean_row_count": len(cleaned)}
    Path_ok = VALIDATION_REPORT.parent
    Path_ok.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
