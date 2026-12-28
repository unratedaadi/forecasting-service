"""Real-data ingestion for the M5 Forecasting dataset (Walmart retail sales).

This module downloads the original M5 files from a pinned Hugging Face mirror
of the Kaggle M5 Forecasting Accuracy competition, selects a deterministic,
representative subset of item×store series, and writes it in the pipeline's
CSV schema:

    date, store_id, store_name, region, product_id, product_name, category,
    units_sold, price, promo, is_holiday

Selection rules (reproducible, no randomness):
  * stores: CA_1, TX_1, WI_1 (one Walmart store per state);
  * items: stratified by department — top sellers within each department
    among items sold in all selected stores with at least
    ``min_nonzero_days`` positive-sales days in every selected store
    (threshold is relaxed stepwise only if a department has too few items);
  * the full daily history supplied by the source sales file is kept for
    every selected series.

Notes on fields M5 does not provide:
  * ``promo`` is 0 everywhere (M5 has no promotion flag — nothing is invented);
  * there are no human-readable product names, so ``product_name`` is the
    M5 ``item_id`` (e.g. ``FOODS_3_090``) and ``category`` is ``cat_id``;
  * ``is_holiday`` is derived from the M5 calendar ``event_name_*`` columns
    (holidays and special events), and a sibling ``*.holidays.csv`` file with
    the full calendar (including dates after the sales end) is written for
    the feature builder / future forecasting.

Raw M5 files (~325 MB total) are cached outside the repository by default so
they are never committed; only the transformed subset is written to
``data/raw/retail_sales.csv``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RAW_CSV

HF_MIRROR = "https://huggingface.co/datasets/denephew/M5_Forecasting/resolve"
M5_REVISION = "727e8b594ced7825091038cb47823bd3dccdd806"
M5_FILES = {
    "calendar": "calendar.csv",
    "sales": "sales_train_evaluation.csv",
    "prices": "sell_prices.csv",
}
SOURCE_NAME = "M5 Forecasting - Accuracy (Walmart retail sales)"
SOURCE_URL = "https://www.kaggle.com/competitions/m5-forecasting-accuracy/data"
MIRROR_URL = f"https://huggingface.co/datasets/denephew/M5_Forecasting/tree/{M5_REVISION}"

DEFAULT_STORES = ("CA_1", "TX_1", "WI_1")
# 30 items total, stratified across all seven M5 departments.
DEFAULT_DEPT_QUOTAS = {
    "FOODS_1": 4,
    "FOODS_2": 4,
    "FOODS_3": 5,
    "HOBBIES_1": 5,
    "HOBBIES_2": 3,
    "HOUSEHOLD_1": 5,
    "HOUSEHOLD_2": 4,
}
PIPELINE_COLUMNS = ["date", "store_id", "store_name", "region", "product_id",
                    "product_name", "category", "units_sold", "price", "promo",
                    "is_holiday"]


# --------------------------------------------------------------------------- #
# Download / hashing helpers
# --------------------------------------------------------------------------- #
def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _download_file(url: str, dest: Path, force: bool = False) -> Path:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} -> {dest}")
    with requests.get(url, stream=True, timeout=(30, 600)) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length") or 0)
        written = 0
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
                    written += len(chunk)
                    if total and written % (25 << 20) < (1 << 20):
                        print(f"  {written / total:.0%} ({written / 1e6:.0f} MB)")
    tmp.replace(dest)
    return dest


def ensure_m5_files(cache_dir: str | Path, force_download: bool = False) -> dict[str, Path]:
    """Download (or reuse cached) original M5 files; return their paths."""
    cache_dir = Path(cache_dir)
    paths = {}
    for key, filename in M5_FILES.items():
        url = f"{HF_MIRROR}/{M5_REVISION}/{filename}"
        paths[key] = _download_file(url, cache_dir / filename, force=force_download)
    return paths


def default_cache_dir() -> Path:
    return Path(tempfile.gettempdir()) / "retail-demand-m5-cache"


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def _item_statistics(sales_path: Path, stores: Iterable[str]) -> pd.DataFrame:
    """Per-item sales totals across the selected stores (streaming, chunked)."""
    stores = set(stores)
    combo: dict[tuple[str, str], dict] = {}
    for chunk in pd.read_csv(sales_path, chunksize=1000):
        day_cols = [c for c in chunk.columns if re.fullmatch(r"d_\d+", c)]
        sel = chunk[chunk["store_id"].isin(stores)]
        if sel.empty:
            continue
        values = sel[day_cols].to_numpy()
        totals = values.sum(axis=1)
        nonzero = (values > 0).sum(axis=1)
        for (_, row), total, nz in zip(sel.iterrows(), totals, nonzero, strict=True):
            combo[(str(row["store_id"]), str(row["item_id"]))] = {
                "cat_id": str(row["cat_id"]),
                "dept_id": str(row["dept_id"]),
                "state_id": str(row["state_id"]),
                "total": int(total),
                "nonzero": int(nz),
            }

    items: dict[str, dict] = {}
    for (store, item), stats in combo.items():
        agg = items.setdefault(item, {
            "item_id": item, "cat_id": stats["cat_id"], "dept_id": stats["dept_id"],
            "state_id": stats["state_id"], "total_sales": 0, "stores_active": set(),
            "min_nonzero_days": 10**9,
        })
        agg["total_sales"] += stats["total"]
        agg["stores_active"].add(store)
        agg["min_nonzero_days"] = min(agg["min_nonzero_days"], stats["nonzero"])

    frame = pd.DataFrame(
        [{**values, "stores_active": len(values["stores_active"])}
         for values in items.values()])
    return frame


def select_items(sales_path: Path, stores: Iterable[str], dept_quotas: dict[str, int],
                 min_nonzero_days: int = 200) -> tuple[list[str], list[dict]]:
    """Pick the top-selling items per department under the activity filters."""
    stores = tuple(stores)
    stats = _item_statistics(sales_path, stores)
    thresholds = sorted({min_nonzero_days, 200, 150, 100, 50, 0}, reverse=True)
    thresholds = [t for t in thresholds if t <= min_nonzero_days] or [0]

    selected: list[str] = []
    records: list[dict] = []
    for dept, quota in dept_quotas.items():
        candidates = stats[(stats["dept_id"] == dept)
                           & (stats["stores_active"] == len(stores))].copy()
        chosen = pd.DataFrame()
        used_threshold = thresholds[-1]
        for threshold in thresholds:
            eligible = candidates[candidates["min_nonzero_days"] >= threshold].sort_values(
                ["total_sales", "item_id"], ascending=[False, True])
            if len(eligible) >= quota:
                chosen = eligible.head(quota)
                used_threshold = threshold
                break
        if chosen.empty:
            chosen = candidates.sort_values(
                ["total_sales", "item_id"], ascending=[False, True]).head(quota)
        for row in chosen.itertuples(index=False):
            selected.append(str(row.item_id))
            records.append({
                "item_id": str(row.item_id), "dept_id": dept,
                "cat_id": str(row.cat_id),
                "total_sales_selected_stores": int(row.total_sales),
                "min_nonzero_days": int(row.min_nonzero_days),
                "min_nonzero_threshold_used": int(used_threshold),
            })
    if not selected:
        raise ValueError("No M5 items matched the selection filters; check store ids.")
    return sorted(selected), records


# --------------------------------------------------------------------------- #
# Transformation
# --------------------------------------------------------------------------- #
def _load_calendar(calendar_path: Path) -> pd.DataFrame:
    cal = pd.read_csv(calendar_path, parse_dates=["date"])
    event_cols = [c for c in ("event_name_1", "event_name_2") if c in cal.columns]
    has_event = pd.Series(False, index=cal.index)
    for col in event_cols:
        has_event = has_event | cal[col].fillna("").astype(str).str.strip().ne("")
    cal["is_holiday"] = has_event.astype(int)
    return cal.sort_values("date").reset_index(drop=True)


def _holiday_calendar(cal: pd.DataFrame) -> pd.DataFrame:
    """Full-calendar holiday table (incl. dates after the sales end)."""
    event_dates = np.asarray(sorted(cal.loc[cal["is_holiday"] == 1, "date"]), dtype="datetime64[ns]")
    stamps = cal["date"].to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(event_dates, stamps)
    days_to = np.full(len(cal), 30.0)
    valid = idx < len(event_dates)
    days_to[valid] = (event_dates[idx[valid]] - stamps[valid]) / np.timedelta64(1, "D")
    out = cal[["date", "is_holiday"]].copy()
    out["days_to_holiday"] = np.clip(days_to, 0, 30).astype(int)
    out["date"] = out["date"].dt.date.astype(str)
    return out


def _selected_prices(prices_path: Path, stores: set[str], items: set[str]) -> dict[tuple, float]:
    frames = []
    for chunk in pd.read_csv(prices_path, chunksize=200_000):
        keep = chunk["store_id"].isin(stores) & chunk["item_id"].isin(items)
        if keep.any():
            frames.append(chunk.loc[keep].copy())
    if not frames:
        return {}
    prices = pd.concat(frames, ignore_index=True)
    return {(str(r.store_id), str(r.item_id), int(r.wm_yr_wk)): float(r.sell_price)
            for r in prices.itertuples(index=False)}


def transform_m5(
    sales_path: Path,
    calendar_path: Path,
    prices_path: Path,
    stores: Iterable[str] = DEFAULT_STORES,
    dept_quotas: dict[str, int] | None = None,
    min_nonzero_days: int = 200,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Transform original M5 files into the pipeline schema (in memory)."""
    stores = tuple(stores)
    dept_quotas = dict(dept_quotas or DEFAULT_DEPT_QUOTAS)
    cal = _load_calendar(calendar_path)
    selected_items, selection_records = select_items(
        sales_path, stores, dept_quotas, min_nonzero_days)
    selected_set = set(selected_items)
    price_map = _selected_prices(prices_path, set(stores), selected_set)

    cal_by_d = cal.set_index("d")
    records: list[dict] = []
    for chunk in pd.read_csv(sales_path, chunksize=1000):
        day_cols = [c for c in chunk.columns if re.fullmatch(r"d_\d+", c)]
        sel = chunk[chunk["store_id"].isin(stores) & chunk["item_id"].isin(selected_set)]
        for row in sel.itertuples(index=False):
            row_d = row._asdict()
            for day_col in day_cols:
                records.append({
                    "store_id_raw": str(row_d["store_id"]),
                    "state_id": str(row_d["state_id"]),
                    "item_id": str(row_d["item_id"]),
                    "cat_id": str(row_d["cat_id"]),
                    "d": day_col,
                    "units_sold": float(row_d[day_col]),
                })

    long_df = pd.DataFrame.from_records(records)
    long_df["date"] = long_df["d"].map(cal_by_d["date"])
    long_df["wm_yr_wk"] = long_df["d"].map(cal_by_d["wm_yr_wk"]).astype(int)
    long_df["is_holiday"] = long_df["d"].map(cal_by_d["is_holiday"]).astype(int)
    long_df["price"] = [price_map.get((s, i, w))
                        for s, i, w in zip(long_df["store_id_raw"], long_df["item_id"],
                                           long_df["wm_yr_wk"], strict=True)]

    store_map = {store: i + 1 for i, store in enumerate(stores)}
    item_map = {item: i + 1 for i, item in enumerate(sorted(selected_set))}
    long_df["store_id"] = long_df["store_id_raw"].map(store_map)
    long_df["store_name"] = long_df["store_id_raw"]
    long_df["region"] = long_df["state_id"]
    long_df["product_id"] = long_df["item_id"].map(item_map)
    long_df["product_name"] = long_df["item_id"]
    long_df["category"] = long_df["cat_id"].str.title()
    long_df["promo"] = 0  # M5 provides no promotion flag

    # Weekly sell prices: carry last known price within each series.
    long_df = long_df.sort_values(["store_id", "product_id", "date"])
    long_df["price"] = (long_df.groupby(["store_id", "product_id"])["price"]
                        .transform(lambda s: s.ffill().bfill()).fillna(0.0))

    out = long_df[PIPELINE_COLUMNS].sort_values(
        ["date", "store_id", "product_id"]).reset_index(drop=True)
    holidays = _holiday_calendar(cal)

    metadata = {
        "source_name": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "mirror_url": MIRROR_URL,
        "pinned_revision": M5_REVISION,
        "selected_stores": list(stores),
        "dept_quotas": dept_quotas,
        "min_nonzero_days": int(min_nonzero_days),
        "selected_items": selection_records,
        "row_count": len(out),
        "series_count": int(out.groupby(["store_id", "product_id"]).ngroups),
        "date_min": str(out["date"].min().date()),
        "date_max": str(out["date"].max().date()),
        "promo_note": "M5 has no promotion flag; promo=0 for all rows.",
        "product_name_note": "M5 item_id used as product_name (no display names in M5).",
    }
    return out, holidays, metadata


def transform_m5_to_pipeline_csv(
    output: str | Path = RAW_CSV,
    cache_dir: str | Path | None = None,
    stores: Iterable[str] = DEFAULT_STORES,
    dept_quotas: dict[str, int] | None = None,
    min_nonzero_days: int = 200,
    force_download: bool = False,
) -> dict:
    """Download/cache M5 and write the transformed pipeline CSV + sidecars."""
    output = Path(output)
    paths = ensure_m5_files(cache_dir or default_cache_dir(), force_download)
    df, holidays, metadata = transform_m5(
        paths["sales"], paths["calendar"], paths["prices"],
        stores=stores, dept_quotas=dept_quotas, min_nonzero_days=min_nonzero_days)

    output.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["date"] = out["date"].dt.date.astype(str)
    out.to_csv(output, index=False)

    holidays_path = output.with_name(f"{output.stem}.holidays{output.suffix or '.csv'}")
    holidays.to_csv(holidays_path, index=False)

    metadata["source_file_sha256"] = {k: _file_sha256(p) for k, p in paths.items()}
    metadata["output_file"] = str(output)
    metadata["holiday_file"] = str(holidays_path)
    metadata_path = output.with_name(f"{output.stem}.m5_metadata.json")
    with open(metadata_path, "w") as fh:
        json.dump(metadata, fh, indent=2)
    metadata["metadata_file"] = str(metadata_path)
    return metadata


def parse_quota_arg(text: str) -> dict[str, int]:
    quotas: dict[str, int] = {}
    for part in text.split(","):
        dept, _, count = part.partition(":")
        if dept.strip():
            quotas[dept.strip().upper()] = int(count)
    return quotas or dict(DEFAULT_DEPT_QUOTAS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download M5 and build the pipeline CSV.")
    parser.add_argument("--output", default=str(RAW_CSV))
    parser.add_argument("--cache-dir", default=None,
                        help="Where to cache the ~325 MB original M5 files "
                             "(default: system temp dir)")
    parser.add_argument("--stores", default=",".join(DEFAULT_STORES),
                        help="Comma-separated M5 store ids")
    parser.add_argument("--dept-quotas", default=None,
                        help="e.g. FOODS_1:4,FOODS_2:4,... (default: built-in quotas)")
    parser.add_argument("--min-nonzero-days", type=int, default=200)
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    metadata = transform_m5_to_pipeline_csv(
        output=args.output,
        cache_dir=args.cache_dir,
        stores=[s.strip() for s in args.stores.split(",") if s.strip()],
        dept_quotas=parse_quota_arg(args.dept_quotas) if args.dept_quotas else None,
        min_nonzero_days=args.min_nonzero_days,
        force_download=args.force_download,
    )
    summary = {k: metadata[k] for k in
               ("source_name", "row_count", "series_count", "date_min", "date_max",
                "selected_stores", "output_file", "holiday_file", "metadata_file")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
