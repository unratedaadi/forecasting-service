"""One-command end-to-end pipeline:

    python scripts/run_pipeline.py                  # real M5 data + train all candidates
    python scripts/run_pipeline.py --quick          # real M5 + LightGBM/baselines only
    python scripts/run_pipeline.py --dataset synthetic   # synthetic demo data instead
    python scripts/run_pipeline.py --data my.csv --skip-generate --quick
                                                      # train on your own extract

Stages: dataset (M5 download/transform by default) -> validation ->
features (Parquet) -> time-based backtest comparison -> champion refit +
registry -> latest forecasts -> monitoring snapshot.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RAW_CSV
from src.data_generation import generate_synthetic_dataframe
from src.m5_data import transform_m5_to_pipeline_csv
from src.train import run_training

QUICK_MODELS = ["lightgbm", "seasonal_naive", "moving_average", "last_value"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the forecasting pipeline end-to-end.")
    parser.add_argument("--data", default=str(RAW_CSV),
                        help="Pipeline CSV output/input path (default: data/raw/retail_sales.csv)")
    parser.add_argument("--dataset", choices=["m5", "synthetic"], default="m5",
                        help="m5 = real M5 Walmart sales (default); synthetic = generated demo data")
    parser.add_argument("--skip-generate", action="store_true",
                        help="Use --data exactly as-is (bring-your-own-CSV mode)")
    parser.add_argument("--messy", action="store_true",
                        help="Inject duplicates/nulls into synthetic data to exercise validation")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--models", default=None, help="Comma-separated candidate models")
    parser.add_argument("--seed", type=int, default=42, help="Synthetic-data seed (--dataset synthetic)")
    parser.add_argument("--m5-cache-dir", default=None,
                        help="Cache dir for original M5 files (~325 MB; default: temp dir)")
    parser.add_argument("--m5-stores", default="CA_1,TX_1,WI_1",
                        help="Comma-separated M5 store ids for the transformed subset")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()

    data_path = Path(args.data)
    dataset_label = "existing CSV"
    if args.skip_generate:
        print(f"[skip] Using existing data at {data_path}")
    elif args.dataset == "m5":
        print("[1/3] Downloading/transforming real M5 Walmart sales data ...")
        metadata = transform_m5_to_pipeline_csv(
            output=data_path,
            cache_dir=args.m5_cache_dir,
            stores=[s.strip() for s in args.m5_stores.split(",") if s.strip()],
        )
        dataset_label = "M5 (real Walmart retail sales)"
        print(f"      {metadata['row_count']:,} rows · {metadata['series_count']} series · "
              f"{metadata['date_min']}..{metadata['date_max']} -> {data_path}")
    else:
        print("[1/3] Generating synthetic retail sales data ...")
        df = generate_synthetic_dataframe(seed=args.seed, messy=args.messy)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data_path, index=False)
        dataset_label = "synthetic demo data"
        print(f"      {len(df):,} rows -> {data_path}")

    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    elif args.quick:
        models = QUICK_MODELS
    else:
        models = None  # all candidates

    print("[2/3] Validating, engineering features, backtesting candidates, training champion ...")
    summary = run_training(data_path=data_path, models_to_compare=models,
                           register_mlflow=args.mlflow)

    print("[3/3] Monitoring snapshot built. Summary:")
    print(json.dumps({
        "dataset": dataset_label,
        "champion": summary["champion"],
        "version": summary["version"],
        "champion_wape": summary["champion_metrics"].get("wape"),
        "seasonal_naive_wape": summary["seasonal_naive_wape"],
        "beats_seasonal_naive": summary["beats_seasonal_naive"],
        "dataset_version": summary["dataset_version"],
        "data_through": summary["data_through"],
        "monitoring": summary["monitoring"],
    }, indent=2, default=str))
    print("\nNext: uvicorn api.main:app --port 8000   |   streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
