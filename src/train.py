"""Reproducible training pipeline.

raw CSV
  -> validation + cleaning
  -> daily panel + leakage-safe features (Parquet)
  -> time-based split: fit window | calibration window (intervals) | backtest
  -> recursive multi-step backtest of every candidate on the same origin
  -> champion = lowest WAPE; refit champion on *all* available data
  -> model registry (version, metrics, hyperparameters, dataset hash)
  -> latest forecasts (Parquet/CSV + SQLite) and monitoring snapshot

The backtest answers the key product question — *does the ML model actually
beat a seasonal-naive baseline?* — with all candidates evaluated under
identical recursive conditions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import storage
from src.config import (
    BACKTEST_HORIZON_DAYS,
    LATEST_FORECAST_CSV,
    MODELS_DIR,
    PROCESSED_PARQUET,
    RAW_CSV,
    REPORTS_DIR,
    SERIES_KEYS,
)
from src.data_validation import clean_dataframe, validate_dataframe
from src.features import FEATURE_COLUMNS, build_features, derive_holiday_dates
from src.metrics import evaluate
from src.models import (
    ALL_MODELS,
    categorical_universes,
    effective_params,
    fit_model,
    is_baseline,
    predict_batch,
)
from src.monitoring import build_snapshot, save_snapshot
from src.predict import build_series_meta, forecast_all_series, recursive_forecast_batch

DEFAULT_CANDIDATES = ["lightgbm", "hist_gradient_boosting", "random_forest",
                      "seasonal_naive", "moving_average", "last_value"]


def _dataset_version(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _read_registry(registry_path: Path) -> list[dict]:
    if registry_path.exists():
        try:
            with open(registry_path) as fh:
                data = json.load(fh)
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _next_version(base: str, registry: list[dict]) -> str:
    existing = {e.get("version") for e in registry}
    if base not in existing:
        return base
    i = 2
    while f"{base}-r{i}" in existing:
        i += 1
    return f"{base}-r{i}"


def _load_holiday_sidecar(data_path: Path) -> tuple:
    """Load ``<data>.holidays.csv`` next to the input CSV if present.

    The M5 adapter writes this sibling file with the full event calendar
    (including dates after the sales end) so future forecasts can flag
    upcoming holidays/events.
    """
    sidecar = data_path.with_name(f"{data_path.stem}.holidays{data_path.suffix or '.csv'}")
    if sidecar.exists():
        try:
            return derive_holiday_dates(pd.read_csv(sidecar))
        except Exception:  # noqa: BLE001 - a bad sidecar must not break training
            return ()
    return ()


def _attach_actuals(preds: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    preds = preds.copy()
    preds["date"] = pd.to_datetime(preds["date"])
    actuals = features[SERIES_KEYS + ["date", "units_sold"]].rename(
        columns={"units_sold": "actual"})
    return preds.merge(actuals, on=SERIES_KEYS + ["date"], how="left")


def run_training(
    data_path: str | Path = RAW_CSV,
    models_to_compare: list[str] | None = None,
    backtest_horizon: int = BACKTEST_HORIZON_DAYS,
    calibration_days: int = 28,
    forecast_horizon: int = 30,
    model_params: dict | None = None,
    processed_path: Path = PROCESSED_PARQUET,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    latest_forecast_path: Path = LATEST_FORECAST_CSV,
    db_path=storage.SQLITE_DB,
    register_mlflow: bool = False,
    write_db: bool = True,
) -> dict:
    data_path, processed_path = Path(data_path), Path(processed_path)
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    for p in (processed_path.parent, models_dir, reports_dir,
              Path(latest_forecast_path).parent):
        p.mkdir(parents=True, exist_ok=True)

    candidates = list(models_to_compare or DEFAULT_CANDIDATES)
    unknown = [c for c in candidates if c not in ALL_MODELS]
    if unknown:
        raise ValueError(f"Unknown candidate models: {unknown}. Known: {ALL_MODELS}")

    # ---- 1. Load, validate, clean -------------------------------------------
    raw = pd.read_csv(data_path)
    validation = validate_dataframe(raw)
    cleaned, cleaning_actions = clean_dataframe(raw)

    # ---- 2. Features ----------------------------------------------------------
    sidecar_holidays = _load_holiday_sidecar(data_path)
    derived_holidays = derive_holiday_dates(cleaned)
    holiday_override = sidecar_holidays or derived_holidays or None
    holiday_source = ("sidecar" if sidecar_holidays else
                      "is_holiday_column" if derived_holidays else "built_in_calendar")
    features, mappings = build_features(cleaned, holiday_dates_override=holiday_override)
    storage.save_features_parquet(features, processed_path)
    validation_payload = {"report": validation.to_dict(),
                          "cleaning_actions": cleaning_actions,
                          "clean_row_count": len(cleaned)}
    with open(reports_dir / "data_validation.json", "w") as fh:
        json.dump(validation_payload, fh, indent=2, default=str)

    trainable = features.dropna(subset=["sales_lag_28"]).copy()
    max_date = features["date"].max()
    test_start = max_date - pd.Timedelta(days=backtest_horizon - 1)
    cal_start = test_start - pd.Timedelta(days=calibration_days)
    train_pre = trainable[trainable["date"] < cal_start]
    calibration = trainable[(trainable["date"] >= cal_start) & (trainable["date"] < test_start)]
    if len(train_pre) == 0 or len(calibration) == 0:
        raise ValueError(
            "Dataset too short for the requested backtest/calibration windows "
            f"(need > {28 + calibration_days + backtest_horizon} days per series).")

    origin_features = features[features["date"] < test_start]
    origin_metas = list(build_series_meta(origin_features).values())
    cal_origin_metas = list(build_series_meta(
        features[features["date"] < cal_start]).values())
    cal_actuals = features[(features["date"] >= cal_start)
                           & (features["date"] < test_start)]
    test_actuals = features[features["date"] >= test_start]

    # ---- 3. Fit pre-origin models, calibrate intervals, recursive backtest --
    comparison_rows, all_backtest, interval_halfwidths = [], [], {}
    for name in candidates:
        params = (model_params or {}).get(name)
        universes_pre = categorical_universes(train_pre) if name == "lightgbm" else None
        estimator_pre = None if is_baseline(name) else fit_model(
            name, train_pre[FEATURE_COLUMNS], train_pre["units_sold"], params)

        def _predict(X, _name=name, _est=estimator_pre, _univ=universes_pre):
            return predict_batch(_name, _est, X, _univ)

        # Recursive calibration: forecast the calibration window from the
        # pre-calibration origin so residuals are genuinely multi-step, then
        # take per-step 80% absolute-residual quantiles as half-widths.
        cal_preds = recursive_forecast_batch(
            _predict, cal_origin_metas, calibration_days,
            holiday_dates_override=holiday_override)
        cal_preds = _attach_actuals(cal_preds, cal_actuals)
        cal_preds["abs_resid"] = (cal_preds["actual"] - cal_preds["prediction"]).abs()
        per_step = cal_preds.groupby("step")["abs_resid"].quantile(0.80)
        n_steps_needed = max(backtest_horizon, forecast_horizon)
        halfwidths = []
        last_hw = float(per_step.max()) if len(per_step) else 0.0
        for step in range(1, n_steps_needed + 1):
            if step in per_step.index:
                last_hw = float(per_step.loc[step])
                halfwidths.append(last_hw)
            else:  # extrapolate beyond the calibration window
                base_step = max(int(per_step.index.max()), 1) if len(per_step) else 1
                halfwidths.append(last_hw * float(np.sqrt(step / base_step)))
        halfwidths = list(np.maximum.accumulate(halfwidths))  # widths never shrink
        interval_halfwidths[name] = [float(h) for h in halfwidths]

        preds = recursive_forecast_batch(_predict, origin_metas, backtest_horizon,
                                         holiday_dates_override=holiday_override)
        preds["model"] = name
        hw = preds["step"].map(lambda s, _n=name: interval_halfwidths[_n][int(s) - 1])
        preds["lower_bound"] = (preds["prediction"] - hw).clip(lower=0)
        preds["upper_bound"] = preds["prediction"] + hw
        preds = _attach_actuals(preds, test_actuals)
        metrics = evaluate(preds["actual"], preds["prediction"],
                           preds["lower_bound"], preds["upper_bound"])
        comparison_rows.append({"model": name, "is_baseline": is_baseline(name),
                                **{k: (round(v, 6) if isinstance(v, float) else v)
                                   for k, v in metrics.items()}})
        all_backtest.append(preds)

    comparison = pd.DataFrame(comparison_rows).sort_values("wape").reset_index(drop=True)
    champion_name = str(comparison.iloc[0]["model"])
    champion_metrics = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                        for k, v in comparison.iloc[0].to_dict().items()
                        if k not in ("model", "is_baseline")}
    seasonal_wape = None
    if "seasonal_naive" in comparison["model"].values:
        seasonal_wape = float(comparison.loc[comparison["model"] == "seasonal_naive",
                                             "wape"].iloc[0])

    backtest_all = pd.concat(all_backtest, ignore_index=True)
    champion_backtest = backtest_all[backtest_all["model"] == champion_name].copy()

    # Error breakdowns for the champion (dashboard: "error by store/product").
    def _series_errors(df):
        g = df.groupby(SERIES_KEYS)
        out = g.apply(lambda x: pd.Series({
            "mae": float(np.mean(np.abs(x["actual"] - x["prediction"]))),
            "wape": float(np.sum(np.abs(x["actual"] - x["prediction"]))
                          / max(np.sum(x["actual"]), 1e-9)),
            "bias_pct": float(np.sum(x["prediction"] - x["actual"])
                              / max(np.sum(x["actual"]), 1e-9) * 100),
            "n": len(x),
        }), include_groups=False).reset_index()
        names = (df.groupby(SERIES_KEYS)
                 .agg(store_name=("store_name", "first"), region=("region", "first"),
                      product_name=("product_name", "first"), category=("category", "first"))
                 .reset_index())
        return out.merge(names, on=SERIES_KEYS, how="left")

    errors_by_series = _series_errors(champion_backtest)
    errors_by_store = (errors_by_series.groupby(["store_id", "store_name", "region"],
                                                as_index=False)
                       .agg(wape=("wape", "mean"), mae=("mae", "mean"),
                            bias_pct=("bias_pct", "mean"), n_series=("store_id", "size")))

    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)
    backtest_all = backtest_all.copy()
    backtest_all["date"] = pd.to_datetime(backtest_all["date"]).dt.date.astype(str)
    backtest_all.to_csv(reports_dir / "backtest_predictions.csv", index=False)
    errors_by_series.to_csv(reports_dir / "errors_by_series.csv", index=False)
    errors_by_store.to_csv(reports_dir / "errors_by_store.csv", index=False)

    # ---- 4. Refit champion on ALL data and register -------------------------
    registry = _read_registry(models_dir / "registry.json")
    base_version = f"{champion_name}-{pd.Timestamp(max_date).strftime('%Y%m%d')}"
    version = _next_version(base_version, registry)
    trained_at = datetime.now(UTC).isoformat()
    dataset_version = _dataset_version(data_path)
    hyperparams = effective_params(champion_name, (model_params or {}).get(champion_name)) \
        if not is_baseline(champion_name) else {}

    champion_est = None
    universes_all = None
    if not is_baseline(champion_name):
        champion_est = fit_model(champion_name, trainable[FEATURE_COLUMNS],
                                 trainable["units_sold"],
                                 (model_params or {}).get(champion_name))
        universes_all = categorical_universes(trainable) \
            if champion_name == "lightgbm" else None

    final_metas = build_series_meta(features)
    bundle = {
        "model": champion_est,
        "model_name": champion_name,
        "version": version,
        "feature_columns": FEATURE_COLUMNS,
        "mappings": mappings,
        "categorical_universes": universes_all,
        "interval_halfwidth_by_step": interval_halfwidths[champion_name],
        "interval_level": 0.80,
        "hyperparameters": hyperparams,
        "metrics": champion_metrics,
        "trained_at": trained_at,
        "data_through": str(pd.Timestamp(max_date).date()),
        "dataset_version": dataset_version,
        "training_rows": len(trainable),
        "holiday_dates": [d.isoformat() for d in (holiday_override or ())],
        "holiday_source": holiday_source,
        "series_meta": [vars(m) for m in final_metas.values()],
    }
    bundle_path = models_dir / f"{version}.pkl"
    joblib.dump(bundle, bundle_path)
    joblib.dump(bundle, models_dir / "champion.pkl")

    registry_entry = {
        "version": version, "model_name": champion_name,
        "trained_at": trained_at,
        "data_through": bundle["data_through"],
        "dataset_version": dataset_version,
        "training_rows": len(trainable),
        "features": FEATURE_COLUMNS,
        "hyperparameters": hyperparams,
        "backtest_horizon_days": backtest_horizon,
        "holiday_source": holiday_source,
        "holiday_dates_count": len(holiday_override or ()),
        "metrics": champion_metrics,
        "bundle_file": bundle_path.name,
    }
    registry.append(registry_entry)
    with open(models_dir / "registry.json", "w") as fh:
        json.dump(registry, fh, indent=2, default=str)
    with open(models_dir / "champion.json", "w") as fh:
        json.dump({"version": version, "model_name": champion_name,
                   "bundle_file": "champion.pkl", "metrics": champion_metrics,
                   "trained_at": trained_at}, fh, indent=2, default=str)

    if register_mlflow:
        _log_mlflow(bundle, champion_metrics, register_mlflow)

    # ---- 5. Latest forecasts --------------------------------------------------
    latest = forecast_all_series(bundle, forecast_horizon)
    latest_out = latest.copy()
    latest_out["date"] = pd.to_datetime(latest_out["date"]).dt.date.astype(str)
    latest_out.to_csv(latest_forecast_path, index=False)

    # ---- 6. Monitoring snapshot ----------------------------------------------
    recent = features[features["date"] > max_date - pd.Timedelta(days=28)]
    reference = features[features["date"] <= max_date - pd.Timedelta(days=28)]
    reference = reference[reference["date"] > max_date - pd.Timedelta(days=393)]
    snapshot = build_snapshot(reference, recent, {"wape": champion_metrics.get("wape")},
                              baseline_wape=seasonal_wape)
    save_snapshot(snapshot,
                  latest_path=reports_dir / "monitoring_latest.json",
                  history_path=reports_dir / "monitoring_history.csv")

    if write_db:
        storage.write_forecasts(latest, version, db_path)
        storage.write_monitoring_snapshot(snapshot, db_path)
        storage.write_metrics(
            [{"model_name": r["model"], "model_version": version, "metric": metric,
              "value": value}
             for r in comparison_rows
             for metric, value in r.items()
             if metric in ("mae", "rmse", "wape", "mape_pct", "bias_pct",
                           "interval_coverage") and isinstance(value, (int, float))],
            db_path)

    beats_baseline = bool(seasonal_wape is None
                          or champion_metrics.get("wape", np.inf) < seasonal_wape)
    return {
        "version": version,
        "champion": champion_name,
        "champion_metrics": champion_metrics,
        "seasonal_naive_wape": seasonal_wape,
        "beats_seasonal_naive": beats_baseline,
        "is_baseline_champion": bool(is_baseline(champion_name)),
        "comparison": comparison.to_dict(orient="records"),
        "dataset_version": dataset_version,
        "data_through": bundle["data_through"],
        "bundle_file": bundle_path.name,
        "holiday_source": holiday_source,
        "holiday_dates_count": len(holiday_override or ()),
        "validation": validation_payload,
        "monitoring": {"alerts": snapshot["alerts"],
                       "retraining_recommendation": snapshot["retraining_recommendation"]},
    }


def _log_mlflow(bundle: dict, metrics: dict, enabled: bool) -> None:
    """Optional MLflow tracking (installs via the `mlflow` extra)."""
    try:
        import mlflow
    except ImportError:
        print("[mlflow] requested but mlflow is not installed; skipping.")
        return
    with mlflow.start_run(run_name=bundle["version"]):
        mlflow.set_tag("dataset_version", bundle["dataset_version"])
        mlflow.set_tag("data_through", bundle["data_through"])
        for k, v in bundle["hyperparameters"].items():
            try:
                mlflow.log_param(k, v)
            except Exception:  # noqa: BLE001,S110 - optional tracking must never break training
                pass
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, float(v))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and register the forecasting champion.")
    parser.add_argument("--data", default=str(RAW_CSV))
    parser.add_argument("--models", default=None,
                        help="Comma-separated candidates, e.g. lightgbm,seasonal_naive")
    parser.add_argument("--quick", action="store_true",
                        help="Fewer candidates (LightGBM + baselines) for a fast smoke run")
    parser.add_argument("--forecast-horizon", type=int, default=30)
    parser.add_argument("--backtest-horizon", type=int, default=BACKTEST_HORIZON_DAYS)
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()

    if args.quick:
        models = ["lightgbm", "seasonal_naive", "moving_average", "last_value"]
    elif args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        models = None

    summary = run_training(data_path=args.data, models_to_compare=models,
                           forecast_horizon=args.forecast_horizon,
                           backtest_horizon=args.backtest_horizon,
                           register_mlflow=args.mlflow)
    print(f"Champion: {summary['champion']}  version={summary['version']}")
    print(f"Champion WAPE={summary['champion_metrics'].get('wape'):.4f}  "
          f"seasonal-naive WAPE={summary['seasonal_naive_wape']}")
    print(f"Beats seasonal naive: {summary['beats_seasonal_naive']}")
    print(pd.DataFrame(summary["comparison"]).to_string(index=False))


if __name__ == "__main__":
    main()
