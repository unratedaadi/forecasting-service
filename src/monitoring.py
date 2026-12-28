"""Production monitoring: drift, data quality, accuracy decay, API health.

The monitor compares a *reference* window (the training-period feature
distributions) with a *recent* window using Population Stability Index (PSI),
checks for missing features, and turns forecast accuracy (WAPE on the latest
backtest / recently-arrived actuals) into alert + retraining decisions.
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from src.config import (
    LATENCY_P95_THRESHOLD_MS,
    MODEL_COMPARISON_CSV,
    MONITORING_HISTORY_CSV,
    MONITORING_LATEST_JSON,
    PROCESSED_PARQUET,
    PSI_MODERATE_THRESHOLD,
    PSI_SIGNIFICANT_THRESHOLD,
    WAPE_RETRAIN_THRESHOLD,
)
from src.features import FEATURE_COLUMNS

DRIFT_FEATURES = ["sales_lag_7", "roll7_mean", "roll30_mean", "price", "promo",
                  "is_weekend", "is_holiday"]


def psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Population Stability Index between two 1-D samples."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    # Discrete / binary features (promo, is_holiday, ...): PSI over the
    # empirical value proportions instead of quantile buckets.
    discrete_values = np.unique(np.concatenate([expected, actual]))
    if len(discrete_values) <= 10:
        def _cat_props(x):
            counts = np.array([(x == v).sum() for v in discrete_values], dtype=float)
            return np.clip(counts / max(counts.sum(), 1), 1e-4, None)
        e_perc, a_perc = _cat_props(expected), _cat_props(actual)
        return float(np.sum((a_perc - e_perc) * np.log(a_perc / e_perc)))

    quantiles = np.linspace(0, 100, buckets + 1)
    breakpoints = np.percentile(expected, quantiles)
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 3:
        return float(abs(expected.mean() - actual.mean())
                     / (expected.std() + 1e-9))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf

    def _props(x):
        counts, _ = np.histogram(x, bins=breakpoints)
        props = counts / max(counts.sum(), 1)
        return np.clip(props, 1e-4, None)

    e_perc, a_perc = _props(expected), _props(actual)
    return float(np.sum((a_perc - e_perc) * np.log(a_perc / e_perc)))


def drift_status(value: float) -> str:
    if np.isnan(value):
        return "unknown"
    if value > PSI_SIGNIFICANT_THRESHOLD:
        return "significant"
    if value > PSI_MODERATE_THRESHOLD:
        return "moderate"
    return "stable"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame,
                 columns: list[str] = DRIFT_FEATURES) -> list[dict]:
    out = []
    for col in columns:
        if col not in reference.columns or col not in current.columns:
            continue
        value = psi(reference[col], current[col])
        out.append({"feature": col, "psi": round(value, 4) if not np.isnan(value) else None,
                    "status": drift_status(value),
                    "reference_mean": round(float(reference[col].mean()), 3),
                    "current_mean": round(float(current[col].mean()), 3)})
    return out


def missing_feature_report(df: pd.DataFrame,
                           columns: list[str] = FEATURE_COLUMNS) -> dict:
    return {c: int(df[c].isna().sum()) for c in columns
            if c in df.columns and df[c].isna().sum() > 0}


def build_snapshot(
    reference_features: pd.DataFrame,
    recent_features: pd.DataFrame,
    backtest_metrics: dict | None,
    baseline_wape: float | None = None,
    api_stats: dict | None = None,
    wape_threshold: float = WAPE_RETRAIN_THRESHOLD,
) -> dict:
    drift = drift_report(reference_features, recent_features)
    missing = missing_feature_report(recent_features)
    alerts: list[dict] = []
    reasons: list[str] = []

    wape_val = (backtest_metrics or {}).get("wape")
    if wape_val is not None:
        if wape_val > wape_threshold:
            alerts.append({"severity": "high",
                           "message": f"Recent WAPE {wape_val:.1%} exceeds retraining "
                                      f"threshold {wape_threshold:.0%}"})
            reasons.append(f"WAPE {wape_val:.3f} > threshold {wape_threshold}")
        if baseline_wape is not None and not np.isnan(baseline_wape) \
                and wape_val > baseline_wape * 1.05:
            alerts.append({"severity": "critical",
                           "message": f"Champion WAPE {wape_val:.1%} is worse than the "
                                      f"seasonal-naive baseline {baseline_wape:.1%}"})
            reasons.append("Champion underperforms seasonal-naive baseline")

    for d in drift:
        if d["status"] == "significant":
            alerts.append({"severity": "high",
                           "message": f"Significant input drift in '{d['feature']}' (PSI={d['psi']})"})
            reasons.append(f"PSI drift in {d['feature']}: {d['psi']}")

    if missing:
        alerts.append({"severity": "medium",
                       "message": f"Missing values in recent features: {missing}"})

    if api_stats:
        p95 = api_stats.get("latency_p95_ms")
        if p95 is not None and p95 > LATENCY_P95_THRESHOLD_MS:
            alerts.append({"severity": "medium",
                           "message": f"API p95 latency {p95:.0f}ms exceeds "
                                      f"{LATENCY_P95_THRESHOLD_MS:.0f}ms budget"})
        err = api_stats.get("error_rate")
        if err is not None and err > 0.05:
            alerts.append({"severity": "high",
                           "message": f"API error rate {err:.1%} exceeds 5%"})

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "wape": wape_val,
        "baseline_wape": baseline_wape,
        "wape_threshold": wape_threshold,
        "drift": drift,
        "missing_features": missing,
        "alerts": alerts,
        "api_stats": api_stats or {},
        "retraining_recommendation": {
            "recommended": bool(reasons),
            "reasons": reasons,
        },
    }


def save_snapshot(snapshot: dict, latest_path=MONITORING_LATEST_JSON,
                  history_path=MONITORING_HISTORY_CSV) -> None:
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(latest_path, "w") as fh:
        json.dump(snapshot, fh, indent=2, default=str)
    max_psi = max([d["psi"] for d in snapshot.get("drift", []) if d["psi"] is not None],
                  default=np.nan)
    row = pd.DataFrame([{
        "generated_at": snapshot["generated_at"],
        "wape": snapshot.get("wape"),
        "baseline_wape": snapshot.get("baseline_wape"),
        "max_psi": max_psi,
        "n_alerts": len(snapshot.get("alerts", [])),
        "retrain_recommended": bool(snapshot.get("retraining_recommendation", {})
                                    .get("recommended")),
    }])
    row.to_csv(history_path, mode="a", header=not history_path.exists(), index=False)


def build_snapshot_from_artifacts(processed_path=PROCESSED_PARQUET,
                                  comparison_path=MODEL_COMPARISON_CSV,
                                  reference_days: int = 365,
                                  recent_days: int = 28) -> dict:
    """Rebuild a monitoring snapshot from the persisted pipeline artifacts."""
    features = pd.read_parquet(processed_path)
    features["date"] = pd.to_datetime(features["date"])
    max_date = features["date"].max()
    recent = features[features["date"] > max_date - pd.Timedelta(days=recent_days)]
    reference = features[features["date"] <= max_date - pd.Timedelta(days=recent_days)]
    if reference_days:
        reference = reference[reference["date"] > max_date - pd.Timedelta(days=reference_days)]

    champion_metrics, baseline_wape = None, None
    if Path_exists(comparison_path):
        comp = pd.read_csv(comparison_path)
        champ = comp.sort_values("wape").iloc[0]
        champion_metrics = {"wape": float(champ["wape"])}
        if "seasonal_naive" in comp["model"].values:
            baseline_wape = float(comp.loc[comp["model"] == "seasonal_naive", "wape"].iloc[0])
    return build_snapshot(reference, recent, champion_metrics,
                          baseline_wape=baseline_wape)


def Path_exists(path) -> bool:
    from pathlib import Path
    return Path(path).exists()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a monitoring snapshot from artifacts.")
    parser.add_argument("--processed", default=str(PROCESSED_PARQUET))
    args = parser.parse_args()
    snap = build_snapshot_from_artifacts(args.processed)
    save_snapshot(snap)
    print(json.dumps({"wape": snap["wape"], "baseline_wape": snap["baseline_wape"],
                      "alerts": snap["alerts"],
                      "retraining_recommendation": snap["retraining_recommendation"]},
                     indent=2))


if __name__ == "__main__":
    main()
