"""Forecast evaluation metrics.

WAPE is the headline metric for retail demand: it is scale-free, weights
high-volume series appropriately, and (unlike MAPE) is not distorted by
zero-sales days. MAPE is reported only over days with actual_sales > 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _as_array(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def mae(actual, pred) -> float:
    actual, pred = _as_array(actual), _as_array(pred)
    return float(np.mean(np.abs(actual - pred))) if len(actual) else float("nan")


def rmse(actual, pred) -> float:
    actual, pred = _as_array(actual), _as_array(pred)
    return float(np.sqrt(np.mean((actual - pred) ** 2))) if len(actual) else float("nan")


def wape(actual, pred) -> float:
    actual, pred = _as_array(actual), _as_array(pred)
    denom = np.sum(np.abs(actual))
    return float(np.sum(np.abs(actual - pred)) / denom) if denom > 0 else float("nan")


def mape(actual, pred) -> float:
    """MAPE over actual > 0 only; returns NaN if no such rows."""
    actual, pred = _as_array(actual), _as_array(pred)
    mask = actual > 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((actual[mask] - pred[mask]) / actual[mask])) * 100.0)


def bias_pct(actual, pred) -> float:
    """Forecast bias: positive = systematic over-forecasting."""
    actual, pred = _as_array(actual), _as_array(pred)
    denom = np.sum(actual)
    return float(np.sum(pred - actual) / denom * 100.0) if denom != 0 else float("nan")


def interval_coverage(actual, lower, upper) -> float:
    actual = _as_array(actual)
    return float(np.mean((_as_array(lower) <= actual) & (actual <= _as_array(upper)))) \
        if len(actual) else float("nan")


def smape(actual, pred) -> float:
    actual, pred = _as_array(actual), _as_array(pred)
    denom = (np.abs(actual) + np.abs(pred)) / 2.0
    mask = denom > 0
    return float(np.mean(np.abs(actual[mask] - pred[mask]) / denom[mask]) * 100.0) \
        if mask.any() else float("nan")


def evaluate(actual, pred, lower=None, upper=None) -> dict:
    out = {
        "mae": mae(actual, pred),
        "rmse": rmse(actual, pred),
        "wape": wape(actual, pred),
        "mape_pct": mape(actual, pred),
        "smape_pct": smape(actual, pred),
        "bias_pct": bias_pct(actual, pred),
        "n": len(_as_array(actual)),
    }
    if lower is not None and upper is not None:
        out["interval_coverage"] = interval_coverage(actual, lower, upper)
        out["mean_interval_width"] = float(np.mean(_as_array(upper) - _as_array(lower)))
    return out


def score_forecast_frame(df: pd.DataFrame, actual_col="actual", pred_col="prediction",
                         lower_col=None, upper_col=None) -> dict:
    lower = df[lower_col] if lower_col and lower_col in df.columns else None
    upper = df[upper_col] if upper_col and upper_col in df.columns else None
    return evaluate(df[actual_col], df[pred_col], lower, upper)
