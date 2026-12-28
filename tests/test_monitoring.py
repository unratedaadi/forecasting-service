from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS
from src.monitoring import build_snapshot, drift_report, psi


def test_psi_identical_distributions_is_near_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 5000)
    assert psi(x, x.copy()) < 1e-6
    assert psi(x, rng.normal(0, 1, 5000)) < 0.05


def test_psi_detects_shift_and_binary_features():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 5000)
    assert psi(x, rng.normal(2, 1, 5000)) > 0.25
    # binary feature: promo rate 8% -> 60%
    e = (rng.random(5000) < 0.08).astype(float)
    a = (rng.random(5000) < 0.60).astype(float)
    assert psi(e, a) > 0.25
    assert psi(e, e.copy()) < 1e-6


def _feature_frame(n, level):
    rng = np.random.default_rng(1)
    data = {c: rng.normal(level, 1, n) for c in FEATURE_COLUMNS}
    data["promo"] = (rng.random(n) < 0.08).astype(float)
    data["is_weekend"] = (rng.random(n) < 0.28).astype(float)
    data["is_holiday"] = 0.0
    return pd.DataFrame(data)


def test_drift_report_statuses():
    ref = _feature_frame(2000, 0.0)
    cur = _feature_frame(2000, 0.0)
    cur["price"] = cur["price"] + 5
    report = {d["feature"]: d for d in drift_report(ref, cur)}
    assert report["price"]["status"] == "significant"
    assert report["roll7_mean"]["status"] == "stable"


def test_snapshot_triggers_retraining_on_bad_wape():
    ref = _feature_frame(1000, 0.0)
    cur = _feature_frame(1000, 0.0)
    snap = build_snapshot(ref, cur, {"wape": 0.45}, baseline_wape=0.35)
    assert snap["retraining_recommendation"]["recommended"] is True
    assert any(a["severity"] == "critical" for a in snap["alerts"])  # worse than baseline


def test_snapshot_healthy_when_within_thresholds():
    ref = _feature_frame(1000, 0.0)
    cur = _feature_frame(1000, 0.05)
    snap = build_snapshot(ref, cur, {"wape": 0.20}, baseline_wape=0.35)
    assert snap["retraining_recommendation"]["recommended"] is False
