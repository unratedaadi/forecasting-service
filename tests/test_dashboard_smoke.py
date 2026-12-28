"""Dashboard smoke test: executes the Streamlit script headlessly.

Skipped when pipeline artifacts are absent (fresh clone before training),
so `pytest` stays green on an untrained checkout.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.config import CHAMPION_BUNDLE, PROCESSED_PARQUET

ARTIFACTS_READY = CHAMPION_BUNDLE.exists() and PROCESSED_PARQUET.exists()


@pytest.mark.skipif(not ARTIFACTS_READY,
                    reason="pipeline artifacts not generated yet (run scripts/run_pipeline.py)")
def test_dashboard_executes_without_exceptions():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=180)
    at.run(timeout=180)
    assert not at.exception, [str(e.value) for e in at.exception]
    assert any("Demand Forecasting" in t.value for t in at.title)
