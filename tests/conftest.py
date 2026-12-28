"""Shared fixtures: a small synthetic dataset and a quickly-trained model.

The fixture trains the real pipeline (LightGBM reduced to 40 trees +
seasonal-naive + moving-average baselines) on 3 stores x 4 products x 180
days, writing every artifact into a temp directory.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from src.data_generation import PRODUCTS, STORES, generate_synthetic_dataframe


@pytest.fixture(scope="module")
def tiny_raw_path(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("tiny")
    df = generate_synthetic_dataframe(
        start=date(2025, 1, 1), end=date(2025, 6, 29),  # 180 days
        stores=STORES[:3], products=PRODUCTS[:4], seed=7)
    path = tmp / "retail_sales.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def trained(tmp_path_factory, tiny_raw_path):
    """Run the full training pipeline on the tiny dataset; return paths+summary."""
    from src.train import run_training

    tmp = tmp_path_factory.mktemp("trained")
    paths = {
        "processed": tmp / "features.parquet",
        "models_dir": tmp / "models",
        "reports_dir": tmp / "reports",
        "latest_forecast": tmp / "latest_forecast.csv",
        "db": tmp / "forecasting.db",
    }
    summary = run_training(
        data_path=tiny_raw_path,
        models_to_compare=["lightgbm", "seasonal_naive", "moving_average"],
        model_params={"lightgbm": {"n_estimators": 40}},
        backtest_horizon=14,
        calibration_days=14,
        forecast_horizon=7,
        processed_path=paths["processed"],
        models_dir=paths["models_dir"],
        reports_dir=paths["reports_dir"],
        latest_forecast_path=paths["latest_forecast"],
        db_path=paths["db"],
    )
    return {"summary": summary, "paths": paths, "data_path": tiny_raw_path}


@pytest.fixture(scope="module")
def client(trained):
    from fastapi.testclient import TestClient

    from api.main import create_app

    paths = trained["paths"]
    app = create_app(
        bundle_path=paths["models_dir"] / "champion.pkl",
        processed_path=paths["processed"],
        reports_dir=paths["reports_dir"],
        models_dir=paths["models_dir"],
        data_path=trained["data_path"],
        latest_forecast_path=paths["latest_forecast"],
    )
    with TestClient(app) as c:
        yield c
