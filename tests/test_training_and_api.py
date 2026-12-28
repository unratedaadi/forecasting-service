"""End-to-end: training pipeline artifacts + FastAPI contract."""
from __future__ import annotations

import json

import pandas as pd
import pytest


def test_training_produces_registry_and_reports(trained):
    summary, paths = trained["summary"], trained["paths"]
    assert summary["champion"] in ("lightgbm", "seasonal_naive", "moving_average")
    assert summary["dataset_version"]

    registry = json.loads((paths["models_dir"] / "registry.json").read_text())
    assert len(registry) == 1
    entry = registry[0]
    assert entry["version"] == summary["version"]
    assert entry["features"], "feature list must be registered"
    assert entry["metrics"]["wape"] == pytest.approx(summary["champion_metrics"]["wape"])

    comparison = pd.read_csv(paths["reports_dir"] / "model_comparison.csv")
    assert set(comparison["model"]) == {"lightgbm", "seasonal_naive", "moving_average"}
    assert comparison["wape"].between(0, 2).all()

    backtest = pd.read_csv(paths["reports_dir"] / "backtest_predictions.csv")
    per_model = backtest.groupby("model").size()
    # 3 stores x 4 products x 14 backtest days per candidate
    assert (per_model == 3 * 4 * 14).all()
    assert backtest["actual"].notna().all()
    assert (backtest["lower_bound"] <= backtest["prediction"]).all()
    assert (backtest["prediction"] <= backtest["upper_bound"]).all()

    latest = pd.read_csv(paths["latest_forecast"])
    assert len(latest) == 3 * 4 * 7
    assert pd.to_datetime(latest["date"]).min() > pd.Timestamp(summary["data_through"])

    errors = pd.read_csv(paths["reports_dir"] / "errors_by_series.csv")
    assert len(errors) == 12


# --------------------------------------------------------------------------- #
# API contract
# --------------------------------------------------------------------------- #
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] is True
    assert body["series_count"] == 12


def test_post_forecast_shape_and_intervals(client, trained):
    r = client.post("/forecast", json={"store_id": 1, "product_id": 101, "horizon": 7})
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == trained["summary"]["version"]
    assert len(body["forecast"]) == 7
    dates = [p["date"] for p in body["forecast"]]
    assert dates == sorted(dates)
    for p in body["forecast"]:
        assert p["lower_bound"] <= p["prediction"] <= p["upper_bound"]
        assert p["prediction"] >= 0
        assert p["lower_bound"] >= 0


def test_get_forecast_path_and_promo_dates(client):
    r = client.get("/forecast/2/103", params={"horizon": 5})
    assert r.status_code == 200
    assert len(r.json()["forecast"]) == 5
    r2 = client.post("/forecast", json={
        "store_id": 2, "product_id": 103, "horizon": 5,
        "promo_dates": [r.json()["forecast"][0]["date"]]})
    assert r2.status_code == 200


def test_unknown_series_404(client):
    assert client.post("/forecast", json={"store_id": 99, "product_id": 101}).status_code == 404
    assert client.get("/history/99/101").status_code == 404


def test_validation_errors_422(client):
    assert client.post("/forecast", json={"store_id": 1, "product_id": 101, "horizon": 0}).status_code == 422
    assert client.post("/forecast", json={"store_id": 1, "product_id": 101, "horizon": 500}).status_code == 422
    assert client.post("/train", json={"model": "not_a_model"}).status_code == 422


def test_metrics_catalog_history_and_monitoring(client):
    m = client.get("/metrics").json()
    assert m["model"]["metrics"]["wape"] > 0
    assert len(m["model_comparison"]) == 3
    assert m["api"]["requests_total"] >= 1

    stores = client.get("/catalog/stores").json()["stores"]
    assert len(stores) == 3
    series = client.get("/catalog/series").json()["series"]
    assert len(series) == 12

    hist = client.get("/history/1/101", params={"days": 30}).json()
    assert len(hist["points"]) == 30

    mon = client.get("/monitoring/report")
    assert mon.status_code == 200
    assert "retraining_recommendation" in mon.json()

    reg = client.get("/model/registry").json()
    assert reg["count"] == 1

    growth = client.get("/forecasts/growth", params={"horizon": 7})
    assert growth.status_code == 200
    assert len(growth.json()["series"]) == 12
