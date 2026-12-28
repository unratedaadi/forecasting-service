"""FastAPI serving layer for the demand forecasting service.

Endpoints
---------
GET  /health                              liveness + loaded model info
POST /forecast                            forecast one series (JSON body)
GET  /forecast/{store_id}/{product_id}    same, via path/query params
GET  /forecasts/growth                    top series by expected demand growth
GET  /history/{store_id}/{product_id}     recent actuals for a series
GET  /catalog/stores | /products | /series
POST /train                               start (re)training in a background job
GET  /train/status                        training job status
GET  /metrics                             model metrics + comparison + API stats
GET  /model/registry                      full model registry history
GET  /monitoring/report                   drift / accuracy / retraining advice
GET  /reports/summary                     comparison + per-store errors (dashboard)

Every request is timed and counted by middleware; latency/error stats feed
the monitoring endpoints (and the dashboard's monitoring tab).
"""
from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from src.config import (
    CHAMPION_BUNDLE,
    DEFAULT_FORECAST_HORIZON,
    LATEST_FORECAST_CSV,
    MAX_FORECAST_HORIZON,
    MODELS_DIR,
    PROCESSED_PARQUET,
    RAW_CSV,
    REPORTS_DIR,
)
from src.models import ALL_MODELS
from src.predict import (
    forecast_all_series,
    forecast_series,
    growth_summary,
    load_bundle,
    metas_from_bundle,
)

STARTED_AT = time.time()


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class ForecastPoint(BaseModel):
    date: date
    prediction: float
    lower_bound: float
    upper_bound: float


class ForecastRequest(BaseModel):
    store_id: int
    product_id: int
    horizon: int = Field(default=14, ge=1, le=MAX_FORECAST_HORIZON)
    promo_dates: list[date] = Field(default_factory=list,
                                    description="Optional future promotion dates "
                                                "(price assumed -20% on those days)")


class ForecastResponse(BaseModel):
    store_id: int
    product_id: int
    horizon: int
    forecast: list[ForecastPoint]
    model_version: str | None


class TrainRequest(BaseModel):
    model: str | None = Field(default=None,
                              description="Single candidate to train; default = current champion type")
    compare_all: bool = Field(default=False,
                              description="True = retrain and compare every candidate")
    forecast_horizon: int = Field(default=30, ge=1, le=MAX_FORECAST_HORIZON)
    backtest_horizon: int = Field(default=28, ge=7, le=60)

    @field_validator("model")
    @classmethod
    def _valid_model(cls, v):
        if v is not None and v not in ALL_MODELS:
            raise ValueError(f"model must be one of {ALL_MODELS}")
        return v


# --------------------------------------------------------------------------- #
# App factory (paths injectable for tests)
# --------------------------------------------------------------------------- #
def create_app(
    bundle_path: Path = CHAMPION_BUNDLE,
    processed_path: Path = PROCESSED_PARQUET,
    reports_dir: Path = REPORTS_DIR,
    models_dir: Path = MODELS_DIR,
    data_path: Path = RAW_CSV,
    latest_forecast_path: Path = LATEST_FORECAST_CSV,
) -> FastAPI:
    app = FastAPI(
        title="Retail Demand Forecasting Service",
        description="Forecasts next-days product sales per store with prediction "
                    "intervals, model comparison, drift monitoring and "
                    "retraining recommendations.",
        version="1.0.0",
    )

    state = {
        "bundle_path": Path(bundle_path),
        "processed_path": Path(processed_path),
        "reports_dir": Path(reports_dir),
        "models_dir": Path(models_dir),
        "data_path": Path(data_path),
        "latest_forecast_path": Path(latest_forecast_path),
        "bundle": None,
        "metas": {},
        "features": None,
        "lock": threading.Lock(),
        "train_job": {"status": "idle", "started_at": None, "finished_at": None,
                      "error": None, "summary": None, "params": None},
        "api": {"requests_total": 0, "errors_total": 0,
                "by_status": Counter(), "by_endpoint": Counter(),
                "latencies_ms": deque(maxlen=2000)},
    }
    app.state.service = state

    def load_bundle_into_state() -> bool:
        p = state["bundle_path"]
        if p.exists():
            bundle = load_bundle(p)
            state["bundle"] = bundle
            state["metas"] = metas_from_bundle(bundle)
            return True
        state["bundle"] = None
        state["metas"] = {}
        return False

    def load_features():
        if state["features"] is None and state["processed_path"].exists():
            try:
                state["features"] = pd.read_parquet(state["processed_path"])
            except Exception:  # noqa: BLE001 - degrade to uncached features
                state["features"] = None
        return state["features"]

    load_bundle_into_state()

    # ------------------------------------------------------------------ #
    # Middleware: latency / error accounting for monitoring
    # ------------------------------------------------------------------ #
    @app.middleware("http")
    async def observe_requests(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            api = state["api"]
            api["requests_total"] += 1
            if status >= 400:
                api["errors_total"] += 1
            api["by_status"][str(status)] += 1
            api["by_endpoint"][f"{request.method} {request.url.path.split('/')[1] if '/' in request.url.path else ''}"] += 1
            api["latencies_ms"].append(elapsed_ms)

    def api_stats() -> dict:
        api = state["api"]
        lat = list(api["latencies_ms"])
        total = api["requests_total"]
        return {
            "requests_total": total,
            "error_requests_total": api["errors_total"],
            "error_rate": round(api["errors_total"] / total, 4) if total else 0.0,
            "latency_mean_ms": round(float(pd.Series(lat).mean()), 2) if lat else None,
            "latency_p50_ms": round(float(pd.Series(lat).quantile(0.50)), 2) if lat else None,
            "latency_p95_ms": round(float(pd.Series(lat).quantile(0.95)), 2) if lat else None,
            "by_status": dict(api["by_status"]),
            "uptime_s": round(time.time() - STARTED_AT, 1),
        }

    def require_bundle():
        if state["bundle"] is None:
            load_bundle_into_state()
        if state["bundle"] is None:
            raise HTTPException(status_code=503,
                                detail="No trained model is loaded. Train one via POST /train "
                                       "or `python -m src.train`.")
        return state["bundle"]

    def read_json(path: Path, default):
        if path.exists():
            try:
                with open(path) as fh:
                    return json.load(fh)
            except Exception:  # noqa: BLE001 - corrupt/missing artifact -> default
                return default
        return default

    def read_csv_records(path: Path) -> list[dict]:
        if path.exists():
            return pd.read_csv(path).to_dict(orient="records")
        return []

    # ------------------------------------------------------------------ #
    # Endpoints
    # ------------------------------------------------------------------ #
    @app.get("/", tags=["service"])
    def root():
        bundle = state["bundle"]
        return {
            "service": "retail-demand-forecasting",
            "status": "ok",
            "model_version": bundle["version"] if bundle else None,
            "docs": "/docs",
            "endpoints": ["GET /health", "POST /forecast",
                          "GET /forecast/{store_id}/{product_id}",
                          "GET /forecasts/growth", "GET /history/{store_id}/{product_id}",
                          "POST /train", "GET /train/status", "GET /metrics",
                          "GET /model/registry", "GET /monitoring/report",
                          "GET /reports/summary"],
        }

    @app.get("/health", tags=["service"])
    def health():
        bundle = state["bundle"]
        return {
            "status": "ok" if bundle else "degraded_no_model",
            "model_loaded": bundle is not None,
            "model_version": bundle["version"] if bundle else None,
            "model_name": bundle["model_name"] if bundle else None,
            "data_through": bundle.get("data_through") if bundle else None,
            "series_count": len(state["metas"]),
            "uptime_s": round(time.time() - STARTED_AT, 1),
            "requests_total": state["api"]["requests_total"],
        }

    def _forecast(store_id: int, product_id: int, horizon: int,
                  promo_dates: list[date]) -> ForecastResponse:
        bundle = require_bundle()
        key = (store_id, product_id)
        if key not in state["metas"]:
            raise HTTPException(status_code=404,
                                detail=f"Unknown series store_id={store_id} product_id={product_id}. "
                                       f"See GET /catalog/series.")
        fc = forecast_series(bundle, state["metas"][key], horizon,
                             promo_dates=set(promo_dates) or None)
        points = [ForecastPoint(date=pd.Timestamp(r.date).date(),
                                prediction=float(r.prediction),
                                lower_bound=float(r.lower_bound),
                                upper_bound=float(r.upper_bound))
                  for r in fc.itertuples()]
        return ForecastResponse(store_id=store_id, product_id=product_id,
                                horizon=horizon, forecast=points,
                                model_version=bundle.get("version"))

    @app.post("/forecast", response_model=ForecastResponse, tags=["forecasting"])
    def forecast_body(req: ForecastRequest):
        return _forecast(req.store_id, req.product_id, req.horizon, req.promo_dates)

    @app.get("/forecast/{store_id}/{product_id}", response_model=ForecastResponse,
             tags=["forecasting"])
    def forecast_path(store_id: int, product_id: int,
                      horizon: int = Query(14, ge=1, le=MAX_FORECAST_HORIZON),
                      promo_dates: list[date] = Query(default_factory=list)):  # noqa: B008 - FastAPI idiom
        return _forecast(store_id, product_id, horizon, promo_dates)

    @app.get("/forecasts/growth", tags=["forecasting"])
    def forecasts_growth(horizon: int = Query(DEFAULT_FORECAST_HORIZON, ge=1,
                                              le=MAX_FORECAST_HORIZON)):
        bundle = require_bundle()
        features = load_features()
        if features is None:
            raise HTTPException(status_code=503,
                                detail="Processed features not available for growth summary.")
        fc = forecast_all_series(bundle, horizon)
        growth = growth_summary(fc, features)
        # to_json converts NaN (e.g. growth vs a zero-sales trailing period)
        # to JSON null; to_dict would leave float NaN that FastAPI rejects.
        return {"horizon_days": horizon, "model_version": bundle.get("version"),
                "series": json.loads(growth.to_json(orient="records"))}

    @app.get("/history/{store_id}/{product_id}", tags=["forecasting"])
    def history(store_id: int, product_id: int, days: int = Query(365, ge=1, le=3650)):
        features = load_features()
        if features is None:
            raise HTTPException(status_code=503, detail="Processed features not available.")
        df = features[(features["store_id"] == store_id)
                      & (features["product_id"] == product_id)].sort_values("date")
        if df.empty:
            raise HTTPException(status_code=404,
                                detail=f"Unknown series store_id={store_id} product_id={product_id}")
        df = df.tail(days)
        return {
            "store_id": store_id, "product_id": product_id,
            "store_name": str(df.iloc[-1].get("store_name", "")),
            "product_name": str(df.iloc[-1].get("product_name", "")),
            "points": [{"date": str(pd.Timestamp(r.date).date()),
                        "units_sold": float(r.units_sold),
                        "price": float(r.price),
                        "promo": int(r.promo)}
                       for r in df.itertuples()],
        }

    @app.get("/catalog/stores", tags=["catalog"])
    def catalog_stores():
        stores: dict[int, dict] = {}
        for meta in state["metas"].values():
            s = stores.setdefault(meta.store_id, {
                "store_id": meta.store_id, "store_name": meta.store_name,
                "region": meta.region, "series_count": 0})
            s["series_count"] += 1
        return {"stores": sorted(stores.values(), key=lambda x: x["store_id"])}

    @app.get("/catalog/products", tags=["catalog"])
    def catalog_products():
        products: dict[int, dict] = {}
        for meta in state["metas"].values():
            p = products.setdefault(meta.product_id, {
                "product_id": meta.product_id, "product_name": meta.product_name,
                "category": meta.category, "series_count": 0})
            p["series_count"] += 1
        return {"products": sorted(products.values(), key=lambda x: x["product_id"])}

    @app.get("/catalog/series", tags=["catalog"])
    def catalog_series():
        return {"series": [
            {"store_id": m.store_id, "product_id": m.product_id,
             "store_name": m.store_name, "region": m.region,
             "product_name": m.product_name, "category": m.category,
             "last_date": m.last_date, "last_price": m.last_price}
            for m in sorted(state["metas"].values(), key=lambda x: (x.store_id, x.product_id))]}

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def _run_train_job(req: TrainRequest):
        job = state["train_job"]
        try:
            from src.train import run_training
            if req.compare_all:
                models = None
            elif req.model:
                models = [req.model]
            elif state["bundle"] is not None:
                models = [state["bundle"]["model_name"]]
            else:
                models = ["lightgbm"]
            summary = run_training(
                data_path=state["data_path"],
                models_to_compare=models,
                forecast_horizon=req.forecast_horizon,
                backtest_horizon=req.backtest_horizon,
                processed_path=state["processed_path"],
                models_dir=state["models_dir"],
                reports_dir=state["reports_dir"],
                latest_forecast_path=state["latest_forecast_path"],
            )
            with state["lock"]:
                load_bundle_into_state()
                state["features"] = None  # force reload of fresh parquet
            job.update({"status": "completed",
                        "finished_at": datetime.now(UTC).isoformat(),
                        "summary": {k: summary[k] for k in
                                    ("version", "champion", "champion_metrics",
                                     "seasonal_naive_wape", "beats_seasonal_naive",
                                     "dataset_version", "data_through")},
                        "error": None})
        except Exception as exc:  # noqa: BLE001 - surfaced via /train/status
            job.update({"status": "failed",
                        "finished_at": datetime.now(UTC).isoformat(),
                        "error": f"{type(exc).__name__}: {exc}"})

    @app.post("/train", status_code=202, tags=["training"])
    def train(req: TrainRequest = Body(default_factory=TrainRequest)):  # noqa: B008 - FastAPI idiom
        job = state["train_job"]
        if job["status"] == "running":
            raise HTTPException(status_code=409, detail="A training job is already running.")
        job.update({"status": "running",
                    "started_at": datetime.now(UTC).isoformat(),
                    "finished_at": None, "error": None, "summary": None,
                    "params": req.model_dump(mode="json")})
        thread = threading.Thread(target=_run_train_job, args=(req,), daemon=True)
        thread.start()
        return JSONResponse(status_code=202, content={
            "status": "training_started", "params": req.model_dump(mode="json"),
            "poll": "/train/status"})

    @app.get("/train/status", tags=["training"])
    def train_status():
        return state["train_job"]

    # ------------------------------------------------------------------ #
    # Metrics / registry / monitoring / reports
    # ------------------------------------------------------------------ #
    @app.get("/metrics", tags=["monitoring"])
    def metrics():
        bundle = state["bundle"]
        monitoring = read_json(state["reports_dir"] / "monitoring_latest.json", {})
        return {
            "model": {
                "version": bundle.get("version") if bundle else None,
                "model_name": bundle.get("model_name") if bundle else None,
                "trained_at": bundle.get("trained_at") if bundle else None,
                "data_through": bundle.get("data_through") if bundle else None,
                "dataset_version": bundle.get("dataset_version") if bundle else None,
                "metrics": bundle.get("metrics") if bundle else {},
                "hyperparameters": bundle.get("hyperparameters") if bundle else {},
                "features": bundle.get("feature_columns") if bundle else [],
            },
            "model_comparison": read_csv_records(state["reports_dir"] / "model_comparison.csv"),
            "monitoring": {
                "wape": monitoring.get("wape"),
                "baseline_wape": monitoring.get("baseline_wape"),
                "retraining_recommendation": monitoring.get("retraining_recommendation"),
            },
            "api": api_stats(),
        }

    @app.get("/model/registry", tags=["training"])
    def registry():
        entries = read_json(state["models_dir"] / "registry.json", [])
        return {"registry": entries, "count": len(entries)}

    @app.get("/monitoring/report", tags=["monitoring"])
    def monitoring_report():
        snap = read_json(state["reports_dir"] / "monitoring_latest.json", None)
        if snap is None:
            raise HTTPException(status_code=404,
                                detail="No monitoring snapshot yet; run training first.")
        snap = dict(snap)
        snap["api_stats"] = api_stats()
        return snap

    @app.get("/reports/summary", tags=["reporting"])
    def reports_summary():
        return {
            "model_comparison": read_csv_records(state["reports_dir"] / "model_comparison.csv"),
            "errors_by_store": read_csv_records(state["reports_dir"] / "errors_by_store.csv"),
            "errors_by_series": read_csv_records(state["reports_dir"] / "errors_by_series.csv"),
            "data_validation": read_json(state["reports_dir"] / "data_validation.json", {}),
        }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
