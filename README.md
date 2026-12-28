# Retail Demand Forecasting Service

**A production-ready forecasting system** — not just a sales-prediction model. It compares statistical baselines against machine-learning models under identical recursive backtests, quantifies forecast uncertainty with calibrated prediction intervals, serves forecasts through a FastAPI API, visualizes them in a Streamlit dashboard, and monitors drift, accuracy decay and API health with automated retraining recommendations.

Forecasts the next 7 / 14 / 30 days (up to 90) of daily sales for every **store × product** series, with lower/upper bounds on every point.

```
Data source ──► Scheduled pipeline ──► PostgreSQL (prod) / Parquet + SQLite (local)
                        │
                        ▼
                  Training job ──► Model registry (version, metrics, features, dataset hash)
                        │
                        ▼
              FastAPI forecasting service ──► Streamlit dashboard
                        │                              ▲
                        └── Monitoring (PSI drift, WAPE decay, latency, retrain alerts)
```

## Quickstart

```bash
# 1. Install
pip install -e .            # or: pip install -r requirements.txt

# 2. Download real M5 data, transform a 90-series subset, train every
#    candidate, and build the monitoring snapshot (~325 MB one-time download;
#    use --dataset synthetic for the offline generated demo panel instead)
python scripts/run_pipeline.py            # add --quick for LightGBM + baselines only

# 3. Serve the API            (http://localhost:8000/docs)
uvicorn api.main:app --host 0.0.0.0 --port 8000

# 4. Launch the dashboard     (http://localhost:8501)
streamlit run dashboard/app.py
```

Or with Docker (API + dashboard + PostgreSQL):

```bash
docker compose up --build                       # API :8000, dashboard :8501
docker compose --profile pipeline run --rm pipeline   # one-shot end-to-end training run
```

## Results on the bundled dataset (real M5 subset)

Real Walmart/M5 panel subset: **174,690 rows · 3 stores (CA_1, TX_1, WI_1) × 30 items = 90 series · 2011-01-29 → 2016-05-22**. Items are the deterministic top sellers within each of the seven M5 departments among items active in all three stores (≥200 positive-sales days in each; full selection + source hashes in `data/raw/retail_sales.m5_metadata.json`). All models are evaluated with a **recursive 28-day backtest from a common origin** (predictions are fed back as lags, exactly as in production serving) — no random splits anywhere.

| Model | WAPE ↓ | MAE | RMSE | MAPE % | Bias % | 80% interval coverage |
|---|---|---|---|---|---|---|
| **LightGBM (champion)** | **40.5%** | 3.82 | 5.68 | 79.4 | +6.3 | 88.9% |
| Random Forest | 41.3% | 3.90 | 5.73 | 82.5 | +5.5 | 88.3% |
| HistGradientBoosting | 41.7% | 3.93 | 5.75 | 80.7 | +4.7 | 88.1% |
| Moving average (30d) — baseline | 44.8% | 4.22 | 6.56 | 78.8 | −2.2 | 85.3% |
| Seasonal naïve (lag 7) — baseline | 50.1% | 4.73 | 7.35 | 89.5 | −4.9 | 89.5% |
| Last value — baseline | 57.3% | 5.41 | 8.45 | 96.6 | +9.1 | 86.4% |

> **Does the ML model actually outperform a simple seasonal baseline?**
> Yes. The champion's WAPE is **40.5% vs 50.1%** for seasonal-naïve, a **~19% relative reduction** in error, under identical recursive backtest conditions. Real item×store demand is intermittent (27% zero-sales days even for these top sellers), so absolute WAPE/MAPE are far higher than on smooth synthetic data — the honest baselines are what make the comparison meaningful. The three ML models cluster tightly (40–42%), and the 30-day moving average (44.8%) remains a respectable baseline.

Prediction intervals are calibrated honestly: each candidate forecasts a 28-day *calibration* window recursively, per-step 80% absolute-residual quantiles become the half-widths (scaled per-series by recent volatility), and coverage is then measured on the unseen backtest window. Current coverage ≈ 89% for a nominal 80% band.

## 1. Data pipeline

`src/m5_data.py` downloads the pinned original M5 files (Kaggle M5 Forecasting Competition data via a Hugging Face mirror) and transforms a deterministic subset into the pipeline schema below: stores CA_1/TX_1/WI_1, top-selling items per department, weekly `sell_prices` joined by store/item/week, and calendar-event flags. It also writes `data/raw/retail_sales.holidays.csv` (full event calendar, including dates after the sales end) and `data/raw/retail_sales.m5_metadata.json` (selection, source-file hashes). The ~325 MB originals are cached outside the repo (system temp by default; `--m5-cache-dir` to override) — only the 174,690-row transformed subset lives in `data/raw/retail_sales.csv`. The synthetic generator remains available (`--dataset synthetic`, used by CI/tests) for offline smoke runs, and bring-your-own CSVs with this schema work unchanged:

| Column | Type | Notes |
|---|---|---|
| `date` | date | one row per series per day |
| `store_id`, `product_id` | int | series identity |
| `store_name`, `region`, `product_name`, `category` | string | descriptors (dashboard, error reports) |
| `units_sold` | float ≥ 0 | target |
| `price` | float ≥ 0 | selling price that day |
| `promo` | 0/1 | promotion flag (M5 has none → 0) |
| `is_holiday` | 0/1, optional | holiday/event flag (e.g. M5 calendar events) |

`src/data_validation.py` checks schema, missing values, duplicate `(date, store, product)` keys, negative values and per-series calendar gaps, writes `reports/data_validation.json`, and cleans deterministically (dedupe keep-last, clip negatives to NaN, fill within series). `src/features.py` then:

- reindexes every series onto a complete daily calendar (missing days → 0 sales),
- builds **leakage-safe** features — everything describing day *t* uses only data before *t*: lags 1/7/14/28, 7d & 30d shifted rolling means, rolling std, lag trends,
- adds calendar features (day-of-week + cyclic encodings, weekend, month, week-of-year) plus holiday/event indicators and days-to-next-event — from the dataset calendar when supplied (M5 sidecar; stored in the model bundle for future horizons), otherwise the built-in calendar (future events are knowable, hence legitimate at any horizon),
- adds price, 1-day price change, promo flag, and store/product/region/category codes,
- stores the processed panel as **Parquet** (`data/processed/features.parquet`); forecasts/metrics/monitoring snapshots go to **SQLite** locally and PostgreSQL in the Compose deployment.

Future price/promo handling: forecasts assume the last known price and no promotion, unless the caller passes `promo_dates` to the API (then price −20% on those days). This assumption is documented in `src/features.py` and exercised by tests.

## 2. Model comparison

One uniform contract — `predict_batch(feature_df)` — backs every candidate, so the *same* recursive forecaster drives baselines and ML models:

- **Baselines:** last value (`sales_lag_1`), seasonal naïve (`sales_lag_7`, recursion repeats last week), 30-day moving average (`roll30_mean`).
- **ML (global model over all series):** LightGBM, HistGradientBoosting, Random Forest, with native categorical handling for store/product/region/category.

Protocol: fit on data before the calibration window → calibrate intervals on a recursive 28-day calibration forecast → recursive 28-day backtest from a common origin → champion (lowest WAPE) **refit on all available data** for serving. Metrics: MAE, RMSE, **WAPE** (headline — scale-free, robust to zero-sales days), MAPE (computed over actual > 0 only, guarded), SMAPE, bias %, interval coverage/width. Per-series and per-store error breakdowns are written to `reports/`.

Optional extras (`pip install -e ".[advanced]"`) add Prophet, statsmodels SARIMA and XGBoost as per-series univariate models; they are documented here rather than in the default *global-model* comparison because fitting 90 univariate models is a different serving trade-off. A Temporal Fusion Transformer is the natural next step (`pytorch-forecasting`) behind the same `predict_batch` contract.

## 3. Training pipeline & model registry

```
raw CSV → validation → features (Parquet) → time split → fit all candidates
        → recursive backtest → champion refit on all data → registry + bundle
        → latest forecasts → monitoring snapshot
```

The bundle (`models/champion.pkl`, joblib) is self-contained: estimator, feature list, categorical mappings/universes, calibration half-widths, hyperparameters, metrics, dataset version (sha256 of the input), and per-series history tails — so it can be promoted to object storage (S3/GCS) and served anywhere. `models/registry.json` appends every run:

```json
{
  "version": "lightgbm-20160522",
  "model_name": "lightgbm",
  "trained_at": "2026-12-28T09:34:20Z",
  "data_through": "2016-05-22",
  "dataset_version": "42ad31bb5a6e",
  "training_rows": 172170,
  "features": ["sales_lag_1", "sales_lag_7", "... 29 features"],
  "hyperparameters": {"n_estimators": 600, "learning_rate": 0.05, "...": "..."},
  "backtest_horizon_days": 28,
  "holiday_source": "sidecar",
  "holiday_dates_count": 162,
  "metrics": {"wape": 0.4049, "mae": 3.82, "...": "..."}
}
```

Reproducible: fixed seeds, dataset hash, explicit data windows. Optional MLflow tracking: `python -m src.train --mlflow` (install `.[mlflow]`).

## 4. Forecast API (FastAPI)

| Endpoint | Description |
|---|---|
| `GET /health` | liveness + loaded model version |
| `POST /forecast` | `{store_id, product_id, horizon ≤ 90, promo_dates?}` → dated predictions + bounds |
| `GET /forecast/{store_id}/{product_id}?horizon=14` | same via path/query |
| `GET /forecasts/growth?horizon=30` | every series ranked by expected demand growth |
| `GET /history/{store_id}/{product_id}` | recent actuals |
| `GET /catalog/stores|products|series` | discovery for clients/dashboards |
| `POST /train` | start retraining (background job, 202) · `GET /train/status` to poll |
| `GET /metrics` | champion metrics, full comparison, API latency/error stats |
| `GET /model/registry` | all registered versions |
| `GET /monitoring/report` | drift, missing features, alerts, retraining recommendation |
| `GET /reports/summary` | comparison + per-store/series errors + validation report |

```bash
curl -X POST localhost:8000/forecast -H 'Content-Type: application/json' \
  -d '{"store_id": 1, "product_id": 9, "horizon": 14}'
```
```json
{
  "store_id": 1, "product_id": 9, "horizon": 14,
  "forecast": [
    {"date": "2016-05-23", "prediction": 48.84, "lower_bound": 39.28, "upper_bound": 58.4}
  ],
  "model_version": "lightgbm-20160522"
}
```
(Actual output of the bundled M5 model: store CA_1, item FOODS_3_090, first forecast day 2016-05-23 → `48.84 [39.28, 58.40]`.) Interactive docs at `/docs`.

## 5. Dashboard (Streamlit)

Seven tabs: **Forecast** (history + forecast + 80% interval, KPIs, optional weekend-promo scenario) · **Actual vs predicted** (recursive backtest for the selected series) · **Errors** (WAPE by store/category, store×product heatmap, worst series) · **Growth leaders** (next-30d expected growth per series — e.g. WI_1 · HOUSEHOLD_1_327 +272% off a low trailing base of 14 units, TX_1 · HOBBIES_1_371 +183%; overall expected demand +6.8% vs last 30 days) · **Model comparison** (WAPE chart + verdict vs seasonal-naïve) · **Monitoring** (alerts, PSI drift chart, WAPE vs threshold, API latency) · **Data quality** (validation report + feature sample). The dashboard calls the API first and falls back to the local bundle/reports if the API is briefly down.

## 6. Monitoring

`src/monitoring.py` builds a snapshot (`reports/monitoring_latest.json`, history in `monitoring_history.csv` + SQLite) after every training run, and the API layer adds live request stats via middleware:

| Signal | Rule | Current snapshot |
|---|---|---|
| Accuracy decay | WAPE > 45% → retrain (calibrated for intermittent M5 demand) | WAPE 40.5% ✅ |
| Baseline inversion | champion WAPE > seasonal-naïve × 1.05 → critical alert | 40.5% vs 50.1% ✅ |
| Input drift | PSI (reference vs last 28d) > 0.25 significant, > 0.10 moderate | max PSI 0.059 ✅ |
| Missing features | any NaN in recent feature window | none ✅ |
| Forecast distribution shift | forecast totals vs trailing actuals (growth report) | +6.8% overall |
| API health | p95 latency > 1000 ms or error rate > 5% → alert | live via `/metrics` |

When any retraining rule fires, the snapshot's `retraining_recommendation` flips to `true` with reasons — surfaced red in the dashboard and via `GET /monitoring/report`. Try it: corrupt recent WAPE in `reports/model_comparison.csv` and re-run `python -m src.monitoring`.

## 7. Deployment

- **Dockerfile** — slim Python image, API by default; dashboard overrides the command.
- **docker-compose.yml** — `api` (:8000), `dashboard` (:8501, `FORECAST_API_URL=http://api:8000`), **PostgreSQL 16** with healthcheck, shared artifact volumes (`data/`, `models/`, `reports/`), and a profiled one-shot `pipeline` service.
- **GitHub Actions** (`.github/workflows/ci.yml`) — lint (ruff), smoke pipeline on synthetic data, full pytest suite.
- **Tests** — 24 tests covering the leakage contract (lag/rolling correctness, forecast-row parity with training features), validation/cleaning, metric edge cases (zero actuals), PSI drift detection incl. binary features, end-to-end training artifacts, the full API contract, and a headless dashboard smoke test:
  ```bash
  pip install -e ".[dev]" && pytest -q     # 24 passed
  ```
- Deploy targets: Render/Railway/AWS/Azure — build the Dockerfile, mount or sync `models/` (+ `data/processed/`) artifact volumes (or promote `champion.pkl` to S3/GCS), front PostgreSQL via `DATABASE_URL`, schedule `scripts/run_pipeline.py`.

## Repository structure

```
forecasting-service/
├── data/            raw CSV · processed Parquet · forecasts · SQLite DB
├── notebooks/       exploration & baseline sanity checks
├── src/
│   ├── config.py            paths, holiday calendar, thresholds
│   ├── m5_data.py           real M5 download + subset transform (default dataset)
│   ├── data_generation.py   synthetic panel generator (offline/tests; --dataset synthetic)
│   ├── data_validation.py   schema/quality checks + cleaning
│   ├── features.py          leakage-safe lag/rolling/calendar features
│   ├── metrics.py           MAE / RMSE / WAPE / MAPE / bias / coverage
│   ├── models.py            baselines + LightGBM / HistGB / RF (one contract)
│   ├── train.py             backtest comparison → champion → registry
│   ├── predict.py           recursive multi-step forecasting + intervals
│   ├── monitoring.py        PSI drift, accuracy decay, retraining rules
│   └── storage.py           Parquet + SQLite persistence
├── api/main.py      FastAPI service (train / forecast / metrics / monitoring)
├── dashboard/app.py Streamlit dashboard (API-first, local fallback)
├── scripts/run_pipeline.py  one-command end-to-end run
├── tests/           features · validation · metrics · monitoring · API · dashboard
├── Dockerfile · docker-compose.yml · .github/workflows/ci.yml
└── pyproject.toml · README.md
```

## Honest limitations & next steps

- **Recursive bias:** ML models over-forecast slightly in the M5 backtest (bias +4.7% to +6.3%). Direct multi-horizon models or bias correction on the calibration window are the natural fix.
- **Future price/promo** are assumptions (last weekly price / no promotion, or explicit `promo_dates`); M5 has no promotion flag. Its calendar SNAP benefit-payment days (`snap_CA/TX/WI`) are not featurized yet — a known drop-in covariate.
- **Subset, not full M5:** the demo trains on 90 top-selling series (see selection in `retail_sales.m5_metadata.json`), not M5's 30,490-series long tail, where WAPE will be higher and per-cluster models / sampling strategies matter.
- **Intervals** use global per-step calibration scaled by series volatility — quantile regression (LightGBM `quantile` objective) would give series-specific sharpness.
- Roadmap: Prophet/SARIMA/XGBoost behind the same contract, TFT for cross-series attention, scheduled retraining workflow, alerting webhooks, and model promotion gates in CI.

## License

MIT
# forecasting-service
