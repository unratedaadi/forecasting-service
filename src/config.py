"""Central configuration for the retail demand forecasting service.

Paths are resolved relative to the repository root so every module
( pipeline, API, dashboard, scripts ) agrees on where artifacts live.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_CSV = RAW_DIR / "retail_sales.csv"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_PARQUET = PROCESSED_DIR / "features.parquet"
FORECASTS_DIR = DATA_DIR / "forecasts"
LATEST_FORECAST_CSV = FORECASTS_DIR / "latest_forecast.csv"
SQLITE_DB = DATA_DIR / "forecasting.db"

MODELS_DIR = PROJECT_ROOT / "models"
REGISTRY_PATH = MODELS_DIR / "registry.json"
CHAMPION_META_PATH = MODELS_DIR / "champion.json"
CHAMPION_BUNDLE = MODELS_DIR / "champion.pkl"

REPORTS_DIR = PROJECT_ROOT / "reports"
VALIDATION_REPORT = REPORTS_DIR / "data_validation.json"
MODEL_COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"
BACKTEST_CSV = REPORTS_DIR / "backtest_predictions.csv"
ERRORS_BY_SERIES_CSV = REPORTS_DIR / "errors_by_series.csv"
ERRORS_BY_STORE_CSV = REPORTS_DIR / "errors_by_store.csv"
MONITORING_LATEST_JSON = REPORTS_DIR / "monitoring_latest.json"
MONITORING_HISTORY_CSV = REPORTS_DIR / "monitoring_history.csv"

# Series identity: one forecastable series = one store x one product.
SERIES_KEYS = ["store_id", "product_id"]

# Default synthetic-data window. Ends just before "today" (2026-12-28 in the
# deployment scenario) so forecasts land in January 2027.
DATA_START = date(2025, 1, 1)
DATA_END = date(2026, 12, 27)

BACKTEST_HORIZON_DAYS = 28
DEFAULT_FORECAST_HORIZON = 30
MAX_FORECAST_HORIZON = 90

# Monitoring thresholds -------------------------------------------------------
# Retrain if recent WAPE exceeds 45%. Calibrated for the real M5 panel:
# intermittent item×store demand has a seasonal-naïve WAPE of ~0.50 there,
# so 0.45 flags genuine decay while leaving headroom above the champion.
WAPE_RETRAIN_THRESHOLD = 0.45
PSI_SIGNIFICANT_THRESHOLD = 0.25       # PSI above this = significant drift
PSI_MODERATE_THRESHOLD = 0.10
LATENCY_P95_THRESHOLD_MS = 1000.0

RANDOM_SEED = 42

# Fixed-date Indian holidays (month, day) plus a map for Diwali, whose date
# moves every year. This is also the calendar the feature builder uses, and
# future holiday dates are knowable in advance, so they are legitimate
# forecasting features.
FIXED_HOLIDAYS_MD = [(1, 1), (1, 26), (8, 15), (10, 2), (12, 25)]
DIWALI_DATES = {
    2024: date(2024, 10, 31),
    2025: date(2025, 10, 20),
    2026: date(2026, 10, 18),
    2027: date(2027, 10, 28),
}


def holiday_dates(start: date, end: date) -> set[date]:
    """All holiday dates in the inclusive [start, end] window."""
    out: set[date] = set()
    for year in range(start.year, end.year + 1):
        for month, day in FIXED_HOLIDAYS_MD:
            d = date(year, month, day)
            if start <= d <= end:
                out.add(d)
        diwali = DIWALI_DATES.get(year)
        if diwali and start <= diwali <= end:
            out.add(diwali)
    return out


def next_holiday_on_or_after(d: date) -> date:
    """Next known holiday on/after `d` (searches up to ~1 year ahead)."""
    cursor = d
    for _ in range(400):
        if cursor in holiday_dates(cursor, cursor + timedelta(days=400)):
            cand = min(h for h in holiday_dates(cursor, cursor + timedelta(days=400)) if h >= cursor)
            return cand
        cursor += timedelta(days=400)
    return d + timedelta(days=365)  # pragma: no cover - unreachable in practice
