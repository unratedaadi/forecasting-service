from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_validation import clean_dataframe, validate_dataframe
from src.metrics import bias_pct, evaluate, mape, wape


def _dirty_frame():
    dates = pd.date_range("2025-01-01", periods=5, freq="D")
    df = pd.DataFrame({
        "date": dates, "store_id": 1, "product_id": 101,
        "store_name": "S", "region": "R", "product_name": "P", "category": "C",
        "units_sold": [10.0, 12.0, np.nan, -3.0, 15.0],
        "price": [5.0, 5.0, 5.0, 5.0, -1.0],
        "promo": [0, 0, 1, 0, 0],
    })
    dup = df.iloc[[1]].copy()
    return pd.concat([df, dup], ignore_index=True)


def test_validation_detects_problems():
    rep = validate_dataframe(_dirty_frame())
    assert rep.duplicate_rows >= 1
    assert rep.duplicate_keys >= 1
    assert rep.negative_units == 1
    assert rep.negative_price == 1
    assert rep.missing_by_column.get("units_sold", 0) >= 1
    assert rep.quality_score < 1.0
    assert rep.issues


def test_cleaning_removes_duplicates_and_fills():
    cleaned, actions = clean_dataframe(_dirty_frame())
    assert not cleaned.duplicated(subset=["date", "store_id", "product_id"]).any()
    assert cleaned["units_sold"].isna().sum() == 0
    assert (cleaned["units_sold"] >= 0).all()
    assert (cleaned["price"] >= 0).all()
    assert actions  # cleaning was logged


def test_metrics_known_values():
    actual = [100.0, 50.0, 0.0]
    pred = [110.0, 40.0, 5.0]
    assert wape(actual, pred) == pytest.approx(25 / 150)
    assert mape(actual, pred) == pytest.approx((0.10 + 0.20) / 2 * 100)
    assert bias_pct(actual, pred) == pytest.approx(5 / 150 * 100)  # sum(pred)-sum(actual)=+5
    out = evaluate(actual, pred)
    assert out["mae"] == pytest.approx(25 / 3)
    assert out["rmse"] == pytest.approx(np.sqrt((100 + 100 + 25) / 3))


def test_mape_all_zero_actuals_is_nan():
    assert np.isnan(mape([0.0, 0.0], [1.0, 2.0]))
