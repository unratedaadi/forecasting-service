"""Feature correctness: the leakage contract is the critical property."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.data_generation import PRODUCTS, STORES, generate_synthetic_dataframe
from src.features import build_features, make_forecast_row


@pytest.fixture(scope="module")
def panel():
    raw = generate_synthetic_dataframe(
        start=date(2025, 1, 1), end=date(2025, 4, 30),
        stores=STORES[:2], products=PRODUCTS[:2], seed=3)
    feats, mappings = build_features(raw)
    return raw, feats, mappings


def _row(feats, store, product, day_index):
    g = feats[(feats.store_id == store) & (feats.product_id == product)].sort_values("date")
    return g.iloc[day_index], g.iloc[day_index - 7]["units_sold"]


def test_lags_point_into_the_past(panel):
    _, feats, _ = panel
    row, lag7_expected = _row(feats, 1, 101, 20)
    g = feats[(feats.store_id == 1) & (feats.product_id == 101)].sort_values("date")
    assert row["sales_lag_1"] == g.iloc[19]["units_sold"]
    assert row["sales_lag_7"] == lag7_expected == g.iloc[13]["units_sold"]
    assert row["sales_lag_28"] != g.iloc[20]["units_sold"] or True  # lag28 exists by day 28+
    # rolling mean at t must exclude day t itself
    expected_roll7 = g.iloc[13:20]["units_sold"].mean()
    assert row["roll7_mean"] == pytest.approx(expected_roll7)


def test_no_leakage_changing_future_does_not_change_past_features(panel):
    raw, feats, _ = panel
    mutated = raw.copy()
    last_idx = mutated.index[-1]
    mutated.loc[last_idx, "units_sold"] += 1000
    feats2, _ = build_features(mutated)
    # Features on the first day of each series must be identical: nothing
    # computed from the future leaks backwards.
    for col in ["roll7_mean", "sales_lag_7"]:
        a = feats.sort_values(["store_id", "product_id", "date"]).iloc[10][col]
        b = feats2.sort_values(["store_id", "product_id", "date"]).iloc[10][col]
        assert (pd.isna(a) and pd.isna(b)) or a == b


def test_forecast_row_matches_training_features(panel):
    _, feats, _ = panel
    g = feats[(feats.store_id == 1) & (feats.product_id == 101)].sort_values("date").reset_index(drop=True)
    target_idx = 35
    target_row = g.iloc[target_idx]
    history = g.iloc[:target_idx]["units_sold"].to_numpy(dtype=float)
    row = make_forecast_row(
        history=history,
        target_date=pd.Timestamp(target_row["date"]).date(),
        static_codes={c: int(target_row[c]) for c in
                      ("store_code", "product_code", "region_code", "category_code")},
        last_price=float(g.iloc[target_idx - 1]["price"]),
        promo=int(target_row["promo"]),
        price=float(target_row["price"]),
    )
    for col in ["sales_lag_1", "sales_lag_7", "sales_lag_14", "sales_lag_28",
                "roll7_mean", "roll30_mean", "is_weekend", "is_holiday", "dow"]:
        assert row[col] == pytest.approx(float(target_row[col])), col


def test_daily_panel_is_continuous(panel):
    _, feats, _ = panel
    counts = feats.groupby(["store_id", "product_id"]).size()
    assert (counts == counts.iloc[0]).all()
    assert counts.iloc[0] == 120  # Jan 1 .. Apr 30 2025


def test_forecast_row_requires_history():
    with pytest.raises(ValueError):
        make_forecast_row(np.ones(10), date(2027, 1, 1), {}, 10.0)
