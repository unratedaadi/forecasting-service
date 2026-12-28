"""M5 adapter tests on tiny fabricated M5-format files (no download)."""
from __future__ import annotations

import pandas as pd

from src.m5_data import parse_quota_arg, transform_m5

N_DAYS = 40


def _write_m5_fixture(tmp_path):
    dates = pd.date_range("2025-01-01", periods=N_DAYS + 1, freq="D")  # +1 future day
    cal = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "wm_yr_wk": [2501 + i // 7 for i in range(len(dates))],
        "weekday": dates.day_name(),
        "wday": dates.dayofweek + 1,
        "month": dates.month,
        "year": dates.year,
        "d": [f"d_{i}" for i in range(1, len(dates) + 1)],
        "event_name_1": [""] * len(dates),
        "event_type_1": [""] * len(dates),
        "event_name_2": [""] * len(dates),
        "event_type_2": [""] * len(dates),
        "snap_CA": [0] * len(dates),
        "snap_TX": [0] * len(dates),
        "snap_WI": [0] * len(dates),
    })
    cal.loc[9, "event_name_1"] = "TestEvent"      # d_10
    cal.loc[N_DAYS, "event_name_1"] = "FutureEvent"  # d_41, after sales end
    cal_path = tmp_path / "calendar.csv"
    cal.to_csv(cal_path, index=False)

    day_cols = [f"d_{i}" for i in range(1, N_DAYS + 1)]
    rows = []
    for store, state in (("CA_1", "CA"), ("TX_1", "TX")):
        for item, dept, cat, daily in (
            ("FOODS_1_001", "FOODS_1", "FOODS", 3),
            ("FOODS_1_002", "FOODS_1", "FOODS", 1),
            ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES", 2),
            ("HOBBIES_1_002", "HOBBIES_1", "HOBBIES", 0),
        ):
            row = {"id": f"{item}_{store}", "item_id": item, "dept_id": dept,
                   "cat_id": cat, "store_id": store, "state_id": state}
            row.update({c: daily for c in day_cols})
            rows.append(row)
    sales_path = tmp_path / "sales_train_evaluation.csv"
    pd.DataFrame(rows).to_csv(sales_path, index=False)

    price_rows = []
    for store in ("CA_1", "TX_1"):
        for item in ("FOODS_1_001", "HOBBIES_1_001"):
            price_rows.append({"store_id": store, "item_id": item,
                               "wm_yr_wk": 2501, "sell_price": 2.0})
            price_rows.append({"store_id": store, "item_id": item,
                               "wm_yr_wk": 2503, "sell_price": 3.0})
    prices_path = tmp_path / "sell_prices.csv"
    pd.DataFrame(price_rows).to_csv(prices_path, index=False)
    return sales_path, cal_path, prices_path


def test_transform_m5_schema_selection_and_prices(tmp_path):
    sales_path, cal_path, prices_path = _write_m5_fixture(tmp_path)
    df, holidays, meta = transform_m5(
        sales_path, cal_path, prices_path,
        stores=("CA_1", "TX_1"),
        dept_quotas={"FOODS_1": 1, "HOBBIES_1": 1},
        min_nonzero_days=0,
    )

    # Top seller per department only: 2 items x 2 stores x 40 days.
    assert set(df["product_name"]) == {"FOODS_1_001", "HOBBIES_1_001"}
    assert len(df) == 2 * 2 * N_DAYS
    assert meta["series_count"] == 4
    assert list(df.columns) == ["date", "store_id", "store_name", "region",
                                "product_id", "product_name", "category",
                                "units_sold", "price", "promo", "is_holiday"]
    assert set(df["promo"]) == {0}
    assert df["price"].isna().sum() == 0

    # Weekly price carry-forward: week 2502 (days 8-14) inherits 2.0, then 3.0.
    prices_by_day = (df[df["product_name"] == "FOODS_1_001"]
                     .groupby(df["date"].dt.day)["price"].first())
    assert prices_by_day.loc[3] == 2.0
    assert prices_by_day.loc[10] == 2.0
    assert prices_by_day.loc[16] == 3.0

    # Calendar event flag lands on d_10; future event is in the sidecar only.
    assert df[df["date"] == "2025-01-10"]["is_holiday"].iloc[0] == 1
    assert holidays["date"].max() == "2025-02-10"
    assert holidays.iloc[-1]["is_holiday"] == 1


def test_parse_quota_arg():
    assert parse_quota_arg("FOODS_1:4,HOBBIES_2:3") == {"FOODS_1": 4, "HOBBIES_2": 3}
    assert parse_quota_arg("")  # falls back to defaults
