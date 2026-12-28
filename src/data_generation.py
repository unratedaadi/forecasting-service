"""Synthetic retail sales generator.

The platform is dataset-agnostic (it also ingests Walmart / M5 / Rossmann or
your own CSVs with the same schema), but a realistic built-in dataset makes
the whole system runnable end-to-end with zero downloads. The generator bakes
in the effects a forecaster has to learn:

* per store x product base demand and store multipliers
* trend (different growth per product -> "top growing products" is meaningful)
* day-of-week seasonality (weekend uplift varies by category)
* annual seasonality (e.g. winter jackets peak in Dec-Jan)
* holiday spikes plus day-before effects
* price elasticity with a slow random-walk price per series
* promotions (~8% of days): discounted price + demand uplift
* Poisson + multiplicative noise

Schema produced (one row per series per day)::

    date, store_id, store_name, region, product_id, product_name,
    category, units_sold, price, promo
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.config import DATA_END, DATA_START, RAW_CSV, holiday_dates

# (store_id, store_name, region, demand_multiplier)
STORES = [
    (1, "Bengaluru", "South", 1.15),
    (2, "Mumbai", "West", 1.25),
    (3, "Delhi", "North", 1.20),
    (4, "Kolkata", "East", 0.90),
    (5, "Chennai", "South", 1.00),
    (6, "Pune", "West", 0.85),
]

# (product_id, product_name, category, base_daily_demand, base_price,
#  weekend_uplift, promo_uplift, annual_season_amp, annual_season_phase_day)
PRODUCTS = [
    (101, "Milk 1L", "Grocery", 42, 28.0, 1.10, 1.25, 0.05, 200),
    (102, "Fresh Bread", "Grocery", 30, 35.0, 1.20, 1.35, 0.05, 200),
    (103, "Eggs (12 pack)", "Grocery", 36, 72.0, 1.15, 1.30, 0.04, 200),
    (104, "Basmati Rice 5kg", "Grocery", 18, 450.0, 1.05, 1.45, 0.10, 300),
    (105, "Cooking Oil 1L", "Grocery", 22, 160.0, 1.05, 1.40, 0.06, 280),
    (201, "Laundry Detergent", "Home", 14, 210.0, 1.10, 1.55, 0.08, 150),
    (202, "Floor Cleaner", "Home", 11, 145.0, 1.05, 1.50, 0.08, 150),
    (203, "LED Light Bulbs (4pk)", "Home", 9, 180.0, 1.00, 1.45, 0.12, 300),
    (301, "T-Shirts", "Apparel", 16, 499.0, 1.35, 1.50, 0.20, 120),
    (302, "Jeans", "Apparel", 10, 1299.0, 1.40, 1.45, 0.15, 280),
    (303, "Winter Jackets", "Apparel", 7, 2499.0, 1.20, 1.60, 0.45, 15),
    (401, "Wireless Earbuds", "Electronics", 13, 1499.0, 1.25, 1.55, 0.15, 320),
    (402, "LED TV 43in", "Electronics", 3, 32999.0, 1.30, 1.35, 0.18, 320),
    (403, "Power Banks", "Electronics", 11, 999.0, 1.20, 1.50, 0.12, 320),
    (501, "Shampoo 340ml", "Personal Care", 17, 220.0, 1.15, 1.45, 0.06, 200),
    (502, "Toothpaste 150g", "Personal Care", 20, 95.0, 1.10, 1.40, 0.05, 200),
]

CATEGORY_ELASTICITY = {
    "Grocery": 0.6,
    "Home": 0.8,
    "Apparel": 0.9,
    "Electronics": 1.2,
    "Personal Care": 0.7,
}
CATEGORY_HOLIDAY_UPLIFT = {
    "Grocery": 1.60,
    "Home": 1.35,
    "Apparel": 1.30,
    "Electronics": 1.45,
    "Personal Care": 1.35,
}
WEEKLY_BASE = np.array([0.92, 0.95, 1.00, 1.02, 1.08, 1.22, 1.15])  # Mon..Sun


def generate_synthetic_dataframe(
    start: date = DATA_START,
    end: date = DATA_END,
    stores=STORES,
    products=PRODUCTS,
    seed: int = 42,
    messy: bool = False,
) -> pd.DataFrame:
    """Build the daily sales panel. `messy=True` injects duplicates/nulls so
    the validation stage has something to demonstrate on."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n_days = len(dates)
    holidays = holiday_dates(start - timedelta(days=2), end + timedelta(days=2))
    is_holiday = np.array([d.date() in holidays for d in dates])
    is_day_before = np.array([(d.date() + timedelta(days=1)) in holidays for d in dates])
    dow = dates.dayofweek.to_numpy()
    day_of_year = dates.dayofyear.to_numpy()
    trend_years = np.arange(n_days) / 365.25

    rows: list[pd.DataFrame] = []
    for store_id, store_name, region, store_mult in stores:
        for (pid, pname, cat, base, price0, wknd_up, promo_up,
             seas_amp, seas_phase) in products:
            # per-series heterogenity
            series_mult = float(rng.lognormal(mean=0.0, sigma=0.15))
            annual_growth = float(rng.uniform(-0.02, 0.14))
            trend = (1.0 + annual_growth) ** trend_years

            weekly = WEEKLY_BASE[dow].copy()
            weekly = np.where(dow >= 5, weekly * wknd_up, weekly)
            annual = 1.0 + seas_amp * np.sin(2 * np.pi * (day_of_year - seas_phase) / 365.25)
            hol = np.where(is_holiday, CATEGORY_HOLIDAY_UPLIFT[cat],
                           np.where(is_day_before, 1.25, 1.0))

            # slow random-walk price, mean-reverting to base, bounded range
            steps = rng.normal(0, 0.012, n_days)
            walk = np.cumsum(steps)
            walk = walk - np.linspace(walk[0], walk[-1], n_days) * 0.0  # keep simple
            price_factor = np.clip(1.0 + walk - 0.02 * np.cumsum(walk) * 0.0, 0.85, 1.20)
            # gentle revert: pull walk toward 0
            price_factor = 1.0 + (price_factor - 1.0) * 0.7

            promo = (rng.random(n_days) < 0.08).astype(int)
            discount = rng.uniform(0.15, 0.30, n_days)
            price = price0 * price_factor * np.where(promo == 1, 1.0 - discount, 1.0)

            elasticity = CATEGORY_ELASTICITY[cat]
            price_effect = (price0 / (price0 * price_factor)) ** elasticity

            expected = (base * store_mult * series_mult * trend * weekly
                        * annual * hol * price_effect)
            expected = expected * np.where(promo == 1, promo_up, 1.0)

            noise = rng.lognormal(mean=-0.5 * 0.18 ** 2, sigma=0.18, size=n_days)
            units = rng.poisson(np.clip(expected * noise, 0.05, None))
            units = np.where(rng.random(n_days) < 0.01, 0, units)  # occasional stock-out-ish zero

            rows.append(pd.DataFrame({
                "date": dates,
                "store_id": store_id,
                "store_name": store_name,
                "region": region,
                "product_id": pid,
                "product_name": pname,
                "category": cat,
                "units_sold": units.astype(float),
                "price": np.round(price, 2),
                "promo": promo,
            }))

    df = pd.concat(rows, ignore_index=True)

    if messy:
        dup_idx = rng.choice(len(df), size=int(0.002 * len(df)), replace=False)
        df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)
        null_idx = rng.choice(len(df), size=int(0.003 * len(df)), replace=False)
        df.loc[null_idx, "units_sold"] = np.nan
        null_price = rng.choice(len(df), size=int(0.001 * len(df)), replace=False)
        df.loc[null_price, "price"] = np.nan
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return df.sort_values(["date", "store_id", "product_id"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic retail sales dataset.")
    parser.add_argument("--output", default=str(RAW_CSV))
    parser.add_argument("--start", default=str(DATA_START))
    parser.add_argument("--end", default=str(DATA_END))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--messy", action="store_true",
                        help="Inject duplicates and nulls to exercise validation.")
    args = parser.parse_args()

    df = generate_synthetic_dataframe(
        start=date.fromisoformat(args.start),
        end=date.fromisoformat(args.end),
        seed=args.seed,
        messy=args.messy,
    )
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df):,} rows -> {args.output} "
          f"({df['store_id'].nunique()} stores x {df['product_id'].nunique()} products, "
          f"{df['date'].min().date()} .. {df['date'].max().date()})")


if __name__ == "__main__":
    main()
