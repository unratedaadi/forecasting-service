"""Streamlit dashboard for the Retail Demand Forecasting Service.

Run from the repository root:

    streamlit run dashboard/app.py

The dashboard talks to the FastAPI service (``FORECAST_API_URL``, default
http://127.0.0.1:8000) and transparently falls back to the on-disk model
bundle / reports if the API is unreachable, so the UI still works while the
API is restarting or retraining.
"""
from __future__ import annotations

import os
import sys
from datetime import timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

from src.config import (
    BACKTEST_CSV,
    CHAMPION_BUNDLE,
    CHAMPION_META_PATH,
    ERRORS_BY_SERIES_CSV,
    ERRORS_BY_STORE_CSV,
    MODEL_COMPARISON_CSV,
    MONITORING_HISTORY_CSV,
    MONITORING_LATEST_JSON,
    PROCESSED_PARQUET,
    VALIDATION_REPORT,
)
from src.predict import forecast_all_series, forecast_series, growth_summary

API_URL = os.environ.get("FORECAST_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Demand Forecasting", page_icon="📈", layout="wide")
st.title("📈 Retail Demand Forecasting")
st.caption("Production-style forecasting system: model comparison vs seasonal baselines, "
           "prediction intervals, drift/accuracy monitoring and retraining alerts.")


# --------------------------------------------------------------------------- #
# Data / API helpers
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=60, show_spinner=False)
def load_features() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_PARQUET)


@st.cache_resource(show_spinner=False)
def load_bundle_cached():
    from src.predict import load_bundle, metas_from_bundle
    if not CHAMPION_BUNDLE.exists():
        return None, {}
    bundle = load_bundle(CHAMPION_BUNDLE)
    return bundle, metas_from_bundle(bundle)


def api_call(method: str, path: str, **kwargs):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=6, **kwargs)
        if r.ok:
            return r.json()
    except requests.RequestException:
        pass
    return None


def read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame()


def read_json(path):
    import json
    if Path(path).exists():
        with open(path) as fh:
            return json.load(fh)
    return {}


bundle, metas = load_bundle_cached()
if not PROCESSED_PARQUET.exists():
    st.error("No processed data found. Run the pipeline first:\n\n"
             "`python scripts/run_pipeline.py`  (real M5 data + training)")
    st.stop()

features = load_features()
features["date"] = pd.to_datetime(features["date"])
comparison = read_csv(MODEL_COMPARISON_CSV)
champion_meta = read_json(CHAMPION_META_PATH)
monitoring = read_json(MONITORING_LATEST_JSON)
api_health = api_call("GET", "/health")
api_online = bool(api_health and api_health.get("model_loaded"))


@st.cache_data(show_spinner="Computing growth leaders…", ttl=300)
def compute_growth(horizon: int) -> pd.DataFrame:
    fc = forecast_all_series(bundle, horizon)
    return growth_summary(fc, features)


# --------------------------------------------------------------------------- #
# Sidebar: series + forecast controls
# --------------------------------------------------------------------------- #
stores = (features[["store_id", "store_name", "region"]].drop_duplicates()
          .sort_values("store_id").reset_index(drop=True))
products = (features[["product_id", "product_name", "category"]].drop_duplicates()
            .sort_values("product_id").reset_index(drop=True))

with st.sidebar:
    st.subheader("Forecast controls")
    store_label = st.selectbox(
        "Store", [f"{r.store_name} ({r.region}) · #{r.store_id}" for r in stores.itertuples()])
    store_id = int(stores.iloc[stores.index[
        [f"{r.store_name} ({r.region}) · #{r.store_id}" for r in stores.itertuples()].index(store_label)]]["store_id"])
    store_products = products  # every store stocks every product in this dataset
    product_label = st.selectbox(
        "Product", [f"{r.product_name} · {r.category} · #{r.product_id}"
                    for r in store_products.itertuples()])
    _labels = [f"{r.product_name} · {r.category} · #{r.product_id}" for r in store_products.itertuples()]
    product_id = int(store_products.iloc[_labels.index(product_label)]["product_id"])
    horizon = st.slider("Forecast horizon (days)", 1, 60, 14)
    promo_weekends = st.checkbox("Assume weekend promotions (price -20%)", value=False)

    st.divider()
    if bundle:
        st.success(f"Model: **{bundle.get('model_name')}**")
        st.write(f"Version: `{bundle.get('version')}`")
        st.write(f"Trained through: {bundle.get('data_through')}")
        metrics = bundle.get("metrics", {})
        if metrics.get("wape") is not None:
            st.metric("Backtest WAPE (28d)", f"{metrics['wape']:.1%}",
                      delta=f"coverage {metrics.get('interval_coverage', 0):.0%}")
    else:
        st.warning("No trained model found. Run `python -m src.train`.")
    st.write(f"API service: {'🟢 online' if api_online else '⚪ offline (local fallback)'}")


# --------------------------------------------------------------------------- #
# Forecast for the selected series (API first, local fallback)
# --------------------------------------------------------------------------- #
series_hist = features[(features.store_id == store_id)
                       & (features.product_id == product_id)].sort_values("date")
last_date = series_hist["date"].max()
future_dates = [last_date + timedelta(days=i + 1) for i in range(horizon)]
promo_dates = [d.date() for d in future_dates if d.dayofweek >= 5] if promo_weekends else []

forecast_df = None
source = "local bundle"
if api_online:
    resp = api_call("POST", "/forecast", json={
        "store_id": store_id, "product_id": product_id, "horizon": horizon,
        "promo_dates": [str(d) for d in promo_dates]})
    if resp and resp.get("forecast"):
        forecast_df = pd.DataFrame(resp["forecast"])
        forecast_df["date"] = pd.to_datetime(forecast_df["date"])
        source = "Forecast API"
if forecast_df is None and bundle and (store_id, product_id) in metas:
    fc = forecast_series(bundle, metas[(store_id, product_id)], horizon,
                         promo_dates=set(promo_dates) or None)
    forecast_df = fc.copy()
    forecast_df["date"] = pd.to_datetime(forecast_df["date"])

if forecast_df is None or forecast_df.empty:
    st.error("Could not produce a forecast — train a model first (`python -m src.train`).")
    st.stop()

selected_names = series_hist.iloc[-1]
st.subheader(f"{selected_names['product_name']} · {selected_names['store_name']} "
             f"({selected_names['region']}) — next {horizon} days")
st.caption(f"Forecast served by: {source} · model `{bundle.get('version') if bundle else 'n/a'}`")

# KPI row
fc_total = forecast_df["prediction"].sum()
recent_actual_total = series_hist.tail(horizon)["units_sold"].sum()
growth_pct = ((fc_total - recent_actual_total) / recent_actual_total * 100
              if recent_actual_total else float("nan"))
champ_wape = champion_meta.get("metrics", {}).get("wape")
seasonal_row = comparison[comparison["model"] == "seasonal_naive"] if not comparison.empty else pd.DataFrame()
beats = (seasonal_row.empty or (champ_wape is not None
                                and champ_wape < float(seasonal_row.iloc[0]["wape"])))
k1, k2, k3, k4 = st.columns(4)
k1.metric("Expected demand (period)", f"{fc_total:,.0f} units")
k2.metric("Average / day", f"{forecast_df['prediction'].mean():,.1f}")
k3.metric("vs last same-length period", f"{growth_pct:+.1f}%")
k4.metric("Champion WAPE vs seasonal-naive",
          f"{champ_wape:.1%}" if champ_wape is not None else "n/a",
          delta="beats baseline ✓" if beats else "⚠ below baseline")

tab_fc, tab_bt, tab_err, tab_growth, tab_model, tab_mon, tab_data = st.tabs(
    ["Forecast", "Actual vs predicted", "Errors", "Growth leaders",
     "Model comparison", "Monitoring", "Data quality"])


def _style_ax(ax):
    ax.grid(True, alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


# --------------------------------------------------------------------------- #
# Tab 1: forecast chart
# --------------------------------------------------------------------------- #
with tab_fc:
    hist_plot = series_hist.tail(240)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(hist_plot["date"], hist_plot["units_sold"], color="#2563eb", lw=1.6,
            label="Historical sales")
    ax.plot(forecast_df["date"], forecast_df["prediction"], color="#dc2626", lw=2,
            marker="o", ms=3, label="Forecast")
    ax.fill_between(forecast_df["date"], forecast_df["lower_bound"],
                    forecast_df["upper_bound"], color="#dc2626", alpha=0.15,
                    label="80% prediction interval")
    ax.axvline(last_date, color="gray", ls="--", lw=1)
    ax.set_ylabel("Units sold")
    ax.legend(frameon=False, loc="upper left")
    _style_ax(ax)
    fig.tight_layout()
    st.pyplot(fig)
    st.dataframe(forecast_df[["date", "prediction", "lower_bound", "upper_bound"]]
                 .assign(date=lambda d: d["date"].dt.date), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- #
# Tab 2: actual vs predicted (backtest)
# --------------------------------------------------------------------------- #
with tab_bt:
    bt = read_csv(BACKTEST_CSV)
    champ_name = champion_meta.get("model_name")
    if not bt.empty and champ_name:
        bt_champ = bt[bt["model"] == champ_name]
        sel = bt_champ[(bt_champ.store_id == store_id) & (bt_champ.product_id == product_id)].copy()
        if not sel.empty:
            sel["date"] = pd.to_datetime(sel["date"])
            fig, ax = plt.subplots(figsize=(11, 4.2))
            ax.plot(sel["date"], sel["actual"], marker="o", ms=3, lw=1.8,
                    color="#2563eb", label="Actual")
            ax.plot(sel["date"], sel["prediction"], marker="o", ms=3, lw=1.8,
                    color="#dc2626", label=f"{champ_name} forecast (recursive)")
            ax.fill_between(sel["date"], sel["lower_bound"], sel["upper_bound"],
                            color="#dc2626", alpha=0.15, label="80% interval")
            ax.set_ylabel("Units sold")
            ax.legend(frameon=False)
            _style_ax(ax)
            fig.tight_layout()
            st.pyplot(fig)
            m = sel["prediction"].sub(sel["actual"]).abs().mean()
            wape_sel = (sel["prediction"] - sel["actual"]).abs().sum() / max(sel["actual"].sum(), 1e-9)
            st.write(f"Selected series backtest (last 28 days, recursive): "
                     f"**MAE {m:.1f} units · WAPE {wape_sel:.1%}**")
        else:
            st.info("No backtest rows for this series.")
    else:
        st.info("No backtest report yet — run training to generate one.")

# --------------------------------------------------------------------------- #
# Tab 3: errors by store / product
# --------------------------------------------------------------------------- #
with tab_err:
    errs = read_csv(ERRORS_BY_SERIES_CSV)
    err_store = read_csv(ERRORS_BY_STORE_CSV)
    if not errs.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Mean WAPE by store")
            fig, ax = plt.subplots(figsize=(5.5, 3.4))
            ax.barh(err_store["store_name"], err_store["wape"] * 100, color="#2563eb")
            ax.set_xlabel("WAPE %")
            _style_ax(ax)
            fig.tight_layout()
            st.pyplot(fig)
        with c2:
            by_cat = errs.groupby("category")["wape"].mean().sort_values()
            st.caption("Mean WAPE by category")
            fig, ax = plt.subplots(figsize=(5.5, 3.4))
            ax.barh(by_cat.index, by_cat.values * 100, color="#7c3aed")
            ax.set_xlabel("WAPE %")
            _style_ax(ax)
            fig.tight_layout()
            st.pyplot(fig)

        st.caption("WAPE heatmap — store × product (darker = worse)")
        pivot = errs.pivot_table(index="store_name", columns="product_name",
                                 values="wape", aggfunc="mean")
        pivot = pivot.reindex(sorted(pivot.index))
        fig, ax = plt.subplots(figsize=(11, 3.6))
        im = ax.imshow(pivot.values * 100, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(pivot.index)), pivot.index)
        fig.colorbar(im, ax=ax, label="WAPE %")
        fig.tight_layout()
        st.pyplot(fig)
        st.dataframe(errs.sort_values("wape", ascending=False)
                     .head(15), hide_index=True, width="stretch")
    else:
        st.info("No error report yet — run training.")

# --------------------------------------------------------------------------- #
# Tab 4: growth leaders
# --------------------------------------------------------------------------- #
with tab_growth:
    horizon_g = 30
    growth = compute_growth(horizon_g)
    st.caption(f"Expected demand growth: forecast next {horizon_g}d vs actual last {horizon_g}d, per series.")
    top = growth.head(15)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    colors = ["#16a34a" if v >= 0 else "#dc2626" for v in top["growth_pct"]]
    ax.barh([f"{r.store_name} · {r.product_name}" for r in top.itertuples()][::-1],
            top["growth_pct"].values[::-1], color=colors[::-1])
    ax.set_xlabel("Expected growth %")
    ax.axvline(0, color="gray", lw=1)
    _style_ax(ax)
    fig.tight_layout()
    st.pyplot(fig)
    st.dataframe(top[["store_name", "region", "product_name", "category",
                      "actual_last_period", "forecast_next_period", "growth_pct"]],
                 hide_index=True, width="stretch")

# --------------------------------------------------------------------------- #
# Tab 5: model comparison
# --------------------------------------------------------------------------- #
with tab_model:
    if not comparison.empty:
        st.caption("Recursive 28-day backtest on a common origin — the honest test of "
                   "whether ML beats a seasonal-naive baseline.")
        fig, ax = plt.subplots(figsize=(9, 3.8))
        comp_sorted = comparison.sort_values("wape")
        colors = ["#94a3b8" if b else "#2563eb" for b in comp_sorted["is_baseline"]]
        ax.barh(comp_sorted["model"], comp_sorted["wape"] * 100, color=colors)
        for i, (v, b) in enumerate(zip(comp_sorted["wape"], comp_sorted["is_baseline"])):
            ax.text(v * 100 + 0.4, i, f"{v:.1%}" + (" (baseline)" if b else ""), va="center", fontsize=9)
        ax.set_xlabel("WAPE % (lower is better)")
        ax.set_xlim(0, max(comp_sorted["wape"]) * 100 * 1.25)
        _style_ax(ax)
        fig.tight_layout()
        st.pyplot(fig)
        disp = comparison.copy()
        disp["wape"] = (disp["wape"] * 100).round(1)
        disp = disp.rename(columns={"wape": "WAPE %"})
        st.dataframe(disp, hide_index=True, width="stretch")
        if champ_wape is not None and not seasonal_row.empty:
            if beats:
                st.success(f"✅ The ML champion ({champion_meta.get('model_name')}) beats the "
                           f"seasonal-naive baseline: WAPE {champ_wape:.1%} vs "
                           f"{float(seasonal_row.iloc[0]['wape']):.1%}.")
            else:
                st.error("⚠️ The champion does NOT beat seasonal-naive — retraining/investigation advised.")
    else:
        st.info("No model comparison yet — run training.")

# --------------------------------------------------------------------------- #
# Tab 6: monitoring
# --------------------------------------------------------------------------- #
with tab_mon:
    rec = monitoring.get("retraining_recommendation", {})
    if rec.get("recommended"):
        st.error("🔁 Retraining recommended: " + "; ".join(rec.get("reasons", [])))
    elif monitoring:
        st.success("✅ No retraining trigger: recent WAPE and drift are within thresholds.")
    for alert in monitoring.get("alerts", []):
        sev = alert.get("severity", "info")
        msg = alert.get("message", "")
        (st.error if sev in ("high", "critical") else st.warning)(msg)

    c1, c2, c3 = st.columns(3)
    c1.metric("Recent backtest WAPE",
              f"{monitoring['wape']:.1%}" if monitoring.get("wape") is not None else "n/a",
              delta=f"threshold {monitoring.get('wape_threshold', 0.3):.0%}")
    c2.metric("Seasonal-naive WAPE",
              f"{monitoring['baseline_wape']:.1%}" if monitoring.get("baseline_wape") else "n/a")
    drift = monitoring.get("drift", [])
    max_psi = max([d["psi"] for d in drift if d["psi"] is not None], default=None)
    c3.metric("Max feature PSI (drift)", f"{max_psi:.3f}" if max_psi is not None else "n/a",
              delta="significant > 0.25" if max_psi is not None and max_psi > 0.25 else "stable")

    if drift:
        st.caption("Population Stability Index per feature (reference = training window, "
                   "current = last 28 days)")
        ddf = pd.DataFrame(drift)
        fig, ax = plt.subplots(figsize=(9, 3.6))
        ax.barh(ddf["feature"], ddf["psi"], color="#2563eb")
        ax.axvline(0.10, color="#f59e0b", ls="--", lw=1.2, label="moderate (0.10)")
        ax.axvline(0.25, color="#dc2626", ls="--", lw=1.2, label="significant (0.25)")
        ax.set_xlabel("PSI")
        ax.legend(frameon=False)
        _style_ax(ax)
        fig.tight_layout()
        st.pyplot(fig)
        st.dataframe(ddf, hide_index=True, width="stretch")

    hist_mon = read_csv(MONITORING_HISTORY_CSV)
    if not hist_mon.empty and len(hist_mon) > 1:
        st.caption("WAPE over monitoring snapshots")
        st.line_chart(hist_mon.set_index("generated_at")[["wape"]])
    if not monitoring.get("missing_features"):
        st.write("Missing features in recent window: **none**")
    else:
        st.write(f"Missing features: `{monitoring['missing_features']}`")

    api_metrics = api_call("GET", "/metrics") if api_online else None
    if api_metrics and api_metrics.get("api"):
        a = api_metrics["api"]
        st.caption("API health (live, from FastAPI middleware counters)")
        ac1, ac2, ac3, ac4 = st.columns(4)
        ac1.metric("Requests", a["requests_total"])
        ac2.metric("Error rate", f"{a['error_rate']:.1%}")
        ac3.metric("Latency p50", f"{a['latency_p50_ms']} ms" if a["latency_p50_ms"] else "n/a")
        ac4.metric("Latency p95", f"{a['latency_p95_ms']} ms" if a["latency_p95_ms"] else "n/a")

# --------------------------------------------------------------------------- #
# Tab 7: data quality
# --------------------------------------------------------------------------- #
with tab_data:
    val = read_json(VALIDATION_REPORT)
    rep = val.get("report", {})
    if rep:
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Raw rows", f"{rep.get('row_count', 0):,}")
        v2.metric("Series (store×product)", rep.get("series_count", "n/a"))
        v3.metric("Duplicate keys", rep.get("duplicate_keys", 0))
        v4.metric("Quality score", f"{rep.get('quality_score', 0):.3f}")
        st.write(f"Date range: **{rep.get('date_min')} → {rep.get('date_max')}**")
        if rep.get("issues"):
            st.caption("Issues found in the raw extract")
            for issue in rep["issues"]:
                st.write(f"- {issue}")
        else:
            st.write("No data-quality issues found in the raw extract.")
        actions = val.get("cleaning_actions", [])
        if actions:
            st.caption("Cleaning actions applied")
            for a in actions:
                st.write(f"- {a}")
    st.caption("Processed feature sample (leakage-safe: features for day t use only data before t)")
    cols = ["date", "store_id", "product_id", "units_sold", "sales_lag_1", "sales_lag_7",
            "sales_lag_28", "roll7_mean", "roll30_mean", "price", "promo", "is_weekend", "is_holiday"]
    st.dataframe(features[cols].head(50), hide_index=True, width="stretch")
