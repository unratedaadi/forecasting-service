"""Model definitions behind one uniform interface.

Every candidate — statistical baseline or ML regressor — exposes the same
contract: ``predict_batch(feature_df) -> predictions`` where the feature row
describes the target day from information available before it. That uniformity
is what lets a single recursive multi-step forecaster drive baselines and ML
models alike during backtesting and serving:

* last-value baseline        -> prediction = sales_lag_1
* seasonal-naive (lag 7)     -> prediction = sales_lag_7 (recursion repeats
                                last week's pattern)
* moving average (30d)       -> prediction = roll30_mean
* LightGBM / RF / HistGB     -> learned function of all features

Optional extras (``pip install .[advanced]``) add Prophet, statsmodels
SARIMA and XGBoost; they are per-series univariate models and are documented
in the README rather than part of the default global-model comparison.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS

BASELINE_MODELS = ["last_value", "seasonal_naive", "moving_average"]
ML_MODELS = ["lightgbm", "hist_gradient_boosting", "random_forest"]
ALL_MODELS = ML_MODELS + BASELINE_MODELS

DEFAULT_PARAMS = {
    "lightgbm": {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 63,
                 "min_child_samples": 20, "subsample": 0.9, "subsample_freq": 1,
                 "colsample_bytree": 0.9, "reg_lambda": 1.0, "random_state": 42},
    "hist_gradient_boosting": {"max_iter": 400, "learning_rate": 0.06,
                               "max_leaf_nodes": 63, "min_samples_leaf": 20,
                               "l2_regularization": 0.1, "random_state": 42},
    # Depth/leaf caps keep the forest sizeable-but-trainable on 100k+ row panels.
    "random_forest": {"n_estimators": 120, "max_depth": 18, "max_features": 0.6,
                      "min_samples_leaf": 5, "n_jobs": -1, "random_state": 42},
}


def is_baseline(name: str) -> bool:
    return name in BASELINE_MODELS


def effective_params(name: str, overrides: dict | None = None) -> dict:
    params = dict(DEFAULT_PARAMS.get(name, {}))
    if overrides:
        params.update(overrides)
    return params


def build_model(name: str, params: dict | None = None):
    """Construct an unfitted estimator for an ML model name."""
    params = effective_params(name, params)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(verbose=-1, n_jobs=-1, **params)
    if name == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingRegressor
        cat_idx = [FEATURE_COLUMNS.index(c) for c in CATEGORICAL_FEATURES]
        return HistGradientBoostingRegressor(categorical_features=cat_idx, **params)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**params)
    raise ValueError(f"Unknown ML model '{name}'. Expected one of {ML_MODELS}")


def categorical_universes(X: pd.DataFrame) -> dict[str, list[int]]:
    """Category universes for LightGBM so train/predict categorical codes align."""
    return {c: list(range(int(X[c].max()) + 1)) if len(X) else [0]
            for c in CATEGORICAL_FEATURES if c in X.columns}


def prepare_X(model_name: str, X: pd.DataFrame,
              universes: dict | None = None) -> pd.DataFrame | np.ndarray:
    X = X.copy()
    for col in FEATURE_COLUMNS:
        if col not in X.columns:
            X[col] = 0.0
    X = X[FEATURE_COLUMNS]
    if model_name == "lightgbm":
        for col in CATEGORICAL_FEATURES:
            if universes and col in universes:
                X[col] = pd.Categorical(X[col].astype(int), categories=universes[col])
            else:
                X[col] = X[col].astype(int).astype("category")
        return X
    return X.to_numpy(dtype=float)


def fit_model(name: str, X: pd.DataFrame, y, params: dict | None = None):
    """Fit an ML model. Baselines are stateless and return None."""
    if is_baseline(name):
        return None
    est = build_model(name, params)
    est.fit(prepare_X(name, X), np.asarray(y, dtype=float))
    return est


def predict_batch(model_name: str, estimator, X: pd.DataFrame,
                  universes: dict | None = None) -> np.ndarray:
    """Predict from a feature frame. This is the uniform model contract."""
    if model_name == "last_value":
        return X["sales_lag_1"].to_numpy(dtype=float)
    if model_name == "seasonal_naive":
        return X["sales_lag_7"].to_numpy(dtype=float)
    if model_name == "moving_average":
        return X["roll30_mean"].to_numpy(dtype=float)
    if estimator is None:
        raise ValueError(f"Model '{model_name}' has no fitted estimator")
    preds = estimator.predict(prepare_X(model_name, X, universes))
    return np.asarray(preds, dtype=float)
