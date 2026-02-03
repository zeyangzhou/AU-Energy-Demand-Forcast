"""
SARIMAX and XGBoost model fitting and prediction.
"""
import numpy as np
import pandas as pd
from typing import Tuple, List, Any, Optional
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResults
from xgboost import XGBRegressor


# Default SARIMAX hyperparameters (aligned with NSW1 best in notebooks)
DEFAULT_SARIMAX_ORDER = (2, 0, 2)
DEFAULT_SARIMAX_SEASONAL_ORDER = (1, 1, 1, 48)


def fit_sarimax(
    y: pd.Series,
    exog: np.ndarray,
    order: Tuple[int, int, int] = DEFAULT_SARIMAX_ORDER,
    seasonal_order: Tuple[int, int, int, int] = DEFAULT_SARIMAX_SEASONAL_ORDER,
    maxiter: int = 100,
    random_state: Optional[int] = None,
) -> SARIMAXResults:
    """Fit a SARIMAX model."""
    if random_state is not None:
        np.random.seed(random_state)
    model = SARIMAX(
        y,
        exog=exog,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False, maxiter=maxiter)


def predict_sarimax(
    result: SARIMAXResults,
    steps: int,
    exog: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Multi-step SARIMAX forecast."""
    f = result.get_forecast(steps=steps, exog=exog)
    return f.predicted_mean.values


def fit_xgboost_models(
    X_train: pd.DataFrame,
    y_demand: pd.Series,
    y_residual: pd.Series,
    n_estimators: int = 200,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    random_state: int = 42,
) -> Tuple[XGBRegressor, XGBRegressor]:
    """
    Train two XGBoost models: one for direct demand, one for SARIMAX residuals.
    Returns (xgb_direct_model, xgb_residual_model).
    """
    common = dict(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        random_state=random_state,
        n_jobs=-1,
    )
    xgb_direct = XGBRegressor(**common)
    xgb_direct.fit(X_train, y_demand)
    xgb_residual = XGBRegressor(**common)
    xgb_residual.fit(X_train, y_residual)
    return xgb_direct, xgb_residual


def predict_xgboost(
    xgb_direct: XGBRegressor,
    xgb_residual: XGBRegressor,
    X: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (direct demand predictions, residual predictions)."""
    X = X[feature_cols]
    return xgb_direct.predict(X), xgb_residual.predict(X)
