"""
Hybrid forecasting: weight calculation and combination.
"""
import numpy as np
import pandas as pd
from typing import Tuple


def calculate_hybrid_weights(
    sarimax_pred: np.ndarray,
    xgb_pred: np.ndarray,
    actual: np.ndarray,
    residual_pred: np.ndarray = None,
) -> Tuple[float, float]:
    """
    Compute SARIMAX and XGBoost weights using inverse-MAE on validation set.
    Returns (w_sarimax, w_xgb).
    """
    sarimax_mae = np.mean(np.abs(actual - sarimax_pred))
    xgb_mae = np.mean(np.abs(actual - xgb_pred))
    if residual_pred is not None:
        sarimax_residual_mae = np.mean(
            np.abs(actual - (sarimax_pred + residual_pred))
        )
        sarimax_mae = min(sarimax_mae, sarimax_residual_mae)
    total_inv = 1.0 / sarimax_mae + 1.0 / xgb_mae
    w_sarimax = (1.0 / sarimax_mae) / total_inv
    w_xgb = (1.0 / xgb_mae) / total_inv
    return w_sarimax, w_xgb


def hybrid_forecast(
    sarimax_pred: np.ndarray,
    xgb_pred: np.ndarray,
    w_sarimax: float,
    w_xgb: float,
) -> np.ndarray:
    """Weighted combination of SARIMAX and XGBoost predictions."""
    return w_sarimax * sarimax_pred + w_xgb * xgb_pred


def hybrid_residual_forecast(
    sarimax_pred: np.ndarray,
    residual_pred: np.ndarray,
) -> np.ndarray:
    """SARIMAX + residual prediction (XGBoost predicts the residual)."""
    return sarimax_pred + residual_pred
