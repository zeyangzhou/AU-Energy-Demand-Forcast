"""
Evaluation metrics.
"""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict


def calculate_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Compute MAE, RMSE, R², NRMSE, MAPE. NaNs are ignored.
    """
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if len(y_true) == 0:
        return {
            "MAE": np.nan,
            "RMSE": np.nan,
            "R2": np.nan,
            "NRMSE": np.nan,
            "MAPE": np.nan,
        }
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    y_range = y_true.max() - y_true.min()
    nrmse = rmse / y_range if y_range > 0 else 0.0
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "NRMSE": nrmse,
        "MAPE": mape,
    }
