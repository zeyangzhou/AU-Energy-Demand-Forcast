"""
Energy Forecast — hybrid AEMO demand forecasting (SARIMAX + XGBoost).
Regions: NSW1, QLD1, SA1, TAS1, VIC1.
"""

__version__ = "0.1.0"

from .data import load_region_data, split_train_val_test
from .features import create_sarimax_exog, create_xgboost_features
from .models import fit_sarimax, fit_xgboost_models, predict_sarimax, predict_xgboost
from .hybrid import calculate_hybrid_weights, hybrid_forecast
from .metrics import calculate_all_metrics

__all__ = [
    "__version__",
    "load_region_data",
    "split_train_val_test",
    "create_sarimax_exog",
    "create_xgboost_features",
    "fit_sarimax",
    "fit_xgboost_models",
    "predict_sarimax",
    "predict_xgboost",
    "calculate_hybrid_weights",
    "hybrid_forecast",
    "calculate_all_metrics",
]
