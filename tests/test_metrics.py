"""Unit tests for metrics."""
import numpy as np
import pytest
from energy_forecast.metrics import calculate_all_metrics


def test_calculate_all_metrics_perfect():
    y = np.array([1.0, 2.0, 3.0])
    m = calculate_all_metrics(y, y)
    assert m["MAE"] == 0.0
    assert m["RMSE"] == 0.0
    assert m["R2"] == 1.0
    assert m["MAPE"] == 0.0


def test_calculate_all_metrics_with_nan():
    y_true = np.array([1.0, 2.0, np.nan, 4.0])
    y_pred = np.array([1.1, 2.2, 3.3, 4.4])
    m = calculate_all_metrics(y_true, y_pred)
    assert m["MAE"] == pytest.approx(0.2333, rel=0.01)  # (0.1+0.2+0.4)/3
    assert not np.isnan(m["R2"])


def test_calculate_all_metrics_empty_after_nan_strip():
    y_true = np.array([np.nan])
    y_pred = np.array([1.0])
    m = calculate_all_metrics(y_true, y_pred)
    assert np.isnan(m["MAE"])
