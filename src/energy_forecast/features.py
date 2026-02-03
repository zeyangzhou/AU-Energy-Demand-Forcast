"""
Feature engineering: SARIMAX exogenous variables and XGBoost features.
"""
import pandas as pd
import numpy as np
from typing import List, Optional

# SARIMAX exogenous columns (without POE)
SARIMAX_EXOG_BASE = [
    "hour",
    "dayofweek",
    "is_weekend",
    "lag_1",
    "lag_48",
    "lag_336",
    "roll_mean_3",
    "roll_mean_6",
    "roll_mean_12",
    "roll_var_12",
]
POE_COLS = ["OPERATIONAL_DEMAND_POE10", "OPERATIONAL_DEMAND_POE50", "OPERATIONAL_DEMAND_POE90"]

# XGBoost feature columns
XGBOOST_FEATURE_COLS = [
    "hour",
    "dayofweek",
    "dayofmonth",
    "month",
    "is_weekend",
    "is_peak_hour",
    "is_night",
    "lag_1",
    "lag_2",
    "lag_48",
    "lag_96",
    "roll_mean_3",
    "roll_mean_6",
    "roll_mean_12",
    "roll_std_12",
]


def create_sarimax_exog(
    df: pd.DataFrame,
    historical_data: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Build exogenous variables for SARIMAX (time, lags, rolling stats, POE, etc.).
    """
    df = df.copy()
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

    if historical_data is not None:
        combined = pd.concat(
            [historical_data[["OPERATIONAL_DEMAND"]], df[["OPERATIONAL_DEMAND"]]]
        )
    else:
        combined = df[["OPERATIONAL_DEMAND"]]

    lag_1 = combined["OPERATIONAL_DEMAND"].shift(1)
    lag_48 = combined["OPERATIONAL_DEMAND"].shift(48)
    lag_336 = combined["OPERATIONAL_DEMAND"].shift(336)
    roll_mean_3 = combined["OPERATIONAL_DEMAND"].rolling(window=3, min_periods=1).mean()
    roll_mean_6 = combined["OPERATIONAL_DEMAND"].rolling(window=6, min_periods=1).mean()
    roll_mean_12 = combined["OPERATIONAL_DEMAND"].rolling(window=12, min_periods=1).mean()
    roll_var_12 = combined["OPERATIONAL_DEMAND"].rolling(window=12, min_periods=1).var()

    if historical_data is not None:
        hist_len = len(historical_data)
        df["lag_1"] = lag_1.iloc[hist_len:].values
        df["lag_48"] = lag_48.iloc[hist_len:].values
        df["lag_336"] = lag_336.iloc[hist_len:].values
        df["roll_mean_3"] = roll_mean_3.iloc[hist_len:].values
        df["roll_mean_6"] = roll_mean_6.iloc[hist_len:].values
        df["roll_mean_12"] = roll_mean_12.iloc[hist_len:].values
        df["roll_var_12"] = roll_var_12.iloc[hist_len:].values
    else:
        df["lag_1"] = lag_1
        df["lag_48"] = lag_48
        df["lag_336"] = lag_336
        df["roll_mean_3"] = roll_mean_3
        df["roll_mean_6"] = roll_mean_6
        df["roll_mean_12"] = roll_mean_12
        df["roll_var_12"] = roll_var_12

    lag_cols = [
        "lag_1", "lag_48", "lag_336",
        "roll_mean_3", "roll_mean_6", "roll_mean_12", "roll_var_12",
    ]
    for col in lag_cols:
        if col in df.columns:
            df[col] = df[col].ffill().bfill().fillna(df["OPERATIONAL_DEMAND"].mean())

    for col in POE_COLS:
        if col in df.columns:
            df[col] = df[col].ffill().bfill()

    return df


def get_sarimax_exog_columns(df: pd.DataFrame) -> List[str]:
    """Return the list of exogenous column names that exist in df (including POE)."""
    exog_vars = list(SARIMAX_EXOG_BASE)
    for col in POE_COLS:
        if col in df.columns:
            exog_vars.append(col)
    return [c for c in exog_vars if c in df.columns]


def create_xgboost_features(
    df: pd.DataFrame,
    historical_data: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Build features for XGBoost (time, lags, rolling stats, etc.).
    """
    df = df.copy()
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["dayofmonth"] = df.index.day
    df["month"] = df.index.month
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    df["is_peak_hour"] = df["hour"].isin([7, 8, 9, 17, 18, 19, 20]).astype(int)
    df["is_night"] = df["hour"].isin([0, 1, 2, 3, 4, 5, 6]).astype(int)

    if historical_data is not None:
        combined = pd.concat(
            [historical_data[["OPERATIONAL_DEMAND"]], df[["OPERATIONAL_DEMAND"]]]
        )
    else:
        combined = df[["OPERATIONAL_DEMAND"]]

    lag_1 = combined["OPERATIONAL_DEMAND"].shift(1)
    lag_2 = combined["OPERATIONAL_DEMAND"].shift(2)
    lag_48 = combined["OPERATIONAL_DEMAND"].shift(48)
    lag_96 = combined["OPERATIONAL_DEMAND"].shift(96)
    roll_mean_3 = combined["OPERATIONAL_DEMAND"].rolling(window=3, min_periods=1).mean()
    roll_mean_6 = combined["OPERATIONAL_DEMAND"].rolling(window=6, min_periods=1).mean()
    roll_mean_12 = combined["OPERATIONAL_DEMAND"].rolling(window=12, min_periods=1).mean()
    roll_std_12 = combined["OPERATIONAL_DEMAND"].rolling(window=12, min_periods=1).std()

    if historical_data is not None:
        hist_len = len(historical_data)
        df["lag_1"] = lag_1.iloc[hist_len:].values
        df["lag_2"] = lag_2.iloc[hist_len:].values
        df["lag_48"] = lag_48.iloc[hist_len:].values
        df["lag_96"] = lag_96.iloc[hist_len:].values
        df["roll_mean_3"] = roll_mean_3.iloc[hist_len:].values
        df["roll_mean_6"] = roll_mean_6.iloc[hist_len:].values
        df["roll_mean_12"] = roll_mean_12.iloc[hist_len:].values
        df["roll_std_12"] = roll_std_12.iloc[hist_len:].values
    else:
        df["lag_1"] = lag_1
        df["lag_2"] = lag_2
        df["lag_48"] = lag_48
        df["lag_96"] = lag_96
        df["roll_mean_3"] = roll_mean_3
        df["roll_mean_6"] = roll_mean_6
        df["roll_mean_12"] = roll_mean_12
        df["roll_std_12"] = roll_std_12

    lag_cols = [
        "lag_1", "lag_2", "lag_48", "lag_96",
        "roll_mean_3", "roll_mean_6", "roll_mean_12", "roll_std_12",
    ]
    for col in lag_cols:
        if col in df.columns:
            df[col] = df[col].ffill().bfill().fillna(df["OPERATIONAL_DEMAND"].mean())

    return df
