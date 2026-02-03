"""
Data loading and train/val/test split.
"""
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional


def load_region_data(
    region: str,
    data_dir: Optional[str] = None,
    start_date: str = "2024-01-01",
) -> pd.DataFrame:
    """
    Load merged demand data for a region.

    Parameters
    ----------
    region : str
        Region code, e.g. 'VIC1', 'NSW1', 'QLD1', 'SA1', 'TAS1'
    data_dir : str, optional
        Directory containing the CSV; default is current working directory
    start_date : str
        Only keep data from this date onward

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by date_time with OPERATIONAL_DEMAND and related columns
    """
    if data_dir is None:
        data_dir = Path.cwd()
    path = Path(data_dir) / f"{region}_merged_demand.csv"
    df = pd.read_csv(path, parse_dates=["date_time"])
    df = df.sort_values("date_time")
    df.set_index("date_time", inplace=True)
    df = df[df.index >= start_date].copy()
    df = df.dropna(subset=["OPERATIONAL_DEMAND"])
    return df


def split_train_val_test(
    df: pd.DataFrame,
    train_end: str = "2024-04-30 23:30:00",
    val_start: str = "2024-05-01 00:00:00",
    val_end: str = "2024-05-31 23:30:00",
    test_days: int = 7,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split into train / validation / test by time.

    - Train: from index min through train_end
    - Validation: val_start through val_end
    - Test: last test_days of the data

    Parameters
    ----------
    df : pd.DataFrame
        Demand data indexed by datetime
    train_end : str
        End of training period
    val_start, val_end : str
        Start and end of validation period
    test_days : int
        Number of days for test set (taken from the end of the data)

    Returns
    -------
    train_data, val_data, test_data : pd.DataFrame
    """
    train_start = df.index.min()
    train_data = df.loc[train_start:train_end].copy()
    val_data = df.loc[val_start:val_end].copy()

    test_end = df.index.max()
    test_start = test_end - pd.Timedelta(days=test_days)
    if test_start <= pd.Timestamp(val_end):
        test_start = pd.Timestamp(val_end) + pd.Timedelta(days=1)
        test_end = test_start + pd.Timedelta(days=test_days)
    test_data = df.loc[test_start:test_end].copy()

    return train_data, val_data, test_data
