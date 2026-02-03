[README.md](https://github.com/user-attachments/files/25054313/README.md)
# Energy Forecast

Hybrid demand forecasting (SARIMAX + XGBoost) for AEMO operational demand. Supports **NSW1, QLD1, SA1, TAS1, VIC1**.

**What’s in here:** load merged demand data, train/val/test split, feature prep, SARIMAX + XGBoost, weighted or residual hybrid, and metrics (MAE, RMSE, R², etc.).

## Install

```bash
cd energy-forecast
pip install -e .
# or just deps:
pip install -r requirements.txt
```

## Data

Put your merged CSVs in `data/` with names like `VIC1_merged_demand.csv`, `NSW1_merged_demand.csv`, etc. They need a `date_time` column and `OPERATIONAL_DEMAND`; POE10/50/90 columns are optional.

## Use

**As a package:**

```python
from energy_forecast import load_region_data, split_train_val_test

df = load_region_data("VIC1", data_dir="data")
train, val, test = split_train_val_test(df)
# then build features, fit models, etc. — see notebooks for the full pipeline.
```

**Notebooks:** Start Jupyter from the project root so `data/` is in the right place. In a notebook you can set `DATA_DIR = "data"` and use `load_region_data("VIC1", data_dir=DATA_DIR)`. The `notebooks/` folder has per-region runs and an all-regions parallel example.

## Layout

- `data/` — your `*_merged_demand.csv` files  
- `notebooks/` — Jupyter notebooks  
- `src/energy_forecast/` — data, features, models, hybrid, metrics  
- `tests/` — small tests (e.g. `pytest tests/`)

**Requirements:** Python ≥ 3.8, pandas, numpy, scikit-learn, statsmodels, xgboost, matplotlib.

**License:** MIT — see [LICENSE](LICENSE).
