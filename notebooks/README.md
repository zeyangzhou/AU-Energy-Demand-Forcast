# Notebooks

Per-region improved forecasts and an all-regions parallel run.

**Data:** Put your `*_merged_demand.csv` files in the project’s `data/` folder (one level up from here).

**Running:** Start Jupyter from the project root (`energy-forecast`). If the notebook expects CSVs in the current directory, either set the working directory to `data` or point it at the data folder, e.g.:

```python
from energy_forecast import load_region_data, split_train_val_test
df = load_region_data("VIC1", data_dir="../data")
train, val, test = split_train_val_test(df)
```

If you’ve installed the package (`pip install -e .` from the project root), that snippet will load from `data/` without changing the working directory.
