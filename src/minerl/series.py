"""Loaders for real price and rain series fetched by scripts/fetch_*.py."""
import numpy as np
import pandas as pd


def load_price_series(csv_path, shifts_per_month=60):
    """Monthly prices -> one value per shift by linear interpolation (so one value per half day)."""
    df = pd.read_csv(csv_path)
    monthly = df["price"].to_numpy(dtype=float)
    x = np.arange(len(monthly))
    xi = np.linspace(0, len(monthly) - 1, (len(monthly) - 1) * shifts_per_month + 1)
    return np.interp(xi, x, monthly)


def load_rain_series(csv_path):
    return pd.read_csv(csv_path)["rain_mm"].to_numpy(dtype=float)
