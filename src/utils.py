"""
utils.py
--------
Small shared helpers: model/scaler persistence and evaluation metrics.
"""

import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np


def save_object(obj, path):
    """Save any Python object (model, scaler, etc.) to disk with joblib."""
    joblib.dump(obj, path)
    print(f"Saved -> {path}")


def load_object(path):
    """Load a joblib-pickled object from disk."""
    return joblib.load(path)


def evaluate_regression(y_true, y_pred):
    """Return a dict of common regression metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def print_metrics(metrics: dict, label: str = "Model"):
    print(f"\n--- {label} performance ---")
    for name, value in metrics.items():
        print(f"{name}: {value:,.4f}")
