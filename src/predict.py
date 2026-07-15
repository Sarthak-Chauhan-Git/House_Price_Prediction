"""
predict.py
----------
Load the trained model + scaler and expose a simple `predict_price()` function
that takes raw house feature values and returns a predicted median house value.

Used by app.py (Streamlit UI) and can also be run standalone for a quick test:
    python src/predict.py
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from preprocess import get_feature_columns, apply_scaler, CATEGORY_VALUES, NUMERIC_COLS
from utils import load_object

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "house_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "scaler.pkl")

_model = None
_scaler = None


def _get_model_and_scaler():
    """Lazy-load the model and scaler once, then cache them."""
    global _model, _scaler
    if _model is None:
        _model = load_object(MODEL_PATH)
    if _scaler is None:
        _scaler = load_object(SCALER_PATH)
    return _model, _scaler


def build_input_row(
    longitude,
    latitude,
    housing_median_age,
    total_rooms,
    total_bedrooms,
    population,
    households,
    median_income,
    ocean_proximity,
):
    """Build a single-row DataFrame matching the model's expected feature layout."""
    row = {
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
    }
    for cat in CATEGORY_VALUES:
        row[cat] = 1 if cat == ocean_proximity else 0

    df = pd.DataFrame([row])
    return df[get_feature_columns()]


def predict_price(
    longitude,
    latitude,
    housing_median_age,
    total_rooms,
    total_bedrooms,
    population,
    households,
    median_income,
    ocean_proximity,
):
    """Predict median house value for a single set of inputs. Returns a float."""
    model, scaler = _get_model_and_scaler()

    X = build_input_row(
        longitude,
        latitude,
        housing_median_age,
        total_rooms,
        total_bedrooms,
        population,
        households,
        median_income,
        ocean_proximity,
    )
    X_scaled = apply_scaler(X, scaler)
    prediction = model.predict(X_scaled)[0]
    return float(prediction)


if __name__ == "__main__":
    # Quick manual smoke test
    example = dict(
        longitude=-122.23,
        latitude=37.88,
        housing_median_age=41,
        total_rooms=880,
        total_bedrooms=129,
        population=322,
        households=126,
        median_income=8.3252,
        ocean_proximity="NEAR BAY",
    )
    price = predict_price(**example)
    print(f"Predicted median house value: ${price:,.2f}")
