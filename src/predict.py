"""Load the complete fitted model pipeline and predict from raw features."""

from functools import lru_cache
from pathlib import Path

import pandas as pd

from preprocess import FEATURE_COLS
from utils import load_object

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "house_pipeline.joblib"


@lru_cache(maxsize=1)
def _load_pipeline(path, revision):
    # The modification time invalidates the cache when training replaces the file.
    return load_object(path)


def get_pipeline():
    path = Path(MODEL_PATH)
    return _load_pipeline(path, path.stat().st_mtime_ns)


def build_input_row(
    longitude, latitude, housing_median_age, total_rooms, total_bedrooms,
    population, households, median_income, ocean_proximity,
):
    """Keep raw inputs; use exactly the same fitted transformer as training."""
    return pd.DataFrame([{
        "longitude": longitude, "latitude": latitude,
        "housing_median_age": housing_median_age, "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms, "population": population,
        "households": households, "median_income": median_income,
        "ocean_proximity": ocean_proximity,
    }], columns=FEATURE_COLS)


def predict_price(
    longitude, latitude, housing_median_age, total_rooms, total_bedrooms,
    population, households, median_income, ocean_proximity,
):
    row = build_input_row(
        longitude, latitude, housing_median_age, total_rooms, total_bedrooms,
        population, households, median_income, ocean_proximity,
    )
    return float(get_pipeline().predict(row)[0])


if __name__ == "__main__":
    price = predict_price(-122.23, 37.88, 41, 880, 129, 322, 126, 8.3252, "NEAR BAY")
    print(f"Predicted median house value: ${price:,.2f}")
