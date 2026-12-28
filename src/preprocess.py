"""Raw feature selection and a preprocessing pipeline fitted on training rows."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

TARGET_COL = "median_house_value"
CATEGORICAL_COL = "ocean_proximity"
CATEGORY_VALUES = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
NUMERIC_COLS = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
]
FEATURE_COLS = NUMERIC_COLS + [CATEGORICAL_COL]


def load_data(path="data/housing.csv"):
    return pd.read_csv(path)


def prepare_features_target(df):
    """Select columns only; don't learn statistics before the split."""
    return df[FEATURE_COLS].copy(), df[TARGET_COL].copy()


def build_preprocessor():
    """Return an unfitted transformer; the model pipeline fits it on X_train."""
    return ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC_COLS),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), [CATEGORICAL_COL]),
    ])
