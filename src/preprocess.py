"""
preprocess.py
-------------
Data loading and preprocessing utilities for the House Price Predictor.

Handles:
- Loading the raw CSV
- Missing value imputation
- One-hot encoding of the categorical `ocean_proximity` column
- Feature scaling
- Train/test split

These functions are shared by train.py (fit + save) and predict.py (load + transform).
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_COL = "median_house_value"
CATEGORICAL_COL = "ocean_proximity"

# The final feature order the model expects. Kept explicit (rather than
# inferred at runtime) so predict.py can build a matching row from user input.
CATEGORY_VALUES = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]

NUMERIC_COLS = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]


def load_data(path="data/housing.csv"):
    """Load the raw housing CSV into a DataFrame."""
    return pd.read_csv(path)


def clean_data(df):
    """Impute missing values. `total_bedrooms` is the only column with NaNs."""
    df = df.copy()
    df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())
    return df


def encode_categorical(df):
    """One-hot encode ocean_proximity into fixed, ordered dummy columns."""
    df = df.copy()
    dummies = pd.get_dummies(df[CATEGORICAL_COL])
    # Ensure every category column exists (even if missing in this slice of data)
    for cat in CATEGORY_VALUES:
        if cat not in dummies.columns:
            dummies[cat] = 0
    dummies = dummies[CATEGORY_VALUES]
    df = pd.concat([df.drop(columns=[CATEGORICAL_COL]), dummies], axis=1)
    return df


def get_feature_columns():
    """Full ordered list of feature columns the model is trained on."""
    return NUMERIC_COLS + CATEGORY_VALUES


def prepare_features_target(df):
    """Run the full pipeline (clean + encode) and split into X, y."""
    df = clean_data(df)
    df = encode_categorical(df)
    X = df[get_feature_columns()]
    y = df[TARGET_COL]
    return X, y


def fit_scaler(X_train):
    """Fit a StandardScaler on numeric columns only (dummies stay 0/1)."""
    scaler = StandardScaler()
    scaler.fit(X_train[NUMERIC_COLS])
    return scaler


def apply_scaler(X, scaler):
    """Apply a fitted scaler to the numeric columns of X, leaving dummies untouched."""
    X = X.copy()
    X[NUMERIC_COLS] = scaler.transform(X[NUMERIC_COLS])
    return X


def train_test_split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
