"""
train.py
--------
Train the house price regression model and save it, along with the fitted
scaler, to the models/ directory.

Run from the project root:
    python src/train.py
"""

import os
import sys

# Allow running as `python src/train.py` from the project root
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sklearn.ensemble import RandomForestRegressor

from preprocess import (
    load_data,
    prepare_features_target,
    fit_scaler,
    apply_scaler,
    train_test_split_data,
)
from utils import save_object, evaluate_regression, print_metrics

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "housing.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "house_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "scaler.pkl")


def main():
    print("Loading data...")
    df = load_data(DATA_PATH)

    print("Preparing features and target...")
    X, y = prepare_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split_data(X, y)

    print("Fitting scaler on training data...")
    scaler = fit_scaler(X_train)
    X_train_scaled = apply_scaler(X_train, scaler)
    X_test_scaled = apply_scaler(X_test, scaler)

    print("Training RandomForestRegressor...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_scaled, y_train)

    print("Evaluating on held-out test set...")
    preds = model.predict(X_test_scaled)
    metrics = evaluate_regression(y_test, preds)
    print_metrics(metrics, label="RandomForestRegressor (test set)")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    save_object(model, MODEL_PATH)
    save_object(scaler, SCALER_PATH)

    print("\nDone. Model and scaler saved to models/")


if __name__ == "__main__":
    main()
