"""Fit and save one pipeline: training-only preprocessing plus a regressor."""

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocess import load_data, prepare_features_target, build_preprocessor
from utils import evaluate_regression, print_metrics, save_object

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "housing.csv"
MODEL_PATH = ROOT / "models" / "house_pipeline.joblib"


def build_pipeline(n_estimators=100):
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", RandomForestRegressor(
            n_estimators=n_estimators, max_depth=12, min_samples_leaf=3,
            random_state=42, n_jobs=-1,
        )),
    ])


def fit_and_evaluate(df, n_estimators=100):
    """Keep the holdout out of all trainable preprocessing and model fitting."""
    X, y = prepare_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
    )
    pipeline = build_pipeline(n_estimators)
    pipeline.fit(X_train, y_train)
    metrics = evaluate_regression(y_test, pipeline.predict(X_test))
    return pipeline, metrics


def train_and_save(data_path=DATA_PATH, model_path=MODEL_PATH):
    pipeline, metrics = fit_and_evaluate(load_data(data_path))
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    # Publish the model atomically so a reader cannot load a partial artifact.
    from tempfile import NamedTemporaryFile
    try:
        with NamedTemporaryFile(dir=model_path.parent, suffix=".joblib", delete=False) as temp:
            temp_path = Path(temp.name)
        save_object(pipeline, temp_path)
        temp_path.replace(model_path)
    finally:
        if "temp_path" in locals():
            temp_path.unlink(missing_ok=True)
    print_metrics(metrics, label="RandomForest pipeline (held-out test set)")
    print(f"Pipeline saved to {model_path}")
    return metrics


if __name__ == "__main__":
    train_and_save()
