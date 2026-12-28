import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import predict
from preprocess import FEATURE_COLS, NUMERIC_COLS, TARGET_COL, prepare_features_target
from train import fit_and_evaluate
from utils import save_object


def fixture():
    rows = pd.DataFrame({
        "longitude": [-122.0] * 20, "latitude": [37.0] * 20,
        "housing_median_age": [30] * 20, "total_rooms": [1000] * 20,
        "total_bedrooms": np.arange(20, dtype=float) + 10,
        "population": [500] * 20, "households": [200] * 20,
        "median_income": [4.2] * 20, "ocean_proximity": ["INLAND"] * 20,
        TARGET_COL: np.arange(20, dtype=float) * 1000 + 70000,
    })
    _, test = train_test_split(rows.index, test_size=0.2, random_state=42)
    rows.loc[test, "total_bedrooms"] = 10000.0
    rows.loc[rows.index.difference(test)[0], "total_bedrooms"] = np.nan
    return rows


class PipelineTests(unittest.TestCase):
    def test_train_only_median(self):
        df = fixture()
        X, y = prepare_features_target(df)
        X_train, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
        fitted, _ = fit_and_evaluate(df, n_estimators=3)
        imputer = fitted.named_steps["preprocessor"].named_transformers_["numeric"]
        position = NUMERIC_COLS.index("total_bedrooms")
        self.assertEqual(imputer.statistics_[position], X_train.total_bedrooms.median())
        self.assertNotEqual(imputer.statistics_[position], X.total_bedrooms.median())

    def test_serialization_and_raw_prediction(self):
        fitted, metrics = fit_and_evaluate(fixture(), n_estimators=3)
        raw = [-122., 37., 30, 1000, np.nan, 500, 200, 4.2, "UNSEEN"]
        frame = pd.DataFrame([raw], columns=FEATURE_COLS)
        expected = fitted.predict(frame)[0]
        self.assertTrue(np.isfinite(expected))
        self.assertTrue(all(np.isfinite(x) for x in metrics.values()))
        with tempfile.TemporaryDirectory() as td:
            destination = Path(td) / "pipeline.joblib"
            save_object(fitted, destination)
            with patch.object(predict, "MODEL_PATH", destination):
                self.assertAlmostEqual(expected, predict.predict_price(*raw))

    def test_missing_artifact_raises(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.object(predict, "MODEL_PATH", Path(td) / "missing.joblib"):
                with self.assertRaises(FileNotFoundError):
                    predict.get_pipeline()


if __name__ == "__main__":
    unittest.main()
