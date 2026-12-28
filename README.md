# House Price Predictor

Estimate the median house value for California districts with a Random Forest
regressor and a Streamlit interface. The dataset has 20,640 rows; this predicts
district-level medians, not the sale value of an individual property.

## How the model works

Raw feature columns are split into training and test partitions before any
fitting. One scikit-learn pipeline learns numeric medians and one-hot categories
from the training partition alone, then fits the regressor. The held-out test
set is transformed using that fitted pipeline. Inference uses the exact same
pipeline on raw inputs, including an unseen category or a missing numeric value.

The older model/scaler binaries are kept for reference; the earlier evaluation
imputed bedrooms before splitting. They are not used by this app or command-line
prediction. The exploration notebook now uses the same corrected pipeline.
Do not compare older scores as if they were measured with the revised protocol.

## Run locally (Python 3.12)

```bash
git clone https://github.com/Sarthak-Chauhan-Git/House_Price_Prediction.git
cd House_Price_Prediction
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python src/train.py
python src/predict.py
streamlit run app.py
```

Training creates one ignored local artifact, `models/house_pipeline.joblib`.
It prints MAE, RMSE and R² from the held-out test set. No score from the prior
model is claimed as the corrected pipeline's result. Reload only locally
generated or otherwise trusted joblib artifacts; pickle-based deserialization
is unsafe for untrusted files. If the environment changes, retrain.

For a fresh Streamlit Community Cloud deployment, open the app and select
**Train model** once to create the pipeline from the bundled dataset in the
app's workspace. An ephemeral host may require retraining on a new instance.
Use Python 3.12 and the pinned dependencies in `requirements.txt`;
`requirements-lock.txt` records the tested Linux environment.

To explore the dataset, open `notebooks/house_price.ipynb` in VS Code or
Jupyter with the same Python kernel. The notebook does not overwrite the model.

## Tests

```bash
python -m unittest discover -s tests -p "test_*.py"
python src/train.py
python tests/smoke_app.py
```

The unit tests check that imputation uses only training rows, that saving and
loading a pipeline preserves predictions, that an unseen category is accepted,
and that an absent artifact is not mistaken for a working model. The smoke
test clicks the actual prediction button after training.

## Limitations

- This is an educational regression project using a historical dataset.
- The random holdout does not guarantee performance on a different region or
  time period. Consider geographical evaluation and baseline comparisons next.
- Future work: ratios such as rooms per household, evaluation across areas,
  and model comparison using training-only preprocessing.
