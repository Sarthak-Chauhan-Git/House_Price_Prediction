"""
app.py
------
Streamlit front-end for the House Price Predictor.

Run locally:
    streamlit run app.py
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st

from predict import MODEL_PATH, predict_price
from train import train_and_save
from preprocess import CATEGORY_VALUES

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered",
)

st.title("🏠 House Price Predictor")
st.write(
    "Estimate the median house value for a California district using a "
    "Random Forest model trained on the classic California Housing dataset."
)

st.divider()

if not MODEL_PATH.exists():
    st.info("This checkout needs a fitted model before its first prediction.")
    if st.button("Train model", help="Train locally from the bundled dataset; no data leaves this app."):
        with st.spinner("Fitting the model on the training partition…"):
            train_and_save()
        st.success("Model ready. You can now make a prediction.")

col1, col2 = st.columns(2)

with col1:
    longitude = st.number_input("Longitude", value=-122.23, format="%.4f")
    latitude = st.number_input("Latitude", value=37.88, format="%.4f")
    housing_median_age = st.number_input(
        "Housing median age (years)", min_value=0, max_value=100, value=41
    )
    total_rooms = st.number_input("Total rooms in district", min_value=1, value=880)
    total_bedrooms = st.number_input("Total bedrooms in district", min_value=1, value=129)

with col2:
    population = st.number_input("Population in district", min_value=1, value=322)
    households = st.number_input("Number of households", min_value=1, value=126)
    median_income = st.number_input(
        "Median income (10k USD units, e.g. 8.32 = $83,200)",
        min_value=0.0,
        value=8.3252,
        format="%.4f",
    )
    ocean_proximity = st.selectbox("Ocean proximity", CATEGORY_VALUES, index=3)

st.divider()

if st.button("Predict price", type="primary", width="stretch"):
    try:
        price = predict_price(
            longitude=longitude,
            latitude=latitude,
            housing_median_age=housing_median_age,
            total_rooms=total_rooms,
            total_bedrooms=total_bedrooms,
            population=population,
            households=households,
            median_income=median_income,
            ocean_proximity=ocean_proximity,
        )
        st.success(f"### Estimated median house value: **${price:,.2f}**")
    except FileNotFoundError:
        st.error(
            "Model not found. Use Train model above, or run `python src/train.py` to "
            "generate `models/house_pipeline.joblib`."
        )

st.caption(
    "Model: RandomForestRegressor · Dataset: California Housing "
    "(StatLib / Aurélien Géron's handson-ml2 repo)"
)
