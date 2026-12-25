"""Streamlit web application for House Price Predictor."""

import json
import pandas as pd
import streamlit as st

import config
from predict import predict_batch, predict_single

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")
st.title("🏠 House Price Predictor")
st.markdown(
    "Predict residential sale prices using **Linear Regression** and **Random Forest Regressor**."
)

models_ready = config.RF_MODEL_PATH.exists() and config.LINEAR_MODEL_PATH.exists()
if not models_ready:
    st.error(
        "Trained models were not found in `models/`. "
        "Please run `python train.py` (with the Kaggle dataset) or `python train.py --demo` (with sample data) first."
    )
    st.stop()

if config.METRICS_PATH.exists():
    with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)
    if metrics_data.get("dataset_source") == "demonstration_sample":
        st.warning(
            "Currently using models trained on the small **demonstration sample dataset**. "
            "For accurate predictions, download the official Kaggle dataset and run `python train.py`."
        )
else:
    metrics_data = None

tab_predict, tab_metrics, tab_batch = st.tabs(
    ["Single House Prediction", "Model Performance & Insights", "Batch CSV Prediction"]
)

with tab_predict:
    st.subheader("Enter House Characteristics")
    model_choice = st.selectbox(
        "Select Model",
        options=["random_forest", "linear_regression"],
        format_func=lambda m: "Random Forest Regressor" if m == "random_forest" else "Linear Regression",
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 7)
        overall_cond = st.slider("Overall Condition (1-10)", 1, 10, 5)
        neighborhood = st.selectbox("Neighborhood", config.NEIGHBORHOOD_OPTIONS, index=0)
        ms_zoning = st.selectbox("Zoning (MSZoning)", config.MSZONING_OPTIONS, index=0)
        ms_subclass = st.number_input("MSSubClass", min_value=20, max_value=190, value=60, step=10)
        lot_area = st.number_input("Lot Area (sq ft)", min_value=1000, max_value=100000, value=9500, step=250)
        yr_sold = st.number_input("Year Sold", min_value=2006, max_value=2026, value=2008, step=1)

    with col2:
        year_built = st.number_input("Year Built", min_value=1870, max_value=2026, value=2000, step=1)
        year_remod = st.number_input("Year Remodeled", min_value=1870, max_value=2026, value=2002, step=1)
        total_bsmt_sf = st.number_input("Total Basement Area (sq ft)", min_value=0, max_value=6000, value=1000, step=50)
        first_flr_sf = st.number_input("1st Floor Area (sq ft)", min_value=200, max_value=5000, value=1100, step=50)
        second_flr_sf = st.number_input("2nd Floor Area (sq ft)", min_value=0, max_value=4000, value=700, step=50)
        gr_liv_area = st.number_input(
            "Above-Ground Living Area (sq ft)",
            min_value=300,
            max_value=7000,
            value=int(first_flr_sf + second_flr_sf),
            step=50,
        )

    with col3:
        full_bath = st.number_input("Full Bathrooms (Above Ground)", min_value=0, max_value=5, value=2, step=1)
        half_bath = st.number_input("Half Bathrooms (Above Ground)", min_value=0, max_value=3, value=1, step=1)
        bsmt_full_bath = st.number_input("Basement Full Bathrooms", min_value=0, max_value=3, value=1, step=1)
        bsmt_half_bath = st.number_input("Basement Half Bathrooms", min_value=0, max_value=2, value=0, step=1)
        bedroom_abv_gr = st.number_input("Bedrooms Above Ground", min_value=0, max_value=10, value=3, step=1)
        tot_rms_abv_grd = st.number_input("Total Rooms Above Ground", min_value=2, max_value=15, value=7, step=1)
        garage_cars = st.number_input("Garage Capacity (Cars)", min_value=0, max_value=5, value=2, step=1)
        garage_area = st.number_input("Garage Area (sq ft)", min_value=0, max_value=1500, value=540, step=20)

    if st.button("Predict Sale Price", type="primary"):
        features = {
            "MSSubClass": ms_subclass,
            "MSZoning": ms_zoning,
            "LotArea": lot_area,
            "Neighborhood": neighborhood,
            "OverallQual": overall_qual,
            "OverallCond": overall_cond,
            "YearBuilt": year_built,
            "YearRemodAdd": year_remod,
            "TotalBsmtSF": total_bsmt_sf,
            "1stFlrSF": first_flr_sf,
            "2ndFlrSF": second_flr_sf,
            "GrLivArea": gr_liv_area,
            "BsmtFullBath": bsmt_full_bath,
            "BsmtHalfBath": bsmt_half_bath,
            "FullBath": full_bath,
            "HalfBath": half_bath,
            "BedroomAbvGr": bedroom_abv_gr,
            "TotRmsAbvGrd": tot_rms_abv_grd,
            "GarageCars": garage_cars,
            "GarageArea": garage_area,
            "YrSold": yr_sold,
        }
        predicted_price = predict_single(features, model_type=model_choice)
        st.success(f"Estimated House Price: **${predicted_price:,.2f}**")

with tab_metrics:
    st.subheader("Evaluation Metrics")
    if metrics_data:
        rows = []
        for info in metrics_data["models"].values():
            m = info["metrics"]
            rows.append(
                {
                    "Model": info["label"],
                    "RMSE ($)": m["rmse"],
                    "MAE ($)": m["mae"],
                    "R² Score": m["r2"],
                    "RMSLE": m["rmsle"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        p1 = config.PLOTS_DIR / "random_forest_actual_vs_predicted.png"
        p2 = config.PLOTS_DIR / "random_forest_feature_importances.png"
        c1, c2 = st.columns(2)
        if p1.exists():
            c1.image(str(p1), caption="Random Forest: Actual vs Predicted")
        if p2.exists():
            c2.image(str(p2), caption="Top Feature Importances")
    else:
        st.info("No evaluation metrics found. Run `train.py` to generate metrics and plots.")

with tab_batch:
    st.subheader("Batch Prediction via CSV")
    uploaded = st.file_uploader("Upload CSV with house features", type=["csv"])
    batch_model = st.selectbox(
        "Model for Batch Prediction",
        options=["random_forest", "linear_regression"],
        key="batch_model",
    )
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        try:
            df_in["PredictedSalePrice"] = predict_batch(df_in, model_type=batch_model)
            st.dataframe(df_in.head(20), use_container_width=True)
            st.download_button(
                "Download Predictions CSV",
                data=df_in.to_csv(index=False).encode("utf-8"),
                file_name="house_price_predictions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
