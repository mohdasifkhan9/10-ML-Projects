"""Streamlit interactive application for Customer Churn Predictor."""

import json
import pandas as pd
import streamlit as st

import config
from predict import predict_customer

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")
st.title("📉 Customer Churn Predictor")
st.markdown("Predict telecom customer churn using **Logistic Regression** and **Random Forest**.")

if not (config.RF_MODEL_PATH.exists() and config.LOGISTIC_MODEL_PATH.exists()):
    st.error("Models not found. Run `python train.py` or `python train.py --demo` first.")
    st.stop()

if config.METRICS_PATH.exists():
    with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)
    if metrics_data.get("dataset_source") == "demonstration_sample":
        st.warning("Using models trained on the small **demonstration sample dataset**.")
else:
    metrics_data = None

tab_pred, tab_insights = st.tabs(["Predict Customer Churn", "Model Metrics & Churn Factors"])

with tab_pred:
    model_choice = st.selectbox(
        "Model",
        ["random_forest", "logistic_regression"],
        format_func=lambda m: "Random Forest" if m == "random_forest" else "Logistic Regression",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        tenure = st.slider("Tenure (Months)", 0, 72, 12)
        monthly_charges = st.number_input("Monthly Charges ($)", 18.0, 150.0, 75.0, step=1.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, float(tenure * monthly_charges), step=50.0)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

    with c2:
        internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        online_sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

    with c3:
        gender = st.selectbox("Gender", ["Female", "Male"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multi_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

    if st.button("Predict Churn", type="primary"):
        customer = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multi_lines,
            "InternetService": internet,
            "OnlineSecurity": online_sec,
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": tech_support,
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }
        res = predict_customer(customer, model_type=model_choice)
        prob_pct = res["churn_probability"] * 100
        if res["churn_prediction"] == "Yes":
            st.error(f"⚠️ High Churn Risk: **YES** (Churn Probability: **{prob_pct:.1f}%**)")
        else:
            st.success(f"✅ Low Churn Risk: **NO** (Churn Probability: **{prob_pct:.1f}%**)")

        st.progress(res["churn_probability"])
        if res["risk_factors"]:
            st.subheader("Key Risk Factors Identified")
            for factor in res["risk_factors"]:
                st.write(f"- {factor}")

with tab_insights:
    if metrics_data:
        rows = [{"Model": v["label"], **v["metrics"]} for v in metrics_data["models"].values()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        col_a, col_b = st.columns(2)
        p_cm = config.PLOTS_DIR / "random_forest_cm.png"
        p_fi = config.PLOTS_DIR / "top_churn_factors.png"
        if p_cm.exists():
            col_a.image(str(p_cm), caption="Random Forest Confusion Matrix")
        if p_fi.exists():
            col_b.image(str(p_fi), caption="Global Top Churn Drivers")
