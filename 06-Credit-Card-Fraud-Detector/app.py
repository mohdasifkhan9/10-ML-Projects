"""Streamlit interactive application for Credit Card Fraud Detector."""

import json
import pandas as pd
import streamlit as st

import config
from predict import predict_batch, predict_transaction

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="💳", layout="wide")
st.title("💳 Credit Card Fraud Detector")
st.markdown("Detect fraudulent transactions using **Random Forest (with SMOTE)** and **Isolation Forest**.")

if not config.RF_MODEL_PATH.exists():
    st.error("Trained models not found. Run `python train.py` or `python train.py --demo` first.")
    st.stop()

if config.METRICS_PATH.exists():
    with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)
    if metrics_data.get("dataset_source") == "demonstration_sample":
        st.warning("Models were trained on the synthetic **demonstration sample dataset** (`sample_creditcard.csv`).")
else:
    metrics_data = None

tab_single, tab_batch, tab_metrics = st.tabs(
    ["Single Transaction Check", "Batch CSV Scoring", "Evaluation & Confusion Matrix"]
)

with tab_single:
    st.subheader("Inspect Transaction Features")
    sample_df = pd.read_csv(config.SAMPLE_DATA_PATH) if config.SAMPLE_DATA_PATH.exists() else None
    preset = st.selectbox(
        "Load a sample transaction preset (optional):",
        ["Custom", "Sample Legitimate Transaction", "Sample Fraudulent Transaction"],
    )
    defaults = {c: 0.0 for c in config.FEATURE_COLUMNS}
    defaults["Amount"] = 85.0
    defaults["Time"] = 45000.0
    if sample_df is not None and preset == "Sample Legitimate Transaction":
        defaults = sample_df[sample_df["Class"] == 0].iloc[0][config.FEATURE_COLUMNS].to_dict()
    elif sample_df is not None and preset == "Sample Fraudulent Transaction":
        defaults = sample_df[sample_df["Class"] == 1].iloc[0][config.FEATURE_COLUMNS].to_dict()

    c1, c2, c3, c4 = st.columns(4)
    time_val = c1.number_input("Time (seconds)", value=float(defaults["Time"]))
    amount_val = c2.number_input("Amount ($)", min_value=0.0, value=float(defaults["Amount"]))
    v1 = c3.number_input("V1 (PCA)", value=float(defaults["V1"]))
    v2 = c4.number_input("V2 (PCA)", value=float(defaults["V2"]))
    v3 = c1.number_input("V3 (PCA)", value=float(defaults["V3"]))
    v4 = c2.number_input("V4 (PCA)", value=float(defaults["V4"]))

    if st.button("Analyze Transaction", type="primary"):
        tx = dict(defaults)
        tx.update({"Time": time_val, "Amount": amount_val, "V1": v1, "V2": v2, "V3": v3, "V4": v4})
        res = predict_transaction(tx)
        if res["prediction"] == "Fraud":
            st.error(f"🚨 **FRAUD DETECTED** (Probability: {res['fraud_probability']*100:.2f}%)")
        else:
            st.success(f"✅ **LEGITIMATE** (Fraud Probability: {res['fraud_probability']*100:.2f}%)")
        st.write(f"Isolation Forest Anomaly Flag: **{'Anomaly' if res['isolation_forest_anomaly'] else 'Normal'}**")

with tab_batch:
    uploaded = st.file_uploader("Upload Transactions CSV", type=["csv"])
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        try:
            scored = predict_batch(df_in)
            st.dataframe(scored.head(25), use_container_width=True)
            st.download_button(
                "Download Scored CSV",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name="fraud_scored.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Error scoring CSV: {exc}")

with tab_metrics:
    if metrics_data:
        rows = [{"Model": v["label"], **v["metrics"]} for v in metrics_data["models"].values()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        col_a, col_b = st.columns(2)
        if (config.PLOTS_DIR / "rf_cm.png").exists():
            col_a.image(str(config.PLOTS_DIR / "rf_cm.png"), caption="Random Forest + SMOTE")
        if (config.PLOTS_DIR / "iso_cm.png").exists():
            col_b.image(str(config.PLOTS_DIR / "iso_cm.png"), caption="Isolation Forest")
