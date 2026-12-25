"""Streamlit application for Clothing Image Classifier."""

import json
import pandas as pd
from PIL import Image
import streamlit as st

import config
from predict import predict_image

st.set_page_config(page_title="Clothing Image Classifier", page_icon="👕", layout="wide")
st.title("👕 Clothing Image Classifier (Fashion-MNIST CNN)")
st.markdown("Upload a clothing image to classify it into one of **10 Fashion-MNIST categories**.")

if not config.MODEL_PATH.exists():
    st.error("Trained model not found in `models/`. Run `python train.py --download` or `python train.py --demo` first.")
    st.stop()

if config.METRICS_PATH.exists():
    with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("dataset_source") == "demonstration_sample":
        st.warning("Model was trained on the synthetic **demonstration sample images** (`data/sample/`).")
else:
    meta = None

col1, col2 = st.columns([1, 1])

with col1:
    uploaded = st.file_uploader("Upload Clothing Image (PNG/JPG)", type=["png", "jpg", "jpeg"])
    invert_bg = st.checkbox("Auto-invert light background (recommended for white-background photos)", value=True)
    sample_files = sorted(config.SAMPLE_DATA_DIR.glob("*.png"))
    selected_sample = None
    if sample_files:
        choice = st.selectbox("Or pick a sample image:", ["(None)"] + [p.name for p in sample_files])
        if choice != "(None)":
            selected_sample = config.SAMPLE_DATA_DIR / choice

image_to_predict = None
if uploaded is not None:
    image_to_predict = Image.open(uploaded)
elif selected_sample is not None:
    image_to_predict = Image.open(selected_sample)

with col2:
    if image_to_predict is not None:
        st.image(image_to_predict, caption="Input Image", width=220)
        res = predict_image(image_to_predict, invert_if_light_bg=invert_bg)
        st.success(f"Prediction: **{res['predicted_class']}** ({res['confidence']*100:.2f}% confidence)")
        probs_df = (
            pd.DataFrame(list(res["probabilities"].items()), columns=["Category", "Probability"])
            .sort_values("Probability", ascending=False)
        )
        st.bar_chart(probs_df.set_index("Category"))
    else:
        st.info("Upload an image or select a sample image to see predictions.")

if meta:
    with st.expander("Model Evaluation"):
        st.metric("Test Accuracy", f"{meta['metrics']['accuracy']*100:.2f}%")
        cm = config.PLOTS_DIR / "confusion_matrix.png"
        if cm.exists():
            st.image(str(cm), caption="Confusion Matrix")
