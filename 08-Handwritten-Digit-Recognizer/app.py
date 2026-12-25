"""Streamlit application for Handwritten Digit Recognizer."""

import json
import pandas as pd
from PIL import Image
import streamlit as st

import config
from predict import predict_digit

st.set_page_config(page_title="Handwritten Digit Recognizer", page_icon="✍️", layout="wide")
st.title("✍️ Handwritten Digit Recognizer (MNIST CNN)")
st.markdown("Upload a handwritten digit image (0–9) or test with sample digits.")

if not config.MODEL_PATH.exists():
    st.error("Trained model not found. Run `python train.py --download` or `python train.py --demo` first.")
    st.stop()

if config.METRICS_PATH.exists():
    with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("dataset_source") == "demonstration_sample":
        st.warning("Model was trained on the synthetic **demonstration sample digits** (`data/sample/`).")
else:
    meta = None

col1, col2 = st.columns(2)

with col1:
    uploaded = st.file_uploader("Upload Digit Image (PNG/JPG)", type=["png", "jpg", "jpeg"])
    invert_bg = st.checkbox("Auto-invert light background (black ink on white paper)", value=True)
    sample_files = sorted(config.SAMPLE_DATA_DIR.glob("digit_*.png"))
    selected_sample = None
    if sample_files:
        choice = st.selectbox("Or select a sample digit:", ["(None)"] + [p.name for p in sample_files])
        if choice != "(None)":
            selected_sample = config.SAMPLE_DATA_DIR / choice

img = None
if uploaded is not None:
    img = Image.open(uploaded)
elif selected_sample is not None:
    img = Image.open(selected_sample)

with col2:
    if img is not None:
        st.image(img, caption="Input Digit", width=200)
        res = predict_digit(img, invert_if_light_bg=invert_bg)
        st.success(f"Predicted Digit: **{res['predicted_digit']}** ({res['confidence']*100:.2f}% confidence)")
        df_probs = pd.DataFrame(
            [{"Digit": k, "Confidence": v} for k, v in res["probabilities"].items()]
        )
        st.bar_chart(df_probs.set_index("Digit"))
    else:
        st.info("Upload an image or choose a sample digit to see predictions.")

if meta:
    with st.expander("Model Evaluation"):
        st.metric("Test Accuracy", f"{meta['metrics']['accuracy']*100:.2f}%")
        cm = config.PLOTS_DIR / "confusion_matrix.png"
        if cm.exists():
            st.image(str(cm), caption="MNIST Confusion Matrix")
