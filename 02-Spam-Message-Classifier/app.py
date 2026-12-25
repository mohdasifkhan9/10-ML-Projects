"""Streamlit interactive application for Spam Message Classifier."""

import json
import streamlit as st

import config
from predict import predict_message

st.set_page_config(page_title="Spam Message Classifier", page_icon="📩", layout="centered")
st.title("📩 Spam Message Classifier")
st.markdown("Classify SMS messages as **Spam** or **Ham** using **TF-IDF + Multinomial Naive Bayes**.")

if not config.MODEL_PATH.exists():
    st.error(
        "Trained model not found in `models/`. Run `python train.py` (with UCI dataset) "
        "or `python train.py --demo` (with sample data) first."
    )
    st.stop()

if config.METRICS_PATH.exists():
    with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)
    if metrics_data.get("dataset_source") == "demonstration_sample":
        st.warning("Model was trained on the small **demonstration sample dataset** (`sample_sms.tsv`).")
else:
    metrics_data = None

examples = [
    "Congratulations! You have won a $1,000 gift card. Click http://bit.ly/claim-now!",
    "Hey, are we still meeting for lunch at 12:30 today?",
]

selected_example = st.selectbox("Try an example message (optional):", ["(Write my own)"] + examples)
default_text = "" if selected_example == "(Write my own)" else selected_example
user_message = st.text_area("Enter an SMS message:", value=default_text, height=110)

if st.button("Classify Message", type="primary"):
    if not user_message.strip():
        st.warning("Please enter a non-empty message.")
    else:
        res = predict_message(user_message)
        if res["label"] == "spam":
            st.error(f"🚨 Prediction: **SPAM** (Confidence: {res['confidence']*100:.2f}%)")
        else:
            st.success(f"✅ Prediction: **HAM (Legitimate)** (Confidence: {res['confidence']*100:.2f}%)")

        st.progress(res["spam_probability"], text=f"Spam Probability: {res['spam_probability']*100:.1f}%")

        with st.expander("How Text Preprocessing Transformed Your Message"):
            steps = res["preprocessing"]
            st.write("**1. Original:**", f"`{steps['original']}`")
            st.write("**2. Lowercased:**", f"`{steps['lowercased']}`")
            st.write("**3. URLs Normalized (`__url__`):**", f"`{steps['urls_normalized']}`")
            st.write("**4. Numbers Normalized (`__num__`):**", f"`{steps['numbers_normalized']}`")
            st.write("**5. Punctuation Removed (Final Input to TF-IDF):**", f"`{steps['cleaned']}`")

if metrics_data:
    with st.expander("Model Evaluation Metrics"):
        m = metrics_data["metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{m['accuracy']*100:.1f}%")
        c2.metric("Precision", f"{m['precision']*100:.1f}%")
        c3.metric("Recall", f"{m['recall']*100:.1f}%")
        c4.metric("F1 Score", f"{m['f1']*100:.1f}%")
        cm_path = config.PLOTS_DIR / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), caption="Confusion Matrix")
