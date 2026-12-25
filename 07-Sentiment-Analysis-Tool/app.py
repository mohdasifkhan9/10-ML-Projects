"""Streamlit web application for Sentiment Analysis Tool."""

import json
import pandas as pd
import streamlit as st

import config
from predict import predict_batch_reviews, predict_sentiment

st.set_page_config(page_title="Sentiment Analysis Tool", page_icon="💬", layout="wide")
st.title("💬 Sentiment Analysis Tool (IMDb Reviews)")
st.markdown("Analyze movie reviews using **NLTK Stemming + TF-IDF + Logistic Regression**.")

if not config.MODEL_PATH.exists():
    st.error("Model not found. Run `python train.py` or `python train.py --demo` first.")
    st.stop()

if config.METRICS_PATH.exists():
    with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("dataset_source") == "demonstration_sample":
        st.warning("Model was trained on the small **demonstration sample reviews** (`sample_reviews.csv`).")
else:
    meta = None

tab_single, tab_batch, tab_metrics = st.tabs(
    ["Single Review Analysis", "Batch Review Analysis", "Model Metrics"]
)

with tab_single:
    review_text = st.text_area(
        "Enter a movie review:",
        placeholder="e.g., An absolute masterpiece! Brilliant acting and cinematography.",
        height=130,
    )
    if st.button("Analyze Sentiment", type="primary"):
        if not review_text.strip():
            st.warning("Please enter a review.")
        else:
            res = predict_sentiment(review_text)
            if res["sentiment"] == "Positive":
                st.success(f"😊 **Positive** (Confidence: {res['confidence']*100:.2f}%)")
            else:
                st.error(f"😞 **Negative** (Confidence: {res['confidence']*100:.2f}%)")
            st.progress(res["positive_probability"], text=f"Positivity Score: {res['positive_probability']*100:.1f}%")

with tab_batch:
    st.subheader("Analyze Multiple Reviews at Once")
    batch_text = st.text_area(
        "Paste reviews (one per line):",
        value="Great movie, loved the ending!\nBoring and predictable plot.\nFantastic soundtrack and acting.",
        height=140,
    )
    uploaded_csv = st.file_uploader("Or upload a CSV with a `review` column:", type=["csv"])

    if st.button("Run Batch Analysis"):
        reviews_list = []
        if uploaded_csv is not None:
            df_up = pd.read_csv(uploaded_csv)
            if "review" not in df_up.columns:
                st.error("CSV must contain a `review` column.")
            else:
                reviews_list = df_up["review"].dropna().astype(str).tolist()
        else:
            reviews_list = [line for line in batch_text.splitlines() if line.strip()]

        if reviews_list:
            df_res = predict_batch_reviews(reviews_list)
            st.dataframe(df_res, use_container_width=True)
            st.bar_chart(df_res["Sentiment"].value_counts())
            st.download_button(
                "Download Results CSV",
                data=df_res.to_csv(index=False).encode("utf-8"),
                file_name="sentiment_results.csv",
                mime="text/csv",
            )

with tab_metrics:
    if meta:
        m = meta["metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{m['accuracy']*100:.1f}%")
        c2.metric("Precision", f"{m['precision']*100:.1f}%")
        c3.metric("Recall", f"{m['recall']*100:.1f}%")
        c4.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
        cm = config.PLOTS_DIR / "confusion_matrix.png"
        if cm.exists():
            st.image(str(cm), caption="Confusion Matrix")
