"""Inference CLI and helpers for Sentiment Analysis Tool."""

import argparse
import joblib
import pandas as pd

import config


def load_model():
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at '{config.MODEL_PATH}'. Run 'python train.py' (or '--demo') first."
        )
    return joblib.load(config.MODEL_PATH)


def predict_sentiment(text: str) -> dict:
    if not text or not text.strip():
        raise ValueError("Review text cannot be empty.")
    model = load_model()
    probs = model.predict_proba([text])[0]
    pred_idx = int(probs[1] >= 0.5)
    return {
        "sentiment": config.INV_LABEL_MAP[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "positive_probability": round(float(probs[1]), 4),
        "negative_probability": round(float(probs[0]), 4),
    }


def predict_batch_reviews(reviews: list[str]) -> pd.DataFrame:
    cleaned = [r.strip() for r in reviews if r and r.strip()]
    if not cleaned:
        raise ValueError("No valid non-empty reviews provided.")
    model = load_model()
    probs = model.predict_proba(cleaned)[:, 1]
    preds = ["Positive" if p >= 0.5 else "Negative" for p in probs]
    confs = [p if p >= 0.5 else 1.0 - p for p in probs]
    return pd.DataFrame(
        {
            "Review": cleaned,
            "Sentiment": preds,
            "Confidence": [round(float(c), 4) for c in confs],
            "PositiveProbability": [round(float(p), 4) for p in probs],
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze sentiment of a movie review.")
    parser.add_argument("--text", type=str, required=True)
    args = parser.parse_args()

    res = predict_sentiment(args.text)
    print(f"Sentiment: {res['sentiment']} (Confidence: {res['confidence']*100:.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
