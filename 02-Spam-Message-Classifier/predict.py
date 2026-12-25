"""Inference CLI and helper functions for Spam Message Classifier."""

import argparse
import joblib

import config
from src.preprocessing import explain_text_preprocessing


def load_model():
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{config.MODEL_PATH}'. Run 'python train.py' (or '--demo') first."
        )
    return joblib.load(config.MODEL_PATH)


def predict_message(text: str) -> dict:
    """Classify a single SMS message and return label, confidence, and preprocessing steps."""
    if not text or not text.strip():
        raise ValueError("Input message cannot be empty.")

    model = load_model()
    probs = model.predict_proba([text])[0]
    pred_idx = int(probs[1] >= 0.5)
    label = config.INV_LABEL_MAP[pred_idx]
    confidence = float(probs[pred_idx])

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "spam_probability": round(float(probs[1]), 4),
        "ham_probability": round(float(probs[0]), 4),
        "preprocessing": explain_text_preprocessing(text),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Classify an SMS message as spam or ham.")
    parser.add_argument("--text", type=str, required=True, help="Message text to classify.")
    args = parser.parse_args()

    result = predict_message(args.text)
    print(f"Prediction: {result['label'].upper()} (Confidence: {result['confidence']*100:.2f}%)")
    print(f"Cleaned text: {result['preprocessing']['cleaned']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
