"""Inference CLI and helpers for Credit Card Fraud Detector."""

import argparse
from pathlib import Path
import joblib
import pandas as pd

import config


def load_models():
    if not config.RF_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at '{config.RF_MODEL_PATH}'. Run 'python train.py' (or '--demo') first."
        )
    rf = joblib.load(config.RF_MODEL_PATH)
    iso = joblib.load(config.ISO_MODEL_PATH) if config.ISO_MODEL_PATH.exists() else None
    return rf, iso


def predict_transaction(transaction: dict) -> dict:
    rf, iso = load_models()
    row = {col: float(transaction.get(col, 0.0)) for col in config.FEATURE_COLUMNS}
    df = pd.DataFrame([row])

    fraud_prob = float(rf.predict_proba(df)[0][1])
    is_fraud = fraud_prob >= 0.5
    anomaly_flag = bool(iso.predict(df)[0] == -1) if iso is not None else False

    return {
        "prediction": "Fraud" if is_fraud else "Legitimate",
        "fraud_probability": round(fraud_prob, 4),
        "isolation_forest_anomaly": anomaly_flag,
    }


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in config.FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    rf, _ = load_models()
    probs = rf.predict_proba(df[config.FEATURE_COLUMNS])[:, 1]
    out = df.copy()
    out["FraudProbability"] = probs.round(4)
    out["PredictedClass"] = (probs >= 0.5).astype(int)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Score transactions for fraud.")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, default=Path("fraud_predictions.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    scored = predict_batch(df)
    scored.to_csv(args.output_csv, index=False)
    print(f"Scored {len(scored)} transactions -> {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
