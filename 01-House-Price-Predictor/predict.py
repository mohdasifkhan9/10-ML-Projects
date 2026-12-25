"""Inference helper and CLI for House Price Predictor."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

import config


def load_trained_model(model_type: str = "random_forest"):
    """Load a saved scikit-learn pipeline from disk."""
    path = config.RF_MODEL_PATH if model_type == "random_forest" else config.LINEAR_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. Run 'python train.py' (or 'python train.py --demo') first."
        )
    return joblib.load(path)


def predict_single(features: dict, model_type: str = "random_forest") -> float:
    """Predict sale price for a single house feature dictionary."""
    model = load_trained_model(model_type)
    row = {col: features.get(col) for col in config.REQUIRED_COLUMNS}
    df = pd.DataFrame([row])
    pred = float(model.predict(df)[0])
    return max(0.0, pred)


def predict_batch(df: pd.DataFrame, model_type: str = "random_forest") -> pd.Series:
    """Predict sale prices for a DataFrame of houses."""
    missing = [col for col in config.REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")
    model = load_trained_model(model_type)
    preds = model.predict(df[config.REQUIRED_COLUMNS])
    return pd.Series(preds, index=df.index, name="PredictedSalePrice").clip(lower=0.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict house prices from JSON or CSV.")
    parser.add_argument("--model", choices=["random_forest", "linear_regression"], default="random_forest")
    parser.add_argument("--input-json", type=str, help="JSON string of house features.")
    parser.add_argument("--input-csv", type=Path, help="Path to CSV file for batch prediction.")
    parser.add_argument("--output-csv", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()

    if args.input_json:
        features = json.loads(args.input_json)
        price = predict_single(features, model_type=args.model)
        print(f"Predicted SalePrice ({args.model}): ${price:,.2f}")
        return 0

    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        df["PredictedSalePrice"] = predict_batch(df, model_type=args.model)
        df.to_csv(args.output_csv, index=False)
        print(f"Saved {len(df)} predictions to {args.output_csv}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
