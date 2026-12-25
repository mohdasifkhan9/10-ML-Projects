"""Inference CLI and helpers for Customer Churn Predictor."""

import argparse
import json
import joblib
import pandas as pd

import config


def load_model(model_type: str = "random_forest"):
    path = config.RF_MODEL_PATH if model_type == "random_forest" else config.LOGISTIC_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(f"Model not found at '{path}'. Run 'python train.py' (or '--demo') first.")
    return joblib.load(path)


def explain_customer_risk_factors(customer: dict) -> list[str]:
    """Provide human-readable risk factors based on domain signals."""
    factors = []
    if customer.get("Contract") == "Month-to-month":
        factors.append("Month-to-month contract (higher churn flexibility)")
    if float(customer.get("tenure", 0)) <= 12:
        factors.append("Short customer tenure (<= 12 months)")
    if customer.get("InternetService") == "Fiber optic":
        factors.append("Fiber optic service (historically higher churn segment)")
    if customer.get("TechSupport") == "No":
        factors.append("No Tech Support add-on")
    if customer.get("OnlineSecurity") == "No":
        factors.append("No Online Security add-on")
    if customer.get("PaymentMethod") == "Electronic check":
        factors.append("Electronic check payment method")
    return factors


def predict_customer(customer: dict, model_type: str = "random_forest") -> dict:
    model = load_model(model_type)
    row = {col: customer.get(col) for col in config.FEATURE_COLUMNS}
    df = pd.DataFrame([row])
    prob = float(model.predict_proba(df)[0][1])
    prediction = "Yes" if prob >= 0.5 else "No"
    return {
        "churn_prediction": prediction,
        "churn_probability": round(prob, 4),
        "risk_factors": explain_customer_risk_factors(row),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict customer churn.")
    parser.add_argument("--model", choices=["random_forest", "logistic_regression"], default="random_forest")
    parser.add_argument("--input-json", type=str, required=True)
    args = parser.parse_args()

    res = predict_customer(json.loads(args.input_json), model_type=args.model)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
