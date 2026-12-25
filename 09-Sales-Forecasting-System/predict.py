"""Forecasting CLI and helpers for Sales Forecasting System."""

import argparse
import joblib
import numpy as np
import pandas as pd

import config
from src.model import recursive_rf_forecast


def load_artifacts() -> dict:
    if not config.ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Forecaster artifacts not found at '{config.ARTIFACT_PATH}'. Run 'python train.py' (or '--demo') first."
        )
    return joblib.load(config.ARTIFACT_PATH)


def generate_future_forecast(days: int = config.DEFAULT_FORECAST_DAYS) -> pd.DataFrame:
    if days < 1 or days > 90:
        raise ValueError("Forecast horizon must be between 1 and 90 days.")

    artifacts = load_artifacts()
    daily = artifacts["daily_history"]
    hw_model = artifacts["hw_model"]
    rf_model = artifacts["rf_model"]

    rf_df = recursive_rf_forecast(rf_model, daily, horizon=days)
    hw_preds = np.maximum(0.0, hw_model.forecast(days).values).round(2)

    rf_df["forecast_holtwinters"] = hw_preds
    rf_df["forecast_ensemble"] = ((rf_df["forecast_rf"] + rf_df["forecast_holtwinters"]) / 2.0).round(2)
    return rf_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Forecast future daily sales.")
    parser.add_argument("--days", type=int, default=14)
    args = parser.parse_args()

    df_fc = generate_future_forecast(days=args.days)
    print(df_fc.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
