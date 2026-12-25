"""Train Holt-Winters and Random Forest Sales Forecasting models."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

import config
from src.data_loader import (
    DatasetNotFoundError,
    DatasetValidationError,
    aggregate_daily_sales,
    load_training_data,
)
from src.evaluate import evaluate_forecast, plot_forecast_comparison
from src.model import fit_holtwinters, fit_rf_forecaster, recursive_rf_forecast


def train_and_evaluate(
    use_demo: bool = False,
    data_path: Path | None = None,
    store_nbr: int | None = None,
    family: str | None = None,
    horizon: int = config.TEST_HORIZON_DAYS,
) -> dict:
    df = load_training_data(use_demo=use_demo, data_path=data_path)
    daily = aggregate_daily_sales(df, store_nbr=store_nbr, family=family)
    if len(daily) <= horizon + 14:
        raise DatasetValidationError("Not enough daily history to split train/test horizons.")

    train_df = daily.iloc[:-horizon].copy().reset_index(drop=True)
    test_df = daily.iloc[-horizon:].copy().reset_index(drop=True)

    # 1. Holt-Winters evaluation
    hw_eval_fit = fit_holtwinters(train_df["sales"])
    hw_pred = np.maximum(0.0, hw_eval_fit.forecast(horizon).values)
    hw_metrics = evaluate_forecast(test_df["sales"].values, hw_pred)

    # 2. Random Forest recursive evaluation
    rf_eval_model = fit_rf_forecaster(train_df)
    rf_eval_df = recursive_rf_forecast(rf_eval_model, train_df, horizon=horizon)
    rf_pred = rf_eval_df["forecast_rf"].values
    rf_metrics = evaluate_forecast(test_df["sales"].values, rf_pred)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_forecast_comparison(train_df, test_df, hw_pred, rf_pred, config.PLOTS_DIR / "forecast_vs_actual.png")

    # Refit both models on full daily series for future forecasting
    hw_full_fit = fit_holtwinters(daily["sales"])
    rf_full_model = fit_rf_forecaster(daily)

    artifacts = {
        "daily_history": daily,
        "hw_model": hw_full_fit,
        "rf_model": rf_full_model,
        "store_nbr": store_nbr,
        "family": family,
    }
    joblib.dump(artifacts, config.ARTIFACT_PATH)

    results = {
        "dataset_source": "demonstration_sample" if use_demo else str(data_path or config.RAW_TRAIN_PATH),
        "n_days": int(len(daily)),
        "test_horizon_days": horizon,
        "models": {
            "holtwinters": {"label": "Holt-Winters Exponential Smoothing", "metrics": hw_metrics},
            "random_forest": {"label": "Random Forest (Lag Features)", "metrics": rf_metrics},
        },
    }
    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Sales Forecasting models.")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--store", type=int, default=None, help="Optional store_nbr filter.")
    parser.add_argument("--family", type=str, default=None, help="Optional product family filter.")
    parser.add_argument("--demo", action="store_true", help="Train on demonstration sample data.")
    args = parser.parse_args()

    if args.demo:
        print("[WARNING] Training in --demo mode on data/sample/sample_store_sales.csv.")

    try:
        res = train_and_evaluate(use_demo=args.demo, data_path=args.data, store_nbr=args.store, family=args.family)
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    for info in res["models"].values():
        m = info["metrics"]
        print(f"- {info['label']}: RMSE={m['rmse']:.2f} | MAE={m['mae']:.2f} | MAPE={m['mape_pct']:.2f}% | RMSLE={m['rmsle']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
