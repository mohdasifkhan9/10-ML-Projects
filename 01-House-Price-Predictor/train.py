"""Train Linear Regression and Random Forest models for House Price Prediction."""

import argparse
import json
import sys
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

import config
from src.data_loader import DatasetNotFoundError, DatasetValidationError, load_training_data
from src.evaluate import evaluate_regression
from src.model import build_model_pipeline
from src.visualize import plot_actual_vs_predicted, plot_feature_importances


def train_and_evaluate(use_demo: bool = False, data_path: Path | None = None) -> dict:
    """Run training, evaluation, and artifact saving."""
    df = load_training_data(use_demo=use_demo, data_path=data_path)

    X = df[config.REQUIRED_COLUMNS].copy()
    y = df[config.TARGET_COLUMN].astype(float).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    results = {
        "dataset_source": "demonstration_sample" if use_demo else str(data_path or config.RAW_TRAIN_PATH),
        "n_rows": int(len(df)),
        "models": {},
    }

    model_specs = [
        ("linear_regression", "Linear Regression", config.LINEAR_MODEL_PATH),
        ("random_forest", "Random Forest Regressor", config.RF_MODEL_PATH),
    ]

    for key, label, artifact_path in model_specs:
        pipeline = build_model_pipeline(key)
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        metrics = evaluate_regression(y_test, y_pred)

        joblib.dump(pipeline, artifact_path)
        results["models"][key] = {"label": label, "metrics": metrics}

        plot_actual_vs_predicted(
            y_test,
            y_pred,
            label,
            config.PLOTS_DIR / f"{key}_actual_vs_predicted.png",
        )
        if key == "random_forest":
            plot_feature_importances(
                pipeline,
                config.PLOTS_DIR / "random_forest_feature_importances.png",
            )

    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Train House Price Predictor models.")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional custom CSV path (default: data/raw/train.csv).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Train on small demonstration sample data (data/sample/sample_houses.csv) for testing only.",
    )
    args = parser.parse_args()

    if args.demo:
        print("[WARNING] Running in --demo mode using small demonstration data (data/sample/sample_houses.csv).")
        print("          Download the real Kaggle dataset for production-grade models.")

    try:
        results = train_and_evaluate(use_demo=args.demo, data_path=args.data)
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"\nTraining complete on {results['n_rows']} rows.")
    for key, info in results["models"].items():
        m = info["metrics"]
        print(
            f"  - {info['label']}: RMSE=${m['rmse']:,.2f} | MAE=${m['mae']:,.2f} | R2={m['r2']:.4f} | RMSLE={m['rmsle']:.4f}"
        )
    print(f"\nArtifacts saved to: {config.MODELS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
