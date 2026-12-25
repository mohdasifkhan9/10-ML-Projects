"""Train Logistic Regression and Random Forest models for Customer Churn."""

import argparse
import json
import sys
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

import config
from src.data_loader import DatasetNotFoundError, DatasetValidationError, load_training_data
from src.evaluate import evaluate_churn, plot_churn_factors, plot_confusion_matrix
from src.model import build_churn_pipeline, get_top_churn_factors


def train_and_evaluate(use_demo: bool = False, data_path: Path | None = None) -> dict:
    df = load_training_data(use_demo=use_demo, data_path=data_path)
    X = df[config.FEATURE_COLUMNS].copy()
    y = (df[config.TARGET_COLUMN].astype(str).str.strip() == "Yes").astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    results = {
        "dataset_source": "demonstration_sample" if use_demo else str(data_path or config.RAW_DATA_PATH),
        "n_rows": int(len(df)),
        "models": {},
    }

    for key, label, artifact_path in [
        ("logistic_regression", "Logistic Regression", config.LOGISTIC_MODEL_PATH),
        ("random_forest", "Random Forest", config.RF_MODEL_PATH),
    ]:
        pipe = build_churn_pipeline(key)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_churn(y_test, y_pred, y_prob)

        joblib.dump(pipe, artifact_path)
        plot_confusion_matrix(y_test, y_pred, label, config.PLOTS_DIR / f"{key}_cm.png")

        top_factors = get_top_churn_factors(pipe, top_n=10)
        if key == "random_forest":
            plot_churn_factors(top_factors, config.PLOTS_DIR / "top_churn_factors.png")

        results["models"][key] = {
            "label": label,
            "metrics": metrics,
            "top_factors": top_factors.to_dict(orient="records"),
        }

    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Customer Churn models.")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--demo", action="store_true", help="Train on demonstration sample data.")
    args = parser.parse_args()

    if args.demo:
        print("[WARNING] Training in --demo mode on data/sample/sample_telco_churn.csv.")

    try:
        results = train_and_evaluate(use_demo=args.demo, data_path=args.data)
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    for info in results["models"].values():
        m = info["metrics"]
        print(
            f"- {info['label']}: Accuracy={m['accuracy']:.4f} | Precision={m['precision']:.4f} | "
            f"Recall={m['recall']:.4f} | F1={m['f1']:.4f} | ROC-AUC={m['roc_auc']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
