"""Train Random Forest (with SMOTE) and Isolation Forest for Fraud Detection."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

import config
from src.data_loader import DatasetNotFoundError, DatasetValidationError, load_training_data
from src.evaluate import evaluate_fraud_model, plot_confusion_matrix
from src.model import build_isolation_forest_pipeline, build_rf_fraud_pipeline


def train_and_evaluate(use_demo: bool = False, data_path: Path | None = None) -> dict:
    df = load_training_data(use_demo=use_demo, data_path=data_path)
    X = df[config.FEATURE_COLUMNS].copy()
    y = df[config.TARGET_COLUMN].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    minority_count = int((y_train == 1).sum())
    rf_pipe = build_rf_fraud_pipeline(use_smote=True, minority_count=minority_count)
    rf_pipe.fit(X_train, y_train)
    rf_pred = rf_pipe.predict(X_test)
    rf_prob = rf_pipe.predict_proba(X_test)[:, 1]
    rf_metrics = evaluate_fraud_model(y_test, rf_pred, rf_prob)
    joblib.dump(rf_pipe, config.RF_MODEL_PATH)
    plot_confusion_matrix(y_test, rf_pred, "Random Forest + SMOTE", config.PLOTS_DIR / "rf_cm.png")

    fraud_rate = float(np.mean(y_train))
    iso_pipe = build_isolation_forest_pipeline(contamination=max(0.002, fraud_rate))
    iso_pipe.fit(X_train)
    # IsolationForest outputs -1 for anomaly (fraud) and 1 for normal (legit)
    iso_raw_pred = iso_pipe.predict(X_test)
    iso_pred = (iso_raw_pred == -1).astype(int)
    # Negate decision_function so higher score = higher anomaly/fraud likelihood
    iso_score = -iso_pipe.decision_function(X_test)
    iso_metrics = evaluate_fraud_model(y_test, iso_pred, iso_score)
    joblib.dump(iso_pipe, config.ISO_MODEL_PATH)
    plot_confusion_matrix(y_test, iso_pred, "Isolation Forest", config.PLOTS_DIR / "iso_cm.png")

    results = {
        "dataset_source": "demonstration_sample" if use_demo else str(data_path or config.RAW_DATA_PATH),
        "n_rows": int(len(df)),
        "fraud_rate": round(float(np.mean(y)), 5),
        "models": {
            "random_forest": {"label": "Random Forest + SMOTE", "metrics": rf_metrics},
            "isolation_forest": {"label": "Isolation Forest (Anomaly)", "metrics": iso_metrics},
        },
    }
    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Credit Card Fraud Detector.")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--demo", action="store_true", help="Train on demonstration sample data.")
    args = parser.parse_args()

    if args.demo:
        print("[WARNING] Training in --demo mode on data/sample/sample_creditcard.csv.")

    try:
        res = train_and_evaluate(use_demo=args.demo, data_path=args.data)
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    for info in res["models"].values():
        m = info["metrics"]
        print(
            f"- {info['label']}: Precision={m['precision']:.4f} | Recall={m['recall']:.4f} | "
            f"F1={m['f1']:.4f} | ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
