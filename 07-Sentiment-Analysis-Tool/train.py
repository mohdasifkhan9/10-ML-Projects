"""Train TF-IDF + Logistic Regression sentiment classifier."""

import argparse
import json
import sys
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

import config
from src.data_loader import DatasetNotFoundError, DatasetValidationError, load_training_data
from src.evaluate import evaluate_sentiment, plot_confusion_matrix
from src.model import build_sentiment_pipeline


def train_and_evaluate(use_demo: bool = False, data_path: Path | None = None) -> dict:
    df = load_training_data(use_demo=use_demo, data_path=data_path)
    X = df["review"].astype(str).tolist()
    y = df["sentiment"].map(config.LABEL_MAP).to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )

    pipe = build_sentiment_pipeline()
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    metrics = evaluate_sentiment(y_test, y_pred, y_prob)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, config.MODEL_PATH)
    plot_confusion_matrix(y_test, y_pred, config.PLOTS_DIR / "confusion_matrix.png")

    results = {
        "dataset_source": "demonstration_sample" if use_demo else str(data_path or config.RAW_DATA_DIR),
        "n_rows": int(len(df)),
        "metrics": metrics,
    }
    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Sentiment Analysis model.")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--demo", action="store_true", help="Train on demonstration sample reviews.")
    args = parser.parse_args()

    if args.demo:
        print("[WARNING] Training in --demo mode on data/sample/sample_reviews.csv.")

    try:
        res = train_and_evaluate(use_demo=args.demo, data_path=args.data)
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    m = res["metrics"]
    print(f"Training complete ({res['n_rows']} reviews): Accuracy={m['accuracy']:.4f} | F1={m['f1']:.4f} | ROC-AUC={m['roc_auc']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
