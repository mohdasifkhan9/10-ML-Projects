"""Configuration for Credit Card Fraud Detector."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = MODELS_DIR / "plots"

RAW_DATA_PATH = RAW_DATA_DIR / "creditcard.csv"
SAMPLE_DATA_PATH = SAMPLE_DATA_DIR / "sample_creditcard.csv"

RF_MODEL_PATH = MODELS_DIR / "rf_fraud_pipeline.joblib"
ISO_MODEL_PATH = MODELS_DIR / "isolation_forest_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_COLUMN = "Class"
PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = ["Time"] + PCA_COLUMNS + ["Amount"]
