"""Configuration for Sentiment Analysis Tool (IMDb Reviews)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
ACL_IMDB_DIR = RAW_DATA_DIR / "aclImdb"
RAW_CSV_PATH = RAW_DATA_DIR / "imdb_reviews.csv"
SAMPLE_DATA_PATH = DATA_DIR / "sample" / "sample_reviews.csv"

MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = MODELS_DIR / "plots"

MODEL_PATH = MODELS_DIR / "sentiment_logreg_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
LABEL_MAP = {"negative": 0, "positive": 1}
INV_LABEL_MAP = {0: "Negative", 1: "Positive"}
