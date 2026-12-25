"""Configuration for the Spam Message Classifier project."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = MODELS_DIR / "plots"

RAW_DATA_PATH = RAW_DATA_DIR / "SMSSpamCollection"
SAMPLE_DATA_PATH = SAMPLE_DATA_DIR / "sample_sms.tsv"

MODEL_PATH = MODELS_DIR / "spam_nb_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
LABEL_MAP = {"ham": 0, "spam": 1}
INV_LABEL_MAP = {0: "ham", 1: "spam"}
