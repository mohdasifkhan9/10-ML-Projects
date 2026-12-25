"""Configuration for Sales Forecasting System."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = MODELS_DIR / "plots"

RAW_TRAIN_PATH = RAW_DATA_DIR / "train.csv"
SAMPLE_DATA_PATH = SAMPLE_DATA_DIR / "sample_store_sales.csv"

ARTIFACT_PATH = MODELS_DIR / "sales_forecaster.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

REQUIRED_COLUMNS = ["date", "store_nbr", "family", "sales"]
RANDOM_STATE = 42
TEST_HORIZON_DAYS = 14
DEFAULT_FORECAST_DAYS = 14
LAG_FEATURES = ["dayofweek", "day", "month", "is_weekend", "lag_1", "lag_7", "rolling_mean_7"]
