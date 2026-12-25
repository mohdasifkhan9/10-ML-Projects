"""Configuration for the Movie Recommendation System."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = MODELS_DIR / "plots"

RAW_MOVIES_PATH = RAW_DATA_DIR / "movies.csv"
RAW_RATINGS_PATH = RAW_DATA_DIR / "ratings.csv"

SAMPLE_MOVIES_PATH = SAMPLE_DATA_DIR / "movies.csv"
SAMPLE_RATINGS_PATH = SAMPLE_DATA_DIR / "ratings.csv"

RECOMMENDER_ARTIFACT_PATH = MODELS_DIR / "recommender_artifacts.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
DEFAULT_TOP_N = 10
