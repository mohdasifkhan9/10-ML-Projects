"""Configuration settings for the House Price Predictor project."""

from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = MODELS_DIR / "plots"

# Dataset paths
RAW_TRAIN_PATH = RAW_DATA_DIR / "train.csv"
RAW_TEST_PATH = RAW_DATA_DIR / "test.csv"
SAMPLE_DATA_PATH = SAMPLE_DATA_DIR / "sample_houses.csv"

# Model artifacts
LINEAR_MODEL_PATH = MODELS_DIR / "linear_regression_pipeline.joblib"
RF_MODEL_PATH = MODELS_DIR / "random_forest_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Training configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_COLUMN = "SalePrice"

# Core features used for interactive prediction and validation
REQUIRED_COLUMNS = [
    "MSSubClass",
    "MSZoning",
    "LotArea",
    "Neighborhood",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "GrLivArea",
    "BsmtFullBath",
    "BsmtHalfBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "TotRmsAbvGrd",
    "GarageCars",
    "GarageArea",
    "YrSold",
]

NUMERIC_FEATURES = [
    "MSSubClass",
    "LotArea",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "GrLivArea",
    "BsmtFullBath",
    "BsmtHalfBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "TotRmsAbvGrd",
    "GarageCars",
    "GarageArea",
    "YrSold",
    "TotalSF",
    "HouseAge",
    "RemodAge",
    "TotalBath",
]

CATEGORICAL_FEATURES = [
    "MSZoning",
    "Neighborhood",
]

NEIGHBORHOOD_OPTIONS = [
    "CollgCr", "Veenker", "Crawfor", "NoRidge", "Mitchel", "Somerst",
    "NWAmes", "OldTown", "BrkSide", "Sawyer", "NridgHt", "NAmes",
    "SawyerW", "IDOTRR", "MeadowV", "Edwards", "Timber", "Gilbert",
    "StoneBr", "ClearCr", "NPkVill", "Blmngtn", "BrDale", "SWISU", "Blueste",
]

MSZONING_OPTIONS = ["RL", "RM", "FV", "RH", "C (all)"]
