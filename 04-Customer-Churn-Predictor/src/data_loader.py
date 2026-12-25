"""Data loading and validation for Telco Customer Churn."""

from pathlib import Path
import pandas as pd

import config


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the Telco Customer Churn CSV is missing."""


class DatasetValidationError(ValueError):
    """Raised when required columns or target values are missing."""


def validate_dataset_file(data_path: Path = config.RAW_DATA_PATH, require_target: bool = True) -> pd.DataFrame:
    """Load and validate the Telco Customer Churn CSV."""
    path = Path(data_path)
    if not path.exists():
        raise DatasetNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Please download the Telco Customer Churn dataset from:\n"
            "  https://www.kaggle.com/datasets/blastchar/telco-customer-churn\n"
            f"and place 'WA_Fn-UseC_-Telco-Customer-Churn.csv' at '{config.RAW_DATA_PATH}'."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise DatasetValidationError(f"Dataset at '{path}' is empty.")

    required = list(config.FEATURE_COLUMNS)
    if require_target:
        required.append(config.TARGET_COLUMN)

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DatasetValidationError(f"Missing required columns: {missing}")

    return df


def load_training_data(use_demo: bool = False, data_path: Path | None = None) -> pd.DataFrame:
    if data_path is not None:
        target_path = Path(data_path)
    elif use_demo:
        target_path = config.SAMPLE_DATA_PATH
    else:
        target_path = config.RAW_DATA_PATH
    return validate_dataset_file(target_path, require_target=True)
