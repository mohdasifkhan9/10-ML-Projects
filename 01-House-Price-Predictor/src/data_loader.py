"""Data loading and validation utilities for House Price Predictor."""

from pathlib import Path
import pandas as pd

import config


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the required dataset file is not found."""


class DatasetValidationError(ValueError):
    """Raised when the dataset is missing required columns or is empty."""


def validate_dataset_file(
    data_path: Path = config.RAW_TRAIN_PATH,
    require_target: bool = True,
) -> pd.DataFrame:
    """Load and validate a house price CSV dataset.

    Args:
        data_path: Path to the CSV file.
        require_target: Whether SalePrice target column must be present.

    Returns:
        Validated pandas DataFrame.

    Raises:
        DatasetNotFoundError: If the file does not exist.
        DatasetValidationError: If required columns are missing or file is empty.
    """
    path = Path(data_path)
    if not path.exists():
        raise DatasetNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Please download the Kaggle House Prices dataset from:\n"
            "  https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques\n"
            f"and place 'train.csv' at '{config.RAW_TRAIN_PATH}'.\n"
            "See data/README.md for step-by-step instructions."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise DatasetValidationError(f"Dataset at '{path}' is empty.")

    expected_cols = list(config.REQUIRED_COLUMNS)
    if require_target:
        expected_cols.append(config.TARGET_COLUMN)

    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        raise DatasetValidationError(
            f"Dataset at '{path}' is missing required columns: {missing_cols}"
        )

    if require_target and df[config.TARGET_COLUMN].dropna().empty:
        raise DatasetValidationError(
            f"Target column '{config.TARGET_COLUMN}' contains only missing values."
        )

    return df


def load_training_data(use_demo: bool = False, data_path: Path | None = None) -> pd.DataFrame:
    """Load training data from official raw path or explicit demo path.

    Never silently substitutes sample data when the official dataset is missing.
    """
    if data_path is not None:
        target_path = Path(data_path)
    elif use_demo:
        target_path = config.SAMPLE_DATA_PATH
    else:
        target_path = config.RAW_TRAIN_PATH

    return validate_dataset_file(target_path, require_target=True)
