"""Data loading and validation for UCI SMS Spam Collection."""

from pathlib import Path
import pandas as pd

import config


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the SMS Spam Collection file is missing."""


class DatasetValidationError(ValueError):
    """Raised when the dataset format or labels are invalid."""


def validate_dataset_file(data_path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Load and validate the tab-separated SMS Spam Collection file."""
    path = Path(data_path)
    if not path.exists():
        raise DatasetNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Please download the UCI SMS Spam Collection dataset from:\n"
            "  https://archive.ics.uci.edu/dataset/228/sms+spam+collection\n"
            f"and place 'SMSSpamCollection' at '{config.RAW_DATA_PATH}'.\n"
            "See data/README.md for details."
        )

    df = pd.read_csv(path, sep="\t", header=None, names=["label", "message"], encoding="utf-8", on_bad_lines="skip")
    df = df.dropna(subset=["label", "message"])
    if df.empty:
        raise DatasetValidationError(f"Dataset at '{path}' is empty or could not be parsed.")

    df["label"] = df["label"].astype(str).str.strip().str.lower()
    valid_labels = set(config.LABEL_MAP.keys())
    unknown = set(df["label"].unique()) - valid_labels
    if unknown:
        raise DatasetValidationError(f"Unexpected labels found: {unknown}. Expected only {valid_labels}.")

    return df.reset_index(drop=True)


def load_training_data(use_demo: bool = False, data_path: Path | None = None) -> pd.DataFrame:
    """Load official dataset or explicit demonstration sample."""
    if data_path is not None:
        target_path = Path(data_path)
    elif use_demo:
        target_path = config.SAMPLE_DATA_PATH
    else:
        target_path = config.RAW_DATA_PATH
    return validate_dataset_file(target_path)
