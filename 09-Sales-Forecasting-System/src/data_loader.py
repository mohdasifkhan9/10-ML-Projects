"""Data loading and validation for Store Sales Time Series."""

from pathlib import Path
import pandas as pd

import config


class DatasetNotFoundError(FileNotFoundError):
    """Raised when store sales train.csv is missing."""


class DatasetValidationError(ValueError):
    """Raised when required columns are missing or dataset is empty."""


def validate_dataset_file(data_path: Path = config.RAW_TRAIN_PATH) -> pd.DataFrame:
    path = Path(data_path)
    if not path.exists():
        raise DatasetNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Please download the Kaggle Store Sales dataset from:\n"
            "  https://www.kaggle.com/competitions/store-sales-time-series-forecasting\n"
            f"and place 'train.csv' at '{config.RAW_TRAIN_PATH}'."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise DatasetValidationError(f"Dataset at '{path}' is empty.")

    missing = [c for c in config.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetValidationError(f"Missing required columns: {missing}")

    df["date"] = pd.to_datetime(df["date"])
    return df


def aggregate_daily_sales(
    df: pd.DataFrame,
    store_nbr: int | None = None,
    family: str | None = None,
) -> pd.DataFrame:
    """Aggregate sales to a continuous daily time series."""
    filtered = df.copy()
    if store_nbr is not None:
        filtered = filtered[filtered["store_nbr"] == store_nbr]
    if family is not None:
        filtered = filtered[filtered["family"] == family]

    daily = (
        filtered.groupby("date", as_index=False)["sales"]
        .sum()
        .sort_values("date")
        .reset_index(drop=True)
    )
    full_idx = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    daily = daily.set_index("date").reindex(full_idx, fill_value=0.0).rename_axis("date").reset_index()
    return daily


def load_training_data(use_demo: bool = False, data_path: Path | None = None) -> pd.DataFrame:
    if data_path is not None:
        target_path = Path(data_path)
    elif use_demo:
        target_path = config.SAMPLE_DATA_PATH
    else:
        target_path = config.RAW_TRAIN_PATH
    return validate_dataset_file(target_path)
