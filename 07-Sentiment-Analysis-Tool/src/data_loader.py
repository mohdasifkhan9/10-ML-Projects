"""Data loading and validation for IMDb Reviews."""

from pathlib import Path
import pandas as pd

import config


class DatasetNotFoundError(FileNotFoundError):
    """Raised when IMDb dataset is not found."""


class DatasetValidationError(ValueError):
    """Raised when IMDb dataset format is invalid."""


def _load_acl_imdb_folder(acl_dir: Path) -> pd.DataFrame:
    records = []
    for split in ("train", "test"):
        for sentiment in ("pos", "neg"):
            folder = acl_dir / split / sentiment
            if not folder.exists():
                continue
            label = "positive" if sentiment == "pos" else "negative"
            for txt_file in folder.glob("*.txt"):
                records.append(
                    {"review": txt_file.read_text(encoding="utf-8", errors="ignore"), "sentiment": label}
                )
    return pd.DataFrame(records)


def validate_dataset(data_path: Path | None = None) -> pd.DataFrame:
    """Load and validate IMDb reviews from aclImdb directory or CSV."""
    if data_path is not None:
        p = Path(data_path)
        if not p.exists():
            raise DatasetNotFoundError(f"Dataset not found at '{p}'.")
        if p.is_dir():
            df = _load_acl_imdb_folder(p)
        else:
            df = pd.read_csv(p)
    elif (config.ACL_IMDB_DIR / "train" / "pos").exists():
        df = _load_acl_imdb_folder(config.ACL_IMDB_DIR)
    elif config.RAW_CSV_PATH.exists():
        df = pd.read_csv(config.RAW_CSV_PATH)
    else:
        raise DatasetNotFoundError(
            "IMDb Reviews dataset not found.\n"
            "Official URL: https://ai.stanford.edu/~amaas/data/sentiment/\n"
            f"Extract 'aclImdb' into '{config.RAW_DATA_DIR}' or place 'imdb_reviews.csv' at '{config.RAW_CSV_PATH}'."
        )

    if df.empty or "review" not in df.columns or "sentiment" not in df.columns:
        raise DatasetValidationError("Dataset must contain non-empty 'review' and 'sentiment' columns.")

    df = df.dropna(subset=["review", "sentiment"]).copy()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
    return df.reset_index(drop=True)


def load_training_data(use_demo: bool = False, data_path: Path | None = None) -> pd.DataFrame:
    if use_demo:
        return validate_dataset(config.SAMPLE_DATA_PATH)
    return validate_dataset(data_path)
