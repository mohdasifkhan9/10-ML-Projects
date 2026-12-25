"""Data loading and validation for MovieLens datasets."""

from pathlib import Path
import pandas as pd

import config


class DatasetNotFoundError(FileNotFoundError):
    """Raised when MovieLens CSV files are missing."""


class DatasetValidationError(ValueError):
    """Raised when MovieLens CSV files lack required columns or rows."""


def validate_movielens_files(
    movies_path: Path = config.RAW_MOVIES_PATH,
    ratings_path: Path = config.RAW_RATINGS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate MovieLens movies.csv and ratings.csv."""
    for p, name in [(movies_path, "movies.csv"), (ratings_path, "ratings.csv")]:
        if not Path(p).exists():
            raise DatasetNotFoundError(
                f"Required file '{name}' not found at '{p}'.\n"
                "Please download MovieLens (ml-latest-small) from:\n"
                "  https://grouplens.org/datasets/movielens/\n"
                f"and place 'movies.csv' and 'ratings.csv' inside '{config.RAW_DATA_DIR}'."
            )

    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)

    if movies.empty or ratings.empty:
        raise DatasetValidationError("movies.csv or ratings.csv is empty.")

    for col in ("movieId", "title", "genres"):
        if col not in movies.columns:
            raise DatasetValidationError(f"movies.csv missing required column '{col}'.")

    for col in ("userId", "movieId", "rating"):
        if col not in ratings.columns:
            raise DatasetValidationError(f"ratings.csv missing required column '{col}'.")

    return movies, ratings


def load_movielens_data(use_demo: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load official MovieLens data or explicit demonstration sample."""
    if use_demo:
        return validate_movielens_files(config.SAMPLE_MOVIES_PATH, config.SAMPLE_RATINGS_PATH)
    return validate_movielens_files(config.RAW_MOVIES_PATH, config.RAW_RATINGS_PATH)
