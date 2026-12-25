"""CLI script to validate MovieLens dataset files."""

import argparse
import sys
from pathlib import Path

import config
from src.data_loader import DatasetNotFoundError, DatasetValidationError, validate_movielens_files


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate MovieLens dataset.")
    parser.add_argument("--movies", type=Path, default=config.RAW_MOVIES_PATH)
    parser.add_argument("--ratings", type=Path, default=config.RAW_RATINGS_PATH)
    args = parser.parse_args()

    try:
        movies, ratings = validate_movielens_files(args.movies, args.ratings)
        print(f"[OK] MovieLens dataset validated.")
        print(f"     Movies: {len(movies):,} | Ratings: {len(ratings):,} | Users: {ratings['userId'].nunique():,}")
        return 0
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
