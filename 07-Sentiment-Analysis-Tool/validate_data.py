"""Validate IMDb Reviews dataset."""

import argparse
import sys
from pathlib import Path

from src.data_loader import DatasetNotFoundError, DatasetValidationError, validate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate IMDb Reviews dataset.")
    parser.add_argument("--path", type=Path, default=None)
    args = parser.parse_args()

    try:
        df = validate_dataset(args.path)
        counts = df["sentiment"].value_counts().to_dict()
        print(f"[OK] Dataset validated: {len(df):,} reviews | Distribution: {counts}")
        return 0
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
