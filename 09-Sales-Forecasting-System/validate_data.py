"""Validate Kaggle Store Sales dataset."""

import argparse
import sys
from pathlib import Path

import config
from src.data_loader import DatasetNotFoundError, DatasetValidationError, validate_dataset_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Store Sales dataset.")
    parser.add_argument("--path", type=Path, default=config.RAW_TRAIN_PATH)
    args = parser.parse_args()

    try:
        df = validate_dataset_file(args.path)
        print(f"[OK] Dataset validated: {args.path}")
        print(
            f"     Rows: {len(df):,} | Date range: {df['date'].min().date()} to {df['date'].max().date()} | "
            f"Stores: {df['store_nbr'].nunique()} | Families: {df['family'].nunique()}"
        )
        return 0
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
