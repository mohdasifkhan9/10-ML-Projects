"""CLI script to validate the Kaggle House Prices dataset."""

import argparse
import sys
from pathlib import Path

import config
from src.data_loader import DatasetNotFoundError, DatasetValidationError, validate_dataset_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate House Prices dataset.")
    parser.add_argument(
        "--path",
        type=Path,
        default=config.RAW_TRAIN_PATH,
        help="Path to the dataset CSV file (default: data/raw/train.csv).",
    )
    args = parser.parse_args()

    try:
        df = validate_dataset_file(args.path, require_target=True)
        print(f"[OK] Dataset validated successfully: {args.path}")
        print(f"     Rows: {len(df):,} | Columns: {len(df.columns)}")
        print(f"     Target '{config.TARGET_COLUMN}' range: ${df[config.TARGET_COLUMN].min():,.0f} - ${df[config.TARGET_COLUMN].max():,.0f}")
        return 0
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
