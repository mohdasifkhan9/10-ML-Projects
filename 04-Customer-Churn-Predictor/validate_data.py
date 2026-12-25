"""Validate Telco Customer Churn dataset."""

import argparse
import sys
from pathlib import Path

import config
from src.data_loader import DatasetNotFoundError, DatasetValidationError, validate_dataset_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Telco Customer Churn dataset.")
    parser.add_argument("--path", type=Path, default=config.RAW_DATA_PATH)
    args = parser.parse_args()

    try:
        df = validate_dataset_file(args.path, require_target=True)
        counts = df[config.TARGET_COLUMN].value_counts().to_dict()
        print(f"[OK] Dataset validated: {args.path}")
        print(f"     Rows: {len(df):,} | Churn distribution: {counts}")
        return 0
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
