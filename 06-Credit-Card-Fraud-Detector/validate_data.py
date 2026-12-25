"""Validate Credit Card Fraud Detection dataset."""

import argparse
import sys
from pathlib import Path

import config
from src.data_loader import DatasetNotFoundError, DatasetValidationError, validate_dataset_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Credit Card Fraud dataset.")
    parser.add_argument("--path", type=Path, default=config.RAW_DATA_PATH)
    args = parser.parse_args()

    try:
        df = validate_dataset_file(args.path, require_target=True)
        fraud_count = int((df[config.TARGET_COLUMN] == 1).sum())
        fraud_pct = fraud_count / len(df) * 100
        print(f"[OK] Dataset validated: {args.path}")
        print(f"     Transactions: {len(df):,} | Fraud cases: {fraud_count:,} ({fraud_pct:.3f}%)")
        return 0
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
