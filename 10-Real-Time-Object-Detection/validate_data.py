"""Validate local COCO dataset directory."""

import argparse
import sys
from pathlib import Path

import config
from src.data_loader import DatasetNotFoundError, validate_coco_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate local COCO dataset.")
    parser.add_argument("--path", type=Path, default=config.COCO_DIR)
    args = parser.parse_args()

    try:
        coco_path = validate_coco_dataset(args.path)
        print(f"[OK] Local COCO dataset validated at {coco_path}")
        return 0
    except DatasetNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
