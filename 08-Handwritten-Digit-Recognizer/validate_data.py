"""Validate (and optionally download) the MNIST dataset."""

import argparse
import sys

import config
from src.data_loader import DatasetNotFoundError, load_dataloaders, validate_mnist


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate MNIST dataset.")
    parser.add_argument("--download", action="store_true", help="Download MNIST using torchvision.")
    args = parser.parse_args()

    try:
        if args.download:
            train_loader, test_loader = load_dataloaders(use_demo=False, download=True)
            print(
                f"[OK] MNIST downloaded and validated: "
                f"{len(train_loader.dataset):,} train, {len(test_loader.dataset):,} test images."
            )
            return 0
        validate_mnist(config.MNIST_RAW_DIR)
        print(f"[OK] MNIST dataset validated at {config.MNIST_RAW_DIR}")
        return 0
    except DatasetNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
