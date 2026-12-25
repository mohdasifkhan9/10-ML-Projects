"""Validate (and optionally download) the Fashion-MNIST dataset."""

import argparse
import sys

import config
from src.data_loader import DatasetNotFoundError, load_dataloaders, validate_fashion_mnist


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Fashion-MNIST dataset.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download Fashion-MNIST into data/raw/ using torchvision.",
    )
    args = parser.parse_args()

    try:
        if args.download:
            print(f"Downloading Fashion-MNIST into {config.RAW_DATA_DIR}...")
            train_loader, test_loader = load_dataloaders(use_demo=False, download=True)
            print(
                f"[OK] Downloaded and validated Fashion-MNIST: "
                f"{len(train_loader.dataset):,} train, {len(test_loader.dataset):,} test images."
            )
            return 0

        validate_fashion_mnist(config.FASHION_MNIST_RAW_DIR)
        print(f"[OK] Fashion-MNIST dataset found and validated at {config.FASHION_MNIST_RAW_DIR}")
        return 0
    except DatasetNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
