"""Data loading and validation for Fashion-MNIST."""

from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

import config


class DatasetNotFoundError(FileNotFoundError):
    """Raised when Fashion-MNIST IDX files are missing."""


def validate_fashion_mnist(raw_dir: Path = config.FASHION_MNIST_RAW_DIR) -> bool:
    """Verify that Fashion-MNIST .gz files exist in raw_dir."""
    missing = [f for f in config.REQUIRED_IDX_FILES if not (Path(raw_dir) / f).exists()]
    # torchvision also extracts uncompressed ubyte files alongside .gz
    if missing:
        uncompressed_ok = all((Path(raw_dir) / f.replace(".gz", "")).exists() for f in config.REQUIRED_IDX_FILES)
        if not uncompressed_ok:
            raise DatasetNotFoundError(
                f"Fashion-MNIST dataset not found in '{raw_dir}'.\n"
                "Official URL: https://github.com/zalandoresearch/fashion-mnist\n"
                "Run 'python validate_data.py --download' or place the 4 IDX .gz files in:\n"
                f"  {raw_dir}"
            )
    return True


def get_train_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])


def get_eval_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])


class SampleFashionDataset(Dataset):
    """Tiny synthetic demonstration dataset from data/sample/ PNGs."""

    def __init__(self, sample_dir: Path = config.SAMPLE_DATA_DIR, transform=None):
        self.samples: list[tuple[Path, int]] = []
        self.transform = transform
        for idx, _ in enumerate(config.CLASS_NAMES):
            img_path = Path(sample_dir) / f"class_{idx}.png"
            if img_path.exists():
                self.samples.append((img_path, idx))
        if not self.samples:
            raise DatasetNotFoundError(
                f"No demonstration sample images found in '{sample_dir}'."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("L").resize((config.IMAGE_SIZE, config.IMAGE_SIZE))
        if self.transform:
            img = self.transform(img)
        return img, label


def load_dataloaders(
    use_demo: bool = False,
    batch_size: int = config.BATCH_SIZE,
    download: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Return train and test DataLoaders."""
    if use_demo:
        ds_train = SampleFashionDataset(transform=get_eval_transforms())
        ds_test = SampleFashionDataset(transform=get_eval_transforms())
        return (
            DataLoader(ds_train, batch_size=min(batch_size, len(ds_train)), shuffle=True),
            DataLoader(ds_test, batch_size=min(batch_size, len(ds_test)), shuffle=False),
        )

    if not download:
        validate_fashion_mnist(config.FASHION_MNIST_RAW_DIR)

    train_ds = datasets.FashionMNIST(
        root=str(config.RAW_DATA_DIR),
        train=True,
        download=download,
        transform=get_train_transforms(),
    )
    test_ds = datasets.FashionMNIST(
        root=str(config.RAW_DATA_DIR),
        train=False,
        download=download,
        transform=get_eval_transforms(),
    )
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    )
