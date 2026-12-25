"""Data loading and validation for MNIST."""

from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

import config


class DatasetNotFoundError(FileNotFoundError):
    """Raised when MNIST IDX files are missing."""


def validate_mnist(raw_dir: Path = config.MNIST_RAW_DIR) -> bool:
    missing = [f for f in config.REQUIRED_IDX_FILES if not (Path(raw_dir) / f).exists()]
    if missing:
        uncompressed_ok = all((Path(raw_dir) / f.replace(".gz", "")).exists() for f in config.REQUIRED_IDX_FILES)
        if not uncompressed_ok:
            raise DatasetNotFoundError(
                f"MNIST dataset not found in '{raw_dir}'.\n"
                "Official URL: https://yann.lecun.com/exdb/mnist/\n"
                "Run 'python validate_data.py --download' or place the 4 IDX .gz files in:\n"
                f"  {raw_dir}"
            )
    return True


def get_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])


class SampleDigitDataset(Dataset):
    def __init__(self, sample_dir: Path = config.SAMPLE_DATA_DIR, transform=None):
        self.samples: list[tuple[Path, int]] = []
        self.transform = transform
        for digit in range(10):
            p = Path(sample_dir) / f"digit_{digit}.png"
            if p.exists():
                self.samples.append((p, digit))
        if not self.samples:
            raise DatasetNotFoundError(f"No sample digit PNGs found in '{sample_dir}'.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        p, label = self.samples[idx]
        img = Image.open(p).convert("L").resize((config.IMAGE_SIZE, config.IMAGE_SIZE))
        if self.transform:
            img = self.transform(img)
        return img, label


def load_dataloaders(
    use_demo: bool = False,
    batch_size: int = config.BATCH_SIZE,
    download: bool = False,
) -> tuple[DataLoader, DataLoader]:
    if use_demo:
        ds = SampleDigitDataset(transform=get_transforms())
        return (
            DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True),
            DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=False),
        )

    if not download:
        validate_mnist(config.MNIST_RAW_DIR)

    train_ds = datasets.MNIST(root=str(config.RAW_DATA_DIR), train=True, download=download, transform=get_transforms())
    test_ds = datasets.MNIST(root=str(config.RAW_DATA_DIR), train=False, download=download, transform=get_transforms())
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    )
