"""COCO dataset validation utilities."""

from pathlib import Path
import config


class DatasetNotFoundError(FileNotFoundError):
    """Raised when local COCO dataset directory/config is missing."""


def validate_coco_dataset(coco_dir: Path = config.COCO_DIR) -> Path:
    """Verify local COCO dataset directory and coco.yaml exist."""
    yaml_path = Path(coco_dir) / "coco.yaml"
    images_dir = Path(coco_dir) / "images"
    if not Path(coco_dir).exists() or not (yaml_path.exists() or images_dir.exists()):
        raise DatasetNotFoundError(
            f"Local COCO dataset not found at '{coco_dir}'.\n"
            "Official URL: https://cocodataset.org/\n"
            "Note: Pretrained YOLOv8 weights (yolov8n.pt) already include 80 COCO classes for inference.\n"
            "To train/evaluate on local COCO images, place COCO images & 'coco.yaml' under 'data/raw/coco/'."
        )
    return Path(coco_dir)
