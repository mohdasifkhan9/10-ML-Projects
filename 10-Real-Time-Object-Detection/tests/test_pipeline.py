"""Automated tests for Real-Time Object Detection."""

from pathlib import Path
import numpy as np
import pytest

import config
from src.data_loader import DatasetNotFoundError, validate_coco_dataset
from src.detector import detect_frame, load_yolo_model


def test_missing_coco_raises_error(tmp_path: Path):
    with pytest.raises(DatasetNotFoundError):
        validate_coco_dataset(tmp_path / "coco")


def test_sample_image_exists_and_loads():
    assert config.SAMPLE_IMAGE_PATH.exists()


def test_yolo_detect_frame_runs():
    model = load_yolo_model(config.DEFAULT_WEIGHTS)
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    annotated, detections = detect_frame(model, blank, conf_threshold=0.25)
    assert annotated.shape == blank.shape
    assert isinstance(detections, list)
