"""Automated tests for Clothing Image Classifier."""

from pathlib import Path
from PIL import Image
import pytest

import config
from predict import predict_image
from src.data_loader import DatasetNotFoundError, validate_fashion_mnist
from train import train_and_evaluate


def test_missing_fashion_mnist_raises_error(tmp_path: Path):
    with pytest.raises(DatasetNotFoundError):
        validate_fashion_mnist(tmp_path)


def test_train_and_predict_demo():
    res = train_and_evaluate(use_demo=True, epochs=2)
    assert config.MODEL_PATH.exists()
    assert "accuracy" in res["metrics"]

    img = Image.new("L", (28, 28), color=0)
    pred = predict_image(img)
    assert pred["predicted_class"] in config.CLASS_NAMES
    assert abs(sum(pred["probabilities"].values()) - 1.0) < 1e-2
