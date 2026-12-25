"""Automated tests for Handwritten Digit Recognizer."""

from pathlib import Path
from PIL import Image
import pytest

import config
from predict import predict_digit
from src.data_loader import DatasetNotFoundError, validate_mnist
from train import train_and_evaluate


def test_missing_mnist_raises_error(tmp_path: Path):
    with pytest.raises(DatasetNotFoundError):
        validate_mnist(tmp_path)


def test_train_and_predict_demo():
    res = train_and_evaluate(use_demo=True, epochs=2)
    assert config.MODEL_PATH.exists()
    assert "accuracy" in res["metrics"]

    img = Image.open(config.SAMPLE_DATA_DIR / "digit_0.png")
    pred = predict_digit(img)
    assert pred["predicted_digit"] in range(10)
    assert abs(sum(pred["probabilities"].values()) - 1.0) < 1e-2
