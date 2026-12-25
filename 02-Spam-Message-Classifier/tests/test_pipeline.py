"""Automated tests for Spam Message Classifier."""

from pathlib import Path
import pytest

from predict import predict_message
from src.data_loader import DatasetNotFoundError, validate_dataset_file
from src.preprocessing import explain_text_preprocessing
from train import train_and_evaluate


def test_missing_dataset_raises_error(tmp_path: Path):
    with pytest.raises(DatasetNotFoundError):
        validate_dataset_file(tmp_path / "missing_file")


def test_text_preprocessing_normalization():
    steps = explain_text_preprocessing("Win $500 NOW at https://example.com!")
    assert "__url__" in steps["cleaned"]
    assert "__num__" in steps["cleaned"]
    assert "!" not in steps["cleaned"]


def test_train_and_predict_demo():
    results = train_and_evaluate(use_demo=True)
    assert results["n_rows"] == 30
    assert results["metrics"]["accuracy"] >= 0.5

    spam_res = predict_message("FREE cash prize! Call 09061701461 or visit http://win.com")
    assert spam_res["label"] in {"spam", "ham"}
    assert 0.0 <= spam_res["confidence"] <= 1.0

    with pytest.raises(ValueError):
        predict_message("   ")
