"""Automated tests for Sentiment Analysis Tool."""

from pathlib import Path
import pytest

from predict import predict_batch_reviews, predict_sentiment
from src.data_loader import DatasetNotFoundError, validate_dataset
from src.preprocessing import preprocess_review
from train import train_and_evaluate


def test_missing_dataset_raises_error(tmp_path: Path):
    with pytest.raises(DatasetNotFoundError):
        validate_dataset(tmp_path / "missing_imdb")


def test_nltk_preprocessing_keeps_negation():
    cleaned = preprocess_review("<br>This movie was NOT good at all!</br>")
    assert "not" in cleaned
    assert "br" not in cleaned


def test_train_and_predict_demo():
    res = train_and_evaluate(use_demo=True)
    assert res["n_rows"] == 30

    single = predict_sentiment("An absolute masterpiece, loved every minute!")
    assert single["sentiment"] in {"Positive", "Negative"}
    assert 0.0 <= single["confidence"] <= 1.0

    batch = predict_batch_reviews(["Great film!", "Terrible waste of time."])
    assert len(batch) == 2
