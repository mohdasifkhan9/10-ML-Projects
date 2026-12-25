"""Automated tests for Sales Forecasting System."""

from pathlib import Path
import pytest

from predict import generate_future_forecast
from src.data_loader import DatasetNotFoundError, validate_dataset_file
from train import train_and_evaluate


def test_missing_dataset_raises_error(tmp_path: Path):
    with pytest.raises(DatasetNotFoundError):
        validate_dataset_file(tmp_path / "train.csv")


def test_train_and_forecast_demo():
    res = train_and_evaluate(use_demo=True, horizon=14)
    assert "holtwinters" in res["models"]
    assert "random_forest" in res["models"]

    fc = generate_future_forecast(days=10)
    assert len(fc) == 10
    assert (fc["forecast_ensemble"] >= 0).all()
