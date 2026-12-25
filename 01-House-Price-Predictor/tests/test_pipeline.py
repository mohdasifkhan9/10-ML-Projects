"""Automated tests for the House Price Predictor pipeline."""

from pathlib import Path
import pytest

import config
from predict import predict_batch, predict_single
from src.data_loader import DatasetNotFoundError, load_training_data, validate_dataset_file
from train import train_and_evaluate


def test_missing_dataset_raises_clear_error(tmp_path: Path):
    missing_path = tmp_path / "nonexistent_train.csv"
    with pytest.raises(DatasetNotFoundError) as exc_info:
        validate_dataset_file(missing_path)
    assert "kaggle.com" in str(exc_info.value).lower()


def test_load_sample_demo_data():
    df = load_training_data(use_demo=True)
    assert len(df) == 30
    assert config.TARGET_COLUMN in df.columns


def test_train_and_predict_on_demo_data():
    results = train_and_evaluate(use_demo=True)
    assert "linear_regression" in results["models"]
    assert "random_forest" in results["models"]
    assert config.LINEAR_MODEL_PATH.exists()
    assert config.RF_MODEL_PATH.exists()

    sample_house = {
        "MSSubClass": 60,
        "MSZoning": "RL",
        "LotArea": 9500,
        "Neighborhood": "CollgCr",
        "OverallQual": 7,
        "OverallCond": 5,
        "YearBuilt": 2003,
        "YearRemodAdd": 2004,
        "TotalBsmtSF": 900,
        "1stFlrSF": 1000,
        "2ndFlrSF": 800,
        "GrLivArea": 1800,
        "BsmtFullBath": 1,
        "BsmtHalfBath": 0,
        "FullBath": 2,
        "HalfBath": 1,
        "BedroomAbvGr": 3,
        "TotRmsAbvGrd": 7,
        "GarageCars": 2,
        "GarageArea": 540,
        "YrSold": 2008,
    }
    pred_rf = predict_single(sample_house, model_type="random_forest")
    pred_lr = predict_single(sample_house, model_type="linear_regression")
    assert pred_rf > 0
    assert pred_lr > 0

    df_sample = load_training_data(use_demo=True).drop(columns=[config.TARGET_COLUMN])
    batch_preds = predict_batch(df_sample, model_type="random_forest")
    assert len(batch_preds) == len(df_sample)
    assert (batch_preds > 0).all()
