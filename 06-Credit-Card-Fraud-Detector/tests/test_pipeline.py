"""Automated tests for Credit Card Fraud Detector."""

from pathlib import Path
import pandas as pd
import pytest

import config
from predict import predict_batch, predict_transaction
from src.data_loader import DatasetNotFoundError, validate_dataset_file
from train import train_and_evaluate


def test_missing_dataset_raises_error(tmp_path: Path):
    with pytest.raises(DatasetNotFoundError):
        validate_dataset_file(tmp_path / "creditcard.csv")


def test_train_and_predict_demo():
    res = train_and_evaluate(use_demo=True)
    assert "random_forest" in res["models"]
    assert "isolation_forest" in res["models"]

    sample_df = pd.read_csv(config.SAMPLE_DATA_PATH)
    tx = sample_df.iloc[0][config.FEATURE_COLUMNS].to_dict()
    pred = predict_transaction(tx)
    assert pred["prediction"] in {"Fraud", "Legitimate"}
    assert 0.0 <= pred["fraud_probability"] <= 1.0

    batch_out = predict_batch(sample_df.drop(columns=[config.TARGET_COLUMN]))
    assert len(batch_out) == len(sample_df)
