"""Automated tests for Customer Churn Predictor."""

from pathlib import Path
import pytest

from predict import predict_customer
from src.data_loader import DatasetNotFoundError, validate_dataset_file
from train import train_and_evaluate


def test_missing_dataset_raises_error(tmp_path: Path):
    with pytest.raises(DatasetNotFoundError):
        validate_dataset_file(tmp_path / "missing.csv")


def test_train_and_predict_demo():
    res = train_and_evaluate(use_demo=True)
    assert "logistic_regression" in res["models"]
    assert "random_forest" in res["models"]

    sample_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.0,
        "TotalCharges": 190.0,
    }
    pred = predict_customer(sample_customer, model_type="random_forest")
    assert pred["churn_prediction"] in {"Yes", "No"}
    assert 0.0 <= pred["churn_probability"] <= 1.0
    assert len(pred["risk_factors"]) > 0
