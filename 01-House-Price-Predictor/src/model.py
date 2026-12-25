"""Model definitions and training utilities for House Price Predictor."""

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

import config
from src.preprocessing import HouseFeatureEngineer, build_preprocessor


def build_model_pipeline(model_type: str = "random_forest") -> Pipeline:
    """Build a full preprocessing + regression pipeline.

    Args:
        model_type: Either 'linear_regression' or 'random_forest'.
    """
    if model_type == "linear_regression":
        estimator = LinearRegression()
    elif model_type == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=200,
            max_depth=16,
            min_samples_split=4,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    return Pipeline(
        steps=[
            ("feature_engineer", HouseFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("regressor", estimator),
        ]
    )
