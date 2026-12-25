"""Churn classification models and factor extraction."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config
from src.preprocessing import TelcoCleaner, build_preprocessor


def build_churn_pipeline(model_type: str = "random_forest") -> Pipeline:
    if model_type == "logistic_regression":
        clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        )
    elif model_type == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    return Pipeline(
        steps=[
            ("cleaner", TelcoCleaner()),
            ("preprocessor", build_preprocessor()),
            ("classifier", clf),
        ]
    )


def get_top_churn_factors(pipeline: Pipeline, top_n: int = 10) -> pd.DataFrame:
    """Extract top feature importances or absolute logistic coefficients."""
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    names = preprocessor.get_feature_names_out()

    if hasattr(clf, "feature_importances_"):
        scores = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        scores = abs(clf.coef_[0])
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    return (
        pd.DataFrame({"feature": names, "importance": scores})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
