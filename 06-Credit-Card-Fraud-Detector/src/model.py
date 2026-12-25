"""Random Forest (with SMOTE / class_weight) and Isolation Forest models."""

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

import config


def build_rf_fraud_pipeline(use_smote: bool = True, minority_count: int = 10) -> Pipeline | ImbPipeline:
    """Build supervised Random Forest fraud classifier with class imbalance handling."""
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        class_weight="balanced",
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )

    if use_smote and minority_count >= 2:
        k_neighbors = min(5, minority_count - 1)
        return ImbPipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                ("smote", SMOTE(k_neighbors=k_neighbors, random_state=config.RANDOM_STATE)),
                ("classifier", rf),
            ]
        )

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("classifier", rf),
        ]
    )


def build_isolation_forest_pipeline(contamination: float = 0.01) -> Pipeline:
    """Build unsupervised Isolation Forest anomaly detector."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            (
                "detector",
                IsolationForest(
                    n_estimators=150,
                    contamination=min(0.49, max(0.001, contamination)),
                    random_state=config.RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
