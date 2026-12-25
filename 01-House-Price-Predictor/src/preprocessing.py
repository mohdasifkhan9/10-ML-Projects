"""Feature engineering and scikit-learn preprocessing pipeline."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config


class HouseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-specific engineered features without target leakage."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Fill temporary NaNs with 0 only for arithmetic feature construction
        bsmt_sf = pd.to_numeric(df.get("TotalBsmtSF", 0), errors="coerce").fillna(0)
        first_sf = pd.to_numeric(df.get("1stFlrSF", 0), errors="coerce").fillna(0)
        second_sf = pd.to_numeric(df.get("2ndFlrSF", 0), errors="coerce").fillna(0)
        df["TotalSF"] = bsmt_sf + first_sf + second_sf

        yr_sold = pd.to_numeric(df.get("YrSold", 2010), errors="coerce").fillna(2010)
        yr_built = pd.to_numeric(df.get("YearBuilt", yr_sold), errors="coerce").fillna(yr_sold)
        yr_remod = pd.to_numeric(df.get("YearRemodAdd", yr_built), errors="coerce").fillna(yr_built)

        df["HouseAge"] = np.maximum(0, yr_sold - yr_built)
        df["RemodAge"] = np.maximum(0, yr_sold - yr_remod)

        full_bath = pd.to_numeric(df.get("FullBath", 0), errors="coerce").fillna(0)
        half_bath = pd.to_numeric(df.get("HalfBath", 0), errors="coerce").fillna(0)
        bsmt_full = pd.to_numeric(df.get("BsmtFullBath", 0), errors="coerce").fillna(0)
        bsmt_half = pd.to_numeric(df.get("BsmtHalfBath", 0), errors="coerce").fillna(0)
        df["TotalBath"] = full_bath + 0.5 * half_bath + bsmt_full + 0.5 * bsmt_half

        selected_cols = config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES
        return df[selected_cols]


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, config.NUMERIC_FEATURES),
            ("cat", categorical_pipeline, config.CATEGORICAL_FEATURES),
        ]
    )
