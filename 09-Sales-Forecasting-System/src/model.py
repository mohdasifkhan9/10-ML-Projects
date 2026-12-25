"""Time series feature engineering and forecasting models."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

import config


def create_lag_features(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar and lagged sales features strictly from past values."""
    df = daily_df.copy()
    df["dayofweek"] = df["date"].dt.dayofweek
    df["day"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["lag_1"] = df["sales"].shift(1)
    df["lag_7"] = df["sales"].shift(7)
    df["rolling_mean_7"] = df["sales"].shift(1).rolling(window=7).mean()
    return df.dropna().reset_index(drop=True)


def fit_holtwinters(train_series: pd.Series):
    """Fit Holt-Winters Exponential Smoothing with weekly seasonality."""
    if len(train_series) >= 14:
        model = ExponentialSmoothing(
            train_series.astype(float),
            trend="add",
            seasonal="add",
            seasonal_periods=7,
        )
    else:
        model = ExponentialSmoothing(train_series.astype(float), trend="add")
    return model.fit(optimized=True)


def fit_rf_forecaster(daily_train: pd.DataFrame) -> RandomForestRegressor:
    """Fit Random Forest Regressor on lag & calendar features."""
    feat_df = create_lag_features(daily_train)
    X = feat_df[config.LAG_FEATURES]
    y = feat_df["sales"].values
    rf = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=config.RANDOM_STATE, n_jobs=-1)
    rf.fit(X, y)
    return rf


def recursive_rf_forecast(
    rf_model: RandomForestRegressor,
    history_df: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Generate multi-step future forecasts recursively without leakage."""
    hist = history_df[["date", "sales"]].copy().sort_values("date").reset_index(drop=True)
    last_date = hist["date"].iloc[-1]
    sales_buffer = hist["sales"].tolist()

    future_rows = []
    for step in range(1, horizon + 1):
        next_date = last_date + pd.Timedelta(days=step)
        lag_1 = sales_buffer[-1]
        lag_7 = sales_buffer[-7] if len(sales_buffer) >= 7 else sales_buffer[0]
        rolling_7 = float(np.mean(sales_buffer[-7:]))

        row = pd.DataFrame(
            [
                {
                    "dayofweek": next_date.dayofweek,
                    "day": next_date.day,
                    "month": next_date.month,
                    "is_weekend": int(next_date.dayofweek >= 5),
                    "lag_1": lag_1,
                    "lag_7": lag_7,
                    "rolling_mean_7": rolling_7,
                }
            ]
        )
        pred = max(0.0, float(rf_model.predict(row)[0]))
        sales_buffer.append(pred)
        future_rows.append({"date": next_date, "forecast_rf": round(pred, 2)})

    return pd.DataFrame(future_rows)
