"""Forecast evaluation metrics and visualizations."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.maximum(0.0, np.asarray(y_pred, dtype=float))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mae = float(mean_absolute_error(y_t, y_p))
    denom = np.maximum(1e-6, np.abs(y_t))
    mape = float(np.mean(np.abs(y_t - y_p) / denom) * 100.0)
    rmsle = float(np.sqrt(mean_squared_error(np.log1p(np.maximum(0.0, y_t)), np.log1p(y_p))))
    return {
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "mape_pct": round(mape, 2),
        "rmsle": round(rmsle, 4),
    }


def plot_forecast_comparison(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    hw_pred: np.ndarray,
    rf_pred: np.ndarray,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    recent_train = train_df.tail(60)
    ax.plot(recent_train["date"], recent_train["sales"], label="Historical (Train)", color="#4c78a8")
    ax.plot(test_df["date"], test_df["sales"], label="Actual (Test)", color="#2ca02c", marker="o", markersize=4)
    ax.plot(test_df["date"], hw_pred, label="Holt-Winters Forecast", color="#ff7f0e", linestyle="--")
    ax.plot(test_df["date"], rf_pred, label="Random Forest Forecast", color="#d62728", linestyle="-.")
    ax.set_title("Sales Forecast vs Actuals")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Sales")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
