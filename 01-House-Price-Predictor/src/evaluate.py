"""Evaluation metrics for regression models."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, R2, and RMSLE metrics."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    # Clip predictions at 0 for log1p RMSLE stability
    y_true_pos = np.maximum(0.0, y_true_arr)
    y_pred_pos = np.maximum(0.0, y_pred_arr)
    rmsle = float(np.sqrt(mean_squared_error(np.log1p(y_true_pos), np.log1p(y_pred_pos))))

    return {
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "r2": round(r2, 4),
        "rmsle": round(rmsle, 4),
    }
