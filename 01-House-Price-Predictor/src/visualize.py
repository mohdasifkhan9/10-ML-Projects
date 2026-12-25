"""Visualization helpers for House Price Predictor."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_path: Path,
) -> Path:
    """Save Actual vs Predicted scatter plot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_true, y_pred, alpha=0.65, edgecolors="k", linewidths=0.4)
    min_val = min(float(np.min(y_true)), float(np.min(y_pred)))
    max_val = max(float(np.max(y_true)), float(np.max(y_pred)))
    ax.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Ideal Fit")
    ax.set_xlabel("Actual SalePrice ($)")
    ax.set_ylabel("Predicted SalePrice ($)")
    ax.set_title(f"{model_name}: Actual vs Predicted")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_feature_importances(
    pipeline,
    output_path: Path,
    top_n: int = 12,
) -> Path | None:
    """Save top Random Forest feature importances if supported by the pipeline."""
    regressor = pipeline.named_steps.get("regressor")
    preprocessor = pipeline.named_steps.get("preprocessor")
    if not hasattr(regressor, "feature_importances_") or preprocessor is None:
        return None

    feature_names = preprocessor.get_feature_names_out()
    importances = regressor.feature_importances_
    df_imp = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(df_imp["feature"][::-1], df_imp["importance"][::-1], color="#2a7fff")
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Feature Importances (Random Forest)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
