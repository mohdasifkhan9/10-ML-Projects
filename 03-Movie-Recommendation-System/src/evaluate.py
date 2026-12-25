"""Evaluation helpers for Recommendation System."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def compute_catalog_stats(movies_meta: pd.DataFrame, ratings: pd.DataFrame) -> dict:
    """Compute summary statistics of the movie catalog and rating matrix."""
    n_movies = int(len(movies_meta))
    n_users = int(ratings["userId"].nunique())
    n_ratings = int(len(ratings))
    sparsity = 1.0 - (n_ratings / max(1, n_movies * n_users))
    return {
        "n_movies": n_movies,
        "n_users": n_users,
        "n_ratings": n_ratings,
        "avg_rating": round(float(ratings["rating"].mean()), 3),
        "matrix_sparsity": round(float(sparsity), 4),
    }


def plot_rating_distribution(ratings: pd.DataFrame, output_path: Path) -> Path:
    """Save rating distribution bar chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = ratings["rating"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.index.astype(str), counts.values, color="#4c78a8")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Count")
    ax.set_title("MovieLens Rating Distribution")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
