"""Build and save Content-Based & Collaborative Filtering recommender artifacts."""

import argparse
import json
import sys

import joblib

import config
from src.data_loader import DatasetNotFoundError, DatasetValidationError, load_movielens_data
from src.evaluate import compute_catalog_stats, plot_rating_distribution
from src.model import build_recommender_artifacts


def train_recommender(use_demo: bool = False) -> dict:
    """Build similarity matrices and save artifacts."""
    movies, ratings = load_movielens_data(use_demo=use_demo)
    artifacts = build_recommender_artifacts(movies, ratings)
    stats = compute_catalog_stats(artifacts["movies_meta"], ratings)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, config.RECOMMENDER_ARTIFACT_PATH)
    plot_rating_distribution(ratings, config.PLOTS_DIR / "rating_distribution.png")

    results = {
        "dataset_source": "demonstration_sample" if use_demo else str(config.RAW_DATA_DIR),
        "stats": stats,
    }
    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Movie Recommendation System artifacts.")
    parser.add_argument("--demo", action="store_true", help="Use demonstration sample MovieLens data.")
    args = parser.parse_args()

    if args.demo:
        print("[WARNING] Running in --demo mode using small demonstration data (data/sample/).")

    try:
        results = train_recommender(use_demo=args.demo)
    except (DatasetNotFoundError, DatasetValidationError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    s = results["stats"]
    print(f"Recommender built: {s['n_movies']} movies, {s['n_users']} users, {s['n_ratings']} ratings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
