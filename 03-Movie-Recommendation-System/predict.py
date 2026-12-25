"""Inference CLI and helpers for Movie Recommendation System."""

import argparse
import joblib
import pandas as pd

import config
from src.model import recommend_movies, search_movies


def load_artifacts() -> dict:
    if not config.RECOMMENDER_ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Recommender artifacts not found at '{config.RECOMMENDER_ARTIFACT_PATH}'. "
            "Run 'python train.py' (or 'python train.py --demo') first."
        )
    return joblib.load(config.RECOMMENDER_ARTIFACT_PATH)


def get_recommendations(movie_title: str, method: str = "hybrid", top_n: int = 10) -> pd.DataFrame:
    artifacts = load_artifacts()
    return recommend_movies(artifacts, movie_title=movie_title, method=method, top_n=top_n)


def main() -> int:
    parser = argparse.ArgumentParser(description="Recommend similar movies.")
    parser.add_argument("--movie", type=str, required=True, help="Movie title or search query.")
    parser.add_argument("--method", choices=["hybrid", "content", "collaborative"], default="hybrid")
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args()

    recs = get_recommendations(args.movie, method=args.method, top_n=args.top_n)
    print(recs[["title", "genres", "avg_rating", "similarity_score"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
