"""Automated tests for Movie Recommendation System."""

from pathlib import Path
import pytest

from predict import get_recommendations
from src.data_loader import DatasetNotFoundError, validate_movielens_files
from train import train_recommender


def test_missing_movielens_raises_error(tmp_path: Path):
    with pytest.raises(DatasetNotFoundError):
        validate_movielens_files(tmp_path / "movies.csv", tmp_path / "ratings.csv")


def test_train_and_recommend_demo():
    res = train_recommender(use_demo=True)
    assert res["stats"]["n_movies"] == 25

    for method in ("content", "collaborative", "hybrid"):
        recs = get_recommendations("Toy Story (1995)", method=method, top_n=5)
        assert len(recs) == 5
        assert "Toy Story (1995)" not in recs["title"].values
        assert (recs["similarity_score"] >= 0).all()
