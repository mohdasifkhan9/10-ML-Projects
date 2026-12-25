"""Content-Based and Collaborative Filtering recommendation models."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_recommender_artifacts(movies: pd.DataFrame, ratings: pd.DataFrame) -> dict:
    """Build Content-Based TF-IDF matrix and Item-Based Collaborative Filtering matrix."""
    movies_clean = movies.copy().drop_duplicates(subset=["movieId"]).reset_index(drop=True)
    movies_clean["genres_clean"] = (
        movies_clean["genres"].fillna("").str.replace("|", " ", regex=False).str.replace("(no genres listed)", "", regex=False)
    )
    # Combine genres and title words for content similarity
    movies_clean["content_text"] = (
        movies_clean["genres_clean"] + " " + movies_clean["title"].fillna("").str.replace(r"\(\d{4}\)", "", regex=True)
    )

    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    content_matrix = tfidf.fit_transform(movies_clean["content_text"])

    # Aggregate movie rating statistics
    rating_stats = (
        ratings.groupby("movieId")["rating"]
        .agg(avg_rating="mean", rating_count="count")
        .reset_index()
    )
    movies_meta = movies_clean.merge(rating_stats, on="movieId", how="left")
    movies_meta["avg_rating"] = movies_meta["avg_rating"].fillna(0.0).round(2)
    movies_meta["rating_count"] = movies_meta["rating_count"].fillna(0).astype(int)

    # Item-User sparse matrix for Collaborative Filtering
    movie_id_to_idx = {mid: idx for idx, mid in enumerate(movies_meta["movieId"])}
    valid_ratings = ratings[ratings["movieId"].isin(movie_id_to_idx)].copy()
    user_ids = valid_ratings["userId"].unique()
    user_id_to_idx = {uid: idx for idx, uid in enumerate(user_ids)}

    row_ind = valid_ratings["movieId"].map(movie_id_to_idx).values
    col_ind = valid_ratings["userId"].map(user_id_to_idx).values
    data = valid_ratings["rating"].astype(float).values

    item_user_matrix = csr_matrix(
        (data, (row_ind, col_ind)),
        shape=(len(movies_meta), len(user_ids)),
    )

    return {
        "movies_meta": movies_meta,
        "content_matrix": content_matrix,
        "item_user_matrix": item_user_matrix,
        "movie_id_to_idx": movie_id_to_idx,
    }


def search_movies(movies_meta: pd.DataFrame, query: str, limit: int = 15) -> pd.DataFrame:
    """Case-insensitive substring search on movie titles."""
    q = query.strip().lower()
    if not q:
        return movies_meta.sort_values("rating_count", ascending=False).head(limit)
    mask = movies_meta["title"].str.lower().str.contains(q, regex=False, na=False)
    return movies_meta[mask].sort_values("rating_count", ascending=False).head(limit)


def recommend_movies(
    artifacts: dict,
    movie_title: str,
    method: str = "hybrid",
    top_n: int = 10,
) -> pd.DataFrame:
    """Recommend similar movies using content-based, collaborative, or hybrid filtering."""
    movies_meta: pd.DataFrame = artifacts["movies_meta"]
    matches = movies_meta[movies_meta["title"].str.lower() == movie_title.strip().lower()]
    if matches.empty:
        matches = search_movies(movies_meta, movie_title, limit=1)
    if matches.empty:
        raise ValueError(f"Movie '{movie_title}' not found in dataset.")

    target_idx = int(matches.index[0])

    content_sim = cosine_similarity(
        artifacts["content_matrix"][target_idx], artifacts["content_matrix"]
    ).ravel()

    collab_sim = cosine_similarity(
        artifacts["item_user_matrix"][target_idx], artifacts["item_user_matrix"]
    ).ravel()

    if method == "content":
        scores = content_sim
    elif method == "collaborative":
        scores = collab_sim
    elif method == "hybrid":
        scores = 0.5 * content_sim + 0.5 * collab_sim
    else:
        raise ValueError(f"Unsupported method '{method}'. Choose content, collaborative, or hybrid.")

    scores = np.asarray(scores, dtype=float)
    scores[target_idx] = -1.0  # Exclude the query movie itself

    top_indices = np.argsort(scores)[::-1][:top_n]
    recs = movies_meta.iloc[top_indices][["movieId", "title", "genres", "avg_rating", "rating_count"]].copy()
    recs["similarity_score"] = np.round(scores[top_indices], 4)
    recs["content_similarity"] = np.round(content_sim[top_indices], 4)
    recs["collaborative_similarity"] = np.round(collab_sim[top_indices], 4)
    return recs.reset_index(drop=True)
