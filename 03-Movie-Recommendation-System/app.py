"""Streamlit web application for Movie Recommendation System."""

import json
import streamlit as st

import config
from predict import load_artifacts
from src.model import recommend_movies, search_movies

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="wide")
st.title("🎬 Movie Recommendation System")
st.markdown("Discover similar movies using **Content-Based Filtering**, **Collaborative Filtering**, or **Hybrid** similarity.")

if not config.RECOMMENDER_ARTIFACT_PATH.exists():
    st.error("Recommender artifacts not found. Run `python train.py` or `python train.py --demo` first.")
    st.stop()

artifacts = load_artifacts()
movies_meta = artifacts["movies_meta"]

if config.METRICS_PATH.exists():
    with open(config.METRICS_PATH, "r", encoding="utf-8") as f:
        meta_info = json.load(f)
    if meta_info.get("dataset_source") == "demonstration_sample":
        st.warning("Using small **demonstration sample dataset** (`data/sample/`). Download MovieLens for full catalog.")
else:
    meta_info = None

col_search, col_method = st.columns([2, 1])
with col_search:
    query = st.text_input("Search for a movie title:", placeholder="e.g., Toy Story, The Matrix, Inception...")
    matches = search_movies(movies_meta, query, limit=25)
    selected_title = st.selectbox("Select Movie:", matches["title"].tolist())

with col_method:
    method = st.radio(
        "Recommendation Algorithm",
        options=["hybrid", "content", "collaborative"],
        format_func=lambda m: {
            "hybrid": "Hybrid (Content + Collaborative)",
            "content": "Content-Based (Genres & Title)",
            "collaborative": "Collaborative Filtering (User Ratings)",
        }[m],
    )
    top_n = st.slider("Number of Recommendations", min_value=3, max_value=15, value=8)

if selected_title:
    movie_row = movies_meta[movies_meta["title"] == selected_title].iloc[0]
    st.info(
        f"**Selected:** {movie_row['title']} | **Genres:** {movie_row['genres']} | "
        f"**Avg Rating:** ⭐ {movie_row['avg_rating']} ({movie_row['rating_count']} ratings)"
    )

    recs = recommend_movies(artifacts, movie_title=selected_title, method=method, top_n=top_n)
    st.subheader("Recommended Movies")
    st.dataframe(
        recs[["title", "genres", "avg_rating", "rating_count", "similarity_score"]],
        use_container_width=True,
    )

if meta_info:
    with st.expander("Catalog Statistics & Rating Distribution"):
        s = meta_info["stats"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Movies", s["n_movies"])
        c2.metric("Users", s["n_users"])
        c3.metric("Ratings", s["n_ratings"])
        c4.metric("Matrix Sparsity", f"{s['matrix_sparsity']*100:.1f}%")
        plot_path = config.PLOTS_DIR / "rating_distribution.png"
        if plot_path.exists():
            st.image(str(plot_path), caption="Rating Distribution")
