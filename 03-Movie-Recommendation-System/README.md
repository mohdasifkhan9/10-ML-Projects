# 03 — Movie Recommendation System

## 1. Project Overview
A complete Movie Recommendation System supporting **Content-Based Filtering** (TF-IDF on genres & titles), **Item-Based Collaborative Filtering** (cosine similarity on user-item ratings), and **Hybrid** recommendations.

## 2. Problem Statement
Help users discover relevant movies based on a movie they already like, combining metadata similarity and community rating patterns.

## 3. Machine Learning Concept Used
- **Content-Based Filtering**: TF-IDF vectorization + cosine similarity over genres and titles.
- **Collaborative Filtering**: Sparse item-user rating matrix + cosine similarity across user ratings.
- **Hybrid Scoring**: Weighted combination of content and collaborative similarities.

## 4. Dataset Information
- **Official Dataset**: MovieLens (`ml-latest-small`)
- **URL**: https://grouplens.org/datasets/movielens/
- **Expected Files**: `data/raw/movies.csv`, `data/raw/ratings.csv`
- **Demonstration Sample**: `data/sample/movies.csv` and `data/sample/ratings.csv`.

## 5. Folder Structure
`config.py`, `validate_data.py`, `train.py`, `predict.py`, `app.py`, `src/`, `data/`, `models/`, `notebooks/`, `tests/`.

## 6. Technology Stack
Python 3.11/3.12, `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `streamlit`, `pytest`.

## 7. Installation & Virtual Environment Setup
```bash
cd 03-Movie-Recommendation-System
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux
pip install -r requirements.txt
```

## 8. Dataset Setup
Download `ml-latest-small.zip` from https://grouplens.org/datasets/movielens/, extract `movies.csv` and `ratings.csv` to `data/raw/`, and run:
```bash
python validate_data.py
```

## 9. Model Training Command
```bash
python train.py         # Official MovieLens dataset
python train.py --demo  # Demonstration sample only
```

## 10. Application Launch Command
```bash
streamlit run app.py
```

## 11. Prediction Instructions
```bash
python predict.py --movie "Toy Story (1995)" --method hybrid --top-n 5
```

## 12. Example Input / Output
**Input**: `movie="Toy Story (1995)", method="hybrid"`  
**Output**: Top 5 similar animated/family/comedy movies with similarity scores.

## 13. Troubleshooting
- Ensure both `movies.csv` and `ratings.csv` are in `data/raw/`.

## 14. Limitations and Future Improvements
- Cold-start problem for brand-new movies with zero ratings.
- Future improvements: Matrix Factorization (SVD/ALS) and user-personalized recommendations.
