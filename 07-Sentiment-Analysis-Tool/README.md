# 07 — Sentiment Analysis Tool

## 1. Project Overview
Classifies movie reviews as **Positive** or **Negative** using **NLTK Porter Stemming**, **TF-IDF**, and **Logistic Regression**, supporting both single-review and batch analysis.

## 2. Problem Statement
Automatically gauge audience sentiment from unstructured text reviews with confidence scores.

## 3. Machine Learning Concept Used
- Negation-aware stopword filtering (`not`, `no`, `never` preserved)
- NLTK `PorterStemmer` + TF-IDF unigrams & bigrams
- `LogisticRegression` binary sentiment classifier

## 4. Dataset Information
- **Official Dataset**: IMDb Large Movie Review Dataset
- **URL**: https://ai.stanford.edu/~amaas/data/sentiment/
- **Expected Location**: `data/raw/aclImdb/` (or `data/raw/imdb_reviews.csv`)
- **Demonstration Sample**: `data/sample/sample_reviews.csv`

## 5. Folder Structure
`config.py`, `validate_data.py`, `train.py`, `predict.py`, `app.py`, `src/`, `data/`, `models/`, `notebooks/`, `tests/`.

## 6. Technology Stack
Python 3.11/3.12, `scikit-learn`, `nltk`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `streamlit`, `pytest`.

## 7. Installation & Virtual Environment Setup
```bash
cd 07-Sentiment-Analysis-Tool
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 8. Dataset Setup
Extract `aclImdb_v1.tar.gz` into `data/raw/` and run:
```bash
python validate_data.py
```

## 9. Model Training Command
```bash
python train.py         # Official IMDb dataset
python train.py --demo  # Demonstration sample only
```

## 10. Application Launch Command
```bash
streamlit run app.py
```

## 11. Prediction Instructions
```bash
python predict.py --text "An unforgettable masterpiece!"
```

## 12. Example Input / Output
**Input**: `"An unforgettable masterpiece!"`  
**Output**: `Sentiment: Positive (Confidence: 91.20%)`

## 13. Troubleshooting
- Ensure `aclImdb` contains `train/pos` and `train/neg` directories.

## 14. Limitations and Future Improvements
- Bag-of-n-grams cannot capture long-range sarcasm; future improvements include BiLSTM or transformer models.
