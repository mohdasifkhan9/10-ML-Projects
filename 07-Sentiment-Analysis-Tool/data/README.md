# Dataset Setup — Sentiment Analysis Tool

## Official Dataset
- **Name**: Large Movie Review Dataset (IMDb Reviews)
- **Source**: Stanford AI Lab
- **URL**: https://ai.stanford.edu/~amaas/data/sentiment/

## How to Download
1. Download `aclImdb_v1.tar.gz` from https://ai.stanford.edu/~amaas/data/sentiment/.
2. Extract it into `data/raw/` so that `data/raw/aclImdb/train/pos/` and `data/raw/aclImdb/train/neg/` exist.
   *(Alternatively, place a CSV with `review` and `sentiment` columns at `data/raw/imdb_reviews.csv`.)*

## Validate Dataset
```bash
python validate_data.py
```

## Note on Demonstration Data
`data/sample/sample_reviews.csv` contains 30 sample movie reviews for testing the NLP pipeline before downloading the 50,000-review IMDb dataset.
