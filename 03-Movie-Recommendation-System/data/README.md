# Dataset Setup — Movie Recommendation System

## Official Dataset
- **Name**: MovieLens (e.g. `ml-latest-small` or `ml-25m`)
- **Source**: GroupLens Research
- **URL**: https://grouplens.org/datasets/movielens/

## How to Download
1. Visit https://grouplens.org/datasets/movielens/.
2. Download **MovieLens Latest Small** (`ml-latest-small.zip`).
3. Extract `movies.csv` and `ratings.csv` into `data/raw/`:
   - `data/raw/movies.csv`
   - `data/raw/ratings.csv`

## Validate Dataset
```bash
python validate_data.py
```

## Note on Demonstration Data
`data/sample/movies.csv` and `data/sample/ratings.csv` are small demonstration files for testing the recommendation engine before downloading MovieLens.
