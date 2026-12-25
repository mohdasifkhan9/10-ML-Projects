# Dataset Setup — Credit Card Fraud Detector

## Official Dataset
- **Name**: Credit Card Fraud Detection
- **Source**: Kaggle (ULB Machine Learning Group)
- **URL**: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## How to Download
1. Visit https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud.
2. Download and extract `creditcard.csv`.
3. Place it at `data/raw/creditcard.csv`.

## Validate Dataset
```bash
python validate_data.py
```

## Note on Demonstration Data
`data/sample/sample_creditcard.csv` contains 40 synthetic rows solely for testing the pipeline before downloading the official Kaggle dataset.
