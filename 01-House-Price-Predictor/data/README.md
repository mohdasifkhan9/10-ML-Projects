# Dataset Setup — House Price Predictor

## Official Dataset
- **Name**: House Prices - Advanced Regression Techniques
- **Source**: Kaggle
- **URL**: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

## How to Download

### Option 1: Manual Download
1. Create or log into a Kaggle account at https://www.kaggle.com.
2. Visit https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data.
3. Accept the competition rules and download `train.csv` (and optionally `test.csv`).
4. Place `train.csv` inside `data/raw/train.csv`.

### Option 2: Kaggle CLI
```bash
pip install kaggle
kaggle competitions download -c house-prices-advanced-regression-techniques -p data/raw
```
Unzip the downloaded archive into `data/raw/` so that `data/raw/train.csv` exists.

## Expected Location
```
01-House-Price-Predictor/
└── data/
    ├── raw/
    │   └── train.csv   <-- Required for full training
    └── sample/
        └── sample_houses.csv  <-- Small demonstration dataset only
```

## Validate Dataset
Run:
```bash
python validate_data.py
```

## Important Note on `data/sample/sample_houses.csv`
`data/sample/sample_houses.csv` is a **small synthetic demonstration dataset** (30 rows) included only for testing the code pipeline and trying the interface before downloading the official Kaggle dataset. It is **not** a replacement for the real Kaggle dataset.
