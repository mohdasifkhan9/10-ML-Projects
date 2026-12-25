# 01 — House Price Predictor

## 1. Project Overview
A complete, beginner-friendly end-to-end Regression application that predicts residential house sale prices from structural, quality, and neighborhood features using **Linear Regression** and **Random Forest Regressor**.

## 2. Problem Statement
Accurately estimating property values is essential for buyers, sellers, and real estate analysts. Given historical housing attributes (living area, overall quality, neighborhood, year built, garage capacity, etc.), predict the continuous `SalePrice` in USD.

## 3. Machine Learning Concept Used
- **Supervised Regression**: Learning a mapping from numerical & categorical features to a continuous target (`SalePrice`).
- **Algorithms**:
  - `LinearRegression`: Interpretable baseline linear model.
  - `RandomForestRegressor`: Ensemble of decision trees capturing non-linear relationships and feature interactions.
- **Leakage-Free Preprocessing**: `HouseFeatureEngineer` + `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) inside a scikit-learn `Pipeline`.

## 4. Dataset Information
- **Official Dataset**: Kaggle House Prices - Advanced Regression Techniques
- **URL**: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques
- **Expected File**: `data/raw/train.csv`
- **Demonstration Sample**: `data/sample/sample_houses.csv` (30 synthetic/sample rows for pipeline testing only — never silently substituted for the real dataset).

## 5. Folder Structure
```text
01-House-Price-Predictor/
├── .gitignore
├── README.md
├── requirements.txt
├── config.py
├── validate_data.py
├── train.py
├── predict.py
├── app.py
├── data/
│   ├── README.md
│   ├── raw/
│   └── sample/sample_houses.csv
├── models/
├── notebooks/exploration_and_training.ipynb
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── evaluate.py
│   └── visualize.py
└── tests/test_pipeline.py
```

## 6. Technology Stack
- Python 3.11 / 3.12
- `pandas`, `numpy`, `scikit-learn`, `joblib`
- `matplotlib`, `seaborn`
- `streamlit`
- `pytest`

## 7. Installation Steps & Virtual Environment Setup
```bash
cd 01-House-Price-Predictor
python -m venv .venv
```
**Windows:**
```bash
.venv\Scripts\activate
```
**macOS/Linux:**
```bash
source .venv/bin/activate
```
Install dependencies:
```bash
pip install -r requirements.txt
```

## 8. Dataset Setup
1. Download `train.csv` from https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data
2. Place it at `data/raw/train.csv`.
3. Validate the dataset:
```bash
python validate_data.py
```

## 9. Model Training Command
With the official Kaggle dataset:
```bash
python train.py
```
Or to test the pipeline using the small demonstration dataset:
```bash
python train.py --demo
```

## 10. Application Launch Command
```bash
streamlit run app.py
```

## 11. Prediction Instructions
Via CLI:
```bash
python predict.py --model random_forest --input-csv data/sample/sample_houses.csv --output-csv predictions.csv
```
Or use the Streamlit web app to enter house features interactively or upload a CSV.

## 12. Example Input / Output
**Input**: `OverallQual=7, GrLivArea=1800, TotalBsmtSF=900, GarageCars=2, Neighborhood="CollgCr", YearBuilt=2003`  
**Output**: `Predicted SalePrice (random_forest): $221,450.00` *(exact value depends on training data)*

## 13. Running Tests
```bash
pytest -v
```

## 14. Troubleshooting
- **`DatasetNotFoundError`**: Ensure `data/raw/train.csv` exists, or pass `--demo` to `train.py` for demonstration mode.
- **`Model not found` in Streamlit**: Run `python train.py` (or `python train.py --demo`) before `streamlit run app.py`.

## 15. Limitations and Future Improvements
- Uses 21 core features for clean interactive input; the full Kaggle dataset has 79 features.
- Future improvements: Gradient Boosting (XGBoost/LightGBM), hyperparameter tuning with `GridSearchCV`, and log-target transformation (`TransformedTargetRegressor`).
