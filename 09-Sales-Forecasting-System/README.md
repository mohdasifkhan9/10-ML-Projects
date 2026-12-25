# 09 — Sales Forecasting System

## 1. Project Overview
Forecasts daily store sales using **Holt-Winters Exponential Smoothing** (`statsmodels`) and **Random Forest Regression** with calendar and lag features.

## 2. Problem Statement
Accurate demand forecasting helps retail stores optimize inventory, staffing, and promotions.

## 3. Machine Learning Concept Used
- Chronological train/test split (no random shuffling to prevent time-series leakage)
- Holt-Winters additive trend + weekly seasonality (`seasonal_periods=7`)
- Recursive multi-step forecasting with `lag_1`, `lag_7`, and `rolling_mean_7`

## 4. Dataset Information
- **Official Dataset**: Kaggle Store Sales - Time Series Forecasting
- **URL**: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
- **Expected File**: `data/raw/train.csv`
- **Demonstration Sample**: `data/sample/sample_store_sales.csv`

## 5. Folder Structure
`config.py`, `validate_data.py`, `train.py`, `predict.py`, `app.py`, `src/`, `data/`, `models/`, `notebooks/`, `tests/`.

## 6. Technology Stack
Python 3.11/3.12, `pandas`, `numpy`, `scikit-learn`, `statsmodels`, `matplotlib`, `streamlit`, `pytest`.

## 7. Installation & Virtual Environment Setup
```bash
cd 09-Sales-Forecasting-System
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 8. Dataset Setup
Place `train.csv` in `data/raw/train.csv` and run:
```bash
python validate_data.py
```

## 9. Model Training Command
```bash
python train.py         # Official Kaggle dataset
python train.py --demo  # Demonstration sample only
```

## 10. Application Launch Command
```bash
streamlit run app.py
```

## 11. Prediction Instructions
```bash
python predict.py --days 14
```

## 12. Example Input / Output
**Input**: `--days 7`  
**Output**: 7-day table with `date`, `forecast_rf`, `forecast_holtwinters`, and `forecast_ensemble`.

## 13. Troubleshooting
- Large Kaggle `train.csv` files can be filtered by store and product family using `--store 1 --family "GROCERY I"`.

## 14. Limitations and Future Improvements
- Future improvements: incorporating holiday calendars (`holidays_events.csv`), oil prices, and Prophet/LightGBM models.
