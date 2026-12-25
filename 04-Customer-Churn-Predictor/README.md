# 04 — Customer Churn Predictor

## 1. Project Overview
Predicts telecom customer churn using **Logistic Regression** and **Random Forest** with class-imbalance weighting (`class_weight="balanced"`), probability scoring, and churn driver explanations.

## 2. Problem Statement
Acquiring new customers is far more expensive than retaining existing ones. Identify at-risk customers early and highlight the key factors driving their churn risk.

## 3. Machine Learning Concept Used
- Binary Classification (`Churn`: Yes/No)
- One-Hot Encoding + Median Imputation + Standard Scaling inside a scikit-learn `Pipeline`
- Feature Importance & Logistic Regression coefficient interpretation

## 4. Dataset Information
- **Official Dataset**: Telco Customer Churn (Kaggle)
- **URL**: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **Expected File**: `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Demonstration Sample**: `data/sample/sample_telco_churn.csv`

## 5. Folder Structure
`config.py`, `validate_data.py`, `train.py`, `predict.py`, `app.py`, `src/`, `data/`, `models/`, `notebooks/`, `tests/`.

## 6. Technology Stack
Python 3.11/3.12, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `streamlit`, `pytest`.

## 7. Installation & Virtual Environment Setup
```bash
cd 04-Customer-Churn-Predictor
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 8. Dataset Setup
Download the CSV from Kaggle, place it at `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, and run:
```bash
python validate_data.py
```

## 9. Model Training Command
```bash
python train.py         # Official dataset
python train.py --demo  # Demonstration sample only
```

## 10. Application Launch Command
```bash
streamlit run app.py
```

## 11. Prediction Instructions
Use the Streamlit UI or `predict.py --input-json '...'`.

## 12. Example Input / Output
**Input**: `tenure=2, Contract="Month-to-month", InternetService="Fiber optic", MonthlyCharges=95`  
**Output**: `churn_prediction: "Yes", churn_probability: 0.82`

## 13. Troubleshooting
- `TotalCharges` in the Kaggle CSV contains blank strings for tenure=0; `TelcoCleaner` coerces these automatically.

## 14. Limitations and Future Improvements
- Future improvements: SHAP explainability and threshold optimization for business retention ROI.
