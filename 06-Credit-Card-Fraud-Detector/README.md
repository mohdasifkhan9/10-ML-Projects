# 06 — Credit Card Fraud Detector

## 1. Project Overview
Detects fraudulent credit card transactions using **Random Forest** with **SMOTE** oversampling and **Isolation Forest** unsupervised anomaly detection.

## 2. Problem Statement
Fraudulent transactions represent a tiny fraction (<0.2%) of all payments. Standard accuracy is misleading; models must maximize Precision-Recall AUC and Recall without overwhelming false alarms.

## 3. Machine Learning Concept Used
- Class imbalance handling (`SMOTE` + `class_weight="balanced"`)
- `RobustScaler` for outlier-resistant scaling of `Amount` and `Time`
- Supervised Classification (`RandomForestClassifier`) vs Unsupervised Anomaly Detection (`IsolationForest`)

## 4. Dataset Information
- **Official Dataset**: Credit Card Fraud Detection (Kaggle)
- **URL**: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- **Expected File**: `data/raw/creditcard.csv`
- **Demonstration Sample**: `data/sample/sample_creditcard.csv`

## 5. Folder Structure
`config.py`, `validate_data.py`, `train.py`, `predict.py`, `app.py`, `src/`, `data/`, `models/`, `notebooks/`, `tests/`.

## 6. Technology Stack
Python 3.11/3.12, `scikit-learn`, `imbalanced-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `streamlit`, `pytest`.

## 7. Installation & Virtual Environment Setup
```bash
cd 06-Credit-Card-Fraud-Detector
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 8. Dataset Setup
Download `creditcard.csv` from Kaggle, place at `data/raw/creditcard.csv`, and run:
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
python predict.py --input-csv data/sample/sample_creditcard.csv --output-csv fraud_predictions.csv
```

## 12. Example Input / Output
**Input**: Transaction with `Amount=$520, V1=-4.1, V2=3.2, V3=-4.5`  
**Output**: `prediction: "Fraud", fraud_probability: 0.94, isolation_forest_anomaly: True`

## 13. Troubleshooting
- Use `PR-AUC` (Average Precision) rather than Accuracy when evaluating on the full Kaggle dataset.

## 14. Limitations and Future Improvements
- PCA features (`V1`–`V28`) are anonymized; real-world systems pair these with merchant/velocity features.
