# 10 Complete, Independent Machine Learning Projects

> **Official GitHub Repository:** [https://github.com/mohdasifkhan9/10-ML-Projects](https://github.com/mohdasifkhan9/10-ML-Projects.git)  
> **Clone All Projects:** `git clone https://github.com/mohdasifkhan9/10-ML-Projects.git`

A beginner-friendly, production-structured collection of **10 independent Machine Learning applications** spanning Regression, Classification, NLP, Recommendation Systems, Computer Vision, Anomaly Detection, Time Series Forecasting, and Real-Time Object Detection.

> **Architecture Note:** Every project folder is **100% self-contained** with its own `requirements.txt`, `config.py`, `validate_data.py`, `train.py`, `predict.py`, `app.py`, `src/`, `data/`, `models/`, `notebooks/`, `tests/`, `.gitignore`, and `README.md`.

---

## Project Index

| # | Folder | Category | Algorithms | Official Dataset |
|---|--------|----------|------------|------------------|
| 01 | `01-House-Price-Predictor/` | Regression | Linear Regression, Random Forest | [Kaggle House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) |
| 02 | `02-Spam-Message-Classifier/` | NLP | TF-IDF, Multinomial Naive Bayes | [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) |
| 03 | `03-Movie-Recommendation-System/` | Recommender | Content-Based (TF-IDF) & Collaborative Filtering | [MovieLens](https://grouplens.org/datasets/movielens/) |
| 04 | `04-Customer-Churn-Predictor/` | Classification | Logistic Regression, Random Forest | [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| 05 | `05-Clothing-Image-Classifier/` | Computer Vision | PyTorch CNN | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) |
| 06 | `06-Credit-Card-Fraud-Detector/` | Anomaly / Classification | Random Forest + SMOTE, Isolation Forest | [Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| 07 | `07-Sentiment-Analysis-Tool/` | NLP | NLTK Stemming, TF-IDF, Logistic Regression | [IMDb Reviews](https://ai.stanford.edu/~amaas/data/sentiment/) |
| 08 | `08-Handwritten-Digit-Recognizer/` | Computer Vision | PyTorch CNN | [MNIST](https://yann.lecun.com/exdb/mnist/) |
| 09 | `09-Sales-Forecasting-System/` | Time Series | Holt-Winters, Random Forest (Lag Features) | [Kaggle Store Sales](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) |
| 10 | `10-Real-Time-Object-Detection/` | Object Detection | YOLOv8 + OpenCV | [COCO](https://cocodataset.org/) |

---

## Quick Start (Any Project)

1. Navigate into a project folder:
   ```bash
   cd 01-House-Price-Predictor
   ```
2. Create and activate an isolated virtual environment (Python 3.11 or 3.12 recommended):
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```
3. Install project-specific dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Set up the official dataset (see `data/README.md` inside each project) and validate it:
   ```bash
   python validate_data.py
   ```
5. Train the model:
   ```bash
   python train.py
   # Or try the small demonstration sample data first:
   python train.py --demo
   ```
6. Launch the interactive Streamlit web application:
   ```bash
   streamlit run app.py
   ```
7. Run automated tests:
   ```bash
   pytest -v
   ```

---

## Dataset Policy
- **No silent fake data substitution:** Running `python validate_data.py` or `python train.py` without the official dataset raises a clear error explaining where to download the dataset and where to place it.
- **Explicit `--demo` mode:** Small demonstration samples are stored in `data/sample/` inside each project so learners can test the pipeline immediately by explicitly passing `--demo`.
