# 02 — Spam Message Classifier

## 1. Project Overview
An NLP text classification application that identifies whether an SMS message is **Spam** or **Ham** (legitimate) using **TF-IDF** and **Multinomial Naive Bayes**, with step-by-step preprocessing explanations.

## 2. Problem Statement
Unwanted spam messages clutter user inboxes and carry phishing/fraud risks. Given raw SMS text, classify the message into `spam` or `ham` and output a probability confidence score.

## 3. Machine Learning Concept Used
- **Text Preprocessing**: Lowercasing, URL normalization (`__url__`), number normalization (`__num__`), punctuation removal, and stopword filtering.
- **TF-IDF (Term Frequency–Inverse Document Frequency)**: Converts unigrams and bigrams into weighted numerical vectors.
- **Multinomial Naive Bayes**: Probabilistic classifier well-suited for word frequency/TF-IDF features.

## 4. Dataset Information
- **Official Dataset**: UCI SMS Spam Collection
- **URL**: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Expected File**: `data/raw/SMSSpamCollection`
- **Demonstration Sample**: `data/sample/sample_sms.tsv` (30 sample messages for testing only).

## 5. Folder Structure
`config.py`, `validate_data.py`, `train.py`, `predict.py`, `app.py`, `src/`, `data/`, `models/`, `notebooks/`, `tests/`.

## 6. Technology Stack
Python 3.11/3.12, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `streamlit`, `pytest`.

## 7. Installation & Virtual Environment Setup
```bash
cd 02-Spam-Message-Classifier
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux
pip install -r requirements.txt
```

## 8. Dataset Setup
Download `SMSSpamCollection` from the UCI URL above and place it at `data/raw/SMSSpamCollection`, then run:
```bash
python validate_data.py
```

## 9. Model Training Command
```bash
python train.py         # Official UCI dataset
python train.py --demo  # Demonstration sample only
```

## 10. Application Launch Command
```bash
streamlit run app.py
```

## 11. Prediction Instructions
```bash
python predict.py --text "Congratulations! Claim your $500 prize at http://promo.example"
```

## 12. Example Input / Output
**Input**: `"Congratulations! Claim your $500 prize at http://promo.example"`  
**Output**: `Prediction: SPAM (Confidence: 96.40%)`

## 13. Troubleshooting
- Ensure `SMSSpamCollection` has no `.txt` extension unless specified with `--data`.
- Run `python train.py` before launching Streamlit.

## 14. Limitations and Future Improvements
- Naive Bayes assumes conditional independence between words.
- Future improvements: Logistic Regression, LinearSVC, or fine-tuned DistilBERT.
