# 08 — Handwritten Digit Recognizer

## 1. Project Overview
Recognizes handwritten digits (0–9) using a PyTorch **Convolutional Neural Network (CNN)** trained on **MNIST**.

## 2. Problem Statement
Classify 28×28 grayscale digit images into 10 classes (0–9) with per-digit probability scores.

## 3. Machine Learning Concept Used
- 2-layer CNN (`Conv2d`, `BatchNorm2d`, `MaxPool2d`, `Dropout`, `Linear`).
- MNIST normalization (`mean=0.1307, std=0.3081`) and light-background auto-inversion.

## 4. Dataset Information
- **Official Dataset**: MNIST
- **URL**: https://yann.lecun.com/exdb/mnist/
- **Expected Location**: `data/raw/MNIST/raw/`
- **Demonstration Sample**: `data/sample/digit_0.png` .. `digit_9.png`

## 5. Folder Structure
`config.py`, `validate_data.py`, `train.py`, `predict.py`, `app.py`, `src/`, `data/`, `models/`, `notebooks/`, `tests/`.

## 6. Technology Stack
Python 3.11/3.12, `torch`, `torchvision`, `Pillow`, `scikit-learn`, `matplotlib`, `seaborn`, `streamlit`, `pytest`.

## 7. Installation & Virtual Environment Setup
```bash
cd 08-Handwritten-Digit-Recognizer
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 8. Dataset Setup
```bash
python validate_data.py --download
```

## 9. Model Training Command
```bash
python train.py --download --epochs 5  # Full MNIST
python train.py --demo                 # Demonstration sample only
```

## 10. Application Launch Command
```bash
streamlit run app.py
```

## 11. Prediction Instructions
```bash
python predict.py --image data/sample/digit_3.png
```

## 12. Example Input / Output
**Input**: `digit_3.png`  
**Output**: `Predicted Digit: 3 (Confidence: 99.10%)`

## 13. Troubleshooting
- If uploading black-ink-on-white-paper digits, keep `Auto-invert light background` checked.

## 14. Limitations and Future Improvements
- Assumes centered single digits; multi-digit numbers require bounding-box segmentation first.
