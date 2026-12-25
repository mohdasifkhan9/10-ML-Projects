# 05 — Clothing Image Classifier

## 1. Project Overview
A PyTorch Convolutional Neural Network (CNN) that classifies clothing images into **10 Fashion-MNIST categories** with confidence scores and interactive image upload.

## 2. Problem Statement
Classify 28×28 grayscale images of apparel into 10 classes (`T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, `Ankle boot`).

## 3. Machine Learning Concept Used
- Convolutional Neural Network (`Conv2d`, `BatchNorm2d`, `MaxPool2d`, `Dropout`, `Linear`).
- Image normalization & background auto-inversion for real-world uploads.

## 4. Dataset Information
- **Official Dataset**: Fashion-MNIST (Zalando Research)
- **URL**: https://github.com/zalandoresearch/fashion-mnist
- **Expected Location**: `data/raw/FashionMNIST/raw/`
- **Demonstration Sample**: `data/sample/class_0.png` .. `class_9.png` (synthetic 28×28 test images).

## 5. Folder Structure
`config.py`, `validate_data.py`, `train.py`, `predict.py`, `app.py`, `src/`, `data/`, `models/`, `notebooks/`, `tests/`.

## 6. Technology Stack
Python 3.11/3.12, `torch`, `torchvision`, `Pillow`, `scikit-learn`, `matplotlib`, `seaborn`, `streamlit`, `pytest`.

## 7. Installation & Virtual Environment Setup
```bash
cd 05-Clothing-Image-Classifier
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
python train.py --download --epochs 5  # Full Fashion-MNIST
python train.py --demo                 # Demonstration sample only
```

## 10. Application Launch Command
```bash
streamlit run app.py
```

## 11. Prediction Instructions
```bash
python predict.py --image data/sample/class_0.png
```

## 12. Example Input / Output
**Input**: 28×28 grayscale sneaker image  
**Output**: `Predicted: Sneaker (Confidence: 97.80%)`

## 13. Troubleshooting
- White-background product photos should keep `Auto-invert light background` checked so they match Fashion-MNIST's dark background.

## 14. Limitations and Future Improvements
- Trained on 28×28 grayscale images; complex multi-object photos require background removal or higher-resolution backbones (ResNet).
