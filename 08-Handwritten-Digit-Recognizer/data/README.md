# Dataset Setup — Handwritten Digit Recognizer

## Official Dataset
- **Name**: MNIST Handwritten Digits
- **URL**: https://yann.lecun.com/exdb/mnist/

## How to Download
### Option 1: Using the included downloader
```bash
python validate_data.py --download
```
### Option 2: Manual Download
Place the 4 MNIST `.gz` files in `data/raw/MNIST/raw/`.

## Validate Dataset
```bash
python validate_data.py
```

## Note on Demonstration Data
`data/sample/digit_0.png` .. `digit_9.png` are synthetic 28×28 digit images for testing the CNN pipeline.
