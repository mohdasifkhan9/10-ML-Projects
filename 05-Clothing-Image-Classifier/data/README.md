# Dataset Setup — Clothing Image Classifier

## Official Dataset
- **Name**: Fashion-MNIST
- **Source**: Zalando Research
- **URL**: https://github.com/zalandoresearch/fashion-mnist

## How to Download
### Option 1: Using the included validator/downloader
```bash
python validate_data.py --download
```
### Option 2: Manual Download
Download the 4 `.gz` files from https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion and place them in:
```
data/raw/FashionMNIST/raw/
├── train-images-idx3-ubyte.gz
├── train-labels-idx1-ubyte.gz
├── t10k-images-idx3-ubyte.gz
└── t10k-labels-idx1-ubyte.gz
```

## Validate Dataset
```bash
python validate_data.py
```

## Note on Demonstration Data
`data/sample/` contains 10 tiny synthetic 28x28 PNG images (one per clothing class) for testing the CNN pipeline and UI before downloading Fashion-MNIST.
