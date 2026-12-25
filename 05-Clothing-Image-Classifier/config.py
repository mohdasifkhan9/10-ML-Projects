"""Configuration for Clothing Image Classifier (Fashion-MNIST)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
FASHION_MNIST_RAW_DIR = RAW_DATA_DIR / "FashionMNIST" / "raw"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = MODELS_DIR / "plots"

MODEL_PATH = MODELS_DIR / "fashion_cnn.pt"
METRICS_PATH = MODELS_DIR / "metrics.json"

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

REQUIRED_IDX_FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]

RANDOM_STATE = 42
BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 1e-3
IMAGE_SIZE = 28
