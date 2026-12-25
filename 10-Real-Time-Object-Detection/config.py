"""Configuration for Real-Time Object Detection (YOLO + OpenCV)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
COCO_DIR = RAW_DATA_DIR / "coco"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
SAMPLE_IMAGE_PATH = SAMPLE_DATA_DIR / "sample_scene.jpg"

MODELS_DIR = BASE_DIR / "models"
DEFAULT_WEIGHTS = "yolov8n.pt"
LOCAL_WEIGHTS_PATH = MODELS_DIR / DEFAULT_WEIGHTS
METRICS_PATH = MODELS_DIR / "metrics.json"

DEFAULT_CONFIDENCE = 0.25
RANDOM_STATE = 42
