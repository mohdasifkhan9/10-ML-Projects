"""Inference CLI and helpers for Clothing Image Classifier."""

import argparse
from pathlib import Path
from PIL import Image
import torch

import config
from src.model import FashionCNN
from src.preprocessing import preprocess_uploaded_image


def load_trained_cnn() -> FashionCNN:
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained CNN weights not found at '{config.MODEL_PATH}'. Run 'python train.py' (or '--demo') first."
        )
    model = FashionCNN(num_classes=len(config.CLASS_NAMES))
    state = torch.load(config.MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_image(image: Image.Image, invert_if_light_bg: bool = True) -> dict:
    model = load_trained_cnn()
    tensor = preprocess_uploaded_image(image, invert_if_light_bg=invert_if_light_bg)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()

    top_idx = int(probs.argmax())
    return {
        "predicted_class": config.CLASS_NAMES[top_idx],
        "confidence": round(float(probs[top_idx]), 4),
        "probabilities": {
            name: round(float(p), 4) for name, p in zip(config.CLASS_NAMES, probs)
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Classify a clothing image.")
    parser.add_argument("--image", type=Path, required=True, help="Path to clothing image.")
    args = parser.parse_args()

    img = Image.open(args.image)
    res = predict_image(img)
    print(f"Predicted: {res['predicted_class']} (Confidence: {res['confidence']*100:.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
