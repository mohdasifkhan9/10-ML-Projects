"""Inference CLI and helpers for Handwritten Digit Recognizer."""

import argparse
from pathlib import Path
from PIL import Image
import torch

import config
from src.model import DigitCNN
from src.preprocessing import preprocess_digit_image


def load_trained_cnn() -> DigitCNN:
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{config.MODEL_PATH}'. Run 'python train.py' (or '--demo') first."
        )
    model = DigitCNN(num_classes=10)
    model.load_state_dict(torch.load(config.MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    return model


def predict_digit(image: Image.Image, invert_if_light_bg: bool = True) -> dict:
    model = load_trained_cnn()
    tensor = preprocess_digit_image(image, invert_if_light_bg=invert_if_light_bg)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0).numpy()

    pred_digit = int(probs.argmax())
    return {
        "predicted_digit": pred_digit,
        "confidence": round(float(probs[pred_digit]), 4),
        "probabilities": {str(i): round(float(probs[i]), 4) for i in range(10)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict a handwritten digit from an image.")
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()

    res = predict_digit(Image.open(args.image))
    print(f"Predicted Digit: {res['predicted_digit']} (Confidence: {res['confidence']*100:.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
