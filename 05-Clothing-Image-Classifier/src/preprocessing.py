"""Image preprocessing for Fashion-MNIST inference."""

import numpy as np
from PIL import Image, ImageOps
import torch

import config
from src.data_loader import get_eval_transforms


def preprocess_uploaded_image(image: Image.Image, invert_if_light_bg: bool = True) -> torch.Tensor:
    """Convert an arbitrary RGB/grayscale PIL image to a (1, 1, 28, 28) normalized tensor."""
    gray = image.convert("L")
    if invert_if_light_bg:
        arr = np.asarray(gray, dtype=np.float32)
        # Fashion-MNIST has dark background (0) and bright clothing (255)
        if float(np.mean(arr)) > 127.0:
            gray = ImageOps.invert(gray)

    resized = gray.resize((config.IMAGE_SIZE, config.IMAGE_SIZE), Image.Resampling.BILINEAR)
    tensor = get_eval_transforms()(resized).unsqueeze(0)
    return tensor
