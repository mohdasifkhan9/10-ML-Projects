"""Image preprocessing for handwritten digit inference."""

import numpy as np
from PIL import Image, ImageOps
import torch

import config
from src.data_loader import get_transforms


def preprocess_digit_image(image: Image.Image, invert_if_light_bg: bool = True) -> torch.Tensor:
    """Convert an uploaded digit image to a (1, 1, 28, 28) MNIST-normalized tensor."""
    gray = image.convert("L")
    if invert_if_light_bg:
        arr = np.asarray(gray, dtype=np.float32)
        if float(np.mean(arr)) > 127.0:
            gray = ImageOps.invert(gray)
    resized = gray.resize((config.IMAGE_SIZE, config.IMAGE_SIZE), Image.Resampling.BILINEAR)
    return get_transforms()(resized).unsqueeze(0)
