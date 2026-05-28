from __future__ import annotations

import os

import cv2
import numpy as np

ImageExtensions = (".jpg", ".jpeg", ".png")


def load_and_prepare_image(filepath: str) -> np.ndarray:
    image_array = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    if image_array is None:
        raise FileNotFoundError(f"Could not read image: {filepath}")
    return image_array.astype(np.float32) / 255.0


def list_images(image_dir: str) -> list[str]:
    return sorted(
        f for f in os.listdir(image_dir) if f.lower().endswith(ImageExtensions)
    )


def center_crop_square(image_array: np.ndarray) -> np.ndarray:
    height, width = image_array.shape[:2]
    side = min(height, width)
    top = (height - side) // 2
    left = (width - side) // 2
    return image_array[top : top + side, left : left + side]
