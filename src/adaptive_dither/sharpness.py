from __future__ import annotations

import cv2
import numpy as np


def compute_sharpness_map(
    image_array: np.ndarray,
    use_bilateral: bool = True,
    diameter: int = 5,
    sigma_color: float = 0.1,
    sigma_space: float = 2.0,
    sigma_blur_one: float = 0.5,
    sigma_blur_two: float = 2.0,
) -> np.ndarray:
    if use_bilateral:
        smoothed_image = cv2.bilateralFilter(image_array, diameter, sigma_color, sigma_space)
    else:
        smoothed_image = image_array

    gaussian_blur_one = cv2.GaussianBlur(smoothed_image, (0, 0), sigma_blur_one)
    gaussian_blur_two = cv2.GaussianBlur(smoothed_image, (0, 0), sigma_blur_two)
    difference_of_gaussians = gaussian_blur_one - gaussian_blur_two
    absolute_sharpness = np.abs(difference_of_gaussians)

    normalized_sharpness = (absolute_sharpness - np.min(absolute_sharpness)) / (
        np.max(absolute_sharpness) - np.min(absolute_sharpness) + 1e-8
    )
    return normalized_sharpness
