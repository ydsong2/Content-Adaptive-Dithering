from __future__ import annotations

import cv2
import numpy as np


def calculate_low_pass_fidelity(
    original_image: np.ndarray,
    dithered_image: np.ndarray,
    sigma_value: float = 2.0,
) -> float:
    blurred_original = cv2.GaussianBlur(original_image, (0, 0), sigma_value)
    blurred_dithered = cv2.GaussianBlur(dithered_image, (0, 0), sigma_value)
    mean_squared_error = np.mean((blurred_original - blurred_dithered) ** 2)
    return float(mean_squared_error)


def calculate_edge_f1_score(
    original_image: np.ndarray,
    dithered_image: np.ndarray,
    threshold_one: int = 100,
    threshold_two: int = 200,
) -> float:
    original_uint8 = (original_image * 255).astype(np.uint8)
    dithered_uint8 = (dithered_image * 255).astype(np.uint8)

    edges_original = cv2.Canny(original_uint8, threshold_one, threshold_two) > 128
    edges_dithered = cv2.Canny(dithered_uint8, threshold_one, threshold_two) > 128

    true_positives = np.sum(edges_original & edges_dithered)
    false_positives = np.sum((~edges_original) & edges_dithered)
    false_negatives = np.sum(edges_original & (~edges_dithered))

    precision = true_positives / (true_positives + false_positives + 1e-8)
    recall = true_positives / (true_positives + false_negatives + 1e-8)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-8)
    return float(f1_score)
