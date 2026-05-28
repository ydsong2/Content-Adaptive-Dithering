from __future__ import annotations

import numpy as np

_WEIGHT_RIGHT = 7.0 / 16.0
_WEIGHT_BOTTOM_LEFT = 3.0 / 16.0
_WEIGHT_BOTTOM = 5.0 / 16.0
_WEIGHT_BOTTOM_RIGHT = 1.0 / 16.0


def floyd_steinberg_dither(image_array: np.ndarray) -> np.ndarray:
    height, width = image_array.shape
    output_image = np.copy(image_array)
    for y in range(height):
        for x in range(width):
            old_pixel = output_image[y, x]
            new_pixel = 1.0 if old_pixel >= 0.5 else 0.0
            output_image[y, x] = new_pixel
            quantization_error = old_pixel - new_pixel

            if x + 1 < width:
                output_image[y, x + 1] += quantization_error * _WEIGHT_RIGHT
            if y + 1 < height:
                if x - 1 >= 0:
                    output_image[y + 1, x - 1] += quantization_error * _WEIGHT_BOTTOM_LEFT
                output_image[y + 1, x] += quantization_error * _WEIGHT_BOTTOM
                if x + 1 < width:
                    output_image[y + 1, x + 1] += quantization_error * _WEIGHT_BOTTOM_RIGHT
    return np.clip(output_image, 0, 1)


def adaptive_dither(
    image_array: np.ndarray,
    sharpness_map: np.ndarray,
    sensitivity_multiplier: float = 1.5,
    use_hard_threshold: bool = False,
    edge_cutoff_value: float = 0.3,
) -> np.ndarray:
    height, width = image_array.shape
    output_image = np.copy(image_array)
    for y in range(height):
        for x in range(width):
            old_pixel = output_image[y, x]
            new_pixel = 1.0 if old_pixel >= 0.5 else 0.0
            output_image[y, x] = new_pixel
            quantization_error = old_pixel - new_pixel

            edge_strength = np.clip(sharpness_map[y, x] * sensitivity_multiplier, 0.0, 1.0)

            if use_hard_threshold:
                dampening_factor = 0.0 if edge_strength > edge_cutoff_value else 1.0
            else:
                dampening_factor = 1.0 - np.sqrt(edge_strength)

            diffused_error = quantization_error * dampening_factor

            if x + 1 < width:
                output_image[y, x + 1] += diffused_error * _WEIGHT_RIGHT
            if y + 1 < height:
                if x - 1 >= 0:
                    output_image[y + 1, x - 1] += diffused_error * _WEIGHT_BOTTOM_LEFT
                output_image[y + 1, x] += diffused_error * _WEIGHT_BOTTOM
                if x + 1 < width:
                    output_image[y + 1, x + 1] += diffused_error * _WEIGHT_BOTTOM_RIGHT
    return np.clip(output_image, 0, 1)
