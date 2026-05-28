from __future__ import annotations

import os

import pandas as pd

from .dithering import adaptive_dither, floyd_steinberg_dither
from .io_utils import list_images, load_and_prepare_image
from .metrics import calculate_edge_f1_score, calculate_low_pass_fidelity
from .sharpness import compute_sharpness_map


def evaluate_dataset(
    image_dir: str,
    sensitivity_multiplier: float = 1.5,
    use_bilateral: bool = True,
) -> pd.DataFrame:
    evaluation_results = []
    for filename_image in list_images(image_dir):
        filepath = os.path.join(image_dir, filename_image)
        current_image = load_and_prepare_image(filepath)
        current_sharpness_map = compute_sharpness_map(current_image, use_bilateral=use_bilateral)
        current_vanilla_image = floyd_steinberg_dither(current_image)
        current_adaptive_image = adaptive_dither(
            current_image, current_sharpness_map, sensitivity_multiplier=sensitivity_multiplier
        )

        evaluation_results.append(
            {
                "Image": filename_image,
                "Vanilla F1": calculate_edge_f1_score(current_image, current_vanilla_image),
                "Adaptive F1": calculate_edge_f1_score(current_image, current_adaptive_image),
                "Vanilla MSE": calculate_low_pass_fidelity(current_image, current_vanilla_image),
                "Adaptive MSE": calculate_low_pass_fidelity(current_image, current_adaptive_image),
            }
        )

    results_dataframe = pd.DataFrame(evaluation_results)
    average_row = {
        "Image": "Average",
        "Vanilla F1": results_dataframe["Vanilla F1"].mean(),
        "Adaptive F1": results_dataframe["Adaptive F1"].mean(),
        "Vanilla MSE": results_dataframe["Vanilla MSE"].mean(),
        "Adaptive MSE": results_dataframe["Adaptive MSE"].mean(),
    }
    return pd.concat([results_dataframe, pd.DataFrame([average_row])], ignore_index=True)
