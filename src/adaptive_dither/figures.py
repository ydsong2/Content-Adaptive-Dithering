from __future__ import annotations

import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .dithering import adaptive_dither, floyd_steinberg_dither
from .io_utils import center_crop_square, list_images, load_and_prepare_image
from .metrics import calculate_edge_f1_score, calculate_low_pass_fidelity
from .sharpness import compute_sharpness_map

_DPI = 300


def _ensure_parent(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def save_pipeline_figure(
    image_path: str,
    output_path: str,
    sensitivity_multiplier: float = 1.5,
) -> str:
    _ensure_parent(output_path)
    image = load_and_prepare_image(image_path)
    sharpness_map = compute_sharpness_map(image, use_bilateral=True)
    vanilla = floyd_steinberg_dither(image)
    adaptive = adaptive_dither(image, sharpness_map, sensitivity_multiplier=sensitivity_multiplier)

    fig, axes = plt.subplots(1, 4, figsize=(16, 8))
    panels = [
        (image, "Original Image", "gray"),
        (sharpness_map, "DoG Sharpness Map", "hot"),
        (vanilla, "Vanilla Floyd-Steinberg", "gray"),
        (adaptive, "Adaptive Dither (Soft)", "gray"),
    ]
    for ax, (data, title, cmap) in zip(axes, panels):
        kwargs = {"vmin": 0, "vmax": 1} if cmap == "gray" else {}
        ax.imshow(data, cmap=cmap, **kwargs)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_ablation_maps(image_path: str, output_path: str) -> str:
    _ensure_parent(output_path)
    image = load_and_prepare_image(image_path)
    standard = compute_sharpness_map(image, use_bilateral=False)
    bilateral = compute_sharpness_map(image, use_bilateral=True)

    fig, axes = plt.subplots(1, 2, figsize=(8, 6))
    axes[0].imshow(standard, cmap="hot")
    axes[0].set_title("Standard DoG Sharpness Map")
    axes[0].axis("off")
    axes[1].imshow(bilateral, cmap="hot")
    axes[1].set_title("Bilateral + DoG Sharpness Map")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_canny_comparison(
    image_path: str,
    output_path: str,
    crop_x_start: int = 150,
    crop_y_start: int = 200,
    patch_size: int = 80,
    sensitivity_multiplier: float = 1.5,
) -> str:
    _ensure_parent(output_path)
    image = load_and_prepare_image(image_path)
    sharpness_map = compute_sharpness_map(image, use_bilateral=True)
    vanilla = floyd_steinberg_dither(image)
    adaptive = adaptive_dither(image, sharpness_map, sensitivity_multiplier=sensitivity_multiplier)

    ys, xs = slice(crop_y_start, crop_y_start + patch_size), slice(crop_x_start, crop_x_start + patch_size)
    patch_vanilla = vanilla[ys, xs]
    patch_adaptive = adaptive[ys, xs]
    edges_vanilla = cv2.Canny((patch_vanilla * 255).astype(np.uint8), 100, 200)
    edges_adaptive = cv2.Canny((patch_adaptive * 255).astype(np.uint8), 100, 200)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    panels = [
        (patch_vanilla, "Vanilla F-S Crop", {"vmin": 0, "vmax": 1}),
        (patch_adaptive, "Adaptive Crop", {"vmin": 0, "vmax": 1}),
        (edges_vanilla, "Vanilla Canny Edges", {}),
        (edges_adaptive, "Adaptive Canny Edges", {}),
    ]
    for ax, (data, title, kwargs) in zip(axes, panels):
        ax.imshow(data, cmap="gray", **kwargs)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_sensitivity_sweep(
    image_path: str,
    output_path: str,
    sensitivity_range: np.ndarray | None = None,
) -> str:
    _ensure_parent(output_path)
    if sensitivity_range is None:
        sensitivity_range = np.linspace(0.0, 4.0, num=15)

    image = load_and_prepare_image(image_path)
    sharpness_map = compute_sharpness_map(image, use_bilateral=True)

    mse_results, f1_results = [], []
    for sensitivity_value in sensitivity_range:
        dithered = adaptive_dither(
            image, sharpness_map, sensitivity_multiplier=sensitivity_value, use_hard_threshold=False
        )
        mse_results.append(calculate_low_pass_fidelity(image, dithered, sigma_value=2.0))
        f1_results.append(calculate_edge_f1_score(image, dithered))

    fig, axis_mse = plt.subplots(figsize=(8, 5))
    axis_mse.set_xlabel("Sensitivity Parameter")
    axis_mse.set_ylabel("Low-Pass Fidelity (MSE)", color="tab:red")
    axis_mse.plot(sensitivity_range, mse_results, marker="o", color="tab:red")
    axis_mse.tick_params(axis="y", labelcolor="tab:red")

    axis_f1 = axis_mse.twinx()
    axis_f1.set_ylabel("Edge Preservation (F1-Score)", color="tab:blue")
    axis_f1.plot(sensitivity_range, f1_results, marker="s", color="tab:blue")
    axis_f1.tick_params(axis="y", labelcolor="tab:blue")

    axis_mse.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_dataset_grid(
    image_dir: str,
    output_path: str,
    sensitivity_multiplier: float = 1.5,
    use_hard_threshold: bool = False,
) -> str:
    _ensure_parent(output_path)
    image_files = list_images(image_dir)
    num_images = len(image_files)
    column_titles = ["Original Image", "DoG Sharpness Map", "Vanilla F-S", "Adaptive Dither"]

    fig, axes = plt.subplots(
        num_images,
        4,
        figsize=(13, 3.25 * num_images),
        gridspec_kw={"wspace": 0.04, "hspace": 0.04},
    )
    if num_images == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, filename_img in enumerate(image_files):
        image = load_and_prepare_image(os.path.join(image_dir, filename_img))
        sharpness_map = compute_sharpness_map(image, use_bilateral=True)
        vanilla = floyd_steinberg_dither(image)
        adaptive = adaptive_dither(
            image,
            sharpness_map,
            sensitivity_multiplier=sensitivity_multiplier,
            use_hard_threshold=use_hard_threshold,
        )

        panels = [
            (center_crop_square(image), "gray"),
            (center_crop_square(sharpness_map), "hot"),
            (center_crop_square(vanilla), "gray"),
            (center_crop_square(adaptive), "gray"),
        ]
        for col, (data, cmap) in enumerate(panels):
            ax = axes[i, col]
            kwargs = {"vmin": 0, "vmax": 1} if cmap == "gray" else {}
            ax.imshow(data, cmap=cmap, aspect="equal", **kwargs)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(column_titles[col], fontsize=13)

    plt.savefig(output_path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path
