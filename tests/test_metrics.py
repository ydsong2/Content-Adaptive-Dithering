import numpy as np
import pytest

from adaptive_dither.metrics import calculate_edge_f1_score, calculate_low_pass_fidelity


def test_low_pass_fidelity_zero_for_identical_images():
    rng = np.random.default_rng(0)
    image = rng.random((32, 32)).astype(np.float32)
    assert calculate_low_pass_fidelity(image, image) == pytest.approx(0.0, abs=1e-12)


def test_low_pass_fidelity_increases_with_difference():
    image = np.zeros((32, 32), dtype=np.float32)
    near = image.copy()
    near[10:20, 10:20] = 0.1
    far = image.copy()
    far[10:20, 10:20] = 0.9
    assert calculate_low_pass_fidelity(image, far) > calculate_low_pass_fidelity(image, near)


def test_edge_f1_in_unit_interval():
    rng = np.random.default_rng(1)
    a = rng.random((48, 48)).astype(np.float32)
    b = rng.random((48, 48)).astype(np.float32)
    score = calculate_edge_f1_score(a, b)
    assert 0.0 <= score <= 1.0


def test_edge_f1_perfect_for_identical_edges():
    image = np.zeros((64, 64), dtype=np.float32)
    image[:, 32:] = 1.0
    assert calculate_edge_f1_score(image, image) == pytest.approx(1.0, abs=1e-6)
