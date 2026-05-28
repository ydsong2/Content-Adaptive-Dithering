import numpy as np
import pytest

from adaptive_dither.dithering import adaptive_dither, floyd_steinberg_dither


def test_floyd_steinberg_output_is_binary():
    rng = np.random.default_rng(0)
    image = rng.random((32, 32)).astype(np.float32)
    out = floyd_steinberg_dither(image)
    assert set(np.unique(out)).issubset({0.0, 1.0})
    assert out.shape == image.shape


def test_floyd_steinberg_preserves_solid_regions():
    assert np.all(floyd_steinberg_dither(np.ones((16, 16), dtype=np.float32)) == 1.0)
    assert np.all(floyd_steinberg_dither(np.zeros((16, 16), dtype=np.float32)) == 0.0)


def test_floyd_steinberg_conserves_average_tone():
    image = np.full((64, 64), 0.5, dtype=np.float32)
    out = floyd_steinberg_dither(image)
    assert out.mean() == pytest.approx(0.5, abs=0.05)


def test_adaptive_zero_sharpness_matches_baseline():
    rng = np.random.default_rng(1)
    image = rng.random((40, 40)).astype(np.float32)
    flat_map = np.zeros_like(image)
    np.testing.assert_array_equal(
        adaptive_dither(image, flat_map, sensitivity_multiplier=1.5),
        floyd_steinberg_dither(image),
    )


def test_adaptive_output_is_binary():
    rng = np.random.default_rng(2)
    image = rng.random((24, 24)).astype(np.float32)
    sharp = rng.random((24, 24)).astype(np.float32)
    out = adaptive_dither(image, sharp, use_hard_threshold=True)
    assert set(np.unique(out)).issubset({0.0, 1.0})
