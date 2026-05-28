import numpy as np

from adaptive_dither.io_utils import center_crop_square


def test_center_crop_square_landscape():
    image = np.arange(8 * 12, dtype=np.float32).reshape(8, 12)
    cropped = center_crop_square(image)
    assert cropped.shape == (8, 8)
    np.testing.assert_array_equal(cropped, image[:, 2:10])


def test_center_crop_square_portrait():
    image = np.arange(12 * 8, dtype=np.float32).reshape(12, 8)
    cropped = center_crop_square(image)
    assert cropped.shape == (8, 8)
    np.testing.assert_array_equal(cropped, image[2:10, :])


def test_center_crop_square_already_square():
    image = np.zeros((10, 10), dtype=np.float32)
    assert center_crop_square(image).shape == (10, 10)
