"""Tests for segmentation.crop."""

import numpy as np
from PIL import Image

from segmentation.crop import (
    CROP_HEIGHT,
    CROP_LEFT,
    CROP_TOP,
    CROP_WIDTH,
    crop_camera_view,
)


def test_crop_size_and_origin():
    arr = np.zeros((1080, 1920), np.uint8)
    arr[CROP_TOP, CROP_LEFT] = 255  # top-left pixel of the camera view
    arr[CROP_TOP - 1, CROP_LEFT - 1] = 128  # just outside it
    cropped = np.array(crop_camera_view(Image.fromarray(arr)))
    assert cropped.shape == (CROP_HEIGHT, CROP_WIDTH)
    assert cropped[0, 0] == 255
    assert 128 not in cropped
