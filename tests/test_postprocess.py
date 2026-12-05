"""Tests for segmentation.postprocess and the upsampling choices."""

import numpy as np
import pytest
import torch

from segmentation.model import probabilities_to_mask
from segmentation.postprocess import (
    keep_border_connected,
    remove_small_components,
)


def _two_blobs() -> np.ndarray:
    mask = np.zeros((20, 20), bool)
    mask[0:5, 0:5] = True  # 25 px, touches the border
    mask[10:12, 10:12] = True  # 4 px, interior
    return mask


def test_remove_small_components():
    out = remove_small_components(_two_blobs(), min_area=10)
    assert out.sum() == 25 and out[0, 0] and not out[10, 10]


def test_remove_small_components_on_empty_mask():
    empty = np.zeros((5, 5), bool)
    assert not remove_small_components(empty, 10).any()


def test_keep_border_connected():
    out = keep_border_connected(_two_blobs())
    assert out.sum() == 25 and not out[10, 10]


def test_diagonal_pixels_count_as_connected():
    mask = np.zeros((6, 6), bool)
    mask[0, 0] = mask[1, 1] = mask[2, 2] = True
    assert keep_border_connected(mask).sum() == 3


def test_nearest_upsampling_makes_blocks():
    probs = torch.zeros((1, 1, 2, 2))
    probs[0, 0, 0, 0] = 0.9
    mask = probabilities_to_mask(probs, (8, 8), upsample="nearest")
    assert mask.shape == (8, 8)
    assert mask[:4, :4].all() and mask.sum() == 16


def test_bilinear_upsampling_is_smooth_and_full_size():
    probs = torch.zeros((1, 1, 2, 2))
    probs[0, 0, 0, 0] = 0.9
    mask = probabilities_to_mask(probs, (8, 8), upsample="bilinear")
    assert mask.shape == (8, 8) and mask.dtype == np.bool_
    assert mask[0, 0] and not mask[7, 7]
    # The interpolated edge cuts the corner block, unlike nearest.
    assert 0 < mask.sum() < 16


def test_unknown_upsample_mode_raises():
    with pytest.raises(ValueError):
        probabilities_to_mask(torch.zeros((1, 1, 2, 2)), (4, 4), upsample="x")
