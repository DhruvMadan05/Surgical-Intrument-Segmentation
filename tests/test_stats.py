"""Tests for segmentation.stats."""

import numpy as np
import pytest

from segmentation.stats import block_bootstrap_means, confidence_interval


def test_constant_values_give_zero_width_interval():
    mean, low, high = confidence_interval({1: [0.8] * 75, 9: [0.8] * 300})
    assert mean == low == high == pytest.approx(0.8)


def test_mean_is_frame_weighted():
    mean, _, _ = confidence_interval({1: [0.0] * 10, 2: [1.0] * 30})
    assert mean == pytest.approx(0.75)


def test_bootstrap_centres_on_the_mean():
    rng = np.random.default_rng(0)
    values = {1: rng.random(300)}
    samples = block_bootstrap_means(values, block=10, num_samples=4000)
    assert samples.mean() == pytest.approx(values[1].mean(), abs=0.01)


def test_blocks_widen_interval_for_correlated_frames():
    """Long runs of identical values: i.i.d. resampling is overconfident."""
    values = {1: np.repeat([0.2, 1.0], 50).tolist() * 3}
    _, lo_iid, hi_iid = confidence_interval(values, block=1)
    _, lo_blk, hi_blk = confidence_interval(values, block=50)
    assert (hi_blk - lo_blk) > 2 * (hi_iid - lo_iid)
