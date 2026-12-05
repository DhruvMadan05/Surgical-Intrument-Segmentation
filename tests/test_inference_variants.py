"""Tests for the variant grid in compare_inference_variants."""

import numpy as np

from scripts.evaluation.compare_inference_variants import (
    BASES,
    BORDER_MARGIN,
    build_variants,
)


def _maps(prob: np.ndarray) -> dict:
    """Maps dict with the same probabilities for every base."""
    maps = {base: prob for base in BASES}
    maps["nearest"] = prob > 0.5
    return maps


def test_every_base_gets_the_full_grid():
    variants = build_variants()
    for base in BASES:
        assert base in variants
        assert f"{base}@0.3" in variants
        assert f"{base}+min2000" in variants
        assert f"{base}+border+min2000" in variants


def test_border_rule_keeps_region_inside_the_dark_frame_band():
    # Regression: the camera view has a ~10 px dark frame the network never
    # labels, so a 1 px border band erased every prediction.
    prob = np.zeros((200, 200))
    prob[10:60, 10:60] = 0.9  # 10 px from the edge, like a real instrument
    prob[100:120, 100:120] = 0.9  # floating blob in the middle
    mask = build_variants()["bilinear+border"](_maps(prob))
    assert BORDER_MARGIN > 10
    assert mask[30, 30]
    assert not mask[110, 110]


def test_threshold_variant_uses_its_threshold():
    prob = np.full((8, 8), 0.45)
    variants = build_variants()
    assert variants["bilinear@0.4"](_maps(prob)).all()
    assert not variants["bilinear"](_maps(prob)).any()
