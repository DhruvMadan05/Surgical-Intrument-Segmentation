"""Tests for segmentation.metrics."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from segmentation import metrics
from segmentation.crop import CROP_HEIGHT, CROP_WIDTH


def test_iou_and_dice_known_values():
    pred = np.zeros((4, 4), bool)
    gt = np.zeros((4, 4), bool)
    pred[:2, :2] = True  # 4 px
    gt[:2, :] = True  # 8 px, overlap 4
    assert metrics.iou(pred, gt) == pytest.approx(4 / 8)
    assert metrics.dice(pred, gt) == pytest.approx(2 * 4 / 12)


def test_both_empty_scores_one():
    empty = np.zeros((3, 3), bool)
    assert metrics.iou(empty, empty) == 1.0
    assert metrics.dice(empty, empty) == 1.0


def test_prediction_on_empty_ground_truth_scores_zero():
    gt = np.zeros((3, 3), bool)
    pred = gt.copy()
    pred[0, 0] = True
    assert metrics.iou(pred, gt) == 0.0
    assert metrics.dice(pred, gt) == 0.0


def test_accepts_uint8_masks():
    a = np.array([[0, 255], [255, 0]], np.uint8)
    assert metrics.iou(a, a) == 1.0


def _write_mask(path: Path, fill: bool) -> None:
    arr = np.zeros((1080, 1920), np.uint8)
    if fill:
        arr[:] = 255
    Image.fromarray(arr).save(path)


def test_evaluate_by_sequence_pooled_vs_mean_of_sequences(tmp_path):
    """Sequence A: 1 frame scoring 0. Sequence B: 3 frames scoring 1."""
    pairs = {}
    for seq, n_frames in ((1, 1), (2, 3)):
        pairs[seq] = []
        for i in range(n_frames):
            mask = tmp_path / f"s{seq}_{i}.png"
            _write_mask(mask, fill=True)
            pairs[seq].append((tmp_path / f"frame_s{seq}_{i}", mask))

    def predict(frame_path):
        full = "frame_s2" in frame_path.name
        return np.full((CROP_HEIGHT, CROP_WIDTH), full, bool)

    summary = metrics.evaluate_by_sequence(pairs, predict, method="t")
    assert summary["per_sequence"]["1"]["mean_iou"] == 0.0
    assert summary["per_sequence"]["2"]["mean_iou"] == 1.0
    assert summary["overall_mean_of_sequences"]["mean_iou"] == 0.5
    assert summary["overall_pooled"]["mean_iou"] == pytest.approx(0.75)
    assert summary["overall_pooled"]["num_frames"] == 4
    assert "per_frame_iou" not in summary["per_sequence"]["1"]
