"""Tests for segmentation.reporting."""

import pytest

from segmentation import reporting

METRICS = {
    "per_sequence": {
        "1": {"mean_iou": 0.5, "mean_dice": 0.6, "num_frames": 75},
        "9": {"mean_iou": 1.0, "mean_dice": 1.0, "num_frames": 300},
    }
}


def test_sequence_scores():
    assert reporting.sequence_scores(METRICS) == {1: 0.5, 9: 1.0}
    assert reporting.sequence_scores(METRICS, "mean_dice")[1] == 0.6


def test_frame_weighted_mean():
    assert reporting.frame_weighted_mean(METRICS, [1, 9]) == pytest.approx(
        (0.5 * 75 + 1.0 * 300) / 375
    )
    assert reporting.frame_weighted_mean(METRICS, [1]) == 0.5


def test_write_tables(tmp_path):
    md, csv_path = tmp_path / "t.md", tmp_path / "t.csv"
    reporting.write_tables(["Name", "IoU"], [["a", "0.5"]], md, csv_path)
    assert md.read_text().splitlines() == [
        "| Name | IoU |",
        "|---|---:|",
        "| a | 0.5 |",
    ]
    assert csv_path.read_text().splitlines() == ["Name,IoU", "a,0.5"]


def test_portable_path_is_repo_relative_or_bare_name(tmp_path):
    from segmentation import paths

    inside = paths.CHECKPOINT_DIR / "unet_resnet34.pt"
    assert paths.portable(inside) == "checkpoints/unet_resnet34.pt"
    assert paths.portable(tmp_path / "elsewhere" / "x.pt") == "x.pt"
