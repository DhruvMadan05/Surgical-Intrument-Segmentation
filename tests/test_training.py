"""Tests for the validation split, frame cache, augmentation and losses."""

import numpy as np
import pytest
import torch

from scripts.training import train_model
from segmentation import dataset
from segmentation.augment import TrainAugment


@pytest.fixture
def train_split(fake_dataset, monkeypatch):
    monkeypatch.setattr(dataset, "TRAIN_SEQUENCES", (1, 2))
    return dataset.train_pairs(fake_dataset["training"], fake_dataset["test"])


def test_split_validation_holds_out_latest_frames(train_split):
    fit, val = dataset.split_validation(train_split, 1)
    assert sorted(f.name for f, _ in val) == ["frame001.png"] * 2
    assert sorted(f.name for f, _ in fit) == ["frame000.png"] * 2
    assert set(fit).isdisjoint(val)


def test_split_validation_zero_keeps_everything(train_split):
    fit, val = dataset.split_validation(train_split, 0)
    assert fit == train_split and val == []


def test_cache_matches_disk(train_split):
    cached = dataset.InstrumentSegDataset(train_split, cache=True)
    uncached = dataset.InstrumentSegDataset(train_split)
    for i in range(len(train_split)):
        for a, b in zip(cached[i], uncached[i]):
            assert torch.equal(a, b)


def test_augment_keeps_shapes_and_binary_mask():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)
    mask = np.zeros((64, 80), np.uint8)
    mask[20:40, 30:50] = 1
    aug = TrainAugment()
    for _ in range(10):
        out_image, out_mask = aug(image, mask)
        assert out_image.shape == image.shape and out_image.dtype == np.uint8
        assert out_mask.shape == mask.shape
        assert set(np.unique(out_mask)) <= {0, 1}


def test_augment_moves_image_and_mask_together():
    """With colour jitter off, a mask of the bright pixels stays aligned."""
    torch.manual_seed(1)
    image = np.zeros((64, 80, 3), np.uint8)
    image[10:30, 5:25] = 255
    mask = (image[..., 0] > 0).astype(np.uint8)
    aug = TrainAugment(brightness=0, contrast=0, saturation=0, hue=0)
    for _ in range(10):
        out_image, out_mask = aug(image, mask)
        bright = out_image[..., 0] > 127
        agreement = (bright == out_mask.astype(bool)).mean()
        assert agreement > 0.98


def test_batch_iou():
    logits = torch.full((2, 1, 2, 2), -10.0)
    logits[0, 0, 0, 0] = 10.0
    targets = torch.zeros((2, 1, 2, 2))
    targets[0, 0, 0, :] = 1.0
    assert train_model.batch_iou(logits, targets) == [0.5, 1.0]


def test_bce_dice_adds_bce():
    logits = torch.zeros((1, 1, 2, 2))
    targets = torch.ones((1, 1, 2, 2))
    dice = train_model.compute_loss("dice", logits, targets)
    both = train_model.compute_loss("bce_dice", logits, targets)
    assert both.item() == pytest.approx(dice.item() + np.log(2), rel=1e-5)
