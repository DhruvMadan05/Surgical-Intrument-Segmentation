"""Tests for the train/test split and the PyTorch dataset."""

import numpy as np
import pytest
import torch

from segmentation import dataset


def test_official_mask_dir_handles_both_layouts(fake_dataset):
    test = fake_dataset["test"]
    assert dataset.official_mask_dir(test, 1).parent.name == (
        "instrument_dataset_1"
    )
    assert dataset.official_mask_dir(test, 2).parent.name == "ground_truth"


def test_test_frame_names_come_from_files(fake_dataset):
    names = fake_dataset["names"]
    assert dataset.test_frame_names(fake_dataset["test"], 1) == names[2:]
    assert dataset.test_frame_names(fake_dataset["test"], 9) == names


def test_missing_test_masks_raise(fake_dataset):
    with pytest.raises(FileNotFoundError):
        dataset.test_frame_names(fake_dataset["test"], 5)


def test_train_pairs_exclude_test_frames_and_held_out(
    fake_dataset, monkeypatch
):
    monkeypatch.setattr(dataset, "TRAIN_SEQUENCES", (1, 2))
    pairs = dataset.train_pairs(fake_dataset["training"], fake_dataset["test"])
    names = {(f.parent.parent.name, f.name) for f, _ in pairs}
    assert names == {
        (f"instrument_dataset_{n}", name)
        for n in (1, 2)
        for name in fake_dataset["names"][:2]
    }
    for frame, mask in pairs:
        assert mask.parent.name == "binary_masks"
        assert mask.name == frame.name


def test_train_and_test_never_share_a_frame(fake_dataset, monkeypatch):
    monkeypatch.setattr(dataset, "TRAIN_SEQUENCES", (1, 2))
    train, test = dataset.train_test_split(
        fake_dataset["training"], fake_dataset["test"]
    )
    assert {f for f, _ in train}.isdisjoint({f for f, _ in test})
    # Test masks are the official ones, not our binary_masks/.
    assert all(m.parent.name == "BinarySegmentation" for _, m in test)


def test_missing_train_mask_raises(fake_dataset, monkeypatch):
    monkeypatch.setattr(dataset, "TRAIN_SEQUENCES", (1,))
    seq = fake_dataset["training"] / "instrument_dataset_1"
    (seq / "binary_masks" / "frame000.png").unlink()
    with pytest.raises(FileNotFoundError):
        dataset.train_pairs(fake_dataset["training"], fake_dataset["test"])


def test_dataset_item_shapes_and_values(fake_dataset, monkeypatch):
    monkeypatch.setattr(dataset, "TRAIN_SEQUENCES", (1,))
    pairs = dataset.train_pairs(fake_dataset["training"], fake_dataset["test"])
    ds = dataset.InstrumentSegDataset(pairs)
    image, mask = ds[0]
    width, height = dataset.InstrumentSegDataset.DEFAULT_SIZE
    assert image.shape == (3, height, width)
    assert mask.shape == (1, height, width)
    assert image.dtype == torch.float32
    assert set(torch.unique(mask).tolist()) == {0.0, 1.0}
    # A uniform grey frame normalizes to (120/255 - mean) / std per channel.
    expected = (120 / 255 - dataset.IMAGENET_MEAN) / dataset.IMAGENET_STD
    np.testing.assert_allclose(
        image[:, 0, 0].numpy(), expected, rtol=1e-5, atol=1e-5
    )
    # The 100x100 square at full res becomes 25x25 at quarter scale.
    assert mask.sum().item() == pytest.approx(25 * 25, abs=50)
