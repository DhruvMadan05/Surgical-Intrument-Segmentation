"""Tests for the mask-merging and mask-restoring data-prep scripts."""

import numpy as np
from PIL import Image

from scripts.data_prep import make_binary_masks, restore_official_test_masks
from tests.conftest import blank_mask, square_mask, write_png


def test_label_to_mask_ignores_alpha_channel():
    rgba = np.zeros((4, 4, 4), np.uint8)
    rgba[..., 3] = 255  # opaque everywhere, no instrument
    rgba[0, 0, :3] = 30
    mask = make_binary_masks.label_to_mask(Image.fromarray(rgba))
    assert mask.sum() == 1 and mask[0, 0]


def test_label_to_mask_drops_single_channel_noise():
    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[0, 0] = (1, 0, 0)  # compression noise
    rgb[1, 1] = (20, 20, 20)  # real label
    mask = make_binary_masks.label_to_mask(Image.fromarray(rgb))
    assert mask.tolist() == [[False, False], [False, True]]


def test_merge_skips_other_labels(tmp_path):
    seq = tmp_path / "instrument_dataset_1"
    gt = seq / "ground_truth"
    instrument = square_mask(value=10)
    probe = blank_mask()
    probe[500:510, 800:900] = 10
    write_png(gt / "Left_Prograsp_Forceps_labels" / "frame000.png", instrument)
    write_png(gt / "Other_labels" / "frame000.png", probe)

    written = make_binary_masks.merge_dataset(seq)

    assert written == 1
    merged = np.array(Image.open(seq / "binary_masks" / "frame000.png"))
    np.testing.assert_array_equal(merged > 0, instrument > 0)
    assert set(np.unique(merged)) == {0, 255}


def test_merge_respects_overwrite_flag(tmp_path):
    seq = tmp_path / "instrument_dataset_1"
    write_png(
        seq / "ground_truth" / "A_labels" / "frame000.png", square_mask()
    )
    assert make_binary_masks.merge_dataset(seq) == 1
    assert make_binary_masks.merge_dataset(seq) == 0
    assert make_binary_masks.merge_dataset(seq, overwrite=True) == 1


def test_restore_official_masks(fake_dataset):
    test = fake_dataset["test"]
    official = test / "instrument_dataset_2" / "ground_truth"
    mask_dir = official / "BinarySegmentation"
    backup = official / "BinarySegmentation_official_backup"
    backup.mkdir()
    for path in mask_dir.glob("frame*.png"):
        Image.open(path).save(backup / path.name)  # original
        Image.fromarray(blank_mask()).save(path)  # overwritten copy

    restored = restore_official_test_masks.restore_sequence(test, 2)

    assert restored == 2
    assert not backup.exists()
    for path in mask_dir.glob("frame*.png"):
        np.testing.assert_array_equal(
            np.array(Image.open(path)), square_mask()
        )
    # Nothing to do when there is no backup.
    assert restore_official_test_masks.restore_sequence(test, 1) == 0
