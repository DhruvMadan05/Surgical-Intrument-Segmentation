"""Shared fixtures: a tiny synthetic EndoVis-style dataset on disk."""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
from PIL import Image

from segmentation.crop import CROP_BOX

FRAME_SIZE = (1920, 1080)  # (width, height) of a raw EndoVis frame


def write_png(path: Path, array: np.ndarray) -> None:
    """Saves an array as a PNG, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def blank_mask() -> np.ndarray:
    """A full-size (1080, 1920) all-background uint8 mask."""
    return np.zeros(FRAME_SIZE[::-1], dtype=np.uint8)


def square_mask(value: int = 255) -> np.ndarray:
    """A full-size mask with a 100x100 square inside the camera view."""
    mask = blank_mask()
    left, top = CROP_BOX[0], CROP_BOX[1]
    mask[top + 100 : top + 200, left + 100 : left + 200] = value
    return mask


@pytest.fixture
def fake_dataset(tmp_path: Path) -> Dict[str, Path]:
    """Builds training/ and test/ trees for sequences 1, 2, 9 and 10.

    Each sequence has 4 frames. Sequences 1-2 hold out frames 2-3 as
    test frames (like 225-299 in the real data); sequences 9-10 hold out
    all 4. Sequence 1 keeps its official masks directly under
    BinarySegmentation/ (the real HF mirror's quirk); the others nest them
    under ground_truth/.
    """
    training = tmp_path / "training"
    test = tmp_path / "test"
    frame = np.full((*FRAME_SIZE[::-1], 3), 120, dtype=np.uint8)
    names: List[str] = [f"frame{i:03d}.png" for i in range(4)]
    for n in (1, 2, 9, 10):
        seq = training / f"instrument_dataset_{n}"
        for name in names:
            write_png(seq / "left_frames" / name, frame)
            write_png(seq / "binary_masks" / name, square_mask())
        test_names = names if n in (9, 10) else names[2:]
        if n == 1:
            mask_dir = test / f"instrument_dataset_{n}" / "BinarySegmentation"
        else:
            mask_dir = (
                test
                / f"instrument_dataset_{n}"
                / "ground_truth"
                / "BinarySegmentation"
            )
        for name in test_names:
            write_png(mask_dir / name, square_mask())
    return {"training": training, "test": test, "names": names}
