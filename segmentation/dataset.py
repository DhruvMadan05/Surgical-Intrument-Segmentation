"""Frame/mask pairing and train/test split for EndoVis 2017 sequences.

The test set for each sequence is whatever frame names are actually
present in the downloaded official test masks (dataset/test/, see
scripts/data_prep/download_test_masks.py) -- not an assumed index cutoff. For
instrument_dataset_1..8 that happens to be frame225-frame299 (75
frames) and for 9/10 it's frame000-frame299 (all 300), verified against
the real files, but the split is derived from the files themselves so
it can't silently drift out of sync with them. Training uses every
frame in instrument_dataset_1..8 NOT in that sequence's test set.
Sequences 9 and 10 are never used for training at all; they're held
out entirely as a stronger generalization check.

Train and test pairs come from different mask sources:
  - Train frames are scored against our own self-computed binary_masks/
    (scripts/data_prep/make_binary_masks.py), since no official binary
    ground truth exists for them.
  - Test frames are scored against the official EndoVis 2017
    BinarySegmentation masks (scripts/data_prep/download_test_masks.py),
    so results are comparable with the published challenge numbers.
The two sources agree exactly on every test frame
(scripts/analysis/compare_mask_sources.py), because make_binary_masks.py
leaves out the ultrasound probe (`Other_labels`), which the challenge
treats as background.
"""

from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from segmentation.crop import crop_camera_view

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# instrument_dataset_1..8; 9 and 10 are reserved for the stretch-goal
# held-out full-sequence evaluation.
TRAIN_SEQUENCES = range(1, 9)

ALL_SEQUENCES = range(1, 11)

# 9 and 10 have no training portion at all in this project -- they're
# evaluated on all 300 frames each, not just a 75-frame tail.
HELD_OUT_SEQUENCES = (9, 10)

FramePair = Tuple[Path, Path]


def official_mask_dir(test_root: Path, sequence: int) -> Path:
    """Resolves the official BinarySegmentation mask directory for a sequence.

    instrument_dataset_1's test masks sit directly under
    instrument_dataset_1/BinarySegmentation/, while every other sequence
    nests them under .../ground_truth/BinarySegmentation/ -- the HF
    mirror's folder layout is inconsistent between the two.
    """
    seq_dir = test_root / f"instrument_dataset_{sequence}"
    direct = seq_dir / "BinarySegmentation"
    if direct.is_dir():
        return direct
    return seq_dir / "ground_truth" / "BinarySegmentation"


def official_mask_path(
    test_root: Path, sequence: int, frame_name: str
) -> Path:
    """Resolves the official BinarySegmentation mask path for one frame."""
    return official_mask_dir(test_root, sequence) / frame_name


def test_frame_names(test_root: Path, sequence: int) -> List[str]:
    """Lists frame filenames actually present in a sequence's test masks.

    This is the source of truth for the train/test split: whatever
    frame names exist here are test frames, and every other frame in
    that sequence's left_frames/ is a train frame. Verified against the
    real downloaded files to be frame225-frame299 for
    instrument_dataset_1..8 and frame000-frame299 (all 300) for 9/10,
    but reading the directory directly means the split can't silently
    drift out of sync if the dataset ever changes.

    Raises:
        FileNotFoundError: If the sequence's official test mask
            directory doesn't exist (download_test_masks.py not run).
    """
    mask_dir = official_mask_dir(test_root, sequence)
    if not mask_dir.is_dir():
        raise FileNotFoundError(
            f"Missing official test masks for instrument_dataset_"
            f"{sequence} at {mask_dir}; run "
            "scripts/data_prep/download_test_masks.py first."
        )
    return sorted(p.name for p in mask_dir.glob("frame*.png"))


def train_pairs(
    dataset_root: Path, test_root: Optional[Path] = None
) -> List[FramePair]:
    """Training pairs for instrument_dataset_1..8.

    Uses every frame in each sequence NOT present in that sequence's
    official test set (see test_frame_names()), scored against our
    self-computed binary_masks/. Sequences 9 and 10 are never included.

    Args:
        dataset_root: Directory containing instrument_dataset_N folders
            (e.g. dataset/training).
        test_root: Directory containing the downloaded official test
            masks (e.g. dataset/test). Defaults to a `test` sibling of
            `dataset_root`. Only used to determine which frame names to
            exclude -- mask pixel content from test_root is never read
            here.

    Returns:
        A flat list of (frame_path, mask_path) tuples across all 8
        sequences.

    Raises:
        FileNotFoundError: If a train frame's binary mask is missing,
            or a sequence's official test masks haven't been
            downloaded (needed to know what to exclude).
    """
    if test_root is None:
        test_root = dataset_root.parent / "test"

    pairs: List[FramePair] = []
    for n in TRAIN_SEQUENCES:
        dataset_dir = dataset_root / f"instrument_dataset_{n}"
        excluded = set(test_frame_names(test_root, n))
        frames_dir = dataset_dir / "left_frames"
        masks_dir = dataset_dir / "binary_masks"
        for frame_path in sorted(frames_dir.glob("frame*.png")):
            if frame_path.name in excluded:
                continue
            mask_path = masks_dir / frame_path.name
            if not mask_path.exists():
                raise FileNotFoundError(
                    f"Missing binary mask for {frame_path}; run "
                    "scripts/data_prep/make_binary_masks.py first."
                )
            pairs.append((frame_path, mask_path))
    return pairs


def test_pairs(
    dataset_root: Path, test_root: Optional[Path] = None
) -> List[FramePair]:
    """Official test pairs for instrument_dataset_1..8.

    Uses exactly the frame names present in each sequence's official
    test masks (see test_frame_names()), scored against those masks.
    Frame images are read from `dataset_root` rather than `test_root`,
    since the HF mirror's test/ images are byte-identical to the ones
    already under dataset/training/ -- only test/'s ground truth is
    new.

    Args:
        dataset_root: Directory containing instrument_dataset_N folders
            (e.g. dataset/training).
        test_root: Directory containing the downloaded official test
            masks (e.g. dataset/test). Defaults to a `test` sibling of
            `dataset_root`.

    Returns:
        A flat list of (frame_path, mask_path) tuples across all 8
        sequences.

    Raises:
        FileNotFoundError: If a test frame's image or official mask is
            missing.
    """
    if test_root is None:
        test_root = dataset_root.parent / "test"

    pairs: List[FramePair] = []
    for n in TRAIN_SEQUENCES:
        pairs.extend(_sequence_test_pairs(dataset_root, test_root, n))
    return pairs


def all_sequences_test_pairs(
    dataset_root: Path, test_root: Optional[Path] = None
) -> Dict[int, List[FramePair]]:
    """Official test pairs for all 10 sequences, grouped by sequence.

    Sequences 1..8 use exactly the frame names in their official test
    masks (the same frames test_pairs() returns, just grouped per
    sequence instead of flattened). Sequences 9 and 10 have no training
    portion in this project, so all of their frames are test frames:
    evaluating on them is a stronger generalization check, since the
    model has never seen any frame from those two videos.

    This is independent of test_pairs(): it doesn't call it, so
    requesting only sequences 1..8 elsewhere never requires sequences
    9/10's masks to exist.

    Args:
        dataset_root: Directory containing instrument_dataset_N folders
            (e.g. dataset/training).
        test_root: Directory containing the downloaded official test
            masks (e.g. dataset/test). Defaults to a `test` sibling of
            `dataset_root`.

    Returns:
        Dict mapping sequence number (1-10) to its list of
        (frame_path, mask_path) tuples.

    Raises:
        FileNotFoundError: If a test frame's image or official mask is
            missing.
    """
    if test_root is None:
        test_root = dataset_root.parent / "test"

    return {
        n: _sequence_test_pairs(dataset_root, test_root, n)
        for n in ALL_SEQUENCES
    }


def _sequence_test_pairs(
    dataset_root: Path, test_root: Path, sequence: int
) -> List[FramePair]:
    """Test pairs for one sequence, driven by test_frame_names()."""
    frames_dir = (
        dataset_root / f"instrument_dataset_{sequence}" / "left_frames"
    )
    pairs: List[FramePair] = []
    for name in test_frame_names(test_root, sequence):
        frame_path = frames_dir / name
        if not frame_path.exists():
            raise FileNotFoundError(
                f"Missing frame image {frame_path} for a frame listed "
                f"in instrument_dataset_{sequence}'s official test set"
            )
        pairs.append(
            (frame_path, official_mask_path(test_root, sequence, name))
        )
    return pairs


def train_test_split(
    dataset_root: Path, test_root: Optional[Path] = None
) -> Tuple[List[FramePair], List[FramePair]]:
    """Convenience wrapper combining train_pairs() and test_pairs()."""
    return (
        train_pairs(dataset_root, test_root),
        test_pairs(dataset_root, test_root),
    )


def split_validation(
    pairs: List[FramePair], frames_per_sequence: int
) -> Tuple[List[FramePair], List[FramePair]]:
    """Holds out the last training frames of each sequence for validation.

    Validation frames are the `frames_per_sequence` latest frames of each
    sequence's training portion (e.g. frames 195-224 for 30), so they
    follow the remaining training frames in time the same way the test
    frames (225-299) follow the training portion. This lets settings be
    compared without looking at the test set.

    Args:
        pairs: Training pairs, e.g. from train_pairs().
        frames_per_sequence: How many frames per sequence to hold out.
            0 returns (pairs, []).

    Returns:
        (remaining training pairs, validation pairs), each in the input
        order.
    """
    if frames_per_sequence <= 0:
        return list(pairs), []
    by_sequence: Dict[Path, List[FramePair]] = defaultdict(list)
    for pair in pairs:
        by_sequence[pair[0].parent.parent].append(pair)
    held_out = set()
    for seq_pairs in by_sequence.values():
        latest = sorted(seq_pairs, key=lambda p: p[0].name)
        held_out.update(p[0] for p in latest[-frames_per_sequence:])
    train = [p for p in pairs if p[0] not in held_out]
    val = [p for p in pairs if p[0] in held_out]
    return train, val


def load_image(path: Path, size: Tuple[int, int]) -> np.ndarray:
    """Loads an RGB frame, cropped to the camera view and resized."""
    image = crop_camera_view(Image.open(path).convert("RGB"))
    return np.array(image.resize(size))


def load_mask(path: Path, size: Tuple[int, int]) -> np.ndarray:
    """Loads a mask, cropped to the camera view and resized, as {0, 1}."""
    mask = crop_camera_view(Image.open(path).convert("L"))
    mask = mask.resize(size, Image.NEAREST)
    return (np.array(mask) > 127).astype(np.uint8)


Augment = Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]


class InstrumentSegDataset(Dataset):
    """Binary instrument segmentation dataset over (frame, mask) pairs."""

    # (width, height); divisible by 32 for the ResNet34 encoder's 5
    # downsampling stages, and the 5:4 aspect ratio of the cropped view.
    DEFAULT_SIZE = (320, 256)

    def __init__(
        self,
        pairs: List[FramePair],
        size: Tuple[int, int] = DEFAULT_SIZE,
        cache: bool = False,
        augment: Optional[Augment] = None,
    ):
        """
        Args:
            pairs: List of (frame_path, mask_path) tuples.
            size: (width, height) to resize images/masks to.
            cache: If True, decode and resize every pair once up front and
                keep the small uint8 arrays in memory (about 250 KB per
                frame at the default size). Decoding the 1920x1080 PNGs is
                otherwise a large share of each training epoch.
            augment: Optional callable (image, mask) -> (image, mask) on
                the uint8 arrays, e.g. segmentation.augment.TrainAugment.
        """
        self.pairs = pairs
        self.size = size
        self.augment = augment
        self._cache: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        if cache:
            self._cache = [self._read(i) for i in range(len(pairs))]

    def _read(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Decodes one pair from disk as uint8 (image, mask) arrays."""
        frame_path, mask_path = self.pairs[idx]
        return load_image(frame_path, self.size), load_mask(
            mask_path, self.size
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._cache is not None:
            image, mask = self._cache[idx]
        else:
            image, mask = self._read(idx)
        if self.augment is not None:
            image, mask = self.augment(image, mask)

        image = image.astype(np.float32)
        image = (image / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        image_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()

        mask_tensor = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)

        return image_tensor, mask_tensor
