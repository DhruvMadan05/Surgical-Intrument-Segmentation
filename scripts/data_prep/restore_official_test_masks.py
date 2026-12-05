"""Restores official test masks overwritten by the old fix_test_masks.py.

An earlier version of this project replaced the official test masks for
sequences 1 and 2 with self-computed ones, on the belief that the
official masks omitted an instrument. They did not: the "missing"
object is the ultrasound probe, which the challenge labels as background
(see GROUND_TRUTH_CHECKS.md). That script backed each original up to a
sibling *_official_backup/ folder.

This script copies every backed-up mask back into the official folder
and then deletes the backup folder, so dataset/test/ again holds exactly
the official release. A fresh download (download_test_masks.py) never
needs it; it only undoes the old script on an existing checkout. Running
it when no backups exist does nothing.
"""

import argparse
import shutil
from pathlib import Path

from segmentation import paths
from segmentation.dataset import ALL_SEQUENCES, official_mask_dir

BACKUP_SUFFIX = "_official_backup"


def restore_sequence(test_root: Path, sequence: int) -> int:
    """Restores one sequence's official masks from its backup folder.

    Args:
        test_root: Directory containing the downloaded official test
            masks (e.g. dataset/test).
        sequence: Sequence number.

    Returns:
        The number of mask files restored (0 if there is no backup).
    """
    mask_dir = official_mask_dir(test_root, sequence)
    backup_dir = mask_dir.parent / f"{mask_dir.name}{BACKUP_SUFFIX}"
    if not backup_dir.is_dir():
        return 0

    restored = 0
    for backup in sorted(backup_dir.glob("frame*.png")):
        shutil.copy2(backup, mask_dir / backup.name)
        restored += 1
    shutil.rmtree(backup_dir)
    return restored


def main() -> None:
    """Parses CLI arguments and restores every sequence with a backup."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-root", type=Path, default=paths.TEST_ROOT)
    args = parser.parse_args()

    for n in ALL_SEQUENCES:
        restored = restore_sequence(args.test_root, n)
        if restored:
            print(f"instrument_dataset_{n}: restored {restored} masks")
    print("Done. dataset/test/ holds the official masks.")


if __name__ == "__main__":
    main()
