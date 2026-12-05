"""Mask clean-up applied after thresholding the network output.

Two rules aimed at the false positives described in ERROR_ANALYSIS.md
(isolated blobs of glossy tissue predicted as instrument) and the false
alarms on frames with no instrument (GROUND_TRUTH_CHECKS.md):
  - remove_small_components(): drop connected regions below an area.
  - keep_border_connected(): keep only regions that touch the image
    border, since instruments always enter the view from the edge. The
    TUM team used this rule in the EndoVis 2017 challenge.
"""

import numpy as np
from scipy import ndimage

# 8-connectivity, so diagonal neighbours belong to the same region.
_STRUCTURE = np.ones((3, 3), dtype=bool)


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Removes connected foreground regions smaller than `min_area` pixels.

    Args:
        mask: Boolean (height, width) mask.
        min_area: Minimum region size to keep, in pixels.

    Returns:
        A new boolean mask.
    """
    labels, count = ndimage.label(mask, structure=_STRUCTURE)
    if count == 0:
        return mask.copy()
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_area
    keep[0] = False  # background
    return keep[labels]


def keep_border_connected(mask: np.ndarray, margin: int = 1) -> np.ndarray:
    """Keeps only foreground regions that touch the image border.

    Args:
        mask: Boolean (height, width) mask.
        margin: A region counts as touching the border if it has a pixel
            within `margin` pixels of any image edge.

    Returns:
        A new boolean mask.
    """
    labels, count = ndimage.label(mask, structure=_STRUCTURE)
    if count == 0:
        return mask.copy()
    edge = np.zeros_like(mask, dtype=bool)
    edge[:margin, :] = edge[-margin:, :] = True
    edge[:, :margin] = edge[:, -margin:] = True
    touching = np.unique(labels[edge & (labels > 0)])
    keep = np.zeros(count + 1, dtype=bool)
    keep[touching] = True
    return keep[labels]
