"""Training-time data augmentation applied jointly to a frame and its mask.

The error analysis (ERROR_ANALYSIS.md) found that the worst failures
coincide with appearances the model rarely saw in training, mainly a
large, near-white instrument body under strong lighting. Brightness,
contrast and colour jitter widen the range of appearances seen; flips and
small affine changes (rotation, scale, shift) vary pose and position.

Geometric transforms move the image and the mask together (the mask is
resampled with nearest neighbour, so it stays binary); photometric
transforms touch the image only.
"""

from typing import Tuple

import numpy as np
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2


class TrainAugment:
    """Random flip + affine (image and mask) and colour jitter (image).

    Operates on the uint8 arrays produced by segmentation.dataset's
    load_image() / load_mask(), before normalization.
    """

    def __init__(
        self,
        degrees: float = 15.0,
        translate: Tuple[float, float] = (0.05, 0.05),
        scale: Tuple[float, float] = (0.85, 1.15),
        brightness: float = 0.3,
        contrast: float = 0.3,
        saturation: float = 0.3,
        hue: float = 0.03,
    ):
        """
        Args:
            degrees: Maximum rotation either way, in degrees.
            translate: Maximum shift as a fraction of (width, height).
            scale: Range of the random zoom factor.
            brightness, contrast, saturation, hue: ColorJitter strengths.
        """
        self.geometric = v2.Compose(
            [
                v2.RandomHorizontalFlip(),
                v2.RandomAffine(
                    degrees=degrees, translate=translate, scale=scale
                ),
            ]
        )
        self.photometric = v2.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue,
        )

    def __call__(
        self, image: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Augments one example.

        Args:
            image: uint8 RGB array of shape (height, width, 3).
            mask: uint8 {0, 1} array of shape (height, width).

        Returns:
            The augmented (image, mask), same shapes and dtypes.
        """
        img = tv_tensors.Image(torch.from_numpy(image).permute(2, 0, 1))
        msk = tv_tensors.Mask(torch.from_numpy(mask).unsqueeze(0))
        img, msk = self.geometric(img, msk)
        img = self.photometric(img)
        return (
            img.permute(1, 2, 0).contiguous().numpy(),
            msk.squeeze(0).numpy(),
        )
