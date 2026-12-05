"""U-Net construction, device selection and inference helpers.

Shared by training (scripts/training/train_model.py) and evaluation
(scripts/evaluation/evaluate_model.py) so both build the exact same
architecture and preprocess frames identically.
"""

from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from PIL import Image

from segmentation.crop import crop_camera_view
from segmentation.dataset import IMAGENET_MEAN, IMAGENET_STD


def get_device() -> torch.device:
    """Selects MPS (Apple Silicon GPU) if available, else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_unet(pretrained_encoder: bool) -> torch.nn.Module:
    """Builds the U-Net (ResNet34 encoder) with a single logit output.

    Args:
        pretrained_encoder: If True, initialize the encoder from
            ImageNet weights (used for fresh training). If False, skip
            the download -- appropriate when a checkpoint will
            immediately overwrite every weight anyway.
    """
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet" if pretrained_encoder else None,
        in_channels=3,
        classes=1,
        activation=None,
    )


def load_model(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    """Builds a U-Net, loads trained weights and switches to eval mode."""
    model = build_unet(pretrained_encoder=False)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def frame_to_tensor(
    frame_path: Path, size: Tuple[int, int]
) -> Tuple[Image.Image, torch.Tensor]:
    """Loads a frame and preprocesses it into a network input.

    Crops to the camera view, resizes to `size` and applies ImageNet
    normalization.

    Args:
        frame_path: Path to a 1920x1080 frame PNG.
        size: (width, height) the network input is resized to.

    Returns:
        (cropped full-resolution image, float tensor of shape
        (1, 3, height, width) on the CPU). The full image is returned so
        callers can upsample predictions back to its size.
    """
    full = crop_camera_view(Image.open(frame_path).convert("RGB"))
    resized = np.array(full.resize(size)).astype(np.float32)
    resized = (resized / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float()
    return full, tensor.unsqueeze(0)


UPSAMPLE_MODES = ("bilinear", "nearest")


def predict_probabilities(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    device: torch.device,
    tta: bool = False,
) -> torch.Tensor:
    """Foreground probabilities at network resolution.

    Args:
        model: Trained network in eval mode.
        tensor: Input of shape (1, 3, height, width), see frame_to_tensor().
        device: Device the model lives on.
        tta: If True, also run the horizontally flipped frame and average
            the two probability maps (flip test-time augmentation).

    Returns:
        Probabilities of shape (1, 1, height, width) on `device`.
    """
    with torch.no_grad():
        tensor = tensor.to(device)
        probs = torch.sigmoid(model(tensor))
        if tta:
            flipped = torch.sigmoid(model(torch.flip(tensor, dims=[3])))
            probs = (probs + torch.flip(flipped, dims=[3])) / 2
    return probs


def probabilities_to_mask(
    probs: torch.Tensor,
    full_size: Tuple[int, int],
    threshold: float = 0.5,
    upsample: str = "bilinear",
) -> np.ndarray:
    """Turns low-resolution probabilities into a full-resolution mask.

    Args:
        probs: (1, 1, height, width) probabilities from
            predict_probabilities().
        full_size: (width, height) of the cropped frame, e.g. (1280, 1024).
        threshold: Probability above which a pixel is foreground.
        upsample: "bilinear" interpolates the probabilities up to full
            resolution and then thresholds, giving smooth edges.
            "nearest" thresholds at network resolution and then enlarges
            each pixel into a 4x4 block (the original behaviour, kept for
            comparison).

    Returns:
        Boolean mask of shape (full height, full width).
    """
    if upsample not in UPSAMPLE_MODES:
        raise ValueError(f"upsample must be one of {UPSAMPLE_MODES}")
    width, height = full_size
    if upsample == "bilinear":
        full = F.interpolate(
            probs, size=(height, width), mode="bilinear", align_corners=False
        )
        return (full > threshold).squeeze().cpu().numpy()

    pred = (probs > threshold).float().cpu().squeeze().numpy()
    pred_img = Image.fromarray((pred * 255).astype(np.uint8))
    pred_img = pred_img.resize(full_size, Image.NEAREST)
    return np.array(pred_img) > 127


def make_predict_fn(
    model: torch.nn.Module,
    device: torch.device,
    size: Tuple[int, int],
    threshold: float = 0.5,
    upsample: str = "bilinear",
    tta: bool = False,
    postprocess: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> Callable[[Path], np.ndarray]:
    """Builds a predict_fn(frame_path) -> boolean mask at native resolution.

    The model operates at `size` (e.g. 320x256); the prediction is
    brought back up to the cropped frame's native resolution so it can
    be compared pixel-for-pixel against the full-resolution ground
    truth, the same way the classical baseline's predictions are.

    Args:
        model: Trained network in eval mode.
        device: Device the model lives on.
        size: (width, height) the network input is resized to.
        threshold: Probability above which a pixel is foreground.
        upsample: See probabilities_to_mask().
        tta: See predict_probabilities().
        postprocess: Optional mask -> mask clean-up applied last (see
            segmentation.postprocess).
    """

    def predict(frame_path: Path) -> np.ndarray:
        """Predicts a boolean foreground mask for one frame."""
        full, tensor = frame_to_tensor(frame_path, size)
        probs = predict_probabilities(model, tensor, device, tta=tta)
        mask = probabilities_to_mask(probs, full.size, threshold, upsample)
        return postprocess(mask) if postprocess is not None else mask

    return predict
