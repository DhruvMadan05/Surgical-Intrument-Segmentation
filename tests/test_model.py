"""Tests for segmentation.model (CPU only, no pretrained download)."""

import numpy as np
import torch

from segmentation.crop import CROP_HEIGHT, CROP_WIDTH
from segmentation.dataset import InstrumentSegDataset
from segmentation.model import build_unet, frame_to_tensor, make_predict_fn


def test_frame_to_tensor_shapes(fake_dataset):
    frame = (
        fake_dataset["training"]
        / "instrument_dataset_1"
        / "left_frames"
        / "frame000.png"
    )
    size = InstrumentSegDataset.DEFAULT_SIZE
    full, tensor = frame_to_tensor(frame, size)
    assert full.size == (CROP_WIDTH, CROP_HEIGHT)
    assert tensor.shape == (1, 3, size[1], size[0])


def test_predict_fn_returns_full_resolution_bool_mask(fake_dataset):
    torch.manual_seed(0)
    model = build_unet(pretrained_encoder=False).eval()
    predict = make_predict_fn(
        model, torch.device("cpu"), InstrumentSegDataset.DEFAULT_SIZE
    )
    frame = (
        fake_dataset["training"]
        / "instrument_dataset_1"
        / "left_frames"
        / "frame000.png"
    )
    mask = predict(frame)
    assert mask.shape == (CROP_HEIGHT, CROP_WIDTH)
    assert mask.dtype == np.bool_
