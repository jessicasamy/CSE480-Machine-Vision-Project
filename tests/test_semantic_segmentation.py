"""Unit tests for ``src.semantic_segmentation`` (ResNet-18 U-Net & alignment helpers)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.semantic_segmentation import (
    UNet,
    UNetResNet18,
    compute_segmentation_metrics_from_confusion,
    resize_binary_mask_nearest,
    trimap_to_class_indices,
    upsample_unet_logits_to_pet_mask,
)


def test_trimap_to_class_indices_valid_and_invalid() -> None:
    trimap = np.array([[1, 2, 3], [3, 1, 2]], dtype=np.uint8)
    out = trimap_to_class_indices(trimap)
    assert out.dtype == np.int64
    assert np.array_equal(out, np.array([[0, 1, 2], [2, 0, 1]], dtype=np.int64))

    with pytest.raises(ValueError):
        trimap_to_class_indices(np.array([[0, 1], [2, 3]], dtype=np.uint8))
    with pytest.raises(ValueError):
        trimap_to_class_indices(np.array([1, 2, 3], dtype=np.uint8))


def test_unet_resnet18_architecture_and_param_count() -> None:
    assert UNet is UNetResNet18
    model = UNetResNet18(pretrained=False)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 12_458_563

    state_keys = set(model.state_dict().keys())
    for required_key in (
        "stem.0.weight",
        "e4.1.conv2.weight",
        "d3.conv.0.weight",
        "d0.conv.3.weight",
        "head.2.weight",
    ):
        assert required_key in state_keys, f"Missing expected key: {required_key}"

    model.eval()
    x = torch.zeros((2, 3, 256, 256), dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 3, 256, 256)


def test_compute_segmentation_metrics_from_confusion() -> None:
    eye = np.eye(3, dtype=np.int64) * 10
    perfect = compute_segmentation_metrics_from_confusion(eye)
    assert perfect["mean_iou"] == pytest.approx(1.0)
    assert perfect["pet_iou"] == pytest.approx(1.0)
    assert perfect["background_iou"] == pytest.approx(1.0)
    assert perfect["border_iou"] == pytest.approx(1.0)
    assert perfect["pixel_accuracy"] == pytest.approx(1.0)

    cm = np.array([[8, 2, 0], [1, 9, 0], [0, 5, 5]], dtype=np.int64)
    metrics = compute_segmentation_metrics_from_confusion(cm)
    assert metrics["pet_iou"] == pytest.approx(8.0 / 11.0)
    assert metrics["background_iou"] == pytest.approx(9.0 / 17.0)
    assert metrics["border_iou"] == pytest.approx(5.0 / 10.0)
    assert metrics["pixel_accuracy"] == pytest.approx(22.0 / 30.0)
    assert metrics["mean_iou"] == pytest.approx(
        (8.0 / 11.0 + 9.0 / 17.0 + 5.0 / 10.0) / 3.0
    )


def test_resize_binary_mask_nearest_and_upsample_logits() -> None:
    src = np.zeros((10, 20), dtype=bool)
    src[2:8, 5:15] = True
    resized = resize_binary_mask_nearest(src, (30, 40))
    assert resized.dtype == bool
    assert resized.shape == (30, 40)
    assert resized.any()
    assert not resized[0, 0]

    logits = torch.full((3, 16, 16), -5.0, dtype=torch.float32)
    logits[0, 4:12, 4:12] = 5.0
    pet_mask = upsample_unet_logits_to_pet_mask(logits, (32, 48))
    assert pet_mask.dtype == bool
    assert pet_mask.shape == (32, 48)
    assert pet_mask[16, 24]
    assert not pet_mask[0, 0]

    pet_mask_4d = upsample_unet_logits_to_pet_mask(logits.unsqueeze(0), (32, 48))
    assert np.array_equal(pet_mask, pet_mask_4d)
