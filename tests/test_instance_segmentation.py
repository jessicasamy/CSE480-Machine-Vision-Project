"""Unit tests for Mask R-CNN instance segmentation helpers."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.instance_segmentation import (
    compute_binary_iou_stats,
    mask_to_tight_bbox,
    merge_instance_masks_to_binary,
    trimap_to_instance_target,
    trimap_to_pet_mask,
)


def test_trimap_to_pet_mask_border_policy() -> None:
    trimap = np.array(
        [
            [2, 3, 2],
            [3, 1, 3],
            [2, 3, 2],
        ],
        dtype=np.uint8,
    )
    strict = trimap_to_pet_mask(trimap, merge_border=False)
    merged = trimap_to_pet_mask(trimap, merge_border=True)

    assert strict.dtype == np.uint8
    assert int(strict.sum()) == 1
    assert strict[1, 1] == 1

    assert merged.dtype == np.uint8
    assert int(merged.sum()) == 5
    assert merged[0, 1] == 1 and merged[1, 1] == 1


def test_mask_to_tight_bbox_and_instance_target() -> None:
    trimap = np.full((10, 12), 2, dtype=np.uint8)
    trimap[2:6, 4:9] = 1
    trimap[1, 3] = 3  # border pixel

    target_strict = trimap_to_instance_target(trimap, image_id=7, merge_border=False)
    assert torch.equal(target_strict["labels"], torch.tensor([1], dtype=torch.int64))
    assert torch.allclose(target_strict["boxes"], torch.tensor([[4.0, 2.0, 9.0, 6.0]]))
    assert torch.allclose(target_strict["area"], torch.tensor([20.0]))
    assert target_strict["masks"].shape == (1, 10, 12)
    assert int(target_strict["masks"].sum().item()) == 20

    target_merged = trimap_to_instance_target(trimap, image_id=7, merge_border=True)
    assert torch.allclose(target_merged["boxes"], torch.tensor([[3.0, 1.0, 9.0, 6.0]]))


def test_merge_instance_masks_and_iou_stats() -> None:
    m1 = torch.zeros((1, 4, 4), dtype=torch.float32)
    m1[0, 0:2, 0:2] = 0.9
    m2 = torch.zeros((1, 4, 4), dtype=torch.float32)
    m2[0, 2:4, 2:4] = 0.8

    pred = {
        "scores": torch.tensor([0.85, 0.30]),
        "labels": torch.tensor([1, 1]),
        "masks": torch.stack([m1, m2], dim=0),
    }
    merged = merge_instance_masks_to_binary(pred, image_shape=(4, 4), score_threshold=0.5)
    assert merged.shape == (4, 4)
    assert int(merged.sum()) == 4
    assert bool(merged[0, 0]) and not bool(merged[3, 3])

    gt = np.zeros((4, 4), dtype=bool)
    gt[0:2, 0:2] = True
    gt[0, 2] = True  # 5 gt pixels, 4 overlap
    tp, fp, fn, iou = compute_binary_iou_stats(merged, gt)
    assert (tp, fp, fn) == (4, 0, 1)
    assert iou == pytest.approx(0.8)
