"""Unit tests for dataset split verification and square resizing utilities."""

from __future__ import annotations

import numpy as np
import pytest

from src.dataset import resize_square_image, resize_square_mask, verify_split_integrity


def test_verify_split_integrity_accepts_valid_stratified_split() -> None:
    num_classes = 37
    per_class = 20
    y_trainval = np.repeat(np.arange(num_classes, dtype=np.int64), per_class)
    train_list = []
    val_list = []
    for cls_id in range(num_classes):
        start = cls_id * per_class
        train_list.append(np.arange(start, start + 16, dtype=np.int64))
        val_list.append(np.arange(start + 16, start + 20, dtype=np.int64))
    train_idx = np.concatenate(train_list)
    val_idx = np.concatenate(val_list)
    test_idx = np.arange(100, dtype=np.int64)

    summary = verify_split_integrity(
        train_idx, val_idx, test_idx, y_trainval, num_classes=num_classes, expected_val_ratio=0.20
    )
    assert summary["n_train"] == 37 * 16
    assert summary["n_val"] == 37 * 4
    assert summary["n_test"] == 100
    assert summary["max_breed_ratio_deviation"] == 0.0


def test_verify_split_integrity_rejects_overlap_and_missing_class() -> None:
    y_tv = np.repeat(np.arange(3, dtype=np.int64), 10)
    train_idx = np.arange(24, dtype=np.int64)
    val_idx = np.arange(23, 30, dtype=np.int64)  # index 23 overlaps
    test_idx = np.arange(5, dtype=np.int64)

    with pytest.raises(ValueError, match="leakage"):
        verify_split_integrity(train_idx, val_idx, test_idx, y_tv, num_classes=3, expected_val_ratio=0.20)

    # Disjoint partition where class 0 is missing from VAL
    train_missing = np.arange(20, dtype=np.int64)
    val_missing = np.arange(20, 30, dtype=np.int64)
    with pytest.raises(ValueError, match="missing classes"):
        verify_split_integrity(
            train_missing, val_missing, test_idx, y_tv, num_classes=3, expected_val_ratio=0.33
        )


@pytest.mark.parametrize("policy", ["direct", "pad", "center_crop"])
@pytest.mark.parametrize("src_shape", [(90, 150, 3), (150, 90, 3)])
def test_resize_square_image_policies(policy: str, src_shape: tuple[int, int, int]) -> None:
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=src_shape, dtype=np.uint8)
    out = resize_square_image(img, target_size=64, policy=policy)
    assert out.shape == (64, 64, 3)
    assert out.dtype == np.uint8


@pytest.mark.parametrize("policy", ["direct", "pad", "center_crop"])
def test_resize_square_mask_preserves_trimap_labels(policy: str) -> None:
    mask = np.full((90, 150), fill_value=2, dtype=np.uint8)
    mask[20:70, 40:110] = 1
    mask[18:20, 38:112] = 3
    mask[70:72, 38:112] = 3

    out = resize_square_mask(mask, target_size=64, policy=policy)
    assert out.shape == (64, 64)
    assert out.dtype == np.uint8
    assert set(np.unique(out).tolist()).issubset({1, 2, 3})
