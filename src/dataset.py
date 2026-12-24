"""Dataset loading, frozen stratified splits, resizing, and multi-resolution caching.

Index semantics across both milestones:
- ``train_idx`` and ``val_idx`` index into the official ``OxfordIIITPet(split="trainval")`` set.
- ``test_idx`` indexes into the official ``OxfordIIITPet(split="test")`` set.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TRIMAP_LABELS: dict[int, str] = {
    1: "pet",
    2: "background",
    3: "border",
}

VALID_RESIZE_POLICIES: tuple[str, ...] = ("direct", "pad", "center_crop")
VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")


@dataclass(frozen=True)
class SplitIndices:
    """Container for frozen train/validation/test index arrays and metadata."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    class_names: list[str]
    seed: int
    val_ratio: float


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for integrity verification of saved split files."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_oxford_pet_datasets(
    raw_dir: str | Path,
    download: bool = True,
    include_masks: bool = True,
) -> tuple[Any, Any]:
    """Load official ``trainval`` and ``test`` splits from torchvision."""
    from torchvision.datasets import OxfordIIITPet

    root = Path(raw_dir)
    root.mkdir(parents=True, exist_ok=True)
    targets = ("category", "segmentation") if include_masks else ("category",)

    trainval_ds = OxfordIIITPet(
        root=str(root),
        split="trainval",
        target_types=targets,
        download=download,
    )
    test_ds = OxfordIIITPet(
        root=str(root),
        split="test",
        target_types=targets,
        download=download,
    )
    return trainval_ds, test_ds


def extract_breed_labels_and_names(pet_ds: Any) -> tuple[np.ndarray, list[str]]:
    """Return integer breed labels (0..36) and ordered class names safely."""
    class_names = list(getattr(pet_ds, "classes", []))
    raw_labels = getattr(pet_ds, "_labels", None)

    if raw_labels is not None:
        labels = np.asarray(raw_labels, dtype=np.int64)
    else:
        collected: list[int] = []
        for idx in range(len(pet_ds)):
            _, target = pet_ds[idx]
            label = target[0] if isinstance(target, (tuple, list)) else target
            collected.append(int(label))
        labels = np.asarray(collected, dtype=np.int64)

    if not class_names:
        num_cls = int(labels.max()) + 1 if labels.size else 0
        class_names = [f"class_{i}" for i in range(num_cls)]

    return labels, class_names


def verify_split_integrity(
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    y_trainval: np.ndarray,
    num_classes: int = 37,
    expected_val_ratio: float = 0.20,
    ratio_tolerance: float = 0.03,
) -> dict[str, Any]:
    """Assert zero leakage, complete coverage, and stratified breed balance."""
    if train_idx.ndim != 1 or val_idx.ndim != 1 or test_idx.ndim != 1:
        raise ValueError("Split index arrays must all be 1-dimensional.")
    if not (
        np.issubdtype(train_idx.dtype, np.integer)
        and np.issubdtype(val_idx.dtype, np.integer)
        and np.issubdtype(test_idx.dtype, np.integer)
    ):
        raise ValueError("Split index arrays must use integer dtypes.")

    if np.unique(train_idx).size != train_idx.size:
        raise ValueError("Duplicate indices detected inside train_idx.")
    if np.unique(val_idx).size != val_idx.size:
        raise ValueError("Duplicate indices detected inside val_idx.")
    if np.unique(test_idx).size != test_idx.size:
        raise ValueError("Duplicate indices detected inside test_idx.")

    overlap = np.intersect1d(train_idx, val_idx)
    if overlap.size != 0:
        raise ValueError(f"Data leakage detected: {overlap.size} indices appear in both TRAIN and VAL.")

    combined = np.sort(np.concatenate([train_idx, val_idx]))
    expected_all = np.arange(len(y_trainval), dtype=np.int64)
    if combined.size != expected_all.size or not np.array_equal(combined, expected_all):
        raise ValueError("TRAIN and VAL indices do not form an exact partition of trainval.")

    train_labels = y_trainval[train_idx]
    val_labels = y_trainval[val_idx]

    train_counts = np.bincount(train_labels, minlength=num_classes)
    val_counts = np.bincount(val_labels, minlength=num_classes)

    if np.any(train_counts == 0):
        missing = np.flatnonzero(train_counts == 0).tolist()
        raise ValueError(f"TRAIN split is missing classes: {missing}")
    if np.any(val_counts == 0):
        missing = np.flatnonzero(val_counts == 0).tolist()
        raise ValueError(f"VAL split is missing classes: {missing}")

    totals = train_counts + val_counts
    val_shares = val_counts / np.maximum(totals, 1)
    max_dev = float(np.max(np.abs(val_shares - expected_val_ratio)))
    if max_dev > ratio_tolerance:
        raise ValueError(
            f"Stratification deviation {max_dev:.4f} exceeds tolerance {ratio_tolerance:.4f}."
        )

    return {
        "n_train": int(train_idx.size),
        "n_val": int(val_idx.size),
        "n_test": int(test_idx.size),
        "n_total": int(train_idx.size + val_idx.size + test_idx.size),
        "num_classes": int(num_classes),
        "max_breed_ratio_deviation": round(max_dev, 5),
    }


def create_or_load_splits(
    raw_dir: str | Path,
    splits_dir: str | Path,
    val_ratio: float = 0.20,
    seed: int = 42,
    overwrite: bool = False,
) -> SplitIndices:
    """Create frozen stratified TRAIN/VAL/TEST index files once, or load and verify them."""
    out_dir = Path(splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = out_dir / "train_idx.npy"
    val_path = out_dir / "val_idx.npy"
    test_path = out_dir / "test_idx.npy"
    manifest_path = out_dir / "split_manifest.json"

    all_exist = all(p.is_file() for p in (train_path, val_path, test_path, manifest_path))

    if all_exist and not overwrite:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, path in (
            ("train_idx.npy", train_path),
            ("val_idx.npy", val_path),
            ("test_idx.npy", test_path),
        ):
            expected_hash = manifest.get("sha256", {}).get(key)
            if expected_hash and _sha256_file(path) != expected_hash:
                raise RuntimeError(
                    f"Checksum mismatch for {path}. Split file may have been modified accidentally."
                )

        train_idx = np.load(train_path).astype(np.int64)
        val_idx = np.load(val_path).astype(np.int64)
        test_idx = np.load(test_path).astype(np.int64)

        return SplitIndices(
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            class_names=list(manifest["class_names"]),
            seed=int(manifest["seed"]),
            val_ratio=float(manifest["val_ratio"]),
        )

    trainval_ds, test_ds = load_oxford_pet_datasets(raw_dir=raw_dir, download=True, include_masks=True)
    y_trainval, class_names = extract_breed_labels_and_names(trainval_ds)
    n_classes = len(class_names)

    all_trainval_idx = np.arange(len(trainval_ds), dtype=np.int64)
    train_idx, val_idx = train_test_split(
        all_trainval_idx,
        test_size=val_ratio,
        stratify=y_trainval,
        random_state=seed,
    )
    train_idx = np.sort(train_idx.astype(np.int64))
    val_idx = np.sort(val_idx.astype(np.int64))
    test_idx = np.arange(len(test_ds), dtype=np.int64)

    summary = verify_split_integrity(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        y_trainval=y_trainval,
        num_classes=n_classes,
        expected_val_ratio=val_ratio,
    )

    np.save(train_path, train_idx)
    np.save(val_path, val_idx)
    np.save(test_path, test_idx)

    manifest = {
        "dataset": "OxfordIIITPet",
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "stratified_by": "breed_label",
        "index_semantics": {
            "train_idx.npy": "positions inside official trainval split",
            "val_idx.npy": "positions inside official trainval split",
            "test_idx.npy": "positions inside official test split",
        },
        "trimap_values": TRIMAP_LABELS,
        "summary": summary,
        "class_names": class_names,
        "sha256": {
            "train_idx.npy": _sha256_file(train_path),
            "val_idx.npy": _sha256_file(val_path),
            "test_idx.npy": _sha256_file(test_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return SplitIndices(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        class_names=class_names,
        seed=int(seed),
        val_ratio=float(val_ratio),
    )


def build_breed_distribution_df(
    y_trainval: np.ndarray,
    y_test: np.ndarray,
    class_names: Sequence[str],
    splits: SplitIndices,
) -> pd.DataFrame:
    """Create a per-breed split count table for reporting and stratification checks."""
    num_classes = len(class_names)
    tr_counts = np.bincount(y_trainval[splits.train_idx], minlength=num_classes)
    va_counts = np.bincount(y_trainval[splits.val_idx], minlength=num_classes)
    te_counts = np.bincount(y_test[splits.test_idx], minlength=num_classes)
    totals = tr_counts + va_counts + te_counts
    val_share = va_counts / np.maximum(tr_counts + va_counts, 1)

    return pd.DataFrame(
        {
            "class_id": np.arange(num_classes, dtype=int),
            "breed_name": list(class_names),
            "train_count": tr_counts.astype(int),
            "val_count": va_counts.astype(int),
            "test_count": te_counts.astype(int),
            "total_count": totals.astype(int),
            "val_share": np.round(val_share, 4),
        }
    )


def read_rgb_image(pet_ds: Any, index: int) -> np.ndarray:
    """Read a single dataset sample and return a contiguous ``uint8`` RGB array ``(H, W, 3)``."""
    pil_image, _ = pet_ds[int(index)]
    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(rgb)


def read_trimap_mask(pet_ds: Any, index: int) -> np.ndarray:
    """Read the raw trimap mask ``(H, W)`` and validate that values lie in ``{1, 2, 3}``."""
    _, targets = pet_ds[int(index)]
    if not isinstance(targets, (tuple, list)) or len(targets) < 2:
        raise ValueError("Dataset must be loaded with include_masks=True to read trimap masks.")
    mask = np.asarray(targets[1], dtype=np.uint8)
    unique_vals = set(np.unique(mask).tolist())
    valid_vals = set(TRIMAP_LABELS.keys())
    if not unique_vals.issubset(valid_vals):
        raise ValueError(f"Unexpected trimap values at index {index}: {sorted(unique_vals)}")
    return np.ascontiguousarray(mask)


def _select_image_interpolation(src_h: int, src_w: int, dst_h: int, dst_w: int) -> int:
    """Use INTER_AREA when shrinking to prevent aliasing, INTER_LINEAR when enlarging."""
    return cv2.INTER_AREA if (dst_h * dst_w) < (src_h * src_w) else cv2.INTER_LINEAR


def resize_square_image(
    rgb_u8: np.ndarray,
    target_size: int,
    policy: str = "direct",
    pad_mode: str = "reflect",
    pad_value: int = 0,
) -> np.ndarray:
    """Resize an RGB ``uint8`` image to ``(target_size, target_size, 3)``.

    Supported policies:
    - ``"direct"`` (project default): scales width and height directly to ``target_size``.
    - ``"pad"``: preserves aspect ratio by scaling the longest side, then pads evenly.
    - ``"center_crop"``: preserves aspect ratio by scaling the shortest side, then center-crops.
    """
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected RGB image of shape (H, W, 3), got {rgb_u8.shape}.")
    if target_size <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}.")
    if policy not in VALID_RESIZE_POLICIES:
        raise ValueError(f"Unknown resize policy '{policy}'. Choose from {VALID_RESIZE_POLICIES}.")

    src_h, src_w = rgb_u8.shape[:2]

    if policy == "direct":
        interp = _select_image_interpolation(src_h, src_w, target_size, target_size)
        return cv2.resize(rgb_u8, (target_size, target_size), interpolation=interp)

    if policy == "pad":
        scale = target_size / max(src_h, src_w)
        new_h = max(1, int(round(src_h * scale)))
        new_w = max(1, int(round(src_w * scale)))
        interp = _select_image_interpolation(src_h, src_w, new_h, new_w)
        resized = cv2.resize(rgb_u8, (new_w, new_h), interpolation=interp)

        pad_y = target_size - new_h
        pad_x = target_size - new_w
        pad_top = pad_y // 2
        pad_bottom = pad_y - pad_top
        pad_left = pad_x // 2
        pad_right = pad_x - pad_left

        if pad_mode == "constant":
            return np.pad(
                resized,
                ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="constant",
                constant_values=pad_value,
            )
        return np.pad(
            resized,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode=pad_mode,
        )

    # policy == "center_crop"
    scale = target_size / min(src_h, src_w)
    new_h = max(target_size, int(round(src_h * scale)))
    new_w = max(target_size, int(round(src_w * scale)))
    interp = _select_image_interpolation(src_h, src_w, new_h, new_w)
    resized = cv2.resize(rgb_u8, (new_w, new_h), interpolation=interp)
    start_y = (new_h - target_size) // 2
    start_x = (new_w - target_size) // 2
    return np.ascontiguousarray(resized[start_y : start_y + target_size, start_x : start_x + target_size])


def resize_square_mask(
    mask_u8: np.ndarray,
    target_size: int,
    policy: str = "direct",
    pad_value: int = 2,
) -> np.ndarray:
    """Resize a discrete trimap mask ``(H, W)`` strictly using nearest-neighbour interpolation."""
    if mask_u8.ndim != 2:
        raise ValueError(f"Expected 2D mask of shape (H, W), got {mask_u8.shape}.")
    if target_size <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}.")
    if policy not in VALID_RESIZE_POLICIES:
        raise ValueError(f"Unknown resize policy '{policy}'. Choose from {VALID_RESIZE_POLICIES}.")

    src_h, src_w = mask_u8.shape

    if policy == "direct":
        return cv2.resize(mask_u8, (target_size, target_size), interpolation=cv2.INTER_NEAREST)

    if policy == "pad":
        scale = target_size / max(src_h, src_w)
        new_h = max(1, int(round(src_h * scale)))
        new_w = max(1, int(round(src_w * scale)))
        resized = cv2.resize(mask_u8, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        pad_y = target_size - new_h
        pad_x = target_size - new_w
        pad_top = pad_y // 2
        pad_bottom = pad_y - pad_top
        pad_left = pad_x // 2
        pad_right = pad_x - pad_left
        return np.pad(
            resized,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=pad_value,
        )

    # policy == "center_crop"
    scale = target_size / min(src_h, src_w)
    new_h = max(target_size, int(round(src_h * scale)))
    new_w = max(target_size, int(round(src_w * scale)))
    resized = cv2.resize(mask_u8, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    start_y = (new_h - target_size) // 2
    start_x = (new_w - target_size) // 2
    return np.ascontiguousarray(resized[start_y : start_y + target_size, start_x : start_x + target_size])


def _cache_matches_shape(path: Path, expected_shape: tuple[int, ...], expected_dtype: np.dtype) -> bool:
    if not path.is_file():
        return False
    arr = np.load(path, mmap_mode="r")
    return arr.shape == expected_shape and arr.dtype == expected_dtype


def build_multires_caches(
    raw_dir: str | Path,
    splits_dir: str | Path,
    cache_dir: str | Path,
    sizes: Sequence[int] = (64, 96, 128, 224),
    policy: str = "direct",
    overwrite: bool = False,
) -> dict[str, Path]:
    """Pre-resize and cache RGB arrays and labels for each split and resolution.

    Only reads raw images once so preprocessing ablations and feature extraction run in seconds.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    splits = create_or_load_splits(raw_dir=raw_dir, splits_dir=splits_dir)
    trainval_ds, test_ds = load_oxford_pet_datasets(raw_dir=raw_dir, download=True, include_masks=False)

    y_trainval, _ = extract_breed_labels_and_names(trainval_ds)
    y_test_all, _ = extract_breed_labels_and_names(test_ds)

    split_specs: list[tuple[str, Any, np.ndarray, np.ndarray]] = [
        ("train", trainval_ds, splits.train_idx, y_trainval[splits.train_idx]),
        ("val", trainval_ds, splits.val_idx, y_trainval[splits.val_idx]),
        ("test", test_ds, splits.test_idx, y_test_all[splits.test_idx]),
    ]

    saved: dict[str, Path] = {}
    unique_sizes = sorted({int(s) for s in sizes})

    for split_name, ds_obj, indices, labels in split_specs:
        y_path = cache_path / f"y_{split_name}.npy"
        if overwrite or not _cache_matches_shape(y_path, (len(indices),), np.dtype(np.int64)):
            np.save(y_path, labels.astype(np.int64))
        saved[f"y_{split_name}"] = y_path

        needed_sizes = [
            s
            for s in unique_sizes
            if overwrite
            or not _cache_matches_shape(
                cache_path / f"X_{split_name}_{s}.npy",
                (len(indices), s, s, 3),
                np.dtype(np.uint8),
            )
        ]

        if not needed_sizes:
            for s in unique_sizes:
                saved[f"X_{split_name}_{s}"] = cache_path / f"X_{split_name}_{s}.npy"
            continue

        buffers = {
            s: np.empty((len(indices), s, s, 3), dtype=np.uint8)
            for s in needed_sizes
        }

        for row_idx, raw_idx in enumerate(indices):
            rgb = read_rgb_image(ds_obj, int(raw_idx))
            for s in needed_sizes:
                buffers[s][row_idx] = resize_square_image(rgb, target_size=s, policy=policy)

        for s in needed_sizes:
            out_file = cache_path / f"X_{split_name}_{s}.npy"
            np.save(out_file, buffers[s])

        for s in unique_sizes:
            saved[f"X_{split_name}_{s}"] = cache_path / f"X_{split_name}_{s}.npy"

    meta = {
        "resize_policy": policy,
        "sizes": unique_sizes,
        "shrink_interpolation": "cv2.INTER_AREA",
        "enlarge_interpolation": "cv2.INTER_LINEAR",
        "split_sizes": {
            "train": int(len(splits.train_idx)),
            "val": int(len(splits.val_idx)),
            "test": int(len(splits.test_idx)),
        },
    }
    (cache_path / "cache_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return saved


def load_cached_split(
    cache_dir: str | Path,
    split_name: str,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached ``(images_u8, labels_i64)`` for one split (``train``, ``val``, or ``test``)."""
    if split_name not in VALID_SPLITS:
        raise ValueError(f"Unknown split '{split_name}'. Expected one of {VALID_SPLITS}.")
    cache_path = Path(cache_dir)
    img_path = cache_path / f"X_{split_name}_{int(size)}.npy"
    lbl_path = cache_path / f"y_{split_name}.npy"
    if not img_path.is_file() or not lbl_path.is_file():
        raise FileNotFoundError(
            f"Missing cached split files ({img_path} or {lbl_path}). Run build_multires_caches() first."
        )
    return np.load(img_path), np.load(lbl_path)
