"""Feature matrix persistence, JSON feature dictionary builder, and store validation (Step 8)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.backbone import get_backbone_feature_names
from src.bovw import get_bovw_feature_names
from src.descriptors import (
    HandcraftedParams,
    get_colour_feature_names,
    get_glcm_feature_names,
    get_lbp_feature_names,
    get_pooled_hog_feature_names,
)
from src.preprocessing import PreprocessingSpec

FEATURE_SET_ORDER: tuple[str, ...] = (
    "colour",
    "lbp",
    "glcm",
    "hog",
    "pooled_hog",
    "handcrafted_all",
    "backbone",
    "bovw",
    "ALL",
)

SPLITS: tuple[str, ...] = ("train", "val", "test")

REQUIRED_COLUMN_FIELDS: tuple[str, ...] = (
    "index",
    "name",
    "method",
    "subfamily",
    "local_index",
    "computation",
    "preprocessing",
    "resolution",
    "dtype",
)


def _format_preproc_string(spec: PreprocessingSpec) -> str:
    return (
        f"resize={spec.size}x{spec.size} ({spec.resize_policy}, INTER_AREA); "
        f"filter={spec.filter_type}; contrast={spec.contrast_type}; "
        f"intensity_norm={spec.intensity_norm}"
    )


def save_feature_matrices(
    features_dir: str | Path,
    matrices_by_set: dict[str, dict[str, np.ndarray]],
    labels_by_split: dict[str, np.ndarray],
) -> dict[str, Path]:
    """Validate and save ``{set}_X_{split}.npy`` (float32) and ``y_{split}.npy`` (int64)."""
    out_dir = Path(features_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    for split in SPLITS:
        y_arr = np.asarray(labels_by_split[split], dtype=np.int64)
        if y_arr.ndim != 1:
            raise ValueError(f"Expected 1D labels for split '{split}', got {y_arr.shape}.")
        y_path = out_dir / f"y_{split}.npy"
        np.save(y_path, y_arr)
        saved[f"y_{split}"] = y_path

    for set_name, split_dict in matrices_by_set.items():
        n_cols_ref: int | None = None
        for split in SPLITS:
            arr = np.asarray(split_dict[split], dtype=np.float32)
            expected_rows = int(labels_by_split[split].shape[0])
            if arr.ndim != 2 or arr.shape[0] != expected_rows:
                raise ValueError(
                    f"Shape mismatch for {set_name}/{split}: got {arr.shape}, expected {expected_rows} rows."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values (NaN/inf) found in {set_name}/{split}.")
            if n_cols_ref is None:
                n_cols_ref = int(arr.shape[1])
            elif arr.shape[1] != n_cols_ref:
                raise ValueError(
                    f"Column count mismatch across splits for '{set_name}': {arr.shape[1]} vs {n_cols_ref}."
                )
            file_path = out_dir / f"{set_name}_X_{split}.npy"
            np.save(file_path, arr)
            saved[f"{set_name}_X_{split}"] = file_path

    return saved


def load_feature_set(
    features_dir: str | Path,
    set_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load ``(X_train, y_train, X_val, y_val, X_test, y_test)`` for a saved feature set."""
    base = Path(features_dir)
    X_tr = np.load(base / f"{set_name}_X_train.npy")
    X_va = np.load(base / f"{set_name}_X_val.npy")
    X_te = np.load(base / f"{set_name}_X_test.npy")
    y_tr = np.load(base / "y_train.npy")
    y_va = np.load(base / "y_val.npy")
    y_te = np.load(base / "y_test.npy")
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def build_feature_dictionary(
    handcrafted_params: HandcraftedParams,
    preproc_spec: PreprocessingSpec,
    backbone_meta: dict[str, Any],
    bovw_vocab_size: int,
    bovw_input_size: int = 224,
    extraction_timings_ms: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Automatically generate the complete schema and per-column metadata dictionary for ``ALL``."""
    hc_preproc = _format_preproc_string(preproc_spec)
    hc_res = f"{preproc_spec.size}x{preproc_spec.size}"
    bb_size = int(backbone_meta.get("input_size", 224))
    bb_res = f"{bb_size}x{bb_size}"
    bb_mean = backbone_meta.get("mean", (0.485, 0.456, 0.406))
    bb_std = backbone_meta.get("std", (0.229, 0.224, 0.225))
    bb_preproc = f"resize={bb_res} (direct, INTER_AREA); ImageNet norm mean={bb_mean} std={bb_std}"
    bovw_res = f"{bovw_input_size}x{bovw_input_size}"
    bovw_preproc = f"resize={bovw_res} (direct, INTER_AREA); greyscale"

    columns: list[dict[str, Any]] = []
    block_slices: dict[str, list[int]] = {}
    cursor = 0

    def _append_block(
        subfamily: str,
        method: str,
        names: list[str],
        computation_desc: str,
        preprocessing: str,
        resolution: str,
    ) -> None:
        nonlocal cursor
        start = cursor
        for local_i, col_name in enumerate(names):
            columns.append(
                {
                    "index": cursor,
                    "name": col_name,
                    "method": method,
                    "subfamily": subfamily,
                    "local_index": local_i,
                    "computation": computation_desc,
                    "preprocessing": preprocessing,
                    "resolution": resolution,
                    "dtype": "float32",
                }
            )
            cursor += 1
        block_slices[subfamily] = [start, cursor]

    # 1. Colour
    colour_names = get_colour_feature_names(
        rgb_bins=handcrafted_params.rgb_bins,
        hue_bins=handcrafted_params.hue_bins,
    )
    _append_block(
        subfamily="colour",
        method="handcrafted",
        names=colour_names,
        computation_desc=(
            f"RGB+HSV moments (mean/std/skew/excess-kurtosis), "
            f"{handcrafted_params.rgb_bins}-bin RGB histograms, "
            f"{handcrafted_params.hue_bins}-bin saturation-gated Hue histogram "
            f"(S>{handcrafted_params.sat_threshold})"
        ),
        preprocessing=hc_preproc,
        resolution=hc_res,
    )

    # 2. Uniform LBP
    lbp_names = get_lbp_feature_names(
        num_neighbours=handcrafted_params.lbp_neighbours,
        grid_shape=handcrafted_params.lbp_grid,
    )
    _append_block(
        subfamily="lbp",
        method="handcrafted",
        names=lbp_names,
        computation_desc=(
            f"Uniform LBP (P={handcrafted_params.lbp_neighbours}, R={handcrafted_params.lbp_radius}) "
            f"normalised histograms: global + {handcrafted_params.lbp_grid[0]}x{handcrafted_params.lbp_grid[1]} grid"
        ),
        preprocessing=f"{hc_preproc}; greyscale",
        resolution=hc_res,
    )

    # 3. GLCM
    glcm_names = get_glcm_feature_names(
        distances=handcrafted_params.glcm_distances,
        angles_deg=handcrafted_params.glcm_angles,
    )
    _append_block(
        subfamily="glcm",
        method="handcrafted",
        names=glcm_names,
        computation_desc=(
            f"Symmetric GLCM (levels={handcrafted_params.glcm_levels}, "
            f"distances={list(handcrafted_params.glcm_distances)}, "
            f"angles={list(handcrafted_params.glcm_angles)}): "
            f"contrast, homogeneity, energy, correlation, entropy"
        ),
        preprocessing=f"{hc_preproc}; greyscale",
        resolution=hc_res,
    )

    # 4. Pooled HOG (used inside handcrafted_all and ALL)
    phog_names = get_pooled_hog_feature_names(
        num_bins=handcrafted_params.hog_bins,
        pool_grid=handcrafted_params.pooled_hog_grid,
    )
    _append_block(
        subfamily="pooled_hog",
        method="handcrafted",
        names=phog_names,
        computation_desc=(
            f"Unsigned HOG (cell={handcrafted_params.hog_cell_size}, bins={handcrafted_params.hog_bins}, "
            f"linear bin voting) pooled on "
            f"{handcrafted_params.pooled_hog_grid[0]}x{handcrafted_params.pooled_hog_grid[1]} grid, L2-normalised"
        ),
        preprocessing=f"{hc_preproc}; greyscale",
        resolution=hc_res,
    )

    # 5. Frozen Transformer Backbone
    bb_name = str(backbone_meta["model_name"])
    bb_dim = int(backbone_meta["embedding_dim"])
    bb_names = get_backbone_feature_names(bb_name, bb_dim)
    _append_block(
        subfamily="backbone",
        method="backbone",
        names=bb_names,
        computation_desc=(
            f"Frozen pretrained {bb_name} (weights={backbone_meta.get('weights_tag', 'unknown')}, "
            f"pooling={backbone_meta.get('pooling', 'pooled')}, num_classes=0)"
        ),
        preprocessing=bb_preproc,
        resolution=bb_res,
    )

    # 6. Bag of Visual Words (SIFT + TRAIN-only k-means)
    bovw_names = get_bovw_feature_names(bovw_vocab_size)
    _append_block(
        subfamily="bovw",
        method="bovw",
        names=bovw_names,
        computation_desc=(
            f"SIFT BoVW L1-normalised word histogram "
            f"(MiniBatchKMeans K={bovw_vocab_size} fitted on TRAIN descriptors only, max 200/image)"
        ),
        preprocessing=bovw_preproc,
        resolution=bovw_res,
    )

    n_cells = preproc_spec.size // handcrafted_params.hog_cell_size
    n_blocks = max(0, n_cells - handcrafted_params.hog_block_cells + 1)
    standalone_hog_dim = (
        n_blocks
        * n_blocks
        * handcrafted_params.hog_block_cells
        * handcrafted_params.hog_block_cells
        * handcrafted_params.hog_bins
    )

    return {
        "schema": {
            "index": {"type": "int", "description": "0-based column index inside the ALL feature matrix."},
            "name": {"type": "str", "description": "Unique human-readable identifier for this feature."},
            "method": {
                "type": "str",
                "description": "High-level extraction method: handcrafted | backbone | bovw.",
            },
            "subfamily": {
                "type": "str",
                "description": "Specific descriptor family: colour | lbp | glcm | pooled_hog | backbone | bovw.",
            },
            "local_index": {"type": "int", "description": "0-based column index inside its subfamily matrix."},
            "computation": {"type": "str", "description": "Mathematical formula/parameters used to compute it."},
            "preprocessing": {"type": "str", "description": "Exact preprocessing pipeline applied before extraction."},
            "resolution": {"type": "str", "description": "Input image resolution (WxH) fed into this extractor."},
            "dtype": {"type": "str", "description": "Stored NumPy floating-point precision (float32)."},
        },
        "combined_composition": {
            "handcrafted_all": ["colour", "lbp", "glcm", "pooled_hog"],
            "ALL": ["handcrafted_all", "backbone", "bovw"],
            "rationale": (
                "pooled_hog is used inside handcrafted_all and ALL instead of unpooled hog so that "
                "thousands of high-dimensional gradient bins do not drown out colour, texture, "
                "transformer, and BoVW signals after z-score standardisation."
            ),
            "block_slices_in_ALL": block_slices,
            "total_dim_ALL": cursor,
        },
        "standalone_hog_info": {
            "dimension": standalone_hog_dim,
            "cell_size": handcrafted_params.hog_cell_size,
            "block_cells": handcrafted_params.hog_block_cells,
            "bins": handcrafted_params.hog_bins,
            "clip_limit": handcrafted_params.hog_clip,
            "normalization": "L2-Hys",
            "preprocessing": f"{hc_preproc}; greyscale",
            "resolution": hc_res,
        },
        "extraction_time_ms_per_image": extraction_timings_ms or {},
        "columns": columns,
    }


def validate_feature_store(features_dir: str | Path) -> dict[str, Any]:
    """Verify matrix shapes, finiteness, label alignment, and JSON dictionary synchronization."""
    base = Path(features_dir)
    dict_path = base / "feature_dictionary.json"
    if not dict_path.is_file():
        raise FileNotFoundError(f"Missing feature dictionary: {dict_path}")

    dictionary = json.loads(dict_path.read_text(encoding="utf-8"))
    columns = dictionary.get("columns", [])
    if not isinstance(columns, list) or len(columns) == 0:
        raise ValueError("feature_dictionary.json 'columns' list is empty or invalid.")

    seen_names: set[str] = set()
    for expected_idx, entry in enumerate(columns):
        if entry.get("index") != expected_idx:
            raise ValueError(
                f"Non-contiguous index in feature dictionary at position {expected_idx}: {entry.get('index')}"
            )
        for field in REQUIRED_COLUMN_FIELDS:
            if field not in entry or entry[field] is None or entry[field] == "":
                raise ValueError(f"Missing or empty schema field '{field}' in column {expected_idx}.")
        col_name = entry["name"]
        if col_name in seen_names:
            raise ValueError(f"Duplicate feature name in dictionary: '{col_name}'.")
        seen_names.add(col_name)

    labels = {split: np.load(base / f"y_{split}.npy") for split in SPLITS}
    shapes_summary: dict[str, dict[str, list[int]]] = {}

    for set_name in FEATURE_SET_ORDER:
        shapes_summary[set_name] = {}
        ref_cols: int | None = None
        for split in SPLITS:
            mat_path = base / f"{set_name}_X_{split}.npy"
            if not mat_path.is_file():
                raise FileNotFoundError(f"Missing feature matrix: {mat_path}")
            arr = np.load(mat_path)
            if arr.ndim != 2 or arr.shape[0] != labels[split].shape[0]:
                raise ValueError(
                    f"Row mismatch in {mat_path}: {arr.shape} vs {labels[split].shape[0]} labels."
                )
            if arr.dtype != np.float32:
                raise ValueError(f"Expected float32 dtype in {mat_path}, got {arr.dtype}.")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values found in {mat_path}.")
            if ref_cols is None:
                ref_cols = int(arr.shape[1])
            elif arr.shape[1] != ref_cols:
                raise ValueError(f"Column mismatch in {set_name}/{split}: {arr.shape[1]} vs {ref_cols}.")
            shapes_summary[set_name][split] = [int(arr.shape[0]), int(arr.shape[1])]

    all_cols = shapes_summary["ALL"]["train"][1]
    if len(columns) != all_cols:
        raise ValueError(
            f"Feature dictionary length ({len(columns)}) != ALL matrix columns ({all_cols})."
        )

    return {
        "n_dictionary_columns": len(columns),
        "n_feature_sets": len(FEATURE_SET_ORDER),
        "shapes": shapes_summary,
    }


def save_and_validate_feature_dictionary(
    features_dir: str | Path,
    dictionary: dict[str, Any],
) -> Path:
    """Persist ``feature_dictionary.json`` as UTF-8 and validate the entire feature store."""
    base = Path(features_dir)
    base.mkdir(parents=True, exist_ok=True)
    dict_path = base / "feature_dictionary.json"
    dict_path.write_text(json.dumps(dictionary, indent=2), encoding="utf-8")
    validate_feature_store(base)
    return dict_path
