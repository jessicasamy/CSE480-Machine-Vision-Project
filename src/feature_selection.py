"""Step 10: mRMR feature selection wrapper, package provenance, and composition analysis."""

from __future__ import annotations

import importlib.metadata as md
import inspect
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd


def inspect_mrmr_package() -> dict[str, Any]:
    """Inspect and record the installed ``mrmr-selection`` version and exact default formula."""
    from mrmr import mrmr_classif

    version = "not_installed"
    for dist_name in ("mrmr-selection", "mrmr_selection"):
        try:
            version = md.version(dist_name)
            break
        except md.PackageNotFoundError:
            continue

    sig = inspect.signature(mrmr_classif)
    params = sig.parameters
    default_relevance = params["relevance"].default if "relevance" in params else "f"
    default_redundancy = params["redundancy"].default if "redundancy" in params else "c"
    default_denominator = params["denominator"].default if "denominator" in params else "mean"

    if default_denominator is None:
        combo_mode = "difference (relevance - mean_redundancy, MID)"
    else:
        combo_mode = f"ratio (relevance / {default_denominator}_redundancy, FCQ)"

    doc_summary = "\n".join((mrmr_classif.__doc__ or "").splitlines()[:25])

    return {
        "package": "mrmr-selection",
        "version": version,
        "function": "mrmr.mrmr_classif",
        "signature": str(sig),
        "default_relevance": str(default_relevance),
        "default_redundancy": str(default_redundancy),
        "default_denominator": str(default_denominator),
        "combination_mode": combo_mode,
        "docstring_excerpt": doc_summary,
    }


def run_mrmr_selection_on_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: Sequence[str],
    k: int,
    min_std: float = 1e-8,
) -> dict[str, Any]:
    """Run ``mrmr_classif`` strictly on TRAIN features and return original-column indices.

    Near-constant columns (``std <= min_std`` computed on ``X_train`` only) are excluded
    before calling mRMR to prevent division-by-zero / NaN correlation warnings.
    """
    from mrmr import mrmr_classif

    X_arr = np.asarray(X_train, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.int64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D X_train, got shape {X_arr.shape}.")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(f"Row mismatch: X_train has {X_arr.shape[0]} rows, y_train has {y_arr.shape[0]}.")
    if X_arr.shape[1] != len(feature_names):
        raise ValueError(
            f"Column mismatch: X_train has {X_arr.shape[1]} cols, feature_names has {len(feature_names)}."
        )
    if k < 1 or k > X_arr.shape[1]:
        raise ValueError(f"k={k} must satisfy 1 <= k <= {X_arr.shape[1]}.")

    col_stds = X_arr.std(axis=0)
    active_cols = np.flatnonzero(col_stds > min_std)
    if active_cols.size < k:
        raise ValueError(
            f"Only {active_cols.size} non-constant columns available in X_train; cannot select k={k}."
        )

    active_names = [feature_names[int(i)] for i in active_cols]
    df_train = pd.DataFrame(X_arr[:, active_cols], columns=active_names)
    y_series = pd.Series(y_arr, name="label")

    t0 = time.perf_counter()
    selected_names = list(mrmr_classif(X=df_train, y=y_series, K=int(k), show_progress=False))
    elapsed_sec = time.perf_counter() - t0

    name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
    selected_indices = [int(name_to_idx[name]) for name in selected_names]

    return {
        "k": int(k),
        "selected_indices": selected_indices,
        "selected_names": selected_names,
        "selection_time_sec": round(float(elapsed_sec), 4),
        "active_candidate_columns": int(active_cols.size),
        "dropped_constant_columns": int(X_arr.shape[1] - active_cols.size),
    }


def summarize_selected_features(
    selected_indices: Sequence[int],
    feature_dictionary: dict[str, Any],
    top_n: int = 15,
) -> dict[str, Any]:
    """Break down mRMR-selected columns by extraction method and descriptor subfamily."""
    columns_meta = feature_dictionary["columns"]
    method_counts: dict[str, int] = {"handcrafted": 0, "backbone": 0, "bovw": 0}
    subfamily_counts: dict[str, int] = {
        "colour": 0,
        "lbp": 0,
        "glcm": 0,
        "pooled_hog": 0,
        "backbone": 0,
        "bovw": 0,
    }
    ordered_entries: list[dict[str, Any]] = []

    for rank, col_idx in enumerate(selected_indices, start=1):
        entry = columns_meta[int(col_idx)]
        m_name = str(entry["method"])
        s_name = str(entry["subfamily"])
        method_counts[m_name] = method_counts.get(m_name, 0) + 1
        subfamily_counts[s_name] = subfamily_counts.get(s_name, 0) + 1
        if rank <= top_n:
            ordered_entries.append(
                {
                    "rank": rank,
                    "index": int(col_idx),
                    "name": str(entry["name"]),
                    "method": m_name,
                    "subfamily": s_name,
                }
            )

    return {
        "method_counts": method_counts,
        "subfamily_counts": subfamily_counts,
        "top_selected_features": ordered_entries,
    }
