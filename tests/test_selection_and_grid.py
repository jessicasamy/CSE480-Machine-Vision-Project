"""Unit tests for Steps 9-12: mRMR wrapper, leakage-free K-NN grid search, and confusion pairs."""

from __future__ import annotations

import numpy as np

from src.feature_selection import (
    inspect_mrmr_package,
    run_mrmr_selection_on_train,
    summarize_selected_features,
)
from src.m1_experiments import (
    evaluate_feature_set_knn_grid,
    extract_top_confused_pairs,
)


def test_inspect_mrmr_package_fields() -> None:
    info = inspect_mrmr_package()
    for key in (
        "package",
        "version",
        "signature",
        "default_relevance",
        "default_redundancy",
        "combination_mode",
    ):
        assert key in info
    assert info["version"] != "not_installed"


def test_mrmr_selection_handles_constant_columns_and_recovers_signal() -> None:
    rng = np.random.default_rng(7)
    n_samples = 90
    y = np.repeat(np.array([0, 1, 2], dtype=np.int64), n_samples // 3)
    X = rng.normal(scale=0.5, size=(n_samples, 20)).astype(np.float32)

    # Insert 2 constant columns (must be excluded cleanly)
    X[:, 0] = 5.0
    X[:, 1] = -3.0

    # Insert 3 strongly class-informative signal columns
    X[:, 5] = y.astype(np.float32) * 4.0 + rng.normal(scale=0.1, size=n_samples)
    X[:, 10] = (y == 1).astype(np.float32) * 5.0 + rng.normal(scale=0.1, size=n_samples)
    X[:, 15] = (y == 2).astype(np.float32) * 5.0 + rng.normal(scale=0.1, size=n_samples)

    names = [f"feat_{i}" for i in range(20)]
    res = run_mrmr_selection_on_train(X, y, feature_names=names, k=4)
    assert res["k"] == 4
    assert len(res["selected_indices"]) == 4
    assert 0 not in res["selected_indices"] and 1 not in res["selected_indices"]
    assert res["dropped_constant_columns"] == 2
    assert 5 in res["selected_indices"]

    # Test feature dictionary breakdown
    fake_dict = {
        "columns": [
            {
                "index": i,
                "name": names[i],
                "method": "backbone" if i in (5, 10, 15) else "handcrafted",
                "subfamily": "backbone" if i in (5, 10, 15) else "colour",
            }
            for i in range(20)
        ]
    }
    summary = summarize_selected_features(res["selected_indices"], fake_dict)
    assert sum(summary["method_counts"].values()) == 4
    assert sum(summary["subfamily_counts"].values()) == 4


def test_knn_grid_evaluates_test_strictly_once_on_chosen_setting() -> None:
    rng = np.random.default_rng(42)

    def _make_split(n: int) -> tuple[np.ndarray, np.ndarray]:
        y_s = rng.integers(0, 4, size=n, dtype=np.int64)
        X_s = rng.normal(scale=0.5, size=(n, 6)).astype(np.float32)
        X_s[:, 0] += y_s * 3.0
        return X_s, y_s

    X_tr, y_tr = _make_split(48)
    X_va, y_va = _make_split(24)
    X_te, y_te = _make_split(28)

    res = evaluate_feature_set_knn_grid(
        set_name="synthetic",
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        X_test=X_te,
        y_test=y_te,
        k_grid=(3, 5),
        metrics=("euclidean", "cosine"),
        num_classes=4,
    )
    grid_rows = res["grid_rows"]
    assert len(grid_rows) == 4
    chosen_rows = [r for r in grid_rows if r["is_chosen"]]
    unchosen_rows = [r for r in grid_rows if not r["is_chosen"]]
    assert len(chosen_rows) == 1
    assert np.isfinite(chosen_rows[0]["test_accuracy"])
    assert all(np.isnan(r["test_accuracy"]) for r in unchosen_rows)
    assert res["test_confusion_matrix"].shape == (4, 4)
    assert int(res["test_confusion_matrix"].sum()) == len(y_te)


def test_extract_top_confused_pairs_excludes_diagonal() -> None:
    cm = np.array(
        [
            [50, 7, 1, 0],
            [2, 40, 0, 9],
            [0, 3, 30, 0],
            [0, 1, 0, 20],
        ],
        dtype=np.int64,
    )
    names = ["A", "B", "C", "D"]
    df = extract_top_confused_pairs(cm, names, top_n=2)
    assert len(df) == 2
    assert df.iloc[0]["true_breed"] == "B" and df.iloc[0]["predicted_breed"] == "D"
    assert int(df.iloc[0]["count"]) == 9
    assert df.iloc[1]["true_breed"] == "A" and df.iloc[1]["predicted_breed"] == "B"
    assert int(df.iloc[1]["count"]) == 7
