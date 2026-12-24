"""Steps 9, 11 & 12: Leakage-free K-NN grid search, confusion analysis, and cost benchmarking."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.cost import timed_median
from src.knn_classifier import (
    FeatureStandardizer,
    NearestNeighbourClassifier,
    accuracy_score_np,
    confusion_matrix_np,
    macro_f1_score_np,
)


def evaluate_feature_set_knn_grid(
    set_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    k_grid: Sequence[int] = (3, 5, 9, 15),
    metrics: Sequence[str] = ("euclidean", "cosine"),
    num_classes: int = 37,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Run TRAIN-standardised 1-NN and K-NN grid search on VAL, then evaluate TEST strictly once.

    - ``1-NN`` always uses Euclidean distance (no tunable hyperparameters).
    - Grid search selects ``(best_k, best_metric)`` strictly on ``VAL`` accuracy
      (tie-break: higher ``VAL`` macro-F1 -> smaller ``K`` -> ``euclidean``).
    - ``TEST`` metrics are populated **only** for the single chosen grid row (NaN for others).
    """
    scaler = FeatureStandardizer().fit(X_train)
    X_tr_s = scaler.transform(X_train)
    X_va_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_test)

    unique_k = sorted({int(k) for k in k_grid})
    eval_k_all = sorted({1, *unique_k})

    grid_rows: list[dict[str, Any]] = []
    k_curve_rows: list[dict[str, Any]] = []
    val_1nn_acc = float("nan")
    val_1nn_f1 = float("nan")

    for metric in metrics:
        clf_val = NearestNeighbourClassifier(
            k=max(eval_k_all),
            metric=metric,
            num_classes=num_classes,
            batch_size=batch_size,
        ).fit(X_tr_s, y_train)
        preds_by_k = clf_val.predict_for_k_list(X_va_s, eval_k_all)

        for k_val in eval_k_all:
            acc = accuracy_score_np(y_val, preds_by_k[k_val])
            f1 = macro_f1_score_np(y_val, preds_by_k[k_val], num_classes=num_classes)
            k_curve_rows.append(
                {
                    "feature_set": set_name,
                    "metric": metric,
                    "k": int(k_val),
                    "val_accuracy": round(acc, 5),
                    "val_accuracy_pct": round(acc * 100.0, 2),
                    "val_macro_f1": round(f1, 5),
                }
            )
            if k_val == 1 and metric == "euclidean":
                val_1nn_acc = acc
                val_1nn_f1 = f1
            if k_val in unique_k:
                grid_rows.append(
                    {
                        "feature_set": set_name,
                        "feature_count": int(X_train.shape[1]),
                        "metric": metric,
                        "k": int(k_val),
                        "val_accuracy": round(acc, 5),
                        "val_accuracy_pct": round(acc * 100.0, 2),
                        "val_macro_f1": round(f1, 5),
                        "is_chosen": False,
                        "test_accuracy": float("nan"),
                        "test_accuracy_pct": float("nan"),
                        "test_macro_f1": float("nan"),
                    }
                )

    # Fallback if euclidean wasn't in `metrics`
    if np.isnan(val_1nn_acc):
        p1 = NearestNeighbourClassifier(
            k=1, metric="euclidean", num_classes=num_classes, batch_size=batch_size
        ).fit(X_tr_s, y_train).predict(X_va_s)
        val_1nn_acc = accuracy_score_np(y_val, p1)
        val_1nn_f1 = macro_f1_score_np(y_val, p1, num_classes=num_classes)

    # Select winner strictly on VAL
    best_idx = max(
        range(len(grid_rows)),
        key=lambda i: (
            grid_rows[i]["val_accuracy"],
            grid_rows[i]["val_macro_f1"],
            -grid_rows[i]["k"],
            1 if grid_rows[i]["metric"] == "euclidean" else 0,
        ),
    )
    best_row = grid_rows[best_idx]
    best_row["is_chosen"] = True
    best_k = int(best_row["k"])
    best_metric = str(best_row["metric"])

    # Evaluate TEST strictly ONCE for 1-NN Euclidean
    test_1nn_preds = NearestNeighbourClassifier(
        k=1, metric="euclidean", num_classes=num_classes, batch_size=batch_size
    ).fit(X_tr_s, y_train).predict(X_te_s)
    test_1nn_acc = accuracy_score_np(y_test, test_1nn_preds)
    test_1nn_f1 = macro_f1_score_np(y_test, test_1nn_preds, num_classes=num_classes)

    # Evaluate TEST strictly ONCE for the VAL-chosen (best_k, best_metric)
    test_knn_preds = NearestNeighbourClassifier(
        k=best_k, metric=best_metric, num_classes=num_classes, batch_size=batch_size
    ).fit(X_tr_s, y_train).predict(X_te_s)
    test_knn_acc = accuracy_score_np(y_test, test_knn_preds)
    test_knn_f1 = macro_f1_score_np(y_test, test_knn_preds, num_classes=num_classes)
    test_cm = confusion_matrix_np(y_test, test_knn_preds, num_classes=num_classes)

    best_row["test_accuracy"] = round(test_knn_acc, 5)
    best_row["test_accuracy_pct"] = round(test_knn_acc * 100.0, 2)
    best_row["test_macro_f1"] = round(test_knn_f1, 5)

    summary_row = {
        "feature_set": set_name,
        "feature_count": int(X_train.shape[1]),
        "val_1nn_acc_pct": round(val_1nn_acc * 100.0, 2),
        "val_1nn_macro_f1": round(val_1nn_f1, 5),
        "test_1nn_acc_pct": round(test_1nn_acc * 100.0, 2),
        "test_1nn_macro_f1": round(test_1nn_f1, 5),
        "chosen_k": best_k,
        "chosen_metric": best_metric,
        "val_knn_acc_pct": round(float(best_row["val_accuracy_pct"]), 2),
        "val_knn_macro_f1": round(float(best_row["val_macro_f1"]), 5),
        "test_knn_acc_pct": round(test_knn_acc * 100.0, 2),
        "test_knn_macro_f1": round(test_knn_f1, 5),
    }

    return {
        "summary_row": summary_row,
        "grid_rows": grid_rows,
        "k_curve_rows": k_curve_rows,
        "chosen_k": best_k,
        "chosen_metric": best_metric,
        "test_confusion_matrix": test_cm,
    }


def extract_top_confused_pairs(
    cm: np.ndarray,
    class_names: Sequence[str],
    top_n: int = 10,
) -> pd.DataFrame:
    """Return the ``top_n`` most frequent off-diagonal misclassifications from a confusion matrix."""
    off_diag = cm.copy().astype(np.int64)
    np.fill_diagonal(off_diag, 0)
    true_totals = cm.sum(axis=1).astype(np.int64)

    flat_indices = np.argsort(off_diag.ravel())[::-1][:top_n]
    n_cls = cm.shape[1]
    rows: list[dict[str, Any]] = []

    for flat_idx in flat_indices:
        t_cls, p_cls = divmod(int(flat_idx), n_cls)
        count = int(off_diag[t_cls, p_cls])
        if count == 0:
            break
        t_total = int(true_totals[t_cls])
        rows.append(
            {
                "true_breed": str(class_names[t_cls]),
                "predicted_breed": str(class_names[p_cls]),
                "count": count,
                "true_class_total": t_total,
                "error_rate_pct": round(100.0 * count / max(t_total, 1), 2),
            }
        )

    return pd.DataFrame(rows)


def benchmark_knn_prediction_costs(
    X_train_std: np.ndarray,
    y_train: np.ndarray,
    X_test_std: np.ndarray,
    k_values: Sequence[int] = (1, 3, 5, 9, 15),
    metric: str = "euclidean",
    repeats: int = 3,
    num_classes: int = 37,
    batch_size: int = 256,
) -> dict[int, float]:
    """Measure median per-test-image prediction latency (ms/image) across K values."""
    n_test = max(int(X_test_std.shape[0]), 1)
    timings_ms: dict[int, float] = {}

    for k_val in k_values:
        clf = NearestNeighbourClassifier(
            k=int(k_val),
            metric=metric,
            num_classes=num_classes,
            batch_size=batch_size,
        ).fit(X_train_std, y_train)
        _, median_sec = timed_median(clf.predict, X_test_std, repeats=repeats)
        timings_ms[int(k_val)] = round((median_sec * 1000.0) / n_test, 5)

    return timings_ms
