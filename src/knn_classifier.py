"""From-scratch NumPy standardiser, vectorised 1-NN / K-NN classifier, and evaluation metrics.

Zero ``scikit-learn`` neighbours or preprocessing functions are imported here.
Distance calculations are fully vectorised via matrix multiplication over query chunks
(never looping over image pairs).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


class FeatureStandardizer:
    """Z-score standardiser fitted strictly on TRAIN statistics."""

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.n_train_samples_: int = 0
        self.n_features_: int = 0

    def fit(self, X_train: np.ndarray) -> "FeatureStandardizer":
        arr = np.asarray(X_train, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D array for fit(), got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite values (NaN/inf) detected in X_train.")

        mu = arr.mean(axis=0)
        sd = arr.std(axis=0)
        safe_sd = np.where(sd < self.eps, 1.0, sd)

        self.mean_ = mu.astype(np.float32)
        self.scale_ = safe_sd.astype(np.float32)
        self.n_train_samples_, self.n_features_ = arr.shape
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("FeatureStandardizer must be fitted on TRAIN data before transform().")
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_:
            raise ValueError(
                f"Expected 2D array with {self.n_features_} features, got shape {arr.shape}."
            )
        return ((arr - self.mean_) / self.scale_).astype(np.float32)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)


def compute_distance_block(
    queries: np.ndarray,
    references: np.ndarray,
    metric: str = "euclidean",
) -> np.ndarray:
    """Compute pairwise distances ``(N_q, N_r)`` using BLAS matrix multiplication."""
    q = np.asarray(queries, dtype=np.float32)
    r = np.asarray(references, dtype=np.float32)

    if metric == "euclidean":
        q_norm_sq = np.sum(q * q, axis=1, keepdims=True)
        r_norm_sq = np.sum(r * r, axis=1, keepdims=True).T
        dist_sq = q_norm_sq - 2.0 * (q @ r.T) + r_norm_sq
        return np.sqrt(np.maximum(dist_sq, np.float32(0.0)))

    if metric == "cosine":
        q_norm = np.maximum(np.linalg.norm(q, axis=1, keepdims=True), np.float32(1e-12))
        r_norm = np.maximum(np.linalg.norm(r, axis=1, keepdims=True), np.float32(1e-12))
        q_unit = q / q_norm
        r_unit = r / r_norm
        sim = np.clip(q_unit @ r_unit.T, np.float32(-1.0), np.float32(1.0))
        return np.float32(1.0) - sim

    raise ValueError(f"Unsupported distance metric '{metric}'. Use 'euclidean' or 'cosine'.")


def rank_nearest_labels(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    max_k: int = 1,
    metric: str = "euclidean",
    batch_size: int = 256,
) -> np.ndarray:
    """Return labels of the ``max_k`` closest training samples ordered nearest-first."""
    n_train = X_train.shape[0]
    if max_k < 1 or max_k > n_train:
        raise ValueError(f"max_k={max_k} must satisfy 1 <= max_k <= n_train ({n_train}).")

    ranked_chunks: list[np.ndarray] = []
    n_queries = X_query.shape[0]

    for start in range(0, n_queries, batch_size):
        stop = min(start + batch_size, n_queries)
        dists = compute_distance_block(X_query[start:stop], X_train, metric=metric)

        if max_k == 1:
            nearest_idx = np.argmin(dists, axis=1, keepdims=True)
            ranked_chunks.append(y_train[nearest_idx])
        else:
            part_idx = np.argpartition(dists, kth=max_k - 1, axis=1)[:, :max_k]
            part_dists = np.take_along_axis(dists, part_idx, axis=1)
            local_order = np.argsort(part_dists, axis=1, kind="mergesort")
            sorted_idx = np.take_along_axis(part_idx, local_order, axis=1)
            ranked_chunks.append(y_train[sorted_idx])

    return np.vstack(ranked_chunks)


def majority_vote_with_nearest_tiebreak(
    ordered_labels: np.ndarray,
    k: int,
    num_classes: int = 37,
) -> np.ndarray:
    """Predict class via majority vote over top-``k`` neighbours; break ties by nearest neighbour."""
    if k == 1:
        return ordered_labels[:, 0].astype(np.int64, copy=True)

    subset = ordered_labels[:, :k]
    preds = np.empty(subset.shape[0], dtype=np.int64)

    for row_idx, row in enumerate(subset):
        counts = np.bincount(row, minlength=num_classes)
        max_votes = counts.max()
        tied_mask = counts[row] == max_votes
        first_tied_pos = int(np.argmax(tied_mask))
        preds[row_idx] = int(row[first_tied_pos])

    return preds


class NearestNeighbourClassifier:
    """Vectorised NumPy 1-NN / K-NN classifier with optional internal TRAIN-only standardisation."""

    def __init__(
        self,
        k: int = 1,
        metric: str = "euclidean",
        num_classes: int = 37,
        batch_size: int = 256,
    ) -> None:
        self.k = int(k)
        self.metric = metric
        self.num_classes = int(num_classes)
        self.batch_size = int(batch_size)
        self._X_train: np.ndarray | None = None
        self._y_train: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "NearestNeighbourClassifier":
        X_arr = np.asarray(X_train, dtype=np.float32)
        y_arr = np.asarray(y_train, dtype=np.int64)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Incompatible shapes for fit: X={X_arr.shape}, y={y_arr.shape}.")
        self._X_train = X_arr
        self._y_train = y_arr
        return self

    def predict(self, X_query: np.ndarray) -> np.ndarray:
        if self._X_train is None or self._y_train is None:
            raise RuntimeError("Classifier must be fitted before calling predict().")
        ordered = rank_nearest_labels(
            self._X_train,
            self._y_train,
            np.asarray(X_query, dtype=np.float32),
            max_k=self.k,
            metric=self.metric,
            batch_size=self.batch_size,
        )
        return majority_vote_with_nearest_tiebreak(ordered, k=self.k, num_classes=self.num_classes)

    def predict_for_k_list(
        self,
        X_query: np.ndarray,
        k_values: Sequence[int],
    ) -> dict[int, np.ndarray]:
        """Compute distances once at ``max(k_values)`` and return predictions for every K."""
        if self._X_train is None or self._y_train is None:
            raise RuntimeError("Classifier must be fitted before calling predict_for_k_list().")
        max_k = int(max(k_values))
        ordered = rank_nearest_labels(
            self._X_train,
            self._y_train,
            np.asarray(X_query, dtype=np.float32),
            max_k=max_k,
            metric=self.metric,
            batch_size=self.batch_size,
        )
        return {
            int(k_val): majority_vote_with_nearest_tiebreak(
                ordered, k=int(k_val), num_classes=self.num_classes
            )
            for k_val in k_values
        }


def accuracy_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute overall classification accuracy using NumPy."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    return float(np.mean(yt == yp))


def confusion_matrix_np(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 37,
) -> np.ndarray:
    """Compute ``(num_classes, num_classes)`` confusion matrix (rows=true, cols=pred)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (yt, yp), 1)
    return matrix


def macro_f1_score_np(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 37,
) -> float:
    """Compute macro-averaged F1 score equally across all ``num_classes`` breeds."""
    cm = confusion_matrix_np(y_true, y_pred, num_classes=num_classes)
    tp = np.diag(cm).astype(np.float64)
    pred_totals = cm.sum(axis=0).astype(np.float64)
    true_totals = cm.sum(axis=1).astype(np.float64)
    precision = np.divide(tp, pred_totals, out=np.zeros_like(tp), where=pred_totals > 0)
    recall = np.divide(tp, true_totals, out=np.zeros_like(tp), where=true_totals > 0)
    denom = precision + recall
    f1_per_class = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(np.mean(f1_per_class))
