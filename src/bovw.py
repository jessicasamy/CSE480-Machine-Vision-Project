"""Method 3: Bag of Visual Words using OpenCV SIFT descriptors and TRAIN-only k-means."""

from __future__ import annotations

import time
from typing import Any, Sequence

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from src.knn_classifier import (
    FeatureStandardizer,
    NearestNeighbourClassifier,
    accuracy_score_np,
    compute_distance_block,
    macro_f1_score_np,
)
from src.preprocessing import rgb_to_gray_u8


def extract_sift_descriptors_dataset(
    images_u8: np.ndarray,
    n_features: int = 0,
    contrast_threshold: float = 0.03,
    edge_threshold: float = 10.0,
) -> tuple[list[np.ndarray], dict[str, float]]:
    """Compute per-image 128-dim SIFT descriptors and collect keypoint summary statistics."""
    sift = cv2.SIFT_create(
        nfeatures=n_features,
        contrastThreshold=contrast_threshold,
        edgeThreshold=edge_threshold,
    )

    descriptors_list: list[np.ndarray] = []
    kp_counts = np.empty(len(images_u8), dtype=np.int64)

    t0 = time.perf_counter()
    for idx, rgb in enumerate(images_u8):
        gray = rgb_to_gray_u8(rgb)
        _, desc = sift.detectAndCompute(gray, None)
        if desc is None or len(desc) == 0:
            descriptors_list.append(np.zeros((0, 128), dtype=np.float32))
            kp_counts[idx] = 0
        else:
            descriptors_list.append(desc.astype(np.float32, copy=True))
            kp_counts[idx] = len(desc)
    elapsed_sec = time.perf_counter() - t0

    stats = {
        "num_images": int(len(images_u8)),
        "mean_keypoints": round(float(kp_counts.mean()), 2) if kp_counts.size else 0.0,
        "median_keypoints": round(float(np.median(kp_counts)), 2) if kp_counts.size else 0.0,
        "min_keypoints": int(kp_counts.min()) if kp_counts.size else 0,
        "max_keypoints": int(kp_counts.max()) if kp_counts.size else 0,
        "zero_keypoint_count": int(np.sum(kp_counts == 0)),
        "sift_ms_per_image": round((elapsed_sec * 1000.0) / max(len(images_u8), 1), 4),
    }
    return descriptors_list, stats


def subsample_train_descriptors(
    train_descriptors: Sequence[np.ndarray],
    max_per_image: int = 200,
    seed: int = 42,
) -> np.ndarray:
    """Subsample at most ``max_per_image`` descriptors per TRAIN image for k-means fitting."""
    if max_per_image <= 0:
        raise ValueError(f"max_per_image must be > 0, got {max_per_image}.")
    rng = np.random.default_rng(seed)
    sampled_chunks: list[np.ndarray] = []

    for desc in train_descriptors:
        n_kp = len(desc)
        if n_kp == 0:
            continue
        if n_kp <= max_per_image:
            sampled_chunks.append(desc.astype(np.float32, copy=False))
        else:
            chosen = rng.choice(n_kp, size=max_per_image, replace=False)
            sampled_chunks.append(desc[chosen].astype(np.float32, copy=False))

    if not sampled_chunks:
        raise ValueError("Cannot build visual vocabulary: all TRAIN images had zero SIFT keypoints.")
    return np.vstack(sampled_chunks).astype(np.float32)


def fit_kmeans_vocabulary(
    descriptor_pool: np.ndarray,
    vocab_size: int,
    seed: int = 42,
    batch_size: int = 4096,
    n_init: int = 5,
) -> tuple[np.ndarray, float]:
    """Fit a visual vocabulary of ``vocab_size`` cluster centres strictly on TRAIN descriptors."""
    if vocab_size <= 0 or vocab_size > len(descriptor_pool):
        raise ValueError(
            f"vocab_size={vocab_size} must satisfy 1 <= vocab_size <= pool size ({len(descriptor_pool)})."
        )
    t0 = time.perf_counter()
    kmeans = MiniBatchKMeans(
        n_clusters=int(vocab_size),
        batch_size=min(int(batch_size), len(descriptor_pool)),
        n_init=int(n_init),
        random_state=int(seed),
    )
    kmeans.fit(descriptor_pool)
    fit_sec = time.perf_counter() - t0
    centers = kmeans.cluster_centers_.astype(np.float32)
    return centers, float(fit_sec)


def encode_bovw_dataset(
    descriptors_list: Sequence[np.ndarray],
    vocabulary: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Assign each descriptor to its nearest visual word and return L1-normalised histograms."""
    vocab_size = int(vocabulary.shape[0])
    n_images = len(descriptors_list)
    histograms = np.zeros((n_images, vocab_size), dtype=np.float32)

    t0 = time.perf_counter()
    for row_idx, desc in enumerate(descriptors_list):
        if len(desc) == 0:
            continue
        dists = compute_distance_block(desc, vocabulary, metric="euclidean")
        nearest_words = np.argmin(dists, axis=1)
        counts = np.bincount(nearest_words, minlength=vocab_size).astype(np.float32)
        total = float(counts.sum())
        if total > 0.0:
            histograms[row_idx] = counts / total
    elapsed_sec = time.perf_counter() - t0

    encode_ms_per_image = (elapsed_sec * 1000.0) / max(n_images, 1)
    return histograms, float(encode_ms_per_image)


def tune_bovw_vocab_size_on_val(
    train_desc: Sequence[np.ndarray],
    y_train: np.ndarray,
    val_desc: Sequence[np.ndarray],
    y_val: np.ndarray,
    vocab_sizes: Sequence[int] = (100, 200, 500),
    max_per_image: int = 200,
    seed: int = 42,
    num_classes: int = 37,
) -> dict[str, Any]:
    """Select BoVW vocabulary size on VAL using TRAIN-only k-means and 1-NN evaluation.

    Never accepts or touches TEST descriptors.
    """
    pool = subsample_train_descriptors(train_desc, max_per_image=max_per_image, seed=seed)
    trials: list[dict[str, Any]] = []
    vocab_map: dict[int, np.ndarray] = {}

    for k in sorted(int(v) for v in vocab_sizes):
        vocab, fit_sec = fit_kmeans_vocabulary(pool, vocab_size=k, seed=seed)
        H_tr, tr_enc_ms = encode_bovw_dataset(train_desc, vocab)
        H_va, va_enc_ms = encode_bovw_dataset(val_desc, vocab)

        scaler = FeatureStandardizer().fit(H_tr)
        H_tr_s = scaler.transform(H_tr)
        H_va_s = scaler.transform(H_va)

        preds_euc = NearestNeighbourClassifier(k=1, metric="euclidean", num_classes=num_classes).fit(
            H_tr_s, y_train
        ).predict(H_va_s)
        preds_cos = NearestNeighbourClassifier(k=1, metric="cosine", num_classes=num_classes).fit(
            H_tr_s, y_train
        ).predict(H_va_s)

        acc_euc = accuracy_score_np(y_val, preds_euc)
        f1_euc = macro_f1_score_np(y_val, preds_euc, num_classes=num_classes)
        acc_cos = accuracy_score_np(y_val, preds_cos)

        vocab_map[k] = vocab
        trials.append(
            {
                "vocab_size": k,
                "train_pool_descriptors": int(len(pool)),
                "kmeans_fit_sec": round(fit_sec, 3),
                "encode_ms_per_image": round(0.5 * (tr_enc_ms + va_enc_ms), 4),
                "val_1nn_euclidean_acc": round(acc_euc, 5),
                "val_1nn_euclidean_acc_pct": round(acc_euc * 100.0, 2),
                "val_1nn_euclidean_f1": round(f1_euc, 5),
                "val_1nn_cosine_acc_pct": round(acc_cos * 100.0, 2),
            }
        )

    # Pick highest 1-NN Euclidean VAL accuracy; ties broken by smaller vocabulary size
    best_trial = max(trials, key=lambda row: (row["val_1nn_euclidean_acc"], -row["vocab_size"]))
    best_k = int(best_trial["vocab_size"])

    return {
        "best_k": best_k,
        "best_vocabulary": vocab_map[best_k],
        "train_pool_size": int(len(pool)),
        "trials": trials,
    }


def draw_sift_keypoints_rgb(
    rgb_u8: np.ndarray,
    max_keypoints: int = 150,
    contrast_threshold: float = 0.03,
) -> tuple[np.ndarray, int]:
    """Overlay rich SIFT scale/orientation keypoints onto an RGB image for reporting figures."""
    sift = cv2.SIFT_create(contrastThreshold=contrast_threshold)
    gray = rgb_to_gray_u8(rgb_u8)
    keypoints = list(sift.detect(gray, None))
    total_count = len(keypoints)

    if total_count > max_keypoints:
        keypoints = sorted(keypoints, key=lambda kp: kp.response, reverse=True)[:max_keypoints]

    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    drawn_bgr = cv2.drawKeypoints(
        bgr,
        keypoints,
        None,
        color=(0, 255, 128),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    return cv2.cvtColor(drawn_bgr, cv2.COLOR_BGR2RGB), total_count


def get_bovw_feature_names(vocab_size: int) -> list[str]:
    """Return ordered column names matching the L1-normalised BoVW histogram."""
    return [f"bovw_sift_k{int(vocab_size)}_w{idx:03d}" for idx in range(int(vocab_size))]
