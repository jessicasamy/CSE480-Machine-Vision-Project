"""Unit tests for from-scratch descriptors and NumPy 1-NN / K-NN classifier.

Note: ``skimage.feature`` and ``sklearn.neighbors`` are used strictly INSIDE this test
module to verify correctness of our own from-scratch implementations.
"""

from __future__ import annotations

import numpy as np
from skimage.feature import hog as skimage_hog
from skimage.feature import local_binary_pattern as skimage_lbp
from sklearn.neighbors import KNeighborsClassifier

from src.descriptors import (
    compute_hog_cell_histograms,
    extract_ablation_probe,
    extract_colour_features,
    extract_glcm_features,
    extract_hog_features,
    extract_lbp_features,
    extract_pooled_hog_features,
    get_colour_feature_names,
    get_glcm_feature_names,
    get_hog_feature_names,
    get_lbp_feature_names,
    get_pooled_hog_feature_names,
)
from src.knn_classifier import (
    FeatureStandardizer,
    NearestNeighbourClassifier,
    accuracy_score_np,
    confusion_matrix_np,
    macro_f1_score_np,
    majority_vote_with_nearest_tiebreak,
    rank_nearest_labels,
)


def test_colour_descriptor_uniform_red_image() -> None:
    red = np.zeros((32, 32, 3), dtype=np.uint8)
    red[..., 0] = 200
    feats = extract_colour_features(red, rgb_bins=16, hue_bins=18, sat_threshold=30)
    names = get_colour_feature_names(rgb_bins=16, hue_bins=18)
    assert feats.shape == (len(names),) == (90,)
    # std, skew, kurtosis for R channel should all be zero
    assert np.allclose(feats[1:4], [0.0, 0.0, 0.0])
    # R histogram (indices 24..40) must have exactly one non-zero bin equal to 1.0
    r_hist = feats[24:40]
    assert np.count_nonzero(r_hist) == 1
    assert np.isclose(float(r_hist.sum()), 1.0)


def test_lbp_and_glcm_constant_and_checkerboard() -> None:
    const_gray = np.full((32, 32), fill_value=100, dtype=np.uint8)
    lbp_feats = extract_lbp_features(const_gray, num_neighbours=8, radius=1.0, grid_shape=(4, 4))
    assert lbp_feats.shape == (len(get_lbp_feature_names(8, (4, 4))),) == (170,)
    # Global uniform LBP histogram: all neighbours >= center => all 8 bits = 1 => code 8
    global_lbp = lbp_feats[:10]
    assert np.isclose(global_lbp[8], 1.0)

    glcm_const = extract_glcm_features(const_gray, num_levels=16, distances=(1, 2), angles_deg=(0, 45, 90, 135))
    assert glcm_const.shape == (len(get_glcm_feature_names((1, 2), (0, 45, 90, 135))),) == (40,)
    # contrast is index 0, 5, 10, ... ; entropy is index 4, 9, 14, ...
    assert np.allclose(glcm_const[0::5], 0.0)
    assert np.allclose(glcm_const[4::5], 0.0)

    # Binary checkerboard has maximum contrast at distance=1, angle=0
    yy, xx = np.indices((32, 32))
    checker = (((yy + xx) % 2) * 255).astype(np.uint8)
    glcm_chk = extract_glcm_features(checker, num_levels=16, distances=(1,), angles_deg=(0,))
    assert np.isclose(glcm_chk[0], 15.0**2, atol=1e-3)


def test_lbp_crosscheck_with_skimage() -> None:
    rng = np.random.default_rng(42)
    gray = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    ours_global = extract_lbp_features(gray, num_neighbours=8, radius=1.0, grid_shape=(2, 2))[:10]

    ref_codes = skimage_lbp(gray, P=8, R=1, method="uniform")
    ref_hist = np.bincount(ref_codes.ravel().astype(int), minlength=10).astype(np.float32)
    ref_hist /= ref_hist.sum()

    corr = float(np.corrcoef(ours_global, ref_hist)[0, 1])
    assert corr > 0.98, f"Expected high LBP correlation with skimage, got {corr:.4f}"


def test_hog_properties_and_skimage_crosscheck() -> None:
    const_gray = np.full((64, 64), fill_value=90, dtype=np.uint8)
    assert np.allclose(extract_hog_features(const_gray, cell_size=8, block_cells=2, num_bins=9), 0.0)

    # Vertical step edge => theta = 0 deg (equidistant between bin 0 center 10 deg and bin 8 center 170 deg)
    step = np.zeros((64, 64), dtype=np.uint8)
    step[:, 32:] = 255
    cell_hists = compute_hog_cell_histograms(step, cell_size=8, num_bins=9)
    total_by_bin = cell_hists.sum(axis=(0, 1))
    assert (total_by_bin[0] + total_by_bin[-1]) > 0.99 * total_by_bin.sum()
    assert np.allclose(total_by_bin[1:-1], 0.0)

    # Output dimensions match formula
    hog_128 = extract_hog_features(np.zeros((128, 128), dtype=np.uint8), cell_size=8, block_cells=2, num_bins=9)
    assert hog_128.shape == (len(get_hog_feature_names(128, 8, 2, 9)),) == (15 * 15 * 36,)

    phog_128 = extract_pooled_hog_features(np.zeros((128, 128), dtype=np.uint8), cell_size=8, num_bins=9, pool_grid=(4, 4))
    assert phog_128.shape == (len(get_pooled_hog_feature_names(9, (4, 4))),) == (144,)

    # Cross-check with skimage on textured image
    rng = np.random.default_rng(11)
    y_grid, x_grid = np.mgrid[0:64, 0:64]
    textured = np.clip(
        128 + 60 * np.sin(x_grid * 0.4) + 60 * np.cos(y_grid * 0.3) + rng.normal(0, 10, (64, 64)),
        0,
        255,
    ).astype(np.uint8)
    ours_hog = extract_hog_features(textured, cell_size=8, block_cells=2, num_bins=9)
    ref_hog = skimage_hog(
        textured,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    corr = float(np.corrcoef(ours_hog, ref_hog)[0, 1])
    assert corr > 0.85, f"Expected high HOG correlation with skimage, got {corr:.4f}"


def test_ablation_probe_resolution_invariant_dim() -> None:
    rng = np.random.default_rng(3)
    for size in (64, 96, 128):
        img = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
        vec = extract_ablation_probe(img)
        assert vec.shape == (444,)
        assert vec.dtype == np.float32
        assert np.all(np.isfinite(vec))


def test_knn_matches_sklearn_and_tiebreak() -> None:
    rng = np.random.default_rng(2026)
    X_tr = rng.normal(size=(80, 12)).astype(np.float32)
    y_tr = rng.integers(0, 5, size=80, dtype=np.int64)
    X_q = rng.normal(size=(25, 12)).astype(np.float32)

    std = FeatureStandardizer().fit(X_tr)
    X_tr_s = std.transform(X_tr)
    X_q_s = std.transform(X_q)

    # Exact self-match with 1-NN
    nn1 = NearestNeighbourClassifier(k=1, metric="euclidean", num_classes=5).fit(X_tr_s, y_tr)
    assert np.array_equal(nn1.predict(X_tr_s), y_tr)

    # Compare against sklearn for Euclidean and Cosine:
    # sklearn breaks vote ties by lowest class ID, whereas the project spec breaks ties by nearest neighbour.
    for metric in ("euclidean", "cosine"):
        clf_ours = NearestNeighbourClassifier(k=5, metric=metric, num_classes=5).fit(X_tr_s, y_tr)
        preds_multi = clf_ours.predict_for_k_list(X_q_s, k_values=(1, 5))

        clf_sk_1 = KNeighborsClassifier(n_neighbors=1, metric=metric, weights="uniform").fit(X_tr_s, y_tr)
        assert np.array_equal(preds_multi[1], clf_sk_1.predict(X_q_s)), f"1-NN mismatch for metric={metric}"

        clf_sk_5 = KNeighborsClassifier(n_neighbors=5, metric=metric, weights="uniform").fit(X_tr_s, y_tr)
        preds_sk = clf_sk_5.predict(X_q_s)
        ordered = rank_nearest_labels(X_tr_s, y_tr, X_q_s, max_k=5, metric=metric)
        non_tied = np.array(
            [np.sum(np.bincount(row, minlength=5) == np.bincount(row, minlength=5).max()) == 1 for row in ordered]
        )
        assert np.array_equal(preds_multi[5][non_tied], preds_sk[non_tied]), (
            f"Non-tied 5-NN mismatch for metric={metric}"
        )
        for idx in np.flatnonzero(~non_tied):
            row = ordered[idx]
            cnt = np.bincount(row, minlength=5)
            tied_classes = np.flatnonzero(cnt == cnt.max())
            expected_nearest = row[np.isin(row, tied_classes)][0]
            assert preds_multi[5][idx] == expected_nearest, (
                f"Tie-break mismatch for metric={metric} at query {idx}"
            )

    # Tie-break test: K=4, 2 votes for class 2 and 2 votes for class 0; class 2 is closest => predict 2
    ordered = np.array([[2, 0, 0, 2]], dtype=np.int64)
    assert int(majority_vote_with_nearest_tiebreak(ordered, k=4, num_classes=5)[0]) == 2

    # Metrics sanity
    cm = confusion_matrix_np(np.array([0, 1, 2]), np.array([0, 1, 2]), num_classes=3)
    assert accuracy_score_np(np.array([0, 1, 2]), np.array([0, 1, 2])) == 1.0
    assert np.isclose(macro_f1_score_np(np.array([0, 1, 2]), np.array([0, 1, 2]), num_classes=3), 1.0)
    assert int(np.trace(cm)) == 3
