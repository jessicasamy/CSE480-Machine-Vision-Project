"""Unit tests for from-scratch preprocessing operations."""

from __future__ import annotations

import cv2
import numpy as np

from src.preprocessing import (
    build_table_1_1_ablation_specs,
    compute_histogram_u8,
    contrast_stretch_channel,
    contrast_stretch_rgb,
    gaussian_filter,
    histogram_equalize_channel,
    histogram_equalize_rgb,
    make_gaussian_2d,
    mean_filter,
    median_filter,
    normalize_intensity_rgb,
)


def test_constant_image_invariance_for_filters() -> None:
    const_rgb = np.full((32, 32, 3), fill_value=123, dtype=np.uint8)
    assert np.array_equal(mean_filter(const_rgb, kernel_size=3), const_rgb)
    assert np.array_equal(mean_filter(const_rgb, kernel_size=5), const_rgb)
    assert np.array_equal(gaussian_filter(const_rgb, kernel_size=5, sigma=1.0), const_rgb)
    assert np.array_equal(median_filter(const_rgb, window_size=3), const_rgb)
    assert np.array_equal(median_filter(const_rgb, window_size=5), const_rgb)


def test_gaussian_impulse_response_matches_kernel() -> None:
    impulse = np.zeros((15, 15), dtype=np.uint8)
    impulse[7, 7] = 255
    response = gaussian_filter(impulse, kernel_size=5, sigma=1.0).astype(np.float32)
    expected = np.rint(make_gaussian_2d(kernel_size=5, sigma=1.0) * 255.0)
    patch = response[5:10, 5:10]
    assert np.max(np.abs(patch - expected)) <= 1.0
    assert response[0, 0] == 0.0


def test_median_filter_removes_single_spike_outlier() -> None:
    noisy = np.full((17, 17, 3), fill_value=40, dtype=np.uint8)
    noisy[8, 8, :] = 255
    cleaned = median_filter(noisy, window_size=3)
    assert np.all(cleaned == 40)


def test_own_histogram_matches_numpy() -> None:
    rng = np.random.default_rng(123)
    arr = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    counts, probs = compute_histogram_u8(arr, num_bins=256, upper_bound=256)
    ref_counts, _ = np.histogram(arr, bins=256, range=(0, 256))
    assert np.array_equal(counts, ref_counts)
    assert np.isclose(float(probs.sum()), 1.0, atol=1e-6)


def test_flat_image_stability_for_contrast_and_normalisation() -> None:
    flat_gray = np.full((24, 24), fill_value=77, dtype=np.uint8)
    flat_rgb = np.full((24, 24, 3), fill_value=77, dtype=np.uint8)
    assert np.array_equal(contrast_stretch_channel(flat_gray), flat_gray)
    assert np.array_equal(histogram_equalize_channel(flat_gray), flat_gray)
    norm_out = normalize_intensity_rgb(flat_rgb)
    assert norm_out.dtype == np.uint8
    assert np.all(norm_out == 128)


def test_contrast_ops_preserve_hue_on_saturated_pixels() -> None:
    rng = np.random.default_rng(9)
    hsv_in = np.zeros((32, 32, 3), dtype=np.uint8)
    hsv_in[..., 0] = 25  # pure warm hue
    hsv_in[..., 1] = 200  # strongly saturated
    hsv_in[..., 2] = rng.integers(60, 180, size=(32, 32), dtype=np.uint8)
    rgb_in = cv2.cvtColor(hsv_in, cv2.COLOR_HSV2RGB)

    for fn in (contrast_stretch_rgb, histogram_equalize_rgb):
        rgb_out = fn(rgb_in)
        hsv_out = cv2.cvtColor(rgb_out, cv2.COLOR_RGB2HSV)
        hue_diff = np.abs(hsv_out[..., 0].astype(int) - hsv_in[..., 0].astype(int))
        hue_diff = np.minimum(hue_diff, 180 - hue_diff)
        assert np.median(hue_diff) <= 1.0


def test_table_1_1_ablation_specs_single_change() -> None:
    specs = build_table_1_1_ablation_specs(resize_policy="direct")
    assert len(specs) == 12
    assert specs[0].name == "baseline_128"
    for spec in specs[1:]:
        changes = sum(
            [
                spec.size != 128,
                spec.filter_type != "none",
                spec.contrast_type != "none",
                spec.intensity_norm,
            ]
        )
        assert changes == 1, f"Spec '{spec.name}' changed {changes} factors instead of 1."
