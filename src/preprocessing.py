"""From-scratch image preprocessing: spatial filters, histograms, contrast, and normalisation.

Only basic I/O, resizing, 1D convolution primitives (``scipy.ndimage.convolve1d``),
and colour-space conversion (``cv2.cvtColor``) are delegated to libraries.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import convolve1d

from src.dataset import resize_square_image


def float_to_uint8(array: np.ndarray) -> np.ndarray:
    """Round and saturate a numeric array into valid ``uint8`` range ``[0, 255]``."""
    return np.clip(np.rint(array), 0.0, 255.0).astype(np.uint8)


def _validate_odd_kernel_size(kernel_size: int) -> None:
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}.")


def separable_conv2d(
    image: np.ndarray,
    kernel_y: np.ndarray,
    kernel_x: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a separable 2D convolution using reflective boundary padding."""
    kx = kernel_y if kernel_x is None else kernel_x
    work = image.astype(np.float32, copy=False)
    vert = convolve1d(work, weights=kernel_y.astype(np.float32), axis=0, mode="reflect")
    horiz = convolve1d(vert, weights=kx.astype(np.float32), axis=1, mode="reflect")
    return horiz


def make_gaussian_1d(kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Construct a normalized 1D Gaussian kernel of length ``kernel_size``."""
    _validate_odd_kernel_size(kernel_size)
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}.")
    half = kernel_size // 2
    offsets = np.arange(-half, half + 1, dtype=np.float32)
    weights = np.exp(-0.5 * (offsets / np.float32(sigma)) ** 2)
    return (weights / weights.sum()).astype(np.float32)


def make_gaussian_2d(kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Construct a normalized 2D isotropic Gaussian kernel via outer product."""
    k1d = make_gaussian_1d(kernel_size=kernel_size, sigma=sigma)
    return np.outer(k1d, k1d).astype(np.float32)


def mean_filter(image_u8: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Smooth an image with a uniform box filter using separable 1D convolution."""
    _validate_odd_kernel_size(kernel_size)
    box_1d = np.full(kernel_size, 1.0 / kernel_size, dtype=np.float32)
    return float_to_uint8(separable_conv2d(image_u8, box_1d))


def gaussian_filter(image_u8: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Smooth an image with a separable Gaussian kernel."""
    k1d = make_gaussian_1d(kernel_size=kernel_size, sigma=sigma)
    return float_to_uint8(separable_conv2d(image_u8, k1d))


def median_filter(image_u8: np.ndarray, window_size: int = 3) -> np.ndarray:
    """Apply a spatial median filter independently per channel with reflective borders."""
    _validate_odd_kernel_size(window_size)
    if window_size == 1:
        return image_u8.copy()

    pad = window_size // 2
    if image_u8.ndim == 2:
        padded = np.pad(image_u8, ((pad, pad), (pad, pad)), mode="reflect")
    elif image_u8.ndim == 3:
        padded = np.pad(image_u8, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    else:
        raise ValueError(f"Expected 2D or 3D image, got shape {image_u8.shape}.")

    windows = sliding_window_view(padded, window_shape=(window_size, window_size), axis=(0, 1))
    flat_windows = windows.reshape(*windows.shape[:-2], window_size * window_size)
    med = np.median(flat_windows, axis=-1)
    return float_to_uint8(med)


def compute_histogram_u8(
    values_u8: np.ndarray,
    num_bins: int = 256,
    upper_bound: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute discrete bin counts and normalised probabilities without library histogram calls."""
    if num_bins <= 0 or upper_bound <= 0:
        raise ValueError("num_bins and upper_bound must be positive integers.")
    flat = values_u8.ravel()
    if flat.size == 0:
        zeros_c = np.zeros(num_bins, dtype=np.int64)
        zeros_p = np.zeros(num_bins, dtype=np.float32)
        return zeros_c, zeros_p

    bin_indices = np.clip((flat.astype(np.int64) * num_bins) // upper_bound, 0, num_bins - 1)
    counts = np.bincount(bin_indices, minlength=num_bins).astype(np.int64)
    probs = (counts / float(counts.sum())).astype(np.float32)
    return counts, probs


def contrast_stretch_channel(
    channel_u8: np.ndarray,
    low_pct: float = 2.0,
    high_pct: float = 98.0,
) -> np.ndarray:
    """Linearly stretch a 2D ``uint8`` channel using percentiles derived from our own histogram CDF."""
    if not (0.0 <= low_pct < high_pct <= 100.0):
        raise ValueError("Must satisfy 0.0 <= low_pct < high_pct <= 100.0.")
    _, probs = compute_histogram_u8(channel_u8, num_bins=256, upper_bound=256)
    cdf_pct = np.cumsum(probs, dtype=np.float64) * 100.0
    v_low = int(np.searchsorted(cdf_pct, low_pct))
    v_high = int(np.searchsorted(cdf_pct, high_pct))
    if v_high <= v_low:
        return channel_u8.copy()

    levels = np.arange(256, dtype=np.float32)
    lut = float_to_uint8(((levels - float(v_low)) / float(v_high - v_low)) * 255.0)
    return lut[channel_u8]


def histogram_equalize_channel(channel_u8: np.ndarray) -> np.ndarray:
    """Equalise a 2D ``uint8`` intensity channel using the empirical cumulative histogram."""
    counts, _ = compute_histogram_u8(channel_u8, num_bins=256, upper_bound=256)
    cdf = np.cumsum(counts, dtype=np.int64)
    nonzero_vals = cdf[cdf > 0]
    if nonzero_vals.size <= 1 or cdf[-1] == nonzero_vals[0]:
        return channel_u8.copy()

    cdf_min = float(nonzero_vals[0])
    denom = float(cdf[-1] - nonzero_vals[0])
    lut = float_to_uint8((np.maximum(cdf.astype(np.float64) - cdf_min, 0.0) / denom) * 255.0)
    return lut[channel_u8]


def transform_hsv_value(
    rgb_u8: np.ndarray,
    channel_transform: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Apply a brightness-only transform to HSV's Value channel to preserve hue/colour balance."""
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)
    hsv[..., 2] = channel_transform(hsv[..., 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def contrast_stretch_rgb(rgb_u8: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    """Apply histogram-percentile contrast stretching strictly on the HSV Value channel."""
    return transform_hsv_value(
        rgb_u8,
        lambda v_ch: contrast_stretch_channel(v_ch, low_pct=low_pct, high_pct=high_pct),
    )


def histogram_equalize_rgb(rgb_u8: np.ndarray) -> np.ndarray:
    """Apply histogram equalisation strictly on the HSV Value channel."""
    return transform_hsv_value(rgb_u8, histogram_equalize_channel)


def normalize_intensity_rgb(rgb_u8: np.ndarray, clip_sigma: float = 3.0) -> np.ndarray:
    """Standardise per-image global intensity (z-score) and rescale cleanly back to ``uint8``."""
    work = rgb_u8.astype(np.float32)
    mean_val = float(work.mean())
    std_val = float(work.std())
    if std_val < 1e-6:
        return np.full_like(rgb_u8, fill_value=128, dtype=np.uint8)

    z = np.clip((work - mean_val) / std_val, -clip_sigma, clip_sigma)
    scaled = ((z + clip_sigma) / (2.0 * clip_sigma)) * 255.0
    return float_to_uint8(scaled)


def rgb_to_gray_u8(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert an RGB ``uint8`` image to single-channel greyscale ``uint8``."""
    return cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)


@dataclass(frozen=True)
class PreprocessingSpec:
    """Declarative specification for a single preprocessing pipeline configuration."""

    name: str
    description: str
    changed_factor: str
    size: int = 128
    resize_policy: str = "direct"
    filter_type: str = "none"
    contrast_type: str = "none"
    intensity_norm: bool = False


def apply_preprocessing(
    rgb_u8: np.ndarray,
    spec: PreprocessingSpec,
    input_already_sized: bool = False,
) -> np.ndarray:
    """Execute resize -> filter -> contrast -> intensity normalisation according to ``spec``."""
    if not input_already_sized or rgb_u8.shape[:2] != (spec.size, spec.size):
        out = resize_square_image(rgb_u8, target_size=spec.size, policy=spec.resize_policy)
    else:
        out = rgb_u8

    if spec.filter_type == "none":
        pass
    elif spec.filter_type == "mean_3":
        out = mean_filter(out, kernel_size=3)
    elif spec.filter_type == "mean_5":
        out = mean_filter(out, kernel_size=5)
    elif spec.filter_type == "gauss_5_s1":
        out = gaussian_filter(out, kernel_size=5, sigma=1.0)
    elif spec.filter_type == "gauss_5_s2":
        out = gaussian_filter(out, kernel_size=5, sigma=2.0)
    elif spec.filter_type == "median_3":
        out = median_filter(out, window_size=3)
    elif spec.filter_type == "median_5":
        out = median_filter(out, window_size=5)
    else:
        raise ValueError(f"Unknown filter_type: '{spec.filter_type}'.")

    if spec.contrast_type == "none":
        pass
    elif spec.contrast_type == "stretch_2_98":
        out = contrast_stretch_rgb(out, low_pct=2.0, high_pct=98.0)
    elif spec.contrast_type == "hist_eq":
        out = histogram_equalize_rgb(out)
    else:
        raise ValueError(f"Unknown contrast_type: '{spec.contrast_type}'.")

    if spec.intensity_norm:
        out = normalize_intensity_rgb(out)

    return out


def build_table_1_1_ablation_specs(resize_policy: str = "direct") -> list[PreprocessingSpec]:
    """Return the 12 one-change-at-a-time configurations for Table 1.1."""
    return [
        PreprocessingSpec(
            name="baseline_128",
            description="Resize 128x128 only (no filter, no contrast, no normalisation)",
            changed_factor="baseline",
            size=128,
            resize_policy=resize_policy,
        ),
        PreprocessingSpec(
            name="mean_3x3",
            description="Mean box filter (3x3)",
            changed_factor="filtering",
            size=128,
            resize_policy=resize_policy,
            filter_type="mean_3",
        ),
        PreprocessingSpec(
            name="mean_5x5",
            description="Mean box filter (5x5)",
            changed_factor="filtering",
            size=128,
            resize_policy=resize_policy,
            filter_type="mean_5",
        ),
        PreprocessingSpec(
            name="gaussian_5x5_sigma1",
            description="Gaussian filter (5x5, sigma=1.0)",
            changed_factor="filtering",
            size=128,
            resize_policy=resize_policy,
            filter_type="gauss_5_s1",
        ),
        PreprocessingSpec(
            name="gaussian_5x5_sigma2",
            description="Gaussian filter (5x5, sigma=2.0)",
            changed_factor="filtering",
            size=128,
            resize_policy=resize_policy,
            filter_type="gauss_5_s2",
        ),
        PreprocessingSpec(
            name="median_3x3",
            description="Median filter (3x3)",
            changed_factor="filtering",
            size=128,
            resize_policy=resize_policy,
            filter_type="median_3",
        ),
        PreprocessingSpec(
            name="median_5x5",
            description="Median filter (5x5)",
            changed_factor="filtering",
            size=128,
            resize_policy=resize_policy,
            filter_type="median_5",
        ),
        PreprocessingSpec(
            name="contrast_stretch_2_98",
            description="Percentile contrast stretch (2%-98%) on HSV V channel",
            changed_factor="contrast",
            size=128,
            resize_policy=resize_policy,
            contrast_type="stretch_2_98",
        ),
        PreprocessingSpec(
            name="histogram_equalisation",
            description="CDF histogram equalisation on HSV V channel",
            changed_factor="contrast",
            size=128,
            resize_policy=resize_policy,
            contrast_type="hist_eq",
        ),
        PreprocessingSpec(
            name="intensity_normalisation",
            description="Per-image z-score intensity normalisation (clipped +-3 sigma)",
            changed_factor="normalisation",
            size=128,
            resize_policy=resize_policy,
            intensity_norm=True,
        ),
        PreprocessingSpec(
            name="resize_96x96",
            description="Resolution reduced to 96x96",
            changed_factor="resizing",
            size=96,
            resize_policy=resize_policy,
        ),
        PreprocessingSpec(
            name="resize_64x64",
            description="Resolution reduced to 64x64",
            changed_factor="resizing",
            size=64,
            resize_policy=resize_policy,
        ),
    ]


def load_chosen_preprocessing_spec(
    json_path: str | Path,
    default_resize_policy: str = "direct",
) -> PreprocessingSpec:
    """Load the winning Table 1.1 preprocessing spec, or fall back to baseline_128 if absent."""
    path = Path(json_path)
    if not path.is_file():
        print(
            f"Chosen preprocessing file not found at {path}; "
            "falling back to default baseline_128 configuration."
        )
        return PreprocessingSpec(
            name="baseline_128",
            description="Resize 128x128 only (default fallback)",
            changed_factor="baseline",
            size=128,
            resize_policy=default_resize_policy,
        )

    data = json.loads(path.read_text(encoding="utf-8"))
    return PreprocessingSpec(
        name=str(data.get("name", "chosen")),
        description=str(data.get("description", "Selected from Table 1.1 VAL ablation")),
        changed_factor="chosen",
        size=int(data["size"]),
        resize_policy=str(data.get("resize_policy", default_resize_policy)),
        filter_type=str(data.get("filter_type", "none")),
        contrast_type=str(data.get("contrast_type", "none")),
        intensity_norm=bool(data.get("intensity_norm", False)),
    )
