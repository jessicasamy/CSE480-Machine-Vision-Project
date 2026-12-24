"""From-scratch handcrafted image descriptors (Colour, Uniform LBP, GLCM, HOG, Pooled HOG).

Every descriptor is implemented purely with NumPy (plus ``cv2.cvtColor`` for RGB/HSV/greyscale).
No ready-made descriptor functions (e.g. ``skimage.feature.*``) are used here.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.preprocessing import compute_histogram_u8, rgb_to_gray_u8


# ---------------------------------------------------------------------------
# Family A — Colour Statistics
# ---------------------------------------------------------------------------


def _channel_moments(values_f32: np.ndarray) -> list[float]:
    """Return [mean, std, skewness, excess_kurtosis] with flat-channel guard."""
    mean_val = float(values_f32.mean())
    std_val = float(values_f32.std())
    if std_val < 1e-8:
        return [mean_val, 0.0, 0.0, 0.0]
    standardized = (values_f32 - mean_val) / std_val
    skew = float(np.mean(standardized**3))
    excess_kurt = float(np.mean(standardized**4) - 3.0)
    return [mean_val, std_val, skew, excess_kurt]


def extract_colour_features(
    rgb_u8: np.ndarray,
    rgb_bins: int = 16,
    hue_bins: int = 18,
    sat_threshold: int = 30,
) -> np.ndarray:
    """Extract RGB/HSV moments, normalised RGB histograms, and saturation-gated Hue histogram."""
    hsv_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)
    parts: list[float] = []

    for space in (rgb_u8, hsv_u8):
        for ch_idx in range(3):
            channel = space[..., ch_idx].astype(np.float32).ravel()
            parts.extend(_channel_moments(channel))

    for ch_idx in range(3):
        _, probs = compute_histogram_u8(rgb_u8[..., ch_idx], num_bins=rgb_bins, upper_bound=256)
        parts.extend(probs.tolist())

    valid_hue_mask = hsv_u8[..., 1] > sat_threshold
    hue_active = hsv_u8[..., 0][valid_hue_mask]
    _, hue_probs = compute_histogram_u8(hue_active, num_bins=hue_bins, upper_bound=180)
    parts.extend(hue_probs.tolist())

    return np.asarray(parts, dtype=np.float32)


def get_colour_feature_names(rgb_bins: int = 16, hue_bins: int = 18) -> list[str]:
    """Return ordered column names matching ``extract_colour_features``."""
    names: list[str] = []
    for ch in ("R", "G", "B", "H", "S", "V"):
        for stat in ("mean", "std", "skew", "kurt"):
            names.append(f"col_{ch}_{stat}")
    for ch in ("R", "G", "B"):
        for b in range(rgb_bins):
            names.append(f"col_hist_{ch}_b{b}")
    for b in range(hue_bins):
        names.append(f"col_hist_hue_b{b}")
    return names


# ---------------------------------------------------------------------------
# Family B — Texture: Uniform LBP (LUT + Pure NumPy Bilinear Sampling)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=4)
def _build_uniform_lbp_lut(num_neighbours: int) -> np.ndarray:
    """Precompute mapping from raw P-bit LBP integer to uniform code ``0..P+1``."""
    table_size = 1 << num_neighbours
    codes = np.arange(table_size, dtype=np.uint32)
    transitions = np.zeros(table_size, dtype=np.uint8)
    ones_count = np.zeros(table_size, dtype=np.uint8)

    for bit_idx in range(num_neighbours):
        curr_bit = ((codes >> bit_idx) & 1).astype(np.uint8)
        next_bit = ((codes >> ((bit_idx + 1) % num_neighbours)) & 1).astype(np.uint8)
        ones_count += curr_bit
        transitions += (curr_bit != next_bit).astype(np.uint8)

    lut = np.where(transitions <= 2, ones_count, num_neighbours + 1).astype(np.uint8)
    return lut


def _bilinear_sample_edge_padded(
    padded: np.ndarray,
    pad: int,
    height: int,
    width: int,
    offset_y: float,
    offset_x: float,
) -> np.ndarray:
    """Sample a shifted 2D grid from an edge-padded float32 image via exact bilinear weights."""
    y_floor = int(np.floor(offset_y))
    x_floor = int(np.floor(offset_x))
    wy = np.float32(offset_y - y_floor)
    wx = np.float32(offset_x - x_floor)

    y0 = pad + y_floor
    x0 = pad + x_floor
    y1 = y0 + 1
    x1 = x0 + 1

    top_left = padded[y0 : y0 + height, x0 : x0 + width]
    top_right = padded[y0 : y0 + height, x1 : x1 + width]
    bot_left = padded[y1 : y1 + height, x0 : x0 + width]
    bot_right = padded[y1 : y1 + height, x1 : x1 + width]

    inv_wy = np.float32(1.0) - wy
    inv_wx = np.float32(1.0) - wx
    return (
        inv_wy * inv_wx * top_left
        + inv_wy * wx * top_right
        + wy * inv_wx * bot_left
        + wy * wx * bot_right
    )


def compute_uniform_lbp_codes(
    gray_u8: np.ndarray,
    num_neighbours: int = 8,
    radius: float = 1.0,
) -> np.ndarray:
    """Compute per-pixel Uniform LBP codes in ``[0, P + 1]`` using vectorised bilinear sampling."""
    if num_neighbours not in (8, 16):
        raise ValueError("num_neighbours must be 8 or 16 for compact lookup-table LBP.")
    height, width = gray_u8.shape
    pad = int(np.ceil(radius)) + 2
    center = gray_u8.astype(np.float32)
    padded = np.pad(center, pad_width=pad, mode="edge")

    raw_codes = np.zeros((height, width), dtype=np.uint32)
    tol = np.float32(1e-5)

    for bit_idx in range(num_neighbours):
        angle = 2.0 * np.pi * bit_idx / num_neighbours
        dy = -radius * np.sin(angle)
        dx = radius * np.cos(angle)
        neighbour_vals = _bilinear_sample_edge_padded(padded, pad, height, width, dy, dx)
        bit = (neighbour_vals >= center - tol).astype(np.uint32)
        raw_codes |= bit << bit_idx

    lut = _build_uniform_lbp_lut(num_neighbours)
    return lut[raw_codes]


def extract_lbp_features(
    gray_u8: np.ndarray,
    num_neighbours: int = 8,
    radius: float = 1.0,
    grid_shape: tuple[int, int] = (4, 4),
) -> np.ndarray:
    """Extract global + spatial-grid normalised Uniform LBP histograms."""
    codes = compute_uniform_lbp_codes(gray_u8, num_neighbours=num_neighbours, radius=radius)
    num_bins = num_neighbours + 2
    height, width = codes.shape
    grid_rows, grid_cols = grid_shape

    histograms: list[np.ndarray] = [
        np.bincount(codes.ravel(), minlength=num_bins).astype(np.float32) / float(codes.size)
    ]

    for row in range(grid_rows):
        y0 = (row * height) // grid_rows
        y1 = ((row + 1) * height) // grid_rows
        for col in range(grid_cols):
            x0 = (col * width) // grid_cols
            x1 = ((col + 1) * width) // grid_cols
            cell = codes[y0:y1, x0:x1]
            cell_hist = np.bincount(cell.ravel(), minlength=num_bins).astype(np.float32)
            histograms.append(cell_hist / float(max(cell.size, 1)))

    return np.concatenate(histograms).astype(np.float32)


def get_lbp_feature_names(
    num_neighbours: int = 8,
    grid_shape: tuple[int, int] = (4, 4),
) -> list[str]:
    """Return ordered column names matching ``extract_lbp_features``."""
    num_bins = num_neighbours + 2
    grid_rows, grid_cols = grid_shape
    names = [f"lbp_global_b{b}" for b in range(num_bins)]
    for row in range(grid_rows):
        for col in range(grid_cols):
            for b in range(num_bins):
                names.append(f"lbp_r{row}c{col}_b{b}")
    return names


# ---------------------------------------------------------------------------
# Family B — Texture: GLCM Statistics
# ---------------------------------------------------------------------------


def _symmetric_glcm(quantized: np.ndarray, dy: int, dx: int, num_levels: int) -> np.ndarray:
    """Build a symmetric, probability-normalised GLCM for pixel displacement ``(dy, dx)``."""
    height, width = quantized.shape
    y_start, y_end = max(0, -dy), height - max(0, dy)
    x_start, x_end = max(0, -dx), width - max(0, dx)

    src = quantized[y_start:y_end, x_start:x_end].ravel().astype(np.int64)
    dst = quantized[y_start + dy : y_end + dy, x_start + dx : x_end + dx].ravel().astype(np.int64)

    flat_pairs = src * num_levels + dst
    coocc = np.bincount(flat_pairs, minlength=num_levels * num_levels).reshape(num_levels, num_levels)
    sym = (coocc + coocc.T).astype(np.float64)
    total = sym.sum()
    if total <= 0.0:
        return np.zeros((num_levels, num_levels), dtype=np.float64)
    return sym / total


def extract_glcm_features(
    gray_u8: np.ndarray,
    num_levels: int = 16,
    distances: Sequence[int] = (1, 2),
    angles_deg: Sequence[int] = (0, 45, 90, 135),
) -> np.ndarray:
    """Compute Contrast, Homogeneity, Energy, Correlation, and Entropy across GLCM offsets."""
    quantized = np.clip((gray_u8.astype(np.int32) * num_levels) // 256, 0, num_levels - 1)
    idx_i, idx_j = np.meshgrid(
        np.arange(num_levels, dtype=np.float64),
        np.arange(num_levels, dtype=np.float64),
        indexing="ij",
    )
    diff = idx_i - idx_j
    diff_sq = diff**2
    homog_weight = 1.0 / (1.0 + np.abs(diff))

    features: list[float] = []
    for dist in distances:
        for angle in angles_deg:
            rad = np.deg2rad(angle)
            dy = int(np.rint(-dist * np.sin(rad)))
            dx = int(np.rint(dist * np.cos(rad)))
            prob = _symmetric_glcm(quantized, dy=dy, dx=dx, num_levels=num_levels)

            contrast = float((prob * diff_sq).sum())
            homogeneity = float((prob * homog_weight).sum())
            energy = float((prob**2).sum())

            mean_i = float((idx_i * prob).sum())
            mean_j = float((idx_j * prob).sum())
            std_i = float(np.sqrt(((idx_i - mean_i) ** 2 * prob).sum()))
            std_j = float(np.sqrt(((idx_j - mean_j) ** 2 * prob).sum()))
            if std_i * std_j > 1e-10:
                corr = float((((idx_i - mean_i) * (idx_j - mean_j)) * prob).sum() / (std_i * std_j))
            else:
                corr = 0.0

            nonzero = prob[prob > 0.0]
            entropy = float(-(nonzero * np.log(nonzero)).sum())
            features.extend([contrast, homogeneity, energy, corr, entropy])

    return np.asarray(features, dtype=np.float32)


def get_glcm_feature_names(
    distances: Sequence[int] = (1, 2),
    angles_deg: Sequence[int] = (0, 45, 90, 135),
) -> list[str]:
    """Return ordered column names matching ``extract_glcm_features``."""
    names: list[str] = []
    stats = ("contrast", "homogeneity", "energy", "correlation", "entropy")
    for dist in distances:
        for angle in angles_deg:
            for stat in stats:
                names.append(f"glcm_d{dist}_a{angle}_{stat}")
    return names


# ---------------------------------------------------------------------------
# Family C — Gradients: Vectorised Bilinear-Vote HOG & Spatial-Pooled HOG
# ---------------------------------------------------------------------------


def compute_hog_cell_histograms(
    gray_u8: np.ndarray,
    cell_size: int = 8,
    num_bins: int = 9,
) -> np.ndarray:
    """Compute unsigned (0..180 deg) cell orientation histograms with linear bin interpolation."""
    gray = gray_u8.astype(np.float32)
    grad_x = np.zeros_like(gray)
    grad_y = np.zeros_like(gray)
    grad_x[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    grad_y[1:-1, :] = gray[2:, :] - gray[:-2, :]

    magnitude = np.hypot(grad_x, grad_y)
    orientation = np.mod(np.rad2deg(np.arctan2(grad_y, grad_x)), 180.0)

    height, width = gray.shape
    n_cells_y = height // cell_size
    n_cells_x = width // cell_size
    if n_cells_y == 0 or n_cells_x == 0:
        raise ValueError(f"Image shape {gray.shape} is smaller than cell_size={cell_size}.")

    crop_h = n_cells_y * cell_size
    crop_w = n_cells_x * cell_size
    mag_crop = magnitude[:crop_h, :crop_w]
    ori_crop = orientation[:crop_h, :crop_w]

    bin_width = 180.0 / float(num_bins)
    shifted = (ori_crop / bin_width) - 0.5
    bin_low = np.floor(shifted).astype(np.int64) % num_bins
    bin_high = (bin_low + 1) % num_bins
    frac_high = (shifted - np.floor(shifted)).astype(np.float32)
    frac_low = np.float32(1.0) - frac_high

    cell_rows = np.repeat(np.arange(n_cells_y, dtype=np.int64), cell_size)[:, None]
    cell_cols = np.repeat(np.arange(n_cells_x, dtype=np.int64), cell_size)[None, :]
    cell_ids = cell_rows * n_cells_x + cell_cols

    num_cells = n_cells_y * n_cells_x
    hist_flat = np.zeros(num_cells * num_bins, dtype=np.float32)

    idx_low = (cell_ids * num_bins + bin_low).ravel()
    idx_high = (cell_ids * num_bins + bin_high).ravel()
    hist_flat += np.bincount(idx_low, weights=(mag_crop * frac_low).ravel(), minlength=hist_flat.size).astype(np.float32)
    hist_flat += np.bincount(idx_high, weights=(mag_crop * frac_high).ravel(), minlength=hist_flat.size).astype(np.float32)

    return hist_flat.reshape(n_cells_y, n_cells_x, num_bins)


def extract_hog_features(
    gray_u8: np.ndarray,
    cell_size: int = 8,
    block_cells: int = 2,
    num_bins: int = 9,
    clip_limit: float = 0.2,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute vectorised L2-Hys block-normalised HOG descriptor."""
    cell_hists = compute_hog_cell_histograms(gray_u8, cell_size=cell_size, num_bins=num_bins)
    n_cy, n_cx, _ = cell_hists.shape
    if n_cy < block_cells or n_cx < block_cells:
        raise ValueError(
            f"Cell grid ({n_cy}, {n_cx}) is smaller than block_cells={block_cells}."
        )

    blocks = sliding_window_view(cell_hists, window_shape=(block_cells, block_cells), axis=(0, 1))
    # sliding_window_view appends window dims at the end: (n_by, n_bx, num_bins, block_y, block_x)
    blocks = np.transpose(blocks, (0, 1, 3, 4, 2))
    n_by, n_bx = blocks.shape[0], blocks.shape[1]
    block_vecs = blocks.reshape(n_by * n_bx, block_cells * block_cells * num_bins).astype(np.float32)

    norms = np.sqrt(np.sum(block_vecs**2, axis=1, keepdims=True) + eps**2)
    normalized = np.minimum(block_vecs / norms, np.float32(clip_limit))
    renorms = np.sqrt(np.sum(normalized**2, axis=1, keepdims=True) + eps**2)
    return (normalized / renorms).ravel().astype(np.float32)


def get_hog_feature_names(
    image_size: int = 128,
    cell_size: int = 8,
    block_cells: int = 2,
    num_bins: int = 9,
) -> list[str]:
    """Return ordered column names matching ``extract_hog_features``."""
    n_cells = image_size // cell_size
    n_blocks = n_cells - block_cells + 1
    names: list[str] = []
    for by in range(n_blocks):
        for bx in range(n_blocks):
            for cy in range(block_cells):
                for cx in range(block_cells):
                    for b in range(num_bins):
                        names.append(f"hog_by{by}bx{bx}_cy{cy}cx{cx}_b{b}")
    return names


def extract_pooled_hog_features(
    gray_u8: np.ndarray,
    cell_size: int = 8,
    num_bins: int = 9,
    pool_grid: tuple[int, int] = (4, 4),
    eps: float = 1e-6,
) -> np.ndarray:
    """Pool HOG cell histograms over a coarse spatial grid and L2-normalise each region."""
    cell_hists = compute_hog_cell_histograms(gray_u8, cell_size=cell_size, num_bins=num_bins)
    n_cy, n_cx, _ = cell_hists.shape
    grid_rows, grid_cols = pool_grid

    pooled: list[np.ndarray] = []
    for row in range(grid_rows):
        y0 = (row * n_cy) // grid_rows
        y1 = max(y0 + 1, ((row + 1) * n_cy) // grid_rows)
        for col in range(grid_cols):
            x0 = (col * n_cx) // grid_cols
            x1 = max(x0 + 1, ((col + 1) * n_cx) // grid_cols)
            vec = cell_hists[y0:y1, x0:x1].sum(axis=(0, 1))
            vec = vec / (np.linalg.norm(vec) + eps)
            pooled.append(vec.astype(np.float32))

    return np.concatenate(pooled).astype(np.float32)


def get_pooled_hog_feature_names(
    num_bins: int = 9,
    pool_grid: tuple[int, int] = (4, 4),
) -> list[str]:
    """Return ordered column names matching ``extract_pooled_hog_features``."""
    grid_rows, grid_cols = pool_grid
    names: list[str] = []
    for row in range(grid_rows):
        for col in range(grid_cols):
            for b in range(num_bins):
                names.append(f"phog_r{row}c{col}_b{b}")
    return names


# ---------------------------------------------------------------------------
# HOG Visualisation, Combined Handcrafted Spec & Table 1.1 Probe
# ---------------------------------------------------------------------------


def render_hog_orientation_map(
    gray_u8: np.ndarray,
    cell_size: int = 8,
    num_bins: int = 9,
) -> np.ndarray:
    """Render a from-scratch edge-orientation glyph image from HOG cell histograms.

    Each bin draws an anti-aliased line segment perpendicular to the gradient direction
    (aligned with the actual edge) with brightness proportional to normalized bin magnitude.
    """
    cell_hists = compute_hog_cell_histograms(gray_u8, cell_size=cell_size, num_bins=num_bins)
    canvas = np.zeros(gray_u8.shape, dtype=np.uint8)
    max_val = float(cell_hists.max())
    if max_val <= 1e-8:
        return canvas

    norm_hists = cell_hists / max_val
    n_cy, n_cx, _ = cell_hists.shape
    half_len = max(2.0, cell_size * 0.45)
    bin_width_rad = np.pi / float(num_bins)

    for cy in range(n_cy):
        center_y = cy * cell_size + cell_size * 0.5
        for cx in range(n_cx):
            center_x = cx * cell_size + cell_size * 0.5
            for b in range(num_bins):
                strength = float(norm_hists[cy, cx, b])
                if strength < 0.05:
                    continue
                # Gradient angle is at bin center; edge direction is perpendicular (+pi/2)
                edge_angle = (b + 0.5) * bin_width_rad + (np.pi * 0.5)
                dx = half_len * np.cos(edge_angle)
                dy = half_len * np.sin(edge_angle)
                pt1 = (int(round(center_x - dx)), int(round(center_y - dy)))
                pt2 = (int(round(center_x + dx)), int(round(center_y + dy)))
                intensity = int(np.clip(round(strength * 255.0), 0, 255))
                cv2.line(canvas, pt1, pt2, color=intensity, thickness=1, lineType=cv2.LINE_AA)

    return canvas


@dataclass(frozen=True)
class HandcraftedParams:
    """Locked hyperparameter bundle for Method 1 handcrafted descriptor extraction."""

    rgb_bins: int = 16
    hue_bins: int = 18
    sat_threshold: int = 30
    lbp_neighbours: int = 8
    lbp_radius: float = 1.0
    lbp_grid: tuple[int, int] = (4, 4)
    glcm_levels: int = 16
    glcm_distances: tuple[int, ...] = (1, 2)
    glcm_angles: tuple[int, ...] = (0, 45, 90, 135)
    hog_cell_size: int = 8
    hog_block_cells: int = 2
    hog_bins: int = 9
    hog_clip: float = 0.2
    pooled_hog_grid: tuple[int, int] = (4, 4)


def _hog_from_cell_hists(
    cell_hists: np.ndarray,
    block_cells: int = 2,
    clip_limit: float = 0.2,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute vectorised L2-Hys block-normalised HOG from precomputed cell histograms."""
    n_cy, n_cx, num_bins = cell_hists.shape
    if n_cy < block_cells or n_cx < block_cells:
        raise ValueError(f"Cell grid ({n_cy}, {n_cx}) is smaller than block_cells={block_cells}.")
    blocks = sliding_window_view(cell_hists, window_shape=(block_cells, block_cells), axis=(0, 1))
    blocks = np.transpose(blocks, (0, 1, 3, 4, 2))
    n_by, n_bx = blocks.shape[0], blocks.shape[1]
    block_vecs = blocks.reshape(n_by * n_bx, block_cells * block_cells * num_bins).astype(np.float32)

    norms = np.sqrt(np.sum(block_vecs**2, axis=1, keepdims=True) + eps**2)
    normalized = np.minimum(block_vecs / norms, np.float32(clip_limit))
    renorms = np.sqrt(np.sum(normalized**2, axis=1, keepdims=True) + eps**2)
    return (normalized / renorms).ravel().astype(np.float32)


def _pooled_hog_from_cell_hists(
    cell_hists: np.ndarray,
    pool_grid: tuple[int, int] = (4, 4),
    eps: float = 1e-6,
) -> np.ndarray:
    """Pool precomputed cell histograms over a coarse spatial grid and L2-normalise."""
    n_cy, n_cx, _ = cell_hists.shape
    grid_rows, grid_cols = pool_grid
    pooled: list[np.ndarray] = []
    for row in range(grid_rows):
        y0 = (row * n_cy) // grid_rows
        y1 = max(y0 + 1, ((row + 1) * n_cy) // grid_rows)
        for col in range(grid_cols):
            x0 = (col * n_cx) // grid_cols
            x1 = max(x0 + 1, ((col + 1) * n_cx) // grid_cols)
            vec = cell_hists[y0:y1, x0:x1].sum(axis=(0, 1))
            vec = vec / (np.linalg.norm(vec) + eps)
            pooled.append(vec.astype(np.float32))
    return np.concatenate(pooled).astype(np.float32)


def extract_all_handcrafted_families(
    rgb_u8: np.ndarray,
    params: HandcraftedParams,
) -> dict[str, np.ndarray]:
    """Extract all 5 handcrafted families plus ``handcrafted_all`` without duplicating work.

    ``handcrafted_all`` concatenates ``[colour, lbp, glcm, pooled_hog]`` so the high-dimensional
    unpooled ``hog`` block does not dominate z-score-standardised distances. Full ``hog`` is
    still returned separately for standalone evaluation in Tables 1.2 and 1.3.
    """
    gray_u8 = rgb_to_gray_u8(rgb_u8)

    colour = extract_colour_features(
        rgb_u8,
        rgb_bins=params.rgb_bins,
        hue_bins=params.hue_bins,
        sat_threshold=params.sat_threshold,
    )
    lbp = extract_lbp_features(
        gray_u8,
        num_neighbours=params.lbp_neighbours,
        radius=params.lbp_radius,
        grid_shape=params.lbp_grid,
    )
    glcm = extract_glcm_features(
        gray_u8,
        num_levels=params.glcm_levels,
        distances=params.glcm_distances,
        angles_deg=params.glcm_angles,
    )

    cell_hists = compute_hog_cell_histograms(
        gray_u8,
        cell_size=params.hog_cell_size,
        num_bins=params.hog_bins,
    )
    hog = _hog_from_cell_hists(
        cell_hists,
        block_cells=params.hog_block_cells,
        clip_limit=params.hog_clip,
    )
    pooled_hog = _pooled_hog_from_cell_hists(
        cell_hists,
        pool_grid=params.pooled_hog_grid,
    )
    handcrafted_all = np.concatenate([colour, lbp, glcm, pooled_hog]).astype(np.float32)

    return {
        "colour": colour,
        "lbp": lbp,
        "glcm": glcm,
        "hog": hog,
        "pooled_hog": pooled_hog,
        "handcrafted_all": handcrafted_all,
    }


def extract_ablation_probe(rgb_u8: np.ndarray) -> np.ndarray:
    """Compact multi-family handcrafted vector used strictly for Table 1.1 preprocessing ablation.

    Total dimension = 90 (Colour) + 170 (Uniform LBP) + 40 (GLCM) + 144 (Pooled HOG) = 444.
    Dimension stays identical across 64x64, 96x96, and 128x128 inputs.
    """
    gray_u8 = rgb_to_gray_u8(rgb_u8)
    colour = extract_colour_features(rgb_u8, rgb_bins=16, hue_bins=18, sat_threshold=30)
    lbp = extract_lbp_features(gray_u8, num_neighbours=8, radius=1.0, grid_shape=(4, 4))
    glcm = extract_glcm_features(gray_u8, num_levels=16, distances=(1, 2), angles_deg=(0, 45, 90, 135))
    phog = extract_pooled_hog_features(gray_u8, cell_size=8, num_bins=9, pool_grid=(4, 4))
    return np.concatenate([colour, lbp, glcm, phog]).astype(np.float32)
