"""Unit tests for Steps 5-8: HOG vis, family bundler, frozen backbone, BoVW, and feature store."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.backbone import extract_backbone_embeddings, load_frozen_transformer
from src.bovw import encode_bovw_dataset, fit_kmeans_vocabulary, subsample_train_descriptors
from src.descriptors import (
    HandcraftedParams,
    extract_all_handcrafted_families,
    render_hog_orientation_map,
)
from src.feature_store import (
    FEATURE_SET_ORDER,
    build_feature_dictionary,
    save_and_validate_feature_dictionary,
    save_feature_matrices,
)
from src.preprocessing import PreprocessingSpec


def test_hog_orientation_visualisation_from_scratch() -> None:
    const_gray = np.full((64, 64), fill_value=120, dtype=np.uint8)
    vis_zero = render_hog_orientation_map(const_gray, cell_size=8, num_bins=9)
    assert vis_zero.shape == const_gray.shape
    assert vis_zero.dtype == np.uint8
    assert np.all(vis_zero == 0)

    rect = np.zeros((64, 64), dtype=np.uint8)
    rect[16:48, 16:48] = 255
    vis_rect = render_hog_orientation_map(rect, cell_size=8, num_bins=9)
    assert vis_rect.shape == rect.shape
    assert int(vis_rect.max()) > 0


def test_extract_all_handcrafted_families_consistency() -> None:
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    params = HandcraftedParams()
    out = extract_all_handcrafted_families(rgb, params)

    expected_keys = {"colour", "lbp", "glcm", "hog", "pooled_hog", "handcrafted_all"}
    assert set(out.keys()) == expected_keys
    for key, vec in out.items():
        assert vec.ndim == 1 and vec.dtype == np.float32
        assert np.all(np.isfinite(vec)), f"Non-finite value in {key}"

    expected_concat = np.concatenate([out["colour"], out["lbp"], out["glcm"], out["pooled_hog"]])
    assert np.allclose(out["handcrafted_all"], expected_concat)


def test_frozen_backbone_extractor_offline() -> None:
    model, info, device = load_frozen_transformer(
        model_name="swin_tiny_patch4_window7_224",
        pretrained=False,
        device="cpu",
    )
    assert info["trainable_params"] == 0
    assert info["total_params"] > 0
    assert info["embedding_dim"] == 768

    rng = np.random.default_rng(13)
    imgs = rng.integers(0, 256, size=(2, 224, 224, 3), dtype=np.uint8)
    emb1, ms1 = extract_backbone_embeddings(imgs, model, info["mean"], info["std"], device=device, batch_size=2)
    emb2, _ = extract_backbone_embeddings(imgs, model, info["mean"], info["std"], device=device, batch_size=2)

    assert emb1.shape == (2, 768)
    assert emb1.dtype == np.float32
    assert np.all(np.isfinite(emb1))
    assert ms1 >= 0.0
    assert np.allclose(emb1, emb2, atol=1e-6)


def test_bovw_pipeline_and_zero_keypoint_handling() -> None:
    rng = np.random.default_rng(99)
    train_desc = [
        rng.normal(size=(12, 128)).astype(np.float32),
        rng.normal(size=(3, 128)).astype(np.float32),
        np.zeros((0, 128), dtype=np.float32),  # zero-keypoint edge case
    ]
    pool = subsample_train_descriptors(train_desc, max_per_image=5, seed=42)
    assert pool.shape == (8, 128)  # 5 + 3 + 0

    vocab, fit_sec = fit_kmeans_vocabulary(pool, vocab_size=4, seed=42, batch_size=8, n_init=2)
    assert vocab.shape == (4, 128)
    assert fit_sec >= 0.0

    hists, enc_ms = encode_bovw_dataset(train_desc, vocab)
    assert hists.shape == (3, 4)
    assert hists.dtype == np.float32
    assert enc_ms >= 0.0
    assert np.isclose(float(hists[0].sum()), 1.0, atol=1e-5)
    assert np.isclose(float(hists[1].sum()), 1.0, atol=1e-5)
    assert np.all(hists[2] == 0.0)


def test_feature_store_and_json_dictionary_schema(tmp_path: Path) -> None:
    params = HandcraftedParams()
    spec = PreprocessingSpec(
        name="baseline_128",
        description="Resize 128x128 only",
        changed_factor="baseline",
        size=128,
        resize_policy="direct",
    )
    bb_meta = {
        "model_name": "swin_tiny_patch4_window7_224",
        "weights_tag": "test_tag",
        "embedding_dim": 8,
        "input_size": 224,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "pooling": "global_average_pool",
    }
    vocab_size = 6

    n_map = {"train": 4, "val": 2, "test": 3}
    labels = {s: np.zeros(n, dtype=np.int64) for s, n in n_map.items()}
    rng = np.random.default_rng(5)

    def _mat(n_rows: int, n_cols: int) -> np.ndarray:
        return rng.normal(size=(n_rows, n_cols)).astype(np.float32)

    colour_d, lbp_d, glcm_d, hog_d, phog_d = 90, 170, 40, 8100, 144
    matrices = {
        "colour": {s: _mat(n, colour_d) for s, n in n_map.items()},
        "lbp": {s: _mat(n, lbp_d) for s, n in n_map.items()},
        "glcm": {s: _mat(n, glcm_d) for s, n in n_map.items()},
        "hog": {s: _mat(n, hog_d) for s, n in n_map.items()},
        "pooled_hog": {s: _mat(n, phog_d) for s, n in n_map.items()},
        "backbone": {s: _mat(n, bb_meta["embedding_dim"]) for s, n in n_map.items()},
        "bovw": {s: _mat(n, vocab_size) for s, n in n_map.items()},
    }
    matrices["handcrafted_all"] = {
        s: np.hstack([matrices["colour"][s], matrices["lbp"][s], matrices["glcm"][s], matrices["pooled_hog"][s]])
        for s in n_map
    }
    matrices["ALL"] = {
        s: np.hstack([matrices["handcrafted_all"][s], matrices["backbone"][s], matrices["bovw"][s]])
        for s in n_map
    }
    assert set(matrices.keys()) == set(FEATURE_SET_ORDER)

    save_feature_matrices(tmp_path, matrices, labels)
    dictionary = build_feature_dictionary(
        handcrafted_params=params,
        preproc_spec=spec,
        backbone_meta=bb_meta,
        bovw_vocab_size=vocab_size,
        bovw_input_size=224,
        extraction_timings_ms={"colour": 0.1},
    )
    dict_path = save_and_validate_feature_dictionary(tmp_path, dictionary)
    assert dict_path.is_file()
    expected_total = colour_d + lbp_d + glcm_d + phog_d + bb_meta["embedding_dim"] + vocab_size
    assert len(dictionary["columns"]) == expected_total
