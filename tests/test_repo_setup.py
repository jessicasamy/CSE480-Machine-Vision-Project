"""Unit tests verifying Step 1 repository setup, config, seeding, and Colab dependencies."""

from __future__ import annotations

import random

import numpy as np

from src.config import PROJECT_ROOT, load_config
from src.cost import Timer, get_hardware_info, timed_median
from src.utils import seed_all


def test_required_directories_exist() -> None:
    expected = [
        "src",
        "tests",
        "configs",
        "splits",
        "features",
        "results/tables",
        "results/figures",
        "notebooks",
        "report",
    ]
    for rel in expected:
        assert (PROJECT_ROOT / rel).is_dir(), f"Missing required directory: {rel}"


def test_load_m1_config() -> None:
    cfg = load_config()
    assert cfg["seed"] == 42
    assert cfg["dataset"]["num_classes"] == 37
    assert cfg["dataset"]["val_ratio"] == 0.20
    assert cfg["resize"]["sizes"] == [64, 96, 128, 224]
    assert "drive_project_dir" in cfg["colab"]


def test_seed_all_reproducibility() -> None:
    import torch

    seed_all(42)
    r1 = random.random()
    n1 = np.random.rand(5)
    t1 = torch.rand(5)

    seed_all(42)
    r2 = random.random()
    n2 = np.random.rand(5)
    t2 = torch.rand(5)

    assert r1 == r2
    assert np.allclose(n1, n2)
    assert torch.allclose(t1, t2)


def test_hardware_info_and_timer() -> None:
    info = get_hardware_info()
    for key in ("in_colab", "cpu", "ram_gb", "gpu_name", "libraries"):
        assert key in info, f"Missing key '{key}' in hardware info"
    assert info["ram_gb"] > 0

    with Timer(sync_cuda=False) as timer:
        _ = sum(range(10_000))
    assert timer.elapsed_sec >= 0.0
    assert timer.rss_mb > 0.0

    val, median_s = timed_median(lambda x: x * 2, 21, repeats=3)
    assert val == 42
    assert median_s >= 0.0


def test_critical_cv_dependencies() -> None:
    import cv2
    import timm
    from mrmr import mrmr_classif

    sift = cv2.SIFT_create()
    assert sift is not None
    assert hasattr(timm, "create_model")
    assert callable(mrmr_classif)
