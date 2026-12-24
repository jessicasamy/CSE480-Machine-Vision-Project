"""Hardware profiling, library version logging, and timing helpers (Table 1.5)."""

from __future__ import annotations

import importlib.metadata as md
import platform
import sys
import time
from typing import Any, Callable

import numpy as np
import psutil

_TRACKED_PACKAGES: list[tuple[str, tuple[str, ...]]] = [
    ("numpy", ("numpy",)),
    ("scipy", ("scipy",)),
    ("pandas", ("pandas",)),
    ("scikit-learn", ("scikit-learn",)),
    ("scikit-image", ("scikit-image",)),
    ("opencv-python", ("opencv-python", "opencv-python-headless")),
    ("Pillow", ("Pillow",)),
    ("torch", ("torch",)),
    ("torchvision", ("torchvision",)),
    ("timm", ("timm",)),
    ("mrmr-selection", ("mrmr-selection", "mrmr_selection")),
    ("segmentation-models-pytorch", ("segmentation-models-pytorch", "segmentation_models_pytorch")),
    ("torchmetrics", ("torchmetrics",)),
    ("pycocotools", ("pycocotools",)),
]


def _safe_version(candidates: tuple[str, ...]) -> str:
    for pkg_name in candidates:
        try:
            return md.version(pkg_name)
        except md.PackageNotFoundError:
            continue
    return "not_installed"


def get_library_versions() -> dict[str, str]:
    """Return installed versions for key scientific, CV, and ML libraries."""
    return {label: _safe_version(candidates) for label, candidates in _TRACKED_PACKAGES}


def get_hardware_info() -> dict[str, Any]:
    """Collect runtime hardware and software metadata for honest cost reporting."""
    cuda_available = False
    gpu_name = "none"
    gpu_vram_gb = 0.0

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            gpu_vram_gb = round(props.total_memory / (1024**3), 2)
    except ImportError:
        pass

    return {
        "in_colab": "google.colab" in sys.modules,
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cores_physical": psutil.cpu_count(logical=False),
        "cores_logical": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "libraries": get_library_versions(),
    }


def _sync_cuda_if_needed(sync_cuda: bool) -> None:
    if not sync_cuda:
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


class Timer:
    """Context manager measuring wall-clock elapsed time and process RSS memory."""

    def __init__(self, sync_cuda: bool = False) -> None:
        self.sync_cuda = sync_cuda
        self.elapsed_sec: float = 0.0
        self.rss_mb: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        _sync_cuda_if_needed(self.sync_cuda)
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _sync_cuda_if_needed(self.sync_cuda)
        self.elapsed_sec = time.perf_counter() - self._start
        self.rss_mb = psutil.Process().memory_info().rss / (1024**2)


def timed_median(
    fn: Callable[..., Any],
    *args: Any,
    repeats: int = 3,
    sync_cuda: bool = False,
    **kwargs: Any,
) -> tuple[Any, float]:
    """Run ``fn`` multiple times and return ``(last_result, median_elapsed_sec)``."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    times: list[float] = []
    result: Any = None
    for _ in range(repeats):
        with Timer(sync_cuda=sync_cuda) as t:
            result = fn(*args, **kwargs)
        times.append(t.elapsed_sec)
    return result, float(np.median(times))
