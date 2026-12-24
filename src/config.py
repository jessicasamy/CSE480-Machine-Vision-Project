"""Central configuration loading and path resolution helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_M1_CONFIG: Path = PROJECT_ROOT / "configs" / "m1.yaml"


def load_config(path: str | Path = DEFAULT_M1_CONFIG) -> dict[str, Any]:
    """Load a YAML configuration file safely using UTF-8 encoding."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config file {cfg_path}, got {type(data).__name__}.")
    return data


def resolve_path(rel_or_abs: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path relative to ``base_dir`` (defaults to ``PROJECT_ROOT``)."""
    target = Path(rel_or_abs)
    if target.is_absolute():
        return target
    root = PROJECT_ROOT if base_dir is None else Path(base_dir)
    return root / target
