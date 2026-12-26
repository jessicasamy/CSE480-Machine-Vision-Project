"""Fine-tuning helpers for Milestone 2: three ImageNet-pretrained classifiers.

Implements:
- Builders for the three architectures compared in Table 2.1:
  * ``resnet50`` (CNN, torchvision, ImageNet-1K V2 weights)
  * ``swin_t`` (transformer, torchvision, ImageNet-1K V1 weights)
  * ``convnext_tiny`` (modern CNN, torchvision, ImageNet-1K V1 weights)
- Shared classification head / dropout injection and per-model freeze policies
  (``head_only``, ``partial``, ``full``).
- Shared 224x224 augmentation pipeline, dataset wrapper, and evaluation metrics
  (accuracy, macro-F1, 37x37 confusion matrix).
- A resumable, AMP-enabled fine-tuning loop with cosine LR (optional warmup),
  AdamW, label-smoothed cross-entropy, and early stopping on VAL accuracy.
- Deterministic random-search samplers for the per-model comparison trials and
  for the >=5-hyperparameter random search on the best classifier (Table 2.4).
- Model size, parameter count, and inference latency measurement helpers.

All decisions are made strictly on VAL; TEST is only evaluated once with the
selected checkpoint for each chosen configuration.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.utils import seed_all

# ---------------------------------------------------------------------------
# Architecture registry and shared training protocol constants
# ---------------------------------------------------------------------------
IMAGE_SIZE: int = 224
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

CLASSIFIER_SPECS: dict[str, dict[str, Any]] = {
    "resnet50": {
        "display_name": "ResNet-50",
        "family": "CNN",
        "weights_tag": "IMAGENET1K_V2",
        "head_attr": "fc",
        "partial_unfreeze_last_groups": 3,
        "description": "ResNet-50 (torchvision, ImageNet-1K V2)",
    },
    "swin_t": {
        "display_name": "Swin-Tiny",
        "family": "Transformer",
        "weights_tag": "IMAGENET1K_V1",
        "head_attr": "head",
        "partial_unfreeze_last_groups": 3,
        "description": "Swin-Tiny (torchvision, ImageNet-1K V1)",
    },
    "convnext_tiny": {
        "display_name": "ConvNeXt-Tiny",
        "family": "Modern CNN",
        "weights_tag": "IMAGENET1K_V1",
        "head_attr": "classifier",
        "partial_unfreeze_last_groups": 4,
        "description": "ConvNeXt-Tiny (torchvision, ImageNet-1K V1)",
    },
}
MODEL_ORDER: tuple[str, ...] = ("resnet50", "swin_t", "convnext_tiny")
FREEZE_MODES: tuple[str, ...] = ("head_only", "partial", "full")

# Shared protocol for the three-model comparison (same for every architecture).
SHARED_PROTOCOL: dict[str, Any] = {
    "num_classes": 37,
    "image_size": IMAGE_SIZE,
    "epochs": 10,
    "batch_size": 32,
    "label_smoothing": 0.1,
    "dropout": 0.1,
    "patience": 3,
    "min_delta": 0.0,
    "num_workers": 2,
    "amp": True,
    "optimizer": "AdamW",
    "loss": "CrossEntropyLoss(label_smoothing=0.1)",
    "early_stopping": "VAL accuracy, patience=3 epochs, restore best VAL checkpoint",
}

# Augmentation presets used for TRAIN (same preset across all three models).
AUG_SPECS: dict[str, dict[str, Any]] = {
    "mild": {
        "scale": (0.80, 1.0),
        "ratio": (0.90, 1.11),
        "hflip": 0.5,
        "jitter": 0.10,
        "saturation": 0.10,
    },
    "moderate": {
        "scale": (0.65, 1.0),
        "ratio": (0.85, 1.18),
        "hflip": 0.5,
        "jitter": 0.25,
        "saturation": 0.20,
    },
    "strong": {
        "scale": (0.50, 1.0),
        "ratio": (0.75, 1.33),
        "hflip": 0.5,
        "jitter": 0.40,
        "saturation": 0.35,
    },
}

# Per-model comparison stage: at most 8 trials per model. Only LR, weight decay
# and warmup length vary; augmentation, loss, optimizer, epoch budget, batch
# size, dropout, freeze policy and early stopping stay identical for all three.
COMPARISON_SEARCH_SPACE: dict[str, dict[str, Any]] = {
    "lr": {"type": "log_uniform", "low": 1e-5, "high": 1e-3},
    "weight_decay": {"type": "log_uniform", "low": 1e-5, "high": 1e-2},
    "warmup_epochs": {"type": "choice", "values": [0, 1]},
}

# Best-model random search stage (Table 2.4): >= 5 hyperparameters, <= 30 trials.
RANDOM_SEARCH_SPACE: dict[str, dict[str, Any]] = {
    "lr": {"type": "log_uniform", "low": 1e-5, "high": 3e-3},
    "weight_decay": {"type": "log_uniform", "low": 1e-6, "high": 1e-2},
    "dropout": {"type": "uniform", "low": 0.0, "high": 0.5},
    "label_smoothing": {"type": "uniform", "low": 0.0, "high": 0.15},
    "aug_strength": {"type": "choice", "values": ["mild", "moderate", "strong"]},
    "freeze_mode": {"type": "choice", "values": ["head_only", "partial", "full"]},
    "warmup_epochs": {"type": "choice", "values": [0, 1, 2]},
}

TRIAL_DEFAULTS: dict[str, Any] = {
    "num_classes": 37,
    "dropout": 0.1,
    "freeze_mode": "partial",
    "aug_strength": "moderate",
    "epochs": 10,
    "batch_size": 32,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "label_smoothing": 0.1,
    "warmup_epochs": 0,
    "patience": 3,
    "min_delta": 0.0,
    "num_workers": 2,
    "seed": 42,
    "amp": True,
    "resume": True,
}


# ---------------------------------------------------------------------------
# Model construction, heads and freeze policies
# ---------------------------------------------------------------------------
def _make_head(in_features: int, num_classes: int, dropout: float) -> nn.Module:
    """Build a linear classification head with optional dropout before it."""
    linear = nn.Linear(int(in_features), int(num_classes))
    if dropout and float(dropout) > 0.0:
        return nn.Sequential(nn.Dropout(p=float(dropout)), linear)
    return linear


def _replace_classification_head(model: nn.Module, model_name: str, num_classes: int, dropout: float) -> None:
    """Replace the torchvision classifier head so it outputs ``num_classes`` logits."""
    if model_name == "resnet50":
        in_features = int(model.fc.in_features)
        model.fc = _make_head(in_features, num_classes, dropout)
    elif model_name == "swin_t":
        in_features = int(model.head.in_features)
        model.head = _make_head(in_features, num_classes, dropout)
    elif model_name == "convnext_tiny":
        # torchvision ConvNeXt classifier: [LayerNorm2d, Flatten, Linear]
        in_features = int(model.classifier[-1].in_features)
        model.classifier[-1] = _make_head(in_features, num_classes, dropout)
    else:
        raise ValueError(f"Unknown model_name '{model_name}'. Expected one of {MODEL_ORDER}.")


def get_module_groups(model: nn.Module, model_name: str) -> list[tuple[str, list[nn.Module]]]:
    """Return ordered freeze-able module groups for a supported architecture.

    Each group is a list of modules that are frozen/unfrozen together. The last
    group is always the classification head.
    """
    if model_name == "resnet50":
        return [
            ("stem", [model.conv1, model.bn1]),
            ("layer1", [model.layer1]),
            ("layer2", [model.layer2]),
            ("layer3", [model.layer3]),
            ("layer4", [model.layer4]),
            ("head", [model.fc]),
        ]
    if model_name == "swin_t":
        # torchvision Swin: features = [patch_embed, stage1, downsample1, ..., stage4];
        # final LayerNorm (`norm`) and `head` live outside `features`.
        groups = [(f"features.{name}", [child]) for name, child in model.features.named_children()]
        groups.append(("norm", [model.norm]))
        groups.append(("head", [model.head]))
        return groups
    if model_name == "convnext_tiny":
        # torchvision ConvNeXt: features = [stem, stage1, downsample1, ..., stage4];
        # classifier = [LayerNorm2d, Flatten, Linear].
        groups = [(f"features.{name}", [child]) for name, child in model.features.named_children()]
        groups.append(("head", [model.classifier]))
        return groups
    raise ValueError(f"Unknown model_name '{model_name}'. Expected one of {MODEL_ORDER}.")


def configure_trainable_parameters(
    model: nn.Module,
    model_name: str,
    freeze_mode: str = "partial",
) -> dict[str, Any]:
    """Freeze/unfreeze module groups according to ``freeze_mode``.

    - ``head_only``: only the classification head is trainable.
    - ``partial``: early groups are frozen and the last
      ``partial_unfreeze_last_groups`` groups (last stages + head) are trainable.
    - ``full``: every parameter is trainable.

    Returns metadata including frozen/trainable group names and parameter counts.
    """
    if freeze_mode not in FREEZE_MODES:
        raise ValueError(f"Unknown freeze_mode '{freeze_mode}'. Expected one of {FREEZE_MODES}.")
    groups = get_module_groups(model, model_name)
    group_names = [name for name, _ in groups]

    if freeze_mode == "full":
        trainable_names = set(group_names)
    elif freeze_mode == "head_only":
        trainable_names = {group_names[-1]}
    else:
        keep = int(CLASSIFIER_SPECS[model_name]["partial_unfreeze_last_groups"])
        trainable_names = set(group_names[-keep:])

    for param in model.parameters():
        param.requires_grad_(False)
    for group_name, modules in groups:
        if group_name not in trainable_names:
            continue
        for module in modules:
            for param in module.parameters():
                param.requires_grad_(True)

    total_params, trainable_params = count_parameters(model)
    return {
        "freeze_mode": freeze_mode,
        "groups": group_names,
        "frozen_groups": [name for name in group_names if name not in trainable_names],
        "trainable_groups": [name for name in group_names if name in trainable_names],
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": total_params - trainable_params,
    }


def set_frozen_groups_eval(model: nn.Module, model_name: str, frozen_group_names: Sequence[str]) -> None:
    """Keep frozen groups (e.g. BatchNorm running stats and Dropout) in eval mode."""
    frozen = set(frozen_group_names)
    if not frozen:
        return
    for group_name, modules in get_module_groups(model, model_name):
        if group_name in frozen:
            for module in modules:
                module.eval()


def build_pretrained_classifier(
    model_name: str,
    num_classes: int = 37,
    dropout: float = 0.1,
    freeze_mode: str = "partial",
    pretrained: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Instantiate a torchvision ImageNet-pretrained classifier with a 37-way head.

    Parameters
    ----------
    model_name:
        One of ``resnet50``, ``swin_t``, ``convnext_tiny``.
    pretrained:
        When True, downloads/loads the ImageNet weights recorded in
        ``CLASSIFIER_SPECS``. Set False when restoring a local fine-tuned
        checkpoint (avoids re-downloading pretrained weights).
    freeze_mode:
        One of ``head_only``, ``partial``, ``full``.

    Returns
    -------
    ``(model, metadata)`` where metadata records the parameter counts, freeze
    groups, weights tag, and model size.
    """
    if model_name not in CLASSIFIER_SPECS:
        raise ValueError(f"Unknown model_name '{model_name}'. Expected one of {MODEL_ORDER}.")

    import torchvision

    spec = CLASSIFIER_SPECS[model_name]
    weights = spec["weights_tag"] if pretrained else None
    model = torchvision.models.get_model(model_name, weights=weights)
    _replace_classification_head(model, model_name, num_classes=num_classes, dropout=dropout)
    freeze_info = configure_trainable_parameters(model, model_name, freeze_mode=freeze_mode)
    metadata: dict[str, Any] = {
        "model_name": model_name,
        "display_name": spec["display_name"],
        "family": spec["family"],
        "weights_tag": spec["weights_tag"] if pretrained else "local_checkpoint_or_random_init",
        "num_classes": int(num_classes),
        "dropout": float(dropout),
        "model_size_mb": state_dict_size_mb(model),
        **freeze_info,
    }
    return model, metadata


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(total_params, trainable_params)`` for a module."""
    total = int(sum(p.numel() for p in model.parameters()))
    trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return total, trainable


def state_dict_size_mb(model: nn.Module) -> float:
    """Size in MiB of all tensor buffers/parameters stored in ``model.state_dict()``."""
    total_bytes = 0
    for tensor in model.state_dict().values():
        if torch.is_tensor(tensor):
            total_bytes += int(tensor.numel() * tensor.element_size())
    return float(total_bytes) / (1024.0**2)


def checkpoint_size_mb(path: str | Path) -> float:
    """Size in MiB of a saved checkpoint file."""
    p = Path(path)
    return float(p.stat().st_size) / (1024.0**2) if p.is_file() else float("nan")


def load_trial_model(trial_dir: str | Path, device: str | torch.device) -> tuple[nn.Module, dict[str, Any], dict[str, Any]]:
    """Load the best VAL checkpoint of a trial and return ``(model, config, checkpoint)``."""
    best_path = Path(trial_dir) / "best.pt"
    if not best_path.is_file():
        raise FileNotFoundError(f"No best checkpoint found at {best_path}.")
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    config = dict(ckpt["config"])
    model, _ = build_pretrained_classifier(
        model_name=config["model_name"],
        num_classes=int(config.get("num_classes", 37)),
        dropout=float(config.get("dropout", 0.0)),
        freeze_mode=config.get("freeze_mode", "partial"),
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, config, ckpt


# ---------------------------------------------------------------------------
# Datasets, transforms and loaders
# ---------------------------------------------------------------------------
def build_transforms(train: bool, aug_strength: str = "moderate") -> Any:
    """Return the shared torchvision transform pipeline for uint8 CHW tensors."""
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import v2 as T

    normalize = [T.ToDtype(torch.float32, scale=True), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    if not train:
        return T.Compose(normalize)

    if aug_strength not in AUG_SPECS:
        raise ValueError(f"Unknown aug_strength '{aug_strength}'. Expected one of {sorted(AUG_SPECS)}.")
    spec = AUG_SPECS[aug_strength]
    ops: list[Any] = [
        T.RandomResizedCrop(
            IMAGE_SIZE,
            scale=tuple(spec["scale"]),
            ratio=tuple(spec["ratio"]),
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
    ]
    if float(spec["hflip"]) > 0.0:
        ops.append(T.RandomHorizontalFlip(p=float(spec["hflip"])))
    if float(spec["jitter"]) > 0.0:
        ops.append(
            T.ColorJitter(
                brightness=float(spec["jitter"]),
                contrast=float(spec["jitter"]),
                saturation=float(spec["saturation"]),
            )
        )
    ops.extend(normalize)
    return T.Compose(ops)


class PetClassificationDataset(Dataset):
    """Map-style dataset over cached uint8 ``(N, 224, 224, 3)`` arrays."""

    def __init__(self, images_u8: np.ndarray, labels: np.ndarray, transform: Any = None) -> None:
        images = np.asarray(images_u8)
        targets = np.asarray(labels, dtype=np.int64)
        if images.ndim != 4 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError(
                f"Expected images of shape (N, {IMAGE_SIZE}, {IMAGE_SIZE}, 3), got {images.shape}."
            )
        if images.dtype != np.uint8:
            raise ValueError(f"Expected uint8 images, got dtype {images.dtype}.")
        if targets.ndim != 1 or targets.shape[0] != images.shape[0]:
            raise ValueError(
                f"Expected labels of shape ({images.shape[0]},), got {targets.shape}."
            )
        self.images_u8 = images
        self.labels = targets
        self.transform = transform

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = torch.from_numpy(np.ascontiguousarray(self.images_u8[index])).permute(2, 0, 1)  # uint8 CHW
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloader(
    images_u8: np.ndarray,
    labels: np.ndarray,
    *,
    train: bool,
    aug_strength: str = "moderate",
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
) -> DataLoader:
    """Build a deterministic DataLoader for one split."""
    dataset = PetClassificationDataset(images_u8, labels, transform=build_transforms(train=train, aug_strength=aug_strength))
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(train),
        num_workers=int(num_workers),
        pin_memory=bool(torch.cuda.is_available()),
        drop_last=False,
        persistent_workers=bool(int(num_workers) > 0),
        worker_init_fn=_seed_worker if int(num_workers) > 0 else None,
        generator=generator,
    )
    return loader


# ---------------------------------------------------------------------------
# Metrics and prediction helpers
# ---------------------------------------------------------------------------
def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 37,
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, and ``(num_classes, num_classes)`` confusion matrix."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape or yt.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {yt.shape} and {yp.shape}.")
    if yt.size == 0:
        raise ValueError("Cannot compute metrics on empty predictions.")

    confusion = np.zeros((int(num_classes), int(num_classes)), dtype=np.int64)
    np.add.at(confusion, (yt, yp), 1)
    accuracy = float(np.mean(yt == yp))

    tp = np.diag(confusion).astype(np.float64)
    fp = confusion.sum(axis=0).astype(np.float64) - tp
    fn = confusion.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    per_class_f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    macro_f1 = float(np.mean(per_class_f1))
    return {"accuracy": accuracy, "macro_f1": macro_f1, "confusion_matrix": confusion}


@torch.no_grad()
def predict_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device,
    amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference and return ``(y_true, y_pred, y_prob)`` NumPy arrays."""
    device_obj = torch.device(device)
    amp_enabled = bool(amp and device_obj.type == "cuda")
    model.eval()
    all_labels: list[torch.Tensor] = []
    all_logits: list[torch.Tensor] = []
    for images, labels in loader:
        images = images.to(device_obj, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(images)
        all_logits.append(logits.detach().float().cpu())
        all_labels.append(labels.detach().cpu().long())
    labels_t = torch.cat(all_labels, dim=0)
    logits_t = torch.cat(all_logits, dim=0)
    probs_t = torch.softmax(logits_t, dim=1)
    preds_t = logits_t.argmax(dim=1)
    return labels_t.numpy(), preds_t.numpy(), probs_t.numpy()


def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device,
    num_classes: int = 37,
    loss_fn: nn.Module | None = None,
    amp: bool = True,
) -> dict[str, Any]:
    """Evaluate a classifier: accuracy, macro-F1, confusion matrix, optional loss."""
    device_obj = torch.device(device)
    amp_enabled = bool(amp and device_obj.type == "cuda")
    model.eval()
    all_labels: list[torch.Tensor] = []
    all_logits: list[torch.Tensor] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device_obj, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(images)
            all_logits.append(logits.detach().float().cpu())
            all_labels.append(labels.detach().cpu().long())

    labels_t = torch.cat(all_labels, dim=0)
    logits_t = torch.cat(all_logits, dim=0)
    preds = logits_t.argmax(dim=1).numpy()
    metrics = compute_classification_metrics(labels_t.numpy(), preds, num_classes=num_classes)
    metrics["n_samples"] = int(labels_t.numel())
    if loss_fn is not None:
        metrics["loss"] = float(loss_fn(logits_t, labels_t).item())
    return metrics


def measure_inference_ms(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device,
    amp: bool = True,
    warmup_batches: int = 2,
) -> dict[str, float]:
    """Measure end-to-end inference latency (data loading + forward) in ms/image.

    Runs a short warmup pass, then times one full pass over ``loader`` with CUDA
    synchronisation so the measurement reflects real batched deployment latency.
    """
    device_obj = torch.device(device)
    amp_enabled = bool(amp and device_obj.type == "cuda")
    model.eval()

    with torch.inference_mode():
        for batch_idx, (images, _) in enumerate(loader):
            if batch_idx >= int(warmup_batches):
                break
            images = images.to(device_obj, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                _ = model(images)
        if device_obj.type == "cuda":
            torch.cuda.synchronize(device_obj)
        start = time.perf_counter()
        n_images = 0
        for images, _ in loader:
            images = images.to(device_obj, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                _ = model(images)
            n_images += int(images.size(0))
        if device_obj.type == "cuda":
            torch.cuda.synchronize(device_obj)
        elapsed = time.perf_counter() - start

    n = max(int(n_images), 1)
    return {
        "elapsed_sec": float(elapsed),
        "n_images": int(n_images),
        "ms_per_image": float(elapsed * 1000.0 / n),
    }


# ---------------------------------------------------------------------------
# Random search sampling
# ---------------------------------------------------------------------------
def sample_random_trials(search_space: dict[str, dict[str, Any]], n_trials: int, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically sample ``n_trials`` configurations from a search space.

    Supported parameter specs:
    - ``{"type": "log_uniform", "low": ..., "high": ...}``
    - ``{"type": "uniform", "low": ..., "high": ...}``
    - ``{"type": "choice", "values": [...]}``
    """
    n = int(n_trials)
    if n < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}.")
    if not search_space:
        raise ValueError("search_space must contain at least one hyperparameter.")

    rng = np.random.default_rng(int(seed))
    configs: list[dict[str, Any]] = []
    for _ in range(n):
        cfg: dict[str, Any] = {}
        for name, spec in search_space.items():
            kind = spec.get("type")
            if kind == "log_uniform":
                low, high = float(spec["low"]), float(spec["high"])
                if low <= 0.0 or high <= low:
                    raise ValueError(f"Invalid log_uniform bounds for '{name}': {low}, {high}.")
                value = float(math.exp(rng.uniform(math.log(low), math.log(high))))
                cfg[name] = float(f"{value:.6g}")
            elif kind == "uniform":
                low, high = float(spec["low"]), float(spec["high"])
                if high < low:
                    raise ValueError(f"Invalid uniform bounds for '{name}': {low}, {high}.")
                cfg[name] = float(f"{rng.uniform(low, high):.4f}")
            elif kind == "choice":
                values = list(spec["values"])
                if not values:
                    raise ValueError(f"Empty choice list for '{name}'.")
                idx = int(rng.integers(0, len(values)))
                cfg[name] = values[idx]
            else:
                raise ValueError(f"Unknown search-space type '{kind}' for '{name}'.")
        configs.append(cfg)
    return configs


def normalize_trial_config(config: dict[str, Any]) -> dict[str, Any]:
    """Merge a trial config with defaults and validate key fields."""
    merged = {**TRIAL_DEFAULTS, **dict(config)}
    model_name = merged.get("model_name")
    if model_name not in CLASSIFIER_SPECS:
        raise ValueError(f"Unknown model_name '{model_name}'. Expected one of {MODEL_ORDER}.")
    if merged["aug_strength"] not in AUG_SPECS:
        raise ValueError(f"Unknown aug_strength '{merged['aug_strength']}'. Expected one of {sorted(AUG_SPECS)}.")
    if merged["freeze_mode"] not in FREEZE_MODES:
        raise ValueError(f"Unknown freeze_mode '{merged['freeze_mode']}'. Expected one of {FREEZE_MODES}.")
    if int(merged["epochs"]) < 1:
        raise ValueError("epochs must be >= 1.")
    if float(merged["lr"]) <= 0.0:
        raise ValueError("lr must be > 0.")
    return merged


# ---------------------------------------------------------------------------
# Scheduler and resumable training loop
# ---------------------------------------------------------------------------
def _lr_lambda(epoch: int, epochs: int, warmup_epochs: int, min_lr_ratio: float = 0.01) -> float:
    """Linear warmup from 0.1x LR, followed by cosine decay to ``min_lr_ratio`` x LR."""
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return 0.1 + 0.9 * float(epoch) / float(warmup_epochs)
    span = max(1, int(epochs) - int(warmup_epochs))
    progress = float(epoch - int(warmup_epochs)) / float(span)
    progress = min(1.0, max(0.0, progress))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _build_scheduler(optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int) -> torch.optim.lr_scheduler.LambdaLR:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: _lr_lambda(epoch, epochs=epochs, warmup_epochs=warmup_epochs),
    )


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    scaler: Any,
    device: torch.device,
    amp_enabled: bool,
    model_name: str,
    frozen_groups: Sequence[str],
    num_classes: int,
) -> dict[str, float]:
    model.train()
    set_frozen_groups_eval(model, model_name, frozen_groups)
    total_loss = 0.0
    n_samples = 0
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(images)
            loss = loss_fn(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        batch_size = int(labels.size(0))
        total_loss += float(loss.detach().float().item()) * batch_size
        n_samples += batch_size
        y_true.append(labels.detach().cpu().numpy())
        y_pred.append(logits.detach().argmax(dim=1).cpu().numpy())
    metrics = compute_classification_metrics(
        np.concatenate(y_true), np.concatenate(y_pred), num_classes=num_classes
    )
    return {
        "loss": total_loss / max(n_samples, 1),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
    }


def _history_to_csv(history: list[dict[str, Any]], path: Path) -> None:
    header = [
        "epoch",
        "lr",
        "train_loss",
        "train_accuracy",
        "train_macro_f1",
        "val_loss",
        "val_accuracy",
        "val_macro_f1",
        "epoch_time_sec",
        "is_best",
    ]
    lines = [",".join(header)]
    for row in history:
        lines.append(
            ",".join(
                str(row.get(col, "")) for col in header
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _json_write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def train_classifier_trial(
    config: dict[str, Any],
    train_images_u8: np.ndarray,
    train_labels: np.ndarray,
    val_images_u8: np.ndarray,
    val_labels: np.ndarray,
    trial_dir: str | Path,
    device: str | torch.device,
    resume: bool = True,
) -> dict[str, Any]:
    """Fine-tune one trial and persist best/last checkpoints plus history.

    Checkpoint directory layout (``trial_dir``):
    - ``best.pt``: weights + config + best epoch/VAL metrics (selected on VAL accuracy)
    - ``last.pt``: resumable state (model/optimizer/scheduler/scaler/history/counters)
    - ``history.csv``: one row per completed epoch
    - ``meta.json``: config + final summary (``completed=True`` when finished)

    The training recipe is shared for all trials: AdamW, label-smoothed
    cross-entropy, optional linear warmup + cosine decay, AMP on CUDA, and early
    stopping on VAL accuracy with patience ``config['patience']``.
    """
    cfg = normalize_trial_config(config)
    cfg["model_name"] = str(cfg["model_name"])
    trial_path = Path(trial_dir)
    trial_path.mkdir(parents=True, exist_ok=True)
    best_path = trial_path / "best.pt"
    last_path = trial_path / "last.pt"
    history_path = trial_path / "history.csv"
    meta_path = trial_path / "meta.json"

    if resume and meta_path.is_file():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = None
        if existing and existing.get("completed"):
            return existing

    device_obj = torch.device(device)
    seed = int(cfg["seed"])
    seed_all(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    amp_enabled = bool(cfg["amp"] and device_obj.type == "cuda")
    model, model_meta = build_pretrained_classifier(
        model_name=cfg["model_name"],
        num_classes=int(cfg["num_classes"]),
        dropout=float(cfg["dropout"]),
        freeze_mode=cfg["freeze_mode"],
        pretrained=True,
    )
    model.to(device_obj)
    frozen_groups = list(model_meta["frozen_groups"])

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters after applying freeze policy.")
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = _build_scheduler(optimizer, epochs=int(cfg["epochs"]), warmup_epochs=int(cfg["warmup_epochs"]))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=float(cfg["label_smoothing"]))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    train_loader = build_dataloader(
        train_images_u8,
        train_labels,
        train=True,
        aug_strength=cfg["aug_strength"],
        batch_size=int(cfg["batch_size"]),
        num_workers=int(cfg["num_workers"]),
        seed=seed,
    )
    val_loader = build_dataloader(
        val_images_u8,
        val_labels,
        train=False,
        aug_strength=cfg["aug_strength"],
        batch_size=int(cfg["batch_size"]),
        num_workers=int(cfg["num_workers"]),
        seed=seed,
    )

    start_epoch = 0
    epoch = 0
    history: list[dict[str, Any]] = []
    best_val_accuracy = -1.0
    best_val_macro_f1 = 0.0
    best_val_loss = float("nan")
    best_epoch = 0
    epochs_without_improve = 0
    total_train_time_sec = 0.0
    stopped_early = False

    if resume and last_path.is_file():
        state = torch.load(last_path, map_location=device_obj, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if state.get("scaler_state_dict") is not None:
            scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch = int(state.get("epoch", 0))
        epoch = start_epoch
        history = list(state.get("history", []))
        best_val_accuracy = float(state.get("best_val_accuracy", -1.0))
        best_val_macro_f1 = float(state.get("best_val_macro_f1", 0.0))
        best_val_loss = float(state.get("best_val_loss", float("nan")))
        best_epoch = int(state.get("best_epoch", 0))
        epochs_without_improve = int(state.get("epochs_without_improve", 0))
        total_train_time_sec = float(state.get("total_train_time_sec", 0.0))
        stopped_early = bool(state.get("stopped_early", False)) or (epochs_without_improve >= int(cfg["patience"]))
        print(
            f"Resumed {trial_path.name} from epoch {start_epoch}/{cfg['epochs']} "
            f"(best VAL acc so far: {best_val_accuracy:.4f})"
        )

    while epoch < int(cfg["epochs"]) and not stopped_early:
        lr_used = float(optimizer.param_groups[0]["lr"])
        t0 = time.perf_counter()
        train_stats = _train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            scaler,
            device_obj,
            amp_enabled,
            cfg["model_name"],
            frozen_groups,
            int(cfg["num_classes"]),
        )
        val_stats = evaluate_classifier(
            model,
            val_loader,
            device_obj,
            num_classes=int(cfg["num_classes"]),
            loss_fn=loss_fn,
            amp=amp_enabled,
        )
        epoch_time = time.perf_counter() - t0
        total_train_time_sec += epoch_time
        epoch += 1

        val_acc = float(val_stats["accuracy"])
        val_f1 = float(val_stats["macro_f1"])
        improved = (val_acc > best_val_accuracy + float(cfg["min_delta"])) or (
            abs(val_acc - best_val_accuracy) <= 1e-12 and val_f1 > best_val_macro_f1
        )
        if improved:
            best_val_accuracy = val_acc
            best_val_macro_f1 = val_f1
            best_val_loss = float(val_stats.get("loss", float("nan")))
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(
                {
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "config": cfg,
                    "epoch": epoch,
                    "val_accuracy": val_acc,
                    "val_macro_f1": val_f1,
                    "val_loss": best_val_loss,
                },
                best_path,
            )
        else:
            epochs_without_improve += 1

        history.append(
            {
                "epoch": epoch,
                "lr": lr_used,
                "train_loss": round(float(train_stats["loss"]), 6),
                "train_accuracy": round(float(train_stats["accuracy"]), 6),
                "train_macro_f1": round(float(train_stats["macro_f1"]), 6),
                "val_loss": round(float(val_stats.get("loss", float("nan"))), 6),
                "val_accuracy": round(val_acc, 6),
                "val_macro_f1": round(val_f1, 6),
                "epoch_time_sec": round(float(epoch_time), 3),
                "is_best": bool(improved),
            }
        )
        scheduler.step()

        if epochs_without_improve >= int(cfg["patience"]):
            stopped_early = True

        _history_to_csv(history, history_path)
        torch.save(
            {
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "epoch": epoch,
                "history": history,
                "best_val_accuracy": best_val_accuracy,
                "best_val_macro_f1": best_val_macro_f1,
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "epochs_without_improve": epochs_without_improve,
                "total_train_time_sec": total_train_time_sec,
                "stopped_early": stopped_early,
            },
            last_path,
        )
        print(
            f"[{trial_path.name}] epoch {epoch}/{cfg['epochs']} | "
            f"train loss {train_stats['loss']:.4f} acc {train_stats['accuracy']:.4f} | "
            f"VAL loss {val_stats.get('loss', float('nan')):.4f} acc {val_acc:.4f} F1 {val_f1:.4f} "
            f"| {epoch_time:.1f}s"
        )
        _json_write(
            meta_path,
            {
                **cfg,
                "model_meta": {k: v for k, v in model_meta.items() if k not in ("frozen_groups", "trainable_groups", "groups")},
                "completed": False,
                "epochs_run": epoch,
                "best_epoch": best_epoch,
                "best_val_accuracy": best_val_accuracy,
                "best_val_macro_f1": best_val_macro_f1,
                "best_val_loss": best_val_loss,
                "stopped_early": stopped_early,
                "train_time_sec": total_train_time_sec,
                "checkpoint_path": str(best_path),
            },
        )

    # Ensure best.pt exists when resuming a state that already had early-stopped.
    if not best_path.is_file() and epoch > 0:
        torch.save(
            {
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": cfg,
                "epoch": epoch,
                "val_accuracy": best_val_accuracy,
                "val_macro_f1": best_val_macro_f1,
                "val_loss": best_val_loss,
            },
            best_path,
        )

    summary: dict[str, Any] = {
        **cfg,
        "model_meta": {k: v for k, v in model_meta.items() if k not in ("frozen_groups", "trainable_groups", "groups")},
        "completed": True,
        "epochs_run": int(epoch),
        "best_epoch": int(best_epoch),
        "best_val_accuracy": float(best_val_accuracy),
        "best_val_macro_f1": float(best_val_macro_f1),
        "best_val_loss": float(best_val_loss),
        "stopped_early": bool(stopped_early),
        "train_time_sec": float(total_train_time_sec),
        "checkpoint_path": str(best_path),
    }
    _json_write(meta_path, summary)
    _history_to_csv(history, history_path)
    # Completed trials are fully captured by best.pt + history.csv + meta.json;
    # drop the large resumable last.pt checkpoint to keep Drive storage small.
    if last_path.is_file():
        last_path.unlink()
    return summary


def prune_trial_checkpoints(
    plan_rows: Sequence[dict[str, Any]],
    ckpt_root: str | Path,
    keep_relpaths: Sequence[str],
) -> list[str]:
    """Delete ``best.pt``/``last.pt`` for trials not in ``keep_relpaths``.

    Keeps ``meta.json`` and ``history.csv`` for every trial so summaries remain
    available, while only the selected trial checkpoints are retained for final
    TEST evaluation and Drive sync.
    """
    keep = set(str(p) for p in keep_relpaths)
    root = Path(ckpt_root)
    removed: list[str] = []
    for row in plan_rows:
        relpath = str(row["trial_relpath"])
        if relpath in keep:
            continue
        trial_dir = root / relpath
        for fname in ("best.pt", "last.pt"):
            path = trial_dir / fname
            if path.is_file():
                path.unlink()
                removed.append(str(path))
    return removed


def collect_trial_summaries(plan_rows: Sequence[dict[str, Any]], ckpt_root: str | Path) -> list[dict[str, Any]]:
    """Read ``meta.json`` for each planned trial and return summary records.

    Missing or incomplete trials are still returned (with ``completed=False``
    and NaN metrics) so the results table transparently shows partial runs.
    """
    root = Path(ckpt_root)
    records: list[dict[str, Any]] = []
    for row in plan_rows:
        record: dict[str, Any] = {k: v for k, v in row.items() if k != "trial_relpath"}
        trial_dir = root / row["trial_relpath"]
        meta_path = trial_dir / "meta.json"
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
        if meta:
            record.update(
                {
                    "completed": bool(meta.get("completed", False)),
                    "epochs_run": meta.get("epochs_run", np.nan),
                    "best_epoch": meta.get("best_epoch", np.nan),
                    "val_accuracy": meta.get("best_val_accuracy", np.nan),
                    "val_macro_f1": meta.get("best_val_macro_f1", np.nan),
                    "val_loss": meta.get("best_val_loss", np.nan),
                    "train_time_sec": meta.get("train_time_sec", np.nan),
                    "stopped_early": meta.get("stopped_early", np.nan),
                    "checkpoint_path": str(trial_dir / "best.pt"),
                }
            )
        else:
            record.update(
                {
                    "completed": False,
                    "epochs_run": np.nan,
                    "best_epoch": np.nan,
                    "val_accuracy": np.nan,
                    "val_macro_f1": np.nan,
                    "val_loss": np.nan,
                    "train_time_sec": np.nan,
                    "stopped_early": np.nan,
                    "checkpoint_path": "",
                }
            )
        records.append(record)
    return records


def load_trial_history(trial_dir: str | Path) -> list[dict[str, Any]]:
    """Read a trial's ``history.csv`` into a list of typed row dictionaries."""
    path = Path(trial_dir) / "history.csv"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return []
    header = lines[0].split(",")
    for line in lines[1:]:
        parts = line.split(",")
        row: dict[str, Any] = {}
        for key, raw in zip(header, parts):
            if key == "is_best":
                row[key] = raw.strip().lower() in ("true", "1", "1.0")
            elif key == "epoch":
                row[key] = int(float(raw))
            else:
                try:
                    row[key] = float(raw)
                except ValueError:
                    row[key] = raw
        rows.append(row)
    return rows
