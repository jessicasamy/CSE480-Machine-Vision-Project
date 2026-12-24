"""Method 2: Frozen ImageNet-pretrained Vision Transformer feature extraction."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class BackboneMetadata:
    """Recorded configuration and cost metadata for the frozen transformer backbone."""

    model_name: str
    weights_tag: str
    embedding_dim: int
    total_params: int
    trainable_params: int
    input_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    pooling: str
    device: str
    ms_per_image: float


def load_frozen_transformer(
    model_name: str = "swin_tiny_patch4_window7_224",
    pretrained: bool = True,
    device: str | None = None,
) -> tuple[Any, dict[str, Any], str]:
    """Instantiate a frozen ``timm`` vision transformer with its classifier head removed.

    Returns ``(model, info_dict, resolved_device)``. All weights have ``requires_grad=False``
    and the network runs strictly in evaluation mode (``model.eval()``).
    """
    import timm
    import torch

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval().to(resolved_device)

    data_cfg = timm.data.resolve_model_data_config(model)
    pretrained_cfg = getattr(model, "pretrained_cfg", {}) or {}
    weights_tag = str(
        pretrained_cfg.get("tag")
        or pretrained_cfg.get("hf_hub_id")
        or pretrained_cfg.get("url")
        or ("imagenet_pretrained" if pretrained else "uninitialized")
    )

    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    mean = tuple(float(v) for v in data_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(v) for v in data_cfg.get("std", (0.229, 0.224, 0.225)))

    input_size_tuple = data_cfg.get("input_size", (3, 224, 224))
    input_size = int(input_size_tuple[-1])

    pooling = "global_average_pool" if "swin" in model_name.lower() else "cls_or_pooled_token"
    info: dict[str, Any] = {
        "model_name": model_name,
        "weights_tag": weights_tag,
        "embedding_dim": int(getattr(model, "num_features", 0)),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "input_size": input_size,
        "mean": mean,
        "std": std,
        "pooling": pooling,
        "device": resolved_device,
    }
    return model, info, resolved_device


def extract_backbone_embeddings(
    images_224_u8: np.ndarray,
    model: Any,
    mean: Sequence[float],
    std: Sequence[float],
    device: str,
    batch_size: int = 64,
) -> tuple[np.ndarray, float]:
    """Extract one L2-unnormalised embedding vector per image using ImageNet normalisation.

    Parameters
    ----------
    images_224_u8:
        Array of shape ``(N, 224, 224, 3)`` and dtype ``uint8``.
    """
    import torch

    if images_224_u8.ndim != 4 or images_224_u8.shape[1:] != (224, 224, 3):
        raise ValueError(
            f"Expected images of shape (N, 224, 224, 3), got {images_224_u8.shape}."
        )
    if images_224_u8.dtype != np.uint8:
        raise ValueError(f"Expected uint8 images, got dtype {images_224_u8.dtype}.")

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    n_images = images_224_u8.shape[0]
    outputs: list[np.ndarray] = []

    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.inference_mode():
        for start in range(0, n_images, batch_size):
            stop = min(start + batch_size, n_images)
            batch_np = np.ascontiguousarray(images_224_u8[start:stop])
            batch_t = (
                torch.from_numpy(batch_np)
                .to(device=device, dtype=torch.float32, non_blocking=use_cuda)
                .permute(0, 3, 1, 2)
                .div_(255.0)
            )
            batch_t = (batch_t - mean_t) / std_t
            feats = model(batch_t)
            outputs.append(feats.detach().float().cpu().numpy())

    if use_cuda:
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0

    embeddings = np.concatenate(outputs, axis=0).astype(np.float32)
    ms_per_image = (elapsed_sec * 1000.0) / max(n_images, 1)
    return embeddings, float(ms_per_image)


def get_backbone_feature_names(model_name: str, embedding_dim: int) -> list[str]:
    """Return ordered column names matching the frozen backbone embedding dimensions."""
    short_tag = model_name.split("_patch")[0].replace("-", "_")
    return [f"backbone_{short_tag}_d{idx:03d}" for idx in range(int(embedding_dim))]
