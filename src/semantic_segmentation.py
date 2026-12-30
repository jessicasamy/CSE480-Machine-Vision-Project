"""Semantic segmentation helpers for Oxford-IIIT Pet using ResNet-18 U-Net.

Mirrors the exact ``UNetResNet18`` module structure and layer naming used in
``notebooks/08_m2_semantic_segmentation.ipynb`` (12,458,563 parameters) so saved
checkpoints (e.g. ``trial_1/best.pt``) load cleanly with ``strict=True``.

Also provides resolution-alignment helpers used to compare semantic segmentation
(256x256) fairly against Mask R-CNN instance segmentation (native resolution) on
the exact same TEST images.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

SEMANTIC_IMAGE_SIZE: int = 256
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
TRIMAP_CLASS_NAMES: tuple[str, ...] = ("pet", "background", "border")


def trimap_to_class_indices(trimap: np.ndarray) -> np.ndarray:
    """Convert an Oxford-IIIT Pet trimap ``{1, 2, 3}`` into ``int64`` class indices ``{0, 1, 2}``.

    Mapping: ``0 = pet``, ``1 = background``, ``2 = border``.
    """
    arr = np.asarray(trimap)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D trimap (H, W), got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError("Cannot convert an empty trimap.")
    min_val = int(arr.min())
    max_val = int(arr.max())
    if min_val < 1 or max_val > 3:
        raise ValueError(f"Expected trimap values in {{1, 2, 3}}, got range [{min_val}, {max_val}].")
    return arr.astype(np.int64) - 1


class Up(nn.Module):
    """Bilinear upsampling decoder block with skip-connection concatenation."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        upsampled = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([upsampled, skip], dim=1))


class UNetResNet18(nn.Module):
    """Encoder-decoder U-Net with a ResNet-18 backbone for 3-class trimap segmentation.

    Architecture matches ``notebooks/08_m2_semantic_segmentation.ipynb`` verbatim
    (``stem``, ``pool``, ``e1..e4``, ``d3..d0``, ``head``; 12,458,563 trainable params)
    so checkpoints saved by Notebook 08 load with ``strict=True``.
    """

    def __init__(self, pretrained: bool = True, num_classes: int = 3) -> None:
        super().__init__()
        if num_classes != 3:
            raise ValueError(f"Expected num_classes=3 for Oxford-IIIT Pet trimaps, got {num_classes}.")
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.e1 = backbone.layer1
        self.e2 = backbone.layer2
        self.e3 = backbone.layer3
        self.e4 = backbone.layer4

        self.d3 = Up(512, 256, 128)
        self.d2 = Up(128, 128, 64)
        self.d1 = Up(64, 64, 32)
        self.d0 = Up(32, 64, 16)
        self.head = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.e1(self.pool(s0))
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        z = self.e4(s3)
        z = self.d0(self.d1(self.d2(self.d3(z, s3), s2), s1), s0)
        return self.head(F.interpolate(z, size=x.shape[-2:], mode="bilinear", align_corners=False))


# Alias matching Notebook 08 class name.
UNet = UNetResNet18


def load_unet_checkpoint(
    ckpt_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[UNetResNet18, dict[str, Any]]:
    """Load a trained ``UNetResNet18`` checkpoint with ``strict=True`` and set eval mode.

    Accepts checkpoints storing weights under ``"model"``, ``"model_state_dict"``,
    or directly as a raw state dict mapping.
    """
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"U-Net checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta: dict[str, Any] = {}
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        state_dict = ckpt["model"]
        meta = {k: v for k, v in ckpt.items() if k != "model"}
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt and isinstance(ckpt["model_state_dict"], dict):
        state_dict = ckpt["model_state_dict"]
        meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    elif isinstance(ckpt, dict):
        state_dict = ckpt
    else:
        raise ValueError(f"Unexpected checkpoint payload type: {type(ckpt).__name__}")

    model = UNetResNet18(pretrained=False)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, meta


def preprocess_pil_for_unet(pil_img: Any, size: int = SEMANTIC_IMAGE_SIZE) -> torch.Tensor:
    """Resize a PIL image to ``(size, size)`` with bilinear interpolation and ImageNet normalise."""
    resized = TF.resize(pil_img.convert("RGB"), [int(size), int(size)], InterpolationMode.BILINEAR)
    tensor = TF.to_tensor(resized)
    return TF.normalize(tensor, list(IMAGENET_MEAN), list(IMAGENET_STD))


def resize_trimap_nearest(
    pil_or_arr: Any,
    size: tuple[int, int] = (SEMANTIC_IMAGE_SIZE, SEMANTIC_IMAGE_SIZE),
) -> np.ndarray:
    """Resize a trimap mask to ``(H, W)`` using strict nearest-neighbour interpolation."""
    target_h, target_w = int(size[0]), int(size[1])
    if isinstance(pil_or_arr, Image.Image):
        pil_mask = pil_or_arr
    else:
        arr = np.asarray(pil_or_arr, dtype=np.uint8)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D trimap array, got shape {arr.shape}.")
        pil_mask = Image.fromarray(arr)
    resized = TF.resize(pil_mask, [target_h, target_w], InterpolationMode.NEAREST)
    return np.asarray(resized, dtype=np.uint8)


def resize_binary_mask_nearest(mask: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Resize a 2D boolean/binary mask to ``(target_h, target_w)`` via nearest-neighbour."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D binary mask, got shape {arr.shape}.")
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if arr.shape == (target_h, target_w):
        return (arr > 0).astype(bool)
    pil_bin = Image.fromarray((arr > 0).astype(np.uint8))
    resized = pil_bin.resize((target_w, target_h), resample=Image.NEAREST)
    return np.asarray(resized, dtype=np.uint8) > 0


def upsample_unet_logits_to_pet_mask(
    logits: torch.Tensor,
    target_hw: tuple[int, int],
    pet_class_idx: int = 0,
) -> np.ndarray:
    """Bilinearly upsample U-Net logits to ``(target_h, target_w)`` and return boolean pet mask."""
    if logits.ndim == 3:
        logits_4d = logits.unsqueeze(0)
    elif logits.ndim == 4 and logits.shape[0] == 1:
        logits_4d = logits
    else:
        raise ValueError(f"Expected logits shape (3, H, W) or (1, 3, H, W), got {tuple(logits.shape)}.")
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    up = F.interpolate(logits_4d.float(), size=(target_h, target_w), mode="bilinear", align_corners=False)
    pred = up.argmax(dim=1)[0]
    return (pred == int(pet_class_idx)).detach().cpu().numpy().astype(bool)


def compute_segmentation_metrics_from_confusion(conf_mat: np.ndarray) -> dict[str, float]:
    """Compute mIoU, per-class IoUs, and pixel accuracy from a ``(3, 3)`` confusion matrix."""
    c = np.asarray(conf_mat, dtype=np.float64)
    if c.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) confusion matrix, got shape {c.shape}.")
    inter = np.diag(c)
    union = c.sum(axis=0) + c.sum(axis=1) - inter
    ious = inter / np.maximum(union, 1.0)
    total = float(c.sum())
    pixel_acc = float(inter.sum() / total) if total > 0.0 else 0.0
    return {
        "mean_iou": float(ious.mean()),
        "pet_iou": float(ious[0]),
        "background_iou": float(ious[1]),
        "border_iou": float(ious[2]),
        "pixel_accuracy": pixel_acc,
    }
