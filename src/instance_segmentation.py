"""Instance segmentation helpers for Oxford-IIIT Pet using Mask R-CNN.

Handles:
- Converting Oxford-IIIT Pet trimaps ({1: pet, 2: background, 3: border}) into
  Mask R-CNN instance targets (binary mask, tight bounding box, class label).
- Building PyTorch Datasets and collate functions for torchvision detection models.
- Evaluating COCO-style AP50 and AP50:95 for both bounding boxes and masks via
  ``pycocotools`` with RLE mask encoding (low memory footprint).
- Collapsing instance predictions into a binary pet mask and computing global
  and per-image pet-class IoU for comparison with semantic segmentation.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


def trimap_to_pet_mask(
    trimap: np.ndarray,
    merge_border: bool = False,
) -> np.ndarray:
    """Convert an Oxford-IIIT Pet trimap ``(H, W)`` into a binary uint8 pet mask.

    Trimap values in Oxford-IIIT Pet:
    - ``1``: pet (foreground)
    - ``2``: background
    - ``3``: border (ambiguous boundary band)

    Args:
        trimap: 2D integer array with values in ``{1, 2, 3}``.
        merge_border: If True, merge border pixels (``3``) into the pet mask.
            If False (default), only strict pet pixels (``1``) are foreground.

    Returns:
        Binary ``uint8`` array of shape ``(H, W)`` with values in ``{0, 1}``.
    """
    if trimap.ndim != 2:
        raise ValueError(f"Expected 2D trimap (H, W), got shape {trimap.shape}.")
    if merge_border:
        return ((trimap == 1) | (trimap == 3)).astype(np.uint8)
    return (trimap == 1).astype(np.uint8)


def mask_to_tight_bbox(mask: np.ndarray) -> np.ndarray:
    """Compute the smallest ``[x_min, y_min, x_max, y_max]`` box enclosing ``mask > 0``.

    Uses half-open pixel coordinates ``[x_min, y_min, x_max + 1, y_max + 1]``
    as expected by torchvision detection models and COCO.
    """
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask (H, W), got shape {mask.shape}.")
    ys, xs = np.where(mask > 0)
    if ys.size == 0 or xs.size == 0:
        raise ValueError("Cannot compute bounding box for an empty mask.")
    x_min = float(xs.min())
    y_min = float(ys.min())
    x_max = float(xs.max() + 1)
    y_max = float(ys.max() + 1)
    return np.array([x_min, y_min, x_max, y_max], dtype=np.float32)


def trimap_to_instance_target(
    trimap: np.ndarray,
    image_id: int,
    merge_border: bool = False,
) -> dict[str, torch.Tensor]:
    """Build a torchvision Mask R-CNN target dict from a trimap mask."""
    pet_mask = trimap_to_pet_mask(trimap, merge_border=merge_border)
    ys, _ = np.where(pet_mask > 0)

    if ys.size == 0:
        # Defensive fallback if an unexpected trimap has no foreground pixels
        return {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "masks": torch.zeros((0, trimap.shape[0], trimap.shape[1]), dtype=torch.uint8),
            "image_id": torch.tensor([int(image_id)], dtype=torch.int64),
            "area": torch.zeros((0,), dtype=torch.float32),
            "iscrowd": torch.zeros((0,), dtype=torch.uint8),
        }

    bbox = mask_to_tight_bbox(pet_mask)
    area = float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))

    return {
        "boxes": torch.from_numpy(bbox[None, :]),
        "labels": torch.tensor([1], dtype=torch.int64),
        "masks": torch.from_numpy(pet_mask[None, :, :]),
        "image_id": torch.tensor([int(image_id)], dtype=torch.int64),
        "area": torch.tensor([area], dtype=torch.float32),
        "iscrowd": torch.tensor([0], dtype=torch.uint8),
    }


class PetInstanceDataset(Dataset):
    """PyTorch Dataset wrapping ``OxfordIIITPet`` for Mask R-CNN instance segmentation."""

    def __init__(
        self,
        pet_ds: Any,
        indices: Sequence[int] | np.ndarray,
        merge_border: bool = False,
        transforms: Callable[[torch.Tensor, dict[str, torch.Tensor]], tuple[torch.Tensor, dict[str, torch.Tensor]]] | None = None,
    ) -> None:
        self.pet_ds = pet_ds
        self.indices = np.asarray(indices, dtype=np.int64)
        self.merge_border = bool(merge_border)
        self.transforms = transforms

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        raw_idx = int(self.indices[idx])
        pil_img, targets = self.pet_ds[raw_idx]
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
        trimap = np.asarray(targets[1], dtype=np.uint8)

        # Torchvision detection models expect float32 tensors in [0, 1] of shape (3, H, W)
        img_tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        target = trimap_to_instance_target(
            trimap=trimap,
            image_id=raw_idx,
            merge_border=self.merge_border,
        )

        if self.transforms is not None:
            img_tensor, target = self.transforms(img_tensor, target)

        return img_tensor, target


def detection_collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    """Collate variable-sized images and target dicts into lists for Mask R-CNN."""
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def build_mask_rcnn_model(
    num_classes: int = 2,
    min_size: int = 400,
    max_size: int = 600,
    use_v2: bool = True,
) -> torch.nn.Module:
    """Load COCO-pretrained Mask R-CNN and replace box/mask heads for ``num_classes``.

    Args:
        num_classes: Total classes including background (``2`` = background + pet).
        min_size: Minimum image side length used by Mask R-CNN's internal resizer.
        max_size: Maximum image side length used by Mask R-CNN's internal resizer.
        use_v2: Use ``maskrcnn_resnet50_fpn_v2`` when available, falling back to v1.
    """
    from torchvision.models.detection import maskrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    if use_v2:
        try:
            from torchvision.models.detection import (
                MaskRCNN_ResNet50_FPN_V2_Weights,
                maskrcnn_resnet50_fpn_v2,
            )

            model = maskrcnn_resnet50_fpn_v2(
                weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
                min_size=min_size,
                max_size=max_size,
            )
        except ImportError:
            from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights

            model = maskrcnn_resnet50_fpn(
                weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT,
                min_size=min_size,
                max_size=max_size,
            )
    else:
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights

        model = maskrcnn_resnet50_fpn(
            weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT,
            min_size=min_size,
            max_size=max_size,
        )

    in_features_box = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, num_classes)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)

    return model


def _encode_binary_mask_rle(mask_u8: np.ndarray) -> dict[str, Any]:
    """Encode a 2D binary uint8 mask ``(H, W)`` into COCO RLE format."""
    from pycocotools import mask as mask_util

    rle = mask_util.encode(np.asfortranarray(mask_u8.astype(np.uint8)))
    if isinstance(rle.get("counts"), bytes):
        rle["counts"] = rle["counts"].decode("utf-8")
    return rle


class CocoEvaluatorAccumulator:
    """Memory-efficient COCO AP50 & AP50:95 accumulator for boxes and masks.

    Encodes masks as COCO RLEs incrementally during evaluation so thousands of
    full-resolution test images can be evaluated without exhausting RAM.
    """

    def __init__(self) -> None:
        self._images: list[dict[str, Any]] = []
        self._gt_annotations: list[dict[str, Any]] = []
        self._dt_bbox: list[dict[str, Any]] = []
        self._dt_segm: list[dict[str, Any]] = []
        self._ann_id: int = 1

    def update(
        self,
        targets: Sequence[dict[str, torch.Tensor]],
        predictions: Sequence[dict[str, torch.Tensor]],
        mask_threshold: float = 0.5,
    ) -> None:
        """Add a batch of ground-truth targets and model predictions."""
        for target, pred in zip(targets, predictions):
            img_id = int(target["image_id"].item())
            gt_masks = target["masks"].detach().cpu().numpy()
            gt_boxes = target["boxes"].detach().cpu().numpy()
            gt_labels = target["labels"].detach().cpu().numpy()

            height, width = gt_masks.shape[-2], gt_masks.shape[-1]
            self._images.append({"id": img_id, "height": int(height), "width": int(width)})

            for box, label, mask in zip(gt_boxes, gt_labels, gt_masks):
                x1, y1, x2, y2 = [float(v) for v in box]
                w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
                mask_u8 = (mask > 0).astype(np.uint8)
                self._gt_annotations.append(
                    {
                        "id": self._ann_id,
                        "image_id": img_id,
                        "category_id": int(label),
                        "bbox": [x1, y1, w, h],
                        "area": float(mask_u8.sum()),
                        "segmentation": _encode_binary_mask_rle(mask_u8),
                        "iscrowd": 0,
                    }
                )
                self._ann_id += 1

            pred_boxes = pred["boxes"].detach().cpu().numpy()
            pred_scores = pred["scores"].detach().cpu().numpy()
            pred_labels = pred["labels"].detach().cpu().numpy()
            pred_masks = pred["masks"].detach().cpu().numpy()

            for idx in range(len(pred_scores)):
                x1, y1, x2, y2 = [float(v) for v in pred_boxes[idx]]
                w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
                score = float(pred_scores[idx])
                cat_id = int(pred_labels[idx])

                self._dt_bbox.append(
                    {
                        "image_id": img_id,
                        "category_id": cat_id,
                        "bbox": [x1, y1, w, h],
                        "score": score,
                    }
                )

                mask_prob = pred_masks[idx, 0] if pred_masks.ndim == 4 else pred_masks[idx]
                mask_u8 = (mask_prob >= mask_threshold).astype(np.uint8)
                self._dt_segm.append(
                    {
                        "image_id": img_id,
                        "category_id": cat_id,
                        "segmentation": _encode_binary_mask_rle(mask_u8),
                        "score": score,
                    }
                )

    def summarize(self) -> dict[str, float]:
        """Compute COCO AP50:95, AP50, AP75, and AR100 for both bbox and segm."""
        import contextlib
        import io
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        coco_gt = COCO()
        coco_gt.dataset = {
            "images": self._images,
            "annotations": self._gt_annotations,
            "categories": [{"id": 1, "name": "pet"}],
        }
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt.createIndex()

        results: dict[str, float] = {}
        for iou_type, dt_list in (("bbox", self._dt_bbox), ("segm", self._dt_segm)):
            if not dt_list:
                results[f"{iou_type}_AP50_95"] = 0.0
                results[f"{iou_type}_AP50"] = 0.0
                results[f"{iou_type}_AP75"] = 0.0
                results[f"{iou_type}_AR100"] = 0.0
                continue

            with contextlib.redirect_stdout(io.StringIO()):
                coco_dt = coco_gt.loadRes(dt_list)
                coco_eval = COCOeval(coco_gt, coco_dt, iou_type)
                coco_eval.evaluate()
                coco_eval.accumulate()
                coco_eval.summarize()

            results[f"{iou_type}_AP50_95"] = float(coco_eval.stats[0])
            results[f"{iou_type}_AP50"] = float(coco_eval.stats[1])
            results[f"{iou_type}_AP75"] = float(coco_eval.stats[2])
            results[f"{iou_type}_AR100"] = float(coco_eval.stats[8])

        return results


def merge_instance_masks_to_binary(
    pred: dict[str, torch.Tensor],
    image_shape: tuple[int, int],
    score_threshold: float = 0.5,
    mask_threshold: float = 0.5,
    target_label: int = 1,
) -> np.ndarray:
    """Collapse Mask R-CNN instance masks above ``score_threshold`` into one binary ``(H, W)`` mask."""
    h, w = int(image_shape[0]), int(image_shape[1])
    scores = pred["scores"].detach().cpu().numpy()
    labels = pred["labels"].detach().cpu().numpy()
    masks = pred["masks"].detach().cpu().numpy()

    keep = (scores >= score_threshold) & (labels == target_label)
    if not np.any(keep):
        return np.zeros((h, w), dtype=bool)

    kept_masks = masks[keep]
    if kept_masks.ndim == 4:
        kept_masks = kept_masks[:, 0]
    return np.any(kept_masks >= mask_threshold, axis=0)


def compute_binary_iou_stats(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> tuple[int, int, int, float]:
    """Return ``(tp, fp, fn, iou)`` for two 2D boolean/binary masks."""
    pred_b = np.asarray(pred_mask, dtype=bool)
    gt_b = np.asarray(gt_mask, dtype=bool)
    tp = int(np.logical_and(pred_b, gt_b).sum())
    fp = int(np.logical_and(pred_b, ~gt_b).sum())
    fn = int(np.logical_and(~pred_b, gt_b).sum())
    denom = tp + fp + fn
    iou = float(tp / denom) if denom > 0 else 1.0
    return tp, fp, fn, iou
