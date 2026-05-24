from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from ensemble_boxes import weighted_boxes_fusion


@dataclass(frozen=True)
class Detection:
    """Container for detector output in a single coordinate frame.

    xyxy: (N, 4) absolute pixel coordinates.
    scores: (N,) confidence scores in [0, 1].
    labels: (N,) integer class indices.
    """

    xyxy: np.ndarray
    scores: np.ndarray
    labels: np.ndarray

    def __post_init__(self) -> None:
        if self.xyxy.shape[0] != self.scores.shape[0] or self.xyxy.shape[0] != self.labels.shape[0]:
            raise ValueError(
                f"Detection arrays must share length: xyxy={self.xyxy.shape}, "
                f"scores={self.scores.shape}, labels={self.labels.shape}"
            )

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    @classmethod
    def empty(cls) -> "Detection":
        return cls(
            xyxy=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            labels=np.empty((0,), dtype=np.int64),
        )


PredictFn = Callable[[np.ndarray], Detection]


def flip_horizontal(image: np.ndarray) -> np.ndarray:
    """Flip an HWC image left-to-right. Returns a contiguous copy."""
    return np.ascontiguousarray(image[:, ::-1, :])


def adjust_contrast(image: np.ndarray, alpha: float = 1.3, beta: float = 0.0) -> np.ndarray:
    """Linear contrast/brightness adjustment: out = clip(image * alpha + beta, 0, 255)."""
    out = image.astype(np.float32) * alpha + beta
    return np.clip(out, 0, 255).astype(image.dtype)


def invert_hflip_xyxy(boxes_xyxy: np.ndarray, image_w: int) -> np.ndarray:
    """Reflect xyxy boxes across the vertical centerline of an image of width image_w."""
    if boxes_xyxy.size == 0:
        return boxes_xyxy.copy()
    out = boxes_xyxy.astype(np.float32, copy=True)
    out[:, 0] = image_w - boxes_xyxy[:, 2]
    out[:, 2] = image_w - boxes_xyxy[:, 0]
    return out


def run_tta(image: np.ndarray, predict_fn: PredictFn, *, contrast_alpha: float = 1.3) -> list[Detection]:
    """Run predict_fn over original / hflip / contrast-shift views.

    Boxes from the flipped view are inverted back to original-image coordinates.
    """
    if image.ndim != 3:
        raise ValueError(f"image must be HxWx3, got shape {image.shape}")
    h, w = image.shape[:2]

    original = predict_fn(image)

    flipped_img = flip_horizontal(image)
    flipped_det = predict_fn(flipped_img)
    flipped_det = Detection(
        xyxy=invert_hflip_xyxy(flipped_det.xyxy, w),
        scores=flipped_det.scores,
        labels=flipped_det.labels,
    )

    contrast_img = adjust_contrast(image, alpha=contrast_alpha)
    contrast_det = predict_fn(contrast_img)

    return [original, flipped_det, contrast_det]


def fuse_wbf(
    detections: list[Detection],
    image_w: int,
    image_h: int,
    *,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0001,
    weights: list[float] | None = None,
    conf_type: str = "avg",
) -> Detection:
    """Weighted Boxes Fusion across multiple detection sets in the same coordinate frame.

    Detections must already be in original-image coordinates. WBF expects normalized
    [0, 1] xyxy boxes; this function normalizes and denormalizes around the call.
    """
    if not detections:
        return Detection.empty()
    if image_w <= 0 or image_h <= 0:
        raise ValueError(f"image dimensions must be positive: {image_w}x{image_h}")

    boxes_list: list[np.ndarray] = []
    scores_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    norm = np.array([image_w, image_h, image_w, image_h], dtype=np.float32)
    for det in detections:
        if len(det) == 0:
            boxes_list.append(np.zeros((0, 4), dtype=np.float32))
            scores_list.append(np.zeros((0,), dtype=np.float32))
            labels_list.append(np.zeros((0,), dtype=np.int64))
            continue
        normalized = det.xyxy.astype(np.float32) / norm
        normalized = np.clip(normalized, 0.0, 1.0)
        boxes_list.append(normalized)
        scores_list.append(det.scores.astype(np.float32))
        labels_list.append(det.labels.astype(np.int64))

    if all(b.shape[0] == 0 for b in boxes_list):
        return Detection.empty()

    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        boxes_list,
        scores_list,
        labels_list,
        weights=weights,
        iou_thr=iou_thr,
        skip_box_thr=skip_box_thr,
        conf_type=conf_type,
    )

    if fused_boxes.size == 0:
        return Detection.empty()

    fused_boxes_xyxy = (fused_boxes.astype(np.float32) * norm).astype(np.float32)
    return Detection(
        xyxy=fused_boxes_xyxy,
        scores=fused_scores.astype(np.float32),
        labels=fused_labels.astype(np.int64),
    )


def tta_and_fuse(
    image: np.ndarray,
    predict_fn: PredictFn,
    *,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0001,
    weights: list[float] | None = None,
    contrast_alpha: float = 1.3,
) -> Detection:
    """One-shot helper: run TTA, then fuse via WBF."""
    h, w = image.shape[:2]
    detections = run_tta(image, predict_fn, contrast_alpha=contrast_alpha)
    return fuse_wbf(
        detections,
        image_w=w,
        image_h=h,
        iou_thr=iou_thr,
        skip_box_thr=skip_box_thr,
        weights=weights,
    )
