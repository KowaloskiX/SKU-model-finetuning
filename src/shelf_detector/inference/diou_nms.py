from __future__ import annotations

import numpy as np

from shelf_detector.inference.tta_wbf import Detection


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    inter_w = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    inter_h = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = inter_w * inter_h
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def diou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """DIoU = IoU - rho^2(centers) / c^2(enclosing diagonal). Returns (Na, Nb)."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    iou = _iou_matrix(boxes_a, boxes_b)

    cax = (boxes_a[:, 0] + boxes_a[:, 2]) / 2.0
    cay = (boxes_a[:, 1] + boxes_a[:, 3]) / 2.0
    cbx = (boxes_b[:, 0] + boxes_b[:, 2]) / 2.0
    cby = (boxes_b[:, 1] + boxes_b[:, 3]) / 2.0
    dx = cax[:, None] - cbx[None, :]
    dy = cay[:, None] - cby[None, :]
    rho2 = dx * dx + dy * dy

    ex1 = np.minimum(boxes_a[:, 0:1], boxes_b[:, 0])
    ey1 = np.minimum(boxes_a[:, 1:2], boxes_b[:, 1])
    ex2 = np.maximum(boxes_a[:, 2:3], boxes_b[:, 2])
    ey2 = np.maximum(boxes_a[:, 3:4], boxes_b[:, 3])
    cw = ex2 - ex1
    ch = ey2 - ey1
    c2 = cw * cw + ch * ch

    return (iou - rho2 / np.where(c2 > 0, c2, 1.0)).astype(np.float32)


def diou_nms(
    detection: Detection,
    *,
    iou_threshold: float = 0.5,
    class_agnostic: bool = False,
) -> Detection:
    """Greedy DIoU-NMS over a single detection set.

    Suppresses boxes whose DIoU with a higher-scoring kept box exceeds threshold.
    DIoU's center-distance penalty is more conservative than vanilla IoU in dense scenes:
    boxes that overlap heavily but whose centers are far apart are kept.
    """
    if len(detection) == 0:
        return Detection.empty()

    boxes = detection.xyxy.astype(np.float32)
    scores = detection.scores.astype(np.float32)
    labels = detection.labels.astype(np.int64)

    order = np.argsort(-scores)
    keep_mask = np.zeros(len(boxes), dtype=bool)
    suppressed = np.zeros(len(boxes), dtype=bool)

    for rank, idx in enumerate(order):
        if suppressed[idx]:
            continue
        keep_mask[idx] = True
        if rank == len(order) - 1:
            break
        candidates = order[rank + 1 :]
        candidates = candidates[~suppressed[candidates]]
        if candidates.size == 0:
            continue
        d = diou_matrix(boxes[idx : idx + 1], boxes[candidates])[0]
        if class_agnostic:
            suppress = d > iou_threshold
        else:
            same_class = labels[candidates] == labels[idx]
            suppress = (d > iou_threshold) & same_class
        suppressed[candidates[suppress]] = True

    kept = np.where(keep_mask)[0]
    return Detection(
        xyxy=boxes[kept],
        scores=scores[kept],
        labels=labels[kept],
    )
