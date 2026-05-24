import numpy as np

from shelf_detector.inference.rollup import DetectionWithTopK


def calculate_iou_np(boxes1, boxes2):
    # boxes1: (N, 4), boxes2: (M, 4) -> (N, M)
    x11, y11, x12, y12 = boxes1[:, 0:1], boxes1[:, 1:2], boxes1[:, 2:3], boxes1[:, 3:4]
    x21, y21, x22, y22 = boxes2[:, 0:1].T, boxes2[:, 1:2].T, boxes2[:, 2:3].T, boxes2[:, 3:4].T

    inter_x1 = np.maximum(x11, x21)
    inter_y1 = np.maximum(y11, y21)
    inter_x2 = np.minimum(x12, x22)
    inter_y2 = np.minimum(y12, y22)

    inter_area = np.maximum(0, inter_x2 - inter_x1) * np.maximum(0, inter_y2 - inter_y1)

    area1 = (x12 - x11) * (y12 - y11)
    area2 = (x22 - x21) * (y22 - y21)

    union_area = area1 + area2 - inter_area
    return inter_area / (union_area + 1e-6)


def group_detections_to_topk(
    xyxy: np.ndarray, scores: np.ndarray, labels: np.ndarray, k: int = 10, iou_threshold: float = 0.85
) -> DetectionWithTopK:
    """Group boxes with high IoU into top-K candidates per unique object."""
    if len(xyxy) == 0:
        return DetectionWithTopK.empty(k=k)

    # Sort all by score descending
    sort_idx = np.argsort(-scores)
    xyxy = xyxy[sort_idx]
    scores = scores[sort_idx]
    labels = labels[sort_idx]

    ious = calculate_iou_np(xyxy, xyxy)

    n = len(xyxy)
    used = np.zeros(n, dtype=bool)

    out_xyxy = []
    out_scores = []
    out_labels = []
    out_top_k_scores = []
    out_top_k_labels = []

    for i in range(n):
        if used[i]:
            continue

        # Find all boxes with high IoU with this box
        matches = np.where((ious[i] >= iou_threshold) & (~used))[0]

        # Sort matches by score just in case, though they should be sorted
        match_scores = scores[matches]
        match_labels = labels[matches]

        # Deduplicate labels (keep highest score per label)
        unique_labels = []
        unique_scores = []
        seen_labels = set()
        for label, score in zip(match_labels, match_scores):
            if label not in seen_labels:
                seen_labels.add(label)
                unique_labels.append(label)
                unique_scores.append(score)

        out_xyxy.append(xyxy[i])
        out_scores.append(unique_scores[0])
        out_labels.append(unique_labels[0])

        # Pad to k
        tk_scores = np.zeros(k, dtype=np.float32)
        tk_labels = np.full(k, -1, dtype=np.int64)

        limit = min(k, len(unique_labels))
        tk_scores[:limit] = unique_scores[:limit]
        tk_labels[:limit] = unique_labels[:limit]

        out_top_k_scores.append(tk_scores)
        out_top_k_labels.append(tk_labels)

        used[matches] = True

    return DetectionWithTopK(
        xyxy=np.array(out_xyxy, dtype=np.float32),
        scores=np.array(out_scores, dtype=np.float32),
        labels=np.array(out_labels, dtype=np.int64),
        top_k_scores=np.array(out_top_k_scores, dtype=np.float32),
        top_k_labels=np.array(out_top_k_labels, dtype=np.int64),
    )
