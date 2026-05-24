"""Enrich single-class detections with per-region top-K class candidates.

Why this module exists: after running standard detection at low confidence,
the raw `predictions.json` carries one label per box, and Ultralytics' internal
class-wise NMS suppresses most alternative class hypotheses. Re-running the
detector on each detection's crop recovers the model's *real* top-K — the
crop dominates the frame, so YOLO's class head can express multiple plausible
labels for the same object. Downstream consumers (OCR rerank, taxonomic
rollup) get genuinely competing candidates instead of NMS leftovers.

This is a structural sibling of :mod:`crop_refine`: same batched-crop YOLO
pattern, but extracts top-K class hypotheses instead of overriding top-1.
"""

from __future__ import annotations

from typing import Any

from PIL import Image


def _expand_and_clip(
    x1: float, y1: float, x2: float, y2: float, image_w: int, image_h: int, pad_frac: float
) -> tuple[int, int, int, int]:
    """Expand an xyxy box by pad_frac on each side, then clip to image bounds."""
    w = x2 - x1
    h = y2 - y1
    px = w * pad_frac
    py = h * pad_frac
    nx1 = max(0, int(round(x1 - px)))
    ny1 = max(0, int(round(y1 - py)))
    nx2 = min(image_w, int(round(x2 + px)))
    ny2 = min(image_h, int(round(y2 + py)))
    if nx2 <= nx1 or ny2 <= ny1:
        nx1 = max(0, int(round(x1)))
        ny1 = max(0, int(round(y1)))
        nx2 = min(image_w, int(round(x2)))
        ny2 = min(image_h, int(round(y2)))
    return nx1, ny1, nx2, ny2


def extract_topk_from_yolo_result(result: Any, k: int) -> list[tuple[int, float]]:
    """Pull top-K (class_idx, score) pairs from an Ultralytics Results object.

    Sorts boxes by confidence descending, dedupes by class (keeping the
    highest-scoring instance of each class), and truncates to k. Returns
    an empty list when there are no boxes.
    """
    if k <= 0:
        return []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    cls_values = boxes.cls.cpu().numpy().astype(int).tolist()
    conf_values = boxes.conf.cpu().numpy().astype(float).tolist()
    pairs = sorted(zip(cls_values, conf_values), key=lambda x: x[1], reverse=True)

    seen: set[int] = set()
    out: list[tuple[int, float]] = []
    for cls, score in pairs:
        if cls in seen:
            continue
        seen.add(cls)
        out.append((int(cls), float(score)))
        if len(out) >= k:
            break
    return out


def enrich_detections_with_topk(
    model: Any,
    image: Image.Image,
    detections: list[dict[str, Any]],
    *,
    class_idx_to_category_id: dict[int, int],
    device: int | str,
    k: int = 5,
    crop_imgsz: int = 320,
    crop_confidence: float = 0.001,
    pad_frac: float = 0.10,
    batch_size: int = 32,
    anchor_original: bool = True,
) -> list[dict[str, Any]]:
    """Add a ``top_k`` field to each detection by re-running YOLO on its crop.

    Args:
        model: Loaded ultralytics YOLO model (the same one used to produce
            ``detections``; re-classification needs the same class space).
        image: Source PIL Image (already loaded, original size).
        detections: List of detection dicts with at least ``bbox`` (xyxy in
            original image coordinates), ``score``, ``class_idx``, ``category_id``,
            and ``image_id``. Other keys are preserved.
        class_idx_to_category_id: Used to drop class hypotheses the taxonomy
            doesn't recognise.
        device: Inference device (e.g. ``0``, ``"cuda:0"``, ``"cpu"``).
        k: Maximum number of class candidates to keep per detection.
        crop_imgsz: Image size for the per-crop YOLO pass. 320 is plenty for
            an isolated bottle; tile/full-frame imgsz would be wasteful.
        crop_confidence: Minimum YOLO confidence on the cropped re-run. Keep
            this low — we want alternative classes that would otherwise be
            NMS-suppressed.
        pad_frac: Fractional padding around each box before cropping.
        batch_size: Number of crops to send through the GPU per forward pass.

    Returns:
        A new list of detection dicts, each with an added ``top_k`` field
        (list of ``(class_idx, score)`` tuples in descending score order).
        Detections whose crop produces no usable hypotheses fall back to
        ``[(orig_class_idx, orig_score)]`` so downstream stages always see
        at least one candidate.
    """
    if not detections:
        return detections

    image_w, image_h = image.size

    crop_indices: list[int] = []
    crops: list[Image.Image] = []
    for i, det in enumerate(detections):
        bbox = det.get("bbox")
        if bbox is None or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = bbox
        cx1, cy1, cx2, cy2 = _expand_and_clip(x1, y1, x2, y2, image_w, image_h, pad_frac)
        if cx2 - cx1 < 4 or cy2 - cy1 < 4:
            continue
        crops.append(image.crop((cx1, cy1, cx2, cy2)))
        crop_indices.append(i)

    topk_by_index: dict[int, list[tuple[int, float]]] = {}
    for batch_start in range(0, len(crops), batch_size):
        chunk = crops[batch_start : batch_start + batch_size]
        chunk_idx = crop_indices[batch_start : batch_start + batch_size]
        results = model(
            chunk,
            conf=crop_confidence,
            device=device,
            imgsz=crop_imgsz,
            verbose=False,
        )
        for det_index, result in zip(chunk_idx, results):
            topk_by_index[det_index] = extract_topk_from_yolo_result(result, k)

    out: list[dict[str, Any]] = []
    for i, det in enumerate(detections):
        topk = topk_by_index.get(i, [])
        # Drop classes the taxonomy doesn't recognise.
        topk = [(cls, score) for cls, score in topk if cls in class_idx_to_category_id]

        if anchor_original:
            # Crop classification can be worse than the original detection,
            # because shelf-trained models don't generalise well to OOD
            # single-product crops. Force the original (class, score) to be
            # the top-1, push crop-derived candidates to positions 1..K so
            # OCR can still promote them when text evidence supports it.
            orig_cls = int(det["class_idx"])
            orig_score = float(det["score"])
            topk = [(c, s) for c, s in topk if c != orig_cls]
            topk = [(orig_cls, orig_score)] + topk

        if not topk:
            topk = [(int(det["class_idx"]), float(det["score"]))]
        enriched = dict(det)
        enriched["top_k"] = topk[:k]
        out.append(enriched)
    return out
