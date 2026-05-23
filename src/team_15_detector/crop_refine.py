"""Crop-and-reclassify post-processing for object detection predictions.

Strategy: After running standard detection on the full / sliced image, take
each detected box, crop the corresponding pixels, and re-run the YOLO model on
just that crop at a higher per-object resolution. Because the bottle now fills
the frame instead of being a 30-80px patch, the model has many more pixels to
discriminate fine-grained classes (e.g. "Zywiec 330ml" vs "Zywiec 500ml").

Only the *class label* and *score* are potentially overridden — the original
bounding box is preserved (which is strictly safer than fusion-based methods
that can drift boxes off-target on dense shelf scenes).

A confidence margin is required before swapping the class: the refined
detection must be both more confident than the original and exceed a minimum
score floor.  Otherwise we keep the original prediction unchanged.
"""

from __future__ import annotations

from typing import Any

from PIL import Image


def _expand_and_clip(
    x1: float, y1: float, x2: float, y2: float, image_w: int, image_h: int, pad_frac: float
) -> tuple[int, int, int, int]:
    """Expand an xyxy box by pad_frac on each side, then clip to image bounds.

    A small context margin helps the classifier — labels frequently extend past
    the YOLO-predicted box on tightly-cropped detections.
    """
    w = x2 - x1
    h = y2 - y1
    px = w * pad_frac
    py = h * pad_frac
    nx1 = max(0, int(round(x1 - px)))
    ny1 = max(0, int(round(y1 - py)))
    nx2 = min(image_w, int(round(x2 + px)))
    ny2 = min(image_h, int(round(y2 + py)))
    if nx2 <= nx1 or ny2 <= ny1:
        # Degenerate box; fall back to original (clipped) coords
        nx1 = max(0, int(round(x1)))
        ny1 = max(0, int(round(y1)))
        nx2 = min(image_w, int(round(x2)))
        ny2 = min(image_h, int(round(y2)))
    return nx1, ny1, nx2, ny2


def refine_detections_by_crops(
    model: Any,
    image: Image.Image,
    detections: list[dict[str, Any]],
    *,
    class_idx_to_category_id: dict[int, int],
    device: int | str,
    crop_imgsz: int = 640,
    refine_confidence: float = 0.10,
    min_override_margin: float = 0.10,
    only_below_conf: float | None = 0.50,
    pad_frac: float = 0.08,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Re-classify each detection by cropping it and running the model again.

    Args:
        model: Loaded ultralytics YOLO model (same one used for detection).
        image: Source PIL Image (already loaded, original size).
        detections: List of detection dicts with keys
            'bbox' (xyxy in *original image coords*), 'score', 'class_idx',
            'category_id', and 'image_id'.
        class_idx_to_category_id: Taxonomy mapping for the model's class indices.
        device: Inference device (e.g. 0, "cuda:0", "cpu").
        crop_imgsz: Image size at which the model evaluates each crop.
        refine_confidence: Minimum YOLO confidence on the cropped re-run.
        min_override_margin: Required improvement over the original score
            before we override the class. Set to 0.0 to override on any
            increase.
        only_below_conf: If set, *only* refine detections whose original
            score is below this threshold (cheaper + safer). Pass ``None``
            to refine every detection.
        pad_frac: Fractional padding around each box before cropping, to give
            the classifier some context around the object.
        batch_size: Number of crops to send through the GPU in a single call.

    Returns:
        A new list of detections with potentially updated 'class_idx',
        'category_id', and 'score'.  Bounding boxes and image_id are unchanged.
    """
    if not detections:
        return detections

    image_w, image_h = image.size

    # Decide which detections we'll attempt to refine
    refine_indices: list[int] = []
    crops: list[Image.Image] = []
    for i, det in enumerate(detections):
        if only_below_conf is not None and det["score"] >= only_below_conf:
            continue
        x1, y1, x2, y2 = det["bbox"]
        cx1, cy1, cx2, cy2 = _expand_and_clip(x1, y1, x2, y2, image_w, image_h, pad_frac)
        # Skip pathological / tiny crops
        if cx2 - cx1 < 4 or cy2 - cy1 < 4:
            continue
        crops.append(image.crop((cx1, cy1, cx2, cy2)))
        refine_indices.append(i)

    if not crops:
        return detections

    # Run batched inference on the crops
    refined_by_index: dict[int, tuple[int, float]] = {}
    for batch_start in range(0, len(crops), batch_size):
        chunk = crops[batch_start : batch_start + batch_size]
        chunk_idx = refine_indices[batch_start : batch_start + batch_size]

        results = model(
            chunk,
            conf=refine_confidence,
            device=device,
            imgsz=crop_imgsz,
            verbose=False,
        )

        for det_index, result in zip(chunk_idx, results):
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue
            # Take the highest-confidence detection in the crop. This is
            # almost always the object we cropped out, since it dominates
            # the frame after padding/cropping.
            best_idx = int(boxes.conf.argmax().item())
            best_cls = int(boxes.cls[best_idx].item())
            best_conf = float(boxes.conf[best_idx].item())
            refined_by_index[det_index] = (best_cls, best_conf)

    # Apply overrides
    out: list[dict[str, Any]] = []
    for i, det in enumerate(detections):
        if i not in refined_by_index:
            out.append(det)
            continue
        new_cls, new_conf = refined_by_index[i]
        new_cat = class_idx_to_category_id.get(new_cls)
        if new_cat is None:
            out.append(det)
            continue
        # Only override when the refined run is meaningfully more confident
        if new_conf < det["score"] + min_override_margin:
            out.append(det)
            continue
        updated = dict(det)
        updated["class_idx"] = new_cls
        updated["category_id"] = new_cat
        updated["score"] = new_conf
        out.append(updated)

    return out
