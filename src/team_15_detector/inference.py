from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from team_15_detector.slicing import (
    clip_box_to_image,
    generate_tiles,
    map_tile_box_to_global,
    merge_detections_nms,
)
from team_15_detector.taxonomy import load_taxonomy
from team_15_detector.train import resolve_device

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def load_image_id_map(annotations_path: Path) -> dict[str, int]:
    """Load mapping from file name to image_id from COCO-like annotations."""
    if not annotations_path.exists():
        print(
            f"WARNING: {annotations_path} not found, image_id mapping unavailable", file=sys.stderr)
        return {}
    data = json.loads(annotations_path.read_text(encoding="utf-8"))
    images = data.get("images", [])
    return {str(image["file_name"]): int(image["id"]) for image in images}


def iter_prediction_images(input_dir: Path, filename_to_id: dict[str, int]) -> list[Path]:
    """Return image paths existing in input_dir and listed in annotations."""
    files: list[Path] = []
    for file_name in sorted(filename_to_id):
        path = input_dir / file_name
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.exists():
            files.append(path)
    return files


def yolo_box_to_coco_bbox(x1: float, y1: float, x2: float, y2: float) -> list[float]:
    width = x2 - x1
    height = y2 - y1
    return [round(x1, 2), round(y1, 2), round(width, 2), round(height, 2)]


def format_detection_dict(
    *,
    image_id: int,
    category_id: int,
    class_idx: int | None = None,
    xyxy: list[float],
    score: float,
) -> dict[str, Any] | None:
    x1, y1, x2, y2 = xyxy
    bbox = yolo_box_to_coco_bbox(x1, y1, x2, y2)
    # Reject degenerate boxes (zero width or height after rounding).
    # YOLO at very low confidence sometimes emits boxes with sub-pixel
    # width/height which round to 0.0 and would fail submission validation.
    if bbox[2] <= 0 or bbox[3] <= 0:
        return None
    out = {
        "image_id": image_id,
        "category_id": category_id,
        "bbox": bbox,
        "score": round(float(score), 4),
    }
    if class_idx is not None:
        out["class_idx"] = class_idx
    return out


def format_detection(
    *,
    image_id: int,
    class_idx: int,
    xyxy: list[float],
    score: float,
    class_idx_to_category_id: dict[int, int],
    include_class_idx: bool = False,
) -> dict[str, Any] | None:
    category_id = class_idx_to_category_id.get(class_idx)
    if category_id is None:
        return None
    return format_detection_dict(
        image_id=image_id,
        category_id=category_id,
        class_idx=class_idx if include_class_idx else None,
        xyxy=xyxy,
        score=score,
    )


def predict_image_fullframe(
    model: Any,
    image_path: Path,
    image_id: int,
    confidence: float,
    class_idx_to_category_id: dict[int, int],
    device: int | str,
    include_class_idx: bool = False,
    augment: bool = False,
    imgsz: int | None = None,
    iou: float | None = None,
) -> list[dict[str, Any]]:
    kwargs: dict[str, Any] = dict(
        conf=confidence, device=device, verbose=False, augment=augment)
    if imgsz is not None:
        kwargs["imgsz"] = imgsz
    if iou is not None:
        kwargs["iou"] = iou
    results = model(str(image_path), **kwargs)

    predictions: list[dict[str, Any]] = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for idx in range(len(boxes)):
            detection = format_detection(
                image_id=image_id,
                class_idx=int(boxes.cls[idx].item()),
                xyxy=list(boxes.xyxy[idx].tolist()),
                score=float(boxes.conf[idx].item()),
                class_idx_to_category_id=class_idx_to_category_id,
                include_class_idx=include_class_idx,
            )
            if detection is not None:
                predictions.append(detection)
    return predictions


def predict_image_sliced(
    model: Any,
    image_path: Path,
    image_id: int,
    confidence: float,
    class_idx_to_category_id: dict[int, int],
    tile_size: int,
    tile_overlap: float,
    slice_iou_threshold: float,
    device: int | str,
    include_class_idx: bool = False,
    tile_batch_size: int = 16,
    augment: bool = False,
    imgsz: int | None = None,
    iou: float | None = None,
) -> list[dict[str, Any]]:
    try:
        img = Image.open(image_path)
        img.load()  # Ensure image data is read
    except Exception as e:
        print(f"WARNING: failed to read {image_path}: {e}", file=sys.stderr)
        return []

    image_w, image_h = img.size
    tiles = generate_tiles(image_w, image_h, tile_size, tile_overlap)

    # Batched tile inference: stack tiles into chunks and run them through the model
    # in a single forward pass per chunk. This avoids the previous O(n_tiles)
    # sequential GPU calls and is typically 5-10x faster than the naive loop.
    all_tile_detections: list[dict[str, Any]] = []
    for batch_start in range(0, len(tiles), tile_batch_size):
        batch_tiles = tiles[batch_start: batch_start + tile_batch_size]
        batch_imgs = [img.crop((x1, y1, x2, y2))
                      for (x1, y1, x2, y2) in batch_tiles]

        kwargs: dict[str, Any] = dict(
            conf=confidence, device=device, verbose=False, augment=augment)
        if imgsz is not None:
            kwargs["imgsz"] = imgsz
        if iou is not None:
            kwargs["iou"] = iou
        results = model(batch_imgs, **kwargs)

        # Ultralytics returns one Result per input image, in the same order
        for tile_coords, result in zip(batch_tiles, results):
            tx1, ty1, _, _ = tile_coords
            boxes = result.boxes
            if boxes is None:
                continue
            for idx in range(len(boxes)):
                category_id = class_idx_to_category_id.get(
                    int(boxes.cls[idx].item()))
                if category_id is None:
                    continue

                local_xyxy = list(boxes.xyxy[idx].tolist())
                global_xyxy = map_tile_box_to_global(tx1, ty1, local_xyxy)

                # Clip to global image bounds just in case of padding/rounding issues
                global_xyxy = list(
                    clip_box_to_image(
                        global_xyxy[0], global_xyxy[1], global_xyxy[2], global_xyxy[3], image_w, image_h)
                )

                all_tile_detections.append(
                    {
                        "category_id": category_id,
                        "class_idx": int(boxes.cls[idx].item()),
                        "score": float(boxes.conf[idx].item()),
                        "bbox": global_xyxy,  # temporary store as xyxy for NMS
                        "image_id": image_id,
                    }
                )

    merged = merge_detections_nms(all_tile_detections, slice_iou_threshold)

    final_predictions: list[dict[str, Any]] = []
    for det in merged:
        formatted = format_detection_dict(
            image_id=det["image_id"],
            category_id=det["category_id"],
            class_idx=det["class_idx"] if include_class_idx else None,
            xyxy=det["bbox"],
            score=det["score"],
        )
        if formatted is not None:
            final_predictions.append(formatted)

    return final_predictions


def predict_directory(
    input_dir: Path,
    model_path: str = "yolov8n.pt",
    confidence: float = 0.25,
    taxonomy_path: Path = Path("taxonomy.json"),
    annotations_path: Path = Path("test_images.json"),
    device: str = "auto",
    slicing: bool = False,
    tile_size: int = 1024,
    tile_overlap: float = 0.2,
    slice_iou_threshold: float = 0.5,
    max_detections_per_image: int | None = None,
    rollup: bool = False,
    rollup_hierarchy_path: Path = Path("hierarchy_map.json"),
    rollup_primary_threshold: float = 0.5,
    rollup_threshold: float = 0.6,
    crop_refine: bool = False,
    crop_refine_imgsz: int = 640,
    crop_refine_only_below_conf: float = 0.50,
    crop_refine_override_margin: float = 0.10,
    tta: bool = False,
    imgsz: int | None = None,
    iou: float | None = None,
) -> list[dict[str, Any]]:
    from ultralytics import YOLO

    model = YOLO(model_path)
    resolved_device = resolve_device(device)
    if resolved_device != "cpu":
        model.to(resolved_device)
    print(
        f"Using inference device: {resolved_device} (requested: {device})", file=sys.stderr)
    taxonomy = load_taxonomy(taxonomy_path)
    class_idx_to_category_id = taxonomy.class_idx_to_category_id
    filename_to_id = load_image_id_map(annotations_path)

    hierarchy_map = None
    if rollup:
        from team_15_detector.rollup import load_hierarchy_map

        if not rollup_hierarchy_path.exists():
            print(
                f"WARNING: rollup enabled but {rollup_hierarchy_path} not found. Rollup will be disabled.", file=sys.stderr)
            rollup = False
        else:
            hierarchy_map = load_hierarchy_map(rollup_hierarchy_path)

    image_paths = iter_prediction_images(input_dir, filename_to_id)
    if not image_paths:
        return []

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    total = len(image_paths)
    print(
        f"Predicting {total} images "
        f"(model={model_path}, device={resolved_device}, slicing={slicing}, "
        f"tile_size={tile_size}, conf={confidence}, rollup={rollup})",
        file=sys.stderr,
        flush=True,
    )

    predictions: list[dict[str, Any]] = []
    iterator = tqdm(image_paths, desc="Predict", file=sys.stderr,
                    unit="img") if tqdm else image_paths

    import time

    start = time.time()
    for i, image_path in enumerate(iterator, 1):
        if tqdm is None and (i == 1 or i % 10 == 0 or i == total):
            elapsed = time.time() - start
            rate = i / elapsed if elapsed > 0 else 0
            eta = (total - i) / rate if rate > 0 else 0
            print(f"[{i}/{total}] elapsed={elapsed:.1f}s rate={rate:.2f}img/s eta={eta:.0f}s",
                  file=sys.stderr, flush=True)
        image_id = filename_to_id[image_path.name]

        # When crop_refine is on, we need class_idx in the detections so we can
        # reassign it after the refined-classifier pass.
        need_class_idx = rollup or crop_refine

        if slicing:
            img_predictions = predict_image_sliced(
                model=model,
                image_path=image_path,
                image_id=image_id,
                confidence=confidence,
                class_idx_to_category_id=class_idx_to_category_id,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
                slice_iou_threshold=slice_iou_threshold,
                device=resolved_device,
                include_class_idx=need_class_idx,
                augment=tta,
                imgsz=imgsz,
                iou=iou,
            )
        else:
            img_predictions = predict_image_fullframe(
                model=model,
                image_path=image_path,
                image_id=image_id,
                confidence=confidence,
                class_idx_to_category_id=class_idx_to_category_id,
                device=resolved_device,
                include_class_idx=need_class_idx,
                augment=tta,
                imgsz=imgsz,
                iou=iou,
            )

        if crop_refine and img_predictions:
            from team_15_detector.crop_refine import refine_detections_by_crops

            # Convert COCO [x, y, w, h] -> xyxy for refinement, since the
            # refinement helper crops in original image pixel coords.
            xyxy_dets: list[dict[str, Any]] = []
            for p in img_predictions:
                if "class_idx" not in p:
                    # Skip entries we cannot refine (shouldn't happen when
                    # need_class_idx is True, but be defensive).
                    continue
                x, y, w, h = p["bbox"]
                xyxy_dets.append(
                    {
                        "bbox": [x, y, x + w, y + h],
                        "score": p["score"],
                        "class_idx": p["class_idx"],
                        "category_id": p["category_id"],
                        "image_id": p["image_id"],
                    }
                )

            with Image.open(image_path) as src_img:
                src_img.load()
                refined = refine_detections_by_crops(
                    model=model,
                    image=src_img,
                    detections=xyxy_dets,
                    class_idx_to_category_id=class_idx_to_category_id,
                    device=resolved_device,
                    crop_imgsz=crop_refine_imgsz,
                    only_below_conf=crop_refine_only_below_conf,
                    min_override_margin=crop_refine_override_margin,
                )

            # Convert xyxy back to COCO [x, y, w, h] and rebuild the records,
            # dropping any that came back degenerate from format_detection_dict.
            img_predictions = [
                formatted
                for det in refined
                if (
                    formatted := format_detection_dict(
                        image_id=det["image_id"],
                        category_id=det["category_id"],
                        class_idx=det["class_idx"] if rollup else None,
                        xyxy=det["bbox"],
                        score=det["score"],
                    )
                )
                is not None
            ]

        if rollup and hierarchy_map is not None:
            import numpy as np

            from team_15_detector.grouping import group_detections_to_topk
            from team_15_detector.rollup import taxonomic_rollup, to_coco_records

            # Convert img_predictions to numpy arrays for grouping
            # Note: img_predictions bbox is currently coco format [x, y, w, h] from format_detection_dict
            # We need xyxy for grouping.
            xyxy_list = []
            scores_list = []
            labels_list = []
            valid_preds = []
            for p in img_predictions:
                if "class_idx" not in p:
                    continue
                x, y, w, h = p["bbox"]
                xyxy_list.append([x, y, x + w, y + h])
                scores_list.append(p["score"])
                labels_list.append(p["class_idx"])
                valid_preds.append(p)

            if len(valid_preds) > 0:
                det_topk = group_detections_to_topk(
                    np.array(xyxy_list, dtype=np.float32),
                    np.array(scores_list, dtype=np.float32),
                    np.array(labels_list, dtype=np.int64),
                    k=10,
                    iou_threshold=0.85,
                )

                rolled_up_det = taxonomic_rollup(
                    det_topk,
                    hierarchy_map,
                    class_idx_to_category_id,
                    primary_threshold=rollup_primary_threshold,
                    rollup_threshold=rollup_threshold,
                )

                img_predictions = to_coco_records(
                    rolled_up_det, image_id, class_idx_to_category_id)
            else:
                img_predictions = []

        if max_detections_per_image is not None and len(img_predictions) > max_detections_per_image:
            print(
                f"WARNING: Image {image_id} has {len(img_predictions)} detections. Truncating to {max_detections_per_image}.",
                file=sys.stderr,
            )
            img_predictions = sorted(img_predictions, key=lambda x: x["score"], reverse=True)[
                :max_detections_per_image]

        predictions.extend(img_predictions)

    return predictions
