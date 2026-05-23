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
    merge_detections_wbf,
)
from team_15_detector.taxonomy import load_taxonomy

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
    xyxy: list[float],
    score: float,
) -> dict[str, Any]:
    x1, y1, x2, y2 = xyxy
    return {
        "image_id": image_id,
        "category_id": category_id,
        "bbox": yolo_box_to_coco_bbox(x1, y1, x2, y2),
        "score": round(float(score), 4),
    }


def format_detection(
    *,
    image_id: int,
    class_idx: int,
    xyxy: list[float],
    score: float,
    class_idx_to_category_id: dict[int, int],
) -> dict[str, Any] | None:
    category_id = class_idx_to_category_id.get(class_idx)
    if category_id is None:
        return None
    return format_detection_dict(image_id=image_id, category_id=category_id, xyxy=xyxy, score=score)


def predict_image_fullframe(
    model: Any,
    image_path: Path,
    image_id: int,
    confidence: float,
    class_idx_to_category_id: dict[int, int],
    *,
    imgsz: int | None = None,
    iou: float | None = None,
    tta: bool = False,
) -> list[dict[str, Any]]:
    kwargs: dict[str, Any] = {"conf": confidence,
                              "verbose": False, "augment": tta}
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
    *,
    imgsz: int | None = None,
    iou: float | None = None,
    tta: bool = False,
    wbf: bool = False,
) -> list[dict[str, Any]]:
    try:
        img = Image.open(image_path)
        img.load()  # Ensure image data is read
    except Exception as e:
        print(f"WARNING: failed to read {image_path}: {e}", file=sys.stderr)
        return []

    image_w, image_h = img.size
    tiles = generate_tiles(image_w, image_h, tile_size, tile_overlap)

    tile_kwargs: dict[str, Any] = {
        "conf": confidence, "verbose": False, "augment": tta}
    if imgsz is not None:
        tile_kwargs["imgsz"] = imgsz
    if iou is not None:
        tile_kwargs["iou"] = iou

    all_tile_detections: list[dict[str, Any]] = []
    for x1, y1, x2, y2 in tiles:
        tile_img = img.crop((x1, y1, x2, y2))

        results = model(tile_img, **tile_kwargs)
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for idx in range(len(boxes)):
                category_id = class_idx_to_category_id.get(
                    int(boxes.cls[idx].item()))
                if category_id is None:
                    continue

                local_xyxy = list(boxes.xyxy[idx].tolist())
                global_xyxy = map_tile_box_to_global(x1, y1, local_xyxy)

                # Clip to global image bounds just in case of padding/rounding issues
                global_xyxy = list(
                    clip_box_to_image(
                        global_xyxy[0], global_xyxy[1], global_xyxy[2], global_xyxy[3], image_w, image_h)
                )

                all_tile_detections.append(
                    {
                        "category_id": category_id,
                        "score": float(boxes.conf[idx].item()),
                        "bbox": global_xyxy,  # temporary store as xyxy for NMS
                        "image_id": image_id,
                    }
                )

    if wbf:
        merged = merge_detections_wbf(
            all_tile_detections,
            iou_threshold=slice_iou_threshold,
            image_size=(image_w, image_h),
        )
    else:
        merged = merge_detections_nms(all_tile_detections, slice_iou_threshold)

    final_predictions: list[dict[str, Any]] = []
    for det in merged:
        final_predictions.append(
            format_detection_dict(
                image_id=det["image_id"], category_id=det["category_id"], xyxy=det["bbox"], score=det["score"]
            )
        )

    return final_predictions


def predict_directory(
    input_dir: Path,
    model_path: str = "yolov8s.pt",
    confidence: float = 0.05,
    taxonomy_path: Path = Path("taxonomy.json"),
    annotations_path: Path = Path("test_images.json"),
    slicing: bool = False,
    tile_size: int = 1024,
    tile_overlap: float = 0.2,
    slice_iou_threshold: float = 0.5,
    max_detections_per_image: int | None = None,
    imgsz: int | None = 1280,
    iou: float = 0.6,
    tta: bool = False,
    wbf: bool = False,
) -> list[dict[str, Any]]:
    from ultralytics import YOLO

    model = YOLO(model_path)
    taxonomy = load_taxonomy(taxonomy_path)
    class_idx_to_category_id = taxonomy.class_idx_to_category_id
    filename_to_id = load_image_id_map(annotations_path)

    image_paths = iter_prediction_images(input_dir, filename_to_id)
    if not image_paths:
        print(
            f"WARNING: No prediction images found in {input_dir}", file=sys.stderr)
        return []

    predictions: list[dict[str, Any]] = []

    for image_path in image_paths:
        image_id = filename_to_id[image_path.name]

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
                imgsz=imgsz,
                iou=iou,
                tta=tta,
                wbf=wbf,
            )
        else:
            img_predictions = predict_image_fullframe(
                model=model,
                image_path=image_path,
                image_id=image_id,
                confidence=confidence,
                class_idx_to_category_id=class_idx_to_category_id,
                imgsz=imgsz,
                iou=iou,
                tta=tta,
            )

        if max_detections_per_image is not None and len(img_predictions) > max_detections_per_image:
            print(
                f"WARNING: Image {image_id} has {len(img_predictions)} detections. Truncating to {max_detections_per_image}.",
                file=sys.stderr,
            )
            img_predictions = sorted(img_predictions, key=lambda x: x["score"], reverse=True)[
                :max_detections_per_image]

        predictions.extend(img_predictions)

    return predictions
