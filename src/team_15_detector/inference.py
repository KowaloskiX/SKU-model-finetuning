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
from team_15_detector.tta_wbf import Detection, fuse_wbf

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def load_image_id_map(annotations_path: Path) -> dict[str, int]:
    """Load mapping from file name to image_id from COCO-like annotations."""
    if not annotations_path.exists():
        print(f"WARNING: {annotations_path} not found, image_id mapping unavailable", file=sys.stderr)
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


def _xyxy_dicts_to_detection(dicts: list[dict[str, Any]]) -> Detection:
    """Pack a list of {bbox: xyxy, score, class_idx} dicts into a Detection."""
    import numpy as np

    if not dicts:
        return Detection.empty()
    xyxy = np.array([d["bbox"] for d in dicts], dtype=np.float32)
    scores = np.array([d["score"] for d in dicts], dtype=np.float32)
    labels = np.array([d["class_idx"] for d in dicts], dtype=np.int64)
    return Detection(xyxy=xyxy, scores=scores, labels=labels)


def _coco_dicts_to_detection(dicts: list[dict[str, Any]]) -> Detection:
    """Pack a list of {bbox: [x,y,w,h], score, class_idx} dicts into a Detection (xyxy)."""
    import numpy as np

    if not dicts:
        return Detection.empty()
    xyxy = np.array(
        [[d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]] for d in dicts],
        dtype=np.float32,
    )
    scores = np.array([d["score"] for d in dicts], dtype=np.float32)
    labels = np.array([d["class_idx"] for d in dicts], dtype=np.int64)
    return Detection(xyxy=xyxy, scores=scores, labels=labels)


def _detection_to_coco_dicts(
    detection: Detection,
    image_id: int,
    class_idx_to_category_id: dict[int, int],
    include_class_idx: bool = False,
) -> list[dict[str, Any]]:
    """Convert a Detection back to COCO-format list[dict]."""
    out: list[dict[str, Any]] = []
    for i in range(len(detection)):
        cls_idx = int(detection.labels[i])
        cat_id = class_idx_to_category_id.get(cls_idx)
        if cat_id is None:
            continue
        x1, y1, x2, y2 = detection.xyxy[i].tolist()
        formatted = format_detection_dict(
            image_id=image_id,
            category_id=cat_id,
            class_idx=cls_idx if include_class_idx else None,
            xyxy=[float(x1), float(y1), float(x2), float(y2)],
            score=float(detection.scores[i]),
        )
        if formatted is not None:
            out.append(formatted)
    return out


def _diou_nms_dicts(detections: list[dict[str, Any]], iou_threshold: float) -> list[dict[str, Any]]:
    """Apply class-aware DIoU-NMS to slice-stage detections (xyxy in dicts)."""
    from team_15_detector.diou_nms import diou_nms as _diou

    if not detections:
        return []
    det_obj = _xyxy_dicts_to_detection(detections)
    kept = _diou(det_obj, iou_threshold=iou_threshold, class_agnostic=False)
    kept_idx = set()
    # Re-associate kept boxes to original dicts by box equality (small N).
    # Simpler: rebuild list[dict] from kept arrays using fields shared by each original detection.
    out: list[dict[str, Any]] = []
    for i in range(len(kept)):
        x1, y1, x2, y2 = kept.xyxy[i].tolist()
        cls_idx = int(kept.labels[i])
        score = float(kept.scores[i])
        # Find first matching dict to preserve image_id/category_id (they're consistent per cls_idx anyway).
        # Fallback: rebuild from class_idx -> category_id via any dict with same class_idx.
        matching = next((d for d in detections if d["class_idx"] == cls_idx), None)
        if matching is None:
            continue
        out.append(
            {
                "category_id": matching["category_id"],
                "class_idx": cls_idx,
                "score": score,
                "bbox": [x1, y1, x2, y2],
                "image_id": matching["image_id"],
            }
        )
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
    imgsz: int | None = None,
    tta: bool = False,
    half: bool = False,
    model_max_det: int = 300,
) -> list[dict[str, Any]]:
    extra: dict[str, Any] = {}
    if imgsz is not None:
        extra["imgsz"] = imgsz
    if tta:
        extra["augment"] = True
    if half:
        extra["half"] = True
    if model_max_det:
        extra["max_det"] = model_max_det
    results = model(str(image_path), conf=confidence,
                    device=device, verbose=False, **extra)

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
    imgsz: int | None = None,
    tta: bool = False,
    diou_nms: bool = False,
    half: bool = False,
    model_max_det: int = 300,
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
        batch_tiles = tiles[batch_start : batch_start + tile_batch_size]
        batch_imgs = [img.crop((x1, y1, x2, y2)) for (x1, y1, x2, y2) in batch_tiles]

        sliced_extra: dict[str, Any] = {}
        if imgsz is not None:
            sliced_extra["imgsz"] = imgsz
        if tta:
            sliced_extra["augment"] = True
        if half:
            sliced_extra["half"] = True
        if model_max_det:
            sliced_extra["max_det"] = model_max_det
        results = model(batch_imgs, conf=confidence,
                        device=device, verbose=False, **sliced_extra)

        # Ultralytics returns one Result per input image, in the same order
        for tile_coords, result in zip(batch_tiles, results):
            tx1, ty1, _, _ = tile_coords
            boxes = result.boxes
            if boxes is None:
                continue
            for idx in range(len(boxes)):
                category_id = class_idx_to_category_id.get(int(boxes.cls[idx].item()))
                if category_id is None:
                    continue

                local_xyxy = list(boxes.xyxy[idx].tolist())
                global_xyxy = map_tile_box_to_global(tx1, ty1, local_xyxy)

                # Clip to global image bounds just in case of padding/rounding issues
                global_xyxy = list(
                    clip_box_to_image(global_xyxy[0], global_xyxy[1], global_xyxy[2], global_xyxy[3], image_w, image_h)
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

    if diou_nms:
        merged = _diou_nms_dicts(all_tile_detections, slice_iou_threshold)
    else:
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


def _build_topk_from_predictions(img_predictions: list[dict[str, Any]], *, k: int = 10, iou_threshold: float = 0.85):
    """Group COCO-format predictions into top-K candidates per region.

    Returns a DetectionWithTopK or None when no prediction carries class_idx
    (which means the upstream call didn't request include_class_idx).
    """
    import numpy as np

    from team_15_detector.grouping import group_detections_to_topk

    xyxy_list = []
    scores_list = []
    labels_list = []
    for p in img_predictions:
        if "class_idx" not in p:
            continue
        x, y, w, h = p["bbox"]
        xyxy_list.append([x, y, x + w, y + h])
        scores_list.append(p["score"])
        labels_list.append(p["class_idx"])

    if not xyxy_list:
        return None

    return group_detections_to_topk(
        np.array(xyxy_list, dtype=np.float32),
        np.array(scores_list, dtype=np.float32),
        np.array(labels_list, dtype=np.int64),
        k=k,
        iou_threshold=iou_threshold,
    )


def predict_directory(
    input_dir: Path,
    model_path: str = "yolov8n.pt",
    confidence: float = 0.25,
    taxonomy_path: Path = Path("taxonomy.json"),
    annotations_path: Path = Path("test_images.json"),
    device: str = "auto",
    imgsz: int | None = None,
    tta: bool = False,
    half: bool = False,
    fuse: bool = True,
    model_max_det: int = 300,
    slicing: bool = False,
    tile_size: int = 1024,
    tile_overlap: float = 0.2,
    slice_iou_threshold: float = 0.5,
    diou_nms: bool = False,
    max_detections_per_image: int | None = None,
    rollup: bool = False,
    rollup_hierarchy_path: Path = Path("hierarchy_map.json"),
    rollup_primary_threshold: float = 0.5,
    rollup_threshold: float = 0.6,
    save_topk_path: Path | None = None,
    topk_k: int = 10,
    topk_iou_threshold: float = 0.85,
    crop_refine: bool = False,
    crop_refine_imgsz: int = 640,
    crop_refine_only_below_conf: float = 0.50,
    crop_refine_override_margin: float = 0.10,
    ensemble_paths: list[str] | None = None,
    ensemble_iou: float = 0.55,
    ensemble_conf_type: str = "avg",
) -> list[dict[str, Any]]:
    from ultralytics import YOLO

    resolved_device = resolve_device(device)
    print(
        f"Using inference device: {resolved_device} (requested: {device})", file=sys.stderr)

    all_model_paths: list[str] = [model_path]
    if ensemble_paths:
        all_model_paths.extend(ensemble_paths)

    models: list[Any] = []
    for mp in all_model_paths:
        m = YOLO(mp)
        if resolved_device != "cpu":
            m.to(resolved_device)
        if fuse:
            try:
                m.fuse()
            except Exception as exc:
                print(f"WARNING: model.fuse() failed for {mp}: {exc}", file=sys.stderr)
        models.append(m)
    print(
        f"Loaded {len(models)} model(s) for inference: {all_model_paths} "
        f"(half={half}, fuse={fuse}, model_max_det={model_max_det})",
        file=sys.stderr,
    )
    # First model is the "primary" used for crop-refine + non-ensemble paths.
    model = models[0]

    taxonomy = load_taxonomy(taxonomy_path)
    class_idx_to_category_id = taxonomy.class_idx_to_category_id
    filename_to_id = load_image_id_map(annotations_path)

    hierarchy_map = None
    if rollup:
        from team_15_detector.rollup import load_hierarchy_map

        if not rollup_hierarchy_path.exists():
            print(f"WARNING: rollup enabled but {rollup_hierarchy_path} not found. Rollup will be disabled.", file=sys.stderr)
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
    need_topk = rollup or save_topk_path is not None

    print(
        f"Predicting {total} images "
        f"(model={model_path}, device={resolved_device}, slicing={slicing}, "
        f"tile_size={tile_size}, conf={confidence}, rollup={rollup}, save_topk={save_topk_path is not None})",
        file=sys.stderr,
        flush=True,
    )

    predictions: list[dict[str, Any]] = []
    topk_regions: list[dict[str, Any]] = []
    topk_image_records: list[dict[str, Any]] = []
    iterator = tqdm(image_paths, desc="Predict", file=sys.stderr, unit="img") if tqdm else image_paths

    import time

    start = time.time()
    for i, image_path in enumerate(iterator, 1):
        if tqdm is None and (i == 1 or i % 10 == 0 or i == total):
            elapsed = time.time() - start
            rate = i / elapsed if elapsed > 0 else 0
            eta = (total - i) / rate if rate > 0 else 0
            print(f"[{i}/{total}] elapsed={elapsed:.1f}s rate={rate:.2f}img/s eta={eta:.0f}s", file=sys.stderr, flush=True)
        image_id = filename_to_id[image_path.name]

        # Include class_idx in detections whenever any downstream step needs it:
        # rollup / save-topk (grouping), crop_refine (reassignment), or ensemble
        # (WBF fusion on the model's native label space).
        ensemble_active = len(models) > 1
        need_class_idx = need_topk or crop_refine or ensemble_active

        def _run_one(m: Any) -> list[dict[str, Any]]:
            if slicing:
                return predict_image_sliced(
                    model=m,
                    image_path=image_path,
                    image_id=image_id,
                    confidence=confidence,
                    class_idx_to_category_id=class_idx_to_category_id,
                    tile_size=tile_size,
                    tile_overlap=tile_overlap,
                    slice_iou_threshold=slice_iou_threshold,
                    device=resolved_device,
                    include_class_idx=need_class_idx,
                    imgsz=imgsz,
                    tta=tta,
                    diou_nms=diou_nms,
                    half=half,
                    model_max_det=model_max_det,
                )
            return predict_image_fullframe(
                model=m,
                image_path=image_path,
                image_id=image_id,
                confidence=confidence,
                class_idx_to_category_id=class_idx_to_category_id,
                device=resolved_device,
                include_class_idx=need_class_idx,
                imgsz=imgsz,
                tta=tta,
                half=half,
                model_max_det=model_max_det,
            )

        if ensemble_active:
            per_model_detections: list[Detection] = []
            for m in models:
                model_dets = _run_one(m)
                # Filter dicts missing class_idx (shouldn't happen with need_class_idx=True,
                # but defensive against category-mapping drops).
                model_dets = [d for d in model_dets if "class_idx" in d]
                per_model_detections.append(_coco_dicts_to_detection(model_dets))

            with Image.open(image_path) as src_img:
                src_img.load()
                ensemble_w, ensemble_h = src_img.size

            fused = fuse_wbf(
                per_model_detections,
                image_w=ensemble_w,
                image_h=ensemble_h,
                iou_thr=ensemble_iou,
                conf_type=ensemble_conf_type,
            )
            img_predictions = _detection_to_coco_dicts(
                fused,
                image_id=image_id,
                class_idx_to_category_id=class_idx_to_category_id,
                include_class_idx=need_class_idx,
            )
        else:
            img_predictions = _run_one(model)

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
            # keeping class_idx whenever any downstream step still needs it.
            img_predictions = [
                formatted
                for det in refined
                if (
                    formatted := format_detection_dict(
                        image_id=det["image_id"],
                        category_id=det["category_id"],
                        class_idx=det["class_idx"] if need_class_idx else None,
                        xyxy=det["bbox"],
                        score=det["score"],
                    )
                )
                is not None
            ]

        det_topk = None
        if need_topk:
            det_topk = _build_topk_from_predictions(img_predictions, k=topk_k, iou_threshold=topk_iou_threshold)

        if save_topk_path is not None and det_topk is not None and len(det_topk) > 0:
            topk_image_records.append({"image_id": image_id, "file_name": image_path.name})
            for region_idx in range(len(det_topk)):
                topk_labels = det_topk.top_k_labels[region_idx].tolist()
                topk_scores = det_topk.top_k_scores[region_idx].tolist()
                top_k_entries = [
                    {"class_idx": int(label), "score": float(score)}
                    for label, score in zip(topk_labels, topk_scores)
                    if int(label) >= 0
                ]
                topk_regions.append(
                    {
                        "image_id": image_id,
                        "xyxy": [float(v) for v in det_topk.xyxy[region_idx].tolist()],
                        "top_k": top_k_entries,
                    }
                )

        if rollup and hierarchy_map is not None:
            from team_15_detector.rollup import taxonomic_rollup, to_coco_records

            if det_topk is not None and len(det_topk) > 0:
                rolled_up_det = taxonomic_rollup(
                    det_topk,
                    hierarchy_map,
                    class_idx_to_category_id,
                    primary_threshold=rollup_primary_threshold,
                    rollup_threshold=rollup_threshold,
                )

                img_predictions = to_coco_records(rolled_up_det, image_id, class_idx_to_category_id)
            else:
                img_predictions = []

        if max_detections_per_image is not None and len(img_predictions) > max_detections_per_image:
            print(
                f"WARNING: Image {image_id} has {len(img_predictions)} detections. Truncating to {max_detections_per_image}.",
                file=sys.stderr,
            )
            img_predictions = sorted(img_predictions, key=lambda x: x["score"], reverse=True)[:max_detections_per_image]

        predictions.extend(img_predictions)

    if save_topk_path is not None:
        save_topk_path.parent.mkdir(parents=True, exist_ok=True)
        save_topk_path.write_text(
            json.dumps(
                {
                    "info": {
                        "model": str(model_path),
                        "confidence": float(confidence),
                        "slicing": bool(slicing),
                        "k": int(topk_k),
                        "iou_threshold": float(topk_iou_threshold),
                    },
                    "images": topk_image_records,
                    "regions": topk_regions,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"Saved top-K candidates for {len(topk_image_records)} images ({len(topk_regions)} regions) to {save_topk_path}",
            file=sys.stderr,
        )

    return predictions
