"""Strategy-B inference: detect bottles → crop → embed → match → emit COCO.

CLI mirrors the top-level ``predict.py`` so it can be swapped in transparently.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from team_15_detector.inference import (
    IMAGE_EXTENSIONS,
    format_detection_dict,
    iter_prediction_images,
    load_image_id_map,
)
from team_15_detector.slicing import (
    clip_box_to_image,
    generate_tiles,
    map_tile_box_to_global,
    merge_detections_nms,
)
from team_15_detector.strategy_b.classifier import GalleryClassifier
from team_15_detector.submission import write_predictions


def main() -> None:
    args = _parse_args()
    if not args.input.is_dir():
        print(f"ERROR: {args.input} is not a directory", file=sys.stderr)
        sys.exit(1)

    predictions = predict_directory(
        input_dir=args.input,
        detector_model=args.detector,
        gallery_path=args.gallery,
        taxonomy_path=args.taxonomy,
        annotations_path=args.annotations,
        confidence=args.confidence,
        imgsz=args.imgsz,
        iou=args.iou,
        tta=args.tta,
        slicing=args.slicing,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        slice_iou_threshold=args.slice_iou_threshold,
        max_detections_per_image=args.max_detections_per_image,
        classifier_top_k=args.classifier_top_k,
        crop_pad=args.crop_pad,
        score_blend=args.score_blend,
    )

    write_predictions(
        predictions,
        args.output,
        annotations_path=args.annotations,
        taxonomy_path=args.taxonomy,
    )
    print(f"Wrote {len(predictions)} predictions to {args.output}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strategy B: detect + embedding-gallery classify")
    parser.add_argument("--input", type=Path, required=True, help="Directory containing input images")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("test-submissions/strategy_b_predictions.json"),
        help="Output COCO predictions JSON",
    )
    parser.add_argument(
        "--detector",
        type=str,
        required=True,
        help="Path to the single-class YOLO detector weights (trained via strategy_b/train_detector.py)",
    )
    parser.add_argument(
        "--gallery",
        type=Path,
        required=True,
        help="Path to the gallery .pt file produced by strategy_b/gallery.py",
    )
    parser.add_argument("--taxonomy", type=Path, default=Path("taxonomy.json"))
    parser.add_argument("--annotations", type=Path, default=Path("test_images.json"))
    parser.add_argument("--confidence", type=float, default=0.05)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--slicing", action="store_true")
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--tile-overlap", type=float, default=0.2)
    parser.add_argument("--slice-iou-threshold", type=float, default=0.5)
    parser.add_argument("--max-detections-per-image", type=int, default=None)
    parser.add_argument("--classifier-top-k", type=int, default=5)
    parser.add_argument(
        "--crop-pad",
        type=float,
        default=0.05,
        help="Pad each detection box by this fraction before sending to the classifier",
    )
    parser.add_argument(
        "--score-blend",
        type=float,
        default=0.5,
        help="Weight of the detector confidence in the final score (0 = classifier only, 1 = detector only)",
    )
    return parser.parse_args()


def predict_directory(
    *,
    input_dir: Path,
    detector_model: str,
    gallery_path: Path,
    taxonomy_path: Path,
    annotations_path: Path,
    confidence: float = 0.05,
    imgsz: int = 1280,
    iou: float = 0.6,
    tta: bool = False,
    slicing: bool = False,
    tile_size: int = 1024,
    tile_overlap: float = 0.2,
    slice_iou_threshold: float = 0.5,
    max_detections_per_image: int | None = None,
    classifier_top_k: int = 5,
    crop_pad: float = 0.05,
    score_blend: float = 0.5,
) -> list[dict[str, Any]]:
    from ultralytics import YOLO

    detector = YOLO(detector_model)
    classifier = GalleryClassifier(gallery_path=gallery_path, top_k=classifier_top_k)

    filename_to_id = load_image_id_map(annotations_path)
    image_paths = iter_prediction_images(input_dir, filename_to_id)
    if not image_paths:
        print(f"WARNING: No prediction images found in {input_dir}", file=sys.stderr)
        return []

    predictions: list[dict[str, Any]] = []

    for image_path in image_paths:
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        image_id = filename_to_id[image_path.name]
        try:
            pil_image = Image.open(image_path)
            pil_image.load()
        except Exception as exc:
            print(f"WARNING: failed to read {image_path}: {exc}", file=sys.stderr)
            continue

        if slicing:
            detections = _detect_sliced(
                detector=detector,
                pil_image=pil_image,
                confidence=confidence,
                imgsz=imgsz,
                iou=iou,
                tta=tta,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
                slice_iou_threshold=slice_iou_threshold,
            )
        else:
            detections = _detect_fullframe(
                detector=detector,
                image_path=image_path,
                confidence=confidence,
                imgsz=imgsz,
                iou=iou,
                tta=tta,
                image_size=pil_image.size,
            )

        if not detections:
            continue

        crops = [_crop_xyxy(pil_image, det["xyxy"], pad=crop_pad) for det in detections]
        classifications = classifier.classify(crops)

        for det, classification in zip(detections, classifications, strict=True):
            final_score = score_blend * det["score"] + (1.0 - score_blend) * classification.score
            final_score = min(max(final_score, 1e-4), 1.0)
            predictions.append(
                format_detection_dict(
                    image_id=image_id,
                    category_id=classification.category_id,
                    xyxy=det["xyxy"],
                    score=final_score,
                )
            )

        if max_detections_per_image is not None and len(predictions) > 0:
            # Trim per-image only, not globally.
            this_image = [p for p in predictions if p["image_id"] == image_id]
            other = [p for p in predictions if p["image_id"] != image_id]
            this_image.sort(key=lambda p: p["score"], reverse=True)
            if len(this_image) > max_detections_per_image:
                print(
                    f"WARNING: Image {image_id} has {len(this_image)} detections. Truncating to {max_detections_per_image}.",
                    file=sys.stderr,
                )
                this_image = this_image[:max_detections_per_image]
            predictions = other + this_image

    return predictions


def _detect_fullframe(
    *,
    detector: Any,
    image_path: Path,
    confidence: float,
    imgsz: int,
    iou: float,
    tta: bool,
    image_size: tuple[int, int],
) -> list[dict[str, Any]]:
    results = detector(
        str(image_path),
        conf=confidence,
        iou=iou,
        imgsz=imgsz,
        augment=tta,
        verbose=False,
    )
    detections: list[dict[str, Any]] = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for idx in range(len(boxes)):
            xyxy = list(boxes.xyxy[idx].tolist())
            xyxy = list(clip_box_to_image(xyxy[0], xyxy[1], xyxy[2], xyxy[3], image_size[0], image_size[1]))
            detections.append(
                {
                    "xyxy": xyxy,
                    "score": float(boxes.conf[idx].item()),
                }
            )
    return detections


def _detect_sliced(
    *,
    detector: Any,
    pil_image: Image.Image,
    confidence: float,
    imgsz: int,
    iou: float,
    tta: bool,
    tile_size: int,
    tile_overlap: float,
    slice_iou_threshold: float,
) -> list[dict[str, Any]]:
    image_w, image_h = pil_image.size
    tiles = generate_tiles(image_w, image_h, tile_size, tile_overlap)
    tile_dets: list[dict[str, Any]] = []
    for x1, y1, x2, y2 in tiles:
        tile_img = pil_image.crop((x1, y1, x2, y2))
        results = detector(
            tile_img,
            conf=confidence,
            iou=iou,
            imgsz=imgsz,
            augment=tta,
            verbose=False,
        )
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for idx in range(len(boxes)):
                local_xyxy = list(boxes.xyxy[idx].tolist())
                global_xyxy = map_tile_box_to_global(x1, y1, local_xyxy)
                global_xyxy = list(
                    clip_box_to_image(global_xyxy[0], global_xyxy[1], global_xyxy[2], global_xyxy[3], image_w, image_h)
                )
                tile_dets.append(
                    {
                        "category_id": 0,  # single-class detector — placeholder; classifier fills in
                        "score": float(boxes.conf[idx].item()),
                        "bbox": global_xyxy,
                    }
                )

    merged = merge_detections_nms(tile_dets, slice_iou_threshold)
    return [{"xyxy": det["bbox"], "score": det["score"]} for det in merged]


def _crop_xyxy(image: Image.Image, xyxy: list[float], *, pad: float) -> Image.Image:
    x1, y1, x2, y2 = xyxy
    w = x2 - x1
    h = y2 - y1
    pad_x = w * pad
    pad_y = h * pad
    image_w, image_h = image.size
    cx1 = max(0.0, x1 - pad_x)
    cy1 = max(0.0, y1 - pad_y)
    cx2 = min(float(image_w), x2 + pad_x)
    cy2 = min(float(image_h), y2 + pad_y)
    if cx2 <= cx1 or cy2 <= cy1:
        # degenerate; return a tiny stub so embedding doesn't crash
        cx2 = cx1 + 1
        cy2 = cy1 + 1
    return image.crop((int(cx1), int(cy1), int(cx2), int(cy2))).convert("RGB")


if __name__ == "__main__":
    main()
