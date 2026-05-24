"""CLI: enrich a COCO predictions.json with per-detection top-K class candidates.

Pipeline position (3-step OCR flow):

    uv run predict --confidence 0.001 ... --output predictions_raw.json
    uv run enrich-topk \\
        --predictions predictions_raw.json \\
        --images data/public_test/images \\
        --model runs/.../best.pt \\
        --output topk.json
    uv run ocr-rerank --topk topk.json --images ... --output predictions.json

The output topk.json schema matches what ``predict --save-topk`` writes, so the
existing :mod:`ocr_rerank_cli` consumes it without modification.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from team_15_detector.taxonomy import load_taxonomy
from team_15_detector.topk_enrich import enrich_detections_with_topk
from team_15_detector.train import resolve_device


def main() -> None:
    args = parse_args()

    if not args.predictions.exists():
        print(f"ERROR: predictions JSON not found: {args.predictions}", file=sys.stderr)
        sys.exit(1)
    if not args.images.is_dir():
        print(f"ERROR: images directory not found: {args.images}", file=sys.stderr)
        sys.exit(1)

    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    taxonomy = load_taxonomy(args.taxonomy)

    image_id_to_file = _load_image_id_map(args.annotations)
    category_id_to_class_idx = taxonomy.category_id_to_class_idx
    class_idx_to_category_id = taxonomy.class_idx_to_category_id

    grouped = _group_predictions_by_image(predictions, category_id_to_class_idx)
    if not grouped:
        print("ERROR: no usable predictions in input file", file=sys.stderr)
        sys.exit(1)

    from ultralytics import YOLO

    model = YOLO(str(args.model))
    resolved_device = resolve_device(args.device)
    if resolved_device != "cpu":
        model.to(resolved_device)
    print(f"Using inference device: {resolved_device} (requested: {args.device})", file=sys.stderr)

    try:
        from tqdm import tqdm

        iterator: Any = tqdm(grouped.items(), total=len(grouped), desc="Enrich top-K", file=sys.stderr, unit="img")
    except ImportError:
        iterator = grouped.items()

    topk_image_records: list[dict[str, Any]] = []
    topk_regions: list[dict[str, Any]] = []
    missing_files = 0

    for image_id, dets in iterator:
        file_name = image_id_to_file.get(image_id)
        if file_name is None:
            file_name = _guess_file_name_from_predictions(dets) or f"{image_id}.jpg"
        image_path = args.images / file_name
        if not image_path.exists():
            missing_files += 1
            continue
        try:
            with Image.open(image_path) as src:
                src.load()
                image = src.convert("RGB")
        except Exception as exc:
            print(f"WARNING: failed to read {image_path}: {exc}", file=sys.stderr)
            continue

        enriched = enrich_detections_with_topk(
            model,
            image,
            dets,
            class_idx_to_category_id=class_idx_to_category_id,
            device=resolved_device,
            k=args.k,
            crop_imgsz=args.crop_imgsz,
            crop_confidence=args.conf,
            pad_frac=args.pad_ratio,
            batch_size=args.batch_size,
            anchor_original=args.anchor_original,
        )

        topk_image_records.append({"image_id": image_id, "file_name": file_name})
        for det in enriched:
            x1, y1, x2, y2 = det["bbox"]
            topk_regions.append(
                {
                    "image_id": image_id,
                    "xyxy": [float(x1), float(y1), float(x2), float(y2)],
                    "top_k": [{"class_idx": int(cls), "score": float(score)} for cls, score in det["top_k"]],
                }
            )

    if missing_files:
        print(f"WARNING: skipped {missing_files} image(s) not present on disk under {args.images}", file=sys.stderr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "info": {
                    "model": str(args.model),
                    "source_predictions": str(args.predictions),
                    "confidence": float(args.conf),
                    "crop_imgsz": int(args.crop_imgsz),
                    "pad_ratio": float(args.pad_ratio),
                    "batch_size": int(args.batch_size),
                    "k": int(args.k),
                    "iou_threshold": None,  # n/a; enrichment uses crops, not IoU grouping
                },
                "images": topk_image_records,
                "regions": topk_regions,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    multi_candidate = sum(1 for r in topk_regions if len(r["top_k"]) >= 2)
    pct = (100.0 * multi_candidate / len(topk_regions)) if topk_regions else 0.0
    print(
        f"Wrote top-K candidates for {len(topk_image_records)} images "
        f"({len(topk_regions)} regions; {multi_candidate} multi-candidate, {pct:.1f}%) to {args.output}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Enrich COCO predictions with per-detection top-K candidates by re-running "
            "YOLO on each detection's crop. Output is consumed by `ocr-rerank`."
        )
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="COCO predictions JSON produced by `uv run predict ...`",
    )
    parser.add_argument(
        "--images",
        type=Path,
        required=True,
        help="Directory containing the source images referenced in predictions",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to the same YOLO weights used to produce --predictions",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("topk.json"),
        help="Where to write the top-K JSON (default: topk.json)",
    )
    parser.add_argument(
        "--taxonomy",
        type=Path,
        default=Path("taxonomy.json"),
        help="Path to taxonomy.json (default: taxonomy.json)",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("test_images.json"),
        help="image_id -> file_name lookup (default: test_images.json)",
    )
    parser.add_argument("--device", default="auto", help="Inference device: auto, 0, mps, cpu (default: auto)")
    parser.add_argument("--k", type=int, default=5, help="Top-K candidates to keep per region (default: 5)")
    parser.add_argument(
        "--crop-imgsz",
        type=int,
        default=320,
        help="Image size for the per-crop YOLO pass (default: 320)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help="Minimum confidence on the cropped re-run (default: 0.001; keep low to surface alternative classes)",
    )
    parser.add_argument(
        "--pad-ratio",
        type=float,
        default=0.10,
        help="Fractional padding around each box before cropping (default: 0.10)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of crops per GPU forward pass (default: 32)",
    )
    parser.add_argument(
        "--anchor-original",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Force each region's top-1 to be the original detection's (class, score) and "
            "push crop-derived alternates to positions 1..K. Default on, because crop "
            "classification on shelf-trained models can regress the top-1 (OOD single-bottle "
            "inputs). Disable only if your model was trained on isolated-crop inputs."
        ),
    )
    return parser.parse_args()


def _load_image_id_map(annotations_path: Path) -> dict[int, str]:
    """Load image_id -> file_name from a COCO-style annotations file."""
    if not annotations_path.exists():
        print(
            f"WARNING: {annotations_path} not found; will fall back to predictions for image filenames",
            file=sys.stderr,
        )
        return {}
    data = json.loads(annotations_path.read_text(encoding="utf-8"))
    images = data.get("images", [])
    return {int(image["id"]): str(image["file_name"]) for image in images}


def _group_predictions_by_image(
    predictions: list[dict[str, Any]],
    category_id_to_class_idx: dict[int, int],
) -> dict[int, list[dict[str, Any]]]:
    """Group COCO detections by image_id, converting [x,y,w,h] -> xyxy + filling class_idx."""
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for pred in predictions:
        try:
            image_id = int(pred["image_id"])
            category_id = int(pred["category_id"])
            x, y, w, h = pred["bbox"]
        except (KeyError, ValueError, TypeError):
            continue
        if w <= 0 or h <= 0:
            continue
        class_idx = pred.get("class_idx")
        if class_idx is None:
            class_idx = category_id_to_class_idx.get(category_id)
            if class_idx is None:
                continue
        grouped[image_id].append(
            {
                "image_id": image_id,
                "category_id": category_id,
                "class_idx": int(class_idx),
                "score": float(pred.get("score", 0.0)),
                "bbox": [float(x), float(y), float(x + w), float(y + h)],
            }
        )
    return grouped


def _guess_file_name_from_predictions(predictions: list[dict[str, Any]]) -> str | None:
    for pred in predictions:
        name = pred.get("file_name")
        if isinstance(name, str) and name:
            return name
    return None


if __name__ == "__main__":
    main()
