from __future__ import annotations

import argparse
import sys
from pathlib import Path

from team_15_detector.inference import predict_directory
from team_15_detector.submission import write_predictions
from team_15_detector.taxonomy import load_taxonomy as _load_taxonomy


def load_taxonomy(path: Path = Path("taxonomy.json")) -> dict[int, int]:
    if not path.exists():
        return {}
    taxonomy = _load_taxonomy(path)
    return taxonomy.class_idx_to_category_id


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run object detection and produce COCO-format predictions")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory containing input images",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("predictions.json"),
        help="Output path for predictions JSON (default: predictions.json)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8s.pt",
        help="Path to YOLO model weights (default: yolov8s.pt pretrained)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.05,
        help="Minimum confidence threshold (default: 0.05; lower is better for mAP)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="Inference image size (default: 1280)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.6,
        help="IoU threshold for NMS (default: 0.6)",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Enable test-time augmentation (multi-scale + flip; +1-2 mAP, slower)",
    )
    parser.add_argument(
        "--taxonomy",
        type=Path,
        default=Path("taxonomy.json"),
        help="Path to taxonomy.json for category mapping",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("test_images.json"),
        help="Path to test_images.json for image_id mapping (default: test_images.json)",
    )

    # Slicing arguments
    parser.add_argument(
        "--slicing",
        action="store_true",
        help="Enable sliced (tiled) inference",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=1024,
        help="Size of the tiles for sliced inference (default: 1024)",
    )
    parser.add_argument(
        "--tile-overlap",
        type=float,
        default=0.2,
        help="Overlap fraction between tiles (default: 0.2)",
    )
    parser.add_argument(
        "--slice-iou-threshold",
        type=float,
        default=0.5,
        help="IoU threshold for NMS when merging slices (default: 0.5)",
    )
    parser.add_argument(
        "--wbf",
        action="store_true",
        help="Use Weighted Boxes Fusion instead of NMS for merging tile detections (better accuracy)",
    )
    parser.add_argument(
        "--max-detections-per-image",
        type=int,
        default=None,
        help="Safety limit for maximum detections per image",
    )

    args = parser.parse_args()

    if not args.input.is_dir():
        print(f"ERROR: {args.input} is not a directory", file=sys.stderr)
        sys.exit(1)

    predictions = predict_directory(
        input_dir=args.input,
        model_path=args.model,
        confidence=args.confidence,
        taxonomy_path=args.taxonomy,
        annotations_path=args.annotations,
        slicing=args.slicing,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        slice_iou_threshold=args.slice_iou_threshold,
        max_detections_per_image=args.max_detections_per_image,
        imgsz=args.imgsz,
        iou=args.iou,
        tta=args.tta,
        wbf=args.wbf,
    )

    write_predictions(
        predictions,
        args.output,
        annotations_path=args.annotations,
        taxonomy_path=args.taxonomy,
    )
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
