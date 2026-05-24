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
    parser = argparse.ArgumentParser(description="Run object detection and produce COCO-format predictions")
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
        default="runs/train/yolo11m-hierarchical-r1/weights/best.pt",
        help="Path to YOLO model weights (default: yolo11m hierarchical fine-tuned weights)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.001,
        help=(
            "Minimum confidence threshold (default: 0.001). mAP rewards recall, so keep this very low "
            "and let the evaluation sweep handle precision/recall trade-off."
        ),
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Ultralytics inference device: auto, 0, 0,1, mps, or cpu (default: auto)",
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
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Inference image size passed to model() (default: None = Ultralytics' default 640). Set to match training imgsz for best results.",
    )
    parser.add_argument(
        "--tta",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Ultralytics built-in test-time augmentation (multi-scale + hflip). ~3x slower per image.",
    )
    parser.add_argument(
        "--half",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run inference in FP16. ~1.5-2x faster on MPS / CUDA with no measurable mAP cost on YOLO.",
    )
    parser.add_argument(
        "--fuse",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Call model.fuse() (Conv+BN layer fusion) on each loaded model. ~10-15%% faster. Default: on.",
    )
    parser.add_argument(
        "--model-max-det",
        type=int,
        default=300,
        help="Cap on detections emitted by Ultralytics' internal NMS per image (default: 300). With --confidence near 0 this prevents NMS-time-limit blowups when thousands of low-conf candidates pile up.",
    )

    # Ensemble arguments
    parser.add_argument(
        "--ensemble",
        type=str,
        default=None,
        help="Comma-separated list of additional model weights to ensemble via WBF (e.g. 'a/best.pt,b/best.pt'). The --model flag is always included as the first member.",
    )
    parser.add_argument(
        "--ensemble-iou",
        type=float,
        default=0.55,
        help="IoU threshold used by WBF when fusing ensemble predictions (default: 0.55)",
    )
    parser.add_argument(
        "--ensemble-conf-type",
        type=str,
        default="avg",
        choices=["avg", "max", "box_and_model_avg", "absent_model_aware_avg"],
        help="WBF score combiner (default: avg)",
    )

    # DIoU-NMS for slice-merge step
    parser.add_argument(
        "--diou-nms",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use DIoU-NMS instead of plain IoU-NMS when merging detections across tiles (only meaningful with --slicing).",
    )

    # Slicing arguments
    parser.add_argument(
        "--slicing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable sliced (tiled) inference (default: off; empirically hurts mAP on this dataset)",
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
        "--max-detections-per-image",
        type=int,
        default=300,
        help=(
            "Cap on detections per image (default: 300). With low --confidence, the model can emit "
            "thousands per image; this keeps the JSON under the submission size limit while still "
            "being far above any realistic recall floor."
        ),
    )

    # Top-K export (for OCR rerank or other post-processing)
    parser.add_argument(
        "--save-topk",
        type=Path,
        default=None,
        help="If set, also write per-region top-K class candidates to this JSON path. "
        "Required input for `ocr-rerank`. Use with a low --confidence (e.g. 0.05) so "
        "multiple class hypotheses survive per region.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=10,
        help="K for top-K candidates per region when --save-topk is used (default: 10).",
    )
    parser.add_argument(
        "--topk-iou-threshold",
        type=float,
        default=0.85,
        help="IoU threshold for grouping overlapping boxes into a single region (default: 0.85).",
    )

    # Rollup arguments
    parser.add_argument(
        "--rollup",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable hierarchical rollup post-processing (default: off; flip to verify it actually helps on this dataset)",
    )
    parser.add_argument(
        "--rollup-hierarchy",
        type=Path,
        default=Path("hierarchy_map.json"),
        help="Path to hierarchy_map.json for rollup",
    )
    parser.add_argument(
        "--rollup-primary-threshold",
        type=float,
        default=0.5,
        help="Primary score threshold for rollup",
    )
    parser.add_argument(
        "--rollup-threshold",
        type=float,
        default=0.6,
        help="General rollup threshold",
    )

    # Crop-and-reclassify arguments
    parser.add_argument(
        "--crop-refine",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Re-classify each detection by cropping it and re-running the model "
            "(default: off; risks confusing the shelf-trained detector with out-of-distribution "
            "single-bottle crops)."
        ),
    )
    parser.add_argument(
        "--crop-refine-imgsz",
        type=int,
        default=640,
        help="Image size used when re-running the model on each cropped detection (default: 640)",
    )
    parser.add_argument(
        "--crop-refine-only-below-conf",
        type=float,
        default=0.50,
        help=(
            "Only refine detections whose original confidence is below this value (default: 0.50). "
            "Use 1.01 to refine every detection."
        ),
    )
    parser.add_argument(
        "--crop-refine-override-margin",
        type=float,
        default=0.10,
        help="Minimum confidence improvement required to swap the class label (default: 0.10)",
    )

    args = parser.parse_args()

    if not args.input.is_dir():
        print(f"ERROR: {args.input} is not a directory", file=sys.stderr)
        sys.exit(1)

    ensemble_paths = (
        [p.strip() for p in args.ensemble.split(",") if p.strip()]
        if args.ensemble
        else []
    )

    predictions = predict_directory(
        input_dir=args.input,
        model_path=args.model,
        confidence=args.confidence,
        taxonomy_path=args.taxonomy,
        annotations_path=args.annotations,
        device=args.device,
        imgsz=args.imgsz,
        tta=args.tta,
        half=args.half,
        fuse=args.fuse,
        model_max_det=args.model_max_det,
        slicing=args.slicing,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        slice_iou_threshold=args.slice_iou_threshold,
        diou_nms=args.diou_nms,
        max_detections_per_image=args.max_detections_per_image,
        rollup=args.rollup,
        rollup_hierarchy_path=args.rollup_hierarchy,
        rollup_primary_threshold=args.rollup_primary_threshold,
        rollup_threshold=args.rollup_threshold,
        save_topk_path=args.save_topk,
        topk_k=args.topk,
        topk_iou_threshold=args.topk_iou_threshold,
        crop_refine=args.crop_refine,
        crop_refine_imgsz=args.crop_refine_imgsz,
        crop_refine_only_below_conf=args.crop_refine_only_below_conf,
        crop_refine_override_margin=args.crop_refine_override_margin,
        ensemble_paths=ensemble_paths,
        ensemble_iou=args.ensemble_iou,
        ensemble_conf_type=args.ensemble_conf_type,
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
