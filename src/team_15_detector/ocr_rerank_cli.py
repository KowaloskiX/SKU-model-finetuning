"""OCR rerank CLI: consume a top-K JSON, write a final COCO predictions.json.

Pipeline (production flow):

    # one-time per dataset
    uv run build-ocr-lexicon \\
        --source DPR_MIR_3963_QUALITY_EVALUATION_09072025 \\
        --output data/ocr_lexicon.json

    # at submission time
    uv run predict \\
        --input data/public_test/images \\
        --model runs/.../best.pt \\
        --confidence 0.05 \\
        --output predictions_raw.json \\
        --save-topk topk.json

    uv run ocr-rerank \\
        --topk topk.json \\
        --images data/public_test/images \\
        --taxonomy taxonomy.json \\
        --lexicon data/ocr_lexicon.json \\
        --output submissions/predictions.json

If --lexicon is omitted or missing, the reranker falls back to heuristic
brand/age/volume tokens derived from class names — still useful, but the
observed-token lexicon usually adds 0.3-1 mAP on top.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from team_15_detector.ocr_rerank import (
    OCREngine,
    RerankConfig,
    apply_ocr_rerank,
    build_lexicon_from_hierarchy,
    build_lexicon_from_taxonomy,
    merge_lexicon_with_observed,
)
from team_15_detector.rollup import DetectionWithTopK
from team_15_detector.submission import write_predictions
from team_15_detector.taxonomy import Taxonomy, load_taxonomy

# Per-worker globals, populated by _worker_init when running with --workers > 1.
_WORKER_ENGINE: Any = None
_WORKER_LEXICON: dict[int, Any] | None = None
_WORKER_CONFIG: RerankConfig | None = None
_WORKER_TAXONOMY: Taxonomy | None = None
_WORKER_IMAGES_DIR: Path | None = None


def main() -> None:
    args = parse_args()

    topk_path: Path = args.topk
    images_dir: Path = args.images
    output_path: Path = args.output

    if not topk_path.exists():
        print(f"ERROR: top-K JSON not found: {topk_path}", file=sys.stderr)
        sys.exit(1)
    if not images_dir.is_dir():
        print(f"ERROR: images directory not found: {images_dir}", file=sys.stderr)
        sys.exit(1)

    topk_data = json.loads(topk_path.read_text(encoding="utf-8"))
    taxonomy = load_taxonomy(args.taxonomy)

    if args.hierarchy_map is not None and args.hierarchy_map.exists():
        lexicon = build_lexicon_from_hierarchy(taxonomy, args.hierarchy_map)
        print(f"Loaded hierarchy from {args.hierarchy_map} for triage", file=sys.stderr)
    else:
        lexicon = build_lexicon_from_taxonomy(taxonomy)
        if args.hierarchy_map is not None:
            print(
                f"NOTE: --hierarchy-map {args.hierarchy_map} not found; falling back to heuristic brand-token triage",
                file=sys.stderr,
            )
    if args.lexicon is not None and args.lexicon.exists():
        lexicon = merge_lexicon_with_observed(lexicon, args.lexicon)
        print(f"Loaded observed-token lexicon from {args.lexicon}", file=sys.stderr)
    elif args.lexicon is not None:
        print(
            f"WARNING: --lexicon {args.lexicon} not found; falling back to heuristic-only lexicon from class names",
            file=sys.stderr,
        )

    config = RerankConfig(
        conf_threshold=args.ocr_conf_threshold,
        margin_threshold=args.ocr_margin_threshold,
        blend_alpha=args.blend_alpha,
        max_ocr_per_image=args.max_ocr_per_image,
        original_conf_gate=args.original_conf_gate,
    )

    k = int(topk_data.get("info", {}).get("k", 10))

    if args.workers > 1:
        predictions = run_rerank_pipeline_parallel(
            topk_data=topk_data,
            images_dir=images_dir,
            lexicon=lexicon,
            config=config,
            taxonomy=taxonomy,
            k=k,
            workers=args.workers,
            use_gpu=not args.no_gpu,
            max_detections_per_image=args.max_detections_per_image,
            taxonomy_path=args.taxonomy,
            hierarchy_map_path=args.hierarchy_map,
            lexicon_path=args.lexicon,
        )
    else:
        engine = OCREngine.from_config(use_gpu=not args.no_gpu)
        predictions = run_rerank_pipeline(
            topk_data=topk_data,
            images_dir=images_dir,
            engine=engine,
            lexicon=lexicon,
            config=config,
            taxonomy=taxonomy,
            k=k,
            max_detections_per_image=args.max_detections_per_image,
        )

    write_predictions(
        predictions,
        output_path,
        annotations_path=args.annotations,
        taxonomy_path=args.taxonomy,
    )
    print(f"Wrote {len(predictions)} reranked predictions to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OCR-assisted rerank of YOLO top-K predictions into final COCO submission")
    parser.add_argument(
        "--topk",
        type=Path,
        required=True,
        help="Path to top-K JSON produced by `predict --save-topk ...`",
    )
    parser.add_argument(
        "--images",
        type=Path,
        required=True,
        help="Directory of images referenced by the top-K JSON",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("predictions.json"),
        help="Where to write the final COCO predictions (default: predictions.json)",
    )
    parser.add_argument(
        "--taxonomy",
        type=Path,
        default=Path("taxonomy.json"),
        help="Taxonomy used by the trained model",
    )
    parser.add_argument(
        "--lexicon",
        type=Path,
        default=None,
        help="Optional observed-token lexicon JSON (produced by `build-ocr-lexicon`)",
    )
    parser.add_argument(
        "--hierarchy-map",
        type=Path,
        default=Path("hierarchy_map.json"),
        help=(
            "Optional hierarchy_map.json. When present, triage uses authoritative L1_brand "
            "/ L2_variant keys instead of the CamelCase brand-token heuristic."
        ),
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("test_images.json"),
        help="Used to validate image_ids in the final submission",
    )
    parser.add_argument("--no-gpu", action="store_true", help="Run OCR on CPU even if CUDA available")
    parser.add_argument(
        "--ocr-conf-threshold",
        type=float,
        default=RerankConfig.conf_threshold,
        help="Trigger OCR when top-1 YOLO score falls below this value",
    )
    parser.add_argument(
        "--ocr-margin-threshold",
        type=float,
        default=RerankConfig.margin_threshold,
        help="Trigger OCR when top1-top2 margin is below this value",
    )
    parser.add_argument(
        "--blend-alpha",
        type=float,
        default=RerankConfig.blend_alpha,
        help="Blend weight on YOLO score; (1 - alpha) goes to OCR match score",
    )
    parser.add_argument(
        "--max-ocr-per-image",
        type=int,
        default=RerankConfig.max_ocr_per_image,
        help="Hard cap on OCR calls per image (budget protection)",
    )
    parser.add_argument(
        "--original-conf-gate",
        type=float,
        default=RerankConfig.original_conf_gate,
        help=(
            "Skip OCR override when the detector's original top-1 score is at or above "
            "this value. Default 0.30 (validated on val_small: +0.32 mAP@0.5). Raise toward "
            "1.01 to let OCR override more aggressively; lower to make OCR more conservative."
        ),
    )
    parser.add_argument(
        "--max-detections-per-image",
        type=int,
        default=None,
        help="Safety limit for maximum output detections per image",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of parallel OCR worker processes. Each worker loads its own EasyOCR (~600MB RAM). "
            "On CPU, scales near-linearly with cores (try --workers 4 on an 8-core machine). On MPS, "
            "stick to --workers 1 since the GPU is the bottleneck."
        ),
    )
    return parser.parse_args()


def topk_regions_to_detection(regions: list[dict[str, Any]], k: int) -> DetectionWithTopK:
    """Pack a list of region dicts (from the top-K JSON) into a DetectionWithTopK."""
    n = len(regions)
    if n == 0:
        return DetectionWithTopK.empty(k=k)
    xyxy = np.zeros((n, 4), dtype=np.float32)
    top_k_labels = np.full((n, k), -1, dtype=np.int64)
    top_k_scores = np.zeros((n, k), dtype=np.float32)
    labels = np.full(n, -1, dtype=np.int64)
    scores = np.zeros(n, dtype=np.float32)

    for i, region in enumerate(regions):
        xyxy[i] = [float(v) for v in region["xyxy"]]
        candidates = region.get("top_k", [])
        for j, cand in enumerate(candidates[:k]):
            top_k_labels[i, j] = int(cand["class_idx"])
            top_k_scores[i, j] = float(cand["score"])
        if candidates:
            labels[i] = int(candidates[0]["class_idx"])
            scores[i] = float(candidates[0]["score"])

    return DetectionWithTopK(
        xyxy=xyxy,
        scores=scores,
        labels=labels,
        top_k_scores=top_k_scores,
        top_k_labels=top_k_labels,
    )


def detection_to_coco_records(
    det_topk: DetectionWithTopK,
    image_id: int,
    class_idx_to_category_id: dict[int, int],
) -> list[dict[str, Any]]:
    """Emit one COCO detection record per region, using the post-rerank top-1."""
    records: list[dict[str, Any]] = []
    for i in range(len(det_topk)):
        class_idx = int(det_topk.labels[i])
        if class_idx < 0:
            continue
        category_id = class_idx_to_category_id.get(class_idx)
        if category_id is None:
            continue
        x1, y1, x2, y2 = (float(v) for v in det_topk.xyxy[i].tolist())
        records.append(
            {
                "image_id": int(image_id),
                "category_id": int(category_id),
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "score": round(float(det_topk.scores[i]), 4),
            }
        )
    return records


def run_rerank_pipeline(
    *,
    topk_data: dict[str, Any],
    images_dir: Path,
    engine: Any,
    lexicon: dict[int, Any],
    config: RerankConfig,
    taxonomy: Taxonomy,
    k: int,
    max_detections_per_image: int | None = None,
) -> list[dict[str, Any]]:
    """Drive the OCR rerank across every image referenced by the top-K JSON."""
    class_idx_to_category_id = taxonomy.class_idx_to_category_id

    image_id_to_file: dict[int, str] = {
        int(entry["image_id"]): str(entry["file_name"]) for entry in topk_data.get("images", [])
    }
    regions_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for region in topk_data.get("regions", []):
        regions_by_image[int(region["image_id"])].append(region)

    predictions: list[dict[str, Any]] = []
    total = len(image_id_to_file)

    try:
        from tqdm import tqdm

        iterator: Any = tqdm(image_id_to_file.items(), total=total, desc="OCR rerank", file=sys.stderr, unit="img")
    except ImportError:
        iterator = image_id_to_file.items()

    for image_id, file_name in iterator:
        regions = regions_by_image.get(int(image_id), [])
        if not regions:
            continue
        image_path = images_dir / file_name
        try:
            image_np = np.asarray(Image.open(image_path).convert("RGB"))
        except Exception as exc:
            print(f"WARNING: failed to read {image_path}: {exc}", file=sys.stderr)
            continue

        det_topk = topk_regions_to_detection(regions, k)
        det_topk = apply_ocr_rerank(image_np, det_topk, engine, lexicon, config)
        image_predictions = detection_to_coco_records(det_topk, image_id, class_idx_to_category_id)

        if max_detections_per_image is not None and len(image_predictions) > max_detections_per_image:
            print(
                f"WARNING: image {image_id} has {len(image_predictions)} detections; truncating to {max_detections_per_image}",
                file=sys.stderr,
            )
            image_predictions = sorted(image_predictions, key=lambda x: x["score"], reverse=True)[:max_detections_per_image]

        predictions.extend(image_predictions)

    return predictions


def _worker_init(
    taxonomy_path: str,
    hierarchy_map_path: str | None,
    lexicon_path: str | None,
    images_dir_str: str,
    config_kwargs: dict[str, Any],
    use_gpu: bool,
) -> None:
    """Pool initializer: load EasyOCR and the lexicon once per worker process."""
    global _WORKER_ENGINE, _WORKER_LEXICON, _WORKER_CONFIG, _WORKER_TAXONOMY, _WORKER_IMAGES_DIR

    _WORKER_TAXONOMY = load_taxonomy(Path(taxonomy_path))
    if hierarchy_map_path and Path(hierarchy_map_path).exists():
        _WORKER_LEXICON = build_lexicon_from_hierarchy(_WORKER_TAXONOMY, Path(hierarchy_map_path))
    else:
        _WORKER_LEXICON = build_lexicon_from_taxonomy(_WORKER_TAXONOMY)
    if lexicon_path and Path(lexicon_path).exists():
        _WORKER_LEXICON = merge_lexicon_with_observed(_WORKER_LEXICON, Path(lexicon_path))
    _WORKER_CONFIG = RerankConfig(**config_kwargs)
    _WORKER_IMAGES_DIR = Path(images_dir_str)
    _WORKER_ENGINE = OCREngine.from_config(use_gpu=use_gpu)


def _worker_process_image(task: tuple[int, str, list[dict[str, Any]], int, int | None]) -> list[dict[str, Any]]:
    """Per-image worker task: load image, run OCR rerank, return COCO records."""
    image_id, file_name, regions, k, max_detections = task
    assert _WORKER_ENGINE is not None and _WORKER_LEXICON is not None
    assert _WORKER_CONFIG is not None and _WORKER_TAXONOMY is not None and _WORKER_IMAGES_DIR is not None

    image_path = _WORKER_IMAGES_DIR / file_name
    try:
        image_np = np.asarray(Image.open(image_path).convert("RGB"))
    except Exception as exc:
        print(f"WARNING: failed to read {image_path}: {exc}", file=sys.stderr)
        return []

    det_topk = topk_regions_to_detection(regions, k)
    det_topk = apply_ocr_rerank(image_np, det_topk, _WORKER_ENGINE, _WORKER_LEXICON, _WORKER_CONFIG)
    records = detection_to_coco_records(det_topk, image_id, _WORKER_TAXONOMY.class_idx_to_category_id)

    if max_detections is not None and len(records) > max_detections:
        records = sorted(records, key=lambda x: x["score"], reverse=True)[:max_detections]
    return records


def run_rerank_pipeline_parallel(
    *,
    topk_data: dict[str, Any],
    images_dir: Path,
    lexicon: dict[int, Any],  # unused in workers, kept for API symmetry
    config: RerankConfig,
    taxonomy: Taxonomy,
    k: int,
    workers: int,
    use_gpu: bool,
    max_detections_per_image: int | None = None,
    taxonomy_path: Path = Path("taxonomy.json"),
    hierarchy_map_path: Path | None = Path("hierarchy_map.json"),
    lexicon_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Multiprocess version of run_rerank_pipeline.

    Each worker loads its own OCREngine + lexicon via _worker_init; the main
    process distributes per-image work via a Pool. Returns the flattened
    list of COCO prediction records.
    """
    import multiprocessing as mp

    image_id_to_file: dict[int, str] = {
        int(entry["image_id"]): str(entry["file_name"]) for entry in topk_data.get("images", [])
    }
    regions_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for region in topk_data.get("regions", []):
        regions_by_image[int(region["image_id"])].append(region)

    tasks: list[tuple[int, str, list[dict[str, Any]], int, int | None]] = []
    for image_id, file_name in image_id_to_file.items():
        regions = regions_by_image.get(int(image_id), [])
        if not regions:
            continue
        tasks.append((image_id, file_name, regions, k, max_detections_per_image))

    if not tasks:
        return []

    init_args = (
        str(taxonomy_path),
        str(hierarchy_map_path) if hierarchy_map_path else None,
        str(lexicon_path) if lexicon_path else None,
        str(images_dir),
        asdict(config),
        use_gpu,
    )

    ctx = mp.get_context("spawn")  # spawn avoids PyTorch fork-safety issues
    print(
        f"Launching {workers} OCR workers ({len(tasks)} images, {sum(len(t[2]) for t in tasks)} regions)",
        file=sys.stderr,
        flush=True,
    )
    predictions: list[dict[str, Any]] = []
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    with ctx.Pool(processes=workers, initializer=_worker_init, initargs=init_args) as pool:
        iterator = pool.imap_unordered(_worker_process_image, tasks, chunksize=1)
        if tqdm is not None:
            iterator = tqdm(iterator, total=len(tasks), desc="OCR rerank (parallel)", file=sys.stderr, unit="img")
        for image_records in iterator:
            predictions.extend(image_records)

    return predictions


if __name__ == "__main__":
    main()
