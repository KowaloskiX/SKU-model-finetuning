"""Class-agnostic deduplication of near-identical boxes across classes.

Analysis of the current submission found 2,464 pairs of detections per image set
where two boxes have IoU > 0.95 but disagree on class and both score > 0.3. In COCO
mAP@0.5, two boxes at the same location with different class labels is a guaranteed
false-positive penalty for at least one of them: a single physical bottle has a
single true class.

This script runs a class-agnostic NMS pass on a COCO predictions JSON. For each
cluster of boxes with pairwise IoU >= --iou, it keeps the highest-scored prediction
and drops the rest. The default threshold (0.90) is intentionally conservative so
that legitimately stacked products (e.g., bottles on different shelves but visually
overlapping) are not collapsed.

Usage:
    uv run python scripts/dedup_cross_class.py \
        --input submissions/predictions.json \
        --output submissions/predictions_dedup.json \
        [--iou 0.90] [--min-score 0.0]

Recommendation: evaluate on val first to confirm the threshold helps before
shipping:
    1. Run inference on val with the same config as production -> val_preds.json
    2. Apply this dedup -> val_preds_dedup.json
    3. Compare COCO mAP@0.5 of both via scripts/evaluate_coco_map.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _iou(b1: list[float], b2: list[float]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1 = max(x1, x2)
    iy1 = max(y1, y2)
    ix2 = min(x1 + w1, x2 + w2)
    iy2 = min(y1 + h1, y2 + h2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    a1 = w1 * h1
    a2 = w2 * h2
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def _brand_key(name: str, depth: int) -> str:
    """Extract the brand-family key from a taxonomy class name.

    Class names look like ``Wyb_WOD_Czy_BUT_500ml_00_00``. Taking the first
    ``depth`` underscore-separated tokens gives:
      depth=1 -> "Wyb"            (brand only)
      depth=2 -> "Wyb_WOD"        (brand + product type, e.g. vodka vs whisky)
      depth=3 -> "Wyb_WOD_Czy"    (brand + type + sub-variant, e.g. "Czysta")
    """
    parts = name.split("_")
    return "_".join(parts[: max(1, depth)])


def dedup_image(
    dets: list[dict[str, Any]],
    iou_thresh: float,
    min_score: float,
    min_score_gap: float,
    cross_class_only: bool,
    same_brand_only: bool,
    cat_to_brand: dict[int, str] | None,
) -> list[dict[str, Any]]:
    """Conservative cross-class dedup.

    A detection is dropped iff ALL of:
      - it overlaps an already-kept detection with IoU >= iou_thresh
      - its score is >= min_score (we never touch noise tail)
      - the already-kept detection scores >= this detection + min_score_gap
        (so we only kill the loser when there is a clear winner)
      - if cross_class_only, classes must differ
      - if same_brand_only, the kept and dropped classes must share their brand-family key

    Otherwise it passes through unchanged. This keeps confident agreements,
    drops only confident *disagreements* with clear winners, and leaves the
    low-conf tail intact for mAP's PR curve.
    """
    indexed = list(enumerate(dets))
    # Sort by score desc; ties broken by original index for determinism.
    indexed.sort(key=lambda x: (-x[1].get("score", 0.0), x[0]))
    kept: list[tuple[int, dict[str, Any]]] = []  # (orig_idx, det)
    drop_idx: set[int] = set()

    for orig_idx, det in indexed:
        score = det.get("score", 0.0)
        bbox = det.get("bbox")
        if bbox is None or len(bbox) != 4:
            kept.append((orig_idx, det))
            continue
        if score < min_score:
            kept.append((orig_idx, det))
            continue
        cat = det.get("category_id")
        my_brand = cat_to_brand.get(cat) if (
            cat_to_brand is not None and cat is not None) else None
        suppress = False
        for _, kept_det in kept:
            kept_score = kept_det.get("score", 0.0)
            kept_bbox = kept_det.get("bbox")
            kept_cat = kept_det.get("category_id")
            if kept_bbox is None:
                continue
            if cross_class_only and kept_cat == cat:
                continue
            if kept_score - score < min_score_gap:
                continue
            if same_brand_only and cat_to_brand is not None:
                kept_brand = cat_to_brand.get(
                    kept_cat) if kept_cat is not None else None
                if kept_brand is None or my_brand is None or kept_brand != my_brand:
                    continue
            if _iou(bbox, kept_bbox) >= iou_thresh:
                suppress = True
                break
        if suppress:
            drop_idx.add(orig_idx)
        else:
            kept.append((orig_idx, det))

    return [d for i, d in enumerate(dets) if i not in drop_idx]


def load_cat_to_brand(taxonomy_path: Path, depth: int) -> dict[int, str]:
    tax = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    out: dict[int, str] = {}
    for c in tax.get("categories", []):
        out[c["id"]] = _brand_key(c["name"], depth)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Class-agnostic dedup of near-identical detections")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--iou",
        type=float,
        default=0.90,
        help="IoU threshold for grouping boxes (default: 0.90). 0.95 is very conservative; 0.85 is aggressive.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.30,
        help="Only consider boxes with score >= this for dedup. Below-this scores pass through untouched (default: 0.30).",
    )
    parser.add_argument(
        "--min-score-gap",
        type=float,
        default=0.20,
        help="Only suppress a box if the winning kept-box scores at least this much higher (default: 0.20). Prevents dropping the wrong class on near-ties.",
    )
    parser.add_argument(
        "--include-same-class",
        action="store_true",
        help="If set, also dedup same-class duplicates (usually unnecessary because per-model NMS already does this).",
    )
    parser.add_argument(
        "--same-brand-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only suppress cross-class duplicates when both classes share their brand prefix from taxonomy.json (default: ON). Strictly safer than class-agnostic.",
    )
    parser.add_argument(
        "--taxonomy",
        type=Path,
        default=Path("taxonomy.json"),
        help="Path to taxonomy.json used to extract brand prefixes (default: taxonomy.json).",
    )
    parser.add_argument(
        "--brand-depth",
        type=int,
        default=2,
        help="How many leading underscore-separated tokens of the class name to treat as the brand family (default: 2, i.e. Brand + product-type like 'Wyb_WOD').",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        print(f"ERROR: not a JSON array", file=sys.stderr)
        sys.exit(1)

    cat_to_brand = load_cat_to_brand(
        args.taxonomy, args.brand_depth) if args.same_brand_only else None
    if cat_to_brand is not None:
        n_brands = len(set(cat_to_brand.values()))
        print(
            f"Brand-aware dedup: {n_brands} unique brand families across {len(cat_to_brand)} classes (depth={args.brand_depth})")

    by_image: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for d in data:
        by_image[d["image_id"]].append(d)

    out: list[dict[str, Any]] = []
    total_dropped = 0
    for img_id, dets in by_image.items():
        kept = dedup_image(
            dets,
            iou_thresh=args.iou,
            min_score=args.min_score,
            min_score_gap=args.min_score_gap,
            cross_class_only=not args.include_same_class,
            same_brand_only=args.same_brand_only,
            cat_to_brand=cat_to_brand,
        )
        total_dropped += len(dets) - len(kept)
        out.extend(kept)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out), encoding="utf-8")
    pct = 100.0 * total_dropped / max(len(data), 1)
    print(
        f"Dropped {total_dropped}/{len(data)} ({pct:.2f}%) detections "
        f"(class-agnostic dedup, iou>={args.iou}, min_score={args.min_score}) -> {args.output}"
    )


if __name__ == "__main__":
    main()
