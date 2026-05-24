"""Drop predictions with extreme aspect ratios that are almost certainly false positives.

Why this is safe:
- Real beverage products have AR (width/height) roughly in [0.15, 5.0]. A box with
  AR > 8 or AR < 0.1 is geometrically impossible for an upright bottle/can/carton
  and is virtually guaranteed to be a model error (typically a smeared box across
  multiple objects, or a degenerate detection that survived NMS).
- We only filter detections whose `score > min_score`. Very low-score detections
  contribute marginally to mAP via the PR curve tail; we let them through to avoid
  any risk of dropping borderline-real boxes.

Usage:
    uv run python scripts/filter_extreme_predictions.py \
        --input submissions/predictions.json \
        --output submissions/predictions_filtered.json \
        [--min-ar 0.10] [--max-ar 8.0] [--min-score 0.30]

The defaults are deliberately conservative so the filter is a strict superset of
detections you would have submitted anyway.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter predictions with impossible aspect ratios")
    parser.add_argument("--input", type=Path, required=True, help="Path to input COCO predictions.json")
    parser.add_argument("--output", type=Path, required=True, help="Path to write filtered predictions.json")
    parser.add_argument("--min-ar", type=float, default=0.10, help="Drop if width/height < this AND score > min-score (default: 0.10)")
    parser.add_argument("--max-ar", type=float, default=8.0, help="Drop if width/height > this AND score > min-score (default: 8.0)")
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.30,
        help="Only filter detections with score above this. Low-conf detections pass through (default: 0.30)",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: input not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        print(f"ERROR: expected a JSON array in {args.input}", file=sys.stderr)
        sys.exit(1)

    kept: list[dict] = []
    dropped = 0
    for det in data:
        bbox = det.get("bbox")
        score = det.get("score", 0.0)
        if not bbox or len(bbox) != 4:
            kept.append(det)
            continue
        w = float(bbox[2])
        h = float(bbox[3])
        if w <= 0 or h <= 0:
            # Degenerate box; let downstream submission validator reject it (or drop here).
            dropped += 1
            continue
        ar = w / h
        if score > args.min_score and (ar < args.min_ar or ar > args.max_ar):
            dropped += 1
            continue
        kept.append(det)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(kept), encoding="utf-8")
    pct = 100.0 * dropped / max(len(data), 1)
    print(
        f"Filtered {dropped}/{len(data)} ({pct:.2f}%) predictions with extreme AR "
        f"(min={args.min_ar}, max={args.max_ar}, min-score={args.min_score}) -> {args.output}"
    )


if __name__ == "__main__":
    main()
