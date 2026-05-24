"""Diff two COCO predictions files against ground truth.

Bins the rows that disagree by the baseline detection's confidence and reports
gain (B-wrong → A-right), loss (B-right → A-wrong), neutral (both wrong, diff
classes), and unmatched (no GT box at IoU >= 0.5). Useful for diagnosing
whether a rerank step (OCR, crop-refine, ensemble) is adding value at each
confidence tier — and choosing the right gating threshold.

Usage:
    uv run python scripts/diff_predictions.py \\
        --baseline test-submissions/eval/val_predictions_raw.json \\
        --candidate test-submissions/eval/val_predictions_ocr_anchored.json \\
        --gt test-submissions/val_small/annotations.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def iou_coco(a: list[float], b: list[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Bin prediction differences by baseline confidence")
    parser.add_argument("--baseline", type=Path, required=True, help="COCO predictions (e.g. predictions_raw.json)")
    parser.add_argument("--candidate", type=Path, required=True, help="COCO predictions (e.g. OCR-reranked)")
    parser.add_argument("--gt", type=Path, required=True, help="Ground-truth COCO annotations")
    parser.add_argument(
        "--iou", type=float, default=0.5, help="IoU floor to count a prediction as matched to GT (default 0.5)"
    )
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text())
    candidate = json.loads(args.candidate.read_text())
    gt = json.loads(args.gt.read_text())

    base_by_key = {(p["image_id"], tuple(round(v, 0) for v in p["bbox"])): p for p in baseline}
    gt_by_img: dict[int, list[tuple[list[float], int]]] = defaultdict(list)
    for ann in gt["annotations"]:
        gt_by_img[ann["image_id"]].append((ann["bbox"], ann["category_id"]))

    def gt_cat_for(pred: dict) -> int | None:
        best, bc = 0.0, None
        for gbb, gc in gt_by_img.get(pred["image_id"], []):
            i = iou_coco(pred["bbox"], gbb)
            if i > best:
                best, bc = i, gc
        return bc if best >= args.iou else None

    bins = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]
    stats = {b: {"gain": 0, "loss": 0, "neutral": 0, "unmatched": 0, "swaps": 0, "preds": 0} for b in bins}

    for p in candidate:
        key = (p["image_id"], tuple(round(v, 0) for v in p["bbox"]))
        base_p = base_by_key.get(key)
        if base_p is None:
            continue
        s = base_p["score"]
        b = next((b for b in bins if b[0] <= s < b[1]), bins[-1])
        stats[b]["preds"] += 1
        if p["category_id"] == base_p["category_id"]:
            continue
        stats[b]["swaps"] += 1
        gt_cat = gt_cat_for(p)
        if gt_cat is None:
            stats[b]["unmatched"] += 1
        elif p["category_id"] == gt_cat:
            stats[b]["gain"] += 1
        elif base_p["category_id"] == gt_cat:
            stats[b]["loss"] += 1
        else:
            stats[b]["neutral"] += 1

    print(f"baseline:  {args.baseline}")
    print(f"candidate: {args.candidate}")
    print(f"gt:        {args.gt}  (iou >= {args.iou})")
    print()
    header = (
        f"{'orig_conf':<12} {'preds':>7} {'swaps':>6} {'gain':>5} {'loss':>5} "
        f"{'neutral':>8} {'unmatched':>10} {'net':>5} {'precision':>10}"
    )
    print(header)
    print("-" * 90)
    totals = defaultdict(int)
    for b in bins:
        s = stats[b]
        matched = s["gain"] + s["loss"]
        prec = s["gain"] / matched if matched else 0.0
        net = s["gain"] - s["loss"]
        prec_str = f"{prec:.1%}" if matched else "n/a"
        print(
            f"{b[0]:.2f}-{b[1]:.2f}    {s['preds']:>7} {s['swaps']:>6} "
            f"{s['gain']:>5} {s['loss']:>5} {s['neutral']:>8} "
            f"{s['unmatched']:>10} {net:>+5} {prec_str:>10}"
        )
        for k, v in s.items():
            totals[k] += v
    print("-" * 90)
    matched = totals["gain"] + totals["loss"]
    prec = totals["gain"] / matched if matched else 0.0
    net = totals["gain"] - totals["loss"]
    print(
        f"{'TOTAL':<12} {totals['preds']:>7} {totals['swaps']:>6} "
        f"{totals['gain']:>5} {totals['loss']:>5} {totals['neutral']:>8} "
        f"{totals['unmatched']:>10} {net:>+5} {prec:>10.1%}"
    )
    print()
    print("Cumulative if gating by orig_conf < THRESHOLD:")
    print(f"{'gate':<8} {'kept_swaps':>12} {'gain':>5} {'loss':>5} {'net':>5} {'precision':>10}")
    for thresh in [0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 1.01]:
        g = sum(s["gain"] for b, s in stats.items() if b[1] <= thresh)
        ls = sum(s["loss"] for b, s in stats.items() if b[1] <= thresh)
        n = sum(s["swaps"] for b, s in stats.items() if b[1] <= thresh)
        prec = g / (g + ls) if (g + ls) > 0 else 0.0
        print(f"{thresh:<8.2f} {n:>12} {g:>5} {ls:>5} {(g - ls):>+5} {prec:>10.1%}")


if __name__ == "__main__":
    main()
