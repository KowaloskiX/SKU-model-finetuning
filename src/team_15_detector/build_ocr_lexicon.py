"""Offline OCR pass over training crops to build per-class observed-token lexicon.

For each class, samples up to N training annotations, crops the bbox, runs OCR,
aggregates the most-frequent informative tokens, and filters out tokens that
appear in too many classes (which would be noise like "whisky" rather than a
discriminator). The result feeds `merge_lexicon_with_observed` at inference time.

Usage:
    uv run build-ocr-lexicon \\
        --annotations data/train/annotations.json \\
        --images data/train/images \\
        --taxonomy taxonomy.json \\
        --output data/ocr_lexicon.json \\
        --samples-per-class 5 \\
        --source DPR_MIR_3963_QUALITY_EVALUATION_09072025
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from team_15_detector.ocr_rerank import OCREngine, RerankConfig, crop_for_ocr
from team_15_detector.taxonomy import load_taxonomy

_TOKEN_RE = re.compile(r"[A-Za-z0-9]{2,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "with",
        "for",
        "this",
        "that",
        "from",
        "have",
        "whisky",
        "whiskey",
        "scotch",
        "spirit",
        "spirits",
        "liquor",
        "bottle",
        "gin",
        "vodka",
        "rum",
        "product",
        "imported",
        "distilled",
        "aged",
        "years",
        "year",
        "alc",
        "vol",
    }
)


def tokenize_ocr(text: str) -> list[str]:
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text or "")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build per-class OCR observed-token lexicon")
    parser.add_argument("--annotations", type=Path, default=Path("data/train/annotations.json"))
    parser.add_argument("--images", type=Path, default=Path("data/train/images"))
    parser.add_argument("--taxonomy", type=Path, default=Path("taxonomy.json"))
    parser.add_argument("--output", type=Path, default=Path("data/ocr_lexicon.json"))
    parser.add_argument("--samples-per-class", type=int, default=5)
    parser.add_argument("--min-bbox-height", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument(
        "--source",
        action="append",
        help="Only sample from these source_dataset values; repeat to add multiple. "
        "Defaults to all sources. Use this to OCR real crops only if you trust them more.",
    )
    parser.add_argument(
        "--df-cutoff",
        type=float,
        default=0.30,
        help="Drop tokens appearing in more than this fraction of classes (noise filter).",
    )
    parser.add_argument(
        "--max-tokens-per-class",
        type=int,
        default=20,
        help="Cap final tokens kept per class after frequency filter.",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    taxonomy = load_taxonomy(args.taxonomy)
    coco = json.loads(args.annotations.read_text(encoding="utf-8"))

    images_by_id: dict[int, dict[str, Any]] = {int(img["id"]): img for img in coco["images"]}
    source_filter: set[str] | None = set(args.source) if args.source else None

    anns_by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco["annotations"]:
        img = images_by_id.get(int(ann["image_id"]))
        if img is None:
            continue
        if source_filter is not None and str(img.get("source_dataset", "")) not in source_filter:
            continue
        bbox = ann["bbox"]
        if len(bbox) != 4 or bbox[3] < args.min_bbox_height:
            continue
        class_idx = taxonomy.category_id_to_class_idx.get(int(ann["category_id"]))
        if class_idx is None:
            continue
        anns_by_class[int(class_idx)].append(ann)

    engine = OCREngine.from_config(use_gpu=not args.no_gpu)
    config = RerankConfig()

    raw_lexicon: dict[int, Counter[str]] = {}
    class_ids = sorted(taxonomy.yolo_names.keys())
    total = len(class_ids)

    for i, class_idx in enumerate(class_ids):
        candidates = anns_by_class.get(int(class_idx), [])
        if not candidates:
            raw_lexicon[int(class_idx)] = Counter()
            continue
        sample_n = min(args.samples_per_class, len(candidates))
        sample_idx = rng.choice(len(candidates), size=sample_n, replace=False)
        token_counter: Counter[str] = Counter()
        for s_idx in sample_idx:
            ann = candidates[int(s_idx)]
            img_meta = images_by_id[int(ann["image_id"])]
            img_path = args.images / str(img_meta["file_name"])
            try:
                pil = Image.open(img_path).convert("RGB")
                arr = np.asarray(pil)
            except Exception as e:
                print(f"WARNING: failed to read {img_path}: {e}", file=sys.stderr)
                continue
            x, y, w, h = ann["bbox"]
            crop = crop_for_ocr(arr, (float(x), float(y), float(x + w), float(y + h)), config)
            text = engine.read(crop)
            for tok in tokenize_ocr(text):
                if tok in _STOPWORDS:
                    continue
                token_counter[tok] += 1
        raw_lexicon[int(class_idx)] = token_counter
        if (i + 1) % 20 == 0 or (i + 1) == total:
            print(f"  {i + 1}/{total} classes processed", file=sys.stderr, flush=True)

    # Cross-class document frequency: drop tokens appearing in too many classes.
    df_counter: Counter[str] = Counter()
    for counter in raw_lexicon.values():
        df_counter.update(counter.keys())
    n_classes_with_tokens = sum(1 for c in raw_lexicon.values() if c)
    cutoff = max(2, int(args.df_cutoff * max(1, n_classes_with_tokens)))

    final_lexicon: dict[str, list[str]] = {}
    for class_idx in class_ids:
        counter = raw_lexicon[int(class_idx)]
        # Keep tokens that appeared in at least 2 samples for this class (or 1 if very few samples).
        in_class_threshold = 2 if sum(counter.values()) >= 6 else 1
        filtered = [
            tok
            for tok, c in counter.most_common(args.max_tokens_per_class * 2)
            if c >= in_class_threshold and df_counter[tok] <= cutoff
        ]
        final_lexicon[str(class_idx)] = filtered[: args.max_tokens_per_class]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(final_lexicon, indent=2), encoding="utf-8")
    print(
        f"Saved observed-token lexicon for {total} classes to {args.output} "
        f"(cross-class df cutoff: {cutoff} / {n_classes_with_tokens})"
    )


if __name__ == "__main__":
    main()
