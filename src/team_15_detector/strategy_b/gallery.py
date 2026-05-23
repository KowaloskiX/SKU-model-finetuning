"""Build the strategy-B reference gallery.

Crops every training annotation (or a per-class sample) from the source COCO data,
embeds each crop with ``Embedder``, and serialises a single ``gallery.pt`` containing
``embeddings`` ``(N, D)`` float32, ``category_ids`` ``(N,)`` int64, and metadata.

At inference time, the classifier loads this file and assigns each detection's
category by cosine similarity against the gallery.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from team_15_detector.coco import load_coco
from team_15_detector.strategy_b.embedder import Embedder, EmbedderConfig
from team_15_detector.taxonomy import load_taxonomy


@dataclass(frozen=True)
class GalleryConfig:
    annotations: Path = Path("data/train/annotations.json")
    images_dir: Path = Path("data/train/images")
    taxonomy: Path = Path("taxonomy.json")
    output: Path = Path("data/strategy_b/gallery.pt")
    samples_per_class: int = 20
    min_bbox_pixels: int = 20
    bbox_pad: float = 0.05
    seed: int = 42
    embedder_name: str = "dinov2_vits14"
    image_size: int = 224
    device: str = "auto"
    batch_size: int = 32
    prefer_source: str | None = "DPR_MIR_3963_QUALITY_EVALUATION_09072025"


def main() -> None:
    config = parse_args()
    summary = build_gallery(config)
    print(json.dumps(summary, indent=2))


def parse_args() -> GalleryConfig:
    parser = argparse.ArgumentParser(description="Build the strategy-B reference embedding gallery")
    parser.add_argument("--annotations", type=Path, default=GalleryConfig.annotations)
    parser.add_argument("--images", type=Path, default=GalleryConfig.images_dir)
    parser.add_argument("--taxonomy", type=Path, default=GalleryConfig.taxonomy)
    parser.add_argument("--output", type=Path, default=GalleryConfig.output)
    parser.add_argument("--samples-per-class", type=int, default=GalleryConfig.samples_per_class)
    parser.add_argument("--min-bbox-pixels", type=int, default=GalleryConfig.min_bbox_pixels)
    parser.add_argument("--bbox-pad", type=float, default=GalleryConfig.bbox_pad)
    parser.add_argument("--seed", type=int, default=GalleryConfig.seed)
    parser.add_argument("--embedder", default=GalleryConfig.embedder_name)
    parser.add_argument("--image-size", type=int, default=GalleryConfig.image_size)
    parser.add_argument("--device", default=GalleryConfig.device)
    parser.add_argument("--batch-size", type=int, default=GalleryConfig.batch_size)
    parser.add_argument(
        "--prefer-source",
        default=GalleryConfig.prefer_source,
        help="When picking samples for each class, prefer this source_dataset first.",
    )
    args = parser.parse_args()
    return GalleryConfig(
        annotations=args.annotations,
        images_dir=args.images,
        taxonomy=args.taxonomy,
        output=args.output,
        samples_per_class=args.samples_per_class,
        min_bbox_pixels=args.min_bbox_pixels,
        bbox_pad=args.bbox_pad,
        seed=args.seed,
        embedder_name=args.embedder,
        image_size=args.image_size,
        device=args.device,
        batch_size=args.batch_size,
        prefer_source=args.prefer_source or None,
    )


def build_gallery(config: GalleryConfig) -> dict[str, Any]:
    coco = load_coco(config.annotations, require_annotations=True)
    taxonomy = load_taxonomy(taxonomy_path_or_data(config.taxonomy))

    image_lookup = {int(img["id"]): img for img in coco["images"]}
    candidates = _select_candidates(
        annotations=coco["annotations"],
        image_lookup=image_lookup,
        min_bbox_pixels=config.min_bbox_pixels,
        samples_per_class=config.samples_per_class,
        seed=config.seed,
        prefer_source=config.prefer_source,
    )

    embedder = Embedder(
        EmbedderConfig(
            name=config.embedder_name,
            image_size=config.image_size,
            device=config.device,
            batch_size=config.batch_size,
        )
    )

    crops: list[Image.Image] = []
    category_ids: list[int] = []
    skipped = 0
    for cat_id, picks in candidates.items():
        for img_id, bbox in picks:
            image_info = image_lookup[img_id]
            crop = _crop_annotation(
                images_dir=config.images_dir,
                image_info=image_info,
                bbox=bbox,
                pad=config.bbox_pad,
            )
            if crop is None:
                skipped += 1
                continue
            crops.append(crop)
            category_ids.append(cat_id)

    if not crops:
        raise RuntimeError("no crops collected for the gallery")

    embeddings = embedder.embed_batched(crops)
    output_path = Path(config.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "embeddings": embeddings,
        "category_ids": torch.tensor(category_ids, dtype=torch.int64),
        "embedder_name": config.embedder_name,
        "image_size": config.image_size,
        "taxonomy_category_ids": sorted(taxonomy.category_ids),
    }
    torch.save(payload, output_path)

    per_class_counts: dict[int, int] = defaultdict(int)
    for cat_id in category_ids:
        per_class_counts[cat_id] += 1
    missing_classes = [cat_id for cat_id in taxonomy.category_ids if cat_id not in per_class_counts]

    return {
        "output": str(output_path),
        "embeddings_shape": list(embeddings.shape),
        "classes_covered": len(per_class_counts),
        "classes_missing": missing_classes,
        "samples_per_class_mean": (sum(per_class_counts.values()) / len(per_class_counts)) if per_class_counts else 0,
        "skipped_crops": skipped,
        "embedder": config.embedder_name,
    }


def taxonomy_path_or_data(path: Path) -> Path:
    return path


def _select_candidates(
    *,
    annotations: list[dict[str, Any]],
    image_lookup: dict[int, dict[str, Any]],
    min_bbox_pixels: int,
    samples_per_class: int,
    seed: int,
    prefer_source: str | None,
) -> dict[int, list[tuple[int, list[float]]]]:
    by_class: dict[int, list[tuple[int, list[float], str]]] = defaultdict(list)
    for annotation in annotations:
        bbox = annotation["bbox"]
        w = float(bbox[2])
        h = float(bbox[3])
        if w < min_bbox_pixels or h < min_bbox_pixels:
            continue
        image_id = int(annotation["image_id"])
        image_info = image_lookup.get(image_id)
        if image_info is None:
            continue
        source = str(image_info.get("source_dataset", ""))
        by_class[int(annotation["category_id"])].append((image_id, [float(v) for v in bbox], source))

    rng = random.Random(seed)
    picks: dict[int, list[tuple[int, list[float]]]] = {}
    for cat_id, items in by_class.items():
        if prefer_source:
            preferred = [it for it in items if it[2] == prefer_source]
            other = [it for it in items if it[2] != prefer_source]
            rng.shuffle(preferred)
            rng.shuffle(other)
            ordered = preferred + other
        else:
            ordered = list(items)
            rng.shuffle(ordered)
        selected = ordered[:samples_per_class]
        picks[cat_id] = [(image_id, bbox) for image_id, bbox, _ in selected]
    return picks


def _crop_annotation(
    *,
    images_dir: Path,
    image_info: dict[str, Any],
    bbox: list[float],
    pad: float,
) -> Image.Image | None:
    file_name = str(image_info["file_name"])
    img_path = images_dir / file_name
    if not img_path.exists():
        return None
    try:
        img = Image.open(img_path)
        img.load()
    except Exception:
        return None
    img_w = int(image_info["width"])
    img_h = int(image_info["height"])
    x, y, w, h = bbox
    pad_x = w * pad
    pad_y = h * pad
    x1 = max(0.0, x - pad_x)
    y1 = max(0.0, y - pad_y)
    x2 = min(float(img_w), x + w + pad_x)
    y2 = min(float(img_h), y + h + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    return img.crop((int(x1), int(y1), int(x2), int(y2))).convert("RGB")


if __name__ == "__main__":
    main()
