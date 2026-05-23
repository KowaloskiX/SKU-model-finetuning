"""Offline photometric augmentation for synthetic training images.

For every image whose ``source_dataset`` is in ``--synth-source`` (default:
``SIDG_TRAIN`` and ``SIDG_SYNTH_TRAIN``) this CLI generates K copies with
randomised brightness/contrast/saturation/gamma/blur/JPEG-quality. The bboxes
are not touched — every augmentation is photometric, so coordinates stay valid.

Output: a new ``annotations.json`` (default ``data/train/annotations_augmented.json``)
that references *both* the originals and the new augmented images, plus the
augmented image files written into the same images directory next to the
originals (filenames suffixed with ``__aug0.jpg`` etc.).

Wire it into the rest of the pipeline by pointing ``prepare-yolo-dataset`` at
the new annotations file:

    prepare-yolo-dataset --annotations data/train/annotations_augmented.json \\
        --val-source DPR_MIR_3963_QUALITY_EVALUATION_09072025 \\
        --real-oversample 8
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, ImageFilter

DEFAULT_SYNTH_SOURCES: tuple[str, ...] = ("SIDG_TRAIN", "SIDG_SYNTH_TRAIN")


@dataclass(frozen=True)
class AugmentConfig:
    annotations: Path = Path("data/train/annotations.json")
    images_dir: Path = Path("data/train/images")
    output_annotations: Path = Path("data/train/annotations_augmented.json")
    output_images_dir: Path | None = None  # defaults to images_dir if None
    variants: int = 3
    synth_sources: tuple[str, ...] = DEFAULT_SYNTH_SOURCES
    seed: int = 42
    jpeg_quality: int = 92
    blur_max_radius: float = 1.5
    brightness_range: tuple[float, float] = (0.7, 1.3)
    contrast_range: tuple[float, float] = (0.75, 1.25)
    saturation_range: tuple[float, float] = (0.7, 1.3)
    gamma_range: tuple[float, float] = (0.7, 1.4)
    jpeg_compress_chance: float = 0.5
    jpeg_low_quality_range: tuple[int, int] = (60, 90)
    progress_every: int = 100
    overwrite: bool = False


def main() -> None:
    config = parse_args()
    summary = augment_synth(config)
    print(json.dumps(summary, indent=2))


def parse_args() -> AugmentConfig:
    parser = argparse.ArgumentParser(description="Photometric augmentation of synthetic training images")
    parser.add_argument("--annotations", type=Path, default=AugmentConfig.annotations)
    parser.add_argument("--images", type=Path, default=AugmentConfig.images_dir)
    parser.add_argument("--output-annotations", type=Path, default=AugmentConfig.output_annotations)
    parser.add_argument(
        "--output-images",
        type=Path,
        default=None,
        help="Where to write augmented images. Defaults to --images so augmented images sit next to originals.",
    )
    parser.add_argument("--variants", type=int, default=AugmentConfig.variants)
    parser.add_argument(
        "--synth-source",
        action="append",
        dest="synth_sources",
        default=None,
        help="source_dataset values that count as synthetic. Repeat to add multiple. "
        f"Default: {','.join(DEFAULT_SYNTH_SOURCES)}",
    )
    parser.add_argument("--seed", type=int, default=AugmentConfig.seed)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-write augmented images even if they already exist on disk",
    )
    args = parser.parse_args()

    return AugmentConfig(
        annotations=args.annotations,
        images_dir=args.images,
        output_annotations=args.output_annotations,
        output_images_dir=args.output_images,
        variants=args.variants,
        synth_sources=tuple(args.synth_sources) if args.synth_sources else DEFAULT_SYNTH_SOURCES,
        seed=args.seed,
        overwrite=args.overwrite,
    )


def augment_synth(config: AugmentConfig) -> dict[str, Any]:
    coco = json.loads(config.annotations.read_text(encoding="utf-8"))
    images: list[dict[str, Any]] = coco["images"]
    annotations: list[dict[str, Any]] = coco["annotations"]
    synth_sources = set(config.synth_sources)
    output_images_dir = config.output_images_dir or config.images_dir
    output_images_dir.mkdir(parents=True, exist_ok=True)

    next_image_id = max((int(img["id"]) for img in images), default=0) + 1
    next_ann_id = max((int(a["id"]) for a in annotations), default=0) + 1

    anns_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in annotations:
        anns_by_image[int(annotation["image_id"])].append(annotation)

    rng = random.Random(config.seed)
    new_images: list[dict[str, Any]] = []
    new_anns: list[dict[str, Any]] = []
    processed = 0
    skipped_missing = 0
    skipped_read_error = 0

    for img in images:
        if str(img.get("source_dataset", "")) not in synth_sources:
            continue
        src_path = config.images_dir / str(img["file_name"])
        if not src_path.exists():
            skipped_missing += 1
            continue
        try:
            pil = Image.open(src_path).convert("RGB")
            pil.load()
        except Exception as exc:
            print(f"WARNING: failed to read {src_path}: {exc}", file=sys.stderr)
            skipped_read_error += 1
            continue

        original_anns = anns_by_image.get(int(img["id"]), [])

        for variant in range(config.variants):
            new_stem = f"{Path(str(img['file_name'])).stem}__aug{variant}"
            new_filename = f"{new_stem}.jpg"
            new_path = output_images_dir / new_filename

            if new_path.exists() and not config.overwrite:
                # idempotent reruns
                pass
            else:
                aug = _apply_augmentations(pil, rng, config)
                aug.save(new_path, format="JPEG", quality=config.jpeg_quality)

            new_image_id = next_image_id
            next_image_id += 1
            new_img_entry = copy.deepcopy(img)
            new_img_entry["id"] = new_image_id
            new_img_entry["file_name"] = new_filename
            new_img_entry["source_dataset"] = str(img.get("source_dataset", "")) + "_AUG"
            new_images.append(new_img_entry)

            for orig_ann in original_anns:
                new_ann = copy.deepcopy(orig_ann)
                new_ann["id"] = next_ann_id
                new_ann["image_id"] = new_image_id
                next_ann_id += 1
                new_anns.append(new_ann)

        processed += 1
        if processed % config.progress_every == 0:
            print(f"  augmented {processed} synth images ({processed * config.variants} variants)", file=sys.stderr)

    output_payload = {
        "info": coco.get("info", {}),
        "categories": coco["categories"],
        "images": images + new_images,
        "annotations": annotations + new_anns,
    }

    config.output_annotations.parent.mkdir(parents=True, exist_ok=True)
    config.output_annotations.write_text(json.dumps(output_payload), encoding="utf-8")

    return {
        "input_annotations": str(config.annotations),
        "output_annotations": str(config.output_annotations),
        "synth_images_processed": processed,
        "synth_skipped_missing": skipped_missing,
        "synth_skipped_read_errors": skipped_read_error,
        "variants_per_image": config.variants,
        "new_images": len(new_images),
        "new_annotations": len(new_anns),
        "total_images_in_output": len(images) + len(new_images),
        "total_annotations_in_output": len(annotations) + len(new_anns),
    }


def _apply_augmentations(pil: Image.Image, rng: random.Random, config: AugmentConfig) -> Image.Image:
    image = pil

    image = ImageEnhance.Brightness(image).enhance(rng.uniform(*config.brightness_range))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(*config.contrast_range))
    image = ImageEnhance.Color(image).enhance(rng.uniform(*config.saturation_range))

    gamma = rng.uniform(*config.gamma_range)
    if abs(gamma - 1.0) > 1e-3:
        lut = [_clip255(((value / 255.0) ** (1.0 / gamma)) * 255.0) for value in range(256)]
        image = image.point(lut * 3)  # apply LUT to each of the three channels

    blur_radius = rng.uniform(0.0, config.blur_max_radius)
    if blur_radius > 0.1:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    if rng.random() < config.jpeg_compress_chance:
        quality = rng.randint(*config.jpeg_low_quality_range)
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        image = Image.open(buf).convert("RGB")

    return image


def _clip255(value: float) -> int:
    return max(0, min(255, int(round(value))))


if __name__ == "__main__":
    main()
