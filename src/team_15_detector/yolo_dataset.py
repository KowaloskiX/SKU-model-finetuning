from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from team_15_detector.coco import load_coco
from team_15_detector.taxonomy import Taxonomy, load_taxonomy


@dataclass(frozen=True)
class DatasetSummary:
    output_dir: Path
    train_images: int
    val_images: int
    labels: int
    categories: int


def coco_bbox_to_yolo(
    bbox: list[float] | tuple[float, float, float, float], image_width: int, image_height: int
) -> tuple[float, float, float, float]:
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    if len(bbox) != 4:
        raise ValueError("COCO bbox must have four values")

    x, y, width, height = (float(value) for value in bbox)
    if width <= 0 or height <= 0:
        raise ValueError("COCO bbox width and height must be positive")

    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(float(image_width), x + width)
    y2 = min(float(image_height), y + height)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("COCO bbox is outside image bounds")

    clipped_width = x2 - x1
    clipped_height = y2 - y1
    x_center = x1 + clipped_width / 2
    y_center = y1 + clipped_height / 2
    return (
        x_center / image_width,
        y_center / image_height,
        clipped_width / image_width,
        clipped_height / image_height,
    )


def split_images_by_source(
    images: list[dict[str, Any]], *, train_ratio: float = 0.85, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")

    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for image in images:
        groups[str(image.get("source_dataset", "<missing>"))].append(image)

    train_images: list[dict[str, Any]] = []
    val_images: list[dict[str, Any]] = []
    for source, group in sorted(groups.items()):
        shuffled = list(group)
        rng.shuffle(shuffled)
        train_count = round(len(shuffled) * train_ratio)
        if len(shuffled) > 1:
            train_count = min(max(1, train_count), len(shuffled) - 1)
        train_images.extend(shuffled[:train_count])
        val_images.extend(shuffled[train_count:])

    return _sort_images(train_images), _sort_images(val_images)


def write_yolo_dataset(
    *,
    annotations_path: Path,
    images_dir: Path,
    taxonomy_path: Path,
    output_dir: Path,
    train_ratio: float = 0.85,
    seed: int = 42,
    copy_images: bool = False,
) -> DatasetSummary:
    coco = load_coco(annotations_path, require_annotations=True)
    taxonomy = load_taxonomy(taxonomy_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_images, val_images = split_images_by_source(coco["images"], train_ratio=train_ratio, seed=seed)
    annotations_by_image_id = _annotations_by_image_id(coco["annotations"])

    label_count = 0
    label_count += _write_split("train", train_images, annotations_by_image_id, images_dir, output_dir, taxonomy, copy_images)
    label_count += _write_split("val", val_images, annotations_by_image_id, images_dir, output_dir, taxonomy, copy_images)
    _write_dataset_yaml(output_dir, taxonomy)
    _write_split_metadata(output_dir, train_images, val_images, train_ratio, seed)

    return DatasetSummary(
        output_dir=output_dir,
        train_images=len(train_images),
        val_images=len(val_images),
        labels=label_count,
        categories=len(taxonomy.categories),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a source-balanced YOLO dataset from COCO training annotations")
    parser.add_argument("--annotations", type=Path, default=Path("data/train/annotations.json"))
    parser.add_argument("--images", type=Path, default=Path("data/train/images"))
    parser.add_argument("--taxonomy", type=Path, default=Path("taxonomy.json"))
    parser.add_argument("--output", type=Path, default=Path("data/yolo"))
    parser.add_argument("--train-ratio", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-images", action="store_true", help="Copy images instead of creating symlinks")
    args = parser.parse_args()

    summary = write_yolo_dataset(
        annotations_path=args.annotations,
        images_dir=args.images,
        taxonomy_path=args.taxonomy,
        output_dir=args.output,
        train_ratio=args.train_ratio,
        seed=args.seed,
        copy_images=args.copy_images,
    )
    print(
        json.dumps(
            {
                "output_dir": str(summary.output_dir),
                "train_images": summary.train_images,
                "val_images": summary.val_images,
                "labels": summary.labels,
                "categories": summary.categories,
            },
            indent=2,
        )
    )


def _annotations_by_image_id(annotations: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in annotations:
        grouped[int(annotation["image_id"])].append(annotation)
    return grouped


def _write_split(
    split: str,
    images: list[dict[str, Any]],
    annotations_by_image_id: dict[int, list[dict[str, Any]]],
    source_images_dir: Path,
    output_dir: Path,
    taxonomy: Taxonomy,
    copy_images: bool,
) -> int:
    image_output_dir = output_dir / "images" / split
    label_output_dir = output_dir / "labels" / split
    _reset_dir(image_output_dir)
    _reset_dir(label_output_dir)

    category_id_to_class_idx = taxonomy.category_id_to_class_idx
    label_count = 0
    for image in images:
        file_name = str(image["file_name"])
        source_image = source_images_dir / file_name
        target_image = image_output_dir / file_name
        _link_or_copy_image(source_image, target_image, copy_images=copy_images)

        label_lines: list[str] = []
        for annotation in annotations_by_image_id.get(int(image["id"]), []):
            class_idx = category_id_to_class_idx.get(int(annotation["category_id"]))
            if class_idx is None:
                raise ValueError(f"unknown category_id in annotation: {annotation['category_id']}")
            x_center, y_center, width, height = coco_bbox_to_yolo(
                annotation["bbox"], int(image["width"]), int(image["height"])
            )
            label_lines.append(f"{class_idx} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
            label_count += 1

        (label_output_dir / f"{Path(file_name).stem}.txt").write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8"
        )

    return label_count


def _reset_dir(path: Path) -> None:
    if path.exists() or path.is_symlink():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _link_or_copy_image(source_image: Path, target_image: Path, *, copy_images: bool) -> None:
    if not source_image.exists():
        raise FileNotFoundError(f"missing source image: {source_image}")
    if target_image.exists() or target_image.is_symlink():
        target_image.unlink()
    target_image.parent.mkdir(parents=True, exist_ok=True)
    if copy_images:
        shutil.copy2(source_image, target_image)
        return
    try:
        target_image.symlink_to(source_image.resolve())
    except OSError:
        shutil.copy2(source_image, target_image)


def _write_dataset_yaml(output_dir: Path, taxonomy: Taxonomy) -> None:
    lines = [
        f"path: {output_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(taxonomy.categories)}",
        "names:",
    ]
    for class_idx, name in taxonomy.yolo_names.items():
        escaped_name = name.replace("'", "''")
        lines.append(f"  {class_idx}: '{escaped_name}'")
    (output_dir / "dataset.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_split_metadata(
    output_dir: Path, train_images: list[dict[str, Any]], val_images: list[dict[str, Any]], train_ratio: float, seed: int
) -> None:
    metadata = {
        "train_ratio": train_ratio,
        "seed": seed,
        "train_image_ids": [int(image["id"]) for image in train_images],
        "val_image_ids": [int(image["id"]) for image in val_images],
        "source_counts": {
            "train": _source_counts(train_images),
            "val": _source_counts(val_images),
        },
    }
    (output_dir / "split.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def _source_counts(images: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for image in images:
        counts[str(image.get("source_dataset", "<missing>"))] += 1
    return dict(sorted(counts.items()))


def _sort_images(images: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(images, key=lambda image: (str(image.get("source_dataset", "")), str(image["file_name"]), int(image["id"])))


if __name__ == "__main__":
    main()
