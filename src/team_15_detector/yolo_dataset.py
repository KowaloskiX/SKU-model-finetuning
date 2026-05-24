from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from team_15_detector.coco import load_coco
from team_15_detector.taxonomy import Taxonomy, load_taxonomy

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


@dataclass(frozen=True)
class DatasetSummary:
    output_dir: Path
    train_images: int
    val_images: int
    labels: int
    categories: int


@dataclass(frozen=True)
class SourceFilterConfig:
    include_sources: tuple[str, ...] = ()
    exclude_sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        overlap = set(self.include_sources) & set(self.exclude_sources)
        if overlap:
            raise ValueError(f"source cannot be both included and excluded: {sorted(overlap)}")

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "include_sources": list(self.include_sources),
            "exclude_sources": list(self.exclude_sources),
        }


@dataclass(frozen=True)
class LabelPreflightSummary:
    dataset_yaml: Path
    train_source: str
    train_rows: int
    unique_train_images: int
    labels_found: int
    labels_missing: int
    total_train_labels: int
    missing_label_examples: list[str]

    def to_json_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["dataset_yaml"] = str(self.dataset_yaml)
        return data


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


def filter_images_by_source(images: list[dict[str, Any]], config: SourceFilterConfig) -> list[dict[str, Any]]:
    include_sources = set(config.include_sources)
    exclude_sources = set(config.exclude_sources)
    filtered = []
    for image in images:
        source = str(image.get("source_dataset", "<missing>"))
        if include_sources and source not in include_sources:
            continue
        if source in exclude_sources:
            continue
        filtered.append(image)
    if not filtered:
        raise ValueError(f"source filter removed all images: {config.to_json_dict()}")
    return _sort_images(filtered)


def write_yolo_dataset(
    *,
    annotations_path: Path,
    images_dir: Path,
    taxonomy_path: Path,
    output_dir: Path,
    train_ratio: float = 0.85,
    seed: int = 42,
    copy_images: bool = False,
    source_filter: SourceFilterConfig = SourceFilterConfig(),
) -> DatasetSummary:
    coco = load_coco(annotations_path, require_annotations=True)
    taxonomy = load_taxonomy(taxonomy_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    original_images = list(coco["images"])
    filtered_images = filter_images_by_source(original_images, source_filter)
    train_images, val_images = split_images_by_source(filtered_images, train_ratio=train_ratio, seed=seed)
    annotations_by_image_id = _annotations_by_image_id(coco["annotations"])

    label_count = 0
    label_count += _write_split("train", train_images, annotations_by_image_id, images_dir, output_dir, taxonomy, copy_images)
    label_count += _write_split("val", val_images, annotations_by_image_id, images_dir, output_dir, taxonomy, copy_images)
    _write_dataset_yaml(output_dir, taxonomy)
    _write_split_metadata(
        output_dir,
        train_images,
        val_images,
        train_ratio,
        seed,
        original_images=original_images,
        source_filter=source_filter,
    )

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
    parser.add_argument(
        "--include-source",
        action="append",
        default=[],
        help="Only include images from this source_dataset. Repeat to include multiple sources.",
    )
    parser.add_argument(
        "--exclude-source",
        action="append",
        default=[],
        help="Exclude images from this source_dataset. Repeat to exclude multiple sources.",
    )
    args = parser.parse_args()

    summary = write_yolo_dataset(
        annotations_path=args.annotations,
        images_dir=args.images,
        taxonomy_path=args.taxonomy,
        output_dir=args.output,
        train_ratio=args.train_ratio,
        seed=args.seed,
        copy_images=args.copy_images,
        source_filter=SourceFilterConfig(
            include_sources=tuple(args.include_source),
            exclude_sources=tuple(args.exclude_source),
        ),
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


def validate_yolo_label_paths(dataset_yaml: Path | str) -> LabelPreflightSummary:
    dataset_yaml = Path(dataset_yaml)
    config = _read_simple_dataset_yaml(dataset_yaml)
    dataset_root = _dataset_root(dataset_yaml, config)
    train_source = str(config.get("train", ""))
    if not train_source:
        raise ValueError(f"dataset yaml has no train source: {dataset_yaml}")

    train_paths = _load_train_image_paths(dataset_root, train_source)
    unique_train_images = len(set(train_paths))
    labels_found = 0
    labels_missing = 0
    total_train_labels = 0
    missing_examples: list[str] = []
    for image_path in train_paths:
        label_path = _image_path_to_label_path(image_path)
        if not label_path.exists():
            labels_missing += 1
            if len(missing_examples) < 10:
                missing_examples.append(str(label_path))
            continue
        labels_found += 1
        total_train_labels += _count_label_rows(label_path)

    summary = LabelPreflightSummary(
        dataset_yaml=dataset_yaml,
        train_source=train_source,
        train_rows=len(train_paths),
        unique_train_images=unique_train_images,
        labels_found=labels_found,
        labels_missing=labels_missing,
        total_train_labels=total_train_labels,
        missing_label_examples=missing_examples,
    )

    if summary.train_rows == 0:
        raise ValueError(f"YOLO label preflight failed: no train images found for {dataset_yaml}")
    if summary.labels_found == 0 or summary.labels_missing > 0:
        raise ValueError(f"YOLO label preflight failed: {json.dumps(summary.to_json_dict(), indent=2)}")
    if summary.total_train_labels == 0:
        raise ValueError(f"YOLO label preflight failed: no label rows found for {dataset_yaml}")
    return summary


def _read_simple_dataset_yaml(dataset_yaml: Path) -> dict[str, str]:
    config: dict[str, str] = {}
    for raw_line in dataset_yaml.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip().strip('"').strip("'")
        if key.strip() in {"path", "train", "val"}:
            config[key.strip()] = value
    return config


def _dataset_root(dataset_yaml: Path, config: dict[str, str]) -> Path:
    raw_path = config.get("path")
    if not raw_path:
        return dataset_yaml.parent
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (dataset_yaml.parent / path).absolute()


def _load_train_image_paths(dataset_root: Path, train_source: str) -> list[Path]:
    source_path = Path(train_source)
    if not source_path.is_absolute():
        source_path = dataset_root / source_path

    if source_path.is_file() and source_path.suffix == ".txt":
        paths: list[Path] = []
        for line in source_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            image_path = Path(stripped)
            paths.append(image_path if image_path.is_absolute() else dataset_root / image_path)
        return paths

    if source_path.is_dir():
        return sorted(path for path in source_path.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)

    raise FileNotFoundError(f"missing YOLO train source: {source_path}")


def _image_path_to_label_path(image_path: Path) -> Path:
    image_text = str(image_path)
    image_segment = f"{Path('/').anchor}images{Path('/').anchor}"
    label_segment = f"{Path('/').anchor}labels{Path('/').anchor}"
    if image_segment not in image_text:
        raise ValueError(f"image path does not contain /images/ segment: {image_path}")
    return Path(label_segment.join(image_text.rsplit(image_segment, 1))).with_suffix(".txt")


def _count_label_rows(label_path: Path) -> int:
    return sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())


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
    output_dir: Path,
    train_images: list[dict[str, Any]],
    val_images: list[dict[str, Any]],
    train_ratio: float,
    seed: int,
    *,
    original_images: list[dict[str, Any]],
    source_filter: SourceFilterConfig,
) -> None:
    metadata = {
        "train_ratio": train_ratio,
        "seed": seed,
        "source_filter": source_filter.to_json_dict(),
        "source_counts_before_filter": _source_counts(original_images),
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
