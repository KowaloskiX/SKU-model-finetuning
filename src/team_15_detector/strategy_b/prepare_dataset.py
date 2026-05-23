"""Build a single-class YOLO dataset for the strategy-B detector.

Re-uses ``team_15_detector.yolo_dataset.write_yolo_dataset`` with ``single_class=True``,
which collapses every annotation to class index 0 ('object'). The detector then learns
purely *where* bottles are, leaving SKU identification to the embedding gallery stage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from team_15_detector.yolo_dataset import REAL_SOURCE, write_yolo_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the single-class YOLO dataset for strategy B")
    parser.add_argument("--annotations", type=Path, default=Path("data/train/annotations.json"))
    parser.add_argument("--images", type=Path, default=Path("data/train/images"))
    parser.add_argument("--taxonomy", type=Path, default=Path("taxonomy.json"))
    parser.add_argument("--output", type=Path, default=Path("data/yolo_single_class"))
    parser.add_argument("--train-ratio", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-images", action="store_true")
    parser.add_argument(
        "--val-source",
        action="append",
        dest="val_sources",
        default=[REAL_SOURCE],
        help=(
            "Source(s) eligible for the val split. Default: only real photos "
            f"({REAL_SOURCE}), matching the leaderboard distribution."
        ),
    )
    parser.add_argument(
        "--real-oversample",
        type=int,
        default=3,
        help="Duplicate real-photo train entries this many times (default: 3).",
    )
    args = parser.parse_args()

    val_sources = tuple(args.val_sources) if args.val_sources else None
    summary = write_yolo_dataset(
        annotations_path=args.annotations,
        images_dir=args.images,
        taxonomy_path=args.taxonomy,
        output_dir=args.output,
        train_ratio=args.train_ratio,
        seed=args.seed,
        copy_images=args.copy_images,
        val_sources=val_sources,
        real_oversample=args.real_oversample,
        single_class=True,
    )
    print(
        json.dumps(
            {
                "output_dir": str(summary.output_dir),
                "train_images": summary.train_images,
                "val_images": summary.val_images,
                "labels": summary.labels,
                "categories": summary.categories,
                "train_oversample_factor": summary.train_oversample_factor,
                "val_sources": list(summary.val_sources),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
