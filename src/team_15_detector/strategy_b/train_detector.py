"""Train the strategy-B single-class detector.

Thin wrapper around ``team_15_detector.train`` that defaults to the single-class
dataset and a sensible model/config. Every flag of the underlying ``train_model``
is still tweakable from the CLI; we just pre-populate the defaults that make
sense for the easier "find any bottle" task.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from team_15_detector.train import TrainConfig, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the strategy-B single-class detector")
    parser.add_argument("--data", type=Path, default=Path("data/yolo_single_class/dataset.yaml"))
    parser.add_argument("--model", default="yolov8s.pt", help="Base weights (default: yolov8s.pt)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--project", type=Path, default=Path("runs/train"))
    parser.add_argument("--name", default="strategy_b-detector")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--non-deterministic", action="store_true")
    parser.add_argument("--fliplr", type=float, default=0.0)
    parser.add_argument("--flipud", type=float, default=0.0)
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--mixup", type=float, default=0.1)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--cache", action="store_true")
    args = parser.parse_args()

    config = TrainConfig(
        data=args.data,
        model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        seed=args.seed,
        workers=args.workers,
        patience=args.patience,
        exist_ok=args.exist_ok,
        deterministic=not args.non_deterministic,
        fliplr=args.fliplr,
        flipud=args.flipud,
        mosaic=args.mosaic,
        mixup=args.mixup,
        close_mosaic=args.close_mosaic,
        cache=args.cache,
    )
    metadata = train_model(config)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
