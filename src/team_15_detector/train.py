from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrainConfig:
    data: Path = Path("data/yolo/dataset.yaml")
    model: str = "yolov8s.pt"
    epochs: int = 30
    imgsz: int = 1280
    batch: int = 8
    device: str = "auto"
    project: Path = Path("runs/train")
    name: str = "yolov8s-finetune"
    seed: int = 42
    workers: int = 8
    patience: int = 20
    exist_ok: bool = False
    deterministic: bool = True
    # Augmentation overrides — leaderboard test set is real photos, bottle labels are
    # not left-right symmetric, so we disable horizontal flip and add modest mixup +
    # close mosaic for the last epochs (standard YOLO trick).
    fliplr: float = 0.0
    flipud: float = 0.0
    mosaic: float = 1.0
    mixup: float = 0.1
    close_mosaic: int = 10
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    degrees: float = 5.0
    translate: float = 0.1
    scale: float = 0.5
    cos_lr: bool = True
    warmup_epochs: int = 5
    lrf: float = 0.01
    cache: bool = False


@dataclass(frozen=True)
class DeviceInfo:
    cuda_available: bool
    cuda_device_count: int
    mps_available: bool


def main() -> None:
    config = parse_args()
    metadata = train_model(config)
    print(json.dumps(metadata, indent=2))


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(
        description="Fine-tune a YOLO detector on the prepared Hackology dataset")
    parser.add_argument("--data", type=Path, default=TrainConfig.data,
                        help="YOLO dataset.yaml path from prepare-yolo-dataset")
    parser.add_argument("--model", default=TrainConfig.model,
                        help="Base model or checkpoint path")
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--imgsz", type=int, default=TrainConfig.imgsz)
    parser.add_argument("--batch", type=int, default=TrainConfig.batch)
    parser.add_argument("--device", default=TrainConfig.device,
                        help="Ultralytics device: auto, 0, 0,1, mps, or cpu")
    parser.add_argument("--project", type=Path, default=TrainConfig.project)
    parser.add_argument("--name", default=TrainConfig.name)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--workers", type=int, default=TrainConfig.workers)
    parser.add_argument("--patience", type=int, default=TrainConfig.patience)
    parser.add_argument("--exist-ok", action="store_true",
                        help="Allow Ultralytics to reuse an existing run directory")
    parser.add_argument("--non-deterministic", action="store_true",
                        help="Disable deterministic training mode")
    parser.add_argument("--fliplr", type=float, default=TrainConfig.fliplr,
                        help="Horizontal flip probability (0 disables)")
    parser.add_argument("--flipud", type=float, default=TrainConfig.flipud)
    parser.add_argument("--mosaic", type=float, default=TrainConfig.mosaic)
    parser.add_argument("--mixup", type=float, default=TrainConfig.mixup)
    parser.add_argument("--close-mosaic", type=int,
                        default=TrainConfig.close_mosaic)
    parser.add_argument("--hsv-h", type=float, default=TrainConfig.hsv_h)
    parser.add_argument("--hsv-s", type=float, default=TrainConfig.hsv_s)
    parser.add_argument("--hsv-v", type=float, default=TrainConfig.hsv_v)
    parser.add_argument("--degrees", type=float, default=TrainConfig.degrees)
    parser.add_argument("--translate", type=float,
                        default=TrainConfig.translate)
    parser.add_argument("--scale", type=float, default=TrainConfig.scale)
    parser.add_argument("--cos-lr", action="store_true", default=TrainConfig.cos_lr,
                        help="Use cosine LR scheduler (default: True)")
    parser.add_argument("--no-cos-lr", action="store_true",
                        help="Disable cosine LR scheduler")
    parser.add_argument("--warmup-epochs", type=int, default=TrainConfig.warmup_epochs,
                        help="Warmup epochs (default: 5)")
    parser.add_argument("--lrf", type=float, default=TrainConfig.lrf,
                        help="Final LR as fraction of lr0 (default: 0.01)")
    parser.add_argument("--cache", action="store_true",
                        help="Cache images in RAM (ultralytics cache=True)")
    args = parser.parse_args()

    return TrainConfig(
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
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        cos_lr=not args.no_cos_lr,
        warmup_epochs=args.warmup_epochs,
        lrf=args.lrf,
        cache=args.cache,
    )


def train_model(config: TrainConfig) -> dict[str, Any]:
    if not config.data.exists():
        raise FileNotFoundError(f"missing YOLO dataset config: {config.data}")

    from ultralytics import YOLO

    model = YOLO(config.model)
    train_kwargs = build_train_kwargs(config)
    print(
        f"Using training device: {train_kwargs['device']} (requested: {config.device})", file=sys.stderr)
    results = model.train(**train_kwargs)
    save_dir = Path(results.save_dir)
    metadata = build_training_metadata(
        config=config, save_dir=save_dir, repo_dir=Path.cwd(), train_kwargs=train_kwargs)
    metadata_path = save_dir / "train_metadata.json"
    metadata["outputs"]["metadata_path"] = str(metadata_path)
    metadata_path.write_text(json.dumps(
        metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def build_train_kwargs(config: TrainConfig, *, device_info: DeviceInfo | None = None) -> dict[str, Any]:
    return {
        "data": str(config.data),
        "epochs": config.epochs,
        "imgsz": config.imgsz,
        "batch": config.batch,
        "device": resolve_device(config.device, device_info=device_info),
        "project": str(config.project),
        "name": config.name,
        "seed": config.seed,
        "workers": config.workers,
        "patience": config.patience,
        "exist_ok": config.exist_ok,
        "deterministic": config.deterministic,
        "fliplr": config.fliplr,
        "flipud": config.flipud,
        "mosaic": config.mosaic,
        "mixup": config.mixup,
        "close_mosaic": config.close_mosaic,
        "hsv_h": config.hsv_h,
        "hsv_s": config.hsv_s,
        "hsv_v": config.hsv_v,
        "degrees": config.degrees,
        "translate": config.translate,
        "scale": config.scale,
        "cos_lr": config.cos_lr,
        "warmup_epochs": config.warmup_epochs,
        "lrf": config.lrf,
        "cache": config.cache,
    }


def normalize_device(device: str) -> int | str:
    return resolve_device(device)


def resolve_device(device: str, *, device_info: DeviceInfo | None = None) -> int | str:
    info = device_info or detect_device_info()
    stripped = device.strip()
    normalized = stripped.lower()

    if normalized == "auto":
        if info.cuda_available and info.cuda_device_count > 0:
            return 0
        if info.mps_available:
            return "mps"
        return "cpu"

    if normalized == "cpu":
        return "cpu"
    if normalized == "mps":
        if not info.mps_available:
            raise ValueError(
                "device=mps requested, but PyTorch MPS is not available")
        return "mps"

    if stripped.isdigit():
        device_index = int(stripped)
        if info.cuda_available and device_index < info.cuda_device_count:
            return device_index
        if device_index == 0 and info.mps_available:
            return "mps"
        if device_index == 0:
            return "cpu"
        raise ValueError(
            f"device={stripped} requested, but only {info.cuda_device_count} CUDA device(s) are available")
    return stripped


def detect_device_info() -> DeviceInfo:
    try:
        import torch
    except ImportError:
        return DeviceInfo(cuda_available=False, cuda_device_count=0, mps_available=False)

    cuda_available = bool(torch.cuda.is_available())
    cuda_device_count = int(torch.cuda.device_count()) if cuda_available else 0
    mps_backend = getattr(torch.backends, "mps", None)
    mps_available = bool(
        mps_backend is not None and mps_backend.is_available())
    return DeviceInfo(cuda_available=cuda_available, cuda_device_count=cuda_device_count, mps_available=mps_available)


def build_training_metadata(
    *, config: TrainConfig, save_dir: Path, repo_dir: Path, train_kwargs: dict[str, Any] | None = None
) -> dict[str, Any]:
    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"
    return {
        "config": _json_ready_config(config),
        "train_args": train_kwargs,
        "split": load_split_summary(config.data),
        "outputs": {
            "save_dir": str(save_dir),
            "best_weights": str(best_weights),
            "last_weights": str(last_weights),
        },
        "git": {
            "commit": get_git_commit(repo_dir),
        },
    }


def load_split_summary(data_yaml_path: Path) -> dict[str, Any] | None:
    split_path = data_yaml_path.parent / "split.json"
    if not split_path.exists():
        return None

    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    train_image_ids = split_data.get("train_image_ids", [])
    val_image_ids = split_data.get("val_image_ids", [])
    return {
        "train_ratio": split_data.get("train_ratio"),
        "seed": split_data.get("seed"),
        "train_images": len(train_image_ids),
        "val_images": len(val_image_ids),
        "source_counts": split_data.get("source_counts"),
    }


def get_git_commit(repo_dir: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() or None


def _json_ready_config(config: TrainConfig) -> dict[str, Any]:
    data = asdict(config)
    for key, value in data.items():
        if isinstance(value, Path):
            data[key] = str(value)
    return data


if __name__ == "__main__":
    main()
