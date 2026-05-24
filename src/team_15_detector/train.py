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
    model: str = "yolov8n.pt"
    epochs: int = 30
    imgsz: int = 640
    batch: int | float = 16
    device: str = "auto"
    project: Path = Path("runs/train")
    name: str = "yolov8n-finetune"
    seed: int = 42
    workers: int = 8
    patience: int = 20
    exist_ok: bool = False
    deterministic: bool = True
    # Learning-rate / scheduler knobs (None => Ultralytics defaults: lr0=0.01,
    # lrf=0.01, cos_lr=False, warmup_epochs=3.0). Override these for fine-tune
    # refinement runs from an already-converged best.pt -- typical safe values:
    #   lr0=0.0005, lrf=0.01, cos_lr=True, warmup_epochs=1.0, epochs=5-10
    lr0: float | None = None
    lrf: float | None = None
    cos_lr: bool | None = None
    warmup_epochs: float | None = None
    # Augmentation / freezing knobs (None => Ultralytics defaults: mosaic=1.0,
    # close_mosaic=10, freeze=None). For a short refinement run from a converged
    # model, set mosaic=0.0 -- mosaic-collaged images fight the polishing step.
    # `freeze` can pin the first N backbone layers and refine only the head.
    mosaic: float | None = None
    close_mosaic: int | None = None
    freeze: int | None = None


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
    parser.add_argument("--batch", type=parse_batch_value,
                        default=TrainConfig.batch)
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
    parser.add_argument(
        "--lr0",
        type=float,
        default=None,
        help="Initial learning rate (Ultralytics default 0.01). For fine-tune refinement from best.pt try 0.0005.",
    )
    parser.add_argument(
        "--lrf",
        type=float,
        default=None,
        help="Final LR fraction of lr0 (Ultralytics default 0.01).",
    )
    parser.add_argument(
        "--cos-lr",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use cosine LR schedule (Ultralytics default False). Recommended ON for short fine-tune runs.",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=float,
        default=None,
        help="Warmup epochs (Ultralytics default 3.0). Use 1.0 or less for short refinement runs.",
    )
    parser.add_argument(
        "--mosaic",
        type=float,
        default=None,
        help="Mosaic augmentation probability (Ultralytics default 1.0). Set to 0.0 for refinement runs of already-converged models -- mosaic-collaged images fight final-stage polishing.",
    )
    parser.add_argument(
        "--close-mosaic",
        type=int,
        default=None,
        help="Disable mosaic for the last N epochs of training (Ultralytics default 10). With epochs<=10 this never fires; set --mosaic 0.0 instead for a short refinement run.",
    )
    parser.add_argument(
        "--freeze",
        type=int,
        default=None,
        help="Freeze the first N layers (backbone) and refine only the head. Useful to avoid catastrophic forgetting on a converged checkpoint. Common: --freeze 10.",
    )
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
        lr0=args.lr0,
        lrf=args.lrf,
        cos_lr=args.cos_lr,
        warmup_epochs=args.warmup_epochs,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        freeze=args.freeze,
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
    kwargs: dict[str, Any] = {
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
    }
    # Only forward LR knobs that the user explicitly set; otherwise let
    # Ultralytics use its defaults so existing training runs reproduce exactly.
    if config.lr0 is not None:
        kwargs["lr0"] = config.lr0
    if config.lrf is not None:
        kwargs["lrf"] = config.lrf
    if config.cos_lr is not None:
        kwargs["cos_lr"] = config.cos_lr
    if config.warmup_epochs is not None:
        kwargs["warmup_epochs"] = config.warmup_epochs
    if config.mosaic is not None:
        kwargs["mosaic"] = config.mosaic
    if config.close_mosaic is not None:
        kwargs["close_mosaic"] = config.close_mosaic
    if config.freeze is not None:
        kwargs["freeze"] = config.freeze
    return kwargs


def parse_batch_value(value: str) -> int | float:
    parsed = float(value)
    if parsed.is_integer():
        return int(parsed)
    return parsed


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
    summary = {
        "train_ratio": split_data.get("train_ratio"),
        "seed": split_data.get("seed"),
        "train_images": len(train_image_ids),
        "val_images": len(val_image_ids),
        "source_counts": split_data.get("source_counts"),
    }
    if "source_filter" in split_data:
        summary["source_filter"] = split_data["source_filter"]
    if "source_counts_before_filter" in split_data:
        summary["source_counts_before_filter"] = split_data["source_counts_before_filter"]
    return summary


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
