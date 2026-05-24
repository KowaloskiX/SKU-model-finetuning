from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shelf_detector.device import resolve_device
from shelf_detector.training.hierarchical_loss import (
    install_hierarchical_loss,
    load_hierarchy_weight_matrix,
    set_hierarchy_weights,
)
from shelf_detector.training.train import build_training_metadata


@dataclass(frozen=True)
class HierarchicalTrainConfig:
    data: Path = Path("data/yolo/dataset.yaml")
    warmstart: Path = Path("weights/baseline_yolo11m.pt")
    base_model: str = "yolo11m.pt"
    hierarchy: Path = Path("hierarchy_map.json")
    taxonomy: Path = Path("taxonomy.json")
    alpha: float = 2.0
    beta: float = 0.3
    same_super_weight: float = 1.0
    epochs: int = 15
    imgsz: int = 960
    batch: int = 8
    lr0: float = 0.001
    device: str = "auto"
    project: Path = Path("runs/train")
    name: str = "yolo11m-hierarchical-r1"
    seed: int = 42
    workers: int = 8
    patience: int = 10
    exist_ok: bool = False
    deterministic: bool = True


def main() -> None:
    config = parse_args()
    metadata = train_hierarchical_model(config)
    print(json.dumps(metadata, indent=2))


def parse_args() -> HierarchicalTrainConfig:
    p = argparse.ArgumentParser(description="Fine-tune YOLO with Hierarchical Cross-Entropy loss")
    p.add_argument("--data", type=Path, default=HierarchicalTrainConfig.data)
    p.add_argument(
        "--warmstart",
        type=Path,
        default=HierarchicalTrainConfig.warmstart,
        help="Path to baseline best.pt to warm-start from (colleague's flat YOLO11m)",
    )
    p.add_argument(
        "--base-model",
        default=HierarchicalTrainConfig.base_model,
        help="Architecture identifier passed to YOLO() (only used when --warmstart is absent)",
    )
    p.add_argument("--hierarchy", type=Path, default=HierarchicalTrainConfig.hierarchy)
    p.add_argument("--taxonomy", type=Path, default=HierarchicalTrainConfig.taxonomy)
    p.add_argument("--alpha", type=float, default=HierarchicalTrainConfig.alpha)
    p.add_argument("--beta", type=float, default=HierarchicalTrainConfig.beta)
    p.add_argument("--same-super-weight", type=float, default=HierarchicalTrainConfig.same_super_weight)
    p.add_argument("--epochs", type=int, default=HierarchicalTrainConfig.epochs)
    p.add_argument("--imgsz", type=int, default=HierarchicalTrainConfig.imgsz)
    p.add_argument("--batch", type=int, default=HierarchicalTrainConfig.batch)
    p.add_argument("--lr0", type=float, default=HierarchicalTrainConfig.lr0)
    p.add_argument("--device", default=HierarchicalTrainConfig.device)
    p.add_argument("--project", type=Path, default=HierarchicalTrainConfig.project)
    p.add_argument("--name", default=HierarchicalTrainConfig.name)
    p.add_argument("--seed", type=int, default=HierarchicalTrainConfig.seed)
    p.add_argument("--workers", type=int, default=HierarchicalTrainConfig.workers)
    p.add_argument("--patience", type=int, default=HierarchicalTrainConfig.patience)
    p.add_argument("--exist-ok", action="store_true")
    p.add_argument("--non-deterministic", action="store_true")
    args = p.parse_args()

    return HierarchicalTrainConfig(
        data=args.data,
        warmstart=args.warmstart,
        base_model=args.base_model,
        hierarchy=args.hierarchy,
        taxonomy=args.taxonomy,
        alpha=args.alpha,
        beta=args.beta,
        same_super_weight=args.same_super_weight,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        device=args.device,
        project=args.project,
        name=args.name,
        seed=args.seed,
        workers=args.workers,
        patience=args.patience,
        exist_ok=args.exist_ok,
        deterministic=not args.non_deterministic,
    )


def train_hierarchical_model(config: HierarchicalTrainConfig) -> dict[str, Any]:
    if not config.data.exists():
        raise FileNotFoundError(f"missing YOLO dataset config: {config.data}")
    if not config.hierarchy.exists():
        raise FileNotFoundError(f"missing hierarchy_map.json at {config.hierarchy}; run `build-hierarchy` first")
    if not config.taxonomy.exists():
        raise FileNotFoundError(f"missing taxonomy.json at {config.taxonomy}")

    weights = load_hierarchy_weight_matrix(
        config.hierarchy,
        config.taxonomy,
        alpha=config.alpha,
        beta=config.beta,
        same_super_weight=config.same_super_weight,
    )
    set_hierarchy_weights(weights)
    install_hierarchical_loss()

    from ultralytics import YOLO

    if config.warmstart.exists():
        print(f"Warm-starting from {config.warmstart}", file=sys.stderr)
        model = YOLO(str(config.warmstart))
    else:
        print(
            f"WARNING: {config.warmstart} not found; loading {config.base_model} architecture instead",
            file=sys.stderr,
        )
        model = YOLO(config.base_model)

    train_kwargs = _build_train_kwargs(config)
    print(f"Using training device: {train_kwargs['device']} (requested: {config.device})", file=sys.stderr)
    results = model.train(**train_kwargs)
    if results is None or not hasattr(results, "save_dir"):
        raise RuntimeError("Ultralytics training returned no results object")
    save_dir = Path(results.save_dir)

    metadata = build_training_metadata(
        config=_legacy_config_shim(config),
        save_dir=save_dir,
        repo_dir=Path.cwd(),
        train_kwargs=train_kwargs,
    )
    metadata["hierarchical"] = {
        "alpha": config.alpha,
        "beta": config.beta,
        "same_super_weight": config.same_super_weight,
        "hierarchy_path": str(config.hierarchy),
        "warmstart": str(config.warmstart) if config.warmstart.exists() else None,
    }
    metadata_path = save_dir / "train_metadata.json"
    metadata["outputs"]["metadata_path"] = str(metadata_path)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _build_train_kwargs(config: HierarchicalTrainConfig) -> dict[str, Any]:
    return {
        "data": str(config.data),
        "epochs": config.epochs,
        "imgsz": config.imgsz,
        "batch": config.batch,
        "lr0": config.lr0,
        "device": resolve_device(config.device),
        "project": str(config.project),
        "name": config.name,
        "seed": config.seed,
        "workers": config.workers,
        "patience": config.patience,
        "exist_ok": config.exist_ok,
        "deterministic": config.deterministic,
    }


def _legacy_config_shim(config: HierarchicalTrainConfig) -> Any:
    """build_training_metadata expects a TrainConfig-like object. Return an asdict-compatible facade."""

    @dataclass(frozen=True)
    class _Facade:
        data: Path
        model: str
        epochs: int
        imgsz: int
        batch: int
        device: str
        project: Path
        name: str
        seed: int
        workers: int
        patience: int
        exist_ok: bool
        deterministic: bool

    return _Facade(
        data=config.data,
        model=str(config.warmstart if config.warmstart.exists() else config.base_model),
        epochs=config.epochs,
        imgsz=config.imgsz,
        batch=config.batch,
        device=config.device,
        project=config.project,
        name=config.name,
        seed=config.seed,
        workers=config.workers,
        patience=config.patience,
        exist_ok=config.exist_ok,
        deterministic=config.deterministic,
    )


if __name__ == "__main__":
    main()
