from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from shelf_detector.device import resolve_device
from shelf_detector.training.train import get_git_commit, load_split_summary


@dataclass(frozen=True)
class EvalConfig:
    data: Path = Path("data/yolo/dataset.yaml")
    model: str = "runs/train/yolov8n-finetune/weights/best.pt"
    imgsz: int = 640
    batch: int = 16
    device: str = "auto"
    project: Path = Path("runs/val")
    name: str = "yolov8n-finetune-val"
    split: str = "val"
    workers: int = 8
    exist_ok: bool = False
    plots: bool = True


def main() -> None:
    config = parse_args()
    metadata = evaluate_model(config)
    print(json.dumps(metadata, indent=2))


def parse_args() -> EvalConfig:
    parser = argparse.ArgumentParser(description="Evaluate a YOLO checkpoint on the prepared Hackology validation split")
    parser.add_argument("--data", type=Path, default=EvalConfig.data, help="YOLO dataset.yaml path from prepare-yolo-dataset")
    parser.add_argument("--model", default=EvalConfig.model, help="Checkpoint path to evaluate")
    parser.add_argument("--imgsz", type=int, default=EvalConfig.imgsz)
    parser.add_argument("--batch", type=int, default=EvalConfig.batch)
    parser.add_argument("--device", default=EvalConfig.device, help="Ultralytics device: auto, 0, 0,1, mps, or cpu")
    parser.add_argument("--project", type=Path, default=EvalConfig.project)
    parser.add_argument("--name", default=EvalConfig.name)
    parser.add_argument("--split", default=EvalConfig.split, help="Dataset split to evaluate, normally val")
    parser.add_argument("--workers", type=int, default=EvalConfig.workers)
    parser.add_argument("--exist-ok", action="store_true", help="Allow Ultralytics to reuse an existing run directory")
    parser.add_argument("--no-plots", action="store_true", help="Disable Ultralytics validation plots")
    args = parser.parse_args()

    return EvalConfig(
        data=args.data,
        model=args.model,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        split=args.split,
        workers=args.workers,
        exist_ok=args.exist_ok,
        plots=not args.no_plots,
    )


def evaluate_model(config: EvalConfig) -> dict[str, Any]:
    if not config.data.exists():
        raise FileNotFoundError(f"missing YOLO dataset config: {config.data}")

    from ultralytics import YOLO

    model = YOLO(config.model)
    eval_kwargs = build_eval_kwargs(config)
    print(f"Using evaluation device: {eval_kwargs['device']} (requested: {config.device})", file=sys.stderr)
    results = model.val(**eval_kwargs)
    save_dir = Path(getattr(results, "save_dir", config.project / config.name))
    metadata = build_evaluation_metadata(
        config=config, results=results, save_dir=save_dir, repo_dir=Path.cwd(), eval_kwargs=eval_kwargs
    )
    metadata_path = save_dir / "eval_metadata.json"
    metadata["outputs"]["metadata_path"] = str(metadata_path)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def build_eval_kwargs(config: EvalConfig) -> dict[str, Any]:
    return {
        "data": str(config.data),
        "imgsz": config.imgsz,
        "batch": config.batch,
        "device": resolve_device(config.device),
        "project": str(config.project),
        "name": config.name,
        "split": config.split,
        "workers": config.workers,
        "exist_ok": config.exist_ok,
        "plots": config.plots,
    }


def build_evaluation_metadata(
    *, config: EvalConfig, results: Any, save_dir: Path, repo_dir: Path, eval_kwargs: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "config": _json_ready_config(config),
        "eval_args": eval_kwargs,
        "split": load_split_summary(config.data),
        "metrics": extract_metrics(results),
        "outputs": {
            "save_dir": str(save_dir),
        },
        "git": {
            "commit": get_git_commit(repo_dir),
        },
    }


def extract_metrics(results: Any) -> dict[str, Any]:
    metrics: dict[str, Any] = {}

    results_dict = getattr(results, "results_dict", None)
    if isinstance(results_dict, dict):
        metrics["raw"] = {str(key): _json_value(value) for key, value in results_dict.items()}

    box = getattr(results, "box", None)
    if box is not None:
        for output_name, attr_name in {
            "precision": "mp",
            "recall": "mr",
            "map50": "map50",
            "map50_95": "map",
        }.items():
            value = getattr(box, attr_name, None)
            if value is not None:
                metrics[output_name] = _json_value(value)

    return metrics


def _json_ready_config(config: EvalConfig) -> dict[str, Any]:
    data = asdict(config)
    for key, value in data.items():
        if isinstance(value, Path):
            data[key] = str(value)
    return data


def _json_value(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, list | tuple):
        return [_json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


if __name__ == "__main__":
    main()
