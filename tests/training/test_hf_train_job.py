from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "hf_train_job.py"
_SPEC = importlib.util.spec_from_file_location("hf_train_job", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
hf_train_job = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hf_train_job)


def test_prepare_yolo_dataset_passes_source_filters(monkeypatch):
    commands = []
    monkeypatch.setattr(hf_train_job, "run", lambda command: commands.append(command))
    args = argparse.Namespace(
        annotations=Path("data/train/annotations.json"),
        images=Path("data/train/images"),
        taxonomy=Path("taxonomy.json"),
        yolo_output=Path("data/yolo-dpr-ft"),
        train_ratio=0.85,
        seed=42,
        include_source=["DPR_MIR_3963_QUALITY_EVALUATION_09072025"],
        exclude_source=[],
    )

    hf_train_job.prepare_yolo_dataset(args)

    command = commands[0]
    assert command[:4] == ["uv", "run", "--no-sync", "prepare-yolo-dataset"]
    assert _arg_value(command, "--output") == "data/yolo-dpr-ft"
    assert _arg_value(command, "--include-source") == "DPR_MIR_3963_QUALITY_EVALUATION_09072025"
    assert "--exclude-source" not in command


def test_train_detector_uses_uploaded_checkpoint_path(monkeypatch):
    commands = []
    monkeypatch.setattr(hf_train_job, "run", lambda command: commands.append(command))
    args = argparse.Namespace(
        yolo_output=Path("data/yolo-dpr-ft"),
        model="data/weights/hierarchical_e30_best.pt",
        epochs=15,
        imgsz=1024,
        batch=0.8,
        device="0",
        project=Path("runs/train"),
        seed=42,
        workers=8,
        patience=8,
        exist_ok=False,
    )

    hf_train_job.train_detector(args, "hierarchical_e30-dpr-ft-e15")

    command = commands[0]
    assert command[:4] == ["uv", "run", "--no-sync", "train-detector"]
    assert _arg_value(command, "--data") == "data/yolo-dpr-ft/dataset.yaml"
    assert _arg_value(command, "--model") == "data/weights/hierarchical_e30_best.pt"
    assert _arg_value(command, "--epochs") == "15"


def test_validate_yolo_dataset_runs_label_preflight(monkeypatch):
    commands = []
    monkeypatch.setattr(hf_train_job, "run", lambda command: commands.append(command))
    args = argparse.Namespace(yolo_output=Path("data/yolo-dpr-ft"))

    hf_train_job.validate_yolo_dataset(args)

    command = commands[0]
    assert command[:4] == ["uv", "run", "--no-sync", "python"]
    assert "validate_yolo_label_paths" in command[-1]
    assert "data/yolo-dpr-ft/dataset.yaml" in command[-1]


def test_upload_run_uses_train_metadata_save_dir(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    actual_run_dir = tmp_path / "runs" / "detect" / "runs" / "train" / "hierarchical_e30-dpr-ft-e15"
    (actual_run_dir / "weights").mkdir(parents=True)
    (actual_run_dir / "weights" / "best.pt").write_bytes(b"weights")
    (actual_run_dir / "train_metadata.json").write_text(
        json.dumps({"outputs": {"save_dir": str(actual_run_dir)}}) + "\n",
        encoding="utf-8",
    )
    commands = []
    monkeypatch.setattr(hf_train_job, "run", lambda command: commands.append(command))
    args = argparse.Namespace(
        skip_upload=False,
        project=Path("runs/train"),
        upload_prefix="runs",
        results_repo="owner/private-dataset",
    )

    hf_train_job.upload_run(args, "hierarchical_e30-dpr-ft-e15")

    assert commands == [
        [
            "hf",
            "upload",
            "owner/private-dataset",
            str(actual_run_dir),
            "runs/hierarchical_e30-dpr-ft-e15",
            "--repo-type",
            "dataset",
        ]
    ]


def _arg_value(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]
