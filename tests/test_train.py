from __future__ import annotations

import json
from pathlib import Path

from team_15_detector.train import (
    DeviceInfo,
    TrainConfig,
    build_train_kwargs,
    build_training_metadata,
    load_split_summary,
    resolve_device,
)


def test_build_train_kwargs_matches_ultralytics_parameters():
    config = TrainConfig(
        data=Path("data/yolo/dataset.yaml"),
        model="yolov8n.pt",
        epochs=3,
        imgsz=320,
        batch=4,
        device="0",
        project=Path("runs/test"),
        name="smoke",
        seed=123,
        workers=2,
        patience=5,
        exist_ok=True,
        deterministic=False,
    )

    assert build_train_kwargs(
        config, device_info=DeviceInfo(cuda_available=True, cuda_device_count=2, mps_available=False)
    ) == {
        "data": "data/yolo/dataset.yaml",
        "epochs": 3,
        "imgsz": 320,
        "batch": 4,
        "device": 0,
        "project": "runs/test",
        "name": "smoke",
        "seed": 123,
        "workers": 2,
        "patience": 5,
        "exist_ok": True,
        "deterministic": False,
        "fliplr": TrainConfig.fliplr,
        "flipud": TrainConfig.flipud,
        "mosaic": TrainConfig.mosaic,
        "mixup": TrainConfig.mixup,
        "close_mosaic": TrainConfig.close_mosaic,
        "hsv_h": TrainConfig.hsv_h,
        "hsv_s": TrainConfig.hsv_s,
        "hsv_v": TrainConfig.hsv_v,
        "degrees": TrainConfig.degrees,
        "translate": TrainConfig.translate,
        "scale": TrainConfig.scale,
        "cache": TrainConfig.cache,
    }


def test_resolve_device_prefers_available_accelerators_and_preserves_explicit_cpu():
    cuda = DeviceInfo(cuda_available=True, cuda_device_count=2, mps_available=False)
    mac = DeviceInfo(cuda_available=False, cuda_device_count=0, mps_available=True)
    cpu_only = DeviceInfo(cuda_available=False, cuda_device_count=0, mps_available=False)

    assert resolve_device("auto", device_info=cuda) == 0
    assert resolve_device("auto", device_info=mac) == "mps"
    assert resolve_device("auto", device_info=cpu_only) == "cpu"
    assert resolve_device("0", device_info=mac) == "mps"
    assert resolve_device("0", device_info=cpu_only) == "cpu"
    assert resolve_device("cpu", device_info=mac) == "cpu"
    assert resolve_device("0,1", device_info=cuda) == "0,1"


def test_load_split_summary_returns_counts_without_large_id_lists(tmp_path):
    data_path = tmp_path / "dataset.yaml"
    data_path.write_text("train: images/train\n", encoding="utf-8")
    (tmp_path / "split.json").write_text(
        json.dumps(
            {
                "train_ratio": 0.85,
                "seed": 42,
                "train_image_ids": [1, 2, 3],
                "val_image_ids": [4],
                "source_counts": {"train": {"real": 2}, "val": {"real": 1}},
            }
        ),
        encoding="utf-8",
    )

    assert load_split_summary(data_path) == {
        "train_ratio": 0.85,
        "seed": 42,
        "train_images": 3,
        "val_images": 1,
        "source_counts": {"train": {"real": 2}, "val": {"real": 1}},
    }


def test_build_training_metadata_records_config_split_and_expected_weights(tmp_path):
    data_path = tmp_path / "dataset.yaml"
    save_dir = tmp_path / "runs" / "smoke"
    data_path.write_text("train: images/train\n", encoding="utf-8")
    (tmp_path / "split.json").write_text(
        json.dumps({"train_ratio": 0.8, "seed": 7, "train_image_ids": [1], "val_image_ids": [2], "source_counts": {}}),
        encoding="utf-8",
    )

    metadata = build_training_metadata(
        config=TrainConfig(data=data_path, project=tmp_path / "runs", name="smoke", seed=7),
        save_dir=save_dir,
        repo_dir=tmp_path,
    )

    assert metadata["config"]["data"] == str(data_path)
    assert metadata["config"]["project"] == str(tmp_path / "runs")
    assert metadata["train_args"] is None
    assert metadata["split"]["train_images"] == 1
    assert metadata["outputs"]["best_weights"] == str(save_dir / "weights" / "best.pt")
    assert "metadata_path" not in metadata["outputs"]
    assert metadata["git"]["commit"] is None
