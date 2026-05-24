from __future__ import annotations

import json
from pathlib import Path

from shelf_detector.evaluation.evaluate import EvalConfig, build_eval_kwargs, build_evaluation_metadata, extract_metrics


class FakeScalar:
    def __init__(self, value: float):
        self.value = value

    def item(self) -> float:
        return self.value


class FakeBoxMetrics:
    mp = FakeScalar(0.71)
    mr = FakeScalar(0.62)
    map50 = FakeScalar(0.58)
    map = FakeScalar(0.33)


class FakeResults:
    box = FakeBoxMetrics()
    results_dict = {
        "metrics/precision(B)": FakeScalar(0.71),
        "metrics/recall(B)": FakeScalar(0.62),
        "metrics/mAP50(B)": FakeScalar(0.58),
        "metrics/mAP50-95(B)": FakeScalar(0.33),
    }


def test_build_eval_kwargs_matches_ultralytics_val_parameters():
    config = EvalConfig(
        data=Path("data/yolo/dataset.yaml"),
        model="best.pt",
        imgsz=320,
        batch=4,
        device="cpu",
        project=Path("runs/val-test"),
        name="smoke-val",
        split="val",
        workers=2,
        exist_ok=True,
        plots=False,
    )

    assert build_eval_kwargs(config) == {
        "data": "data/yolo/dataset.yaml",
        "imgsz": 320,
        "batch": 4,
        "device": "cpu",
        "project": "runs/val-test",
        "name": "smoke-val",
        "split": "val",
        "workers": 2,
        "exist_ok": True,
        "plots": False,
    }


def test_extract_metrics_returns_canonical_and_raw_values():
    assert extract_metrics(FakeResults()) == {
        "raw": {
            "metrics/precision(B)": 0.71,
            "metrics/recall(B)": 0.62,
            "metrics/mAP50(B)": 0.58,
            "metrics/mAP50-95(B)": 0.33,
        },
        "precision": 0.71,
        "recall": 0.62,
        "map50": 0.58,
        "map50_95": 0.33,
    }


def test_build_evaluation_metadata_records_split_metrics_and_output(tmp_path):
    data_path = tmp_path / "dataset.yaml"
    save_dir = tmp_path / "runs" / "val"
    data_path.write_text("val: images/val\n", encoding="utf-8")
    (tmp_path / "split.json").write_text(
        json.dumps({"train_ratio": 0.85, "seed": 42, "train_image_ids": [1, 2], "val_image_ids": [3], "source_counts": {}}),
        encoding="utf-8",
    )

    metadata = build_evaluation_metadata(
        config=EvalConfig(data=data_path, model="best.pt", project=tmp_path / "runs", name="val"),
        results=FakeResults(),
        save_dir=save_dir,
        repo_dir=tmp_path,
        eval_kwargs={"device": "cpu"},
    )

    assert metadata["config"]["data"] == str(data_path)
    assert metadata["eval_args"] == {"device": "cpu"}
    assert metadata["split"]["val_images"] == 1
    assert metadata["metrics"]["map50"] == 0.58
    assert metadata["outputs"]["save_dir"] == str(save_dir)
    assert metadata["git"]["commit"] is None
