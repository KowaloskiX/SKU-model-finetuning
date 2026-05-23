import json
from pathlib import Path

import numpy as np
from PIL import Image

from team_15_detector.ocr_rerank import ClassSignature, RerankConfig
from team_15_detector.ocr_rerank_cli import (
    detection_to_coco_records,
    run_rerank_pipeline,
    topk_regions_to_detection,
)


class _FakeTaxonomy:
    """Minimal taxonomy stand-in: yolo_names + class_idx_to_category_id."""

    def __init__(self, names: dict[int, str], class_to_category: dict[int, int]) -> None:
        self.yolo_names = names
        self.class_idx_to_category_id = class_to_category


class _FakeOCREngine:
    """Returns predetermined text per image (keyed by image hash). For tests only."""

    def __init__(self, text_by_image_signature: dict[int, str]) -> None:
        self._text_by_image_signature = text_by_image_signature

    def read(self, image_np: np.ndarray) -> str:
        # Use the sum of pixels as a simple deterministic key
        key = int(image_np.sum()) % 1000
        return self._text_by_image_signature.get(key, "")


def test_topk_regions_to_detection_packs_arrays_correctly():
    regions = [
        {
            "image_id": 1,
            "xyxy": [10.0, 20.0, 110.0, 120.0],
            "top_k": [
                {"class_idx": 5, "score": 0.8},
                {"class_idx": 7, "score": 0.4},
            ],
        },
        {
            "image_id": 1,
            "xyxy": [200.0, 200.0, 300.0, 300.0],
            "top_k": [{"class_idx": 3, "score": 0.95}],
        },
    ]
    det = topk_regions_to_detection(regions, k=4)
    assert det.xyxy.shape == (2, 4)
    assert det.top_k_labels.shape == (2, 4)
    assert det.top_k_labels[0, 0] == 5
    assert det.top_k_labels[0, 1] == 7
    assert det.top_k_labels[0, 2] == -1  # padding
    assert det.labels[0] == 5
    assert abs(det.scores[1] - 0.95) < 1e-6


def test_topk_regions_to_detection_handles_empty():
    det = topk_regions_to_detection([], k=10)
    assert len(det) == 0


def test_detection_to_coco_records_converts_xyxy_to_xywh():
    regions = [
        {
            "image_id": 42,
            "xyxy": [10.0, 20.0, 110.0, 220.0],
            "top_k": [{"class_idx": 0, "score": 0.7}],
        }
    ]
    det = topk_regions_to_detection(regions, k=3)
    records = detection_to_coco_records(det, image_id=42, class_idx_to_category_id={0: 99})
    assert len(records) == 1
    rec = records[0]
    assert rec["image_id"] == 42
    assert rec["category_id"] == 99
    assert rec["bbox"] == [10.0, 20.0, 100.0, 200.0]
    assert rec["score"] == 0.7


def test_detection_to_coco_records_drops_unknown_classes():
    regions = [
        {"image_id": 1, "xyxy": [0, 0, 10, 10], "top_k": [{"class_idx": 0, "score": 0.5}]},
        {"image_id": 1, "xyxy": [20, 20, 30, 30], "top_k": [{"class_idx": 99, "score": 0.5}]},
    ]
    det = topk_regions_to_detection(regions, k=3)
    records = detection_to_coco_records(det, image_id=1, class_idx_to_category_id={0: 100})
    assert len(records) == 1
    assert records[0]["category_id"] == 100


def test_run_rerank_pipeline_writes_one_prediction_per_region(tmp_path: Path):
    img_path = tmp_path / "img1.jpg"
    Image.new("RGB", (400, 400), color=(7, 7, 7)).save(img_path, "JPEG")

    topk_data = {
        "info": {"k": 5},
        "images": [{"image_id": 1, "file_name": "img1.jpg"}],
        "regions": [
            {
                "image_id": 1,
                "xyxy": [10.0, 10.0, 110.0, 110.0],
                "top_k": [
                    {"class_idx": 0, "score": 0.95},
                    {"class_idx": 1, "score": 0.10},
                ],
            }
        ],
    }
    taxonomy = _FakeTaxonomy(
        names={0: "Abel_12Yo", 1: "Glen_12Yo"},
        class_to_category={0: 100, 1: 200},
    )
    lexicon = {
        0: ClassSignature(0, "Abel_12Yo", ("abel",), ("12yo",), ("abel", "12yo")),
        1: ClassSignature(1, "Glen_12Yo", ("glen",), ("12yo",), ("glen", "12yo")),
    }

    predictions = run_rerank_pipeline(
        topk_data=topk_data,
        images_dir=tmp_path,
        engine=_FakeOCREngine({}),  # OCR returns nothing → top-1 kept
        lexicon=lexicon,
        config=RerankConfig(),
        taxonomy=taxonomy,
        k=5,
    )
    assert len(predictions) == 1
    assert predictions[0]["category_id"] == 100  # class 0 wins (top-1 preserved)


def test_run_rerank_pipeline_handles_missing_image_gracefully(tmp_path: Path):
    topk_data = {
        "info": {"k": 3},
        "images": [{"image_id": 1, "file_name": "missing.jpg"}],
        "regions": [
            {
                "image_id": 1,
                "xyxy": [0.0, 0.0, 100.0, 100.0],
                "top_k": [{"class_idx": 0, "score": 0.9}],
            }
        ],
    }
    taxonomy = _FakeTaxonomy(names={0: "x"}, class_to_category={0: 1})
    predictions = run_rerank_pipeline(
        topk_data=topk_data,
        images_dir=tmp_path,
        engine=_FakeOCREngine({}),
        lexicon={},
        config=RerankConfig(),
        taxonomy=taxonomy,
        k=3,
    )
    assert predictions == []


def test_run_rerank_pipeline_respects_max_detections_per_image(tmp_path: Path):
    img_path = tmp_path / "img.jpg"
    Image.new("RGB", (200, 200), color=(0, 0, 0)).save(img_path, "JPEG")
    topk_data = {
        "info": {"k": 1},
        "images": [{"image_id": 1, "file_name": "img.jpg"}],
        "regions": [
            {"image_id": 1, "xyxy": [i, i, i + 20, i + 20], "top_k": [{"class_idx": 0, "score": 0.9 - i * 0.01}]}
            for i in range(5)
        ],
    }
    taxonomy = _FakeTaxonomy(names={0: "x"}, class_to_category={0: 1})
    predictions = run_rerank_pipeline(
        topk_data=topk_data,
        images_dir=tmp_path,
        engine=_FakeOCREngine({}),
        lexicon={},
        config=RerankConfig(),
        taxonomy=taxonomy,
        k=1,
        max_detections_per_image=3,
    )
    assert len(predictions) == 3
    # Should keep highest-scored
    scores = [p["score"] for p in predictions]
    assert scores == sorted(scores, reverse=True)


def test_topk_round_trip_through_json_format(tmp_path: Path):
    """Sanity check: the JSON format emitted by predict --save-topk loads cleanly."""
    sample = {
        "info": {"model": "best.pt", "confidence": 0.05, "slicing": False, "k": 10, "iou_threshold": 0.85},
        "images": [{"image_id": 1, "file_name": "a.jpg"}],
        "regions": [
            {
                "image_id": 1,
                "xyxy": [0.0, 0.0, 100.0, 100.0],
                "top_k": [{"class_idx": 0, "score": 0.5}, {"class_idx": 1, "score": 0.3}],
            }
        ],
    }
    p = tmp_path / "topk.json"
    p.write_text(json.dumps(sample), encoding="utf-8")
    loaded = json.loads(p.read_text(encoding="utf-8"))
    det = topk_regions_to_detection(loaded["regions"], k=loaded["info"]["k"])
    assert det.top_k_labels[0, 0] == 0
    assert det.top_k_labels[0, 1] == 1
