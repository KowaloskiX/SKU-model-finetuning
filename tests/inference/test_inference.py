from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from shelf_detector.inference.pipeline import (
    format_detection,
    iter_prediction_images,
    load_image_id_map,
    predict_image_fullframe,
    predict_image_sliced,
    yolo_box_to_coco_bbox,
)
from shelf_detector.inference.predict_entrypoint import _find_root_predict


def test_load_image_id_map_reads_coco_image_entries(tmp_path):
    annotations_path = tmp_path / "annotations.json"
    annotations_path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 10, "file_name": "a.jpg", "width": 100, "height": 100},
                    {"id": 20, "file_name": "b.png", "width": 100, "height": 100},
                ]
            }
        ),
        encoding="utf-8",
    )

    assert load_image_id_map(annotations_path) == {"a.jpg": 10, "b.png": 20}


def test_iter_prediction_images_uses_only_allowed_annotation_filenames(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"a")
    (tmp_path / "b.png").write_bytes(b"b")
    (tmp_path / "extra.jpg").write_bytes(b"x")

    image_paths = iter_prediction_images(
        tmp_path,
        {
            "a.jpg": 1,
            "b.png": 2,
            "missing.jpg": 3,
            "notes.txt": 4,
        },
    )

    assert [path.name for path in image_paths] == ["a.jpg", "b.png"]


def test_yolo_box_to_coco_bbox_and_score_rounding_are_stable():
    assert yolo_box_to_coco_bbox(10.123, 20.987, 31.0, 45.777) == [10.12, 20.99, 20.88, 24.79]


def test_format_detection_maps_class_idx_to_category_and_skips_unknown_classes():
    detection = format_detection(
        image_id=12,
        class_idx=3,
        xyxy=[1.0, 2.0, 6.0, 12.0],
        score=0.987654,
        class_idx_to_category_id={3: 55},
    )

    assert detection == {
        "image_id": 12,
        "category_id": 55,
        "bbox": [1.0, 2.0, 5.0, 10.0],
        "score": 0.9877,
    }

    assert (
        format_detection(
            image_id=1,
            class_idx=999,
            xyxy=[1.0, 1.0, 2.0, 2.0],
            score=0.5,
            class_idx_to_category_id={1: 10},
        )
        is None
    )


class RecordingModel:
    def __init__(self):
        self.calls = []

    def __call__(self, source, **kwargs):
        self.calls.append((source, kwargs))
        return []


def test_predict_image_fullframe_passes_device_to_yolo():
    model = RecordingModel()

    assert (
        predict_image_fullframe(
            model=model,
            image_path="image.jpg",
            image_id=1,
            confidence=0.15,
            class_idx_to_category_id={0: 1},
            device=0,
        )
        == []
    )

    assert model.calls[0][1]["device"] == 0
    assert model.calls[0][1]["conf"] == 0.15


def test_predict_image_sliced_passes_device_to_yolo(tmp_path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (32, 32)).save(image_path)
    model = RecordingModel()

    assert (
        predict_image_sliced(
            model=model,
            image_path=image_path,
            image_id=1,
            confidence=0.2,
            class_idx_to_category_id={0: 1},
            tile_size=1024,
            tile_overlap=0.2,
            slice_iou_threshold=0.5,
            device="mps",
        )
        == []
    )

    assert model.calls[0][1]["device"] == "mps"
    assert model.calls[0][1]["conf"] == 0.2


def test_predict_entrypoint_finds_root_predict():
    assert _find_root_predict(Path.cwd()).name == "predict.py"
