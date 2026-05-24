from __future__ import annotations

import pytest

from shelf_detector.training.yolo_dataset import coco_bbox_to_yolo, split_images_by_source


def test_coco_bbox_to_yolo_converts_top_left_bbox_to_normalized_center_bbox():
    assert coco_bbox_to_yolo([10, 20, 30, 40], image_width=100, image_height=200) == pytest.approx((0.25, 0.2, 0.3, 0.2))


def test_coco_bbox_to_yolo_clips_boxes_to_image_bounds():
    assert coco_bbox_to_yolo([-10, 10, 30, 20], image_width=100, image_height=100) == pytest.approx((0.1, 0.2, 0.2, 0.2))


def test_split_images_by_source_is_deterministic_and_keeps_each_source_in_val():
    images = [
        {"id": idx, "file_name": f"image-{idx}.jpg", "source_dataset": source}
        for idx, source in enumerate(["real", "real", "real", "synthetic", "synthetic", "synthetic"], start=1)
    ]

    train_a, val_a = split_images_by_source(images, train_ratio=0.67, seed=42)
    train_b, val_b = split_images_by_source(images, train_ratio=0.67, seed=42)

    assert train_a == train_b
    assert val_a == val_b
    assert {image["source_dataset"] for image in val_a} == {"real", "synthetic"}
    assert len(train_a) == 4
    assert len(val_a) == 2
