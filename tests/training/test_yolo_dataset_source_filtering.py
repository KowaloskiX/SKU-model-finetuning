from __future__ import annotations

import json

import pytest

from shelf_detector.training.yolo_dataset import SourceFilterConfig, validate_yolo_label_paths, write_yolo_dataset


def test_write_yolo_dataset_filters_to_included_source(tmp_path):
    annotations_path, images_dir, taxonomy_path = _write_fixture_dataset(tmp_path)
    output_dir = tmp_path / "yolo-dpr"

    summary = write_yolo_dataset(
        annotations_path=annotations_path,
        images_dir=images_dir,
        taxonomy_path=taxonomy_path,
        output_dir=output_dir,
        train_ratio=0.5,
        seed=1,
        source_filter=SourceFilterConfig(include_sources=("DPR",)),
    )

    split = json.loads((output_dir / "split.json").read_text(encoding="utf-8"))
    assert summary.train_images == 1
    assert summary.val_images == 1
    assert split["source_filter"] == {"include_sources": ["DPR"], "exclude_sources": []}
    assert split["source_counts_before_filter"] == {"DPR": 2, "SIDG": 2}
    assert split["source_counts"] == {"train": {"DPR": 1}, "val": {"DPR": 1}}
    assert sorted(split["train_image_ids"] + split["val_image_ids"]) == [1, 2]
    assert validate_yolo_label_paths(output_dir / "dataset.yaml").labels_missing == 0


def test_write_yolo_dataset_excludes_source(tmp_path):
    annotations_path, images_dir, taxonomy_path = _write_fixture_dataset(tmp_path)
    output_dir = tmp_path / "yolo-no-sidg"

    write_yolo_dataset(
        annotations_path=annotations_path,
        images_dir=images_dir,
        taxonomy_path=taxonomy_path,
        output_dir=output_dir,
        train_ratio=0.5,
        seed=1,
        source_filter=SourceFilterConfig(exclude_sources=("SIDG",)),
    )

    split = json.loads((output_dir / "split.json").read_text(encoding="utf-8"))
    assert split["source_counts"] == {"train": {"DPR": 1}, "val": {"DPR": 1}}


def test_source_filter_rejects_empty_result(tmp_path):
    annotations_path, images_dir, taxonomy_path = _write_fixture_dataset(tmp_path)

    with pytest.raises(ValueError, match="source filter removed all images"):
        write_yolo_dataset(
            annotations_path=annotations_path,
            images_dir=images_dir,
            taxonomy_path=taxonomy_path,
            output_dir=tmp_path / "empty",
            source_filter=SourceFilterConfig(include_sources=("missing",)),
        )


def test_source_filter_rejects_include_exclude_overlap():
    with pytest.raises(ValueError, match="both included and excluded"):
        SourceFilterConfig(include_sources=("DPR",), exclude_sources=("DPR",))


def _write_fixture_dataset(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for idx in range(1, 5):
        (images_dir / f"image-{idx}.jpg").write_bytes(b"image")

    annotations_path = tmp_path / "annotations.json"
    annotations_path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "image-1.jpg", "width": 100, "height": 100, "source_dataset": "DPR"},
                    {"id": 2, "file_name": "image-2.jpg", "width": 100, "height": 100, "source_dataset": "DPR"},
                    {"id": 3, "file_name": "image-3.jpg", "width": 100, "height": 100, "source_dataset": "SIDG"},
                    {"id": 4, "file_name": "image-4.jpg", "width": 100, "height": 100, "source_dataset": "SIDG"},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 10, "bbox": [0, 0, 10, 10]},
                    {"id": 2, "image_id": 2, "category_id": 10, "bbox": [0, 0, 10, 10]},
                    {"id": 3, "image_id": 3, "category_id": 20, "bbox": [0, 0, 10, 10]},
                    {"id": 4, "image_id": 4, "category_id": 20, "bbox": [0, 0, 10, 10]},
                ],
            }
        ),
        encoding="utf-8",
    )
    taxonomy_path = tmp_path / "taxonomy.json"
    taxonomy_path.write_text(
        json.dumps({"categories": [{"id": 10, "name": "cat-10"}, {"id": 20, "name": "cat-20"}]}),
        encoding="utf-8",
    )
    return annotations_path, images_dir, taxonomy_path
