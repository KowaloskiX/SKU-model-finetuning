from __future__ import annotations

import json

import pytest

from shelf_detector.inference.submission import SubmissionError, validate_predictions, write_predictions


def _write_annotations(path, image_ids: list[int]) -> None:
    path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": image_id, "file_name": f"{image_id}.jpg", "width": 100, "height": 100} for image_id in image_ids
                ]
            }
        ),
        encoding="utf-8",
    )


def _write_taxonomy(path, category_ids: list[int]) -> None:
    path.write_text(
        json.dumps({"categories": [{"id": category_id, "name": f"cat-{category_id}"} for category_id in category_ids]}),
        encoding="utf-8",
    )


def test_validate_predictions_accepts_valid_prediction(tmp_path):
    annotations_path = tmp_path / "annotations.json"
    taxonomy_path = tmp_path / "taxonomy.json"
    _write_annotations(annotations_path, [1])
    _write_taxonomy(taxonomy_path, [5])

    validate_predictions(
        [
            {
                "image_id": 1,
                "category_id": 5,
                "bbox": [10, 20, 30, 40],
                "score": 0.9,
            }
        ],
        annotations_path=annotations_path,
        taxonomy_path=taxonomy_path,
    )


@pytest.mark.parametrize(
    "prediction,error_fragment",
    [
        ({"category_id": 5, "bbox": [1, 2, 3, 4], "score": 0.5}, "missing required keys"),
        ({"image_id": 2, "category_id": 5, "bbox": [1, 2, 3, 4], "score": 0.5}, "unknown image_id"),
        ({"image_id": 1, "category_id": 9, "bbox": [1, 2, 3, 4], "score": 0.5}, "unknown category_id"),
        ({"image_id": 1, "category_id": 5, "bbox": [1, 2, 3], "score": 0.5}, "invalid bbox"),
        ({"image_id": 1, "category_id": 5, "bbox": [1, 2, 0, 4], "score": 0.5}, "non-positive bbox size"),
        ({"image_id": 1, "category_id": 5, "bbox": [1, 2, 3, 4], "score": 0}, "score outside"),
    ],
)
def test_validate_predictions_rejects_invalid_predictions(tmp_path, prediction, error_fragment):
    annotations_path = tmp_path / "annotations.json"
    taxonomy_path = tmp_path / "taxonomy.json"
    _write_annotations(annotations_path, [1])
    _write_taxonomy(taxonomy_path, [5])

    with pytest.raises(SubmissionError, match=error_fragment):
        validate_predictions([prediction], annotations_path=annotations_path, taxonomy_path=taxonomy_path)


def test_write_predictions_validates_and_writes_json_array(tmp_path):
    annotations_path = tmp_path / "annotations.json"
    taxonomy_path = tmp_path / "taxonomy.json"
    output_path = tmp_path / "predictions.json"
    _write_annotations(annotations_path, [10])
    _write_taxonomy(taxonomy_path, [42])

    write_predictions(
        [{"image_id": 10, "category_id": 42, "bbox": [0, 0, 1, 1], "score": 1.0}],
        output_path,
        annotations_path=annotations_path,
        taxonomy_path=taxonomy_path,
    )

    written = json.loads(output_path.read_text(encoding="utf-8"))
    assert isinstance(written, list)
    assert written[0]["image_id"] == 10
