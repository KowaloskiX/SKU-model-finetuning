from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from shelf_detector.taxonomy import load_taxonomy


class SubmissionError(ValueError):
    """Raised when predictions are not valid COCO detections."""


def load_allowed_image_ids(annotations_path: Path) -> set[int]:
    data = json.loads(annotations_path.read_text(encoding="utf-8"))
    images = data.get("images")
    if not isinstance(images, list):
        raise SubmissionError(f"annotations file has no 'images' list: {annotations_path}")
    return {int(image["id"]) for image in images}


def load_allowed_category_ids(taxonomy_path: Path) -> set[int]:
    taxonomy = load_taxonomy(taxonomy_path)
    return taxonomy.category_ids


def validate_prediction(
    prediction: dict[str, Any], *, allowed_image_ids: set[int] | None, allowed_category_ids: set[int], index: int
) -> None:
    required_keys = {"image_id", "category_id", "bbox", "score"}
    if not required_keys.issubset(prediction):
        missing = sorted(required_keys - set(prediction))
        raise SubmissionError(f"prediction[{index}] missing required keys: {missing}")

    image_id = int(prediction["image_id"])
    category_id = int(prediction["category_id"])
    if allowed_image_ids is not None and image_id not in allowed_image_ids:
        raise SubmissionError(f"prediction[{index}] has unknown image_id: {image_id}")
    if category_id not in allowed_category_ids:
        raise SubmissionError(f"prediction[{index}] has unknown category_id: {category_id}")

    bbox = prediction["bbox"]
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise SubmissionError(f"prediction[{index}] has invalid bbox, expected [x, y, width, height]")

    x, y, width, height = (_to_finite_float(value, field=f"prediction[{index}].bbox") for value in bbox)
    if width <= 0 or height <= 0:
        raise SubmissionError(f"prediction[{index}] has non-positive bbox size: width={width}, height={height}")

    score = _to_finite_float(prediction["score"], field=f"prediction[{index}].score")
    if not (0 < score <= 1):
        raise SubmissionError(f"prediction[{index}] has score outside (0, 1]: {score}")

    _ = x, y


def validate_predictions(
    predictions: list[dict[str, Any]],
    *,
    annotations_path: Path | None,
    taxonomy_path: Path,
    validate_image_ids: bool = True,
) -> None:
    if not isinstance(predictions, list):
        raise SubmissionError("predictions must be a JSON array")

    allowed_image_ids = (
        load_allowed_image_ids(annotations_path) if validate_image_ids and annotations_path is not None else None
    )
    allowed_category_ids = load_allowed_category_ids(taxonomy_path)
    for index, prediction in enumerate(predictions):
        if not isinstance(prediction, dict):
            raise SubmissionError(f"prediction[{index}] must be an object")
        validate_prediction(
            prediction,
            allowed_image_ids=allowed_image_ids,
            allowed_category_ids=allowed_category_ids,
            index=index,
        )


def write_predictions(
    predictions: list[dict[str, Any]],
    output_path: Path,
    *,
    annotations_path: Path | None,
    taxonomy_path: Path,
    validate_image_ids: bool = True,
) -> None:
    validate_predictions(
        predictions,
        annotations_path=annotations_path,
        taxonomy_path=taxonomy_path,
        validate_image_ids=validate_image_ids,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(predictions, indent=2) + "\n", encoding="utf-8")


def _to_finite_float(value: Any, *, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SubmissionError(f"{field} must be numeric, got {value!r}") from exc
    if not math.isfinite(number):
        raise SubmissionError(f"{field} must be finite, got {number!r}")
    return number
