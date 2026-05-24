from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class CocoError(ValueError):
    """Raised when COCO data is missing required structure."""


CocoData = dict[str, Any]


def load_coco(path: Path | str, *, require_annotations: bool = False) -> CocoData:
    coco_path = Path(path)
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    validate_coco(data, require_annotations=require_annotations)
    return data


def validate_coco(data: CocoData, *, require_annotations: bool = False) -> None:
    images = data.get("images")
    if not isinstance(images, list) or not images:
        raise CocoError("COCO file must contain a non-empty 'images' list")

    if require_annotations:
        annotations = data.get("annotations")
        if not isinstance(annotations, list) or not annotations:
            raise CocoError("COCO training file must contain a non-empty 'annotations' list")

    seen_image_ids: set[int] = set()
    seen_file_names: set[str] = set()
    for image in images:
        try:
            image_id = int(image["id"])
            file_name = str(image["file_name"])
            width = int(image["width"])
            height = int(image["height"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CocoError(f"invalid COCO image entry: {image!r}") from exc

        if image_id in seen_image_ids:
            raise CocoError(f"duplicate image id: {image_id}")
        if file_name in seen_file_names:
            raise CocoError(f"duplicate image file_name: {file_name}")
        if width <= 0 or height <= 0:
            raise CocoError(f"image {image_id} has non-positive size")

        seen_image_ids.add(image_id)
        seen_file_names.add(file_name)

    if require_annotations:
        image_ids = seen_image_ids
        for annotation in data["annotations"]:
            try:
                image_id = int(annotation["image_id"])
                category_id = int(annotation["category_id"])
                bbox = annotation["bbox"]
            except (KeyError, TypeError, ValueError) as exc:
                raise CocoError(f"invalid COCO annotation entry: {annotation!r}") from exc

            if image_id not in image_ids:
                raise CocoError(f"annotation references unknown image_id: {image_id}")
            if category_id <= 0:
                raise CocoError(f"annotation has invalid category_id: {category_id}")
            if not isinstance(bbox, list | tuple) or len(bbox) != 4:
                raise CocoError(f"annotation has invalid bbox: {bbox!r}")
