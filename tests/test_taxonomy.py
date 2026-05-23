from __future__ import annotations

import json

import pytest

from team_15_detector.taxonomy import TaxonomyError, load_taxonomy


def test_load_taxonomy_builds_deterministic_yolo_mapping(tmp_path):
    taxonomy_path = tmp_path / "taxonomy.json"
    taxonomy_path.write_text(
        json.dumps(
            {
                "categories": [
                    {"id": 20, "name": "second"},
                    {"id": 10, "name": "first"},
                ]
            }
        ),
        encoding="utf-8",
    )

    taxonomy = load_taxonomy(taxonomy_path)

    assert taxonomy.category_id_to_class_idx == {10: 0, 20: 1}
    assert taxonomy.class_idx_to_category_id == {0: 10, 1: 20}
    assert taxonomy.yolo_names == {0: "first", 1: "second"}


def test_load_taxonomy_rejects_duplicate_category_ids(tmp_path):
    taxonomy_path = tmp_path / "taxonomy.json"
    taxonomy_path.write_text(
        json.dumps(
            {
                "categories": [
                    {"id": 1, "name": "one"},
                    {"id": 1, "name": "duplicate"},
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(TaxonomyError, match="duplicate taxonomy category id"):
        load_taxonomy(taxonomy_path)
