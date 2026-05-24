from __future__ import annotations

import numpy as np
import pytest

from shelf_detector.inference.rollup import (
    DetectionWithTopK,
    build_class_idx_lookup,
    detection_from_topk_arrays,
    taxonomic_rollup,
    to_coco_records,
)


def _fixture_hierarchy() -> tuple[dict[str, dict], dict[int, int]]:
    """3-class fixture: 0 and 1 are sibling whiskey SKUs; 2 is a vodka."""
    hierarchy = {
        "1": {
            "super_category": "WHI",
            "parent_keys": {
                "L0_super": "WHI",
                "L1_brand": "BrandA",
                "L2_variant": "BrandA|VarX",
            },
        },
        "2": {
            "super_category": "WHI",
            "parent_keys": {
                "L0_super": "WHI",
                "L1_brand": "BrandA",
                "L2_variant": "BrandA|VarX",
            },
        },
        "3": {
            "super_category": "WOD",
            "parent_keys": {
                "L0_super": "WOD",
                "L1_brand": "BrandB",
                "L2_variant": "BrandB|VarY",
            },
        },
    }
    class_idx_to_category_id = {0: 1, 1: 2, 2: 3}
    return hierarchy, class_idx_to_category_id


def test_detection_with_topk_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        DetectionWithTopK(
            xyxy=np.zeros((2, 4)),
            scores=np.zeros(3),
            labels=np.zeros(2, dtype=np.int64),
            top_k_scores=np.zeros((2, 5)),
            top_k_labels=np.zeros((2, 5), dtype=np.int64),
        )


def test_detection_with_topk_rejects_topk_shape_mismatch():
    with pytest.raises(ValueError):
        DetectionWithTopK(
            xyxy=np.zeros((2, 4)),
            scores=np.zeros(2),
            labels=np.zeros(2, dtype=np.int64),
            top_k_scores=np.zeros((2, 5)),
            top_k_labels=np.zeros((2, 3), dtype=np.int64),
        )


def test_build_class_idx_lookup():
    hierarchy, mapping = _fixture_hierarchy()
    lookup = build_class_idx_lookup(hierarchy, mapping)
    assert lookup[0]["L2_variant"] == "BrandA|VarX"
    assert lookup[1]["L2_variant"] == "BrandA|VarX"
    assert lookup[2]["L0_super"] == "WOD"


def test_rollup_passes_through_high_confidence_detections():
    hierarchy, mapping = _fixture_hierarchy()
    det = DetectionWithTopK(
        xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
        scores=np.array([0.9], dtype=np.float32),
        labels=np.array([0], dtype=np.int64),
        top_k_scores=np.array([[0.9, 0.05, 0.0]], dtype=np.float32),
        top_k_labels=np.array([[0, 1, -1]], dtype=np.int64),
    )

    out = taxonomic_rollup(det, hierarchy, mapping, primary_threshold=0.5, rollup_threshold=0.6)

    assert len(out) == 1
    assert out.scores[0] == pytest.approx(0.9)
    assert out.labels[0] == 0


def test_rollup_promotes_siblings_when_sum_exceeds_threshold():
    """Detection with peak 0.35 (class 0) and runner-up 0.30 (class 1, same brand+variant).
    Combined: 0.65 > rollup_threshold=0.6 → keep, assign to class 0 (higher individual)."""
    hierarchy, mapping = _fixture_hierarchy()
    det = DetectionWithTopK(
        xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
        scores=np.array([0.35], dtype=np.float32),
        labels=np.array([0], dtype=np.int64),
        top_k_scores=np.array([[0.35, 0.30, 0.05]], dtype=np.float32),
        top_k_labels=np.array([[0, 1, 2]], dtype=np.int64),
    )

    out = taxonomic_rollup(det, hierarchy, mapping, primary_threshold=0.5, rollup_threshold=0.6)

    assert len(out) == 1
    assert out.scores[0] == pytest.approx(0.65, abs=1e-5)
    assert out.labels[0] == 0


def test_rollup_drops_low_confidence_without_sibling_mass():
    """Peak 0.30, runner-up 0.10 across-super (vodka), L0 sum WHI=0.3 WOD=0.10 → no group >0.6 → drop."""
    hierarchy, mapping = _fixture_hierarchy()
    det = DetectionWithTopK(
        xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
        scores=np.array([0.3], dtype=np.float32),
        labels=np.array([0], dtype=np.int64),
        top_k_scores=np.array([[0.3, 0.10, 0.05]], dtype=np.float32),
        top_k_labels=np.array([[0, 2, -1]], dtype=np.int64),
    )

    out = taxonomic_rollup(det, hierarchy, mapping, primary_threshold=0.5, rollup_threshold=0.6, drop_unresolved=True)

    assert len(out) == 0


def test_rollup_keeps_unresolved_when_drop_flag_false():
    hierarchy, mapping = _fixture_hierarchy()
    det = DetectionWithTopK(
        xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
        scores=np.array([0.3], dtype=np.float32),
        labels=np.array([0], dtype=np.int64),
        top_k_scores=np.array([[0.3, 0.10, 0.05]], dtype=np.float32),
        top_k_labels=np.array([[0, 2, -1]], dtype=np.int64),
    )

    out = taxonomic_rollup(det, hierarchy, mapping, primary_threshold=0.5, rollup_threshold=0.6, drop_unresolved=False)

    assert len(out) == 1
    # Score unchanged when not promoted
    assert out.scores[0] == pytest.approx(0.3)


def test_rollup_uses_coarser_levels_when_l2_insufficient():
    """L2_variant sum doesn't pass, but L0_super sum (WHI total) does."""
    hierarchy = {
        "1": {
            "super_category": "WHI",
            "parent_keys": {"L0_super": "WHI", "L1_brand": "BrandA", "L2_variant": "BrandA|VarX"},
        },
        "2": {
            "super_category": "WHI",
            "parent_keys": {"L0_super": "WHI", "L1_brand": "BrandB", "L2_variant": "BrandB|VarY"},
        },
        "3": {
            "super_category": "WOD",
            "parent_keys": {"L0_super": "WOD", "L1_brand": "BrandC", "L2_variant": "BrandC|VarZ"},
        },
    }
    mapping = {0: 1, 1: 2, 2: 3}
    det = DetectionWithTopK(
        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
        scores=np.array([0.35], dtype=np.float32),
        labels=np.array([0], dtype=np.int64),
        # 0 (WHI/A) and 1 (WHI/B) — share L0 but not L2 or L1
        top_k_scores=np.array([[0.35, 0.30, 0.05]], dtype=np.float32),
        top_k_labels=np.array([[0, 1, 2]], dtype=np.int64),
    )

    out = taxonomic_rollup(
        det,
        hierarchy,
        mapping,
        primary_threshold=0.5,
        rollup_threshold=0.6,
        levels=("L2_variant", "L1_brand", "L0_super"),
    )

    assert len(out) == 1
    assert out.scores[0] == pytest.approx(0.65, abs=1e-5)
    assert out.labels[0] == 0  # highest individual within the L0=WHI group


def test_detection_from_topk_arrays_helper():
    xyxy = np.array([[1, 2, 3, 4]], dtype=np.float32)
    top_scores = np.array([[0.8, 0.1]], dtype=np.float32)
    top_labels = np.array([[5, 7]], dtype=np.int64)
    det = detection_from_topk_arrays(xyxy, top_scores, top_labels)
    assert det.labels[0] == 5
    assert det.scores[0] == pytest.approx(0.8)


def test_to_coco_records_emits_xywh_format():
    hierarchy, mapping = _fixture_hierarchy()
    det = DetectionWithTopK(
        xyxy=np.array([[10, 20, 60, 100]], dtype=np.float32),
        scores=np.array([0.75], dtype=np.float32),
        labels=np.array([0], dtype=np.int64),
        top_k_scores=np.array([[0.75]], dtype=np.float32),
        top_k_labels=np.array([[0]], dtype=np.int64),
    )
    records = to_coco_records(det, image_id=42, class_idx_to_category_id=mapping)
    assert records == [
        {
            "image_id": 42,
            "category_id": 1,
            "bbox": [10.0, 20.0, 50.0, 80.0],
            "score": 0.75,
        }
    ]


def test_rollup_empty_input():
    hierarchy, mapping = _fixture_hierarchy()
    out = taxonomic_rollup(DetectionWithTopK.empty(k=3), hierarchy, mapping)
    assert len(out) == 0
