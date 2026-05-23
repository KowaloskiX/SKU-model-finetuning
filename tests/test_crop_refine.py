"""Tests for crop-and-reclassify post-processing."""

from __future__ import annotations

from typing import Any

import pytest
from PIL import Image

from team_15_detector.crop_refine import _expand_and_clip, refine_detections_by_crops


# --- Mock model plumbing -----------------------------------------------------


class _MockBoxes:
    def __init__(self, cls_list: list[int], conf_list: list[float]) -> None:
        self.cls = _MockTensor([float(c) for c in cls_list])
        self.conf = _MockTensor(conf_list)
        self._n = len(cls_list)

    def __len__(self) -> int:
        return self._n


class _MockTensor:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def __getitem__(self, idx: int) -> "_MockScalar":
        return _MockScalar(self._values[idx])

    def argmax(self) -> "_MockScalar":
        if not self._values:
            return _MockScalar(0)
        max_idx = max(range(len(self._values)), key=lambda i: self._values[i])
        return _MockScalar(max_idx)


class _MockScalar:
    def __init__(self, v: float) -> None:
        self._v = v

    def item(self) -> float:
        return self._v


class _MockResult:
    def __init__(self, boxes: _MockBoxes | None) -> None:
        self.boxes = boxes


class _MockModel:
    """Stand-in for an ultralytics YOLO model. Returns canned per-crop results."""

    def __init__(self, results_per_call: list[list[_MockResult]]) -> None:
        # results_per_call[i] is the list of results returned by the i-th call
        self._results_per_call = results_per_call
        self.calls: list[dict[str, Any]] = []

    def __call__(self, images: Any, **kwargs: Any) -> list[_MockResult]:
        self.calls.append({"images": images, **kwargs})
        idx = len(self.calls) - 1
        if idx >= len(self._results_per_call):
            raise AssertionError(
                f"Mock model called more times ({idx + 1}) than expected")
        return self._results_per_call[idx]


def _det(bbox: list[float], score: float, class_idx: int, category_id: int, image_id: int = 1) -> dict[str, Any]:
    return {
        "bbox": list(bbox),
        "score": score,
        "class_idx": class_idx,
        "category_id": category_id,
        "image_id": image_id,
    }


# --- Tests -------------------------------------------------------------------


def test_expand_and_clip_basic() -> None:
    # 100x100 box centered, expand 10% on each side
    out = _expand_and_clip(
        100, 100, 200, 200, image_w=1000, image_h=1000, pad_frac=0.1)
    assert out == (90, 90, 210, 210)


def test_expand_and_clip_clips_to_image_bounds() -> None:
    # Box at the edge: expansion shouldn't go negative or past image
    out = _expand_and_clip(0, 0, 50, 50, image_w=100,
                           image_h=100, pad_frac=0.5)
    assert out[0] >= 0 and out[1] >= 0
    assert out[2] <= 100 and out[3] <= 100


def test_expand_and_clip_degenerate_box() -> None:
    # Zero-size box: helper should fall back to the original clipped coords
    # rather than producing an inverted box.
    out = _expand_and_clip(50, 50, 50, 50, image_w=100,
                           image_h=100, pad_frac=0.1)
    # Should not produce a negative-size region
    assert out[2] >= out[0] and out[3] >= out[1]


def test_empty_detections_returns_empty() -> None:
    img = Image.new("RGB", (200, 200))
    out = refine_detections_by_crops(
        model=_MockModel([]),
        image=img,
        detections=[],
        class_idx_to_category_id={0: 100},
        device="cpu",
    )
    assert out == []


def test_only_below_conf_skips_high_confidence_detections() -> None:
    """High-confidence detections should NOT be sent to the refinement model."""
    img = Image.new("RGB", (500, 500))
    high_conf = _det([10, 10, 60, 60], score=0.9, class_idx=1, category_id=101)

    # Mock should never be called because the only detection is above the
    # only_below_conf threshold of 0.5.
    model = _MockModel(results_per_call=[])

    out = refine_detections_by_crops(
        model=model,
        image=img,
        detections=[high_conf],
        class_idx_to_category_id={1: 101, 2: 102},
        device="cpu",
        only_below_conf=0.5,
    )

    assert len(model.calls) == 0
    assert out == [high_conf]


def test_overrides_class_when_refined_is_more_confident() -> None:
    img = Image.new("RGB", (500, 500))
    low_conf = _det([10, 10, 60, 60], score=0.3, class_idx=1, category_id=101)

    # Mock returns a different class with much higher confidence
    refined_result = _MockResult(_MockBoxes(cls_list=[2], conf_list=[0.85]))
    model = _MockModel(results_per_call=[[refined_result]])

    out = refine_detections_by_crops(
        model=model,
        image=img,
        detections=[low_conf],
        class_idx_to_category_id={1: 101, 2: 202},
        device="cpu",
        only_below_conf=0.5,
        min_override_margin=0.10,
    )

    assert len(out) == 1
    assert out[0]["class_idx"] == 2
    assert out[0]["category_id"] == 202
    assert out[0]["score"] == pytest.approx(0.85)
    # Bounding box must be preserved
    assert out[0]["bbox"] == low_conf["bbox"]


def test_keeps_original_when_margin_not_met() -> None:
    img = Image.new("RGB", (500, 500))
    low_conf = _det([10, 10, 60, 60], score=0.3, class_idx=1, category_id=101)

    # Refined gives higher conf but only by 0.05 (below 0.10 margin)
    refined_result = _MockResult(_MockBoxes(cls_list=[2], conf_list=[0.35]))
    model = _MockModel(results_per_call=[[refined_result]])

    out = refine_detections_by_crops(
        model=model,
        image=img,
        detections=[low_conf],
        class_idx_to_category_id={1: 101, 2: 202},
        device="cpu",
        only_below_conf=0.5,
        min_override_margin=0.10,
    )

    # Margin not met -> keep original
    assert out == [low_conf]


def test_keeps_original_when_refined_finds_nothing() -> None:
    img = Image.new("RGB", (500, 500))
    low_conf = _det([10, 10, 60, 60], score=0.3, class_idx=1, category_id=101)

    # Empty boxes from the refinement run
    empty_result = _MockResult(boxes=None)
    model = _MockModel(results_per_call=[[empty_result]])

    out = refine_detections_by_crops(
        model=model,
        image=img,
        detections=[low_conf],
        class_idx_to_category_id={1: 101, 2: 202},
        device="cpu",
        only_below_conf=0.5,
    )

    assert out == [low_conf]


def test_keeps_original_when_refined_class_not_in_taxonomy() -> None:
    img = Image.new("RGB", (500, 500))
    low_conf = _det([10, 10, 60, 60], score=0.3, class_idx=1, category_id=101)

    # Refined predicts class_idx=99 which is NOT in the taxonomy mapping
    refined_result = _MockResult(_MockBoxes(cls_list=[99], conf_list=[0.95]))
    model = _MockModel(results_per_call=[[refined_result]])

    out = refine_detections_by_crops(
        model=model,
        image=img,
        detections=[low_conf],
        class_idx_to_category_id={1: 101, 2: 202},  # 99 missing
        device="cpu",
        only_below_conf=0.5,
    )

    # Unknown taxonomy class -> keep original
    assert out == [low_conf]


def test_batched_inference_is_used() -> None:
    """All detections should be sent in a single batched call when batch_size is large."""
    img = Image.new("RGB", (500, 500))
    dets = [
        _det([10, 10, 60, 60], score=0.3, class_idx=1, category_id=101),
        _det([100, 100, 160, 160], score=0.2, class_idx=1, category_id=101),
        _det([200, 200, 260, 260], score=0.4, class_idx=1, category_id=101),
    ]

    # Three crops in one call
    refined_results = [
        _MockResult(_MockBoxes(cls_list=[1], conf_list=[0.5])),
        _MockResult(_MockBoxes(cls_list=[1], conf_list=[0.5])),
        _MockResult(_MockBoxes(cls_list=[1], conf_list=[0.5])),
    ]
    model = _MockModel(results_per_call=[refined_results])

    refine_detections_by_crops(
        model=model,
        image=img,
        detections=dets,
        class_idx_to_category_id={1: 101},
        device="cpu",
        only_below_conf=0.5,
        batch_size=32,
    )

    # Single batched model call — not three sequential ones
    assert len(model.calls) == 1
    call_images = model.calls[0]["images"]
    assert isinstance(call_images, list)
    assert len(call_images) == 3


def test_refine_only_below_conf_none_refines_everything() -> None:
    img = Image.new("RGB", (500, 500))
    high_conf = _det([10, 10, 60, 60], score=0.95,
                     class_idx=1, category_id=101)

    # When only_below_conf=None, even the very-high-conf detection should be refined.
    refined_result = _MockResult(_MockBoxes(cls_list=[1], conf_list=[0.5]))
    model = _MockModel(results_per_call=[[refined_result]])

    refine_detections_by_crops(
        model=model,
        image=img,
        detections=[high_conf],
        class_idx_to_category_id={1: 101},
        device="cpu",
        only_below_conf=None,
    )

    # Mock model was called once
    assert len(model.calls) == 1
