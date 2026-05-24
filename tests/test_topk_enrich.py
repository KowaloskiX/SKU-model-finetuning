"""Tests for crop-based top-K enrichment of single-class predictions."""

from __future__ import annotations

from typing import Any

from PIL import Image

from team_15_detector.topk_enrich import (
    _expand_and_clip,
    enrich_detections_with_topk,
    extract_topk_from_yolo_result,
)

# --- Mock Ultralytics plumbing -----------------------------------------------


class _MockArray:
    """Stand-in for the (cpu().numpy().astype(...).tolist()) chain used in the code."""

    def __init__(self, values: list[float]) -> None:
        self._values = list(values)

    def cpu(self) -> "_MockArray":
        return self

    def numpy(self) -> "_MockArray":
        return self

    def astype(self, dtype: Any) -> "_MockArray":
        if dtype is int:
            return _MockArray([int(v) for v in self._values])
        return _MockArray([float(v) for v in self._values])

    def tolist(self) -> list[float]:
        return list(self._values)


class _MockBoxes:
    def __init__(self, cls_list: list[int], conf_list: list[float]) -> None:
        self.cls = _MockArray([float(c) for c in cls_list])
        self.conf = _MockArray(conf_list)
        self._n = len(cls_list)

    def __len__(self) -> int:
        return self._n


class _MockResult:
    def __init__(self, boxes: _MockBoxes | None) -> None:
        self.boxes = boxes


class _MockModel:
    """Returns canned per-crop results. Records every call for assertion."""

    def __init__(self, results_per_call: list[list[_MockResult]]) -> None:
        self._results_per_call = results_per_call
        self.calls: list[dict[str, Any]] = []

    def __call__(self, images: Any, **kwargs: Any) -> list[_MockResult]:
        self.calls.append({"n_images": len(images), **kwargs})
        idx = len(self.calls) - 1
        if idx >= len(self._results_per_call):
            raise AssertionError(f"mock model called {idx + 1} times, expected {len(self._results_per_call)}")
        return self._results_per_call[idx]


def _det(bbox: list[float], score: float, class_idx: int, category_id: int, image_id: int = 1) -> dict[str, Any]:
    return {
        "bbox": list(bbox),
        "score": score,
        "class_idx": class_idx,
        "category_id": category_id,
        "image_id": image_id,
    }


# --- extract_topk_from_yolo_result ------------------------------------------


def test_extract_topk_returns_empty_when_no_boxes():
    assert extract_topk_from_yolo_result(_MockResult(None), k=5) == []
    assert extract_topk_from_yolo_result(_MockResult(_MockBoxes([], [])), k=5) == []


def test_extract_topk_returns_empty_when_k_zero():
    boxes = _MockBoxes([1, 2, 3], [0.9, 0.5, 0.1])
    assert extract_topk_from_yolo_result(_MockResult(boxes), k=0) == []


def test_extract_topk_sorts_by_confidence_descending():
    boxes = _MockBoxes([7, 3, 5], [0.20, 0.90, 0.50])
    result = extract_topk_from_yolo_result(_MockResult(boxes), k=3)
    assert [cls for cls, _ in result] == [3, 5, 7]
    assert [round(score, 2) for _, score in result] == [0.90, 0.50, 0.20]


def test_extract_topk_dedupes_by_class_keeping_highest_score():
    # Class 5 appears twice; the higher-scoring instance must survive.
    boxes = _MockBoxes([5, 7, 5], [0.30, 0.20, 0.80])
    result = extract_topk_from_yolo_result(_MockResult(boxes), k=3)
    assert result[0] == (5, 0.80)
    assert (5, 0.30) not in result
    assert len(result) == 2


def test_extract_topk_truncates_to_k():
    boxes = _MockBoxes([1, 2, 3, 4, 5], [0.5, 0.4, 0.3, 0.2, 0.1])
    result = extract_topk_from_yolo_result(_MockResult(boxes), k=2)
    assert len(result) == 2
    assert result == [(1, 0.5), (2, 0.4)]


# --- enrich_detections_with_topk --------------------------------------------


def _blank_image(w: int = 400, h: int = 400) -> Image.Image:
    return Image.new("RGB", (w, h), color=(128, 128, 128))


def test_enrich_returns_empty_input_unchanged():
    model = _MockModel([])
    out = enrich_detections_with_topk(
        model,
        _blank_image(),
        [],
        class_idx_to_category_id={0: 10},
        device="cpu",
    )
    assert out == []
    assert model.calls == []


def test_enrich_attaches_topk_to_each_detection():
    detections = [
        _det([10, 10, 110, 110], score=0.7, class_idx=0, category_id=10),
        _det([200, 200, 300, 300], score=0.5, class_idx=1, category_id=20),
    ]
    model = _MockModel(
        [
            [
                _MockResult(_MockBoxes([0, 1, 2], [0.85, 0.20, 0.10])),
                _MockResult(_MockBoxes([1, 0], [0.60, 0.30])),
            ]
        ]
    )
    out = enrich_detections_with_topk(
        model,
        _blank_image(),
        detections,
        class_idx_to_category_id={0: 10, 1: 20, 2: 30},
        device="cpu",
        k=3,
        batch_size=8,
        anchor_original=False,
    )
    assert out[0]["top_k"] == [(0, 0.85), (1, 0.20), (2, 0.10)]
    assert out[1]["top_k"] == [(1, 0.60), (0, 0.30)]
    # Original fields preserved.
    assert out[0]["class_idx"] == 0
    assert out[0]["score"] == 0.7
    assert out[0]["image_id"] == 1


def test_enrich_anchor_original_forces_top1_to_original_class():
    # Original detection: class=0, score=0.7
    # Crop classification: prefers class=1 over class=0
    # With anchor_original=True (default), top-1 must stay (0, 0.7).
    detections = [_det([10, 10, 110, 110], score=0.7, class_idx=0, category_id=10)]
    model = _MockModel([[_MockResult(_MockBoxes([1, 2, 0], [0.85, 0.50, 0.10]))]])
    out = enrich_detections_with_topk(
        model,
        _blank_image(),
        detections,
        class_idx_to_category_id={0: 10, 1: 20, 2: 30},
        device="cpu",
        k=3,
    )
    assert out[0]["top_k"][0] == (0, 0.7)  # anchored
    # Crop alternatives present in positions 1..K (original removed from dups).
    assert (1, 0.85) in out[0]["top_k"]
    assert (2, 0.50) in out[0]["top_k"]
    # Length still capped at k.
    assert len(out[0]["top_k"]) <= 3


def test_enrich_filters_classes_not_in_taxonomy():
    detections = [_det([10, 10, 110, 110], score=0.5, class_idx=0, category_id=10)]
    # Class 99 is the highest-confidence prediction but absent from the taxonomy.
    model = _MockModel([[_MockResult(_MockBoxes([99, 0, 7], [0.95, 0.50, 0.40]))]])
    out = enrich_detections_with_topk(
        model,
        _blank_image(),
        detections,
        class_idx_to_category_id={0: 10, 7: 70},
        device="cpu",
        k=5,
    )
    assert out[0]["top_k"] == [(0, 0.50), (7, 0.40)]


def test_enrich_falls_back_to_original_when_crop_produces_nothing():
    detections = [_det([10, 10, 110, 110], score=0.42, class_idx=5, category_id=55)]
    model = _MockModel([[_MockResult(None)]])  # empty crop result
    out = enrich_detections_with_topk(
        model,
        _blank_image(),
        detections,
        class_idx_to_category_id={5: 55},
        device="cpu",
    )
    assert out[0]["top_k"] == [(5, 0.42)]


def test_enrich_batches_crops_per_forward_pass():
    # Six detections, batch_size=2 → expect 3 model calls.
    detections = [_det([i * 30, i * 30, i * 30 + 60, i * 30 + 60], score=0.5, class_idx=0, category_id=10) for i in range(6)]
    model = _MockModel(
        [
            [_MockResult(_MockBoxes([0], [0.9])), _MockResult(_MockBoxes([0], [0.9]))],
            [_MockResult(_MockBoxes([0], [0.9])), _MockResult(_MockBoxes([0], [0.9]))],
            [_MockResult(_MockBoxes([0], [0.9])), _MockResult(_MockBoxes([0], [0.9]))],
        ]
    )
    out = enrich_detections_with_topk(
        model,
        _blank_image(),
        detections,
        class_idx_to_category_id={0: 10},
        device="cpu",
        batch_size=2,
    )
    assert len(out) == 6
    assert len(model.calls) == 3
    assert all(call["n_images"] == 2 for call in model.calls)


def test_enrich_skips_degenerate_boxes_without_crashing():
    detections = [
        _det([5, 5, 6, 6], score=0.1, class_idx=0, category_id=10),  # too tiny → no crop, falls back
        _det([20, 20, 200, 200], score=0.5, class_idx=1, category_id=20),
    ]
    # Only the second detection gets a crop, so the mock model is called once.
    model = _MockModel([[_MockResult(_MockBoxes([1, 0], [0.7, 0.3]))]])
    out = enrich_detections_with_topk(
        model,
        _blank_image(),
        detections,
        class_idx_to_category_id={0: 10, 1: 20},
        device="cpu",
        anchor_original=False,
    )
    # First detection should fall back to its original (class, score).
    assert out[0]["top_k"] == [(0, 0.1)]
    # Second detection got crop classified.
    assert out[1]["top_k"] == [(1, 0.7), (0, 0.3)]


# --- _expand_and_clip --------------------------------------------------------


def test_expand_and_clip_clips_to_image_bounds():
    nx1, ny1, nx2, ny2 = _expand_and_clip(-10, -10, 50, 50, image_w=400, image_h=400, pad_frac=0.5)
    assert nx1 == 0 and ny1 == 0
    assert nx2 <= 400 and ny2 <= 400


def test_expand_and_clip_falls_back_when_expansion_inverts():
    # x2 <= x1 after expansion shouldn't happen here, but the fallback path
    # should still produce a positive-area crop.
    nx1, ny1, nx2, ny2 = _expand_and_clip(50, 50, 100, 100, image_w=400, image_h=400, pad_frac=0.0)
    assert nx2 > nx1 and ny2 > ny1
