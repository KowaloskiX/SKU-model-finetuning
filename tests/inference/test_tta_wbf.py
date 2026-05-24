from __future__ import annotations

import numpy as np
import pytest

from shelf_detector.inference.diou_nms import diou_matrix, diou_nms
from shelf_detector.inference.tta_wbf import (
    Detection,
    adjust_contrast,
    flip_horizontal,
    fuse_wbf,
    invert_hflip_xyxy,
    run_tta,
    tta_and_fuse,
)


def _make_image(h: int = 100, w: int = 200) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)


def test_detection_rejects_inconsistent_lengths():
    with pytest.raises(ValueError):
        Detection(
            xyxy=np.zeros((3, 4)),
            scores=np.zeros((2,)),
            labels=np.zeros((3,), dtype=np.int64),
        )


def test_detection_empty_has_correct_shapes():
    det = Detection.empty()
    assert det.xyxy.shape == (0, 4)
    assert det.scores.shape == (0,)
    assert det.labels.shape == (0,)
    assert len(det) == 0


def test_flip_horizontal_reverses_columns():
    img = _make_image()
    flipped = flip_horizontal(img)
    assert flipped.shape == img.shape
    np.testing.assert_array_equal(flipped[:, ::-1, :], img)


def test_adjust_contrast_scales_pixel_values():
    img = np.full((4, 4, 3), 100, dtype=np.uint8)
    out = adjust_contrast(img, alpha=2.0)
    assert out[0, 0, 0] == 200
    over = adjust_contrast(img, alpha=10.0)
    assert over[0, 0, 0] == 255  # clipped


def test_invert_hflip_reflects_x_coordinates():
    boxes = np.array([[10, 20, 50, 80], [60, 30, 90, 70]], dtype=np.float32)
    inverted = invert_hflip_xyxy(boxes, image_w=200)
    # First box: x1=10, x2=50 → flipped: x1'=200-50=150, x2'=200-10=190
    np.testing.assert_allclose(inverted[0], [150, 20, 190, 80])
    np.testing.assert_allclose(inverted[1], [110, 30, 140, 70])


def test_invert_hflip_is_involution():
    boxes = np.array([[10, 20, 50, 80]], dtype=np.float32)
    out = invert_hflip_xyxy(invert_hflip_xyxy(boxes, image_w=200), image_w=200)
    np.testing.assert_allclose(out, boxes)


def test_run_tta_produces_three_detections_in_original_frame():
    """A predict_fn that returns a single box at (10,10,50,50) regardless of input.

    With the flipped view, we expect the inversion to map it back to the original frame,
    so the same box (10,10,50,50) appears in all three results — proving the inversion works.
    """
    fixed_box = Detection(
        xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
        scores=np.array([0.9], dtype=np.float32),
        labels=np.array([0], dtype=np.int64),
    )
    calls: list[tuple[int, int]] = []

    def predict_fn(img: np.ndarray) -> Detection:
        h, w = img.shape[:2]
        calls.append((h, w))
        return Detection(
            xyxy=fixed_box.xyxy.copy(),
            scores=fixed_box.scores.copy(),
            labels=fixed_box.labels.copy(),
        )

    img = _make_image(h=100, w=200)
    dets = run_tta(img, predict_fn)

    assert len(calls) == 3
    assert len(dets) == 3
    # Original view: box unchanged
    np.testing.assert_allclose(dets[0].xyxy[0], [10, 10, 50, 50])
    # Flipped view: detector saw the flipped image, returned the same box, then inverted
    # The returned (10,10,50,50) becomes (200-50, 10, 200-10, 50) = (150, 10, 190, 50)
    np.testing.assert_allclose(dets[1].xyxy[0], [150, 10, 190, 50])
    # Contrast view: spatial coords identical
    np.testing.assert_allclose(dets[2].xyxy[0], [10, 10, 50, 50])


def test_fuse_wbf_returns_single_box_for_perfectly_overlapping_detections():
    """Three identical detections with confidence 0.9 should fuse to one box near 0.9."""
    det = Detection(
        xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
        scores=np.array([0.9], dtype=np.float32),
        labels=np.array([0], dtype=np.int64),
    )
    fused = fuse_wbf([det, det, det], image_w=200, image_h=100)
    assert len(fused) == 1
    np.testing.assert_allclose(fused.xyxy[0], [10, 10, 50, 50], atol=1.0)
    assert 0.7 <= fused.scores[0] <= 1.0


def test_fuse_wbf_returns_multiple_boxes_for_disjoint_detections():
    det1 = Detection(
        xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
        scores=np.array([0.9], dtype=np.float32),
        labels=np.array([0], dtype=np.int64),
    )
    det2 = Detection(
        xyxy=np.array([[100, 60, 140, 90]], dtype=np.float32),
        scores=np.array([0.8], dtype=np.float32),
        labels=np.array([0], dtype=np.int64),
    )
    fused = fuse_wbf([det1, det2], image_w=200, image_h=100)
    assert len(fused) == 2


def test_fuse_wbf_empty_detections_returns_empty():
    fused = fuse_wbf([Detection.empty(), Detection.empty()], image_w=200, image_h=100)
    assert len(fused) == 0


def test_fuse_wbf_rejects_invalid_image_dims():
    with pytest.raises(ValueError):
        fuse_wbf([Detection.empty()], image_w=0, image_h=100)


def test_tta_and_fuse_end_to_end():
    """Predict-fn returns box at (10,10,50,50). After TTA + WBF we expect roughly 2 fused boxes:
    one at the original site (10,10,50,50) and one at the flipped site (150,10,190,50)."""

    def predict_fn(img: np.ndarray) -> Detection:
        return Detection(
            xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
            scores=np.array([0.9], dtype=np.float32),
            labels=np.array([0], dtype=np.int64),
        )

    img = _make_image(h=100, w=200)
    fused = tta_and_fuse(img, predict_fn)
    assert len(fused) == 2  # two distinct cluster centers (original + flipped)
    xs = sorted(fused.xyxy[:, 0])
    assert xs[0] == pytest.approx(10, abs=2)
    assert xs[1] == pytest.approx(150, abs=2)


def test_diou_matrix_self_iou_is_one_minus_zero_distance():
    """DIoU(box, box) = IoU(=1) - 0 (zero center distance) = 1."""
    box = np.array([[10, 10, 50, 50]], dtype=np.float32)
    d = diou_matrix(box, box)
    np.testing.assert_allclose(d, [[1.0]], atol=1e-5)


def test_diou_matrix_disjoint_boxes_negative_when_centers_far_apart():
    a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    b = np.array([[100, 100, 110, 110]], dtype=np.float32)
    d = diou_matrix(a, b)
    # IoU = 0, rho^2 large vs c^2 → DIoU very negative
    assert d[0, 0] < -0.5


def test_diou_nms_keeps_distinct_clusters():
    det = Detection(
        xyxy=np.array(
            [
                [10, 10, 50, 50],
                [12, 12, 52, 52],  # near-duplicate of first → suppressed
                [100, 100, 140, 140],  # distinct cluster → kept
            ],
            dtype=np.float32,
        ),
        scores=np.array([0.9, 0.8, 0.7], dtype=np.float32),
        labels=np.array([0, 0, 0], dtype=np.int64),
    )
    kept = diou_nms(det, iou_threshold=0.5)
    assert len(kept) == 2
    # Highest-score box from the first cluster + the distinct box
    assert kept.scores.max() == pytest.approx(0.9)


def test_diou_nms_class_aware_does_not_suppress_across_classes():
    det = Detection(
        xyxy=np.array(
            [
                [10, 10, 50, 50],
                [12, 12, 52, 52],  # near-duplicate but different class
            ],
            dtype=np.float32,
        ),
        scores=np.array([0.9, 0.8], dtype=np.float32),
        labels=np.array([0, 1], dtype=np.int64),
    )
    kept = diou_nms(det, iou_threshold=0.5, class_agnostic=False)
    assert len(kept) == 2

    kept_agnostic = diou_nms(det, iou_threshold=0.5, class_agnostic=True)
    assert len(kept_agnostic) == 1


def test_diou_nms_empty_input():
    kept = diou_nms(Detection.empty())
    assert len(kept) == 0
