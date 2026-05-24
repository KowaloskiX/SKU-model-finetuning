from __future__ import annotations

import importlib
import json

import pytest
import torch

from shelf_detector.taxonomy import load_taxonomy
from shelf_detector.training.hierarchical_loss import (
    apply_hierarchical_weighting,
    build_hierarchy_weight_matrix,
    get_hierarchy_weights,
    install_hierarchical_loss,
    set_hierarchy_weights,
)


def _write_fixture(tmp_path):
    """Three-class taxonomy: 1 and 2 are sibling whiskey SKUs; 3 is a vodka."""
    tax_path = tmp_path / "tax.json"
    tax_path.write_text(
        json.dumps(
            {
                "categories": [
                    {"id": 1, "name": "BrandA_WHI_VarX_BUT_700ml_00_00"},
                    {"id": 2, "name": "BrandA_WHI_VarX_BUT_500ml_00_00"},
                    {"id": 3, "name": "BrandB_WOD_VarY_BUT_700ml_00_00"},
                ]
            }
        ),
        encoding="utf-8",
    )
    hier_path = tmp_path / "hier.json"
    hier_path.write_text(
        json.dumps(
            {
                "1": {
                    "super_category": "WHI",
                    "parent_keys": {"L2_variant": "BrandA|VarX"},
                },
                "2": {
                    "super_category": "WHI",
                    "parent_keys": {"L2_variant": "BrandA|VarX"},
                },
                "3": {
                    "super_category": "WOD",
                    "parent_keys": {"L2_variant": "BrandB|VarY"},
                },
            }
        ),
        encoding="utf-8",
    )
    return tax_path, hier_path


def test_weight_matrix_diagonal_is_unit(tmp_path):
    tax_path, hier_path = _write_fixture(tmp_path)
    taxonomy = load_taxonomy(tax_path)
    hierarchy = json.loads(hier_path.read_text())

    W = build_hierarchy_weight_matrix(hierarchy, taxonomy, alpha=2.0, beta=0.3)

    assert W.shape == (3, 3)
    for i in range(3):
        assert W[i, i].item() == pytest.approx(1.0)


def test_weight_matrix_sibling_uses_beta(tmp_path):
    tax_path, hier_path = _write_fixture(tmp_path)
    taxonomy = load_taxonomy(tax_path)
    hierarchy = json.loads(hier_path.read_text())

    W = build_hierarchy_weight_matrix(hierarchy, taxonomy, alpha=2.0, beta=0.3)

    # Classes 1 and 2 (idx 0 and 1) share brand+variant → beta penalty both directions
    assert W[0, 1].item() == pytest.approx(0.3)
    assert W[1, 0].item() == pytest.approx(0.3)


def test_weight_matrix_cross_super_uses_alpha(tmp_path):
    tax_path, hier_path = _write_fixture(tmp_path)
    taxonomy = load_taxonomy(tax_path)
    hierarchy = json.loads(hier_path.read_text())

    W = build_hierarchy_weight_matrix(hierarchy, taxonomy, alpha=2.0, beta=0.3)

    # Class 1 (WHI) vs Class 3 (WOD) → alpha
    assert W[0, 2].item() == pytest.approx(2.0)
    assert W[2, 0].item() == pytest.approx(2.0)


def test_weight_matrix_full_taxonomy_shape():
    real_tax = "taxonomy.json"
    real_hier = "hierarchy_map.json"
    taxonomy = load_taxonomy(real_tax)
    hierarchy = json.loads(open(real_hier).read())

    W = build_hierarchy_weight_matrix(hierarchy, taxonomy, alpha=2.0, beta=0.3)
    assert W.shape == (369, 369)
    # Some non-trivial structure: there must be entries equal to alpha (cross-super)
    # and entries equal to beta (siblings).
    assert (W == 2.0).any().item()
    assert (W == 0.3).any().item()


def test_apply_hierarchical_weighting_passes_through_when_unit_matrix():
    bs, na, nc = 2, 4, 3
    bce = torch.rand(bs, na, nc)
    target_scores = torch.zeros(bs, na, nc)
    target_scores[0, 0, 0] = 1.0
    target_scores[0, 1, 1] = 1.0
    target_scores[1, 2, 2] = 1.0
    fg_mask = torch.tensor([[True, True, False, False], [False, False, True, False]])
    unit_W = torch.ones(nc, nc)

    out = apply_hierarchical_weighting(bce, target_scores, fg_mask, unit_W)

    assert torch.allclose(out, bce)


def test_apply_hierarchical_weighting_scales_foreground_anchors():
    bs, na, nc = 1, 2, 3
    bce = torch.ones(bs, na, nc)
    target_scores = torch.zeros(bs, na, nc)
    target_scores[0, 0, 0] = 1.0  # foreground anchor with GT class 0
    target_scores[0, 1, 1] = 1.0  # foreground anchor with GT class 1
    fg_mask = torch.tensor([[True, True]])
    W = torch.tensor(
        [
            [1.0, 0.5, 2.0],  # GT=0: self=1, sibling=0.5, cross=2.0
            [0.5, 1.0, 2.0],  # GT=1
            [2.0, 2.0, 1.0],  # GT=2
        ]
    )

    out = apply_hierarchical_weighting(bce, target_scores, fg_mask, W)

    # Anchor 0 (GT=0): row 0 of W → [1.0, 0.5, 2.0]
    assert torch.allclose(out[0, 0], torch.tensor([1.0, 0.5, 2.0]))
    # Anchor 1 (GT=1): row 1 of W → [0.5, 1.0, 2.0]
    assert torch.allclose(out[0, 1], torch.tensor([0.5, 1.0, 2.0]))


def test_apply_hierarchical_weighting_leaves_background_anchors_unchanged():
    bs, na, nc = 1, 2, 3
    bce = torch.ones(bs, na, nc)
    target_scores = torch.zeros(bs, na, nc)
    fg_mask = torch.tensor([[False, False]])
    W = torch.full((nc, nc), 5.0)

    out = apply_hierarchical_weighting(bce, target_scores, fg_mask, W)

    assert torch.allclose(out, bce)  # untouched


def test_set_and_get_hierarchy_weights_round_trip():
    W = torch.eye(7)
    set_hierarchy_weights(W)
    assert torch.allclose(get_hierarchy_weights(), W)


def test_set_hierarchy_weights_rejects_non_square():
    with pytest.raises(ValueError, match="square 2D"):
        set_hierarchy_weights(torch.zeros(3, 4))


def test_install_hierarchical_loss_monkey_patches_target_module():
    import ultralytics.utils.loss as ul_loss

    # Reset by reimporting fresh class state
    importlib.reload(ul_loss)
    original = ul_loss.v8DetectionLoss

    set_hierarchy_weights(torch.eye(3))
    install_hierarchical_loss()

    from shelf_detector.training.hierarchical_loss import HierarchicalDetectionLoss

    assert ul_loss.v8DetectionLoss is HierarchicalDetectionLoss

    # Restore for downstream tests
    ul_loss.v8DetectionLoss = original


def test_install_hierarchical_loss_requires_weights():
    # Clear weights by monkey-patching module global
    import shelf_detector.training.hierarchical_loss as hl

    saved = hl._HIERARCHY_WEIGHTS
    hl._HIERARCHY_WEIGHTS = None
    try:
        with pytest.raises(RuntimeError, match="set_hierarchy_weights"):
            install_hierarchical_loss()
    finally:
        hl._HIERARCHY_WEIGHTS = saved
