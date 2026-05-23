from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import make_anchors

from team_15_detector.taxonomy import Taxonomy, load_taxonomy

_DEFAULT_ALPHA = 2.0
_DEFAULT_BETA = 0.3
_DEFAULT_SAME_SUPER = 1.0


def build_hierarchy_weight_matrix(
    hierarchy_map: dict[str, dict],
    taxonomy: Taxonomy,
    *,
    alpha: float = _DEFAULT_ALPHA,
    beta: float = _DEFAULT_BETA,
    same_super_weight: float = _DEFAULT_SAME_SUPER,
) -> torch.Tensor:
    """Construct a per-class-pair penalty matrix W of shape (nc, nc).

    W[i, j] scales the BCE loss term at class index j for anchors whose ground-truth
    class is i. Convention:
    - W[i, i] = 1.0 (the matched-class term — unscaled)
    - Same brand+variant (sibling SKUs differing in packaging/volume/viewpoint): beta
    - Same super-category, different brand: same_super_weight (default 1.0)
    - Different super-category: alpha (default 2.0, heavy)

    Indexing matches Ultralytics' YOLO class ordering, i.e. position in
    `taxonomy.categories` (sorted by category_id ascending).
    """
    nc = len(taxonomy.categories)
    matrix = torch.full((nc, nc), same_super_weight, dtype=torch.float32)

    class_idx_to_category_id = taxonomy.class_idx_to_category_id
    rows = []
    for class_idx in range(nc):
        category_id = class_idx_to_category_id[class_idx]
        entry = hierarchy_map.get(str(category_id))
        if entry is None:
            raise ValueError(f"category_id {category_id} missing from hierarchy_map")
        rows.append(
            (
                entry["super_category"],
                entry["parent_keys"]["L2_variant"],
            )
        )

    for i in range(nc):
        gt_super, gt_variant = rows[i]
        for j in range(nc):
            if i == j:
                matrix[i, j] = 1.0
                continue
            pred_super, pred_variant = rows[j]
            if gt_super != pred_super:
                matrix[i, j] = alpha
            elif gt_variant == pred_variant:
                matrix[i, j] = beta
            # else: same super, different variant → already same_super_weight

    return matrix


def load_hierarchy_weight_matrix(
    hierarchy_path: Path | str,
    taxonomy_path: Path | str,
    **kwargs: Any,
) -> torch.Tensor:
    hierarchy_map = json.loads(Path(hierarchy_path).read_text(encoding="utf-8"))
    taxonomy = load_taxonomy(taxonomy_path)
    return build_hierarchy_weight_matrix(hierarchy_map, taxonomy, **kwargs)


def apply_hierarchical_weighting(
    bce_loss: torch.Tensor,
    target_scores: torch.Tensor,
    fg_mask: torch.Tensor,
    hierarchy_weights: torch.Tensor,
) -> torch.Tensor:
    """Scale per-anchor BCE by hierarchy_weights[gt_class, :] for foreground anchors.

    Pure function — no module state. Background anchors keep weight 1.0.

    Args:
        bce_loss: (bs, num_anchors, nc) per-anchor per-class BCE.
        target_scores: (bs, num_anchors, nc) assigner output; argmax over class dim
            gives the GT class for each foreground anchor.
        fg_mask: (bs, num_anchors) boolean foreground mask.
        hierarchy_weights: (nc, nc) penalty matrix indexed [gt_class, pred_class].
    """
    gt_class_idx = target_scores.argmax(dim=-1)
    hier_weights = hierarchy_weights[gt_class_idx]
    fg_mask_expanded = fg_mask.unsqueeze(-1) if fg_mask.dim() == 2 else fg_mask
    weights_per_anchor = torch.where(fg_mask_expanded.bool(), hier_weights, torch.ones_like(hier_weights))
    return bce_loss * weights_per_anchor


_HIERARCHY_WEIGHTS: torch.Tensor | None = None


def set_hierarchy_weights(weights: torch.Tensor) -> None:
    """Bind the per-class-pair penalty matrix consumed by HierarchicalDetectionLoss.

    Called once at training startup before the model criterion is instantiated.
    Holds a module-global because Ultralytics constructs the criterion internally
    via init_criterion() without passing through user-controlled arguments.
    """
    global _HIERARCHY_WEIGHTS
    if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
        raise ValueError(f"weights must be square 2D, got shape {tuple(weights.shape)}")
    _HIERARCHY_WEIGHTS = weights


def get_hierarchy_weights() -> torch.Tensor | None:
    return _HIERARCHY_WEIGHTS


class HierarchicalDetectionLoss(v8DetectionLoss):
    """Hierarchical Cross-Entropy variant of Ultralytics v8DetectionLoss.

    Multiplies the per-anchor, per-class BCE term by W[gt_class, pred_class] where
    W is the hierarchy weight matrix bound via set_hierarchy_weights(). Background
    anchors (no assigned ground-truth) receive uniform weight 1.0 — the hierarchical
    penalty only applies to foreground anchors where a GT class is known.
    """

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        if _HIERARCHY_WEIGHTS is None:
            raise RuntimeError("HierarchicalDetectionLoss requires set_hierarchy_weights() before instantiation")
        if _HIERARCHY_WEIGHTS.shape != (self.nc, self.nc):
            raise ValueError(f"hierarchy weights shape {tuple(_HIERARCHY_WEIGHTS.shape)} does not match model.nc={self.nc}")
        self.hierarchy_weights = _HIERARCHY_WEIGHTS.to(self.device)

    def get_assigned_targets_and_loss(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> tuple:
        loss = torch.zeros(3, device=self.device)
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        bce_loss = self.bce(pred_scores, target_scores.to(dtype))  # (bs, num_anchors, nc)

        # Hierarchical class-pair weighting on foreground anchors only.
        # gt_class_idx[b, a] = argmax over class dim of target_scores (valid only where fg_mask is True).
        gt_class_idx = target_scores.argmax(dim=-1)  # (bs, num_anchors)
        # hierarchy_weights[gt_class_idx] → (bs, num_anchors, nc)
        hier_weights = self.hierarchy_weights[gt_class_idx]
        # Background anchors keep weight 1.0
        fg_mask_expanded = fg_mask.unsqueeze(-1) if fg_mask.dim() == 2 else fg_mask
        weights_per_anchor = torch.where(fg_mask_expanded.bool(), hier_weights, torch.ones_like(hier_weights))
        bce_loss = bce_loss * weights_per_anchor

        if self.class_weights is not None:
            bce_loss *= self.class_weights
        loss[1] = bce_loss.sum() / target_scores_sum

        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
                imgsz,
                stride_tensor,
            )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            loss.detach(),
        )


def install_hierarchical_loss() -> None:
    """Monkey-patch ultralytics.utils.loss.v8DetectionLoss with HierarchicalDetectionLoss.

    Call after set_hierarchy_weights() and before instantiating a YOLO model so the
    trainer picks up the hierarchical variant via init_criterion().
    """
    if _HIERARCHY_WEIGHTS is None:
        raise RuntimeError("call set_hierarchy_weights() before install_hierarchical_loss()")
    import ultralytics.utils.loss as ul_loss

    ul_loss.v8DetectionLoss = HierarchicalDetectionLoss


# Silence unused-import noise for utilities re-exported above
__all__ = (
    "HierarchicalDetectionLoss",
    "build_hierarchy_weight_matrix",
    "load_hierarchy_weight_matrix",
    "set_hierarchy_weights",
    "get_hierarchy_weights",
    "install_hierarchical_loss",
    "xywh2xyxy",
)
