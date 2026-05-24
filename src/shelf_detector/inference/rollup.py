from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

_DEFAULT_LEVELS: tuple[str, ...] = ("L2_variant", "L1_brand", "L0_super")


@dataclass(frozen=True)
class DetectionWithTopK:
    """Detection enriched with per-box top-K class candidates for taxonomic roll-up.

    For each detection, top_k_labels[i] and top_k_scores[i] list the top-K class
    indices and their confidences in descending order. labels[i] / scores[i] are
    the peak (top-1) values — kept for compatibility with non-rollup consumers.
    """

    xyxy: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    top_k_scores: np.ndarray
    top_k_labels: np.ndarray
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = self.xyxy.shape[0]
        if self.scores.shape[0] != n or self.labels.shape[0] != n:
            raise ValueError(f"DetectionWithTopK: xyxy/scores/labels length mismatch (n={n})")
        if self.top_k_scores.shape[0] != n or self.top_k_labels.shape[0] != n:
            raise ValueError("DetectionWithTopK: top_k arrays must share length with xyxy")
        if self.top_k_scores.shape != self.top_k_labels.shape:
            raise ValueError(f"top_k_scores {self.top_k_scores.shape} != top_k_labels {self.top_k_labels.shape}")

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    @classmethod
    def empty(cls, k: int = 10) -> "DetectionWithTopK":
        return cls(
            xyxy=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            labels=np.empty((0,), dtype=np.int64),
            top_k_scores=np.empty((0, k), dtype=np.float32),
            top_k_labels=np.empty((0, k), dtype=np.int64),
        )


def load_hierarchy_map(path: Path | str) -> dict[str, dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_class_idx_lookup(
    hierarchy_map: dict[str, dict],
    class_idx_to_category_id: dict[int, int],
) -> dict[int, dict[str, str]]:
    """Build class_idx → {level_key: parent_value} lookup once."""
    table: dict[int, dict[str, str]] = {}
    for class_idx, category_id in class_idx_to_category_id.items():
        entry = hierarchy_map.get(str(category_id))
        if entry is None:
            raise KeyError(f"category_id {category_id} missing from hierarchy_map")
        table[class_idx] = dict(entry["parent_keys"])
    return table


def taxonomic_rollup(
    detection: DetectionWithTopK,
    hierarchy_map: dict[str, dict],
    class_idx_to_category_id: dict[int, int],
    *,
    primary_threshold: float = 0.5,
    rollup_threshold: float = 0.6,
    levels: Sequence[str] = _DEFAULT_LEVELS,
    drop_unresolved: bool = True,
) -> DetectionWithTopK:
    """Promote low-confidence detections whose top-K mass concentrates under one taxonomy parent.

    For each detection where the peak score is below primary_threshold:
    - For each level in `levels` (e.g. L2_variant → L1_brand → L0_super), group the
      top-K candidates by their parent key at that level.
    - If a group's summed probability exceeds `rollup_threshold`, promote the box:
      score = summed probability, label = highest-scoring member of the group.
    - If no level yields a winning group and `drop_unresolved=True`, drop the box.
    Detections at or above primary_threshold are passed through unchanged.
    """
    if len(detection) == 0:
        return detection

    lookup = build_class_idx_lookup(hierarchy_map, class_idx_to_category_id)
    n = len(detection)
    keep_mask = np.zeros(n, dtype=bool)
    out_scores = detection.scores.astype(np.float32, copy=True)
    out_labels = detection.labels.astype(np.int64, copy=True)

    for i in range(n):
        peak = float(detection.scores[i])
        if peak >= primary_threshold:
            keep_mask[i] = True
            continue

        top_labels = detection.top_k_labels[i]
        top_scores = detection.top_k_scores[i]
        valid = top_labels >= 0
        top_labels = top_labels[valid]
        top_scores = top_scores[valid]
        if top_labels.size == 0:
            if not drop_unresolved:
                keep_mask[i] = True
            continue

        resolved = False
        for level_key in levels:
            groups: dict[str, list[int]] = {}
            for j, lbl in enumerate(top_labels):
                lbl_int = int(lbl)
                parents = lookup.get(lbl_int)
                if parents is None:
                    continue
                parent = parents.get(level_key)
                if parent is None:
                    continue
                groups.setdefault(parent, []).append(j)

            best_parent: str | None = None
            best_sum = 0.0
            for parent, idxs in groups.items():
                s = float(top_scores[idxs].sum())
                if s > best_sum:
                    best_sum = s
                    best_parent = parent

            if best_parent is not None and best_sum >= rollup_threshold:
                idxs = groups[best_parent]
                argmax_in_group = idxs[int(np.argmax(top_scores[idxs]))]
                out_scores[i] = min(best_sum, 1.0)
                out_labels[i] = int(top_labels[argmax_in_group])
                keep_mask[i] = True
                resolved = True
                break

        if not resolved and not drop_unresolved:
            keep_mask[i] = True

    kept_idx = np.where(keep_mask)[0]
    return DetectionWithTopK(
        xyxy=detection.xyxy[kept_idx],
        scores=out_scores[kept_idx],
        labels=out_labels[kept_idx],
        top_k_scores=detection.top_k_scores[kept_idx],
        top_k_labels=detection.top_k_labels[kept_idx],
        metadata={**detection.metadata, "rollup_applied": True},
    )


def to_coco_records(
    detection: DetectionWithTopK,
    image_id: int,
    class_idx_to_category_id: dict[int, int],
) -> list[dict]:
    """Serialize detections to COCO-format records (image_id, category_id, bbox, score)."""
    records = []
    for i in range(len(detection)):
        cls_idx = int(detection.labels[i])
        category_id = class_idx_to_category_id.get(cls_idx)
        if category_id is None:
            continue
        x1, y1, x2, y2 = detection.xyxy[i].tolist()
        w = x2 - x1
        h = y2 - y1
        records.append(
            {
                "image_id": image_id,
                "category_id": category_id,
                "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                "score": round(float(detection.scores[i]), 4),
            }
        )
    return records


def detection_from_topk_arrays(
    xyxy: np.ndarray,
    top_k_scores: np.ndarray,
    top_k_labels: np.ndarray,
) -> DetectionWithTopK:
    """Construct a DetectionWithTopK from raw top-K arrays. Peak is taken as the first column."""
    if top_k_scores.ndim != 2 or top_k_labels.ndim != 2:
        raise ValueError("top_k arrays must be 2D (N, K)")
    if xyxy.shape[0] != top_k_scores.shape[0]:
        raise ValueError("xyxy and top_k_scores must have matching N")
    return DetectionWithTopK(
        xyxy=xyxy.astype(np.float32),
        scores=top_k_scores[:, 0].astype(np.float32),
        labels=top_k_labels[:, 0].astype(np.int64),
        top_k_scores=top_k_scores.astype(np.float32),
        top_k_labels=top_k_labels.astype(np.int64),
    )
