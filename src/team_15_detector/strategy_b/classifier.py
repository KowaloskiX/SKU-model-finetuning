"""Nearest-neighbour SKU classifier backed by an embedding gallery.

Loads the ``gallery.pt`` written by ``gallery.build_gallery``, and for each crop
returns the top-1 ``category_id`` together with a confidence score derived from
the cosine similarity (and optionally a k-NN vote).

We do everything on CPU by default — at 369 classes × ~20 samples × 384-dim that's
trivial (a 7,380 × 384 matmul per query), and avoids contention with the YOLO
inference that's already on GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image

from team_15_detector.strategy_b.embedder import Embedder, EmbedderConfig


@dataclass(frozen=True)
class ClassificationResult:
    category_id: int
    score: float  # in [0, 1], rough probability proxy from cosine similarity
    raw_cosine: float


class GalleryClassifier:
    def __init__(
        self,
        gallery_path: Path,
        *,
        embedder: Embedder | None = None,
        top_k: int = 5,
        score_temperature: float = 20.0,
    ) -> None:
        payload = torch.load(gallery_path, map_location="cpu", weights_only=False)
        self.embeddings: torch.Tensor = payload["embeddings"].float()
        self.category_ids: torch.Tensor = payload["category_ids"].long()
        self.embedder_name: str = str(payload.get("embedder_name", "dinov2_vits14"))
        self.image_size: int = int(payload.get("image_size", 224))
        self.top_k = top_k
        self.score_temperature = score_temperature

        if embedder is None:
            embedder = Embedder(EmbedderConfig(name=self.embedder_name, image_size=self.image_size))
        else:
            if embedder.config.name != self.embedder_name:
                raise ValueError(f"embedder {embedder.config.name!r} does not match gallery {self.embedder_name!r}")
        self.embedder = embedder

    def classify(self, crops: Iterable[Image.Image]) -> list[ClassificationResult]:
        crops_list = list(crops)
        if not crops_list:
            return []
        query = self.embedder.embed_batched(crops_list)
        # both query and gallery embeddings are L2-normalised, so a dot product is cosine sim.
        sims = query @ self.embeddings.T  # (N, M)
        k = min(self.top_k, sims.shape[1])
        top_vals, top_idx = sims.topk(k=k, dim=1)
        gallery_classes = self.category_ids[top_idx]  # (N, k)

        results: list[ClassificationResult] = []
        for row_vals, row_classes in zip(top_vals.tolist(), gallery_classes.tolist(), strict=True):
            best_cat, best_score, best_cos = _vote(row_classes, row_vals, self.score_temperature)
            results.append(
                ClassificationResult(
                    category_id=int(best_cat),
                    score=float(best_score),
                    raw_cosine=float(best_cos),
                )
            )
        return results


def _vote(classes: list[int], cosines: list[float], temperature: float) -> tuple[int, float, float]:
    """Combine top-k neighbours into a single (category, score, cosine) tuple.

    We bucket the k neighbours by category and sum a softmax-style weight for each.
    Score is squashed to (0, 1] via sigmoid(temperature * (cos - 0.5)) so that
    detection_score * classifier_score stays in (0, 1] as the COCO submission spec
    requires.
    """
    bucket_weight: dict[int, float] = {}
    bucket_max_cos: dict[int, float] = {}
    for cat, cos in zip(classes, cosines, strict=True):
        weight = max(cos, 0.0)
        bucket_weight[cat] = bucket_weight.get(cat, 0.0) + weight
        bucket_max_cos[cat] = max(bucket_max_cos.get(cat, -1.0), cos)
    best_cat = max(bucket_weight, key=bucket_weight.get)  # type: ignore[arg-type]
    best_cos = bucket_max_cos[best_cat]
    score = 1.0 / (1.0 + pow(2.718281828, -temperature * (best_cos - 0.5)))
    score = min(max(score, 1e-4), 1.0)
    return best_cat, score, best_cos
