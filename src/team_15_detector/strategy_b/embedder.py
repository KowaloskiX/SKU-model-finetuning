"""Embedding backbone wrapper for the strategy-B classifier stage.

Defaults to DINOv2-S/14 (Meta's self-supervised ViT) loaded via ``torch.hub``,
which gives strong fine-grained features without fine-tuning. The first call
downloads ~80 MB of weights to ``~/.cache/torch/hub/``.

Embeddings are L2-normalised so cosine similarity == dot product.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from PIL import Image
from torchvision import transforms


@dataclass(frozen=True)
class EmbedderConfig:
    name: str = "dinov2_vits14"
    image_size: int = 224
    device: str = "auto"
    batch_size: int = 32


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


class Embedder:
    """Thin wrapper around a frozen vision backbone returning L2-normalised features."""

    def __init__(self, config: EmbedderConfig | None = None) -> None:
        self.config = config or EmbedderConfig()
        self.device = resolve_device(self.config.device)
        self.model = self._load_model(self.config.name).to(self.device).eval()
        self.transform = self._build_transform(self.config.image_size)

    @staticmethod
    def _load_model(name: str) -> torch.nn.Module:
        if name.startswith("dinov2_"):
            model = torch.hub.load("facebookresearch/dinov2", name, trust_repo=True)
        else:
            raise ValueError(f"unknown embedder: {name!r}")
        for param in model.parameters():
            param.requires_grad_(False)
        return model

    @staticmethod
    def _build_transform(image_size: int) -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
            ]
        )

    @torch.inference_mode()
    def embed(self, images: Iterable[Image.Image]) -> torch.Tensor:
        """Embed an iterable of PIL images. Returns ``(N, D)`` L2-normalised tensor on CPU."""
        batch = [self.transform(img.convert("RGB")) for img in images]
        if not batch:
            return torch.empty(0, self.embedding_dim, dtype=torch.float32)
        x = torch.stack(batch, dim=0).to(self.device)
        features = self.model(x)
        if features.ndim > 2:
            features = features.flatten(start_dim=1)
        features = torch.nn.functional.normalize(features, dim=-1)
        return features.detach().to("cpu").float()

    @torch.inference_mode()
    def embed_batched(self, images: list[Image.Image]) -> torch.Tensor:
        """Embed a list of PIL images in mini-batches to bound peak memory."""
        out: list[torch.Tensor] = []
        bs = self.config.batch_size
        for start in range(0, len(images), bs):
            chunk = images[start : start + bs]
            out.append(self.embed(chunk))
        if not out:
            return torch.empty(0, self.embedding_dim, dtype=torch.float32)
        return torch.cat(out, dim=0)

    @property
    def embedding_dim(self) -> int:
        # DINOv2-S/14 returns 384; we ask the model directly to stay generic.
        with torch.inference_mode():
            dummy = torch.zeros(1, 3, self.config.image_size, self.config.image_size, device=self.device)
            out = self.model(dummy)
            if out.ndim > 2:
                out = out.flatten(start_dim=1)
            return int(out.shape[-1])
