from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class TaxonomyError(ValueError):
    """Raised when taxonomy data is missing or inconsistent."""


@dataclass(frozen=True)
class Category:
    id: int
    name: str


@dataclass(frozen=True)
class Taxonomy:
    categories: tuple[Category, ...]

    @property
    def category_ids(self) -> set[int]:
        return {category.id for category in self.categories}

    @property
    def category_id_to_class_idx(self) -> dict[int, int]:
        return {category.id: idx for idx, category in enumerate(self.categories)}

    @property
    def class_idx_to_category_id(self) -> dict[int, int]:
        return {idx: category.id for idx, category in enumerate(self.categories)}

    @property
    def yolo_names(self) -> dict[int, str]:
        return {idx: category.name for idx, category in enumerate(self.categories)}


def load_taxonomy(path: Path | str) -> Taxonomy:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_categories = data.get("categories")
    if not isinstance(raw_categories, list) or not raw_categories:
        raise TaxonomyError("taxonomy must contain a non-empty 'categories' list")

    categories: list[Category] = []
    seen_ids: set[int] = set()
    for raw_category in raw_categories:
        try:
            category_id = int(raw_category["id"])
            name = str(raw_category["name"])
        except (KeyError, TypeError, ValueError) as exc:
            raise TaxonomyError(f"invalid taxonomy category: {raw_category!r}") from exc

        if category_id in seen_ids:
            raise TaxonomyError(f"duplicate taxonomy category id: {category_id}")
        seen_ids.add(category_id)
        categories.append(Category(id=category_id, name=name))

    return Taxonomy(categories=tuple(sorted(categories, key=lambda category: category.id)))
