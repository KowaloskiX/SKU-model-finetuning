from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from team_15_detector.taxonomy import load_taxonomy

KNOWN_SUPER_CATEGORIES: frozenset[str] = frozenset({"WHI", "WOD", "BRA", "KON", "GIN", "RUM", "LIK", "SZA", "TEQ", "WIN"})
KNOWN_PACKAGING: frozenset[str] = frozenset(
    {"BUT", "KAR", "TUB", "SID", "PIE", "MIN", "SZK", "SKA", "SKR", "SZKMIN", "KIEMIO"}
)

_VOLUME_RE = re.compile(r"^\d+(?:ml|L|l)$")
_SET_QTY_RE = re.compile(r"^\d+(?:SZK|KIE)$")
_VIEWPOINT_TOKEN_RE = re.compile(r"^\d{2}$")


class HierarchyParseError(ValueError):
    """Raised when a SKU name does not match the expected naming convention."""


@dataclass(frozen=True)
class SkuHierarchy:
    category_id: int
    name: str
    brand: str
    super_category: str
    variant: str
    packaging: str
    set_qty: str | None
    volume: str
    viewpoint: str
    parent_keys: dict[str, str]


def parse_sku_name(category_id: int, name: str) -> SkuHierarchy:
    """Parse a SKU taxonomy name into its hierarchical components.

    Names follow the irregular convention
    `<Brand>_<SUPER>_<variant_tokens...>_<Packaging>[_<SetQty>]_<Volume>_<XX>_<XX>`
    where SUPER is a 3-letter code and the last two underscore-separated tokens
    are the viewpoint pair (e.g. `00_00`).
    """
    tokens = name.split("_")
    if len(tokens) < 5:
        raise HierarchyParseError(f"name has too few segments: {name!r}")

    if not (_VIEWPOINT_TOKEN_RE.match(tokens[-1]) and _VIEWPOINT_TOKEN_RE.match(tokens[-2])):
        raise HierarchyParseError(f"name does not end with two viewpoint tokens: {name!r}")
    viewpoint = f"{tokens[-2]}_{tokens[-1]}"

    brand = tokens[0]
    super_category = tokens[1]
    if super_category not in KNOWN_SUPER_CATEGORIES:
        raise HierarchyParseError(f"unknown super-category {super_category!r} in name {name!r}")

    body = tokens[2:-2]
    if not body:
        raise HierarchyParseError(f"name has no body tokens between super and viewpoint: {name!r}")

    if not _VOLUME_RE.match(body[-1]):
        raise HierarchyParseError(f"name has no volume token before viewpoint: {name!r}")
    volume = body[-1]
    cursor = len(body) - 2

    set_qty: str | None = None
    if cursor >= 0 and _SET_QTY_RE.match(body[cursor]):
        set_qty = body[cursor]
        cursor -= 1

    packaging_tokens: list[str] = []
    while cursor >= 0 and body[cursor] in KNOWN_PACKAGING:
        packaging_tokens.append(body[cursor])
        cursor -= 1
    if not packaging_tokens:
        raise HierarchyParseError(f"name has no recognized packaging token before volume: {name!r}")
    packaging = "_".join(reversed(packaging_tokens))

    variant_tokens = body[: cursor + 1]
    variant = "_".join(variant_tokens) if variant_tokens else ""

    parent_keys: dict[str, str] = {
        "L0_super": super_category,
        "L1_brand": brand,
        "L2_variant": f"{brand}|{variant}" if variant else brand,
        "L3_pkg": _join(brand, variant, packaging),
        "L4_vol": _join(brand, variant, packaging, set_qty, volume),
    }

    return SkuHierarchy(
        category_id=category_id,
        name=name,
        brand=brand,
        super_category=super_category,
        variant=variant,
        packaging=packaging,
        set_qty=set_qty,
        volume=volume,
        viewpoint=viewpoint,
        parent_keys=parent_keys,
    )


def _join(*parts: str | None) -> str:
    return "|".join(p for p in parts if p)


def build_hierarchy_map(taxonomy_path: Path | str) -> dict[str, dict]:
    taxonomy = load_taxonomy(taxonomy_path)
    return {str(category.id): asdict(parse_sku_name(category.id, category.name)) for category in taxonomy.categories}


def dump_hierarchy_map(hierarchy: dict[str, dict], out_path: Path | str) -> None:
    Path(out_path).write_text(json.dumps(hierarchy, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse taxonomy.json into a hierarchical SKU map")
    parser.add_argument("--taxonomy", type=Path, default=Path("taxonomy.json"))
    parser.add_argument("--output", type=Path, default=Path("hierarchy_map.json"))
    args = parser.parse_args()

    hierarchy = build_hierarchy_map(args.taxonomy)
    dump_hierarchy_map(hierarchy, args.output)
    print(
        json.dumps(
            {
                "taxonomy": str(args.taxonomy),
                "output": str(args.output),
                "categories": len(hierarchy),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
