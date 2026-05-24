from __future__ import annotations

import json
from pathlib import Path

import pytest

from shelf_detector.training.hierarchy import (
    HierarchyParseError,
    build_hierarchy_map,
    parse_sku_name,
)


def test_parse_six_segment_name():
    sku = parse_sku_name(1, "AbelAbuna_WHI_SinSco_BUT_700ml_00_00")
    assert sku.brand == "AbelAbuna"
    assert sku.super_category == "WHI"
    assert sku.variant == "SinSco"
    assert sku.packaging == "BUT"
    assert sku.set_qty is None
    assert sku.volume == "700ml"
    assert sku.viewpoint == "00_00"
    assert sku.parent_keys == {
        "L0_super": "WHI",
        "L1_brand": "AbelAbuna",
        "L2_variant": "AbelAbuna|SinSco",
        "L3_pkg": "AbelAbuna|SinSco|BUT",
        "L4_vol": "AbelAbuna|SinSco|BUT|700ml",
    }


def test_parse_seven_segment_name():
    sku = parse_sku_name(9, "Abel_WHI_SinSco_12Yo_BUT_700ml_00_00")
    assert sku.brand == "Abel"
    assert sku.variant == "SinSco_12Yo"
    assert sku.packaging == "BUT"
    assert sku.set_qty is None
    assert sku.volume == "700ml"


def test_parse_eight_segment_name_with_set_qty():
    sku = parse_sku_name(11, "Abel_WHI_SinSco_12Yo_KAR_2SZK_700ml_00_00")
    assert sku.brand == "Abel"
    assert sku.variant == "SinSco_12Yo"
    assert sku.packaging == "KAR"
    assert sku.set_qty == "2SZK"
    assert sku.volume == "700ml"
    assert sku.parent_keys["L4_vol"] == "Abel|SinSco_12Yo|KAR|2SZK|700ml"


def test_parse_double_packaging_token():
    sku = parse_sku_name(62, "Ara_BRA_3Yo_KAR_SID_500ml_00_00")
    assert sku.brand == "Ara"
    assert sku.variant == "3Yo"
    assert sku.packaging == "KAR_SID"
    assert sku.volume == "500ml"


def test_unknown_super_category_raises():
    with pytest.raises(HierarchyParseError, match="unknown super-category"):
        parse_sku_name(999, "Foo_XYZ_Bar_BUT_700ml_00_00")


def test_missing_volume_raises():
    with pytest.raises(HierarchyParseError, match="no volume token"):
        parse_sku_name(999, "Foo_WHI_Bar_BUT_NotAVolume_00_00")


def test_missing_viewpoint_raises():
    with pytest.raises(HierarchyParseError, match="viewpoint"):
        parse_sku_name(999, "Foo_WHI_Bar_BUT_700ml_zzz")


def test_build_hierarchy_map_from_full_taxonomy(tmp_path):
    real_taxonomy = Path(__file__).resolve().parent.parent / "taxonomy.json"
    if not real_taxonomy.exists():
        pytest.skip("taxonomy.json not present in repo root")

    hierarchy = build_hierarchy_map(real_taxonomy)
    assert len(hierarchy) == 369
    for entry in hierarchy.values():
        assert entry["super_category"] != ""
        assert entry["brand"] != ""
        assert entry["volume"] != ""
        assert entry["viewpoint"] != ""


def test_build_hierarchy_map_round_trips_small_fixture(tmp_path):
    tax_path = tmp_path / "taxonomy.json"
    tax_path.write_text(
        json.dumps(
            {
                "categories": [
                    {"id": 1, "name": "Brand_WHI_Var_BUT_700ml_00_00"},
                    {"id": 2, "name": "Brand_WHI_Var_BUT_500ml_00_00"},
                ]
            }
        ),
        encoding="utf-8",
    )

    hierarchy = build_hierarchy_map(tax_path)
    assert set(hierarchy) == {"1", "2"}
    assert hierarchy["1"]["volume"] == "700ml"
    assert hierarchy["2"]["volume"] == "500ml"
    assert hierarchy["1"]["parent_keys"]["L2_variant"] == hierarchy["2"]["parent_keys"]["L2_variant"]
