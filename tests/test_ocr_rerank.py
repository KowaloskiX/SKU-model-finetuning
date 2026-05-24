import numpy as np

from team_15_detector.ocr_rerank import (
    ClassSignature,
    RerankConfig,
    crop_for_ocr,
    match_score,
    parse_class_name,
    rerank_candidates,
    should_ocr,
)


def test_parse_class_name_extracts_brand_from_camelcase():
    sig = parse_class_name(0, "AbelAbuna_WHI_SinSco_BUT_700ml_00_00")
    assert "abel" in sig.brand_tokens
    assert "abuna" in sig.brand_tokens
    # encoded category/container codes never appear on labels — must be stripped
    assert "whi" not in sig.all_tokens
    assert "but" not in sig.all_tokens
    assert "sinsco" not in sig.all_tokens
    assert "700ml" in sig.discriminative_tokens


def test_parse_class_name_picks_up_age_token():
    sig = parse_class_name(1, "Abel_WHI_SinSco_12Yo_BUT_700ml_00_00")
    assert "12yo" in sig.discriminative_tokens
    assert "12" in sig.discriminative_tokens
    assert "700ml" in sig.discriminative_tokens


def test_parse_class_name_skips_pure_numeric_variant_suffix():
    sig = parse_class_name(2, "Abel_BUT_700ml_00_01")
    # numeric variant codes (00, 01) should not become tokens
    assert "00" not in sig.all_tokens
    assert "01" not in sig.all_tokens


def test_match_score_zero_when_brand_absent():
    sig = ClassSignature(
        class_idx=0,
        class_name="Abel_WHI_SinSco_12Yo_BUT_700ml_00_00",
        brand_tokens=("abel",),
        discriminative_tokens=("12yo", "12", "700ml"),
        all_tokens=("abel", "12yo", "12", "700ml"),
    )
    assert match_score("Glenfiddich 12 Year Old 700ml", sig, RerankConfig()) == 0.0


def test_match_score_positive_when_brand_present():
    sig = ClassSignature(
        class_idx=0,
        class_name="Abel_WHI_SinSco_12Yo_BUT_700ml_00_00",
        brand_tokens=("abel",),
        discriminative_tokens=("12yo", "12", "700ml"),
        all_tokens=("abel", "12yo", "12", "700ml"),
    )
    score = match_score("Abel 12 Year Old Single Scotch 700ml", sig, RerankConfig())
    assert score > 0.5


def test_match_score_prefers_correct_age_within_brand():
    sig_12 = ClassSignature(0, "Abel_12Yo", ("abel",), ("12yo", "12"), ("abel", "12yo", "12"))
    sig_14 = ClassSignature(1, "Abel_14Yo", ("abel",), ("14yo", "14"), ("abel", "14yo", "14"))
    cfg = RerankConfig()
    text = "Abel 12 Year Old"
    s12 = match_score(text, sig_12, cfg)
    s14 = match_score(text, sig_14, cfg)
    assert s12 > s14


def test_should_ocr_skips_tiny_boxes():
    sig = {0: ClassSignature(0, "x", ("abel",), (), ("abel",))}
    decision, _ = should_ocr((0.0, 0.0, 30.0, 30.0), [(0, 0.4)], sig, RerankConfig())
    assert decision is False


def test_should_ocr_triggers_on_low_confidence():
    sig = {0: ClassSignature(0, "x", ("abel",), (), ("abel",))}
    decision, _ = should_ocr((0.0, 0.0, 200.0, 200.0), [(0, 0.4)], sig, RerankConfig())
    assert decision is True


def test_should_ocr_triggers_on_close_margin():
    sig = {
        0: ClassSignature(0, "x", ("abel",), (), ()),
        1: ClassSignature(1, "y", ("glen",), (), ()),
    }
    decision, _ = should_ocr((0.0, 0.0, 200.0, 200.0), [(0, 0.80), (1, 0.75)], sig, RerankConfig())
    assert decision is True


def test_should_ocr_triggers_on_same_brand_topk_collision():
    sig = {
        0: ClassSignature(0, "Abel_12Yo", ("abel",), (), ()),
        1: ClassSignature(1, "Abel_14Yo", ("abel",), (), ()),
    }
    # Both same brand → OCR's strength. Large margin alone shouldn't override.
    decision, reason = should_ocr((0.0, 0.0, 200.0, 200.0), [(0, 0.90), (1, 0.30)], sig, RerankConfig())
    assert decision is True
    assert reason == "same_brand_topk"


def test_should_ocr_prefers_hierarchy_l1_brand_when_available():
    # When L1 hierarchy keys are populated, triage uses them in preference to
    # the CamelCase brand-token heuristic. ChiReg vs ChiRegXv would split
    # under the heuristic but resolve correctly via the explicit L1 key.
    sig = {
        0: ClassSignature(0, "ChiReg_x", ("chi", "reg"), (), (), l1_brand="ChiReg", l2_variant="ChiReg|12Yo"),
        1: ClassSignature(1, "ChiReg_y", ("chi", "reg"), (), (), l1_brand="ChiReg", l2_variant="ChiReg|14Yo"),
    }
    decision, reason = should_ocr((0.0, 0.0, 200.0, 200.0), [(0, 0.95), (1, 0.10)], sig, RerankConfig())
    assert decision is True
    assert reason == "same_brand_topk_l1"


def test_should_ocr_does_not_trigger_on_cross_l1_brand_collision():
    # Two confident candidates from *different* L1 brands → not OCR's job.
    sig = {
        0: ClassSignature(0, "Abel_x", ("abel",), (), (), l1_brand="Abel"),
        1: ClassSignature(1, "Glen_y", ("glen",), (), (), l1_brand="Glen"),
    }
    decision, _ = should_ocr((0.0, 0.0, 200.0, 200.0), [(0, 0.95), (1, 0.30)], sig, RerankConfig())
    assert decision is False


def test_rerank_promotes_better_ocr_match():
    sig_12 = ClassSignature(0, "Abel_12Yo", ("abel",), ("12yo", "12"), ("abel", "12yo", "12"))
    sig_14 = ClassSignature(1, "Abel_14Yo", ("abel",), ("14yo", "14"), ("abel", "14yo", "14"))
    lex = {0: sig_12, 1: sig_14}
    cfg = RerankConfig(blend_alpha=0.3)  # weight OCR more
    candidates = [(1, 0.55), (0, 0.45)]  # YOLO has 14yo slightly ahead
    reranked = rerank_candidates(candidates, "Abel 12 Year Old Single Scotch", lex, cfg)
    assert reranked[0][0] == 0  # OCR text says 12 → 12yo class wins


def test_rerank_keeps_original_when_no_ocr_signal():
    sig = ClassSignature(0, "Abel_x", ("abel",), (), ("abel",))
    lex = {0: sig, 1: ClassSignature(1, "Glen_y", ("glen",), (), ("glen",))}
    candidates = [(0, 0.8), (1, 0.2)]
    reranked = rerank_candidates(candidates, "completely irrelevant random text", lex, RerankConfig())
    assert reranked == candidates


def test_crop_for_ocr_upscales_small_crops():
    arr = np.zeros((300, 300, 3), dtype=np.uint8)
    crop = crop_for_ocr(arr, (50.0, 50.0, 110.0, 110.0), RerankConfig())
    # original crop is 60px tall; should be upscaled above the min_height threshold
    assert crop.shape[0] >= RerankConfig().upscale_min_height


def test_crop_for_ocr_handles_out_of_bounds():
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    crop = crop_for_ocr(arr, (-10.0, -10.0, 200.0, 200.0), RerankConfig())
    assert crop.shape[0] > 0 and crop.shape[1] > 0
