"""OCR-assisted re-ranking for fine-grained SKU disambiguation.

Pipeline (after grouping YOLO output into per-region top-K candidates):

    lexicon = build_lexicon_from_taxonomy(taxonomy)
    lexicon = merge_lexicon_with_observed(lexicon, Path("data/ocr_lexicon.json"))  # optional
    engine = OCREngine.from_config(use_gpu=True)

    det_topk = group_detections_to_topk(...)
    det_topk = apply_ocr_rerank(image_np, det_topk, engine, lexicon, RerankConfig())
    # continue with existing rollup / to_coco_records

The reranker only runs OCR for detections that pass triage (low top-1 confidence,
close-margin top-K, or same-brand top-K collision). Other detections pass through
unchanged so the OCR cost only buys disambiguation for hard cases.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from team_15_detector.rollup import DetectionWithTopK


@dataclass(frozen=True)
class ClassSignature:
    """Per-class textual fingerprint used to match OCR output back to a class.

    brand_tokens: must be present in OCR text for the class to be a candidate.
    discriminative_tokens: refine the choice between same-brand candidates
        (age, volume, pack size).
    observed_tokens: optional, OCR-derived tokens from training crops; bumps
        match score when present.
    l1_brand / l2_variant: optional taxonomy parent keys, populated from
        hierarchy_map.json when available. Used by triage to detect same-brand
        top-K collisions more reliably than the brand-tokens heuristic.
    """

    class_idx: int
    class_name: str
    brand_tokens: tuple[str, ...]
    discriminative_tokens: tuple[str, ...]
    all_tokens: tuple[str, ...]
    observed_tokens: tuple[str, ...] = ()
    l1_brand: str | None = None
    l2_variant: str | None = None


@dataclass(frozen=True)
class RerankConfig:
    conf_threshold: float = 0.6
    margin_threshold: float = 0.15
    min_bbox_height_px: int = 40
    min_bbox_area_px: int = 1600
    pad_ratio: float = 0.08
    upscale_min_height: int = 192
    upscale_max_height: int = 384
    blend_alpha: float = 0.5
    brand_match_floor: float = 0.55
    discriminative_weight: float = 0.4
    observed_blend_weight: float = 0.3
    same_brand_topk_trigger: bool = True
    min_ocr_signal_to_rerank: float = 0.2
    max_ocr_per_image: int = 40
    # Only let OCR override the original top-1 when the detector's
    # original confidence was below this value. Empirically (val_small):
    # gate=1.01 → ~0.8 pt mAP regression; gate=0.30 → +0.32 pt over
    # baseline. Confident YOLO predictions are usually right; OCR adds
    # noise when it tries to correct them.
    original_conf_gate: float = 0.30


_CAMEL_RE = re.compile(r"[A-Z][a-z]+")
_VOLUME_RE = re.compile(r"^(\d+(?:\.\d+)?)(ml|l|cl)$", re.IGNORECASE)
_AGE_RE = re.compile(r"^(\d+)yo$", re.IGNORECASE)
_PACK_RE = re.compile(r"^(\d+)(szk|x|pack|sz)$", re.IGNORECASE)
_PURE_NUM_RE = re.compile(r"^\d+$")

# Tokens that come from class-name encoding but never appear on a bottle label.
_SKIP_TOKENS: frozenset[str] = frozenset({"whi", "sinsco", "sinsko", "but", "tub", "kar", "sin", "sco"})


def _camel_split(s: str) -> list[str]:
    return [t.lower() for t in _CAMEL_RE.findall(s) if t]


def parse_class_name(class_idx: int, class_name: str) -> ClassSignature:
    """Heuristically extract brand and discriminative tokens from a class name.

    Class name convention example:
        AbelAbuna_WHI_SinSco_BUT_700ml_00_00
        Abel_WHI_SinSco_12Yo_BUT_700ml_00_00

    Strategy:
        - first underscore segment, CamelCase-split, becomes brand tokens
          ("AbelAbuna" -> ["abel", "abuna"]).
        - volume / age / pack-size tokens are discriminative within a brand.
        - container codes (BUT, TUB, KAR), category codes (WHI), and pure
          numeric variant suffixes (00, 01) are skipped — they don't appear
          on the label.
    """

    parts = class_name.split("_")
    if not parts:
        return ClassSignature(class_idx, class_name, (), (), ())

    brand_tokens = tuple(t for t in _camel_split(parts[0]) if len(t) >= 2)

    discriminative: list[str] = []
    all_toks: set[str] = set(brand_tokens)

    for raw in parts[1:]:
        if not raw or _PURE_NUM_RE.match(raw):
            continue
        low = raw.lower()
        if low in _SKIP_TOKENS:
            continue
        if _VOLUME_RE.match(raw):
            discriminative.append(low)
            all_toks.add(low)
            continue
        if m := _AGE_RE.match(raw):
            discriminative.append(low)
            discriminative.append(m.group(1))
            all_toks.update({low, m.group(1)})
            continue
        if _PACK_RE.match(raw):
            discriminative.append(low)
            all_toks.add(low)
            continue
        # Remaining segments: maybe CamelCase sub-tokens
        for tok in _camel_split(raw):
            if len(tok) >= 3 and tok not in _SKIP_TOKENS:
                all_toks.add(tok)

    return ClassSignature(
        class_idx=class_idx,
        class_name=class_name,
        brand_tokens=brand_tokens,
        discriminative_tokens=tuple(dict.fromkeys(discriminative)),
        all_tokens=tuple(sorted(all_toks)),
    )


def build_lexicon_from_taxonomy(taxonomy: Any) -> dict[int, ClassSignature]:
    """Build a heuristic lexicon by parsing each class name in the taxonomy.

    taxonomy must expose .yolo_names (dict[class_idx -> class_name]).
    """
    return {int(class_idx): parse_class_name(int(class_idx), str(name)) for class_idx, name in taxonomy.yolo_names.items()}


def build_lexicon_from_hierarchy(taxonomy: Any, hierarchy_map_path: Path | str) -> dict[int, ClassSignature]:
    """Like build_lexicon_from_taxonomy, but enriched with L1/L2 hierarchy keys.

    The hierarchy keys make triage more reliable: instead of guessing brand
    boundaries by CamelCase-splitting class names, we read the authoritative
    L1_brand / L2_variant parent keys from hierarchy_map.json. Falls back to
    the heuristic lexicon if any class cannot be resolved against the map.
    """
    hierarchy_map_path = Path(hierarchy_map_path)
    base = build_lexicon_from_taxonomy(taxonomy)
    if not hierarchy_map_path.exists():
        return base

    from team_15_detector.rollup import build_class_idx_lookup, load_hierarchy_map

    hierarchy_map = load_hierarchy_map(hierarchy_map_path)
    parent_lookup = build_class_idx_lookup(hierarchy_map, taxonomy.class_idx_to_category_id)

    out: dict[int, ClassSignature] = {}
    for class_idx, sig in base.items():
        parents = parent_lookup.get(class_idx, {})
        out[class_idx] = replace(
            sig,
            l1_brand=parents.get("L1_brand"),
            l2_variant=parents.get("L2_variant"),
        )
    return out


def merge_lexicon_with_observed(base: dict[int, ClassSignature], observed_path: Path | str) -> dict[int, ClassSignature]:
    """Attach OCR-observed tokens from an offline pass.

    The JSON at observed_path maps str(class_idx) -> list[str].
    """
    observed_path = Path(observed_path)
    if not observed_path.exists():
        return base
    observed_map = json.loads(observed_path.read_text(encoding="utf-8"))
    out: dict[int, ClassSignature] = {}
    for class_idx, sig in base.items():
        observed = observed_map.get(str(class_idx), [])
        out[class_idx] = replace(sig, observed_tokens=tuple(observed))
    return out


def _topk_unique_labels(top_k_labels: np.ndarray, top_k_scores: np.ndarray) -> list[tuple[int, float]]:
    """Drop -1 padding and return (label, score) pairs in original order."""
    out: list[tuple[int, float]] = []
    for label, score in zip(top_k_labels.tolist(), top_k_scores.tolist()):
        if int(label) < 0:
            continue
        out.append((int(label), float(score)))
    return out


def should_ocr(
    bbox: tuple[float, float, float, float],
    candidates: list[tuple[int, float]],
    lexicon: dict[int, ClassSignature],
    config: RerankConfig,
) -> tuple[bool, str]:
    """Triage: decide whether OCR is worth running for this detection."""
    x1, y1, x2, y2 = bbox
    h, w = y2 - y1, x2 - x1
    if h < config.min_bbox_height_px or w * h < config.min_bbox_area_px:
        return False, "too_small"
    if not candidates:
        return False, "no_candidates"
    top1_label, top1_score = candidates[0]
    if top1_score < config.conf_threshold:
        return True, f"low_conf={top1_score:.2f}"
    if len(candidates) >= 2:
        margin = top1_score - candidates[1][1]
        if margin < config.margin_threshold:
            return True, f"close_margin={margin:.2f}"
    if config.same_brand_topk_trigger and len(candidates) >= 2:
        unique_labels = {label for label, _ in candidates}
        sigs = [lexicon.get(label) for label, _ in candidates]
        sigs = [s for s in sigs if s is not None]

        # Preferred path: use the authoritative L1 brand key from hierarchy_map.
        # All candidates share L1, at least two differ at L2 or below → OCR sweet spot.
        l1_keys = {s.l1_brand for s in sigs if s.l1_brand is not None}
        if len(sigs) >= 2 and len(l1_keys) == 1 and len(unique_labels) >= 2:
            l2_keys = {s.l2_variant for s in sigs if s.l2_variant is not None}
            if len(l2_keys) >= 2 or any(s.l2_variant is None for s in sigs):
                return True, "same_brand_topk_l1"

        # Fallback: heuristic brand-tokens match for lexicons built without hierarchy.
        if not l1_keys:
            brands_seen = {tuple(s.brand_tokens) for s in sigs}
            if len(brands_seen) == 1 and len(unique_labels) >= 2:
                only_brand = next(iter(brands_seen))
                if only_brand:
                    return True, "same_brand_topk"
    return False, "confident"


def match_score(ocr_text: str, signature: ClassSignature, config: RerankConfig) -> float:
    """Score how well OCR text matches a class signature. Returns [0, 1].

    Brand must be present (above brand_match_floor) for any positive score.
    Discriminative tokens (age/volume/pack) refine the score within a brand.
    Observed-from-train tokens (if present) blend in at observed_blend_weight.
    """
    from rapidfuzz import fuzz

    if not ocr_text:
        return 0.0
    text = re.sub(r"\s+", " ", ocr_text.lower().strip())

    brand_hits = [fuzz.partial_ratio(tok, text) / 100.0 for tok in signature.brand_tokens if len(tok) >= 2]
    brand_score = max(brand_hits) if brand_hits else 0.0
    if brand_score < config.brand_match_floor:
        return 0.0

    disc_tokens = [t for t in signature.discriminative_tokens if len(t) >= 2]
    if disc_tokens:
        disc_hits = 0.0
        for tok in disc_tokens:
            s = fuzz.partial_ratio(tok, text) / 100.0
            if s >= 0.85:
                disc_hits += s
        disc_score = disc_hits / len(disc_tokens)
    else:
        disc_score = brand_score

    w_disc = config.discriminative_weight
    structural = (1.0 - w_disc) * brand_score + w_disc * disc_score

    if signature.observed_tokens:
        obs_hits = sum(1 for tok in signature.observed_tokens if len(tok) >= 2 and fuzz.partial_ratio(tok, text) >= 80)
        obs_score = min(1.0, obs_hits / max(1, len(signature.observed_tokens)))
        if obs_score > 0:
            w_obs = config.observed_blend_weight
            structural = (1.0 - w_obs) * structural + w_obs * obs_score

    return float(min(1.0, max(0.0, structural)))


def rerank_candidates(
    candidates: list[tuple[int, float]],
    ocr_text: str,
    lexicon: dict[int, ClassSignature],
    config: RerankConfig,
) -> list[tuple[int, float]]:
    """Re-rank top-K candidates by blending YOLO and OCR scores.

    Returns the candidates list (label, blended_score) in new order. If no
    candidate gets a meaningful OCR match, returns the input unchanged so
    we don't damage confident YOLO predictions with noisy OCR.
    """
    if not candidates:
        return []
    if not ocr_text or not ocr_text.strip():
        return candidates

    scored: list[tuple[int, float, float]] = []
    best_ocr = 0.0
    for label, yolo_score in candidates:
        sig = lexicon.get(label)
        if sig is None:
            scored.append((label, yolo_score, 0.0))
            continue
        ocr_match = match_score(ocr_text, sig, config)
        best_ocr = max(best_ocr, ocr_match)
        blended = config.blend_alpha * yolo_score + (1.0 - config.blend_alpha) * ocr_match
        scored.append((label, blended, ocr_match))

    if best_ocr < config.min_ocr_signal_to_rerank:
        return candidates

    scored.sort(key=lambda x: x[1], reverse=True)
    return [(label, blended) for label, blended, _ in scored]


def crop_for_ocr(image_np: np.ndarray, bbox: tuple[float, float, float, float], config: RerankConfig) -> np.ndarray:
    """Pad and upscale a bbox crop so OCR has enough text resolution."""
    from PIL import Image

    h_img, w_img = image_np.shape[:2]
    x1, y1, x2, y2 = bbox
    pad_x = (x2 - x1) * config.pad_ratio
    pad_y = (y2 - y1) * config.pad_ratio
    x1p = int(max(0, x1 - pad_x))
    y1p = int(max(0, y1 - pad_y))
    x2p = int(min(w_img, x2 + pad_x))
    y2p = int(min(h_img, y2 + pad_y))
    crop = image_np[y1p:y2p, x1p:x2p]
    if crop.size == 0:
        return crop

    h = crop.shape[0]
    if h < config.upscale_min_height:
        target_h = min(config.upscale_max_height, max(config.upscale_min_height, h * 4))
        scale = target_h / h
        pil = Image.fromarray(crop)
        new_w = max(1, int(round(crop.shape[1] * scale)))
        new_h = max(1, int(round(h * scale)))
        crop = np.asarray(pil.resize((new_w, new_h), Image.LANCZOS))
    return crop


class OCREngine:
    """Lazy EasyOCR wrapper.

    EasyOCR is preferred over PaddleOCR here because it reuses your existing
    PyTorch stack — no PaddlePaddle install — and is comparable in quality
    on stylized label text. Construct via OCREngine.from_config(...).
    """

    def __init__(self, reader: Any) -> None:
        self._reader = reader

    @classmethod
    def from_config(
        cls,
        *,
        languages: list[str] | None = None,
        use_gpu: bool = True,
        model_storage_directory: str | None = None,
    ) -> OCREngine:
        import easyocr

        reader = easyocr.Reader(
            languages or ["en"],
            gpu=use_gpu,
            verbose=False,
            model_storage_directory=model_storage_directory,
        )
        return cls(reader)

    def read(self, image_np: np.ndarray) -> str:
        """Return concatenated text from the crop. Empty string on failure."""
        if image_np.size == 0:
            return ""
        try:
            result = self._reader.readtext(image_np, detail=1, paragraph=False)
        except Exception:
            return ""
        if not result:
            return ""
        return " ".join(entry[1] for entry in result if entry and len(entry) >= 2 and entry[1])


def apply_ocr_rerank(
    image_np: np.ndarray,
    det_topk: DetectionWithTopK,
    engine: OCREngine,
    lexicon: dict[int, ClassSignature],
    config: RerankConfig = RerankConfig(),
) -> DetectionWithTopK:
    """Run OCR-rerank pass over a DetectionWithTopK; returns a new instance.

    Triages each detection; only OCRs ones that need it. Detections that
    don't trigger triage pass through unchanged. Respects max_ocr_per_image
    as a safety cap, prioritising lowest-confidence detections first.
    """
    from team_15_detector.rollup import DetectionWithTopK

    n = len(det_topk)
    if n == 0:
        return det_topk

    new_top_k_labels = det_topk.top_k_labels.copy()
    new_top_k_scores = det_topk.top_k_scores.copy()
    new_labels = det_topk.labels.copy()
    new_scores = det_topk.scores.copy()

    budget = config.max_ocr_per_image
    order = np.argsort(det_topk.scores)  # lowest-confidence first

    for idx in order:
        if budget <= 0:
            break
        bbox = tuple(float(v) for v in det_topk.xyxy[idx].tolist())
        candidates = _topk_unique_labels(det_topk.top_k_labels[idx], det_topk.top_k_scores[idx])
        original_top1_score = float(det_topk.scores[idx])
        # Skip confident detections: they're usually right, OCR adds noise.
        if original_top1_score >= config.original_conf_gate:
            continue
        decision, _reason = should_ocr(bbox, candidates, lexicon, config)
        if not decision:
            continue
        crop = crop_for_ocr(image_np, bbox, config)
        if crop.size == 0:
            continue
        ocr_text = engine.read(crop)
        budget -= 1
        if not ocr_text:
            continue
        reranked = rerank_candidates(candidates, ocr_text, lexicon, config)
        if reranked == candidates:
            continue
        k = new_top_k_labels.shape[1]
        new_lab = np.full(k, -1, dtype=np.int64)
        new_sc = np.zeros(k, dtype=np.float32)
        for j, (label, score) in enumerate(reranked[:k]):
            new_lab[j] = label
            new_sc[j] = score
        new_top_k_labels[idx] = new_lab
        new_top_k_scores[idx] = new_sc
        new_labels[idx] = reranked[0][0]
        # Use the original detection's score as the output confidence: OCR
        # rerank only changes the *label*, not the detector's objectness
        # estimate. Writing the blended score here would otherwise depress
        # correctly-relabelled detections below incorrect high-conf peers in
        # the COCO mAP ranking.
        new_scores[idx] = original_top1_score

    return DetectionWithTopK(
        xyxy=det_topk.xyxy,
        scores=new_scores,
        labels=new_labels,
        top_k_scores=new_top_k_scores,
        top_k_labels=new_top_k_labels,
        metadata=dict(det_topk.metadata),
    )
