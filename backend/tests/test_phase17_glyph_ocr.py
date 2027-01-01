"""Phase 17 glyph-OCR dimension recovery.

Synthetic/programmatic only (no drawings): structured parse of
fit/tolerance labels with the Ø glyph dropped, multi-scale merge
preference, and geometric Ø-prefix detection.  Contract throughout:
a diameter is never claimed without an explicit Ø or glyph-geometry
evidence; ambiguity is preserved, not resolved silently.
"""
import cv2
import numpy as np
import pytest

from app.services import glyph_label_ocr as g
from app.services.ocr_engine import (
    detect_diameter_prefix,
    merge_ocr_detections,
)


# -- parse: fit suffix without Ø -------------------------------------------

@pytest.mark.parametrize("text,value,fit", [
    ("55H12", 55.0, "H12"),
    ("52H7", 52.0, "H7"),
    ("2.2H13", 2.2, "H13"),
    ("36h7", 36.0, "h7"),
])
def test_parse_fit_without_diameter_is_candidate_not_claim(text, value, fit):
    p = g.parse_glyph_label(text)
    assert p["kind"] == "fit_dimension"
    assert p["value"] == value and p["fit"] == fit
    assert p["diameter_candidate"] is True
    assert p["is_diameter"] is False
    # Ambiguous until caller context binds diameter-vs-linear.
    assert p["ambiguous"] is True and p["ambiguity_reason"]


# -- parse: tolerance suffix ------------------------------------------------

@pytest.mark.parametrize("text,value,tol,plus,minus,ambiguous", [
    ("70-0.1", 70.0, -0.1, None, -0.1, True),
    ("15+0.1", 15.0, 0.1, 0.1, None, True),
    ("15±0.1", 15.0, 0.1, 0.1, -0.1, False),   # legacy ± behaviour
    ("70+0.1/-0.05", 70.0, None, 0.1, -0.05, True),
])
def test_parse_tolerance_suffix(text, value, tol, plus, minus, ambiguous):
    p = g.parse_glyph_label(text)
    assert p["kind"] == "linear" and p["value"] == value
    assert p["tolerance"] == tol
    assert p["tolerance_plus"] == plus
    assert p["tolerance_minus"] == minus
    assert p["diameter_candidate"] is True and p["is_diameter"] is False
    assert p["ambiguous"] is ambiguous


@pytest.mark.parametrize("text", [
    "1234-1",      # drawing number, not value-tolerance
    "1234-1-4",
    "70-5",        # integer suffix: range/identifier, not a tolerance
    "10-2",
    "H2S",         # mangled OCR stays unparseable
    "2IHSS",
    "I0-0",
    "55H99",       # IT grade out of range
    "4x6x6",
])
def test_parse_rejects_identifiers_and_mangled(text):
    assert g.parse_glyph_label(text) is None


def test_parse_count_is_not_fit():
    p = g.parse_glyph_label("4x6")
    assert p["kind"] == "count" and p["count"] == 4 and p["value"] == 6.0


# -- parse: explicit Ø / qty / radius / depth -------------------------------

def test_parse_diameter_with_fit_and_tolerance():
    p = g.parse_glyph_label("Ø52H7")
    assert (p["kind"], p["value"], p["fit"]) == ("diameter", 52.0, "H7")
    assert p["is_diameter"] is True and p["ambiguous"] is False
    assert p["alt_interpretation"] == "fit H7"  # legacy key preserved
    p = g.parse_glyph_label("Ø70-0.1")
    assert p["kind"] == "diameter" and p["value"] == 70.0
    assert p["tolerance"] == -0.1 and p["tolerance_minus"] == -0.1
    p = g.parse_glyph_label("Ø55H12")
    assert p["fit"] == "H12" and p["is_diameter"] is True


def test_parse_qty_diameter():
    for text in ("4xØ5", "4×Ø5", "4-Ø5"):
        p = g.parse_glyph_label(text)
        assert (p["kind"], p["count"], p["value"]) == ("diameter", 4, 5.0)


def test_parse_radius_and_depth():
    p = g.parse_glyph_label("R2.5")
    assert (p["kind"], p["value"]) == ("radius", 2.5)
    p = g.parse_glyph_label("2xR5")
    assert (p["kind"], p["count"], p["value"]) == ("radius", 2, 5.0)
    # Bare R<integer> keeps the legacy symbol ambiguity.
    p = g.parse_glyph_label("R5")
    assert p["kind"] == "symbol" and p["value"] is None
    assert p["alt_interpretation"] == "radius 5 mm"
    p = g.parse_glyph_label("↧12")
    assert (p["kind"], p["value"], p["depth"]) == ("depth", 12.0, 12.0)
    p = g.parse_glyph_label("Ø10↧15")
    assert p["kind"] == "diameter" and p["depth"] == 15.0
    p = g.parse_glyph_label("M8↧12")
    assert p["kind"] == "thread" and p["depth"] == 12.0


def test_parse_legacy_keys_present():
    for text in ("12.5", "Ø10", "d1", "55H12", "70-0.1"):
        p = g.parse_glyph_label(text)
        for key in ("kind", "symbol", "value", "unit", "count",
                    "tolerance", "ambiguous", "alt_interpretation",
                    "raw_text", "fit", "is_diameter",
                    "diameter_candidate", "tolerance_plus",
                    "tolerance_minus", "depth"):
            assert key in p, (text, key)


def test_fit_label_does_not_bind_silently_in_glyph_span():
    # Ambiguous fit candidate -> clarification, value not bound.
    import fitz
    doc = fitz.open()
    page = doc.new_page(width=400, height=400)
    box = [[130, 105], [175, 105], [175, 145], [130, 145]]
    calls = {"n": 0}

    def engine(img, use_cls=False):
        calls["n"] += 1
        return ([(box, "55H12", 0.99)] if calls["n"] == 1 else []), None

    res = g.ocr_glyph_labels(
        page, [{"id": "s1", "tip1": [100, 100], "tip2": [200, 100]}],
        engine=engine)
    (label,) = res["labels"]
    assert label["status"] == "needs_clarification"
    assert label["value"] is None
    # ...but the structured candidate is exposed for context binding.
    parsed = label["candidates"][0]["parsed"]
    assert parsed["kind"] == "fit_dimension" and parsed["value"] == 55.0
    assert parsed["diameter_candidate"] is True


# -- merge: structured preference -------------------------------------------

def _det(text, conf, x=0, y=0, w=90, h=30):
    return {"text": text, "confidence": conf, "layer": "test",
            "x": x + w // 2, "y": y + h // 2,
            "bbox_px": {"x": x, "y": y, "w": w, "h": h}}


def test_merge_structured_beats_merged_digits():
    # The Ø70-0.1 case: fused plain reading vs structured reading.
    out = merge_ocr_detections([_det("700.1", 1.0), _det("70-0.1", 0.94, x=5)])
    assert [d["text"] for d in out] == ["70-0.1"]
    # Order-independent (mangled reading from an earlier pass).
    out = merge_ocr_detections([_det("2IHSS", 0.65), _det("Ø55H12", 0.99, x=3)])
    assert [d["text"] for d in out] == ["Ø55H12"]
    out = merge_ocr_detections([_det("H2S", 0.79), _det("52H7", 1.0, x=3)])
    assert [d["text"] for d in out] == ["52H7"]


def test_merge_diameter_claim_beats_same_value_candidate():
    out = merge_ocr_detections([_det("55H12", 1.0), _det("Ø55H12", 1.0, x=2)])
    assert [d["text"] for d in out] == ["Ø55H12"]
    # Rival values at equal confidence both survive (ambiguity).
    out = merge_ocr_detections([_det("55H12", 1.0), _det("Ø52H7", 1.0, x=2)])
    assert len(out) == 2


def test_merge_low_confidence_structure_keeps_both():
    # Below the 0.80 gate a structured reading must not silently
    # displace another reading: ambiguity survives.
    out = merge_ocr_detections([_det("700.1", 1.0), _det("70-0.1", 0.70, x=5)])
    assert {d["text"] for d in out} == {"700.1", "70-0.1"}


def test_merge_repeated_dimension_at_distinct_locations_kept():
    out = merge_ocr_detections([_det("10", 1.0, x=0), _det("10", 0.95, x=500)])
    assert len(out) == 2
    out = merge_ocr_detections([_det("10", 0.90), _det("10", 1.0, x=4)])
    assert len(out) == 1 and out[0]["confidence"] == 1.0


def test_merge_rival_plain_readings_margin_gate():
    out = merge_ocr_detections([_det("30", 1.0), _det("23", 0.85, x=4)])
    assert [d["text"] for d in out] == ["30"]
    out = merge_ocr_detections([_det("30", 0.95), _det("23", 0.92, x=4)])
    assert {d["text"] for d in out} == {"30", "23"}  # close: ambiguous


def test_merge_prose_not_displaced_by_dimension():
    out = merge_ocr_detections(
        [_det("SECTION A-A", 0.95, w=180), _det("52H7", 1.0, x=40, w=80)])
    assert {d["text"] for d in out} == {"SECTION A-A", "52H7"}
    # Near-identical prose duplicates (multi-scale) dedupe by confidence.
    out = merge_ocr_detections(
        [_det("EQUIPMNET NAME", 0.90, w=200),
         _det("EQUIPMENT NAME", 0.97, x=3, w=195)])
    assert [d["text"] for d in out] == ["EQUIPMENT NAME"]


def test_merge_non_overlapping_kept():
    out = merge_ocr_detections(
        [_det("55H12", 1.0, y=0), _det("52H7", 1.0, y=60)])
    assert len(out) == 2


# -- Ø-prefix geometry -------------------------------------------------------

_BOX = [[90, 35], [175, 35], [175, 85], [90, 85]]


def _canvas(prefix=None):
    img = np.full((120, 320, 3), 255, np.uint8)
    if prefix == "dia":
        cv2.ellipse(img, (55, 60), (11, 17), 0, 0, 360, (0, 0, 0), 3)
        cv2.line(img, (45, 78), (65, 42), (0, 0, 0), 3)
    elif prefix:
        cv2.putText(img, prefix, (35, 80), cv2.FONT_HERSHEY_SIMPLEX,
                    1.4, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, "52", (95, 80), cv2.FONT_HERSHEY_SIMPLEX,
                1.4, (0, 0, 0), 3, cv2.LINE_AA)
    return img


def test_diameter_prefix_geometry_positive():
    evidence = detect_diameter_prefix(_canvas("dia"), _BOX)
    assert evidence is not None
    assert evidence["evidence"] == "diameter_glyph_geometry"


@pytest.mark.parametrize("prefix", ["0", "8", "6", "9", "Q", "O", "7", None])
def test_diameter_prefix_geometry_negatives(prefix):
    # Ring without slash (0/O/8/6/9/Q), slash without ring (7), and
    # no prefix at all must never upgrade to a diameter.
    assert detect_diameter_prefix(_canvas(prefix), _BOX) is None


def test_diameter_prefix_rejects_vertical_box():
    img = _canvas("dia")
    vertical = [[90, 10], [120, 10], [120, 110], [90, 110]]
    assert detect_diameter_prefix(img, vertical) is None
