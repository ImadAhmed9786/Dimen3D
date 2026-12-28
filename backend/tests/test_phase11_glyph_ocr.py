"""Phase 11 glyph-label OCR: parsing, span regions, confidence gating.

Unit tests use a fake OCR engine (no RapidOCR load).  One integration
test runs the real engine on HELD_02 (Elesa VAD-XX) if the held-out
drawing is present; its dimension labels are glyphs with no extractable
text in the drawing view.
"""
from pathlib import Path

import fitz
import pytest

from app.services import glyph_label_ocr as g

HELD02 = (Path(__file__).resolve().parents[2] / "benchmark" / "real"
          / "heldout-drawings" / "drawings" / "mfr_elesa_handwheel_VAD-XX.pdf")

# Box centred in the first (centre sub-crop) variant image for the
# 100 pt H span used below, at 400 dpi with 30 px padding.
_BOX = [[130, 105], [175, 105], [175, 145], [130, 145]]
_BOX2 = [[190, 105], [235, 105], [235, 145], [190, 145]]  # ~11 pt along


def _page():
    doc = fitz.open()
    return doc.new_page(width=400, height=400)


def _span():
    return {"id": "s1", "tip1": [100, 100], "tip2": [200, 100]}


def _engine(items):
    calls = {"n": 0}

    def run(img, use_cls=False):
        calls["n"] += 1
        return (items if calls["n"] == 1 else []), None

    return run


# -- parsing ---------------------------------------------------------------

@pytest.mark.parametrize("text,kind,symbol,value", [
    ("D", "symbol", "D", None),
    ("d1", "symbol", "d1", None),
    ("h2", "symbol", "h2", None),
    ("dH7", "symbol", "dH7", None),
    ("12.5", "linear", None, 12.5),
    ("0,3", "linear", None, 0.3),
    ("Ø10", "diameter", None, 10.0),
    ("4xØ6", "diameter", None, 6.0),
    ("M8", "thread", None, 8.0),
    ("45°", "angle", None, 45.0),
])
def test_parse_glyph_label(text, kind, symbol, value):
    p = g.parse_glyph_label(text)
    assert p is not None
    assert (p["kind"], p["symbol"], p["value"]) == (kind, symbol, value)


def test_parse_radius_symbol_keeps_alternative():
    p = g.parse_glyph_label("R1")
    assert p["kind"] == "symbol" and p["value"] is None
    assert p["alt_interpretation"] == "radius 1 mm"


@pytest.mark.parametrize("text", ["", "hello world!", "二", "###", "a-b-c-d-e"])
def test_parse_rejects_junk(text):
    assert g.parse_glyph_label(text) is None


def test_parse_lookalike_flagged_ambiguous():
    assert g.parse_glyph_label("11")["ambiguous"] is True   # could be l1
    assert g.parse_glyph_label("l1")["ambiguous"] is False


# -- span geometry / pairing ------------------------------------------------

def test_label_region_h_and_v():
    r = g.label_region_for_span({"tip1": [100, 100], "tip2": [300, 100]})
    assert r["axis"] == "H" and r["measured_span_pt"] == 200
    # Long span: along-axis capped to midpoint ±45, perp ±17.
    assert r["bbox_pt"] == [155.0, 83.0, 245.0, 117.0]
    r = g.label_region_for_span({"bbox": [100, 50, 110, 200]})
    assert r["axis"] == "V"


def test_pair_arrowhead_spans_opposing_and_cap():
    arrows = [
        {"tip": [0, 0], "dir": [-1, 0]}, {"tip": [50, 0], "dir": [1, 0]},
        {"tip": [0, 100], "dir": [-1, 0]}, {"tip": [200, 100], "dir": [1, 0]},
        {"tip": [10, 50], "dir": [0, 1]},  # leader, unpaired
    ]
    spans = g.pair_arrowhead_spans(arrows)
    assert len(spans) == 1  # 200 pt cross-view pair capped out
    assert spans[0]["measured_span_pt"] == 50


# -- gating with fake engine -------------------------------------------------

def test_bound_symbol_label():
    res = g.ocr_glyph_labels(_page(), [_span()],
                             engine=_engine([(_BOX, "d1", 0.98)]))
    (label,) = res["labels"]
    assert label["status"] == "bound"
    assert label["symbol"] == "d1" and label["value"] is None
    assert label["confidence"] == 0.98 and label["span_id"] == "s1"
    assert res["clarifications"] == []


def test_bound_numeric_label():
    res = g.ocr_glyph_labels(_page(), [_span()],
                             engine=_engine([(_BOX, "42.5", 0.97)]))
    (label,) = res["labels"]
    assert label["status"] == "bound" and label["value"] == 42.5


def test_low_confidence_becomes_clarification_never_guess():
    res = g.ocr_glyph_labels(_page(), [_span()],
                             engine=_engine([(_BOX, "d1", 0.55)]))
    (label,) = res["labels"]
    assert label["status"] == "needs_clarification"
    assert label["symbol"] is None and label["value"] is None
    (clar,) = res["clarifications"]
    assert clar["reason"] == "low_ocr_confidence"
    assert clar["span_id"] == "s1" and clar["region_bbox_pt"]
    assert "d1" in clar["question"]


def test_ambiguous_rivals_become_clarification():
    res = g.ocr_glyph_labels(
        _page(), [_span()],
        engine=_engine([(_BOX, "d1", 0.98), (_BOX2, "d3", 0.98)]))
    assert res["labels"][0]["status"] == "needs_clarification"
    assert res["clarifications"][0]["reason"] == "ambiguous_candidates"


def test_no_candidate_and_unparseable_clarify():
    res = g.ocr_glyph_labels(_page(), [_span()], engine=_engine([]))
    assert res["clarifications"][0]["reason"] == "no_label_found_in_region"
    res = g.ocr_glyph_labels(_page(), [_span()],
                             engine=_engine([(_BOX, "二", 0.99)]))
    assert res["clarifications"][0]["reason"] == "label_unparseable"
    assert res["labels"][0]["value"] is None


def test_no_engine_clarifies_every_span(monkeypatch):
    monkeypatch.setattr(g, "_get_engine", lambda: None)
    res = g.ocr_glyph_labels(_page(), [_span()])
    assert res["engine"] is None
    assert res["clarifications"][0]["reason"] == "ocr_engine_unavailable"
    assert res["labels"][0]["status"] == "needs_clarification"


# -- real engine on held-out glyph sheet -------------------------------------

@pytest.mark.skipif(not HELD02.exists(), reason="held-out drawing not present")
def test_held02_glyph_labels_real_ocr():
    page = fitz.open(HELD02)[0]
    assert page.get_text("words", clip=fitz.Rect(200, 300, 405, 485)) == []
    spans = [
        {"id": "h_span", "tip1": [255.691, 325.551], "tip2": [280.3, 325.551]},
        {"id": "D_span", "tip1": [379.627, 330.996], "tip2": [379.627, 439.395]},
    ]
    res = g.ocr_glyph_labels(page, spans)
    by_id = {label["span_id"]: label for label in res["labels"]}
    assert by_id["h_span"]["status"] == "bound"
    assert by_id["h_span"]["symbol"] == "h"
    assert by_id["D_span"]["status"] == "bound"
    assert by_id["D_span"]["symbol"] == "D"
    assert all(label["confidence"] >= 0.8 for label in res["labels"])
