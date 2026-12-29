"""Phase 15 worker D: thickness/envelope + glyph/dual-unit label binding.

Generic only.  Brackets/Ø may be drawn glyphs while the numbers are
extractable text stacked as a dual-unit pair outside a short span;
that text binds before OCR.  Stock callouts may be fraction-inch.
Ambiguous evidence stays a clarification -- nothing is guessed.
"""
import sys
from pathlib import Path

import fitz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services import glyph_label_ocr as g
from app.services.multiview_engine import (
    analyze_multiview, consolidate_bound_dimension_clarifications as cons_bd)


def _geom(views, texts=None):
    return {"source_type": "pdf",
            "texts": [{"text": t, "x": 0, "y": 0} for t in (texts or [])],
            "circles": [],
            "counts": {"lines": 100, "hidden_lines": 0, "section_lines": 0},
            "bbox": None, "view_regions": [],
            "detected_views_hint": views,
            "image_width_px": 1600, "image_height_px": 1200}


def _view(vt, x, y, w, h):
    return {"view_type": vt, "detection_source": "layout_region",
            "bounds": {"x": x, "y": y, "w": w, "h": h}, "confidence": 0.8}


def _dim(value, kind="unknown", unit="mm", raw=None, **extra):
    d = {"kind": kind, "value": value, "unit": unit,
         "raw_text": raw if raw is not None else f"{value:g}",
         "confidence": 0.95}
    d.update(extra)
    return d


def _page_with_texts(items):
    doc = fitz.open()
    page = doc.new_page(width=800, height=600)
    for text, (x, y) in items:
        page.insert_text((x, y), text, fontsize=12)
    return page


# --- glyph label parsing -------------------------------------------------

def test_parse_fit_diameter_and_unit_suffix():
    p = g.parse_glyph_label("Φ63H7")
    assert p["kind"] == "diameter" and p["value"] == 63.0
    assert p["alt_interpretation"] == "fit H7"
    p = g.parse_glyph_label("8.0mm")
    assert (p["kind"], p["value"], p["unit"]) == ("linear", 8.0, "mm")
    p = g.parse_glyph_label("0.31in")
    assert (p["value"], p["unit"]) == (0.31, "in")
    # Bare number: unit is the sheet's, not silently mm.
    assert g.parse_glyph_label("12.70")["unit"] is None
    assert g.parse_glyph_label("[12.70]")["value"] == 12.70


# --- extractable-text-first binding --------------------------------------

def test_stacked_dual_pair_outside_short_span_binds_from_text():
    # Thickness span 18 pt; stacked [mm]/inch label well past the arrow.
    page = _page_with_texts([("6.35", (640, 245)), (".250", (640, 260))])
    span = {"id": "s1", "tip1": [591, 248], "tip2": [573, 248]}
    bound = g.bind_extractable_text_label(page, span)
    assert bound is not None and bound["status"] == "bound"
    assert bound["value"] == 6.35 and bound["unit"] == "mm"
    assert bound["source"] == "extractable_text"
    assert bound["dual_pair"]["inch_text"] == ".250"
    # And through the public API it binds without any OCR engine.
    res = g.ocr_glyph_labels(page, [span], engine=lambda img, use_cls=False: ([], None))
    assert res["labels"][0]["status"] == "bound"
    assert res["clarifications"] == []


def test_stacked_pair_failing_25_4_ratio_never_binds():
    page = _page_with_texts([("6.35", (640, 245)), (".500", (640, 260))])
    span = {"tip1": [591, 248], "tip2": [573, 248]}
    # Two rival singles at similar proximity: ambiguous, no bind.
    assert g.bind_extractable_text_label(page, span) is None


def test_single_offset_label_binds_unique_winner():
    # Rotated thickness label above a short vertical span.
    page = _page_with_texts([("25±0.01", (336, 255))])
    span = {"tip1": [345, 287], "tip2": [345, 275]}
    bound = g.bind_extractable_text_label(page, span)
    assert bound is not None and bound["value"] == 25.0
    assert bound["tolerance"] == 0.01


def test_fit_diameter_text_beats_neighbour_by_proximity():
    page = _page_with_texts([("Ø230", (264, 247)), ("Ø63H7", (262, 258))])
    span = {"tip1": [257, 259], "tip2": [289, 259]}
    bound = g.bind_extractable_text_label(page, span)
    assert bound is not None and bound["kind"] == "diameter"
    assert bound["value"] == 63.0


def test_stacked_neighbour_labels_each_bind_own_span():
    # Ø230 line above Ø63H7 line; each label sits in the other's band.
    page = _page_with_texts([("Ø230", (264, 247)), ("Ø63H7", (262, 258)),
                             ("25", (336, 255))])
    spans = [{"id": "big", "tip1": [216, 248], "tip2": [330, 248]},
             {"id": "small", "tip1": [257, 259], "tip2": [289, 259]}]
    res = g.ocr_glyph_labels(
        page, spans, engine=lambda img, use_cls=False: ([], None))
    by_id = {label["span_id"]: label for label in res["labels"]}
    assert by_id["big"]["status"] == "bound"
    assert by_id["big"]["value"] == 230.0
    assert by_id["small"]["status"] == "bound"
    assert by_id["small"]["value"] == 63.0


def test_no_text_in_band_falls_through_to_ocr_clarification():
    page = _page_with_texts([("47.63", (390, 405))])
    span = {"id": "diag", "tip1": [273, 318], "tip2": [178, 379]}
    assert g.bind_extractable_text_label(page, span) is None


def test_symbol_text_never_binds_from_text_layer():
    page = _page_with_texts([("D", (240, 150))])
    span = {"tip1": [230, 145], "tip2": [300, 145]}
    assert g.bind_extractable_text_label(page, span) is None


def test_short_span_label_region_reaches_outside_label():
    r = g.label_region_for_span({"tip1": [591, 248], "tip2": [573, 248]})
    assert r["bbox_pt"][2] >= 640  # band covers the outside label zone
    # Long spans keep the midpoint cap.
    r = g.label_region_for_span({"tip1": [100, 100], "tip2": [300, 100]})
    assert r["bbox_pt"] == [155.0, 83.0, 245.0, 117.0]


# --- stock-thickness descriptors -----------------------------------------

def test_fraction_inch_thick_title_tags_stock():
    views = [_view("top", 100, 100, 600, 600)]
    dims = [_dim(55.88, kind="length"), _dim(55.88, kind="width")]
    mv = analyze_multiview(
        _geom(views, texts=['Hub (1.125" Bearing Pilot, 1/4" Thick)']),
        dims)
    assert mv["envelope_tagging"]["stock_thickness"]["value_mm"] == 6.35


def test_mixed_fraction_and_bracket_dual_stock():
    views = [_view("top", 100, 100, 600, 400)]
    dims = [_dim(120, kind="length"), _dim(80, kind="width")]
    mv = analyze_multiview(
        _geom(views, texts=["thickness 6.35 [.250]"]), dims,
        default_unit="in")
    # Bracket pair validates at 25.4: mm side known despite in default.
    assert mv["envelope_tagging"]["stock_thickness"]["value_mm"] == 6.35
    mv = analyze_multiview(
        _geom(views, texts=['1-1/2" thick']), dims)
    assert mv["envelope_tagging"]["stock_thickness"]["value_mm"] == 38.1


def test_stock_not_equated_with_height_when_step_candidate():
    # Stepped hub: stock 6.35 but a corroborated 12.70 candidate may be
    # overall height -- height stays untagged, stock stays tagged.
    views = [_view("top", 100, 100, 600, 600)]
    dims = [_dim(55.88, kind="length"), _dim(55.88, kind="width"),
            _dim(12.70, kind="dual_unit_dimension", raw="12.70/.500")]
    mv = analyze_multiview(
        _geom(views, texts=['1/4" Thick']), dims)
    env = mv["envelope_tagging"]
    assert env["stock_thickness"]["value_mm"] == 6.35
    assert env["tags"]["height"] is None or \
        env["tags"]["height"]["value_mm"] != 6.35


def test_flat_plate_stock_still_tags_height():
    views = [_view("top", 100, 100, 600, 400)]
    dims = [_dim(120, kind="length"), _dim(80, kind="width")]
    mv = analyze_multiview(
        _geom(views, texts=['.250" thick']), dims)
    assert mv["envelope_tagging"]["tags"]["height"]["value_mm"] == 6.35


# --- bound-dimension echo consolidation ----------------------------------

def test_bound_echoes_fold_into_one_question():
    items = [
        "Units assumed in — confirm?",
        "Bound dimension '8MM' (explicit_unit_dimension, 8 mm) is not "
        "modeled within ±0.1 mm — confirm/model this feature before VERIFIED.",
        "Bound dimension '11.229' (limit_dimension, 285.217 mm) is not "
        "modeled within ±0.1 mm — confirm/model this feature before VERIFIED.",
        "8 unclassified annotation(s) require engineer review: 'x'.",
    ]
    out = cons_bd(items)
    assert len(out) == 3
    assert "8MM" in out[1] and "11.229" in out[1]
    assert "VERIFIED is blocked" in out[1]
    assert out[0] == items[0] and out[2] == items[3]


def test_lone_bound_echo_unchanged_and_aggregate_deduped():
    lone = ["Bound dimension '8MM' (explicit_unit_dimension, 8 mm) is "
            "not modeled within ±0.1 mm — confirm."]
    assert cons_bd(lone) == lone
    agg = ["6 bound dimension(s) not modeled (no solid built): "
           "'4\"' (101.6 mm), '6\"' (152.4 mm), '8\"' (203.2 mm), "
           "'4\"' (101.6 mm), '6\"' (152.4 mm), '8\"' (203.2 mm)."]
    out = cons_bd(agg)
    assert len(out) == 1 and out[0].startswith("3 distinct")
    assert out[0].count("101.6") == 1
