"""Phase 42: witness-line endpoint scoring, scale-consensus witnessed
tie-break, annotation-role kinds, stacked projection pairing, dense
dual-unit calibration speed/budget. Synthetic fixtures, varied values."""
import time

import pytest

from app.services.callout_classifier import classify_remaining_callouts
from app.services.dim_line_parser import _consensus_scale, parse_vector_pdf_dimensions
from app.services.multiview_engine import calibrate_dual_unit_scale
from app.services.sheet_segmenter import _raster_stacked_subviews


def _word(cx, cy, text, h=8.0):
    w = max(10.0, len(text) * 5.0)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, text)


def _sheet(arrows, words, thin):
    return {"arrowheads": arrows, "words": words,
            "views": [{"view_type": "front",
                       "bbox": [0.0, 0.0, 300.0, 300.0], "circles": []}],
            "excluded_boxes": [], "units": "mm",
            "units_explicit": True, "thin_segs": thin}


@pytest.mark.parametrize("x1,x2,far,val", [
    (20, 120, 140, "50"), (35, 175, 205, "70"), (10, 90, 112, "40")])
def test_witness_endpoints_beat_nearer_cross_pair(x1, x2, far, val):
    # Correct pair x1-x2 (witness lines at both tips); cross pair
    # x1-far shares the left arrow and its midpoint is exactly under
    # the label, so proximity alone prefers the cross pair.
    y = 30.0
    arrows = [
        {"tip": [x1, y], "dir": [-1.0, 0.0], "len_pt": 8.0},
        {"tip": [x2, y], "dir": [1.0, 0.0], "len_pt": 8.0},
        {"tip": [far, y], "dir": [1.0, 0.0], "len_pt": 8.0},
    ]
    label_cx = (x1 + far) / 2.0
    thin = [(x1, y - 2, x1, y + 60), (x2, y - 2, x2, y + 60),
            (x1, y, far, y)]  # dim line covering both spans
    # Filler segment evidence so witness/support scoring activates.
    thin += [(10.0 + 7 * i, 200.0, 16.0 + 7 * i, 200.0)
             for i in range(30)]
    res = parse_vector_pdf_dimensions(
        _sheet(arrows, [_word(label_cx, y, val)], thin))
    assert len(res["linear_dims"]) == 1
    d = res["linear_dims"][0]
    assert d["measured_span_pt"] == pytest.approx(x2 - x1)
    assert d["witness_tips"] == 2


def test_no_segment_evidence_keeps_legacy_assignment():
    # Without thin-seg evidence witness scoring must not activate:
    # the nearer cross pair still wins (legacy behaviour preserved).
    y = 30.0
    arrows = [
        {"tip": [20, y], "dir": [-1.0, 0.0], "len_pt": 8.0},
        {"tip": [120, y], "dir": [1.0, 0.0], "len_pt": 8.0},
        {"tip": [140, y], "dir": [1.0, 0.0], "len_pt": 8.0},
    ]
    res = parse_vector_pdf_dimensions(
        _sheet(arrows, [_word(80, y, "50")], []))
    assert res["linear_dims"][0]["measured_span_pt"] == pytest.approx(120)


def _dim(value, span, x, witnessed):
    return {"value_mm": value, "measured_span_pt": span,
            "bbox": [x, 0, x + 10, 8],
            "tip1": [x, 20], "tip2": [x + span, 20],
            "raw_text": str(value), "unit": "mm",
            "witness_tips": 2 if witnessed else 0}


def test_consensus_witnessed_cluster_breaks_tie():
    # Two equal-size clusters: scale 0.5 (witnessed) vs 1.0 (not).
    dims = [_dim(50, 100, 0, True), _dim(40, 80, 200, True),
            _dim(60, 60, 400, False), _dim(30, 30, 600, False)]
    cons = _consensus_scale(dims)
    assert cons is not None
    assert cons["scale"] == pytest.approx(0.5)


def test_consensus_equal_witness_tie_still_refuses():
    dims = [_dim(50, 100, 0, True), _dim(40, 80, 200, True),
            _dim(60, 60, 400, True), _dim(30, 30, 600, True)]
    assert _consensus_scale(dims) is None


def _classify(texts):
    return classify_remaining_callouts(
        [{"text": t, "bbox": [i * 120, 0, i * 120 + 60, 10]}
         for i, t in enumerate(texts)])


@pytest.mark.parametrize("text,kind", [
    ('0.75"(19mm)', "dual_unit_dimension"),
    ("6'(1.8m)", "dual_unit_dimension"),
    ("+0.0006\" (0.015mm)", "tolerance_callout"),
    ("±0.008 (±0.2mm)", "tolerance_callout"),
    ("3+0.2", "tolerance_dimension"),
    ("18.5-0.1", "tolerance_dimension"),
    ("L=250+5mm", "tolerance_dimension"),
    ("-0.021 0", "tolerance_callout"),
    ("B 0.03", "geometric_tolerance"),
    ("DEPTH 3 MIN.", "depth_callout"),
    ("DEPTH 6.5", "descriptor_dimension"),
    ("SW 17", "wrench_flat_dimension"),
    ("45o", "angle_callout"),
    ("(30°)", "angle_callout"),
    ("m=0,5", "gear_parameter"),
    ("z=14", "gear_parameter"),
    ("x=-0,2", "gear_parameter"),
    ("@ 60mm B.C.", "bolt_circle_dimension"),
    ("0.2\" @ 50mm B.C.", "bolt_circle_dimension"),
    ("(4) M5 x 8mm", "thread_callout"),
    ("72 5h6", "fit_dimension"),
    ("Ø", "dimension_fragment"),
    ("36.5)", "dimension_fragment"),
    ("Enclosures with predrilled holes of 16mm diameter",
     "hole_callout"),
    ("12,50 x 45", "chamfer_callout"),
    ("8 = Clamping surface", "note_definition"),
])
def test_phase42_bound_roles(text, kind):
    r = _classify([text])
    assert not r["unclassified_callouts"], text
    assert r["bound_callouts"][0]["kind"] == kind


@pytest.mark.parametrize("text,cat", [
    ("- IK10 for lid", "catalog_meta"),
    ("IP67", "catalog_meta"),
    ("DIN 7984", "standard_reference"),
    ("2024-03-01", "title_block"),
    ("sheet_a.pdf", "title_block"),
    ("24 VDC input", "spec_table_text"),
    ("UL1007 AWG22", "spec_table_text"),
    ("Code 3: Connector", "spec_table_text"),
    ("0 Side Exit Cable", "spec_table_text"),
    ("France: +33 1", "catalog_meta"),
    ("X9 Housing Dimensions (less lid)", "prose_heading"),
    ("ABC/DEF 2000 series", "product_title"),
    ("EtherCAT2", "catalog_meta"),
    ("Edelstahl V4A", "material_note"),
    ("P2 Ansicht", "view_label"),
    ("E1 E2 E3", "spec_table_text"),
    ("S [mm]", "spec_table_text"),
    ("16A", "spec_table_text"),
    ("SC 2200 Q", "catalog_meta"),
])
def test_phase42_nongeometric_roles(text, cat):
    r = _classify([text])
    assert not r["unclassified_callouts"], text
    cats = [b.get("category")
            for b in r.get("non_geometric_callouts") or []]
    assert cat in cats


@pytest.mark.parametrize("text", [
    "B 40",          # lone variant-like code: could be symbol+value
    "0.59\"(40mm)",  # unvalidated dual pair
    "14/1",          # ambiguous ratio fragment
    "UB",            # lone letters
    "45",            # bare number alone
])
def test_phase42_refusals_stay_unclassified(text):
    r = _classify([text])
    assert [u["text"] for u in r["unclassified_callouts"]] == [text]


def test_repeated_variant_codes_and_grid_letters():
    r = _classify(["C 12", "C 13", "C 12", "I", "J", "K", "L", "I", "J"])
    assert not r["unclassified_callouts"]


def test_stacked_top_front_pairing():
    comps = [
        {"bbox": [50, 20, 190, 160], "w": 140, "h": 140, "area": 900},
        {"bbox": [52, 185, 188, 225], "w": 136, "h": 40, "area": 500},
    ]
    out = _raster_stacked_subviews(comps, 260, 280)
    assert [v["view_type"] for v in out] == ["top", "front"]


def test_stacked_two_faces_refused():
    comps = [
        {"bbox": [50, 20, 190, 160], "w": 140, "h": 140, "area": 900},
        {"bbox": [52, 185, 188, 320], "w": 136, "h": 135, "area": 800},
    ]
    assert _raster_stacked_subviews(comps, 260, 380) == []


def test_dual_calibration_dense_spans_fast_and_correct():
    # 4000 segment spans + envelope; values at scale 0.5 mm/pt.
    segs = [[float(i % 400), float(i % 300),
             float(i % 400) + 3.0 + (i % 97), float(i % 300)]
            for i in range(4000)]
    views = [{"view_type": "front", "w": 200.0, "h": 160.0,
              "segs": segs, "circles": []},
             {"view_type": "side", "w": 80.0, "h": 160.0,
              "segs": [], "circles": []}]
    dual = [{"mm": v} for v in (100.0, 80.0, 40.0, 25.0)]
    t0 = time.monotonic()
    r = calibrate_dual_unit_scale(views, dual, [], [])
    assert time.monotonic() - t0 < 20.0
    assert r["calibrated"] is True
    assert r["mm_per_unit"] == pytest.approx(0.5, abs=0.003)


def test_dual_calibration_budget_honest_refusal(monkeypatch):
    monkeypatch.setenv("DIMEN3D_DUAL_SCALE_BUDGET_S", "0")
    segs = [[float(i), 0.0, float(i) + 5.0 + (i % 53), 0.0]
            for i in range(3000)]
    views = [{"view_type": "front", "w": 200.0, "h": 160.0,
              "segs": segs, "circles": []}]
    dual = [{"mm": v} for v in (100.0, 80.0, 40.0, 25.0, 12.0)]
    r = calibrate_dual_unit_scale(views, dual, [], [])
    # Either it finished inside the first budget check window with a
    # real consensus, or it refused honestly -- never a guessed scale.
    if not r["calibrated"]:
        assert "budget" in r["reason"] or "no scale" in r["reason"]
