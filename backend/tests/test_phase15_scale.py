"""Phase 15 worker B: scale calibration + label-span pairing.

Generic mechanisms, gates unchanged (±0.5% scale, ±0.1 mm + printed
rounding cross-check), never guess:
  - tolerance/deviation values bind to their nominal label and never
    pair as nominal spans;
  - detail/section scale annotations (2:1, 1:2) read at per-view
    factor relative to the sheet scale;
  - outlier re-pairing by span geometry: span swaps, chain-dimension
    splits, view-extent/circle re-binding;
  - cross-view consensus calibration: >=2 independent dims agreeing
    within the gates calibrate even when mis-paired dims outnumber
    them in a view; a single dimension alone still never calibrates.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.dim_line_parser import (
    _bind_tolerance_callouts, _consensus_scale, _detail_scale_factors,
    _parse_scale_annotations, parse_vector_pdf_dimensions)

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"


def _word(cx, cy, text, h=8.0):
    w = max(10.0, len(text) * 5.0)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, text)


def _h_dim(x1, x2, y, text):
    arrows = [{"tip": [x1, y], "dir": [-1.0, 0.0], "len_pt": 8.0},
              {"tip": [x2, y], "dir": [1.0, 0.0], "len_pt": 8.0}]
    return arrows, _word((x1 + x2) / 2, y, text)


def _v_dim(y1, y2, x, text, text_cx=None):
    arrows = [{"tip": [x, y1], "dir": [0.0, -1.0], "len_pt": 8.0},
              {"tip": [x, y2], "dir": [0.0, 1.0], "len_pt": 8.0}]
    return arrows, _word(text_cx if text_cx is not None else x,
                         (y1 + y2) / 2, text)


def _sheet(arrows, words, views=None, **kw):
    sheet = {"arrowheads": arrows, "words": words,
             "views": views or [], "excluded_boxes": [],
             "units": "mm", "units_explicit": True, "thin_segs": []}
    sheet.update(kw)
    return sheet


FRONT = {"view_type": "front", "bbox": [0.0, 0.0, 220.0, 220.0],
         "w": 220.0, "h": 220.0, "cx": 110.0, "cy": 110.0, "circles": []}
TOP = {"view_type": "top", "bbox": [0.0, 260.0, 220.0, 420.0],
       "w": 220.0, "h": 160.0, "cx": 110.0, "cy": 340.0, "circles": []}
DETAIL = {"view_type": "detail", "bbox": [320.0, 0.0, 420.0, 120.0],
          "w": 100.0, "h": 120.0, "cx": 370.0, "cy": 60.0, "circles": []}


def _dims_by_text(res):
    out = {}
    for d in res["linear_dims"]:
        out.setdefault(d["raw_text"], []).append(d)
    return out


# --- tolerance binding -------------------------------------------------

def test_tolerance_same_callout_binds_nominal():
    callouts = [{"text": "25±0.01", "bbox": [0, 0, 40, 8],
                 "cx": 20, "cy": 4}]
    out = _bind_tolerance_callouts(callouts)
    assert len(out) == 1
    assert out[0]["text"] == "25"
    assert out[0]["tolerance"]["plus"] == pytest.approx(0.01)


def test_tolerance_stacked_deviation_binds_and_drops():
    # Rotated stacked text: '0.01' above '25±' (fair3 V-block form).
    callouts = [
        {"text": "0.01", "bbox": [319, 237, 329, 251],
         "cx": 324, "cy": 244},
        {"text": "25±", "bbox": [319, 249, 329, 263],
         "cx": 324, "cy": 256},
        {"text": "45", "bbox": [331, 246, 340, 254],
         "cx": 335, "cy": 250},
    ]
    out = _bind_tolerance_callouts(callouts)
    texts = [c["text"] for c in out]
    assert "0.01" not in texts
    nom = next(c for c in out if c["text"] == "25")
    assert nom["tolerance"]["plus"] == pytest.approx(0.01)
    assert "45" in texts


def test_standalone_deviation_never_pairs():
    callouts = [{"text": "±0.01", "bbox": [0, 0, 30, 8],
                 "cx": 15, "cy": 4}]
    out = _bind_tolerance_callouts(callouts)
    assert out[0].get("tolerance_only") is True


def test_tolerance_label_pairs_nominal_span_not_deviation():
    # Scale 0.5: 45 over 90 pt, 25±0.01 over 50 pt, 20 over 40 pt.
    arrows, words = [], []
    for args in [(20, 110, 30, "45"), (20, 70, 70, "25±0.01"),
                 (20, 60, 110, "20")]:
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    dims = _dims_by_text(res)
    assert "0.01" not in dims
    assert dims["25"][0]["tolerance"]["plus"] == pytest.approx(0.01)
    assert dims["25"][0]["measured_span_pt"] == pytest.approx(50.0)
    assert res["scale_calibrated"] is True
    assert res["mm_per_pt"] == pytest.approx(0.5)


# --- scale annotations ---------------------------------------------------

def test_parse_scale_annotations_forms():
    words = [_word(50, 10, "SCALE:"), _word(85, 10, "1:1"),
             _word(340, 10, "A-A"), _word(365, 10, "("),
             _word(375, 10, "2"), _word(383, 10, ":"),
             _word(391, 10, "1"), _word(399, 10, ")"),
             _word(50, 40, "DETAIL"), _word(85, 40, "B"),
             _word(110, 40, "(1:2)"),
             _word(50, 70, "12:30")]  # bare ratio: not an annotation
    anns = _parse_scale_annotations(words)
    kinds = {(a["kind"], a["ratio"]) for a in anns}
    assert ("sheet", 1.0) in kinds
    assert ("section", 2.0) in kinds
    assert ("detail", 0.5) in kinds
    assert len(anns) == 3
    factors = _detail_scale_factors(anns)
    assert sorted(f["factor"] for f in factors) == [0.5, 2.0]


def test_detail_factor_relative_to_sheet_scale():
    # Sheet 2:1 and section A-A (2:1): factor 1, explains nothing.
    words = [_word(50, 10, "SCALE:"), _word(85, 10, "2:1"),
             _word(340, 10, "A-A"), _word(375, 10, "(2:1)")]
    anns = _parse_scale_annotations(words)
    assert _detail_scale_factors(anns) == []


def test_detail_annotation_dim_reads_at_factor():
    # Main scale 0.5 (50/100, 40/80). Detail dim '10' over 40 pt
    # reads 0.25 mm/pt = main/2 under a DETAIL (2:1) annotation.
    arrows, words = [], []
    for args in [(20, 120, 30, "50"), (20, 100, 70, "40")]:
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    a, w = _h_dim(330, 370, 60, "10")
    arrows += a
    words.append(w)
    words += [_word(345, 15, "DETAIL"), _word(378, 15, "A"),
              _word(405, 15, "(2:1)"), _word(60, 200, "SCALE:"),
              _word(95, 200, "1:1")]
    res = parse_vector_pdf_dimensions(
        _sheet(arrows, words, [FRONT, DETAIL]))
    assert res["scale_calibrated"] is True
    assert res["mm_per_pt"] == pytest.approx(0.5)
    detail_dim = _dims_by_text(res)["10"][0]
    assert detail_dim["detail_scale_factor"] == pytest.approx(2.0)
    assert detail_dim["scale_outlier"] is False
    assert detail_dim["mm_per_pt"] == pytest.approx(0.25)
    assert not any("10" in i and "outlier" in i for i in res["issues"])


def test_ratio_alone_without_annotation_stays_outlier():
    # Same geometry, no annotation: the half-scale dim is an outlier,
    # never explained away by its ratio alone.
    arrows, words = [], []
    for args in [(20, 120, 30, "50"), (20, 100, 70, "40"),
                 (20, 100, 110, "30")]:
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    a, w = _h_dim(20, 60, 150, "10")  # 10 over 40 pt = 0.25 mm/pt
    arrows += a
    words.append(w)
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    dim = _dims_by_text(res)["10"][0]
    assert dim["scale_outlier"] is True
    assert "detail_scale_factor" not in dim


# --- consensus calibration ----------------------------------------------

def test_consensus_calibrates_despite_outlier_majority():
    # 3 dims at 0.5, 4 mis-paired dims at unrelated ratios, one view.
    arrows, words = [], []
    for args in [(20, 120, 20, "50"), (20, 100, 50, "40"),
                 (20, 80, 80, "30"),
                 (20, 120, 110, "90"), (20, 60, 140, "35"),
                 (20, 140, 170, "20"), (20, 50, 200, "45")]:
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    assert res["scale_calibrated"] is True
    assert res["mm_per_pt"] == pytest.approx(0.5)
    assert res["scale_consensus"]["n_independent"] >= 3
    outliers = [d for d in res["linear_dims"] if d["scale_outlier"]]
    assert len(outliers) == 4  # flagged, not dropped, not silent


def test_consensus_cross_view_small_groups():
    # Front: 14 over 28 pt (0.5) + bogus 6 over 46 pt; side/top
    # single 1.5 over 3 pt... use 15 over 30 pt in top view.
    arrows, words = [], []
    a, w = _v_dim(20, 48, 30, "14", text_cx=18)
    arrows += a
    words.append(w)
    a, w = _v_dim(80, 126, 30, "6", text_cx=18)
    arrows += a
    words.append(w)
    a, w = _h_dim(20, 50, 300, "15")
    arrows += a
    words.append(w)
    res = parse_vector_pdf_dimensions(_sheet(arrows, words,
                                             [FRONT, TOP]))
    assert res["scale_calibrated"] is True
    assert res["mm_per_pt"] == pytest.approx(0.5)
    assert _dims_by_text(res)["6"][0]["scale_outlier"] is True


def test_single_dim_still_never_calibrates():
    arrows, words = _h_dim(20, 120, 30, "50")
    res = parse_vector_pdf_dimensions(_sheet(arrows, [words], [FRONT]))
    assert res["scale_calibrated"] is False


def test_tied_scales_do_not_calibrate_by_consensus():
    # Two dims at 0.5 in front, two at 1.0 in detail: consensus tie
    # is ambiguity; per-view logic still calibrates front as primary.
    arrows, words = [], []
    for args in [(20, 120, 30, "50"), (20, 100, 70, "40")]:
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    for args in [(330, 380, 30, "50"), (330, 370, 70, "40")]:
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    res = parse_vector_pdf_dimensions(
        _sheet(arrows, words, [FRONT, DETAIL]))
    assert res["scale_consensus"] is None
    assert res["per_view_scale"]["detail"]["mm_per_pt"] == \
        pytest.approx(1.0)
    assert res["scale_calibrated"] is True


def test_consensus_helper_requires_independence():
    dup = {"value_mm": 50.0, "measured_span_pt": 100.0,
           "raw_text": "50", "unit": "mm", "bbox": [0, 0, 10, 8],
           "tip1": [0, 0], "tip2": [100, 0]}
    assert _consensus_scale([dict(dup), dict(dup)]) is None


# --- span-geometry re-pairing -------------------------------------------

def test_span_swap_repairs_crossed_labels():
    # Scale 0.5 proven by 20/40 and 30/60; 45 sits on the 50 pt span
    # and 25 on the 90 pt span (crossed pairing).
    arrows, words = [], []
    for args in [(20, 60, 20, "20"), (20, 80, 50, "30")]:
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    a, _w = _h_dim(20, 70, 90, "x")
    arrows += a
    words.append(_word(45, 90, "45"))
    a, _w = _h_dim(20, 110, 130, "x")
    arrows += a
    words.append(_word(65, 130, "25"))
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    dims = _dims_by_text(res)
    assert dims["45"][0]["measured_span_pt"] == pytest.approx(90.0)
    assert dims["25"][0]["measured_span_pt"] == pytest.approx(50.0)
    assert not any(d["scale_outlier"] for d in res["linear_dims"])
    assert res["scale_calibrated"] is True


def test_chain_dimension_split():
    # Scale 0.5; chain 3.7+6+3=12.7 over one 25.4 pt span, labels
    # stacked along the line; only the 6 label got the arrow pair.
    arrows, words = [], []
    for args in [(20, 120, 20, "50"), (20, 100, 50, "40")]:
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    a, _w = _v_dim(80, 105.4, 60, "x")
    arrows += a
    words.append(_word(48, 83.7, "3.7"))
    words.append(_word(48, 93.4, "6"))
    words.append(_word(48, 102.4, "3"))
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    dims = _dims_by_text(res)
    chain = [dims[t][0] for t in ("3.7", "6", "3")]
    assert all(d["chain_split"] for d in chain)
    # Exactly one chain member is independent scale evidence.
    assert sum(1 for d in chain if d.get("derived_span")) == 2
    assert not any(d["scale_outlier"] for d in res["linear_dims"])
    assert res["scale_calibrated"] is True
    assert res["mm_per_pt"] == pytest.approx(0.5)


def test_extent_repair_for_cross_paired_od():
    # Main scale 0.5; top view is 100x100 pt; '50' label cross-paired
    # to a 68 pt diagonal inside it rebinds to the view extent.
    arrows, words = [], []
    for args in [(20, 120, 20, "50"), (20, 100, 50, "40"),
                 (20, 80, 80, "30")]:
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    top = {"view_type": "top", "bbox": [320.0, 20.0, 420.0, 120.0],
           "w": 100.0, "h": 100.0, "cx": 370.0, "cy": 70.0,
           "circles": []}
    arrows += [{"tip": [345.0, 45.0], "dir": [-0.707, -0.707],
                "len_pt": 8.0},
               {"tip": [393.0, 93.0], "dir": [0.707, 0.707],
                "len_pt": 8.0}]
    words.append(_word(370, 70, "50"))
    res = parse_vector_pdf_dimensions(_sheet(arrows, words,
                                             [FRONT, top]))
    od = [d for d in res["linear_dims"]
          if d["raw_text"] == "50" and d.get("bound_to") == "view_extent"]
    assert len(od) == 1
    assert od[0]["measured_span_pt"] == pytest.approx(100.0)
    assert od[0]["scale_outlier"] is False
    assert res["scale_calibrated"] is True


def test_single_dim_extent_label_corroboration():
    # One arrow dim (50 over 100 pt) + unconsumed overall label '110'
    # matching the front view width 220 pt at the same scale, units
    # explicit: independent label/geometry corroboration.
    arrows, w = _h_dim(20, 120, 30, "50")
    words = [w, _word(110, 235, "110")]
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    assert res["scale_calibrated"] is True
    assert res["mm_per_pt"] == pytest.approx(0.5)


def test_single_dim_extent_label_needs_explicit_units():
    arrows, w = _h_dim(20, 120, 30, "50")
    words = [w, _word(110, 235, "110")]
    res = parse_vector_pdf_dimensions(
        _sheet(arrows, words, [FRONT], units=None,
               units_explicit=False))
    assert res["scale_calibrated"] is False


# --- fair3 probes ---------------------------------------------------------

def _fair3_parse(name):
    path = FAIR3 / name
    if not path.is_file():
        pytest.skip(f"{name} absent")
    from app.services.sheet_segmenter import segment_pdf_sheet
    sheet = segment_pdf_sheet(path)
    return sheet, parse_vector_pdf_dimensions(sheet, pdf_path=path)


@pytest.mark.parametrize("name,scale", [
    ("FAIR3_B01.pdf", 1.714531),   # 03 iso bracket, consensus
    ("FAIR3_C04.pdf", 0.352778),   # 08 dual-unit + extent re-pair
    ("FAIR3_C05.pdf", 0.176595),   # 09 heatsink, chain split
    ("FAIR3_D03.pdf", 0.707214),   # 13 V-block, tolerance + swap
    ("FAIR3_D04.pdf", 0.449371),   # 14 bushing, cross-view consensus
])
def test_fair3_scale_blockers_calibrate(name, scale):
    _sheet_, res = _fair3_parse(name)
    assert res["scale_calibrated"] is True
    assert res["mm_per_pt"] == pytest.approx(scale, rel=0.005)
    assert res["scale_residual_rel"] <= 0.005


def test_fair3_13_tolerance_never_a_dim():
    _sheet_, res = _fair3_parse("FAIR3_D03.pdf")
    assert not any(d["raw_text"] == "0.01"
                   for d in res["linear_dims"])
    tol_dims = [d for d in res["linear_dims"] if d.get("tolerance")]
    assert tol_dims and all(
        d["tolerance"]["plus"] == pytest.approx(0.01)
        for d in tol_dims)


def test_fair3_09_chain_labels_consumed_no_outlier():
    _sheet_, res = _fair3_parse("FAIR3_C05.pdf")
    texts = {d["raw_text"] for d in res["linear_dims"]}
    assert {"3.7", "6", "3"} <= texts
    assert not any(d["scale_outlier"] for d in res["linear_dims"])
    assert not any("outlier" in i for i in res["issues"])
    # A-A (2:1) on a 2:1 sheet is factor 1: no detail explanation.
    assert not any(d.get("detail_scale_factor")
                   for d in res["linear_dims"])
    anns = {(a["kind"], a["ratio"])
            for a in res["scale_annotations"]}
    assert ("sheet", 2.0) in anns and ("section", 2.0) in anns
