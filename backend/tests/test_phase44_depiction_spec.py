"""Phase 44: depiction isolation on multi-model datasheet pages,
label-span assignment per depiction, spec-table prose role guards.
Synthetic fixtures, varied values; gates unchanged."""
import pytest

from app.services.callout_classifier import classify_remaining_callouts
from app.services.dim_line_parser import (
    _isolate_depiction_groups, parse_vector_pdf_dimensions)


def _dim(value, span, vi):
    return {"value_mm": float(value), "measured_span_pt": float(span),
            "view_index": vi, "view_type": "front",
            "raw_text": str(value), "axis": "H"}


def _groups(dims):
    return {("front", None): {"view_type": "front",
                              "view_index": None, "dims": dims}}


_VIEWS = [{"view_type": "front", "bbox": [0, 0, 200, 200]},
          {"view_type": "front", "bbox": [300, 0, 500, 200]}]


def test_two_depictions_different_scales_isolated():
    dims = [_dim(60, 120, 0), _dim(25, 50, 0),      # scale 0.5
            _dim(90, 90, 1), _dim(35, 35, 1)]       # scale 1.0
    out = _isolate_depiction_groups(_groups(dims), _VIEWS)
    assert set(out) == {("front", 0), ("front", 1)}
    assert out[("front", 0)]["depiction_scale"] == pytest.approx(0.5)
    assert out[("front", 1)]["depiction_scale"] == pytest.approx(1.0)
    assert all(d.get("depiction_isolated") for d in dims)


def test_same_scale_depictions_stay_merged():
    dims = [_dim(60, 120, 0), _dim(25, 50, 0),
            _dim(45, 90, 1), _dim(20, 40, 1)]       # all scale 0.5
    out = _isolate_depiction_groups(_groups(dims), _VIEWS)
    assert set(out) == {("front", None)}


def test_overlapping_fragments_stay_merged():
    views = [{"view_type": "front", "bbox": [0, 0, 300, 200]},
             {"view_type": "front", "bbox": [100, 0, 400, 200]}]
    dims = [_dim(60, 120, 0), _dim(25, 50, 0),
            _dim(90, 90, 1), _dim(35, 35, 1)]
    out = _isolate_depiction_groups(_groups(dims), views)
    assert set(out) == {("front", None)}


def test_internally_inconsistent_depiction_stays_merged():
    dims = [_dim(60, 120, 0), _dim(25, 50, 0),
            _dim(90, 90, 1), _dim(35, 20, 1), _dim(50, 30, 1)]
    out = _isolate_depiction_groups(_groups(dims), _VIEWS)
    assert set(out) == {("front", None)}


def _word(cx, cy, text, h=8.0):
    w = max(10.0, len(text) * 5.0)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, text)


def test_multi_model_sheet_no_label_span_outliers():
    # Two front depictions side by side: left at 0.5 mm/pt
    # (60 over 120pt, 25 over 50pt), right at 1.0 mm/pt
    # (90 over 90pt, 35 over 35pt). Merged-by-type judging would
    # flag half the labels as scale outliers.
    arrows, words, thin = [], [], []
    specs = [(20, 140, 40, "60"), (20, 70, 90, "25"),
             (320, 410, 40, "90"), (320, 355, 90, "35")]
    for x1, x2, y, val in specs:
        arrows.append({"tip": [x1, y], "dir": [-1.0, 0.0],
                       "len_pt": 8.0})
        arrows.append({"tip": [x2, y], "dir": [1.0, 0.0],
                       "len_pt": 8.0})
        words.append(_word((x1 + x2) / 2, y, val))
        thin.append((x1, y, x2, y))
        thin.append((x1, y - 2, x1, y + 30))
        thin.append((x2, y - 2, x2, y + 30))
    sheet = {"arrowheads": arrows, "words": words,
             "views": [dict(v, circles=[]) for v in _VIEWS],
             "excluded_boxes": [], "units": "mm",
             "units_explicit": True, "thin_segs": thin}
    res = parse_vector_pdf_dimensions(sheet)
    dims = res["linear_dims"]
    assert len(dims) == 4
    assert not any(d.get("scale_outlier") for d in dims)
    assert not any("Label-span mismatch" in i
                   for i in res.get("issues") or [])
    scales = {round(d["mm_per_pt"], 3) for d in dims}
    assert scales == {0.5, 1.0}


def _classify(texts):
    return classify_remaining_callouts(
        [{"text": t, "bbox": [i * 200, 0, i * 200 + 80, 10]}
         for i, t in enumerate(texts)])


@pytest.mark.parametrize("text,kind", [
    ("[31.8] BC", "bolt_circle_dimension"),
    ("2.375 BC", "bolt_circle_dimension"),
    ("W = .625", "symbol_dimension"),
    ("101.60/4.000", "dual_unit_dimension"),
    ("[0.250 0 ]", "tolerance_callout"),
    ("40 +0.5 0", "tolerance_dimension"),
    ("0.10 - 0.30 mm", "range_dimension"),
    ("UNF 1/4-28", "thread_callout"),
    ("4 X M8 X 1.25-6H THRU UNLESS", "thread_callout"),
    ("M6 12 MIN", "thread_callout"),
    ("~22", "approximate_dimension"),
    ("R>75", "radius_callout"),
    (".031 SQUARE PINS", "descriptor_dimension"),
    ("(6plcs.)", "dimension_fragment"),
    ("LENGTHS UP TO .625 [15.88])", "conditional_dimension"),
    ("≥ 1.0 mm", "conditional_dimension"),
    ("approx. 62.5 x 18 mm", "approximate_dimension"),
    ("0.5 (STEP)", "descriptor_dimension"),
    ("For M6 > 50 mm", "conditional_dimension"),
])
def test_phase44_bound_roles(text, kind):
    r = _classify([text])
    assert not r["unclassified_callouts"], text
    assert r["bound_callouts"][0]["kind"] == kind


@pytest.mark.parametrize("text,cat", [
    ("6 μm", "spec_table_text"),
    ("0.3 μm/K", "spec_table_text"),
    ("≤ ± 1,5 μm", "spec_table_text"),
    ("Operation -30 °C ... +85 °C", "spec_table_text"),
    ("0 ...90 % r.H.", "spec_table_text"),
    ("<45 N", "spec_table_text"),
    ("0-3000 RPM", "spec_table_text"),
    ("Linearity 2)", "spec_table_text"),
    ("24 Axial play", "spec_table_text"),
    ("AB...M: M25x1,5", "spec_table_text"),
    ("XYZ2-ABg3.0", "catalog_meta"),
    ("CTRL2 24/5", "catalog_meta"),
    ("RE 40", "catalog_meta"),
    ("Springfield, Illinois 62701, USA", "catalog_meta"),
    ("Issue: 03/25", "title_block"),
    ("1.4301 (non-magn.)", "material_note"),
    ("[mm]", "spec_table_text"),
    ("PIN 3", "spec_table_text"),
])
def test_phase44_nongeometric_roles(text, cat):
    r = _classify([text])
    assert not r["unclassified_callouts"], text
    cats = [b.get("category")
            for b in r.get("non_geometric_callouts") or []]
    assert cat in cats


@pytest.mark.parametrize("text", [
    ".823",        # bare decimal: plausible dimension
    "L",           # lone symbol letter
    "s",           # lone letter
    "45",          # bare number
    "1274.51/9",   # unvalidated slash pair
    "B 40",        # symbol+value ambiguity
])
def test_phase44_refusals_stay_unclassified(text):
    r = _classify([text])
    assert [u["text"] for u in r["unclassified_callouts"]] == [text]
