"""Phase 12 dim_line_parser: dual-unit dim-line parsing, explicit-suffix
labels, open-V arrowhead recovery, limit pairs, ordinate fallback,
diagonal cross-view guard, glyph dual binding. Synthetic sheets plus
fair held-out calibration regressions (skipped when drawings absent)."""
import math
from pathlib import Path

import pytest

from app.services.dim_line_parser import parse_vector_pdf_dimensions

FAIR = Path(__file__).resolve().parents[2] / "benchmark" / "real" / \
    "fair-heldout-drawings" / "drawings"


def _word(cx, cy, text, w=None, h=10.0):
    w = w if w is not None else max(12.0, len(text) * 6.0)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, text)


def _h_arrows(x1, x2, y):
    return [
        {"tip": [x1, y], "dir": [-1.0, 0.0], "len_pt": 8.0},
        {"tip": [x2, y], "dir": [1.0, 0.0], "len_pt": 8.0},
    ]


def _sheet(arrows, words, units="in", views=None, thin_segs=None, **kw):
    sheet = {
        "arrowheads": arrows,
        "words": words,
        "views": views if views is not None else [
            {"view_type": "front", "bbox": [0.0, 0.0, 400.0, 400.0],
             "circles": []}],
        "excluded_boxes": [],
        "units": units,
        "units_explicit": True,
        "thin_segs": thin_segs or [],
    }
    sheet.update(kw)
    return sheet


def test_stacked_dual_pairs_one_dim_each_inch_primary():
    # Inch-primary sheet, mm value stacked over inch value (scale
    # 0.2352 mm/pt): neither side may spawn its own dim, and the mm
    # side must never be converted as inches.
    arrows, words = [], []
    # 19.59 mm / .771 in over 83.3 pt; 25.40 / 1.000 over 108 pt
    arrows += _h_arrows(20, 103.3, 50)
    words += [_word(61, 42, "19.59"), _word(61, 54, ".771")]
    arrows += _h_arrows(20, 128, 110)
    words += [_word(74, 102, "25.40"), _word(74, 114, "1.000")]
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, units="in"))
    assert len(res["linear_dims"]) == 2
    by_raw = {d["raw_text"]: d for d in res["linear_dims"]}
    d = by_raw[".771"]
    assert d["value_mm"] == pytest.approx(0.771 * 25.4)
    assert d["unit"] == "in"
    assert d["dual"] is True
    assert d["secondary_value"] == pytest.approx(19.59)
    assert d["secondary_unit"] == "mm"
    assert by_raw["1.000"]["value_mm"] == pytest.approx(25.4)
    assert res["scale_calibrated"] is True
    assert res["mm_per_pt"] == pytest.approx(0.2352, rel=0.005)
    assert not any(d["scale_outlier"] for d in res["linear_dims"])


def test_bracketed_dual_single_string_mm_primary():
    arrows, words = [], []
    arrows += _h_arrows(20, 120, 50)   # 50.8 mm over 100 pt
    words.append(_word(70, 50, "50.8 [2.00]", w=70))
    arrows += _h_arrows(20, 70, 110)   # 25.4 mm over 50 pt
    words.append(_word(45, 110, "25.4 [1.000]", w=70))
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, units="mm"))
    assert len(res["linear_dims"]) == 2
    d = max(res["linear_dims"], key=lambda x: x["value_mm"])
    assert d["value_mm"] == pytest.approx(50.8)
    assert d["unit"] == "mm"
    assert d["secondary_value"] == pytest.approx(2.00)
    assert d["secondary_unit"] == "in"
    assert res["scale_calibrated"] is True


def test_explicit_suffix_labels_convert_by_own_unit():
    # mm sheet: an inch-suffixed label converts as inches, an mm label
    # as mm; adjacent suffix pair binds into one dual dim.
    arrows, words = [], []
    arrows += _h_arrows(20, 120, 50)    # 0.31in = 7.874mm... use span scale below
    words.append(_word(70, 50, "2.00in", w=40))       # 50.8 mm / 100 pt
    arrows += _h_arrows(20, 70, 110)
    words.append(_word(45, 110, "25.4mm", w=40))      # 25.4 mm / 50 pt
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, units="mm"))
    vals = sorted(d["value_mm"] for d in res["linear_dims"])
    assert vals == [pytest.approx(25.4), pytest.approx(50.8)]
    assert res["scale_calibrated"] is True


def test_adjacent_suffix_pair_binds_one_dim():
    arrows, words = [], []
    arrows += _h_arrows(20, 120, 50)
    words += [_word(50, 50, "50.8mm", w=36), _word(92, 50, "2.00in", w=36)]
    arrows += _h_arrows(20, 70, 110)
    words += [_word(32, 110, "25.4mm", w=36), _word(74, 110, "1.00in", w=36)]
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, units="mm"))
    assert len(res["linear_dims"]) == 2
    assert all(d.get("dual") for d in res["linear_dims"])
    assert res["scale_calibrated"] is True


def test_bare_numeric_dims_on_inch_sheet_convert():
    arrows, words = [], []
    arrows += _h_arrows(20, 128, 50)
    words.append(_word(74, 50, "1.000"))
    arrows += _h_arrows(20, 74, 110)
    words.append(_word(47, 110, ".500"))
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, units="in"))
    vals = sorted(d["value_mm"] for d in res["linear_dims"])
    assert vals == [pytest.approx(12.7), pytest.approx(25.4)]
    assert res["scale_calibrated"] is True


def test_single_bare_coincidental_pair_not_merged_on_mm_sheet():
    # One stacked 50.8 / 2.00 pair with no other dual evidence on an mm
    # sheet: two real mm dims must not merge into one dual dim.
    arrows, words = [], []
    arrows += _h_arrows(20, 120, 50)    # 50.8 mm
    words.append(_word(70, 46, "50.8"))
    words.append(_word(70, 58, "2.00"))  # stacked under it, no dual evidence
    arrows += _h_arrows(20, 70, 150)
    words.append(_word(45, 150, "25.4"))
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, units="mm"))
    assert not any(d.get("dual") for d in res["linear_dims"])
    assert any(d["value_mm"] == pytest.approx(50.8)
               for d in res["linear_dims"])


def test_dual_diameter_leader_pair():
    words = [_word(100, 42, "Ø25.40"), _word(100, 54, "Ø1.000"),
             _word(100, 102, "Ø12.70"), _word(100, 114, "Ø.500")]
    res = parse_vector_pdf_dimensions(_sheet([], words, units="in"))
    leaders = [lc for lc in res["leader_callouts"] if lc["kind"] == "diameter"]
    assert len(leaders) == 2
    assert sorted(lc["value_mm"] for lc in leaders) == [
        pytest.approx(12.7), pytest.approx(25.4)]
    assert all(lc.get("dual") for lc in leaders)


def _v_arrow_segs(tip, direction, length=9.5, half_angle_deg=8.75):
    """Two stroke segments forming an open-V arrowhead at `tip`."""
    dx, dy = direction
    segs = []
    for sign in (1, -1):
        a = math.radians(half_angle_deg) * sign
        # base direction = rotate(-dir, +/- half angle)
        bx, by = -dx, -dy
        rx = bx * math.cos(a) - by * math.sin(a)
        ry = bx * math.sin(a) + by * math.cos(a)
        segs.append((tip[0], tip[1],
                     tip[0] + rx * length, tip[1] + ry * length))
    return segs


def test_open_v_arrowhead_recovery_from_thin_segs():
    # No detected arrowheads; stroked V outlines in thin segments only.
    thin = []
    thin += _v_arrow_segs((20, 50), (-1, 0))
    thin += _v_arrow_segs((120, 50), (1, 0))
    thin += _v_arrow_segs((20, 110), (-1, 0))
    thin += _v_arrow_segs((70, 110), (1, 0))
    words = [_word(70, 50, "50"), _word(45, 110, "25")]
    res = parse_vector_pdf_dimensions(
        _sheet([], words, units="mm", thin_segs=thin))
    assert len(res["linear_dims"]) == 2
    assert res["mm_per_pt"] == pytest.approx(0.5)
    assert res["scale_calibrated"] is True


def test_limit_dimension_pairs_use_mean():
    arrows, words = [], []
    # 1.125/1.123 over 81 pt and .960/.953 over 69 pt, inch sheet.
    arrows += _h_arrows(20, 101, 50)
    words += [_word(60, 42, "1.125"), _word(60, 54, "1.123")]
    arrows += _h_arrows(20, 89, 110)
    words += [_word(54, 102, ".960"), _word(54, 114, ".953")]
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, units="in"))
    assert len(res["linear_dims"]) == 2
    d = max(res["linear_dims"], key=lambda x: x["value_mm"])
    assert d["value_raw"] == pytest.approx(1.124)
    assert d["limit_max"] == pytest.approx(1.125)
    assert d["limit_min"] == pytest.approx(1.123)
    assert res["scale_calibrated"] is True


def test_diagonal_cross_view_pair_rejected():
    views = [
        {"view_type": "top", "bbox": [0.0, 0.0, 150.0, 150.0], "circles": []},
        {"view_type": "front", "bbox": [200.0, 200.0, 350.0, 350.0],
         "circles": []},
    ]
    # Diagonal opposing arrows in different views + label between them.
    arrows = [
        {"tip": [50.0, 50.0], "dir": [-0.7071, -0.7071], "len_pt": 8.0},
        {"tip": [250.0, 250.0], "dir": [0.7071, 0.7071], "len_pt": 8.0},
    ]
    res = parse_vector_pdf_dimensions(
        _sheet(arrows, [_word(150, 150, "100")], units="mm", views=views))
    assert res["linear_dims"] == []


def test_ordinate_fallback_calibrates():
    # Datum 0 at x=100; labels 50/100/150/200 with stubs chaining via
    # diagonal leaders to feature lines at x=150/200/250/300 (1 mm/pt).
    thin = [(100.0, 60.0, 100.0, 80.0)]  # datum stub
    words = [_word(100, 50, "0")]
    for k, val in enumerate((50, 100, 150, 200)):
        label_x = 140 + 40 * k
        feat_x = 100 + val
        words.append(_word(label_x, 50, str(val)))
        thin.append((float(label_x), 60.0, float(label_x), 75.0))       # stub
        thin.append((float(label_x), 75.0, float(feat_x), 90.0))        # leader
        thin.append((float(feat_x), 90.0, float(feat_x), 200.0))        # feature
    views = [{"view_type": "front", "bbox": [90.0, 85.0, 320.0, 300.0],
              "circles": []}]
    res = parse_vector_pdf_dimensions(
        _sheet([], words, units="mm", views=views, thin_segs=thin))
    ord_dims = [d for d in res["linear_dims"] if d.get("source") == "ordinate"]
    assert len(ord_dims) == 4
    assert res["mm_per_pt"] == pytest.approx(1.0)
    assert res["scale_calibrated"] is True


def test_glyph_dual_candidates_bind_one_dim(tmp_path, monkeypatch):
    fitz = pytest.importorskip("fitz")
    pdf = tmp_path / "glyph.pdf"
    doc = fitz.open()
    doc.new_page(width=400, height=400)
    doc.save(str(pdf))
    doc.close()

    import app.services.glyph_label_ocr as glyph

    def fake_ocr(page, spans):
        labels, clarifications = [], []
        for idx, sp in enumerate(spans):
            labels.append({
                "span_id": f"span_{idx + 1}", "status": "needs_clarification",
                "raw_text": None, "symbol": None, "value": None,
                "unit": None, "confidence": None, "axis": "H",
                "measured_span_pt": 100.0 if idx == 0 else 50.0,
                "tip1": sp.get("tip1"), "tip2": sp.get("tip2"),
                "region_bbox_pt": [0, 0, 10, 10], "label_bbox_pt": None,
                "candidates": [
                    {"text": "50.8mm" if idx == 0 else "25.4mm",
                     "confidence": 0.99, "score": 0.99,
                     "bbox_pt": [0, 0, 10, 10], "variant": "x"},
                    {"text": "2.00in" if idx == 0 else "1.00in",
                     "confidence": 0.98, "score": 0.98,
                     "bbox_pt": [0, 0, 10, 10], "variant": "x"},
                ],
            })
            clarifications.append({
                "span_id": f"span_{idx + 1}", "kind": "glyph_label",
                "reason": "ambiguous_candidates",
                "question": "What is the dimension label?"})
        return {"labels": labels, "clarifications": clarifications}

    monkeypatch.setattr(glyph, "ocr_glyph_labels", fake_ocr)
    arrows = _h_arrows(20, 120, 50) + _h_arrows(20, 70, 110)
    res = parse_vector_pdf_dimensions(
        _sheet(arrows, [], units="mm"), pdf_path=pdf)
    glyph_dims = [d for d in res["linear_dims"]
                  if d.get("source") == "glyph_ocr"]
    assert len(glyph_dims) == 2
    assert all(d.get("dual") for d in glyph_dims)
    assert sorted(d["value_mm"] for d in glyph_dims) == [
        pytest.approx(25.4), pytest.approx(50.8)]
    assert not any("Glyph dimension label unreadable" in i
                   for i in res["issues"])
    assert res["scale_calibrated"] is True


@pytest.mark.parametrize("fid", ["FAIR_08", "FAIR_09", "FAIR_11",
                                 "FAIR_12", "FAIR_13", "FAIR_14", "FAIR_16"])
def test_fair_sheet_scale_calibration(fid):
    pytest.importorskip("fitz")
    files = sorted(FAIR.glob(fid + "*.pdf"))
    if not files:
        pytest.skip("fair drawings not present")
    from app.services.sheet_segmenter import segment_pdf_sheet
    sheet = segment_pdf_sheet(files[0])
    res = parse_vector_pdf_dimensions(sheet, pdf_path=files[0])
    assert res["scale_calibrated"] is True, (fid, res["issues"])
    assert res["scale_residual_rel"] <= 0.005
    assert len(res["linear_dims"]) >= 3
    # No silently-wrong dual conversion: every dual dim's measured span
    # agrees with its value within the cross-check tolerance or is a
    # flagged outlier.
    for d in res["linear_dims"]:
        if d.get("dual") and not d.get("scale_outlier"):
            assert d["callout_delta_mm"] <= 0.1, (fid, d)


# ---- Phase 12 round 4: dim outlier / unclassified reconciliation ----

def test_leading_dot_inch_single_converts_when_span_agrees():
    # Dual sheet (mm primary): '.079' lost its '2' partner; its span
    # measures 2.01 mm at the view scale, so it is the inch side.
    arrows, words = [], []
    arrows += _h_arrows(20, 120, 50)     # 10 mm over 100 pt
    words.append(_word(70, 50, "10"))
    arrows += _h_arrows(20, 70, 110)     # 5 mm over 50 pt
    words.append(_word(45, 110, "5"))
    arrows += _h_arrows(20, 40.066, 170)  # 2.0066 mm over 20.066 pt
    words.append(_word(30, 170, ".079"))
    res = parse_vector_pdf_dimensions(_sheet(
        arrows, words, units="mm",
        unit_context={"unit": "mm", "dual": True,
                      "secondary_unit": "in"}))
    d = next(d for d in res["linear_dims"] if d["raw_text"] == ".079")
    assert d["value_mm"] == pytest.approx(0.079 * 25.4)
    assert d["unit"] == "in" and d["dual"] is True
    assert d["scale_outlier"] is False
    assert res["scale_calibrated"] is True
    assert not any("mismatch" in i for i in res["issues"])


def test_outlier_label_repairs_to_unused_span_and_freed_span_assigned():
    # '20' initially paired to a 40 pt span; an unused 20 pt span sits
    # nearby and the freed span's own '40' label is unconsumed.
    arrows, words = [], []
    arrows += _h_arrows(20, 120, 50)
    words.append(_word(70, 50, "100"))
    arrows += _h_arrows(20, 80, 110)
    words.append(_word(50, 110, "60"))
    arrows += [{"tip": [200.0, 100.0], "dir": [0.0, -1.0], "len_pt": 8.0},
               {"tip": [200.0, 140.0], "dir": [0.0, 1.0], "len_pt": 8.0},
               {"tip": [260.0, 110.0], "dir": [0.0, -1.0], "len_pt": 8.0},
               {"tip": [260.0, 130.0], "dir": [0.0, 1.0], "len_pt": 8.0}]
    words += [_word(218, 120, "20"), _word(200, 168, "40")]
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, units="mm"))
    by_raw = {d["raw_text"]: d for d in res["linear_dims"]}
    assert sorted(by_raw) == ["100", "20", "40", "60"]
    assert by_raw["20"]["measured_span_pt"] == pytest.approx(20.0)
    assert by_raw["40"]["measured_span_pt"] == pytest.approx(40.0)
    assert not any(d["scale_outlier"] for d in res["linear_dims"])
    assert res["scale_calibrated"] is True
    assert "40" not in [c["text"] for c in res["remaining_callouts"]]


def test_small_ordinate_set_reconciles_on_calibrated_sheet():
    # Arrow dims calibrate at 1 mm/pt; a datum + 2-label ordinate set
    # fitting that scale emits dims instead of unclassified numbers.
    arrows, words = [], []
    arrows += _h_arrows(20, 120, 50)
    words.append(_word(70, 50, "100"))
    arrows += _h_arrows(20, 80, 110)
    words.append(_word(50, 110, "60"))
    words += [_word(300, 355, "0"), _word(270, 355, "30"),
              _word(250, 355, "50")]
    thin = [(300.0, 200.0, 300.0, 340.0),
            (270.0, 200.0, 270.0, 320.0), (270.0, 320.0, 270.0, 345.0),
            (250.0, 200.0, 250.0, 320.0), (250.0, 320.0, 250.0, 345.0)]
    res = parse_vector_pdf_dimensions(
        _sheet(arrows, words, units="mm", thin_segs=thin))
    ord_dims = [d for d in res["linear_dims"]
                if d.get("source") == "ordinate"]
    assert sorted(d["value_mm"] for d in ord_dims) == [30.0, 50.0]
    assert "0" not in [c["text"] for c in res["remaining_callouts"]]
    assert res["scale_calibrated"] is True


def test_classifier_bound_evidence_and_non_geometric_rows():
    from app.services.callout_classifier import classify_remaining_callouts
    res = classify_remaining_callouts([
        {"text": ".188", "bbox": [710, 78, 726, 90],
         "bound_evidence": {
             "kind": "dual_unit_dimension",
             "reason": "Dual-unit single: '.188' in is the secondary "
                       "side of parsed dimension '4.763'.",
             "value_mm": 4.7752, "nominal": 0.188, "unit": "in",
             "partner_text": "4.763"}},
        {"text": "ORG. SCALE: 1:1", "bbox": [0, 0, 60, 10]},
        {"text": "0-10mm ±0.5 ±0.15 ±0.10", "bbox": [0, 20, 90, 30]},
        {"text": "Part ID: 1117617 Project: P020180-1",
         "bbox": [0, 40, 180, 50]},
        {"text": "1of 1", "bbox": [0, 60, 30, 70]},
        {"text": "012A2E", "bbox": [0, 80, 50, 90]},
        {"text": "0", "bbox": [0, 100, 10, 110]},
        {"text": "SECTION X-X", "bbox": [0, 120, 80, 130]},
        {"text": "X", "bbox": [0, 140, 10, 150]},
        {"text": "A-A", "bbox": [0, 160, 30, 170]},
    ])
    assert res["unclassified_callouts"] == []
    bound = res["bound_callouts"]
    assert len(bound) == 1 and bound[0]["text"] == ".188"
    assert bound[0]["value_mm"] == pytest.approx(4.7752)
    cats = {n["text"]: n["category"]
            for n in res["non_geometric_callouts"]}
    assert cats["ORG. SCALE: 1:1"] == "scale_note"
    assert cats["0-10mm ±0.5 ±0.15 ±0.10"] == "tolerance_block"
    assert cats["0"] == "datum_marker"
    assert cats["X"] == "view_label"


def test_classifier_genuinely_unbound_bare_numbers_still_block():
    from app.services.callout_classifier import classify_remaining_callouts
    res = classify_remaining_callouts([
        {"text": "6.2", "bbox": [0, 0, 20, 10]},
        {"text": "1.875", "bbox": [0, 20, 40, 30]},
    ])
    assert [u["text"] for u in res["unclassified_callouts"]] == [
        "6.2", "1.875"]


@pytest.mark.parametrize("fid,max_unc", [
    ("FAIR_01", 0), ("FAIR_05", 1), ("FAIR_07", 0), ("FAIR_08", 1),
    ("FAIR_09", 3), ("FAIR_13", 2), ("FAIR_16", 0),
])
def test_fair_round4_unclassified_reconciliation(fid, max_unc):
    pytest.importorskip("fitz")
    files = sorted(FAIR.glob(fid + "*.pdf"))
    if not files:
        pytest.skip("fair drawings not present")
    from app.services.callout_classifier import classify_remaining_callouts
    from app.services.sheet_segmenter import segment_pdf_sheet
    sheet = segment_pdf_sheet(files[0])
    res = parse_vector_pdf_dimensions(sheet, pdf_path=files[0])
    cls = classify_remaining_callouts(
        res.get("remaining_callouts") or [],
        sheet.get("excluded_boxes") or [])
    assert len(cls["unclassified_callouts"]) <= max_unc, (
        fid, [u["text"] for u in cls["unclassified_callouts"]])
    assert res["scale_calibrated"] is True
    if fid == "FAIR_07":
        d = next(d for d in res["linear_dims"]
                 if d["raw_text"] == ".079")
        assert d["value_mm"] == pytest.approx(0.079 * 25.4)
        assert d["scale_outlier"] is False
    if fid == "FAIR_01":
        d = next(d for d in res["linear_dims"]
                 if d["raw_text"] == "13.9mm")
        assert d["callout_delta_mm"] <= 0.1
        assert d["scale_outlier"] is False
    if fid == "FAIR_09":
        assert sum(1 for d in res["linear_dims"]
                   if d.get("source") == "ordinate") >= 6
        assert any(b["text"] == "1.122"
                   for b in cls.get("bound_callouts") or [])
    if fid == "FAIR_13":
        assert sum(1 for d in res["linear_dims"]
                   if d.get("source") == "ordinate"
                   and d["axis"] == "H") >= 15
        assert any(b["text"] == ".188"
                   for b in cls.get("bound_callouts") or [])
    if fid == "FAIR_16":
        vals = {d["value_mm"] for d in res["linear_dims"]
                if d.get("source") == "ordinate"}
        assert {65.0, 85.0} <= vals
