"""Phase 12 round 4 worker L: ortho view segmentation + thickness notes.

Generic mechanisms under test (no filename hacks):
- stroke-class fallback when all geometry is annotation-weight and the
  only heavier strokes are a small symbol (FAIR_03 layout);
- thin edge-on plate strips admitted as views and classified by
  projection overlap/extent match (FAIR_15 side strip, FAIR_16 sections,
  FAIR_13 side strip);
- sheet frame/panel rectangles never swallow nested views (FAIR_18);
- diagonal-dominated unlabeled pictorials excluded as isometric
  (FAIR_09), explicit details protected (FAIR_08);
- structured thickness/stock notes evidence (gauge + decimal, THK, STK).
Seen sheets (REAL_01/02/06) must segment identically to before.
"""
from pathlib import Path

import pytest

from app.services.sheet_segmenter import (
    _cluster_segs_into_views,
    _extract_thickness_notes,
    segment_pdf_sheet,
)

REPO = Path(__file__).resolve().parents[2]
FAIR = REPO / "benchmark" / "real" / "fair-heldout-drawings" / "drawings"
REAL = REPO / "benchmark" / "real" / "real-drawings" / "real-drawings" / "drawings"


def _fair(prefix):
    hits = sorted(FAIR.glob(prefix + "*.pdf"))
    if not hits:
        pytest.skip(f"{prefix} sheet not present")
    return segment_pdf_sheet(hits[0])


def _by_type(sheet):
    out = {}
    for v in sheet["views"]:
        out.setdefault(v["view_type"], []).append(v)
    return out


# ---- synthetic: thickness notes -------------------------------------------

def _notes(text, units="mm"):
    return _extract_thickness_notes([(0, 0, 100, 20, text)], units)


def test_gauge_with_stated_decimal():
    notes = _notes('1. Material: RoHS compliant 12AWG (.08") Aluminum')
    assert len(notes) == 1
    assert notes[0]["gauge_awg"] == 12
    assert notes[0]["value"] == 0.08 and notes[0]["unit"] == "in"
    assert notes[0]["value_mm"] == pytest.approx(2.032)


def test_gauge_without_decimal_never_fabricates_mm():
    notes = _notes("Material: 14AWG steel")
    assert len(notes) == 1
    assert notes[0]["gauge_awg"] == 14
    assert notes[0]["value_mm"] is None


def test_thk_and_stk_notes():
    assert _notes("2. MATERIAL: ALUMINIUM 6061-T6, 10 THK PLATE.")[0]["value_mm"] == 10.0
    assert _notes("4.763 STK")[0]["value_mm"] == pytest.approx(4.763)
    assert _notes("PLATE THICKNESS: 3.2")[0]["value_mm"] == pytest.approx(3.2)


def test_tolerance_lines_are_not_stock():
    assert _notes("FILLET RADIUS .005/.020 BREAK EDGES .005/.020") == []
    assert _notes("TOLERANCES ARE: .X .75") == []


# ---- synthetic: clustering -------------------------------------------------

def test_thin_strip_cluster_admitted():
    # Edge-on plate: 3 pt wide, 170 pt tall, two long edges + ends.
    segs = [(100, 10, 100, 180), (103, 10, 103, 180),
            (100, 10, 103, 10), (100, 180, 103, 180)]
    views = _cluster_segs_into_views(segs, gap_pt=16, page_w=792, page_h=612)
    assert len(views) == 1
    assert views[0]["w"] == 3 and views[0]["h"] == 170


def test_frame_cluster_never_swallows_views():
    frame = [(10, 10, 780, 10), (780, 10, 780, 580),
             (780, 580, 10, 580), (10, 580, 10, 10)]
    plate = [(100, 100, 300, 100), (300, 100, 300, 250),
             (300, 250, 100, 250), (100, 250, 100, 100)]
    views = _cluster_segs_into_views(frame + plate, gap_pt=16,
                                     page_w=792, page_h=612)
    assert [(round(v["w"]), round(v["h"])) for v in views] == [(200, 150)]


# ---- integration: fair round-3 blockers ------------------------------------

def test_fair03_top_and_front_profile_found():
    sheet = _fair("FAIR_03")
    # Phase 13 worker AB: bare title-block field labels (DRAWN /
    # APPROVAL / ITEM #) now exclude the title block, removing the
    # heavier projection symbol that used to force the stroke-class
    # fallback. The sheet is single-stroke-class instead, and the
    # annotation-weight bbox trim keeps the same profile extents.
    assert any(b["kind"] == "title_block"
               for b in sheet["excluded_boxes"])
    by = _by_type(sheet)
    assert "top" in by and "front" in by
    top, front = by["top"][0], by["front"][0]
    # Projection-aligned, same width; front is the thin elevation strip.
    assert abs(top["w"] - front["w"]) <= 2.0
    assert front["h"] < 0.25 * top["h"]
    assert len(top["circles"]) >= 4
    # Regression (Phase 13 round 3): excluding the title block must not
    # (a) strip thin_segs — geometry/annotation share the single stroke
    # class, so the dimension parser still needs those strokes as
    # leader/dimension-line evidence; nor (b) sever the front profile
    # where the padded title box overlaps its corner — the right edge
    # segment belongs to a component living outside the box.
    assert len(sheet["thin_segs"]) > 500
    fx1 = front["bbox"][2]
    assert any(abs(s[0] - fx1) < 1.0 and abs(s[2] - fx1) < 1.0
               and abs(s[3] - front["bbox"][3]) < 1.0
               for s in front["segs"])


def test_fair15_side_strip_and_thickness_note():
    sheet = _fair("FAIR_15")
    by = _by_type(sheet)
    assert "top" in by and "side" in by
    side = by["side"][0]
    assert side["w"] <= 6.0 and side["h"] >= 100.0
    notes = sheet["thickness_notes"]
    assert any(n["gauge_awg"] == 12 and n["value_mm"] == pytest.approx(2.032)
               for n in notes)


def test_fair16_strip_sections_not_isometric():
    sheet = _fair("FAIR_16")
    by = _by_type(sheet)
    assert {"front", "side", "top"} <= set(by)
    # Bent-sheet section strips survive as section views, not excluded.
    assert len(by.get("section", [])) >= 2
    iso = [b for b in sheet["excluded_boxes"] if b["kind"] == "isometric_view"]
    for strip in by["section"]:
        assert not any(b["bbox"] == strip["bbox"] for b in iso)
    assert any(n["value_mm"] == pytest.approx(2.032)
               for n in sheet["thickness_notes"])


def test_fair18_frame_does_not_swallow_elevations():
    sheet = _fair("FAIR_18")
    by = _by_type(sheet)
    std = [v for t in ("top", "front", "side", "section") for v in by.get(t, [])]
    assert len(std) >= 2
    for v in std:
        assert v["w"] < 0.5 * sheet["page_width_pt"]
        assert v["h"] < 0.75 * sheet["page_height_pt"]


def test_fair08_explicit_details_protected():
    sheet = _fair("FAIR_08")
    by = _by_type(sheet)
    assert "front" in by and "side" in by
    details = [v for v in by.get("detail", [])
               if v.get("classification_source") == "explicit_label"]
    assert len(details) == 2


def test_fair09_pictorial_excluded_not_detail():
    sheet = _fair("FAIR_09")
    by = _by_type(sheet)
    assert "front" in by and "side" in by
    assert not by.get("detail")
    assert any(b["kind"] == "isometric_view" for b in sheet["excluded_boxes"])


# ---- integration: seen sheets unchanged ------------------------------------

@pytest.mark.parametrize("name,expected", [
    ("partwork_flange-plate-drawing.pdf",  # REAL_01
     [("top", 567, 567), ("front", 567, 57)]),
    ("partwork_l-bracket-drawing.pdf",  # REAL_02
     [("front", 340, 283), ("top", 340, 227), ("side", 227, 283)]),
    ("partwork_formed-u-bracket-drawing.pdf",  # REAL_06
     [("top", 283, 227), ("front", 283, 170), ("side", 227, 170)]),
])
def test_seen_segmentation_unchanged(name, expected):
    path = REAL / name
    if not path.exists():
        pytest.skip("REAL sheet not present")
    sheet = segment_pdf_sheet(path)
    got = [(v["view_type"], round(v["w"]), round(v["h"])) for v in sheet["views"]]
    assert got == expected
    assert sheet["stroke_fallback"] is None


# ---- Phase 13: bare geometry binding / fit symbol / rounding --------------

import math as _math

from app.services.callout_classifier import classify_remaining_callouts
from app.services.dim_line_parser import (
    _diameter_glyph_left, _printed_rounding_mm,
    parse_vector_pdf_dimensions,
)


def _word13(cx, cy, text, w=None, h=12.0):
    w = w if w is not None else max(14.0, len(text) * 7.0)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, text)


def _glyph_segs(x, y, r=4.5):
    """Stroked Ø glyph: ring of short segs + diagonal slash."""
    segs = []
    for k in range(16):
        a1, a2 = k * _math.pi / 8, (k + 1) * _math.pi / 8
        segs.append((x + r * _math.cos(a1), y + r * _math.sin(a1),
                     x + r * _math.cos(a2), y + r * _math.sin(a2)))
    segs.append((x - r * 0.8, y + r * 1.15, x + r * 0.8, y - r * 1.15))
    return segs


def _sheet13(words, views, thin_segs=None, units="mm"):
    # Two arrow dims calibrating 1 mm/pt in the front view.
    arrows = []
    for x1, x2, y in ((20, 120, 30), (20, 70, 60)):
        arrows += [{"tip": [x1, y], "dir": [-1.0, 0.0], "len_pt": 8.0},
                   {"tip": [x2, y], "dir": [1.0, 0.0], "len_pt": 8.0}]
    words = [_word13(70, 30, "100"), _word13(45, 60, "50")] + words
    return {"arrowheads": arrows, "words": words, "views": views,
            "excluded_boxes": [], "units": units, "units_explicit": True,
            "thin_segs": thin_segs or []}


def test_printed_rounding_allowance():
    assert _printed_rounding_mm("21.3mm", "mm", "0.84in", "in") == \
        pytest.approx(0.127)
    assert _printed_rounding_mm(".88", "in") == pytest.approx(0.127)
    assert _printed_rounding_mm("2.000", "in") == pytest.approx(0.0127)
    assert _printed_rounding_mm("100", "mm") == pytest.approx(0.5)


def test_diameter_glyph_detection():
    bbox = [100.0, 90.0, 130.0, 106.0]
    assert _diameter_glyph_left(bbox, _glyph_segs(92, 98))
    # Ring without slash (degree-like) is not a diameter symbol.
    ring = _glyph_segs(92, 98)[:-1]
    assert not _diameter_glyph_left(bbox, ring)
    assert not _diameter_glyph_left(bbox, [])


def test_bare_circle_diameter_binds_with_glyph():
    views = [{"view_type": "front", "bbox": [0.0, 0.0, 300.0, 300.0],
              "w": 300.0, "h": 300.0, "segs": [],
              "circles": [{"cx": 200.0, "cy": 150.0, "radius": 3.1,
                           "diameter": 6.2},
                          {"cx": 200.0, "cy": 220.0, "radius": 3.1,
                           "diameter": 6.2}]}]
    res = parse_vector_pdf_dimensions(_sheet13(
        [_word13(160, 100, "6.2")], views,
        thin_segs=_glyph_segs(140, 100)))
    ev = [c["bound_evidence"] for c in res["remaining_callouts"]
          if c.get("bound_evidence")]
    assert len(ev) == 1 and ev[0]["measure_kind"] == "circle_diameter"
    assert ev[0]["glyph_symbol"] == "Ø" and ev[0]["quantity"] == 2
    leaders = [l for l in res["leader_callouts"]
               if l.get("source") == "bare_geometry"]
    assert len(leaders) == 1 and leaders[0]["diameter_mm"] == 6.2
    assert leaders[0]["quantity"] == 2


def test_bare_bolt_circle_binds_not_as_hole():
    circles = [{"cx": 150.0, "cy": 150.0, "radius": 40.0,
                "diameter": 80.0}]
    for k in range(6):
        a = k * _math.pi / 3
        circles.append({"cx": 150 + 47.625 * _math.cos(a),
                        "cy": 150 + 47.625 * _math.sin(a),
                        "radius": 5.0, "diameter": 10.0})
    views = [{"view_type": "front", "bbox": [0.0, 0.0, 300.0, 300.0],
              "w": 300.0, "h": 300.0, "segs": [], "circles": circles}]
    res = parse_vector_pdf_dimensions(_sheet13(
        [_word13(280, 100, "95.2")], views,
        thin_segs=_glyph_segs(258, 100)))
    ev = [c["bound_evidence"] for c in res["remaining_callouts"]
          if c.get("bound_evidence")]
    assert len(ev) == 1
    assert ev[0]["measure_kind"] == "bolt_circle_diameter"
    assert ev[0]["quantity"] == 6
    # BCD is never emitted as a hole diameter leader.
    assert not [l for l in res["leader_callouts"]
                if l.get("source") == "bare_geometry"]


def test_bare_unmatched_number_stays_blocking():
    views = [{"view_type": "front", "bbox": [0.0, 0.0, 300.0, 300.0],
              "w": 300.0, "h": 300.0, "segs": [], "circles": []}]
    res = parse_vector_pdf_dimensions(_sheet13(
        [_word13(160, 100, "6.2")], views,
        thin_segs=_glyph_segs(140, 100)))
    cls = classify_remaining_callouts(res["remaining_callouts"], [])
    assert [u["text"] for u in cls["unclassified_callouts"]] == ["6.2"]


def test_superscript_fit_class_with_context():
    res = classify_remaining_callouts([
        {"text": "4", "bbox": [296, 260, 304, 278]},
        {"text": "B13", "bbox": [307, 247, 329, 265]},
        {"text": "8 h11", "bbox": [182, 83, 216, 101]},
        {"text": "H9", "bbox": [210, 117, 226, 135]},
    ], unit_context="mm")
    assert res["unclassified_callouts"] == []
    fit = [b for b in res["bound_callouts"] if b.get("fit") == "B13"]
    assert fit and fit[0]["nominal"] == 4.0
    assert fit[0]["value_mm"] == pytest.approx(4.0)


def test_fit_symbol_alone_stays_blocking():
    for entries in (
            [{"text": "B13", "bbox": [307, 247, 329, 265]}],
            [{"text": "D1", "bbox": [307, 247, 329, 265]},
             {"text": "4", "bbox": [296, 260, 304, 278]}]):
        res = classify_remaining_callouts(entries, unit_context="mm")
        assert res["unclassified_callouts"], entries


def test_thickness_note_forms():
    assert _notes("WALL THICKNESS: 2.5mm")[0]["value_mm"] == 2.5
    assert _notes("2.0mm THICK PLATE")[0]["value_mm"] == 2.0
    assert _notes("GAUGE 12 (.08\") STEEL")[0]["gauge_awg"] == 12
    assert _notes("12-GAUGE STEEL")[0]["gauge_awg"] == 12


@pytest.mark.parametrize("fid", ["FAIR_01", "FAIR_05", "FAIR_08",
                                 "FAIR_09", "FAIR_18"])
def test_fair_phase13_unclassified_zero(fid):
    files = sorted(FAIR.glob(fid + "*.pdf"))
    if not files:
        pytest.skip("fair drawings not present")
    sheet = segment_pdf_sheet(files[0])
    res = parse_vector_pdf_dimensions(sheet, pdf_path=files[0])
    cls = classify_remaining_callouts(
        res.get("remaining_callouts") or [],
        sheet.get("excluded_boxes") or [])
    assert cls["unclassified_callouts"] == [], (
        fid, [u["text"] for u in cls["unclassified_callouts"]])
    assert res["scale_calibrated"] is True
    assert not any("mismatch" in i or "disagrees" in i
                   for i in res["issues"]), (fid, res["issues"])
    if fid == "FAIR_01":
        d = next(d for d in res["linear_dims"]
                 if d["raw_text"] == "21.3mm")
        assert d["scale_outlier"] is False
        assert d["callout_delta_mm"] <= d["crosscheck_tol_mm"]
        assert d.get("rounding_reconciled")
    if fid == "FAIR_05":
        # Title/notes panel is not a view; base thickness evidence.
        assert all(v["w"] < 0.5 * sheet["page_width_pt"]
                   for v in sheet["views"])
        assert any(abs(t["value_mm"] - 6.0) <= 0.05
                   for t in res["thickness_evidence"])
        assert any(l.get("source") == "bare_geometry"
                   and l["diameter_mm"] == pytest.approx(6.2)
                   for l in res["leader_callouts"])
    if fid == "FAIR_09":
        kinds = {c["text"]: c["bound_evidence"].get("measure_kind")
                 for c in res["remaining_callouts"]
                 if c.get("bound_evidence")}
        assert kinds["1.875"] == "bolt_circle_diameter"
        assert kinds["2.000"] == "radial_diameter"
        d = next(d for d in res["linear_dims"] if d["raw_text"] == ".88")
        assert d["scale_outlier"] is False
    if fid == "FAIR_18":
        assert any(b.get("fit") == "B13" and b["nominal"] == 4.0
                   for b in cls["bound_callouts"])


# ---- Phase 13 worker AB: FAIR_01/11 dimension-evidence audit --------------
# Exhaustive inventories proving the drawn-only features (FAIR_01 leg /
# base / rib thickness, FAIR_11 slit) have no dimension, note, section or
# hidden-line evidence on the sheet: every printed dimension is extracted
# below, and none spans the drawn thickness/slit. Clarification is the
# justified outcome; these tests pin the extraction so a future parser
# regression cannot silently drop (or invent) evidence.

def _fair_parsed(prefix):
    files = sorted(FAIR.glob(prefix + "*.pdf"))
    if not files:
        pytest.skip(f"{prefix} sheet not present")
    sheet = segment_pdf_sheet(files[0])
    return sheet, parse_vector_pdf_dimensions(sheet, pdf_path=files[0])


def test_fair01_dimension_inventory_no_thickness_evidence():
    sheet, res = _fair_parsed("FAIR_01")
    # Title block (incl. projection symbol) is not geometry: exactly the
    # four orthographic views remain, no spurious detail clusters.
    assert sorted(v["view_type"] for v in sheet["views"]) == [
        "detail", "front", "side", "top"]
    assert any(b["kind"] == "title_block"
               for b in sheet["excluded_boxes"])
    # All 23 dual-unit linear dims extracted; none is the drawn leg/base
    # thickness (~30.5 mm) or rib thickness (~8.26 mm).
    vals = sorted(d["value_mm"] for d in res["linear_dims"])
    assert vals == [12.5, 12.5, 12.7, 13.5, 13.5, 13.9, 17.1, 21.3,
                    21.6, 22.9, 25.0, 25.0, 25.0, 25.0, 25.2, 38.7,
                    56.2, 61.0, 75.0, 78.1, 86.4, 127.0, 177.8]
    # Consensus scale is the median label/span ratio; spans are
    # quantized and labels rounded to 0.1 mm, so the median moved
    # 1.059322 -> 1.059028 (0.028%, far inside the ±0.5% scale
    # gate, all 23 dims inliers).  Pin within gate, not exact.
    assert res["mm_per_pt"] == pytest.approx(1.059322, rel=0.005)
    # Four Ø6.7 clearance-hole leaders, no depth/THRU stated on sheet.
    leaders = res["leader_callouts"]
    assert len(leaders) == 4
    assert all(l["kind"] == "diameter" and l["value_mm"] == 6.7
               and l["depth_mm"] is None and not l["thru"]
               for l in leaders)
    # No thickness/stock note and no thickness evidence of any kind.
    assert sheet["thickness_notes"] == []
    assert res["thickness_evidence"] == []
    # Remaining callouts are exactly the M6 thread notes (no depth),
    # clearance-slot notes and qualifiers -- all classified, none
    # unclassified, none carrying a thickness/depth value.
    rem = [r["text"] for r in res["remaining_callouts"]]
    assert rem.count("M6 x 1.0 MOUNTING HOLE") == 4
    assert rem.count("6.7mm [ 0.27in] CLEARANCE SLOT") == 3
    cls = classify_remaining_callouts(res["remaining_callouts"],
                                      sheet["excluded_boxes"])
    assert cls["unclassified_callouts"] == []


def test_fair11_dimension_inventory_no_slit_or_clamp_evidence():
    sheet, res = _fair_parsed("FAIR_11")
    assert sorted(v["view_type"] for v in sheet["views"]) == [
        "front", "side", "top"]
    # All 10 dual-unit linear dims (inch-primary); none is the drawn
    # slit width (~0.988 mm) or a clamp-screw hole diameter/depth.
    vals = sorted(round(d["value_mm"], 4) for d in res["linear_dims"])
    assert vals == [4.7752, 9.525, 9.525, 9.8044, 12.827, 19.05,
                    19.5834, 22.3266, 25.4, 38.1]
    assert res["mm_per_pt"] == pytest.approx(0.235185)
    # The 2X Ø.165 clearance leader: Ø is drawn glyph strokes, not
    # text, so this only extracts via drawn-glyph evidence. No THRU /
    # depth is printed, so neither is asserted.
    leaders = res["leader_callouts"]
    assert len(leaders) == 1
    lead = leaders[0]
    assert lead["kind"] == "diameter" and lead["quantity"] == 2
    assert lead["value_mm"] == pytest.approx(4.191)
    assert lead["glyph_symbol"] == "Ø"
    assert lead["source"] == "drawn_glyph_dual"
    assert lead["depth_mm"] is None and not lead["thru"]
    assert sheet["thickness_notes"] == []
    assert res["thickness_evidence"] == []
    # Only the screw callouts (no hole dia/depth), the clearance
    # descriptor and title-block lines remain; all classified.
    rem = [r["text"] for r in res["remaining_callouts"]]
    assert rem.count('8X #4-40 x 0.375" SCREW') == 2
    assert "CLEARANCE FOR #8 SCREW" in rem
    cls = classify_remaining_callouts(res["remaining_callouts"],
                                      sheet["excluded_boxes"])
    assert cls["unclassified_callouts"] == []
