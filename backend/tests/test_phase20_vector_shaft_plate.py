"""Phase 20: vector section geometry, turned shaft, plate evidence.

Synthetic/programmatic fixtures only.  Gates unchanged: geometry
assigns roles, callouts supply modeled values, ambiguous evidence
refuses with one precise question.
"""
import math

from app.services.diameter_evidence import parse_diameter_callout
from app.services.plate_evidence import (
    assess_plate_evidence, consolidate_plate_questions)
from app.services.section_datum_binding import bind_section_datums
from app.services.turned_shaft_engine import (
    bind_shaft_datums, build_turned_shaft)


def _line(x1, y1, x2, y2, lt=""):
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "length": math.hypot(x2 - x1, y2 - y1), "line_type": lt}


def _dim(kind, value, raw, conf=0.95):
    return {"kind": kind, "value": value, "raw_text": raw,
            "confidence": conf, "count": 1}


# --- fit-grade guard -------------------------------------------------
def test_fit_grade_above_18_is_not_a_fit_callout():
    assert parse_diameter_callout("8e25") is None
    assert parse_diameter_callout("52 H7")["value"] == 52.0
    assert parse_diameter_callout("20 h6")["fit"] == "h6"


# --- vector geometry extraction on a generated PDF -------------------
def test_vector_geometry_classifies_strokes(tmp_path):
    import fitz
    from app.services.vector_section_geometry import \
        extract_vector_geometry
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    # thick profile rectangle (section walls)
    page.draw_rect(fitz.Rect(100, 100, 220, 180), width=1.2)
    # thin dimension line
    page.draw_line(fitz.Point(100, 210), fitz.Point(220, 210),
                   width=0.25)
    # centre line (long-short dash)
    page.draw_line(fitz.Point(80, 140), fitz.Point(240, 140),
                   width=0.25, dashes="[12 2 2 2] 0")
    # hatch diagonals
    for i in range(6):
        page.draw_line(fitz.Point(110 + i * 15, 170),
                       fitz.Point(125 + i * 15, 155), width=0.25)
    page.insert_text(fitz.Point(100, 80), "SECTION A-A", fontsize=10)
    path = tmp_path / "sheet.pdf"
    doc.save(str(path))
    doc.close()
    sheet = {"thick_stroke_thresh_pt": 0.7, "excluded_boxes": [],
             "curve_circles": [], "views": [
                 {"view_type": "section", "bbox": [100, 100, 220, 180],
                  "circles": []}],
             "words": [(100, 70, 160, 82, "SECTION"),
                       (165, 70, 185, 82, "A-A")]}
    g = extract_vector_geometry(path, 0, sheet=sheet, zoom=2.0)
    types = [l["line_type"] for l in g["lines"]]
    assert "" in types and "center" in types
    assert "hatch" in types and "dim" in types
    assert g["view_bounds_px"]["section"] == {
        "x": 200.0, "y": 200.0, "w": 240.0, "h": 160.0}
    assert any(t["text"] == "SECTION" for t in g["texts"])
    # profile coords scaled to preview px
    prof = [l for l in g["lines"] if l["line_type"] == ""]
    assert max(l["x2"] for l in prof) == 440.0


def test_extracted_geometry_binds_ring(tmp_path):
    """Generated section profile (dad-ring class dims) binds through
    vector geometry exactly as raster geometry does."""
    import fitz
    from app.services.vector_section_geometry import \
        extract_vector_geometry
    # scale 2 pt/mm in PDF, zoom 2 -> 4 px/mm.  Ring OD70 h30,
    # bore52 depth23 from bottom, groove55 w2.2 at 5.8, opening46.
    # Axis vertical at x=200pt; bottom face y=220pt, top y=160pt.
    doc = fitz.open()
    page = doc.new_page(width=500, height=400)

    def seg(x1, y1, x2, y2, w=1.2, dashes=None):
        page.draw_line(fitz.Point(x1, y1), fitz.Point(x2, y2),
                       width=w, dashes=dashes)
    # OD walls x=200±70
    seg(130, 160, 130, 220); seg(270, 160, 270, 220)
    # faces: bottom opening46 -> x 154..246 gap; top bore52 148..252
    seg(130, 220, 148, 220); seg(252, 220, 270, 220)
    seg(130, 160, 154, 160); seg(246, 160, 270, 160)
    # bore walls depth23 from bottom: y 220-46=174..220? bore from
    # bottom face upward 23mm=46pt -> shoulder y=174; opening above.
    seg(148, 174, 148, 220); seg(252, 174, 252, 220)
    seg(148, 174, 154, 174); seg(246, 174, 252, 174)
    seg(154, 160, 154, 174); seg(246, 160, 246, 174)
    # groove55: x=200±55=145/255, width2.2mm=4.4pt at 5.8mm from
    # bottom -> y 220-11.6=208.4 .. 204.0
    seg(145, 204.0, 145, 208.4); seg(255, 204.0, 255, 208.4)
    seg(145, 204.0, 148, 204.0); seg(252, 204.0, 255, 204.0)
    seg(145, 208.4, 148, 208.4); seg(252, 208.4, 255, 208.4)
    seg(200, 140, 200, 240, w=0.25, dashes="[12 2 2 2] 0")
    path = tmp_path / "ring.pdf"
    doc.save(str(path)); doc.close()
    sheet = {"thick_stroke_thresh_pt": 0.7, "excluded_boxes": [],
             "curve_circles": [], "views": [], "words": []}
    g = extract_vector_geometry(path, 0, sheet=sheet, zoom=2.0)
    dims = [_dim("diameter", 70, "Ø70"), _dim("diameter", 55, "Ø55H12"),
            _dim("diameter", 52, "Ø52H7"), _dim("diameter", 46, "Ø46"),
            _dim("height", 30, "30"), _dim("height", 23, "23"),
            _dim("height", 15, "15"), _dim("height", 2.2, "2.2H13")]
    vb = {"section": {"x": 240, "y": 300, "w": 320, "h": 160}}
    bound = bind_section_datums(dims, g, vb)
    assert bound is not None
    assert bound["status"] == "bound", bound.get("question")
    assert bound["unconsumed"] == []


# --- turned shaft ----------------------------------------------------
def _shaft_geometry():
    # horizontal axis y=200, scale 4px/mm; step1 Ø20x30 (x100-220),
    # step2 Ø30x25 (x220-320)
    lines = [
        _line(80, 200, 340, 200, "center"),
        _line(100, 160, 220, 160), _line(100, 240, 220, 240),
        _line(220, 140, 320, 140), _line(220, 260, 320, 260),
        _line(100, 160, 100, 240), _line(320, 140, 320, 260),
        _line(220, 140, 220, 160), _line(220, 240, 220, 260),
    ]
    return {"lines": lines, "circles": [], "texts": []}


_SHAFT_VB = {"front": {"x": 80, "y": 120, "w": 260, "h": 160}}


def test_shaft_binding_builds_stepped_od():
    dims = [_dim("diameter", 20, "Ø20"), _dim("diameter", 30, "Ø30"),
            _dim("length", 30, "30"), _dim("length", 55, "55")]
    bound = bind_shaft_datums(dims, _shaft_geometry(), _SHAFT_VB)
    assert bound is not None and bound["status"] == "bound", bound
    built = build_turned_shaft(bound["payload"])
    assert built["status"] == "buildable"
    segs = built["feature_graph"]["revolve_segments"]
    assert [(s["x0"], s["x1"], s["r_out"]) for s in segs] == [
        (0.0, 30.0, 10.0), (30.0, 55.0, 15.0)]
    assert built["envelope"] == {"outer_diameter_mm": 30.0,
                                  "height_mm": 55.0}


def test_shaft_binding_uncalled_step_asks_precisely():
    dims = [_dim("diameter", 30, "Ø30"), _dim("diameter", 25, "Ø25"),
            _dim("length", 55, "55")]
    bound = bind_shaft_datums(dims, _shaft_geometry(), _SHAFT_VB)
    assert bound is not None and bound["status"] == "ambiguous"
    assert "Ø20" in bound["question"] or "20" in bound["question"]


def test_shaft_thread_callout_never_silently_dropped():
    dims = [_dim("diameter", 20, "Ø20"), _dim("diameter", 30, "Ø30"),
            _dim("length", 30, "30"), _dim("length", 55, "55"),
            _dim("thread", 12, "M12x1.5")]
    bound = bind_shaft_datums(dims, _shaft_geometry(), _SHAFT_VB)
    assert bound is not None and bound["status"] == "ambiguous"
    assert "M12x1.5" in bound["question"]


def test_shaft_builder_refusals():
    base = {"segments": [
        {"diameter_mm": 20, "length_mm": 30, "confidence": 0.95,
         "raw_text": "Ø20", "length_raw_text": "30"},
        {"diameter_mm": 30, "length_mm": 25, "confidence": 0.95,
         "raw_text": "Ø30", "length_raw_text": "25"}],
        "evidence": {"centerline": True}}
    assert build_turned_shaft(base)["status"] == "buildable"
    bad_total = {**base, "total_length": {
        "value_mm": 60, "confidence": 0.95, "raw_text": "60"}}
    r = build_turned_shaft(bad_total)
    assert r["status"] == "needs_clarification"
    assert "60" in r["question"]
    cham = {**base, "unmodeled_callouts": ["1x45°"]}
    assert build_turned_shaft(cham)["status"] == \
        "needs_clarification"
    no_ev = {**base, "evidence": {}}
    assert build_turned_shaft(no_ev)["status"] == \
        "needs_clarification"


# --- plate evidence --------------------------------------------------
def test_plate_envelope_bound_vs_seeded():
    dims = [_dim("length", 304.8, "12.00"), _dim("height", 152.4, "6.00"),
            _dim("height", 25.4, "1.00")]
    sp = {"part_type": "plate_with_holes", "length": 304.8,
          "width": 152.4, "height": 25.4, "holes": []}
    a = assess_plate_evidence(dims, sp, [])
    assert a["status"] == "bound" and a["question"] is None

    seeded_msgs = [
        "Primary 'width' dimension could not be tagged unambiguously "
        "from dimension/view evidence (seeded 58 mm for display only "
        "— engineer confirmation required).",
        "Part thickness / height not explicitly tagged."]
    sp2 = {"part_type": "plate_with_holes", "length": 100.0,
           "width": 58.0, "height": 53.0, "holes": []}
    a2 = assess_plate_evidence(dims, sp2, seeded_msgs)
    assert a2["status"] == "needs_clarification"
    assert "width" in a2["question"] and "thickness" in a2["question"]
    assert a2["envelope"]["width"]["seeded"] is True
    kept = consolidate_plate_questions(
        seeded_msgs + ["Distinct blocker stays."], a2)
    assert kept == ["Distinct blocker stays.", a2["question"]]


def test_plate_hole_pattern_unbound_positions():
    dims = [_dim("length", 100, "100"), _dim("height", 60, "60"),
            _dim("height", 10, "10"),
            {"kind": "diameter", "value": 8.0, "raw_text": "4X Ø8",
             "confidence": 0.95, "count": 4}]
    sp = {"part_type": "plate_with_holes", "length": 100.0,
          "width": 60.0, "height": 10.0, "holes": []}
    a = assess_plate_evidence(dims, sp, [])
    assert a["status"] == "needs_clarification"
    assert "hole pattern" in a["question"]
