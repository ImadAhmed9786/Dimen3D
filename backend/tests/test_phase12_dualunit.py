"""Phase 12: dual-unit dimension classification/binding.

Dual dims split into tokens (stacked mm/inch, adjacent explicit
suffixes, bracketed) bind as ONE dimension with the secondary
validated at 25.4 within printed rounding; explicit-suffix, limit,
fit, tolerance, hole/thread/qty/angle callouts bind with recorded
values; revision dates and tolerance-block rows are non-geometric.
Safety invariant: a bare number with no pair/suffix/context evidence
stays unclassified and BLOCKING.
"""
from pathlib import Path

import pytest

from app.services.callout_classifier import classify_remaining_callouts
from app.services.unit_context import (
    bind_dual_unit_pairs, detect_unit_context, parse_dual_dimension,
    validate_dual_pair,
)

REPO = Path(__file__).resolve().parents[2]
FAIR = REPO / "benchmark" / "real" / "fair-heldout-drawings" / "drawings"


def _entries(*specs):
    """(text, x, y) -> callout entries with 24x14 bboxes."""
    return [{"text": t, "bbox": [x, y, x + 24, y + 14]} for t, x, y in specs]


def _unc(res):
    return [u["text"] for u in res["unclassified_callouts"]]


# ---- unit_context: pair validation ------------------------------------

def test_validate_stacked_pair_primary_per_sheet_context():
    b = validate_dual_pair("10.99", ".433", primary_unit="in")
    assert b["primary_unit"] == "in" and b["secondary_unit"] == "mm"
    assert b["primary_source"] == "sheet_unit_context"
    assert b["value_mm"] == pytest.approx(10.998, abs=0.01)
    assert b["rounding_error_mm"] < 0.02


def test_validate_explicit_suffix_pair():
    b = validate_dual_pair("8.0mm", "0.31in")
    assert b["primary_unit"] == "mm" and b["value_mm"] == pytest.approx(8.0)


def test_validate_rejects_ratio_mismatch_and_integer_pair():
    assert validate_dual_pair("10.99", ".500") is None
    assert validate_dual_pair("50", "2") is None        # counts/refs shape
    assert validate_dual_pair("8.0mm", "13.0mm") is None  # same unit
    assert validate_dual_pair("abc", ".433") is None


def test_parse_dual_dimension_string_forms():
    assert parse_dual_dimension("2.00 [50.8]")["primary_unit"] == "in"
    assert parse_dual_dimension("50.8 [2.00]")["primary_unit"] == "mm"
    assert parse_dual_dimension("8.0mm 0.31in")["value_mm"] == pytest.approx(8.0)
    assert parse_dual_dimension("6.0mm 13.0mm") is None   # two mm dims
    assert parse_dual_dimension("50.8 2.00") is None      # bare+bare: no evidence
    assert parse_dual_dimension("50.8 [3.00]") is None    # ratio mismatch


def test_detect_dual_declarations():
    r = detect_unit_context(["ALL DIMENSIONS ARE IN INCHES [MM]."])
    assert r["unit"] == "in" and r["dual"] and r["secondary_unit"] == "mm"
    r = detect_unit_context(
        ["DIMENSIONS ARE IN INCHES DUAL DIMENSIONS ARE IN MILLIMETERS."])
    assert r["unit"] == "in" and r["dual"] and r["secondary_unit"] == "mm"
    r = detect_unit_context(["MM SHEET TOLERANCES:", "INCH SHEET TOLERANCES:"])
    assert r["dual"] and r["unit"] is None  # dual proven, primary unnamed


def test_detect_stacked_dual_lines_establish_duality_not_primary():
    r = detect_unit_context(["12.70", ".500", "15.88", ".625"])
    assert r["dual"] and r["unit"] is None


def test_bind_pairs_requires_adjacency():
    far = _entries(("10.99", 0, 0), (".433", 400, 400))
    assert bind_dual_unit_pairs(far) == []
    near = _entries(("10.99", 100, 100), (".433", 102, 116))
    pairs = bind_dual_unit_pairs(near, primary_unit="in")
    assert len(pairs) == 1 and pairs[0]["indexes"] == [0, 1]


# ---- classifier: binding ----------------------------------------------

def test_classifier_stacked_dual_pair_binds_as_one_dimension():
    res = classify_remaining_callouts(
        _entries(("10.99", 100, 100), (".433", 102, 116),
                 ("DIMENSIONS ARE IN INCHES [MM]", 0, 500)))
    assert _unc(res) == []
    bound = res["bound_callouts"]
    assert {b["text"] for b in bound} == {"10.99", ".433"}
    assert bound[0]["kind"] == "dual_unit_dimension"
    assert bound[0]["dual"]["primary_unit"] == "in"
    # Mirrored visibly in non_geometric_callouts (never silently dropped).
    cats = {n["text"]: n["category"] for n in res["non_geometric_callouts"]}
    assert cats["10.99"] == "dual_unit_dimension"


def test_classifier_adjacent_explicit_and_merged_rows():
    res = classify_remaining_callouts([
        {"text": "8.0mm", "bbox": [100, 100, 140, 116]},
        {"text": "0.31in", "bbox": [102, 118, 138, 134]},
        {"text": "6.0mm 13.0mm", "bbox": [100, 300, 200, 316]},
        {"text": "0.24in 0.51in", "bbox": [102, 318, 198, 334]},
    ])
    assert _unc(res) == []
    assert len(res["bound_callouts"]) == 4


def test_classifier_explicit_suffix_single_binds():
    res = classify_remaining_callouts([{"text": "8.0mm", "bbox": None},
                                      {"text": "0.31in", "bbox": None}])
    assert _unc(res) == []
    vals = sorted(b["value_mm"] for b in res["bound_callouts"])
    assert vals == pytest.approx([7.874, 8.0])


def test_dual_sheet_single_binds_by_format_ambiguous_stays():
    entries = _entries(
        ("10.99", 100, 100), (".433", 102, 116),
        ("13.72", 300, 100), (".540", 302, 116),
        ("7.94", 500, 100),      # mm format (2dp), partner consumed
        ("3.000", 500, 300),     # inch format (3dp), partner consumed
        ("1.5", 500, 500),       # neither format: stays blocking
    )
    res = classify_remaining_callouts(entries, unit_context="in")
    assert _unc(res) == ["1.5"]
    by_text = {b["text"]: b for b in res["bound_callouts"]}
    assert by_text["7.94"]["unit"] == "mm"
    assert by_text["3.000"]["unit"] == "in"
    assert by_text["3.000"]["value_mm"] == pytest.approx(76.2)


def test_bare_number_without_evidence_stays_blocking():
    res = classify_remaining_callouts(
        _entries(("65.00", 100, 100), ("128.0", 300, 100),
                 ("DIMENSIONS ARE IN MILLIMETERS", 0, 500)))
    assert sorted(_unc(res)) == ["128.0", "65.00"]
    assert "bound_callouts" not in res


def test_limit_pair_binds_series_does_not():
    res = classify_remaining_callouts(
        _entries(("1.125", 100, 100), ("1.123", 100, 116)),
        unit_context="in")
    assert _unc(res) == []
    assert res["bound_callouts"][0]["kind"] == "limit_dimension"
    # Side-by-side position series with similar values: NOT limits.
    series = _entries(("128.0", 100, 100), ("135.0", 112, 100),
                      ("142.0", 124, 100), ("149.0", 136, 100))
    res = classify_remaining_callouts(series, unit_context="mm")
    assert len(_unc(res)) == 4


@pytest.mark.parametrize("text,kind", [
    ("8 h11", "fit_dimension"),
    ("H9", "fit_callout"),
    ("8 ±0.5", "tolerance_dimension"),
    ("0.5 ±0.25", "tolerance_dimension"),
    (".201 THRU (6)", "hole_callout"),
    (".506 HEX THRU", "hole_callout"),
    ("5/16-18 UNC", "thread_callout"),
    ('8X #4-40 x 0.375" SCREW', "thread_callout"),
    ("2X .165", "quantity_dimension"),
    ("4X16", "quantity_dimension"),
    (".430 (6)", "quantity_dimension"),
    ("60.0° (TYP)", "angle_callout"),
])
def test_bound_callout_kinds(text, kind):
    res = classify_remaining_callouts(
        [{"text": text, "bbox": None}], unit_context="mm")
    assert _unc(res) == [], text
    assert res["bound_callouts"][0]["kind"] == kind


@pytest.mark.parametrize("text,category", [
    ("6/18/2019 N. LAWRENCE", "revision_table"),
    ("SINNEMA 7/18/14", "revision_table"),
    ("09/01/2025", "revision_table"),
    ("20210328", "revision_table"),
    ("X ± 0.50 MM", "tolerance_block"),
    ("X.XX ± 0.004 IN", "tolerance_block"),
    ("ANGLES ± 2°", "tolerance_block"),
    ("TWO PLACE DECIMAL 0.01", "tolerance_block"),
    ("0-10 ±0.5 ±0.15 ±0.10", "tolerance_block"),
    ("(0) (0.0) (0.00)", "tolerance_block"),
    ("±0.5", "tolerance_block"),
    ("0.005 B C", "gdt_frame"),
    ("SHEET 1of 2", "title_block"),
])
def test_non_geometric_phase12(text, category):
    res = classify_remaining_callouts([{"text": text, "bbox": None}])
    assert _unc(res) == [], text
    assert res["non_geometric_callouts"][0]["category"] == category


def test_dimension_symbols_stay_blocking():
    res = classify_remaining_callouts(
        [{"text": t, "bbox": None} for t in ("D1", "B13", "L2")])
    assert sorted(_unc(res)) == ["B13", "D1", "L2"]


def test_empty_input_backward_compatible():
    assert classify_remaining_callouts([]) == {
        "non_geometric_callouts": [], "unclassified_callouts": []}


# ---- fair held-out sheets (regression counts) --------------------------

# ---- Phase 12 round 3: descriptor callouts + unit primary -------------

@pytest.mark.parametrize("text,kind", [
    ("M6 x 1.0 MOUNTING HOLE", "thread_callout"),
    ("M6 x 1.0 TAPPED THRU", "thread_callout"),
    ("M6 x 1.0 MOUNTING THRU HOLE", "thread_callout"),
    ("M4 x 0.7 MOUNTING HOLE", "thread_callout"),
    ("FOR M6 CAP SCREW", "thread_callout"),
    ("WITH M6 CAP SCREW", "thread_callout"),
    ("M6 [1/4-20] CAP SCREW", "thread_callout"),
    ("FOR USE WITH 1/4in [M6]", "thread_callout"),
    ("FOR USE WITH M6 (1/4in)", "thread_callout"),
    ("#4-40 LOCKING SET SCREW", "thread_callout"),
    ("THREADED 30mm", "thread_callout"),
    ("6.7mm [ 0.27in] CLEARANCE HOLE", "dual_unit_dimension"),
    ("6.7mm [ 0.27in] CLEARANCE SLOT", "dual_unit_dimension"),
    ("FOR USE WITH 1/8in DOWEL PIN", "hole_callout"),
    ("8 PLACES", "places_callout"),
    ("3 PLACES (INDICATED BY 'X')", "places_callout"),
    ("CL", "centerline_callout"),
    ("CL 0.98in", "centerline_callout"),
    ("[0.11in] DEEP", "depth_callout"),
    ("[0.23in] DEEP", "depth_callout"),
    ("[1.3mm] HEX", "hex_callout"),
    ("4.763 STK", "stock_callout"),
    ("2X 10.0 X 45", "chamfer_callout"),
])
def test_descriptor_callout_kinds(text, kind):
    res = classify_remaining_callouts(
        [{"text": text, "bbox": None}], unit_context="mm")
    assert _unc(res) == [], text
    assert res["bound_callouts"][0]["kind"] == kind, text
    # Mirrored visibly, never silently dropped.
    assert res["non_geometric_callouts"][0]["category"] == kind


def test_descriptor_callout_values_recorded():
    res = classify_remaining_callouts(
        [{"text": t, "bbox": None} for t in (
            "M6 x 1.0 MOUNTING HOLE", "6.7mm [ 0.27in] CLEARANCE HOLE",
            "8 PLACES", "CL 0.98in", "[0.11in] DEEP", "4.763 STK",
            "2X 10.0 X 45", "M6 [1/4-20] CAP SCREW")],
        unit_context="mm")
    by = {b["text"]: b for b in res["bound_callouts"]}
    assert by["M6 x 1.0 MOUNTING HOLE"]["pitch"] == 1.0
    assert by["M6 x 1.0 MOUNTING HOLE"]["value_mm"] == 6.0
    dual = by["6.7mm [ 0.27in] CLEARANCE HOLE"]
    assert dual["value_mm"] == pytest.approx(6.7)
    assert dual["dual"]["secondary_unit"] == "in"
    assert by["8 PLACES"]["quantity"] == 8
    assert by["CL 0.98in"]["value_mm"] == pytest.approx(24.892)
    assert by["[0.11in] DEEP"]["value_mm"] == pytest.approx(2.794)
    assert by["[0.11in] DEEP"]["bracketed"] is True
    assert by["4.763 STK"]["value_mm"] == pytest.approx(4.763)
    cham = by["2X 10.0 X 45"]
    assert cham["quantity"] == 2 and cham["angle_deg"] == 45.0
    assert by["M6 [1/4-20] CAP SCREW"]["secondary_thread"] == "1/4-20"


@pytest.mark.parametrize("text,category", [
    ("w w w . t h o r l a b s . c o m", "catalog_meta"),
    ("FRACTIONAL 1/32", "tolerance_block"),
    ("ANGULAR: MACH 1 BEND 5", "tolerance_block"),
    ("AV 22/AUG/13", "revision_table"),
    ("ZM 21/APR/22", "revision_table"),
    ("REDRAWN CG 08/SEP/14", "revision_table"),
])
def test_non_geometric_round3(text, category):
    res = classify_remaining_callouts([{"text": text, "bbox": None}])
    assert _unc(res) == [], text
    assert res["non_geometric_callouts"][0]["category"] == category


def test_descriptor_safety_negatives_stay_blocking():
    # Rectangle size is not a chamfer; prose dimensions and bare
    # numbers still block; junk descriptors do not bind.
    res = classify_remaining_callouts(
        [{"text": t, "bbox": None} for t in (
            "100 X 60", "shaft diameter is 36 mm", "65.00",
            "FOR M6 SOMETHING ELSE", "M6 x 1.0 MOUNTING HOLE FOR WIDGETS")],
        unit_context="mm")
    assert sorted(_unc(res)) == sorted(
        ["100 X 60", "shaft diameter is 36 mm", "65.00",
         "FOR M6 SOMETHING ELSE", "M6 x 1.0 MOUNTING HOLE FOR WIDGETS"])


def test_bracketed_secondary_is_not_primary_evidence():
    # mm-primary dual sheet: bracketed [inch] mentions must not make
    # the sheet read as conflicting (was mm 7.7 vs in 5.8).
    texts = (["13.9mm", "0.55in", "25.0mm", "0.98in",
              "61.0mm", "2.40in", "127.0mm", "5.00in"]
             + ["6.7mm [0.27in] CLEARANCE HOLE"] * 4
             + ["M6 x 1.0 MOUNTING HOLE", "METRIC BRACKET"])
    r = detect_unit_context(texts)
    assert r["unit"] == "mm" and r["dual"] and r["secondary_unit"] == "in"
    assert r["scores"]["in"] == 0.0
    assert any(e["kind"] == "dual_secondary" and e["weight"] == 0.0
               for e in r["evidence"])


def test_explicit_primary_declaration_wins_over_secondary():
    # Declared mm primary, dual inches secondary, plus an isolated
    # inch hardware suffix: declaration resolves.
    r = detect_unit_context([
        "DUAL DIMENSIONS ARE IN INCHES.",
        "DIMENSIONS ARE IN MILLIMETERS",
        "FRACTIONAL 1/32", '0.08"'])
    assert r["unit"] == "mm" and r["dual"] and r["secondary_unit"] == "in"
    assert r["confidence"] >= 0.9
    # Inch primary with mm conversions printed first still resolves
    # inch: print order never overrides the declaration.
    r = detect_unit_context([
        "ALL DIMENSIONS ARE IN INCHES [MM].",
        "12.70", ".500", "15.88", ".625", "10.99", ".433"])
    assert r["unit"] == "in" and r["secondary_unit"] == "mm"


def test_stacked_explicit_pairs_resolve_primary_without_declaration():
    r = detect_unit_context(
        ["19.1mm", "0.75in", "9.5mm", "0.38in", "29.8mm", "1.18in",
         "M6 x 1.0 TAPPED THRU", "FOR USE WITH 1/4in [M6]"])
    assert r["unit"] == "mm" and r["dual"] and r["secondary_unit"] == "in"


@pytest.mark.parametrize("fid,max_unc", [
    ("FAIR_01", 0), ("FAIR_02", 0), ("FAIR_03", 0), ("FAIR_04", 0),
    ("FAIR_07", 0), ("FAIR_08", 6), ("FAIR_09", 11), ("FAIR_10", 0),
    ("FAIR_11", 0), ("FAIR_12", 0), ("FAIR_13", 0), ("FAIR_14", 0),
    ("FAIR_15", 0), ("FAIR_16", 20), ("FAIR_17", 0),
    ("FAIR_18", 1),
])
def test_fair_sheet_unclassified_counts(fid, max_unc):
    pytest.importorskip("fitz")
    files = sorted(FAIR.glob(fid + "*.pdf"))
    if not files:
        pytest.skip("fair drawings not present")
    from app.services.dim_line_parser import parse_vector_pdf_dimensions
    from app.services.sheet_segmenter import segment_pdf_sheet
    sheet = segment_pdf_sheet(files[0])
    parsed = parse_vector_pdf_dimensions(sheet, pdf_path=files[0])
    res = classify_remaining_callouts(
        parsed.get("remaining_callouts") or [],
        sheet.get("excluded_boxes") or [])
    assert len(res["unclassified_callouts"]) <= max_unc, (
        fid, [u["text"] for u in res["unclassified_callouts"]])


# ---- Phase 12 round 5: close-sheet blockers ---------------------------

def test_thread_pitch_fragment_binds_with_m_context():
    # "X 0.4 THRU" alone: pitch recorded, nominal unresolved.
    res = classify_remaining_callouts(
        [{"text": "X 0.4 THRU", "bbox": [227, 355, 270, 367]}],
        unit_context="mm")
    assert _unc(res) == []
    b = res["bound_callouts"][0]
    assert b["kind"] == "thread_callout" and b["pitch"] == 0.4
    assert b["fragment"] is True and b["nominal"] is None
    # Nearby M-size head fills nominal + quantity.
    res = classify_remaining_callouts(
        [{"text": "2X M2", "bbox": [199, 355, 225, 367]},
         {"text": "X 0.4 THRU", "bbox": [227, 355, 270, 367]}],
        unit_context="mm")
    b = [x for x in res["bound_callouts"]
         if x["text"] == "X 0.4 THRU"][0]
    assert b["nominal"] == 2.0 and b["quantity"] == 2
    assert b["diameter_mm"] == 2.0 and b["pitch"] == 0.4
    # A pitch-sized value without THRU/TAP syntax stays blocking.
    res = classify_remaining_callouts(
        [{"text": "X 0.4", "bbox": None}], unit_context="mm")
    assert _unc(res) == ["X 0.4"]


def test_hole_and_thread_callouts_carry_qty_diameter():
    res = classify_remaining_callouts(
        [{"text": t, "bbox": None} for t in (
            "6X 4.0 THRU", "4X M3 X 0.5 THRU", "2X M2 X 0.4 THRU")],
        unit_context="mm")
    by = {b["text"]: b for b in res["bound_callouts"]}
    hole = by["6X 4.0 THRU"]
    assert hole["quantity"] == 6 and hole["diameter_mm"] == 4.0
    assert hole["thru"] is True
    thr = by["4X M3 X 0.5 THRU"]
    assert thr["quantity"] == 4 and thr["nominal"] == 3.0
    assert thr["pitch"] == 0.5 and thr["diameter_mm"] == 3.0
    assert by["2X M2 X 0.4 THRU"]["quantity"] == 2


def test_adjacent_explicit_bracketed_depth_is_one_dual():
    # "2.67mm [0.11in] DEEP" split by the line merger: one dual
    # depth, both entries visible with primary/secondary roles.
    res = classify_remaining_callouts([
        {"text": "2.67mm", "bbox": [53, 32, 84, 43]},
        {"text": "[0.11in] DEEP", "bbox": [86, 32, 135, 43]},
    ], unit_context="mm")
    assert _unc(res) == []
    by = {b["text"]: b for b in res["bound_callouts"]}
    prim, sec = by["2.67mm"], by["[0.11in] DEEP"]
    assert prim["dual_role"] == "primary" and prim["depth_mm"] == 2.67
    assert prim["secondary_value"] == 0.11
    assert prim["secondary_unit"] == "in"
    assert sec["dual_role"] == "secondary"
    assert sec["dual_partner_text"] == "2.67mm"


def _sheet(words, excluded=None, unit_context=None):
    return {"words": words, "views": [], "excluded_boxes": excluded or [],
            "arrowheads": [], "thin_segs": [], "units": "mm",
            "units_explicit": True, "unit_context": unit_context or {}}


def test_parser_dual_diameter_and_inch_thread_leaders():
    from app.services.dim_line_parser import parse_vector_pdf_dimensions
    words = [
        (342, 308, 403, 319, "6.0mm[Ø0.24in]"),
        (405, 308, 424, 319, "THRU"), (426, 308, 447, 319, "HOLE"),
        (333, 327, 338, 338, "4"), (340, 327, 369, 338, "PLACES"),
        (307, 353, 322, 364, "SM1"),
        (325, 353, 369, 364, "(Ø1.035-40)"),
        (371, 353, 394, 364, "SERIES"),
        (397, 353, 432, 364, "INTERNAL"),
        (435, 353, 465, 364, "THREAD"), (467, 353, 486, 364, "THRU"),
        (307, 372, 344, 383, "Ø22.9mm"),
        (346, 372, 381, 383, "(Ø0.90in)"),
        (383, 372, 409, 383, "CLEAR"), (411, 372, 448, 383, "APERTURE"),
        (294, 89, 351, 101, "6X 4.0 THRU"),
    ]
    parsed = parse_vector_pdf_dimensions(
        _sheet(words, unit_context={"dual": True, "unit": "mm",
                                    "secondary_unit": "in"}))
    leaders = parsed["leader_callouts"]
    by_raw = {lc["raw_text"]: lc for lc in leaders}
    rod = by_raw["6.0mm[Ø0.24in] THRU HOLE"]
    assert rod["kind"] == "diameter" and rod["diameter_mm"] == 6.0
    assert rod["quantity"] == 4 and rod["secondary_value"] == 0.24
    assert rod["secondary_unit"] == "in" and rod["thru"] is True
    thr = [lc for lc in leaders if lc["kind"] == "thread"][0]
    assert thr["thread"] == "1.035-40" and thr["tpi"] == 40
    assert thr["diameter_mm"] == pytest.approx(26.289)
    assert thr["quantity"] == 1
    ap = by_raw["Ø22.9mm (Ø0.90in) CLEAR APERTURE"]
    assert ap["diameter_mm"] == 22.9 and ap["secondary_value"] == 0.9
    hole = by_raw["6X 4.0 THRU"]
    assert hole["quantity"] == 6 and hole["diameter_mm"] == 4.0
    # No inch-as-mm phantom diameters survive.
    assert all(lc["value_mm"] > 1.0 for lc in leaders)


def test_parser_rescues_thread_fragment_from_excluded_box():
    from app.services.dim_line_parser import parse_vector_pdf_dimensions
    words = [
        (199, 355, 209, 367, "2X"), (212, 355, 225, 367, "M2"),
        (227, 355, 232, 367, "X"), (235, 355, 247, 367, "0.4"),
        (249, 355, 270, 367, "THRU"),
    ]
    excluded = [{"kind": "isometric_view", "bbox": [45, 302, 228, 572]}]
    parsed = parse_vector_pdf_dimensions(_sheet(words, excluded))
    texts = [c["text"] for c in parsed["remaining_callouts"]]
    assert "2X M2 X 0.4 THRU" in texts
    res = classify_remaining_callouts(
        parsed["remaining_callouts"], excluded, unit_context="mm")
    assert _unc(res) == []
    b = res["bound_callouts"][0]
    assert b["kind"] == "thread_callout" and b["quantity"] == 2
    assert b["nominal"] == 2.0 and b["pitch"] == 0.4
