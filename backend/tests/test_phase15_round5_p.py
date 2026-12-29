"""Phase 15 round 5 worker P.

Generic, gates unchanged, never guess:
- raster ortho image split into front/side ink subviews (segmenter);
- letter dims keyed to a spec table (OD/bore/W/flats/M-thread) and
  to a variant A/B/C table over a raster isometric view (dim parser),
  table values authoritative, raster ink never calibrates scale,
  undimensioned hole features stay precise blocking issues;
- fair1 regression fixes in owned files: stacked dual stock
  ('.188' over '4.763 STK') is not a mm span; explicit-suffix dual
  pairs ('12.5mm' over '0.49in') prove the primary unit.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.dim_line_parser import (
    _parse_raster_spec_table, _parse_raster_variant_table,
    parse_vector_pdf_dimensions)
from app.services.sheet_segmenter import (
    _dual_unit_dims, _raster_ortho_subviews, segment_pdf_sheet)

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"
FAIR1 = REPO / "benchmark" / "real" / "fair-heldout-drawings" / "drawings"


def _words(rows):
    """rows: list of (y, [(x, text), ...]) -> sheet word tuples."""
    out = []
    for y, toks in rows:
        for x, txt in toks:
            out.append((float(x), float(y), float(x + 8 * len(txt)),
                        float(y + 10), txt))
    return out


# --- segmenter: raster subview split --------------------------------

def test_raster_ortho_subviews_front_side():
    comps = [
        {"bbox": [60.0, 150.0, 108.0, 194.0], "w": 48.0, "h": 44.0,
         "area": 900},
        {"bbox": [150.0, 151.0, 164.0, 194.0], "w": 14.0, "h": 43.0,
         "area": 350},
        {"bbox": [24.0, 135.0, 39.0, 140.0], "w": 15.0, "h": 5.0,
         "area": 60},  # letter glyphs never join a group
    ]
    subs = _raster_ortho_subviews(comps, 160.0, 80.0)
    assert [s["view_type"] for s in subs] == ["front", "side"]
    assert subs[0]["bbox"] == [60.0, 150.0, 108.0, 194.0]
    assert subs[1]["w"] == 14.0


def test_raster_ortho_subviews_ambiguous_two_faces():
    comps = [
        {"bbox": [10.0, 10.0, 58.0, 54.0], "w": 48.0, "h": 44.0,
         "area": 900},
        {"bbox": [80.0, 10.0, 128.0, 54.0], "w": 48.0, "h": 44.0,
         "area": 900},
    ]
    assert _raster_ortho_subviews(comps, 160.0, 80.0) == []


def test_dual_unit_dims_explicit_suffix_pairs():
    words = _words([
        (100, [(100, "12.5mm")]),
        (112, [(104, "0.49in")]),
        (140, [(100, "25.0mm")]),
        (152, [(104, "0.98in")]),
    ])
    dual = _dual_unit_dims(words)
    assert len(dual) == 2
    assert all(d["primary"] == "mm" for d in dual)
    assert dual[0]["mm"] == 12.5 and dual[0]["inch"] == 0.49


# --- dim parser: spec / variant tables -------------------------------

_SPEC_WORDS = _words([
    (440, [(14, "Bore"), (50, "(B)"), (150, "30"), (170, "mm"),
           (300, "Bore"), (340, "Tolerance"), (430, "+0.050"),
           (470, "mm")]),
    (455, [(14, "Outer"), (60, "Diameter"), (120, "(OD)"),
           (150, "54"), (170, "mm"), (300, "Clearance"),
           (370, "Diameter"), (430, "(C)"), (450, "MAX"),
           (480, "59.2"), (510, "mm")]),
    (470, [(14, "Width"), (60, "(W)"), (150, "15"), (170, "mm")]),
    (485, [(14, "Threaded"), (80, "Mounting"), (140, "Hole"),
           (180, "M6"), (300, "Distance"), (360, "Across"),
           (410, "Flats"), (450, "(F)"), (480, "50"), (500, "mm")]),
])


def test_parse_raster_spec_table():
    entries = _parse_raster_spec_table(_SPEC_WORDS)
    by_sym = {e["symbol"]: e for e in entries if e["symbol"]}
    assert by_sym["B"]["value_mm"] == 30.0
    assert by_sym["OD"]["value_mm"] == 54.0
    assert by_sym["W"]["value_mm"] == 15.0
    assert by_sym["F"]["value_mm"] == 50.0
    assert by_sym["C"]["value_mm"] == 59.2
    thread = [e for e in entries if e["unit"] == "thread"]
    assert len(thread) == 1 and thread[0]["value"] == 6.0
    # Tolerance cell excluded.
    assert all("Tolerance" not in e["label"] for e in entries)


def test_parse_raster_variant_table():
    words = _words([
        (270, [(390, "Vise"), (430, "Part"), (480, "A"), (500, "B"),
               (520, "C")]),
        (290, [(394, "4”"), (423, "RCP4002"), (470, "4.163"),
               (495, "4.000"), (515, ".720")]),
        (300, [(394, "6”"), (423, "RCP6002"), (470, "5.538"),
               (495, "6.000"), (515, ".720")]),
        (310, [(394, "8”"), (423, "RCP8002"), (470, "7.093"),
               (495, "8.000"), (515, ".970")]),
    ])
    table = _parse_raster_variant_table(words, "mm")
    assert table is not None
    assert table["letters"] == ["A", "B", "C"]
    assert table["unit"] == "in" and table["unit_proven"]
    assert [v["id"] for v in table["variants"]] == [
        "RCP4002", "RCP6002", "RCP8002"]
    assert table["variants"][0]["envelope_mm"] == [
        105.74, 101.6, 18.288]


def _raster_sheet(words, subviews=None, iso=False):
    rv = {"bbox": [20.0, 130.0, 180.0, 215.0], "w": 160.0, "h": 85.0,
          "view_type": "isometric" if iso else "detail",
          "raster_subviews": subviews or [],
          "raster_hole_ink_candidates": (
              [{"bbox": [290.0, 290.0, 295.0, 297.0], "w": 5.0,
                "h": 7.0}] if iso else [])}
    return {"words": words, "views": [], "arrowheads": [],
            "excluded_boxes": [], "thin_segs": [], "units": None,
            "units_explicit": False, "unit_context": {},
            "raster_image_views": [rv]}


def test_spec_table_dims_never_calibrate_scale():
    subs = [
        {"view_type": "front", "bbox": [60.0, 148.0, 108.0, 194.0],
         "w": 48.0, "h": 46.0, "segs": [], "circles": []},
        {"view_type": "side", "bbox": [150.0, 151.0, 164.0, 194.0],
         "w": 14.0, "h": 43.0, "segs": [], "circles": []},
    ]
    parsed = parse_vector_pdf_dimensions(
        _raster_sheet(_SPEC_WORDS, subviews=subs))
    assert parsed["scale_calibrated"] is False
    assert parsed["mm_per_pt"] is None
    assert parsed["unit_used"] == "mm"
    assert parsed["unit_assumed"] is False
    linear = {(d["axis"], d["view_type"]): d["value_mm"]
              for d in parsed["linear_dims"]}
    assert linear[("H", "front")] == 54.0   # OD
    assert linear[("V", "front")] == 50.0   # flats
    assert linear[("H", "side")] == 15.0    # width
    leaders = {(d["kind"], d["value_mm"])
               for d in parsed["leader_callouts"]}
    assert ("diameter", 30.0) in leaders    # bore
    assert ("thread", 6.0) in leaders       # M6 mounting hole
    assert any("not dimensioned" in m for m in parsed["issues"])
    assert any("not to scale" in m for m in parsed["issues"])


def test_variant_table_envelope_and_hole_clarification():
    words = _words([
        (270, [(390, "Vise"), (430, "Part"), (480, "A"), (500, "B"),
               (520, "C")]),
        (290, [(394, "4”"), (423, "RCP4002"), (470, "4.163"),
               (495, "4.000"), (515, ".720")]),
        (300, [(394, "6”"), (423, "RCP6002"), (470, "5.538"),
               (495, "6.000"), (515, ".720")]),
    ])
    parsed = parse_vector_pdf_dimensions(
        _raster_sheet(words, iso=True))
    assert parsed["raster_variant_table"] is not None
    # No variant selected: no envelope dims invented.
    assert parsed["linear_dims"] == []
    assert any("Select a variant" in m and "undimensioned" in m
               for m in parsed["issues"])
    # Engineer-confirmed variant binds envelope, holes still block.
    parsed2 = parse_vector_pdf_dimensions(
        _raster_sheet(words, iso=True),
        symbol_values={"A": 4.163, "B": 4.0, "C": 0.72})
    vals = sorted(d["value_mm"] for d in parsed2["linear_dims"])
    assert vals == pytest.approx([18.288, 101.6, 105.74], abs=0.001)
    assert any("undimensioned" in m for m in parsed2["issues"])


# --- real sheets ------------------------------------------------------

def _segment_and_parse(path):
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    sheet = segment_pdf_sheet(path)
    return sheet, parse_vector_pdf_dimensions(sheet, pdf_path=path)


def test_fair3_16_ruland_collar_raster_spec():
    sheet, parsed = _segment_and_parse(FAIR3 / "FAIR3_D06.pdf")
    assert [v["view_type"] for v in sheet["views"]] == ["front", "side"]
    linear = {(d["axis"], d["view_type"]): d["value_mm"]
              for d in parsed["linear_dims"]}
    assert linear[("H", "front")] == 54.0
    assert linear[("V", "front")] == 50.0
    assert linear[("H", "side")] == 15.0
    assert parsed["scale_calibrated"] is False
    assert any("M6" in m and "not dimensioned" in m
               for m in parsed["issues"])


def test_fair3_18_conversion_plate_variant_envelope():
    sheet, parsed = _segment_and_parse(FAIR3 / "FAIR3_D08.pdf")
    table = parsed["raster_variant_table"]
    assert table is not None
    assert [v["envelope_mm"] for v in table["variants"]] == [
        [105.74, 101.6, 18.288],
        [140.665, 152.4, 18.288],
        [180.162, 203.2, 24.638],
    ]
    assert parsed["unit_assumed"] is False
    assert any("hole pattern" in m.lower() and "undimensioned" in m
               for m in parsed["issues"])


def test_fair1_14_stacked_dual_stock_not_mm_span():
    _sheet, parsed = _segment_and_parse(
        FAIR1 / "FAIR_14_lulzbot_frame-connector-gusset_v2.0.pdf")
    assert not any(".188" in m and "mismatch" in m
                   for m in parsed["issues"])
    assert all(abs(d["value_mm"] - 0.188) > 0.01
               for d in parsed["linear_dims"])


def test_fair1_03_dual_suffix_pairs_prove_mm():
    sheet, parsed = _segment_and_parse(
        FAIR1 / "FAIR_03_thorlabs_mt401_m.pdf")
    assert len(sheet["dual_unit_dims"]) >= 3
    assert sheet["units"] == "mm" and sheet["units_explicit"]
    assert parsed["unit_assumed"] is False
    assert not any(m.startswith("Units assumed")
                   for m in parsed["issues"])
