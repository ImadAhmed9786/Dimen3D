"""Phase 15 round 6 worker S.

Generic, gates unchanged, never guess:
- companion-elevation step evidence (cad_verifier): shoulder
  levels paired against axial labels prove plate thickness /
  boss-pad protrusion; a concentric circle with no elevation step
  line at its radius keeps a precise depth blocker (FAIR3_06
  Ø31.954/32.958, Ø4.907 bolt pads, 6.35 plate);
- aligned-comparison fill fractions name a PARTIALLY cap's cause
  (FAIR3_14 CHECK_C: model bore/slot void vs filled drawing mask);
- spurious circumscribed view circles rejected with reason
  (FAIR3_13 top Ø62.937), isometric angle-bracket evidence from
  diagonal pitch-chain label arithmetic (FAIR3_03), V-notch
  profile detection (FAIR3_13);
- pin / screw-thread fastener specs parsed structured
  (FAIR3_11 '6 MM DIA. X 5/16 LG. TARGET',
  '3/8-24UNF-2B Socket Head Cap Screw'), depth never guessed.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.cad_verifier import elevation_step_evidence
from app.services.dim_line_parser import (
    parse_pin_spec, parse_screw_thread_spec, parse_vector_pdf_dimensions)
from app.services.profile_extractor import (
    detect_v_notch_profile, filter_spurious_view_circles,
    isometric_angle_bracket_evidence)
from app.services.sheet_segmenter import segment_pdf_sheet

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"


# --- elevation step evidence (synthetic) -----------------------------

def _hub_esegs():
    # Plate 3.175-9.525 OD55.88, pads protruding both sides,
    # inner step Ø29.6 over the protrusions only.
    segs = []
    for r in (27.94, -27.94):
        segs.append((3.175, r, 9.525, r))
    for r in (14.8, -14.8):
        segs.append((0.0, r, 3.175, r))
        segs.append((9.525, r, 12.7, r))
    for r in (24.2, -24.2):  # pad projection edges
        segs.append((0.0, r, 3.175, r))
        segs.append((9.525, r, 12.7, r))
    for a in (0.0, 3.175, 9.525, 12.7):
        segs.append((a, 14.3, a, 27.94))
        segs.append((a, -27.94, a, -14.3))
    return segs


def test_elevation_step_evidence_plate_and_pads():
    ev = elevation_step_evidence(
        _hub_esegs(), [29.598, 31.954, 32.958], [12.7, 6.35],
        bolt_circle={"pcd_mm": 47.625, "hole_diameter_mm": 4.313,
                     "pad_diameter_mm": 4.907})
    pair = ev["label_level_pairs"][0]
    assert pair["label_mm"] == 6.35
    assert (pair["level_lo_mm"], pair["level_hi_mm"]) == (3.175, 9.525)
    assert pair["protrusion_lo_mm"] == pair["protrusion_hi_mm"] == 3.175
    assert ev["bolt_pad"]["axial_intervals_mm"] == [
        [0.0, 3.175], [9.525, 12.7]]
    conc = {c["diameter_mm"]: c for c in ev["concentric"]}
    assert conc[29.598]["depth_determined"] is True
    # No step line at these radii: depth stays undetermined.
    assert conc[31.954]["depth_determined"] is False
    assert conc[32.958]["depth_determined"] is False
    assert "no companion elevation step line" in conc[31.954]["evidence"]


def test_elevation_step_evidence_empty():
    ev = elevation_step_evidence([], [10.0], [5.0])
    assert ev["concentric"] == [] and ev["bolt_pad"] is None


# --- FAIR3_06 real sheet ----------------------------------------------

def test_fair3_06_companion_levels():
    path = FAIR3 / "FAIR3_C02.pdf"
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    sheet = segment_pdf_sheet(path)
    parsed = parse_vector_pdf_dimensions(sheet, pdf_path=path)
    mm = parsed["mm_per_pt"]
    side = next(v for v in sheet["views"] if v["view_type"] == "side")
    x0, y0 = side["bbox"][0], side["bbox"][1]
    h = side["bbox"][3] - side["bbox"][1]
    esegs = [((s[0] - x0) * mm, (s[1] - y0 - h / 2.0) * mm,
              (s[2] - x0) * mm, (s[3] - y0 - h / 2.0) * mm)
             for s in side["segs"]]
    ev = elevation_step_evidence(
        esegs, [31.954, 32.958], [12.7, 6.35],
        bolt_circle={"pcd_mm": 47.625, "hole_diameter_mm": 4.313,
                     "pad_diameter_mm": 4.907})
    pair = ev["label_level_pairs"][0]
    assert (pair["level_lo_mm"], pair["level_hi_mm"]) == (3.175, 9.525)
    assert ev["bolt_pad"] is not None
    assert all(not c["depth_determined"] for c in ev["concentric"])


# --- spurious circles / V-block (FAIR3_13) ----------------------------

def test_filter_spurious_circumscribed_circle():
    circles = [
        {"cx": 31.8, "cy": 31.8, "diameter": 88.99,
         "segment_count": 8},
        {"cx": 14.0, "cy": 14.0, "diameter": 22.57,
         "segment_count": 4},
        # Oversize many-segment arc: kept for the caller.
        {"cx": 31.8, "cy": 31.8, "diameter": 90.0,
         "segment_count": 64},
    ]
    kept, rejected = filter_spurious_view_circles(circles, 63.6, 63.6)
    assert [c["diameter"] for c in kept] == [22.57, 90.0]
    assert len(rejected) == 1
    assert "circumscribed" in rejected[0]["reason"]


def test_fair3_13_top_circle_is_spurious():
    path = FAIR3 / "FAIR3_D03.pdf"
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    sheet = segment_pdf_sheet(path)
    top = next(v for v in sheet["views"] if v["view_type"] == "top")
    w = top["bbox"][2] - top["bbox"][0]
    h = top["bbox"][3] - top["bbox"][1]
    circles = [{"cx": c["cx"] - top["bbox"][0],
                "cy": c["cy"] - top["bbox"][1],
                "diameter": c["diameter"],
                "segment_count": c.get("segment_count")}
               for c in top["circles"]]
    kept, rejected = filter_spurious_view_circles(circles, w, h)
    assert len(rejected) == 1
    assert rejected[0]["circle"]["diameter"] == pytest.approx(
        88.99, abs=0.1)
    assert all(c["diameter"] < 30.0 for c in kept)


def test_detect_v_notch_profile():
    prof = detect_v_notch_profile(
        [[0, 0], [45, 0], [45, 40], [22.5, 17.5], [0, 40]],
        angle_deg=90.0)
    assert prof["width_mm"] == 45.0 and prof["height_mm"] == 40.0
    assert prof["notch_depth_mm"] == 22.5
    assert prof["included_angle_deg"] == pytest.approx(90.0, abs=0.1)
    # Wrong angle / plain rectangle never qualify.
    assert detect_v_notch_profile(
        [[0, 0], [45, 0], [45, 40], [22.5, 17.5], [0, 40]],
        angle_deg=60.0) is None
    assert detect_v_notch_profile(
        [[0, 0], [45, 0], [45, 40], [0, 40]]) is None


# --- isometric angle bracket (FAIR3_03) -------------------------------

def test_isometric_angle_bracket_evidence():
    dims = [{"value_mm": v, "axis": a} for v, a in [
        (160, "V"), (7.5, "V"), (40, "D"), (24, "D"), (40, "D"),
        (40, "D"), (40, "D"), (20, "D"), (80, "D"), (160, "D")]]
    ev = isometric_angle_bracket_evidence(
        dims, [{"kind": "diameter", "value_mm": 9.0}])
    assert ev["leg_mm"] == 160.0 and ev["width_mm"] == 80.0
    assert ev["hole_positions_mm"] == [20.0, 60.0, 100.0, 140.0]
    assert ev["hole_rows"] == 2 and ev["row_spacing_mm"] == 40.0
    assert ev["thickness_candidates_mm"] == [7.5, 24.0]
    assert "not dimensioned" in ev["blockers"][0]
    # No pitch chain closing on the leg: no evidence invented.
    assert isometric_angle_bracket_evidence(
        dims[:5], [{"kind": "diameter", "value_mm": 9.0}]) is None


def test_fair3_03_diagonal_dims_feed_bracket_evidence():
    path = FAIR3 / "FAIR3_B01.pdf"
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    sheet = segment_pdf_sheet(path)
    parsed = parse_vector_pdf_dimensions(sheet, pdf_path=path)
    ev = isometric_angle_bracket_evidence(
        parsed["linear_dims"], parsed["leader_callouts"])
    assert ev is not None
    assert ev["leg_mm"] == 160.0 and ev["width_mm"] == 80.0
    assert ev["hole_diameter_mm"] == 9.0


# --- pin / screw specs (FAIR3_11) -------------------------------------

def test_parse_pin_spec():
    spec = parse_pin_spec("6 MM DIA. X 5/16 LG. TARGET",
                          primary_unit="in")
    assert spec["diameter_mm"] == 6.0
    assert spec["length_mm"] == pytest.approx(7.9375)
    assert spec["role"] == "target"
    # Bare fraction with no sheet unit: length unresolved, not guessed.
    spec2 = parse_pin_spec("6 MM DIA. X 5/16 LG.")
    assert spec2["length_mm"] is None
    assert spec2["depth_determined"] is False
    assert parse_pin_spec("OUTSIDE DIAMETER 4.480") is None


def test_parse_screw_thread_spec():
    spec = parse_screw_thread_spec(
        "3/8-24UNF-2B Socket Head Cap Screw")
    assert spec["designation"] == "3/8-24UNF-2B"
    assert spec["major_mm"] == pytest.approx(9.525)
    assert spec["pitch_mm"] == pytest.approx(25.4 / 24, abs=1e-3)
    assert spec["internal"] is True
    assert spec["head"] == "socket head cap screw"
    assert spec["depth_mm"] is None
    assert "not dimensioned" in spec["blocker"]
    assert parse_screw_thread_spec("1.500 WIDTH") is None
