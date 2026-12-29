"""Phase 14 round2 worker G: FAIR_03 regression + segmentation r2.

Root cause of the FAIR_03 regression (VERIFIED after unit confirmation
at 84aba00 -> NEEDS CLARIFICATION at f4c72fe): the elevation view was
never lost — view type/bbox/circles were identical old vs round1.
``bridge_profile_gaps`` unioned every touching/overlapping collinear
segment pair and merged short arc-tessellation chords, rewriting dense
view geometry (FAIR_03 top: 916 -> 811 segs, 120 merges, all with
gap <= 0.5 pt; some fair1 views collapsed 183 -> 7 segs). The long
merged lines crossing the profile destroyed junction/endpoint/level
evidence downstream profile extraction relies on, so no builder
matched and thickness/circles went unassigned.

Fix (generic): collinear merge only across a genuine dash break —
positive gap >= 0.4 pt between pieces each at least twice the gap
long; leaf bridges require substantial incident edges; snap floor
lowered so tiny catalog views' tessellation is not decimated.
Plus: off-page neighbour arrowheads/ticks clipped on catalog crops,
``t = 2.0`` catalog thickness notes, circular-face/end-view evidence
for turned-part end views (closed outer profile is the circle).
"""
import math
from pathlib import Path

import pytest

from app.services.profile_extractor import bridge_profile_gaps
from app.services.sheet_segmenter import segment_pdf_sheet

REPO = Path(__file__).resolve().parents[2]
FAIR = REPO / "benchmark" / "real" / "fair-heldout-drawings" / "drawings"
FAIR2 = REPO / "benchmark" / "real" / "fair2-heldout-drawings" / "drawings"


def _sheet(folder, name):
    p = folder / name
    if not p.exists():
        pytest.skip(f"{name} not present")
    return segment_pdf_sheet(p)


# ---- bridge: only genuine dash breaks merge -------------------------------

def test_bridge_touching_collinear_pieces_not_unioned():
    # Outline split at a T-junction (vertical step line at x=50):
    # pieces already form a continuous edge; unioning them would
    # destroy the junction endpoint evidence.
    segs = [(0, 0, 50, 0), (50, 0, 100, 0), (50, 0, 50, 40),
            (100, 0, 100, 50), (100, 50, 0, 50), (0, 50, 0, 0)]
    out, counts = bridge_profile_gaps(segs, 100, 50)
    assert counts["collinear_merged"] == 0
    assert (0.0, 0.0, 50.0, 0.0) in out
    assert (50.0, 0.0, 100.0, 0.0) in out


def test_bridge_overlapping_collinear_pieces_not_unioned():
    segs = [(0, 0, 60, 0), (40, 0, 100, 0), (100, 0, 100, 50),
            (100, 50, 0, 50), (0, 50, 0, 0)]
    _, counts = bridge_profile_gaps(segs, 100, 50)
    assert counts["collinear_merged"] == 0


def test_bridge_genuine_dash_gap_still_merges():
    # Dashed edge: 20 pt dash pieces, 1 pt break.
    segs = [(0, 0, 100, 0), (100, 0, 100, 50), (100, 50, 60, 50),
            (59, 50, 39, 50), (38, 50, 0, 50), (0, 50, 0, 0)]
    out, counts = bridge_profile_gaps(segs, 100, 50)
    assert counts["collinear_merged"] >= 1
    assert any(abs(s[1] - 50) < 0.01 and abs(s[3] - 50) < 0.01
               and abs(abs(s[2] - s[0]) - 100) < 0.01 for s in out)


def test_bridge_short_chords_across_gap_not_merged():
    # Arc-tessellation chords (~1 pt) separated by a gap must not
    # become a long straight chord cutting across the circle/slot.
    segs = [(0, 0, 1, 0), (2, 0, 3, 0), (0, 10, 30, 10),
            (30, 10, 30, 40), (30, 40, 0, 40), (0, 40, 0, 10)]
    _, counts = bridge_profile_gaps(segs, 30, 40)
    assert counts["collinear_merged"] == 0


def test_bridge_dash_piece_shorter_than_gap_not_merged():
    # Pieces shorter than twice the break are not dash pieces.
    segs = [(0, 0, 3, 0), (5, 0, 8, 0), (0, 10, 30, 10),
            (30, 10, 30, 40), (30, 40, 0, 40), (0, 40, 0, 10)]
    _, counts = bridge_profile_gaps(segs, 30, 40)
    assert counts["collinear_merged"] == 0


def test_bridge_leaf_bridge_needs_substantial_incident_edges():
    # Two 1 pt chord leaves facing across a 1 pt gap: no bridge.
    segs = [(0, 0, 1, 0), (2, 0, 3, 0)]
    _, counts = bridge_profile_gaps(segs, 28, 28)
    assert counts["bridged"] == 0


def test_bridge_snap_does_not_decimate_tiny_view_tessellation():
    # Dense circle on a 28 pt catalog view: endpoint spacing ~0.12 pt
    # must survive snapping (a 0.15 pt floor collapsed ~600 clusters).
    pts = [(14 + 13 * math.cos(2 * math.pi * i / 700),
            14 + 13 * math.sin(2 * math.pi * i / 700)) for i in range(700)]
    segs = [(pts[i][0], pts[i][1], pts[(i + 1) % 700][0],
             pts[(i + 1) % 700][1]) for i in range(700)]
    out, _ = bridge_profile_gaps(segs, 28, 28)
    assert len(out) >= 650


# ---- FAIR_03 regression -----------------------------------------------------

def test_fair03_elevation_and_geometry_preserved():
    sheet = _sheet(FAIR, "FAIR_03_thorlabs_mt401_m.pdf")
    by = {v["view_type"]: v for v in sheet["views"]}
    assert set(by) == {"top", "front"}
    top, front = by["top"], by["front"]
    assert (top["w"], top["h"]) == (306.0, 172.8)
    assert (front["w"], front["h"]) == (306.0, 28.8)
    assert front["is_elevation"] is True
    assert len(top["circles"]) == 8
    # No collinear unioning of the dense stepped-plate geometry.
    assert (top.get("profile_repairs") or {}).get(
        "collinear_merged", 0) == 0
    assert len(top["segs"]) > 900


# ---- FAIR2_17 coupling: end views + elevation -------------------------------

def test_fair2_17_coupling_end_views_and_elevation():
    sheet = _sheet(FAIR2, "FAIR2_C04.pdf")
    views = sheet["views"]
    assert len(views) == 3
    side = next(v for v in views if v["view_type"] == "side")
    # Side elevation 41.09 x 28.32 pt = 29 x 20 mm at 0.706 mm/pt.
    assert side["is_elevation"] is True
    assert abs(side["w"] - 41.09) < 0.1 and abs(side["h"] - 28.32) < 0.1
    # Side circles are 7.1 pt = 5.0 mm at the drawing scale.
    assert len(side["circles"]) == 2
    for c in side["circles"]:
        assert abs(c["diameter"] - 7.1) < 0.2
    ends = [v for v in views if v is not side]
    for v in ends:
        # Closed outer profile is the centred Ø26.9 pt circle.
        assert v["circular_face"] is not None
        assert abs(v["circular_face"]["diameter_pt"] - 26.91) < 0.2
        assert v["end_view_likely"] is True
        # Tessellation preserved, not decimated/merged into chords.
        assert (v.get("profile_repairs") or {}).get(
            "collinear_merged", 0) == 0
        assert len(v["segs"]) > 1000


# ---- FAIR2_18 bracket: scale evidence ---------------------------------------

def test_fair2_18_scale_evidence_and_thickness_note():
    sheet = _sheet(FAIR2, "FAIR2_C05.pdf")
    by = {v["view_type"]: v for v in sheet["views"]}
    assert set(by) == {"front", "side", "top"}
    # Off-page neighbour arrowheads are clipped.
    for a in sheet["arrowheads"]:
        assert a["tip"][0] <= sheet["page_width_pt"] + 2
        assert a["tip"][1] <= sheet["page_height_pt"] + 2
    # Dual-unit dims + view extents give a consistent scale:
    # 29 mm / front width ~= 46.5 mm / front height ~= 1.178 mm/pt.
    assert len(sheet["dual_unit_dims"]) >= 8
    scale_w = 29.0 / by["front"]["w"]
    scale_h = 46.5 / by["front"]["h"]
    assert abs(scale_w - scale_h) < 0.01
    # "SUS316L t = 2.0 0.08\"" is a thickness note.
    notes = [n for n in sheet["thickness_notes"]
             if abs((n["value_mm"] or 0) - 2.0) < 0.01]
    assert notes


# ---- FAIR2_20 single view -----------------------------------------------------

def test_fair2_20_genuine_single_view():
    sheet = _sheet(FAIR2, "FAIR2_C07.pdf")
    assert len(sheet["views"]) == 1
    v = sheet["views"][0]
    assert v["is_elevation"] is False
    assert v["best_pair_score"] == 0.0
    for a in sheet["arrowheads"]:
        assert a["tip"][0] <= sheet["page_width_pt"] + 2
        assert a["tip"][1] <= sheet["page_height_pt"] + 2
