"""Phase 15 round2 worker E: leader-arrow pairing rejection, concentric
circle classification (PCD / outer diameter vs counterbore step),
diameter-leader matching (profile OD / pitch circle / dual-unit), and
interior-segment assignment.  Generic geometry only; unknown evidence
keeps blocking (never guessed).
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.arrowhead_detector import classify_arrow_pair
from app.services.cad_verifier import (
    classify_concentric_circles,
    classify_interior_segment,
    match_diameter_leader,
)
from app.services.glyph_label_ocr import pair_arrowhead_spans


def _arrow(tip, direction, length=9.0):
    n = math.hypot(*direction)
    return {"tip": list(tip),
            "dir": [direction[0] / n, direction[1] / n],
            "len_pt": length, "kind": "arrow"}


# -- arrow pairing -----------------------------------------------------------

def test_outward_diagonal_dimension_pairs():
    a = _arrow((0, 0), (-1, -1))
    b = _arrow((70, 70), (1, 1))
    assert classify_arrow_pair(a, b)["kind"] == "outward_dimension"
    assert len(pair_arrowhead_spans([a, b])) == 1


def test_long_inward_diagonal_leader_pair_rejected():
    # Pitch-circle leaders on opposite sides, shafts collinear through
    # the centre: arrows point inward over a long span.
    a = _arrow((0, 0), (1, 0.5), length=4.0)
    b = _arrow((88, 44), (-1, -0.5), length=4.0)
    assert classify_arrow_pair(a, b) is None
    assert pair_arrowhead_spans([a, b]) == []


def test_short_inward_diagonal_dimension_kept():
    a = _arrow((0, 0), (1, 1), length=4.0)
    b = _arrow((20, 20), (-1, -1), length=4.0)
    assert classify_arrow_pair(a, b)["kind"] == "inward_dimension"


def test_one_sided_alignment_leader_pair_rejected():
    # Joining line aligns with the first leader shaft only; the second
    # arrow points ~28 degrees off the joining line.
    a = _arrow((273.5, 318.5), (-0.8465, 0.5324))
    b = _arrow((177.6, 379.0), (0.4979, -0.8673))
    assert classify_arrow_pair(a, b) is None
    assert pair_arrowhead_spans([a, b]) == []


def test_long_inward_hv_pair_rejected_short_kept():
    a = _arrow((0, 0), (1, 0))
    far = _arrow((100, 0), (-1, 0))
    near = _arrow((30, 0), (-1, 0))
    assert classify_arrow_pair(a, far) is None
    assert classify_arrow_pair(a, near)["kind"] == "inward_dimension"


def test_near_axis_diagonal_is_not_horizontal():
    # 16-degree inward span: diagonal rules apply, not the H/V cap.
    a = _arrow((0, 0), (1, 0.29), length=4.0)
    b = _arrow((66, 19), (-1, -0.29), length=4.0)
    assert classify_arrow_pair(a, b) is None


# -- concentric circles ------------------------------------------------------

def test_concentric_pcd_and_od_not_counterbore():
    out = classify_concentric_circles(
        [63.1, 90.1, 140.2, 200.3, 230.35],
        center=(0, 0), pcd_values_mm=[90, 140, 200],
        profile_diameter_mm=230.3, modeled_diameters_mm=[63.1])
    kinds = {round(o["diameter_mm"]): o["kind"] for o in out}
    assert kinds == {63: "modeled", 90: "pitch_circle",
                     140: "pitch_circle", 200: "pitch_circle",
                     230: "outer_diameter"}
    assert not any(o["blocks_verified"] for o in out)


def test_concentric_pitch_circle_from_hole_centres():
    holes = [(23.8125 * math.cos(math.radians(60 * i)),
              23.8125 * math.sin(math.radians(60 * i))) for i in range(6)]
    out = classify_concentric_circles([28.6, 47.625], center=(0, 0),
                                      hole_centers=holes,
                                      modeled_diameters_mm=[28.6])
    assert out[1]["kind"] == "pitch_circle"


def test_concentric_unknown_step_still_blocks():
    out = classify_concentric_circles([28.6, 32.0], center=(0, 0),
                                      modeled_diameters_mm=[28.6])
    assert out[1]["kind"] == "counterbore_step_unknown"
    assert out[1]["blocks_verified"]


def test_concentric_outermost_at_view_extent_is_od():
    out = classify_concentric_circles([79.5, 124.0, 267.0, 280.64],
                                      view_extent_mm=284.0,
                                      modeled_diameters_mm=[79.5, 124.0,
                                                            267.0])
    assert out[-1]["kind"] == "outer_diameter"


def test_clustered_holes_are_not_pitch_circle():
    holes = [(25 * math.cos(math.radians(a)),
              25 * math.sin(math.radians(a))) for a in (0, 10, 20)]
    out = classify_concentric_circles([50.0], center=(0, 0),
                                      hole_centers=holes)
    assert out[0]["kind"] == "counterbore_step_unknown"


# -- diameter leaders --------------------------------------------------------

def test_diameter_leader_matches_profile_od_and_pitch_circle():
    holes = [(23.8125 * math.cos(math.radians(60 * i)),
              23.8125 * math.sin(math.radians(60 * i))) for i in range(6)]
    assert match_diameter_leader(
        55.88, circle_diameters_mm=[28.6, 32.0],
        profile_diameter_mm=55.81)["kind"] == "outer_diameter"
    m = match_diameter_leader(47.625, circle_diameters_mm=[28.6],
                              center=(0, 0), hole_centers=holes)
    assert m["kind"] == "pitch_circle" and m["hole_count"] == 6


def test_diameter_leader_dual_unit_inch_printed():
    m = match_diameter_leader(1.875, circle_diameters_mm=[47.625])
    assert m["kind"] == "circle" and m["unit_evidence"] == "inch_printed"


def test_diameter_leader_unmatched_stays_blocking():
    assert match_diameter_leader(
        55.88, circle_diameters_mm=[28.6, 47.0],
        profile_diameter_mm=50.0) is None
    # Quantity mismatch on a pitch circle does not match.
    holes = [(10 * math.cos(math.radians(90 * i)),
              10 * math.sin(math.radians(90 * i))) for i in range(4)]
    assert match_diameter_leader(20.0, center=(0, 0), hole_centers=holes,
                                 quantity=6) is None


# -- interior segments -------------------------------------------------------

_POLY = [(0, 0), (60, 0), (60, 40), (0, 40)]


def test_interior_segment_modeled_edge_overlap():
    seg = (10, 20, 50, 20)
    assert classify_interior_segment(
        seg, polygon=_POLY, modeled_edges=[(8, 20, 52, 20)]) == "modeled_edge"


def test_interior_segment_hole_centreline():
    seg = (0, 20, 60, 20)
    holes = [{"cx": 15, "cy": 20, "dias": [6]},
             {"cx": 45, "cy": 20, "dias": [6]}]
    assert classify_interior_segment(seg, polygon=_POLY,
                                     holes=holes) == "hole_centreline"


def test_interior_segment_boundary_chord_at_modeled_level():
    seg = (0, 15, 60, 15)
    assert classify_interior_segment(
        seg, polygon=_POLY, modeled_levels=[15.0],
    ) == "modeled_step_or_bend_chord"
    # Same chord with no modeled level keeps blocking.
    assert classify_interior_segment(seg, polygon=_POLY) is None


def test_interior_segment_hole_tangent():
    seg = (0, 23, 60, 23)
    holes = [{"cx": 30, "cy": 20, "dias": [6]}]
    assert classify_interior_segment(seg, polygon=_POLY,
                                     holes=holes) == "hole_tangent"


def test_interior_segment_unexplained_stays_unassigned():
    assert classify_interior_segment((10, 10, 50, 30),
                                     polygon=_POLY) is None
