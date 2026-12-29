"""Phase 14 round2 worker E — bent/L-bracket + plan-profile builder.

Generic two-leg bent sheet bracket from paired leg profiles +
elevation inner lines (thickness) + drawn bend arc; cast motor
bracket (wall face with large bore + plan + elevation, unequal
wall/base thickness, gussets); plan-profile plate consuming
segmenter plan_profile_likely/is_elevation flags; hex-socket
fastener depiction loops; section view as thickness companion.
Synthetic fixtures plus individual fair2 sheets when present.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.vector_pdf_reconstructor import (
    _arc_windows_matching,
    _parse_thread_callout,
    _try_build_bent_sheet_bracket,
    _try_build_generic_plate_bracket,
    reconstruct_cad_vector_pdf,
)

REPO = Path(__file__).resolve().parents[2]
FAIR2 = REPO / "benchmark" / "real" / "fair2-heldout-drawings" / "drawings"


def _view(w, h, edges, circles=(), **flags):
    """View dict in pt coords (mm_per_pt=1); edges/circles y-up mm."""
    v = {
        "bbox": [0.0, 0.0, float(w), float(h)], "w": float(w), "h": float(h),
        "cx": w / 2.0, "cy": h / 2.0,
        "segs": [(x1, h - y1, x2, h - y2) for x1, y1, x2, y2 in edges],
        "circles": [{"cx": float(cx), "cy": h - float(cy),
                     "diameter": float(d), "radius": float(d) / 2.0}
                    for cx, cy, d in circles],
    }
    v.update(flags)
    return v


def _poly_edges(pts):
    return [(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
            for i in range(len(pts) - 1)]


def _parsed(linear=(), leaders=(), remaining=(), bound=()):
    return {"linear_dims": list(linear), "leader_callouts": list(leaders),
            "remaining_callouts": [{"text": t} for t in remaining],
            "_bound_callouts": list(bound),
            "scale_residual_rel": 0.001}


def _bent_views(bend_arc=True):
    """Width 60, legs 50 (horizontal) x 55 (vertical), t=3.

    Leg faces chamfered at far corners; elevation L silhouette with
    inner lines at t=3 and a drawn outer bend arc R5 (inner r=2).
    Vertical leg: 2x dia6 holes; horizontal leg: 1x dia8 hole.
    """
    leg_h = _view(60, 50, _poly_edges(
        [(0, 0), (60, 0), (60, 44), (54, 50), (6, 50), (0, 44), (0, 0)]),
        circles=[(30, 30, 8.0)])
    leg_v = _view(60, 55, _poly_edges(
        [(0, 0), (60, 0), (60, 49), (54, 55), (6, 55), (0, 49), (0, 0)]),
        circles=[(15, 35, 6.0), (45, 35, 6.0)])
    elev_pts = [(0, 55), (3, 55), (3, 5)]
    if bend_arc:
        # inner arc r=2 centre (5,5) from (3,5) to (5,3), then outer
        # arc R5 centre (5,5) from (0,5)... silhouette: outer corner
        # arc from (0,5) to (5,0).
        elev_pts += [(5 + 2 * math.cos(math.radians(a)),
                      5 + 2 * math.sin(math.radians(a)))
                     for a in range(180, 271, 15)]
        elev_pts += [(50, 3), (50, 0), (5, 0)]
        elev_pts += [(5 + 5 * math.cos(math.radians(a)),
                      5 + 5 * math.sin(math.radians(a)))
                     for a in range(270, 179, -15)]
        elev_pts += [(0, 55)]
    else:
        elev_pts += [(3, 3), (50, 3), (50, 0), (0, 0), (0, 55)]
    elev = _view(50, 55, _poly_edges(elev_pts), is_elevation=True)
    return {"top": leg_h, "side": leg_v, "front": elev}


def test_bent_sheet_bracket_synthetic():
    parsed = _parsed(bound=[{"text": "3", "kind": "linear_dimension",
                             "value_mm": 3.0}])
    missing = []
    built = _try_build_bent_sheet_bracket(
        _bent_views(), parsed, 1.0, "third_angle", missing)
    assert built is not None
    spec, meta = built
    assert spec.feature_graph["source"] == "vector_pdf_bent_sheet_bracket"
    # Drawing-axis order (leg depth, width, height); same extents,
    # permuted from the old width-first order.
    assert spec.feature_graph["envelope_mm"] == pytest.approx(
        [50, 60, 55], abs=0.15)
    assert 0.5 < spec.feature_graph["bend_radius_mm"] <= 2.15
    holes = [f for f in meta
             if f["feature_type"] == "through_hole"]
    assert sorted(round(h["params"]["diameter_mm"], 1) for h in holes) == \
        [6.0, 6.0, 8.0]
    assert not any("bend" in m for m in missing)


def test_bent_sheet_bracket_no_arc_asks_bend_radius():
    parsed = _parsed(bound=[{"text": "3", "kind": "linear_dimension",
                             "value_mm": 3.0}])
    missing = []
    built = _try_build_bent_sheet_bracket(
        _bent_views(bend_arc=False), parsed, 1.0, "third_angle", missing)
    assert built is not None
    assert any("bend inside radius is not dimensioned" in m
               for m in missing)


def test_plan_profile_plate_consumes_segmenter_flags():
    # Torque-arm-like plan outline: long diagonal edges; segmenter
    # flags it a plan profile, side view an elevation strip t=4.
    outline = [(0, 0), (40, 0), (40, 30), (18, 90), (18, 120),
               (0, 120), (0, 0)]
    top = _view(40, 120, _poly_edges(outline),
                circles=[(9, 10, 8.5), (9, 110, 8.5), (29, 15, 10.5)],
                plan_profile_likely=True, isometric_suspect=False)
    side = _view(4, 120, _poly_edges([(0, 0), (4, 0), (4, 120),
                                       (0, 120), (0, 0)]),
                 is_elevation=True)
    parsed = _parsed(bound=[{"text": "4", "kind": "linear_dimension",
                             "value_mm": 4.0}])
    built = _try_build_generic_plate_bracket(
        {"top": top, "side": side}, parsed, 1.0, "third_angle", [])
    assert built is not None
    spec, _meta = built
    assert spec.feature_graph["source"] == "vector_pdf_generic_plate"
    assert spec.height == pytest.approx(4.0, abs=0.1)


def test_section_view_is_thickness_companion():
    top = _view(80, 50, _poly_edges(
        [(0, 0), (80, 0), (80, 50), (0, 50), (0, 0)]),
        circles=[(20, 25, 10.0), (60, 25, 10.0)])
    section = _view(80, 6, _poly_edges(
        [(0, 0), (80, 0), (80, 6), (0, 6), (0, 0)]),
        is_elevation=True, has_hatching=True)
    parsed = _parsed(bound=[{"text": "6", "kind": "linear_dimension",
                             "value_mm": 6.0}])
    built = _try_build_generic_plate_bracket(
        {"top": top, "section": section}, parsed, 1.0, "third_angle", [])
    assert built is not None
    spec, _meta = built
    assert spec.height == pytest.approx(6.0, abs=0.1)


def test_arc_windows_matching_fillet_radius():
    # Scalloped edge: three R1.7 semicircular troughs.
    pts = []
    for i in range(3):
        cx = 10.0 * i + 5.0
        pts += [(cx + 1.7 * math.cos(math.radians(a)),
                 1.7 * math.sin(math.radians(a)))
                for a in range(180, -1, -20)]
    assert _arc_windows_matching(pts, 1.7, 3) >= 3
    assert _arc_windows_matching(pts, 3.0, 1) == 0


def test_thread_callout_numbered_unc():
    rec = _parse_thread_callout({"text": "4×No.4-40UNC"})
    assert rec is not None
    assert rec["quantity"] == 4
    assert rec["major_mm"] == pytest.approx(2.8448, abs=0.001)


def _fair2(name):
    path = FAIR2 / name
    if not path.exists():
        pytest.skip(f"{name} not present")
    return reconstruct_cad_vector_pdf(
        path, prep={"preview_width_px": 1584, "preview_height_px": 1224})


@pytest.mark.parametrize("name", ["FAIR2_B01.pdf", "FAIR2_B03.pdf"])
def test_fair2_bent_brackets_only_units_block(name):
    res = _fair2(name)
    spec = res["spec"]
    assert spec is not None
    assert spec.feature_graph["source"] == "vector_pdf_bent_sheet_bracket"
    assert len(res["missing_info"]) == 1
    assert "Units assumed" in res["missing_info"][0]


def test_fair2_corner_bracket_no_interior_seg_blocker():
    res = _fair2("FAIR2_B04.pdf")
    assert res["spec"] is not None
    assert not any("interior edge" in m for m in res["missing_info"])


def test_fair2_torque_arm_plan_plate():
    res = _fair2("FAIR2_C03.pdf")
    spec = res["spec"]
    assert spec is not None
    assert spec.feature_graph["source"] == "vector_pdf_generic_plate"
    assert spec.length == pytest.approx(68.5, abs=0.1)
    assert spec.width == pytest.approx(119.2, abs=0.1)
    assert spec.height == pytest.approx(4.0, abs=0.1)
    # Spacing dims (incl. 50.4) are now bound/modeled within the
    # gate, so no blockers remain -- stronger than the old needle.
    assert res["missing_info"] == []


def test_fair2_flange_plate_hex_socket_question():
    res = _fair2("FAIR2_B07.pdf")
    assert res["spec"] is not None
    assert any("hex-socket" in m for m in res["missing_info"])
    assert not any("step/protrusion" in m for m in res["missing_info"])


@pytest.mark.parametrize("name,envelope", [
    # Drawing-axis order; same extents, permuted from width-first.
    ("FAIR2_C01.pdf", [88, 62, 40]),
    ("FAIR2_C02.pdf", [160, 125.5, 80]),
])
def test_fair2_cast_motor_brackets_build(name, envelope):
    res = _fair2(name)
    spec = res["spec"]
    assert spec is not None
    assert spec.feature_graph["source"] == "vector_pdf_cast_motor_bracket"
    assert spec.feature_graph["envelope_mm"] == pytest.approx(
        envelope, abs=0.6)
    # Threaded base holes have no assigned circles: precise question.
    assert any("thread" in m.lower() for m in res["missing_info"])
