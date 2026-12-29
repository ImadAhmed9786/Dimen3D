"""Phase 14 round 2 (worker H): profile-plane orientation + stepped-ring CHECK_C.

(1) A plate whose face is the drawing's side view must extrude along X
    (profile_plane="YZ": face Y-Z), not as an X-Y footprint plate, so
    CHECK_B compares the side crop against the face projection.
(2) A stepped ring's top view with dashed centerlines: the bore ring
    contour is spiked by centerline ink, nested-ring descent must
    still recognise the step circle as material (not punch it as a
    void) and punch only the bore.  Thresholds unchanged.
"""
from __future__ import annotations

import math
from pathlib import Path

import build123d as bd
import cv2
import numpy as np
import pytest

from app.schemas import HoleFeature, ParametricModelSpec
from app.services.cad_engine import (
    PROFILE_PLANE_FOR_VIEW,
    build_solid_part,
    resolve_profile_plane,
    tessellate_solid,
)
from app.services.cad_verifier import _compute_aligned_view_comparison

RECT_80x50 = [[-40.0, -25.0], [40.0, -25.0], [40.0, 25.0], [-40.0, 25.0]]


def _bbox(part):
    bb = part.bounding_box()
    return (round(float(bb.size.X), 2), round(float(bb.size.Y), 2),
            round(float(bb.size.Z), 2))


def _cad_result(part):
    tess = tessellate_solid(part)
    return {"properties": tess["properties"], "mesh": tess["mesh"],
            "feature_tree": []}


def _circle_poly(r: float, n: int = 24):
    return [[r * math.cos(2 * math.pi * i / n),
             r * math.sin(2 * math.pi * i / n)] for i in range(n)]


# ---------------------------------------------------------------- (1) YZ

def test_profile_plane_for_view_mapping():
    assert PROFILE_PLANE_FOR_VIEW == {"top": "XY", "front": "XZ",
                                      "side": "YZ"}
    assert resolve_profile_plane({"profile_plane": "yz"}) == "YZ"
    assert resolve_profile_plane({}) == "XZ"
    assert resolve_profile_plane({"profile_plane": "bogus"}) == "XZ"
    assert resolve_profile_plane({}, default="XY") == "XY"


def test_custom_profile_yz_plate_extrudes_along_x():
    spec = ParametricModelSpec(
        part_type="custom_profile", length=80.0, width=50.0, height=8.0,
        profile_polygon=RECT_80x50,
        profile_holes=[_circle_poly(10.0)],
        feature_graph={"profile_plane": "YZ", "profile_view": "side"})
    part, log = build_solid_part(spec)
    # Face 80 (Y) x 50 (Z), thickness 8 along X, centred on X=0.
    assert _bbox(part) == (8.0, 80.0, 50.0)
    bb = part.bounding_box()
    assert float(bb.min.X) == pytest.approx(-4.0, abs=0.01)
    assert float(bb.max.X) == pytest.approx(4.0, abs=0.01)
    # Through-hole along X removed pi*10^2*8 of material.
    assert float(part.volume) == pytest.approx(
        (80 * 50 - math.pi * 100) * 8, rel=0.01)
    extrude = next(e for e in log if e["id"] == "profile_extrude")
    assert extrude["parameters"]["profile_plane"] == "YZ"


def test_custom_profile_xy_and_xz_frames_unchanged():
    xy = ParametricModelSpec(
        part_type="custom_profile", length=80.0, width=50.0, height=8.0,
        profile_polygon=RECT_80x50,
        feature_graph={"profile_plane": "XY", "profile_view": "top"})
    part, _ = build_solid_part(xy)
    assert _bbox(part) == (80.0, 50.0, 8.0)

    xz = ParametricModelSpec(
        part_type="custom_profile", length=80.0, width=50.0, height=8.0,
        profile_polygon=RECT_80x50,
        feature_graph={"profile_plane": "XZ", "profile_view": "front"})
    part, _ = build_solid_part(xz)
    assert _bbox(part) == (80.0, 8.0, 50.0)
    bb = part.bounding_box()  # legacy front frame: Y in [-depth, 0]
    assert float(bb.min.Y) == pytest.approx(-8.0, abs=0.01)
    assert float(bb.max.Y) == pytest.approx(0.0, abs=0.01)


def test_plate_with_holes_yz_and_xz_orientation():
    holes = [HoleFeature(id="h1", x=20.0, y=10.0, diameter=10.0)]
    yz = ParametricModelSpec(
        part_type="plate_with_holes", length=80.0, width=50.0, height=8.0,
        holes=holes, fillet_radius=4.0,
        feature_graph={"profile_plane": "YZ", "profile_view": "side"})
    part, _ = build_solid_part(yz)
    assert _bbox(part) == (8.0, 80.0, 50.0)
    # Hole along X through the 8 mm thickness; corner fillets along X.
    assert float(part.volume) < (80 * 50 - math.pi * 25) * 8
    assert float(part.volume) > (80 * 50 - math.pi * 25) * 8 * 0.92

    xz = ParametricModelSpec(
        part_type="plate_with_holes", length=80.0, width=50.0, height=8.0,
        holes=holes,
        feature_graph={"profile_plane": "XZ", "profile_view": "front"})
    part, _ = build_solid_part(xz)
    assert _bbox(part) == (80.0, 8.0, 50.0)
    assert float(part.volume) == pytest.approx(
        (80 * 50 - math.pi * 25) * 8, rel=0.01)

    # Default (no profile_plane) stays the legacy X-Y footprint plate.
    xy = ParametricModelSpec(
        part_type="plate_with_holes", length=80.0, width=50.0, height=8.0,
        holes=holes)
    part, _ = build_solid_part(xy)
    assert _bbox(part) == (80.0, 50.0, 8.0)
    assert float(part.volume) == pytest.approx(
        (80 * 50 - math.pi * 25) * 8, rel=0.01)


def _draw_plate_face(path: Path, centerlines: bool = True):
    """Side-view face drawing: 80x50 rect + Ø20 hole, 4 px/mm."""
    scale = 4.0
    img = np.full((360, 480), 255, np.uint8)
    cx, cy = 240, 180
    cv2.rectangle(img, (cx - 160, cy - 100), (cx + 160, cy + 100), 0, 3)
    cv2.circle(img, (cx, cy), 40, 0, 3)
    if centerlines:
        for a in range(cx - 175, cx + 175, 28):
            cv2.line(img, (a, cy), (a + 16, cy), 0, 1)
        for a in range(cy - 115, cy + 115, 28):
            cv2.line(img, (cx, a), (cx, a + 16), 0, 1)
    cv2.imwrite(str(path), img)
    return {"x": cx - 168, "y": cy - 108, "w": 336, "h": 216}


def test_verifier_side_projection_matches_yz_plate(tmp_path: Path):
    spec = ParametricModelSpec(
        part_type="custom_profile", length=80.0, width=50.0, height=8.0,
        profile_polygon=RECT_80x50,
        profile_holes=[_circle_poly(10.0)],
        feature_graph={"profile_plane": "YZ", "profile_view": "side"})
    part, _ = build_solid_part(spec)
    img = tmp_path / "side_face.png"
    vb = _draw_plate_face(img)
    # CHECK_B axes (Y, Z): face projection vs side-view crop.
    side = _compute_aligned_view_comparison(
        img, vb, _cad_result(part), proj_axes=(1, 2))
    assert side["available"] and side["status"] == "PASS", side
    assert side["silhouette_iou"] >= 0.85

    # The old wrong-axis solid (X-Y footprint plate) must NOT pass the
    # same side-view comparison.
    wrong = ParametricModelSpec(
        part_type="custom_profile", length=80.0, width=50.0, height=8.0,
        profile_polygon=RECT_80x50,
        profile_holes=[_circle_poly(10.0)],
        feature_graph={"profile_plane": "XY", "profile_view": "top"})
    wrong_part, _ = build_solid_part(wrong)
    bad = _compute_aligned_view_comparison(
        img, vb, _cad_result(wrong_part), proj_axes=(1, 2))
    assert bad["status"] != "PASS", bad


# ------------------------------------------------------- (2) stepped ring

def _stepped_ring(bore_d: float = 30.0):
    flange = bd.Cylinder(radius=50, height=10,
                         align=(bd.Align.CENTER, bd.Align.CENTER,
                                bd.Align.MIN))
    boss = bd.Cylinder(radius=30, height=15,
                       align=(bd.Align.CENTER, bd.Align.CENTER,
                              bd.Align.MIN)).moved(bd.Location((0, 0, 10)))
    part = flange + boss
    if bore_d > 0:
        bore = bd.Cylinder(radius=bore_d / 2.0, height=40).moved(
            bd.Location((0, 0, 12)))
        part = part - bore
    return part


def _draw_concentric(path: Path, diameters, centerlines: bool):
    scale = 4.0
    img = np.full((560, 560), 255, np.uint8)
    c = 280
    for d in diameters:
        cv2.circle(img, (c, c), int(d * scale / 2), 0, 3)
    if centerlines:
        for a in range(c - 210, c + 210, 28):
            cv2.line(img, (a, c), (a + 16, c), 0, 1)
            cv2.line(img, (c, a), (c, a + 16), 0, 1)
    cv2.imwrite(str(path), img)
    return {"x": c - 208, "y": c - 208, "w": 416, "h": 416}


@pytest.mark.parametrize("centerlines", [False, True])
def test_stepped_ring_top_view_check_c(tmp_path: Path, centerlines):
    # OD100 flange + Ø60 step boss + Ø30 bore: top view circles
    # 100/60/30.  The Ø60 step circle has material behind it and must
    # not be punched as a void (with dashed centerlines this used to
    # drop IoU to ~0.67 WARN for the correct solid).
    img = tmp_path / "ring_top.png"
    vb = _draw_concentric(img, (100, 60, 30), centerlines)
    res = _compute_aligned_view_comparison(
        img, vb, _cad_result(_stepped_ring(30.0)), proj_axes=(0, 1))
    assert res["available"] and res["status"] == "PASS", res
    assert res["silhouette_iou"] >= 0.90


def test_bore_discrimination_preserved_with_centerlines(tmp_path: Path):
    # Drawing: OD100 with Ø60 through-bore (+ centerlines).  A solid
    # disk must not PASS; the correct ring must.
    img = tmp_path / "bore_top.png"
    vb = _draw_concentric(img, (100, 60), centerlines=True)
    disk = bd.Cylinder(radius=50, height=25,
                       align=(bd.Align.CENTER, bd.Align.CENTER,
                              bd.Align.MIN))
    bad = _compute_aligned_view_comparison(
        img, vb, _cad_result(disk), proj_axes=(0, 1))
    assert bad["status"] != "PASS", bad
    assert bad["silhouette_iou"] < 0.78

    ring = disk - bd.Cylinder(radius=30, height=40).moved(
        bd.Location((0, 0, 12)))
    good = _compute_aligned_view_comparison(
        img, vb, _cad_result(ring), proj_axes=(0, 1))
    assert good["status"] == "PASS", good
    assert good["silhouette_iou"] >= 0.90
