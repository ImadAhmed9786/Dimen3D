"""Phase 14 round 4 worker K: verifier mask evidence.

(1) L-profile view with gusset: dimension/extension lines close the
empty quadrant beside the leg into a depth-1 compartment bounded by
the diagonal gusset edge. The diagonal is a material partition (the
gusset triangle stays material); the compartment above it is void and
must be punched, and furniture strokes closing it trimmed. A solid
block must not pass the same drawing.
(2) Large concentric bore in an end view: centerlines partition the
face interior into corner compartments and the bore disk becomes a
direct child; it must punch. A solid (unbored) plate must not pass,
and a stepped boss face nesting a smaller bore must punch only the
bore (bore-vs-step discrimination).
(3) Guards: triangular plate face and plain disk face interiors are
material, never punched. Thresholds unchanged.
"""
from __future__ import annotations

from pathlib import Path

import build123d as bd
import cv2
import numpy as np

from app.services.cad_engine import tessellate_solid
from app.services.cad_verifier import _compute_aligned_view_comparison


def _cad_result(part):
    tess = tessellate_solid(part)
    return {"properties": tess["properties"], "mesh": tess["mesh"],
            "feature_tree": []}


def _centerlines(img, cx, cy, half, dash=24, gap=6):
    # Short gaps bridge under morphological closing, partitioning the
    # face interior like centerlines do at drawing-preview scale.
    for a in range(cx - half, cx + half, dash + gap):
        cv2.line(img, (a, cy), (a + dash, cy), 0, 1)
    for a in range(cy - half, cy + half, dash + gap):
        cv2.line(img, (cx, a), (cx, a + dash), 0, 1)


# ---------------------------------------------------------- (1) L + gusset

def _draw_l_profile(path: Path):
    """60x60 L profile, 4 mm legs, gusset diagonal, dimension line
    closing the empty quadrant (5 px/mm)."""
    img = np.full((420, 420), 255, np.uint8)
    # Bent-sheet L outline with gusset diagonal as one silhouette:
    # leg x 50-70, base y 330-350, diagonal (70,190)-(190,330).
    pts = np.array([[50, 50], [70, 50], [70, 190], [190, 330],
                    [350, 330], [350, 350], [50, 350]], np.int32)
    cv2.polylines(img, [pts], True, 0, 3)
    # Dimension line + extension lines closing the void quadrant.
    cv2.line(img, (70, 180), (350, 180), 0, 2)
    cv2.line(img, (350, 180), (350, 330), 0, 2)
    cv2.line(img, (70, 50), (350, 50), 0, 2)
    cv2.imwrite(str(path), img)
    return {"x": 42, "y": 42, "w": 316, "h": 316}


def _l_bracket_solid():
    leg = bd.Box(4, 40, 60, align=(bd.Align.MIN, bd.Align.CENTER,
                                   bd.Align.MIN))
    base = bd.Box(60, 40, 4, align=(bd.Align.MIN, bd.Align.CENTER,
                                    bd.Align.MIN))
    with bd.BuildPart() as bp:
        bd.add(leg + base)
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Line((4, 4), (28, 4))
                bd.Line((28, 4), (4, 32))
                bd.Line((4, 32), (4, 4))
            bd.make_face()
        bd.extrude(amount=1.5, both=True)
    return bp.part


def test_l_profile_gusset_void_punched(tmp_path: Path):
    img = tmp_path / "l_profile.png"
    vb = _draw_l_profile(img)
    res = _compute_aligned_view_comparison(
        img, vb, _cad_result(_l_bracket_solid()), proj_axes=(0, 2))
    assert res.get("l_profile_voids_punched") == 1, res
    assert res["status"] == "PASS", res
    assert res["silhouette_iou"] >= 0.78

    # Discrimination: a solid block filling the quadrant must fail.
    block = bd.Box(60, 40, 60, align=(bd.Align.MIN, bd.Align.CENTER,
                                      bd.Align.MIN))
    bad = _compute_aligned_view_comparison(
        img, vb, _cad_result(block), proj_axes=(0, 2))
    assert bad["status"] != "PASS", bad
    assert bad["silhouette_iou"] < 0.55


# ------------------------------------------------- (2) large concentric bore

def _draw_square_bore(path: Path, bore_d_mm=42.0, step_d_mm=None):
    """60x60 square face, 5 px/mm, centerlines, optional step circle."""
    img = np.full((420, 420), 255, np.uint8)
    c = 210
    cv2.rectangle(img, (c - 150, c - 150), (c + 150, c + 150), 0, 3)
    if step_d_mm:
        cv2.circle(img, (c, c), int(step_d_mm * 2.5), 0, 3)
    cv2.circle(img, (c, c), int(bore_d_mm * 2.5), 0, 3)
    # Long-dash centerlines: segments outside the bore partition the
    # face corners; inside the bore only the center cross is inked,
    # so the bore interior stays one spiked disk compartment.
    r_out = int(max(bore_d_mm, step_d_mm or 0) * 2.5)
    for s0, s1 in ((c - 170, c - r_out), (c - 30, c + 30),
                   (c + r_out, c + 170)):
        cv2.line(img, (s0, c), (s1, c), 0, 1)
        cv2.line(img, (c, s0), (c, s1), 0, 1)
    cv2.imwrite(str(path), img)
    return {"x": c - 158, "y": c - 158, "w": 316, "h": 316}


def _plate(bore_d_mm=0.0, boss_d_mm=0.0):
    part = bd.Box(6, 60, 60, align=(bd.Align.CENTER, bd.Align.CENTER,
                                    bd.Align.CENTER))
    if boss_d_mm:
        boss = bd.Cylinder(radius=boss_d_mm / 2.0, height=6).rotate(
            bd.Axis.Y, 90).moved(bd.Location((6, 0, 0)))
        part = part + boss
    if bore_d_mm:
        bore = bd.Cylinder(radius=bore_d_mm / 2.0, height=30).rotate(
            bd.Axis.Y, 90)
        part = part - bore
    return part


def test_large_concentric_bore_punched(tmp_path: Path):
    img = tmp_path / "square_bore.png"
    vb = _draw_square_bore(img, bore_d_mm=42.0)
    res = _compute_aligned_view_comparison(
        img, vb, _cad_result(_plate(bore_d_mm=42.0)), proj_axes=(1, 2))
    assert res.get("concentric_bore_voids_punched") == 1, res
    assert res["status"] == "PASS", res
    assert res["silhouette_iou"] >= 0.80

    # Discrimination: solid plate without the bore must not pass.
    bad = _compute_aligned_view_comparison(
        img, vb, _cad_result(_plate()), proj_axes=(1, 2))
    assert bad["status"] != "PASS", bad
    assert bad["silhouette_iou"] < 0.78


def test_step_boss_with_bore_punches_only_bore(tmp_path: Path):
    # Square flange + Ø42 boss face + Ø24 bore: the step disk is
    # material; only the bore is void.
    img = tmp_path / "square_step_bore.png"
    vb = _draw_square_bore(img, bore_d_mm=24.0, step_d_mm=42.0)
    res = _compute_aligned_view_comparison(
        img, vb, _cad_result(_plate(bore_d_mm=24.0, boss_d_mm=42.0)),
        proj_axes=(1, 2))
    assert res["status"] == "PASS", res
    assert res["silhouette_iou"] >= 0.85

    # A Ø42 through-bore solid (no boss material) must not pass:
    # its projection lacks the annulus between Ø24 and Ø42.
    bad = _compute_aligned_view_comparison(
        img, vb, _cad_result(_plate(bore_d_mm=42.0)), proj_axes=(1, 2))
    assert bad["status"] != "PASS", bad


# ------------------------------------------------------------ (3) guards

def test_triangular_plate_face_not_punched(tmp_path: Path):
    # Torque-arm-like triangular face with holes (5 px/mm):
    # outline (0,0)-(60,30)-(0,60) mm in X-Z.
    img = np.full((420, 420), 255, np.uint8)
    pts = np.array([[60, 360], [360, 210], [60, 60]], np.int32)
    cv2.polylines(img, [pts], True, 0, 3)
    for hx, hy in ((95, 320), (95, 100), (300, 210)):
        cv2.circle(img, (hx, hy), 18, 0, 3)
        _centerlines(img, hx, hy, 34)
    cv2.imwrite(str(img_path := tmp_path / "triangle.png"), img)
    vb = {"x": 52, "y": 52, "w": 316, "h": 316}

    import math

    from app.schemas import ParametricModelSpec
    from app.services.cad_engine import build_solid_part

    def _hole(cx, cy, r=3.6, n=20):
        return [[cx + r * math.cos(2 * math.pi * i / n),
                 cy + r * math.sin(2 * math.pi * i / n)]
                for i in range(n)]

    spec = ParametricModelSpec(
        part_type="custom_profile", length=60.0, width=4.0, height=60.0,
        profile_polygon=[[0.0, 0.0], [60.0, 30.0], [0.0, 60.0]],
        profile_holes=[_hole(7, 8), _hole(7, 52), _hole(48, 30)],
        feature_graph={"profile_plane": "XZ", "profile_view": "front"})
    part, _log = build_solid_part(spec)
    res = _compute_aligned_view_comparison(
        img_path, vb, _cad_result(part), proj_axes=(0, 2))
    assert not res.get("l_profile_voids_punched"), res
    assert not res.get("concentric_bore_voids_punched"), res
    assert res["status"] == "PASS", res


def test_plain_disk_face_not_punched(tmp_path: Path):
    img = np.full((420, 420), 255, np.uint8)
    cv2.circle(img, (210, 210), 150, 0, 3)
    _centerlines(img, 210, 210, 170)
    cv2.imwrite(str(path := tmp_path / "disk.png"), img)
    vb = {"x": 52, "y": 52, "w": 316, "h": 316}
    disk = bd.Cylinder(radius=30, height=6).rotate(bd.Axis.Y, 90)
    res = _compute_aligned_view_comparison(
        path, vb, _cad_result(disk), proj_axes=(1, 2))
    assert not res.get("concentric_bore_voids_punched"), res
    assert res["status"] == "PASS", res
    assert res["silhouette_iou"] >= 0.90
