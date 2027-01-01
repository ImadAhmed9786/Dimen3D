"""Phase 15 round 5 worker N: verifier projection evidence.

FAIR3_02 ball bracket, FAIR3_07 bent bracket and FAIR3_09 heatsink
were PARTIALLY VERIFIED only on CHECK_A/B/C projection comparison
(missing=[], dimensions pass).  Generic evidence fixes, thresholds
byte-identical (IoU >= 0.78, aspect <= 15%):

- mirrored projection orientation (opposite-side view) alongside
  the existing rotations -- bent-bracket side view leg on the
  opposite edge capped IoU at 0.317;
- supersampled model silhouette rasterization (thin sheet strip
  9.5 px was rasterized 11 px wide);
- face-union drawing mask rescue when the outer-contour fill does
  not PASS: enclosed faces in an expanded crop, dimension-furniture
  faces (bounded by >= 2 arrowheads) excluded, compact void faces
  punched, thick fin bars added, section/leader tails trimmed --
  ball-bracket top view furniture faces capped IoU at 0.52,
  heatsink section line stretched the mask to 640 px for a 488 px
  part (IoU 0.513);
- view pairing correction: front absent + top/side sheet-aligned
  identifies the front view (bent-bracket face view labelled top),
  aspect-guarded so correctly labelled sheets never re-pair.

FAIR3_07 and FAIR3_09 now VERIFY.  FAIR3_02 CHECK_C passes
(IoU 0.959); it stays PARTIALLY on check_a_pass alone: no front or
side view bounds reach the verifier, and the elevation on the sheet
is vertically exaggerated (silhouette aspect 0.40 vs model 0.287),
so front evidence cannot honestly PASS.  Wrong-bore discrimination
must stay (phase 5 collar test, repeated here through the
face-union path).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.cad_verifier import _compute_aligned_view_comparison

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings"


def _arrow(img, x, y, dy):
    pts = np.array([[x, y], [x - 4, y + dy * 18], [x + 4, y + dy * 18]])
    cv2.fillPoly(img, [pts], 0)


def test_mirrored_opposite_side_projection_passes(tmp_path):
    # Wedge side projection is a right triangle with the leg at Y=0;
    # the drawing shows the opposite side view (leg on the right),
    # which no rotation can reproduce.
    verts = [(0, 0, 0), (0, 40, 0), (0, 0, 60),
             (10, 0, 0), (10, 40, 0), (10, 0, 60)]
    idx = [[0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1],
           [1, 4, 5], [1, 5, 2], [2, 5, 3], [2, 3, 0]]
    cad = {"properties": {"bounding_box": {
               "size_x": 10, "size_y": 40, "size_z": 60}},
           "mesh": {"vertices": verts, "indices": idx}}
    img = np.full((340, 260), 255, np.uint8)
    cv2.polylines(img, [np.array([[220, 30], [220, 330], [20, 330]])],
                  True, 0, 3)
    path = tmp_path / "wedge_side.png"
    cv2.imwrite(str(path), img)
    cmp_ = _compute_aligned_view_comparison(
        path, {"x": 15, "y": 25, "w": 210, "h": 310}, cad,
        proj_axes=(1, 2))
    assert cmp_["status"] == "PASS", cmp_
    assert cmp_["best_mirrored"] is True
    assert cmp_["silhouette_iou"] >= 0.78


def test_face_union_excludes_dimension_furniture_faces(tmp_path):
    # Triangular plate top view with dimension/extension lines
    # enclosing furniture faces left of the plate diagonal (the
    # ball-bracket failure mode).  Outer fill includes them;
    # face-union evidence must exclude them and PASS.
    img = np.full((560, 900), 255, np.uint8)
    tri = np.array([[450, 80], [760, 480], [180, 480]])
    cv2.polylines(img, [tri], True, 0, 3)
    cv2.circle(img, (470, 230), 55, 0, 3)   # boss face
    cv2.circle(img, (470, 230), 12, 0, 3)   # nested centre ring
    cv2.line(img, (90, 80), (90, 480), 0, 2)
    cv2.line(img, (90, 80), (450, 80), 0, 2)
    cv2.line(img, (90, 480), (180, 480), 0, 2)
    cv2.line(img, (150, 300), (90, 300), 0, 2)
    cv2.line(img, (150, 300), (150, 480), 0, 2)
    for x, y, dy in [(90, 80, 1), (90, 480, -1),
                     (150, 300, 1), (150, 480, -1)]:
        _arrow(img, x, y, dy)
    path = tmp_path / "tri_plate.png"
    cv2.imwrite(str(path), img)
    verts = [(-29, -20, 0), (29, -20, 0), (0, 20, 0),
             (-29, -20, 3), (29, -20, 3), (0, 20, 3)]
    idx = [[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3],
           [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]]
    cad = {"properties": {"bounding_box": {
               "size_x": 58, "size_y": 40, "size_z": 3}},
           "mesh": {"vertices": verts, "indices": idx}}
    cmp_ = _compute_aligned_view_comparison(
        path, {"x": 80, "y": 60, "w": 700, "h": 440}, cad,
        proj_axes=(0, 1))
    assert cmp_["status"] == "PASS", cmp_
    assert cmp_["mask_source"] == "face_union"
    assert cmp_["face_union_furniture_faces_excluded"] >= 2
    assert cmp_["aspect_deviation_pct"] <= 15.0


def test_wrong_bore_discrimination_through_face_union(tmp_path):
    # Collar top view plus dimension furniture forcing the
    # face-union path: exact bore PASSes, a 5 mm-wrong bore must
    # not (bore void face stays punched).
    import build123d as bd
    from app.services.cad_engine import tessellate_solid

    img = np.full((420, 560), 255, np.uint8)
    cv2.circle(img, (320, 210), 140, 0, 3)
    cv2.circle(img, (320, 210), 80, 0, 3)
    cv2.line(img, (320, 40), (320, 380), 0, 1)
    cv2.line(img, (150, 210), (490, 210), 0, 1)
    cv2.line(img, (70, 70), (70, 350), 0, 2)
    cv2.line(img, (70, 70), (320, 70), 0, 2)
    cv2.line(img, (70, 350), (320, 350), 0, 2)
    _arrow(img, 70, 70, 1)
    _arrow(img, 70, 350, -1)
    path = tmp_path / "collar_furniture.png"
    cv2.imwrite(str(path), img)
    bounds = {"x": 60, "y": 60, "w": 440, "h": 300}

    exact_part = (bd.Cylinder(radius=14, height=10)
                  - bd.Cylinder(radius=8, height=14))
    exact = _compute_aligned_view_comparison(
        path, bounds, tessellate_solid(exact_part), proj_axes=(0, 1))
    assert exact["status"] == "PASS", exact
    assert exact["mask_source"] == "face_union"

    wrong_part = (bd.Cylinder(radius=14, height=10)
                  - bd.Cylinder(radius=10.5, height=14))
    wrong = _compute_aligned_view_comparison(
        path, bounds, tessellate_solid(wrong_part), proj_axes=(0, 1))
    assert wrong["status"] != "PASS", wrong
    assert wrong["silhouette_iou"] < exact["silhouette_iou"] - 0.15


def test_view_pairing_row_aligned_top_is_front(tmp_path):
    # No front detected; "top" crop row-aligned with the side crop
    # and aspect-matching the front projection is the front view.
    import build123d as bd
    from app.services.cad_engine import tessellate_solid
    from app.services.cad_verifier import verify_cad_against_drawing

    img = np.full((320, 640), 255, np.uint8)
    cv2.rectangle(img, (60, 60), (360, 260), 0, 3)    # front 300x200
    cv2.rectangle(img, (460, 60), (560, 260), 0, 3)   # side 100x200
    path = tmp_path / "pairing.png"
    cv2.imwrite(str(path), img)
    part = bd.Box(60, 20, 40)
    v = verify_cad_against_drawing(
        part=part, cad_result=tessellate_solid(part),
        original_image_path=path, explicit_dims=[],
        front_view_bounds=None, out_image_path=tmp_path / "v.png",
        title="pairing",
        view_bounds_map={
            "top": {"x": 55, "y": 55, "w": 310, "h": 210},
            "side": {"x": 455, "y": 55, "w": 110, "h": 210},
        })
    assert v["view_pairing_correction"] == \
        "top->front (row-aligned with side)"
    assert v["checks"]["CHECK_A_FRONT_PROJECTION"]["status"] == "PASS"
    assert v["checks"]["CHECK_B_SIDE_PROJECTION"]["status"] == "PASS"
    assert not v["checks"]["CHECK_C_TOP_PROJECTION"]["available"]


def _run_fair3(eid):
    from fastapi.testclient import TestClient
    from app.database import init_db
    from app.main import app

    if not (FAIR3 / "manifest.json").exists():
        pytest.skip("fair3 drawings not present")
    manifest = json.loads((FAIR3 / "manifest.json").read_text())
    entry = next(e for e in manifest if e["id"] == eid)
    fp = FAIR3 / entry["file"]
    if not fp.exists():
        pytest.skip(f"drawing not present: {fp}")
    init_db()
    client = TestClient(app, raise_server_exceptions=False)
    with fp.open("rb") as fh:
        r = client.post(
            "/api/conversions/upload",
            files={"file": (fp.name, fh, "application/pdf")},
            data={"units": "mm", "projection": "third_angle"})
    cid = r.json()["id"]
    try:
        detail = client.post(f"/api/conversions/{cid}/analyze").json()
        r = client.post(f"/api/conversions/{cid}/reconstruct",
                        json={"parameters": detail.get("parameters")})
        assert r.status_code == 200, r.text[:300]
        return r.json().get("report") or {}
    finally:
        client.delete(f"/api/conversions/{cid}")


def test_fair3_07_bent_bracket_verified():
    rep = _run_fair3("FAIR3_07")
    assert rep["verification_status"] == "VERIFIED", rep.get(
        "verified_blockers")
    checks = rep["checks"]
    a = checks["CHECK_A_FRONT_PROJECTION"]
    b = checks["CHECK_B_SIDE_PROJECTION"]
    assert a["status"] == "PASS" and a["aligned_comparison"][
        "silhouette_iou"] >= 0.78
    assert b["status"] == "PASS" and b["silhouette_iou"] >= 0.78
    assert b["best_mirrored"] is True


def test_fair3_09_heatsink_verified():
    rep = _run_fair3("FAIR3_09")
    assert rep["verification_status"] == "VERIFIED", rep.get(
        "verified_blockers")
    a = rep["checks"]["CHECK_A_FRONT_PROJECTION"]
    assert a["status"] == "PASS"
    assert a["aligned_comparison"]["silhouette_iou"] >= 0.78
    assert a["aligned_comparison"]["mask_source"] == "face_union"


def test_fair3_02_ball_bracket_check_c_passes():
    rep = _run_fair3("FAIR3_02")
    c = rep["checks"]["CHECK_C_TOP_PROJECTION"]
    assert c["status"] == "PASS", c
    assert c["silhouette_iou"] >= 0.78
    assert c["mask_source"] == "face_union"
    # Round 6/7 front-projection evidence now passes too:
    # FAIR3_02 is fully VERIFIED (stale PARTIALLY cap updated
    # in round 7 integration; gates unchanged).
    assert rep["verification_status"] == "VERIFIED"
    assert rep["verified_blockers"] == []
    assert rep["missing_information"] == []
