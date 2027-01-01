"""Phase 36: CHECK_A assembly-elevation feature evidence, oval
CHECK_C seat-void mask, footer page-number guard.

Housing-only solid vs assembly depiction: silhouette IoU cannot
pass, so the model projection at the plan scale must be a subset
of the drawing silhouette with boundary edges on drawing ink.
Wrong boss/thickness/envelope must still FAIL. Gates unchanged
(IoU>=0.78, aspect<=15%, subset>=0.90, edge>=0.78).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.blind_reconstructor import _guard_catalog_number_dims
from app.services.cad_verifier import _compute_aligned_view_comparison


def _boxes_cad_result(boxes):
    """boxes: (x0,y0,z0,x1,y1,z1) list -> mesh + bbox cad_result."""
    verts, idx = [], []
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
             (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    for x0, y0, z0, x1, y1, z1 in boxes:
        base = len(verts)
        verts += [[x, y, z] for x in (x0, x1) for y in (y0, y1)
                  for z in (z0, z1)]
        for a, b, c, d in faces:
            idx += [[base + a, base + b, base + c],
                    [base + a, base + c, base + d]]
    sx = max(b[3] for b in boxes) - min(b[0] for b in boxes)
    sy = max(b[4] for b in boxes) - min(b[1] for b in boxes)
    sz = max(b[5] for b in boxes) - min(b[2] for b in boxes)
    return {"properties": {"bounding_box": {
                "size_x": sx, "size_y": sy, "size_z": sz}},
            "mesh": {"vertices": verts, "indices": idx}}


def _housing(boss_dia=88.0, plate_t=13.0, total=30.0, width=108.0):
    # Plate width x width x plate_t, boss step on top to total.
    r = boss_dia / 2.0
    return _boxes_cad_result([
        (-width / 2, -width / 2, 0, width / 2, width / 2, plate_t),
        (-r, -r, plate_t, r, r, total)])


def _assembly_elevation(tmp_path):
    """Elevation at 1.4 px/mm: flange width 108 vertical, plate
    strip right (13), boss step left of it (to 30 total, dia 88),
    shaft cylinder band protruding both sides, fitting on top."""
    s = 1.4
    img = np.full((220, 180), 255, np.uint8)
    # housing profile: x axial (0 at plate right face, leftwards),
    # y flange width centred 110. Plate right edge x=150.
    def X(axial):  # axial mm from plate back face
        return int(150 - axial * s)
    def Y(w):  # width mm from centre
        return int(110 + w * s)
    # plate strip
    cv2.rectangle(img, (X(13), Y(-54)), (X(0), Y(54)), 0, 2)
    # boss step
    cv2.rectangle(img, (X(30), Y(-44)), (X(13), Y(44)), 0, 2)
    # shaft band (assembly) protruding left and right, dia 26
    cv2.rectangle(img, (X(62), Y(-13)), (X(-14), Y(13)), 0, 2)
    # bearing ring right of plate, dia 62
    cv2.rectangle(img, (X(0), Y(-31)), (X(-10), Y(31)), 0, 2)
    # grease fitting (assembly) above boss
    cv2.rectangle(img, (X(24), Y(-54)), (X(18), Y(-44)), 0, 2)
    path = tmp_path / "assembly_elev.png"
    cv2.imwrite(str(path), img)
    return path, {"x": 55, "y": 25, "w": 120, "h": 170}


def test_assembly_elevation_subset_passes(tmp_path):
    path, bounds = _assembly_elevation(tmp_path)
    plain = _compute_aligned_view_comparison(
        path, bounds, _housing(), proj_axes=(0, 2))
    assert plain["status"] != "PASS", plain  # IoU cannot pass
    cmp_ = _compute_aligned_view_comparison(
        path, bounds, _housing(), proj_axes=(0, 2),
        assembly_subset_scale_px_per_mm=1.4)
    assert cmp_["status"] == "PASS", cmp_
    assert cmp_["mask_source"] == "assembly_subset"
    sub = cmp_["assembly_subset"]
    assert sub["subset_coverage"] >= 0.90
    assert sub["boundary_edge_coverage"] >= 0.78
    assert sub["assembly_only_area_fraction"] > 0.05


def test_wrong_boss_still_fails_assembly_subset(tmp_path):
    path, bounds = _assembly_elevation(tmp_path)
    for bad in (_housing(boss_dia=56.0),          # step edges off ink
                _housing(plate_t=24.0, total=30.0),  # plate edge off
                _housing(total=44.0),              # boss face off ink
                _housing(width=80.0)):             # shared axis wrong
        cmp_ = _compute_aligned_view_comparison(
            path, bounds, bad, proj_axes=(0, 2),
            assembly_subset_scale_px_per_mm=1.4)
        assert cmp_["status"] != "PASS", cmp_


def test_seat_void_restore_only_with_evidence_flag(tmp_path):
    # Plan: rectangle flange, concentric boss/seat/insert-bore
    # rings, 2 holes. Housing silhouette is filled at centre
    # (seat floor); punching the insert bore as a void caps IoU.
    img = np.full((260, 380), 255, np.uint8)
    cv2.rectangle(img, (40, 50), (340, 210), 0, 3)
    for r in (82, 70, 58):
        cv2.circle(img, (190, 130), r, 0, 3)
    for cx in (80, 300):
        cv2.circle(img, (cx, 130), 14, 0, 3)
    path = tmp_path / "oval_plan.png"
    cv2.imwrite(str(path), img)
    bounds = {"x": 30, "y": 40, "w": 320, "h": 180}
    model = _boxes_cad_result([(-75, -40, 0, 75, 40, 30)])
    plain = _compute_aligned_view_comparison(
        path, bounds, model, proj_axes=(0, 1))
    restored = _compute_aligned_view_comparison(
        path, bounds, model, proj_axes=(0, 1),
        restore_seat_void=True)
    assert restored["mask_source"] == "seat_void_restored", restored
    assert (restored["silhouette_iou"]
            >= plain["silhouette_iou"] + 0.03)
    # Wrong envelope still fails even with restore evidence.
    bad = _compute_aligned_view_comparison(
        path, bounds,
        _boxes_cad_result([(-40, -40, 0, 40, 40, 30)]),
        proj_axes=(0, 1), restore_seat_void=True)
    assert bad["status"] != "PASS", bad


def test_footer_page_number_guarded_not_dimension():
    texts = [{"text": f"w{i}", "x": 100.0 + i, "y": 100.0 + 20 * i}
             for i in range(30)]
    texts.append({"text": "132", "x": 300.0, "y": 1600.0})
    dims = [{"raw_text": "132", "kind": "unknown", "value": 132.0,
             "confidence": 0.88},
            {"raw_text": "25", "kind": "unknown", "value": 25.0,
             "confidence": 0.88}]
    texts.append({"text": "25", "x": 120.0, "y": 300.0})
    guarded = _guard_catalog_number_dims(dims, texts)
    assert guarded == ["132"]
    assert dims[0]["confidence"] <= 0.40
    assert dims[1]["confidence"] == 0.88
