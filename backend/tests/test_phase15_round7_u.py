"""Phase 15 round 7 worker U: verifier evidence, gates unchanged.

- FAIR3_14 (D04 slotted bushing) PARTIALLY cap = CHECK_C WARN
  IoU 0.713: pale face shading read by Otsu as solid ink erased
  every interior edge, so the drawing mask was a filled disc
  (fill 0.776 vs model 0.605).  Shaded-face signature + dark-stroke
  retry under identical thresholds (IoU 0.723 on the current
  model).  The remaining gap is model geometry, not evidence:
  drawn top view is an oval recess ~12.2x10.2 mm with an inner
  oval slot 8.1x6 mm and a floor 2.0 mm below the flange face
  (front lines x=+-4.05 slot walls, floor at depth 2.0, cavity
  x=+-4.5, bottom bore x=+-4.75); the model instead has a
  Ø16 recess (the P.C.D.16 dashed circle) and a 12x6 slot.
  Vector-worker delta, not a verifier loosening.
- FAIR3_12 (D02 plate): no section; front elevation is a bare
  25 mm rectangle (10 segments, outline only) with no hole/thread
  depiction, so M10/M12 thread depth is genuinely undetermined.
  (The M10/M12 counterbore callouts are for mating cap screws;
  the only thread in the part is 8-M10x1.5 on P.C.D.90, also with
  no depicted depth.)
- FAIR3_06 (C02 hub): Ø31.954/Ø32.958 full concentric circles,
  no side-elevation step line at either radius (nearest
  Ø30.424); depth/face side genuinely undetermined.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.cad_verifier import (
    _compute_aligned_view_comparison, _shaded_face_signature,
    concentric_circle_depth_evidence, thread_depth_evidence)

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"


# --- shaded-face evidence ---------------------------------------------

def _disc_ellipse_cad(R, a, b):
    # Disc R with centred elliptical void a x b (polar-ring mesh).
    import math
    verts, idx, n, rings = [], [], 96, 8
    for j in range(rings + 1):
        t = j / rings
        for i in range(n):
            th = 2 * math.pi * i / n
            verts.append(((a * math.cos(th)) * (1 - t)
                          + (R * math.cos(th)) * t,
                          (b * math.sin(th)) * (1 - t)
                          + (R * math.sin(th)) * t, 0))
    for j in range(rings):
        for i in range(n):
            i2 = (i + 1) % n
            A, B = j * n + i, j * n + i2
            C, D = (j + 1) * n + i2, (j + 1) * n + i
            idx += [[A, B, C], [A, C, D]]
    return {"properties": {"bounding_box": {
                "size_x": 2 * R, "size_y": 2 * R, "size_z": 5.0}},
            "mesh": {"vertices": verts, "indices": idx}}


def _fair3_14_top_image(tmp_path):
    path = FAIR3 / "FAIR3_D04.pdf"
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    import fitz
    doc = fitz.open(str(path))
    img = tmp_path / "fair3_14.png"
    doc[0].get_pixmap(dpi=144).save(str(img))
    return img, {"x": 447.2, "y": 175.1, "w": 95.0, "h": 95.0}


def test_shaded_top_view_dark_ink_retry(tmp_path):
    # Primary Otsu mask is the filled shaded disc (fill 0.776);
    # dark-stroke evidence punches the interior rings (fill 0.62)
    # and a slot-void model passes under the same IoU threshold.
    img, bounds = _fair3_14_top_image(tmp_path)
    cmp_ = _compute_aligned_view_comparison(
        img, bounds, _disc_ellipse_cad(10, 5.0, 3.5), proj_axes=(0, 1))
    assert cmp_["status"] == "PASS", cmp_
    assert cmp_["mask_source"] == "shaded_dark_ink"
    assert cmp_["shaded_face_fraction"] > 0.3
    assert cmp_["silhouette_iou"] >= 0.78


def test_shaded_top_view_wrong_solid_still_fails(tmp_path):
    img, bounds = _fair3_14_top_image(tmp_path)
    # Oversize void: neither mask passes; retry must not rescue it.
    cmp_ = _compute_aligned_view_comparison(
        img, bounds, _disc_ellipse_cad(10, 6.5, 4.5), proj_axes=(0, 1))
    assert cmp_["status"] != "PASS", cmp_
    assert cmp_["shaded_dark_ink_iou"] < 0.78


# --- thread depth evidence ---------------------------------------------

def test_thread_depth_through_and_blind_depicted():
    through = thread_depth_evidence(
        [(0, -5, 25, -5), (0, 5, 25, 5)], 10, 25, [0], tap_mm=8.5)
    assert through["depth_determined"] and through["through"]
    assert through["depth_mm"] == 25
    blind = thread_depth_evidence(
        [(0, -5, 15, -5), (0, 5, 15, 5), (15, -5, 15, 5)],
        10, 25, [0], tap_mm=8.5)
    assert blind["depth_determined"] and not blind["through"]
    assert blind["depth_mm"] == 15
    # Wall lines with no end evidence prove nothing.
    open_ended = thread_depth_evidence(
        [(0, -5, 15, -5), (0, 5, 15, 5)], 10, 25, [0], tap_mm=8.5)
    assert not open_ended["depth_determined"]


def test_thread_depth_plain_elevation_undetermined():
    # Bare plate rectangle: outline only, no hole depiction.
    rect = [(0, -115, 0, 115), (25, -115, 25, 115),
            (0, -115, 25, -115), (0, 115, 25, 115)]
    for major, tap in ((10, 8.5), (12, 10.25)):
        ev = thread_depth_evidence(rect, major, 25, [45, -45, 70, -70],
                                   tap_mm=tap)
        assert not ev["depth_determined"] and ev["depth_mm"] is None
        assert "no standard depth" in ev["blocker"]


def test_fair3_12_front_elevation_has_no_thread_depiction():
    path = FAIR3 / "FAIR3_D02.pdf"
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    from app.services.dim_line_parser import parse_vector_pdf_dimensions
    from app.services.sheet_segmenter import segment_pdf_sheet
    sheet = segment_pdf_sheet(path)
    parsed = parse_vector_pdf_dimensions(sheet, pdf_path=path)
    mm = parsed["mm_per_pt"]
    front = next(v for v in sheet["views"] if v["view_type"] == "front")
    x0, y0, x1, y1 = front["bbox"]
    cx = (x0 + x1) / 2.0
    # (a, r): a = depth through the 25 mm plate, r = transverse.
    esegs = [((s[1] - y0) * mm, (s[0] - cx) * mm,
              (s[3] - y0) * mm, (s[2] - cx) * mm)
             for s in front["segs"]]
    assert len(esegs) <= 12  # outline only
    for major, tap, centres in ((10, 8.5, [45, -45]),
                                (12, 10.25, [70, -70])):
        ev = thread_depth_evidence(esegs, major, 25.0, centres,
                                   tap_mm=tap)
        assert not ev["depth_determined"], ev
        assert ev["axial_span_mm"] == pytest.approx(25.0, abs=0.5)


# --- concentric circle depth evidence -----------------------------------

def test_concentric_circle_depth_blocker_and_proof():
    segs = [(0, 14.8, 3.175, 14.8), (0, -14.8, 3.175, -14.8),
            (3.175, 14.3, 3.175, 27.94)]
    ev = concentric_circle_depth_evidence(
        segs, [29.6, 31.954], bore_diameter_mm=28.6,
        axial_labels_mm=[12.7, 6.35])
    by_dia = {c["diameter_mm"]: c for c in ev["circles"]}
    assert by_dia[29.6]["depth_determined"]
    assert by_dia[29.6]["axial_intervals_mm"] == [[0.0, 3.175]]
    assert not by_dia[31.954]["depth_determined"]
    assert "Ø31.954" in by_dia[31.954]["blocker"]
    assert not ev["all_determined"]


def test_fair3_06_concentric_depths_undetermined():
    path = FAIR3 / "FAIR3_C02.pdf"
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    from app.services.dim_line_parser import parse_vector_pdf_dimensions
    from app.services.sheet_segmenter import segment_pdf_sheet
    sheet = segment_pdf_sheet(path)
    parsed = parse_vector_pdf_dimensions(sheet, pdf_path=path)
    mm = parsed["mm_per_pt"]
    side = next(v for v in sheet["views"] if v["view_type"] == "side")
    x0, y0 = side["bbox"][0], side["bbox"][1]
    h = side["bbox"][3] - side["bbox"][1]
    esegs = [((s[0] - x0) * mm, (s[1] - y0 - h / 2.0) * mm,
              (s[2] - x0) * mm, (s[3] - y0 - h / 2.0) * mm)
             for s in side["segs"]]
    ev = concentric_circle_depth_evidence(
        esegs, [31.954, 32.958], bore_diameter_mm=28.6,
        axial_labels_mm=[12.7, 6.35])
    assert not ev["all_determined"]
    assert all(not c["depth_determined"] for c in ev["circles"])
    assert all(c["blocker"] for c in ev["circles"])
    # Plate levels still proven; only the two circles block.
    assert 3.175 in ev["axial_levels_mm"]
    assert 9.525 in ev["axial_levels_mm"]
