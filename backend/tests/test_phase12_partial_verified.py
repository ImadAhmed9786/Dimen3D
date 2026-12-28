"""Phase 12 round 6 worker P — PARTIALLY -> VERIFIED evidence caps.

FAIR_06 capped by CHECK_B WARN: the bushing end view's body-OD step
circle was punched as a hole, erasing solid material from the drawing
silhouette (IoU 0.577). FAIR_14 capped by CHECK_A WARN (sheet has
top+side, no front) and CHECK_B WARN despite IoU 0.933 (aspect compared
unrotated against a vertical-strip side view, thin dimension inflated
by stroke width). REAL_06 capped by CHECK_A IoU 0.779 (thin U walls
measured at stroke outside, not centerlines).

Fixes are evidence-only; thresholds unchanged (IoU >= 0.78, aspect
<= 15%, dimension deltas <= 0.1 mm, feature-linked binding required).
Synthetic incomplete cases must stay flagged.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.cad_verifier import _compute_aligned_view_comparison

REPO = Path(__file__).resolve().parents[2]
FAIR = REPO / "benchmark" / "real" / "fair-heldout-drawings" / "drawings"
REAL = REPO / "benchmark" / "real" / "real-drawings" / "real-drawings" / "drawings"


def _annulus_cad_result(outer_d: float, bore_d: float, depth: float = 10.0):
    """Mesh of a hollow disk facing Y (side projection = annulus)."""
    n = 96
    verts, idx = [], []
    for r in (outer_d / 2.0, bore_d / 2.0):
        for y in (0.0, depth):
            for i in range(n):
                a = 2.0 * np.pi * i / n
                verts.append([r * np.cos(a), y, r * np.sin(a)])
    # ring offsets: 0 outer@y0, 1 outer@y1, 2 bore@y0, 3 bore@y1 (each n)
    def quad(a, b, c, d):
        idx.extend([[a, b, c], [a, c, d]])
    for i in range(n):
        j = (i + 1) % n
        quad(i, j, n + j, n + i)                      # outer wall
        quad(2 * n + j, 2 * n + i, 3 * n + i, 3 * n + j)  # bore wall
        quad(j, i, 2 * n + i, 2 * n + j)              # front annulus
        quad(n + i, n + j, 3 * n + j, 3 * n + i)      # back annulus
    return {
        "properties": {"bounding_box": {
            "size_x": outer_d, "size_y": depth, "size_z": outer_d}},
        "mesh": {"vertices": verts, "indices": idx},
    }


def _box_cad_result(sx, sy, sz):
    verts = [[x, y, z] for x in (0, sx) for y in (0, sy) for z in (0, sz)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
             (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    idx = []
    for a, b, c, d in faces:
        idx.extend([[a, b, c], [a, c, d]])
    return {
        "properties": {"bounding_box": {
            "size_x": sx, "size_y": sy, "size_z": sz}},
        "mesh": {"vertices": verts, "indices": idx},
    }


def test_step_circle_not_punched_as_hole(tmp_path):
    # Flanged-bushing end view: flange OD 110, body OD 80 (step edge,
    # solid behind it), bore 48. Silhouette = disk minus bore only.
    img = np.full((300, 300), 255, np.uint8)
    for d in (220, 160, 96):
        cv2.circle(img, (150, 150), d // 2, 0, 3)
    cv2.line(img, (150, 20), (150, 280), 0, 1)   # centerlines
    cv2.line(img, (20, 150), (280, 150), 0, 1)
    path = tmp_path / "bushing_end.png"
    cv2.imwrite(str(path), img)
    cmp_ = _compute_aligned_view_comparison(
        path, {"x": 35, "y": 35, "w": 230, "h": 230},
        _annulus_cad_result(110.0, 48.0), proj_axes=(0, 2))
    assert cmp_["available"]
    assert cmp_["silhouette_iou"] >= 0.78
    assert cmp_["status"] == "PASS"


def test_true_hole_still_punched(tmp_path):
    # Plate face with a real through-hole: no nested ring inside the
    # hole, so it must still be punched (hollow-vs-hollow).
    img2 = np.full((300, 300), 255, np.uint8)
    cv2.circle(img2, (150, 150), 110, 0, 3)
    cv2.circle(img2, (150, 150), 48, 0, 3)
    path2 = tmp_path / "disk_hole.png"
    cv2.imwrite(str(path2), img2)
    cmp_ = _compute_aligned_view_comparison(
        path2, {"x": 35, "y": 35, "w": 230, "h": 230},
        _annulus_cad_result(110.0, 48.0), proj_axes=(0, 2))
    assert cmp_["status"] == "PASS" and cmp_["silhouette_iou"] >= 0.80


def test_vertical_strip_side_view_rotation_aware_aspect(tmp_path):
    # Thin plate side elevation drawn as a vertical strip: model side
    # extents 70 (Y) x 4.8 (Z); drawing strip 28 x 400 px.
    img = np.full((460, 120), 255, np.uint8)
    cv2.rectangle(img, (45, 30), (73, 430), 0, 3)
    path = tmp_path / "strip.png"
    cv2.imwrite(str(path), img)
    cmp_ = _compute_aligned_view_comparison(
        path, {"x": 40, "y": 25, "w": 38, "h": 410},
        _box_cad_result(70.0, 70.0, 4.8), proj_axes=(1, 2))
    assert cmp_["available"]
    assert cmp_["best_rotation_deg"] in (90, 270)
    assert cmp_["aspect_deviation_pct"] <= 15.0
    assert cmp_["status"] == "PASS"


def test_wrong_shape_still_fails_projection(tmp_path):
    # Synthetic incomplete/wrong evidence stays flagged: drawing disk
    # vs model thin strip must not PASS.
    img = np.full((300, 300), 255, np.uint8)
    cv2.circle(img, (150, 150), 110, 0, 3)
    path = tmp_path / "disk.png"
    cv2.imwrite(str(path), img)
    cmp_ = _compute_aligned_view_comparison(
        path, {"x": 35, "y": 35, "w": 230, "h": 230},
        _box_cad_result(110.0, 110.0, 12.0), proj_axes=(0, 2))
    assert cmp_["status"] != "PASS"


def _reconstruct(path: Path, tmp_path: Path):
    from app.services.blind_reconstructor import reconstruct_blind_from_drawing
    return reconstruct_blind_from_drawing(
        path, out_verification_path=tmp_path / f"{path.stem}_verify.png")


@pytest.mark.parametrize("prefix", ["FAIR_06", "FAIR_14"])
def test_fair_partial_now_verified(prefix, tmp_path):
    hits = sorted(FAIR.glob(prefix + "*.pdf"))
    if not hits:
        pytest.skip(f"{prefix} sheet not present")
    res = _reconstruct(hits[0], tmp_path)
    rep = res["report"]
    assert rep["missing_information"] == []
    assert rep["verified_blockers"] == []
    assert res["verification_status"] == "VERIFIED"
    checks = rep["checks"]
    assert checks["CHECK_A_FRONT_PROJECTION"]["status"] == "PASS"
    assert checks["CHECK_B_SIDE_PROJECTION"]["status"] == "PASS"
    assert checks["CHECK_D_SECTION_CUT"]["status"] == "PASS"
    assert checks["CHECK_E_DIMENSIONS"]["status"] == "PASS"
    assert checks["CHECK_E_DIMENSIONS"]["mode"] == "feature_linked"
    assert checks["CHECK_E_DIMENSIONS"]["failed_count"] == 0
    assert checks["CHECK_E_DIMENSIONS"]["unverified_count"] == 0
    assert checks["CHECK_F_SOLID_INTEGRITY"]["status"] == "PASS"
    for c in checks["CHECK_E_DIMENSIONS"]["checks"]:
        assert c["status"] == "PASS" and c["delta_mm"] <= 0.1


@pytest.mark.parametrize("name", [
    "partwork_flange-plate-drawing.pdf",      # REAL_01
    "partwork_flanged-bushing-drawing.pdf",   # REAL_02
    "partwork_formed-u-bracket-drawing.pdf",  # REAL_06
])
def test_real_sheets_still_verified(name, tmp_path):
    path = REAL / name
    if not path.exists():
        pytest.skip("REAL sheet not present")
    res = _reconstruct(path, tmp_path)
    assert res["report"]["missing_information"] == []
    assert res["report"]["verified_blockers"] == []
    assert res["verification_status"] == "VERIFIED"


def test_synthetic_incomplete_still_flagged(tmp_path):
    # No feature graph + no view evidence: legacy pool can never issue
    # VERIFIED, and the blocker list must name why.
    from app.schemas import ParametricModelSpec
    from app.services.cad_engine import generate_cad_result
    from app.services.cad_verifier import verify_cad_against_drawing

    spec = ParametricModelSpec(
        part_type="plate_with_holes", length=100.0, width=60.0, height=10.0)
    part, cad_res = generate_cad_result(spec)
    v = verify_cad_against_drawing(
        part=part, cad_result=cad_res, original_image_path=None,
        explicit_dims=[{"value": 100.0, "kind": "length", "unit": "mm",
                        "confidence": 0.95, "label": "L"}],
        front_view_bounds=None, out_image_path=tmp_path / "v.png",
        title="synthetic incomplete", critic_verdict=None,
        missing_dimensions=["thickness unconfirmed"],
    )
    assert v["verification_status"] != "VERIFIED"
    assert v["deterministic_verified"] is False
    assert "feature_linked" in v["verified_blockers"]
    assert "check_a_pass" in v["verified_blockers"]
    assert "no_missing_dimensions" in v["verified_blockers"]


def test_single_view_top_only_cannot_substitute_check_a(tmp_path):
    # CHECK_A substitute needs BOTH side+top PASS; top alone (front and
    # side absent) must still cap below VERIFIED.
    from app.schemas import ParametricModelSpec
    from app.services.cad_engine import generate_cad_result
    from app.services.cad_verifier import verify_cad_against_drawing

    img = np.full((320, 420), 255, np.uint8)
    cv2.rectangle(img, (60, 60), (360, 240), 0, 3)  # 300x180 = 100x60
    path = tmp_path / "top_only.png"
    cv2.imwrite(str(path), img)
    spec = ParametricModelSpec(
        part_type="plate_with_holes", length=100.0, width=60.0, height=10.0)
    part, cad_res = generate_cad_result(spec)
    v = verify_cad_against_drawing(
        part=part, cad_result=cad_res, original_image_path=path,
        explicit_dims=[], front_view_bounds=None,
        out_image_path=tmp_path / "v2.png", title="top only",
        view_bounds_map={"top": {"x": 55, "y": 55, "w": 310, "h": 190}},
    )
    assert v["checks"]["CHECK_C_TOP_PROJECTION"]["status"] == "PASS"
    assert v["checks"]["CHECK_A_FRONT_PROJECTION"]["status"] != "PASS"
    assert v["verification_status"] != "VERIFIED"


# --- Phase 12 round 7 worker R: projection WARN evidence ---
# FAIR_07 CHECK_C IoU 0.569: body-OD step ring punched instead of the
# bore (nested ring was a direct child, centerlines bridging the step
# stroke). FAIR_13 CHECK_C 0.696 / FAIR_15 CHECK_C 0.633: elongated
# rounded slots / sharp LCD window never punched. FAIR_15 CHECK_B:
# 12x346 px thin-plate strip rejected as a view crop, then aspect
# stroke-quantized. Thresholds unchanged (IoU 0.78, aspect 15%).


def _frame_cad_result(sx, sy, wx, wy):
    """Plate silhouette with a rectangular through-window (4 bars)."""
    bars = [(0, 0, sx, (sy - wy) / 2), (0, (sy + wy) / 2, sx, sy),
            (0, (sy - wy) / 2, (sx - wx) / 2, (sy + wy) / 2),
            ((sx + wx) / 2, (sy - wy) / 2, sx, (sy + wy) / 2)]
    verts, idx = [], []
    for x0, y0, x1, y1 in bars:
        b = len(verts)
        verts += [[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]]
        idx += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    return {"properties": {"bounding_box": {
                "size_x": sx, "size_y": sy, "size_z": 5.0}},
            "mesh": {"vertices": verts, "indices": idx}}


def test_rectangular_window_punched(tmp_path):
    img = np.full((240, 360), 255, np.uint8)
    cv2.rectangle(img, (30, 30), (330, 210), 0, 3)
    cv2.rectangle(img, (90, 75), (270, 165), 0, 3)  # LCD-style window
    path = tmp_path / "window.png"
    cv2.imwrite(str(path), img)
    bounds = {"x": 25, "y": 25, "w": 310, "h": 190}
    cmp_ = _compute_aligned_view_comparison(
        path, bounds, _frame_cad_result(100.0, 60.0, 60.0, 30.0),
        proj_axes=(0, 1))
    assert cmp_["status"] == "PASS" and cmp_["silhouette_iou"] >= 0.78
    # Wrong shape stays flagged: same drawing vs solid plate model.
    bad = _compute_aligned_view_comparison(
        path, bounds, _box_cad_result(100.0, 60.0, 5.0), proj_axes=(0, 1))
    assert bad["status"] != "PASS" and bad["silhouette_iou"] < 0.78


def test_rounded_slot_punched(tmp_path):
    img = np.full((240, 360), 255, np.uint8)
    cv2.rectangle(img, (30, 30), (330, 210), 0, 3)
    cv2.line(img, (110, 60), (250, 60), 0, 3)
    cv2.line(img, (110, 180), (250, 180), 0, 3)
    cv2.ellipse(img, (110, 120), (0, 60), 0, 90, 270, 0, 3)
    cv2.ellipse(img, (250, 120), (0, 60), 0, 270, 90, 0, 3)
    path = tmp_path / "slot.png"
    cv2.imwrite(str(path), img)
    cmp_ = _compute_aligned_view_comparison(
        path, {"x": 25, "y": 25, "w": 310, "h": 190},
        _frame_cad_result(100.0, 60.0, 47.0, 40.0), proj_axes=(0, 1))
    assert cmp_["status"] == "PASS" and cmp_["silhouette_iou"] >= 0.78


def test_uniform_wall_frame_not_punched(tmp_path):
    # Inner rectangle inset uniformly on every side = cavity/wall edge
    # with material behind it; silhouette stays solid.
    img = np.full((240, 360), 255, np.uint8)
    cv2.rectangle(img, (30, 30), (330, 210), 0, 3)
    cv2.rectangle(img, (48, 48), (312, 192), 0, 3)
    path = tmp_path / "wall.png"
    cv2.imwrite(str(path), img)
    cmp_ = _compute_aligned_view_comparison(
        path, {"x": 25, "y": 25, "w": 310, "h": 190},
        _box_cad_result(100.0, 60.0, 5.0), proj_axes=(0, 1))
    assert cmp_["status"] == "PASS" and cmp_["silhouette_iou"] >= 0.78


def test_thin_strip_elevation_accepted(tmp_path):
    # 12 px-wide crop of a thin-plate side elevation (FAIR_15 CHECK_B).
    img = np.full((460, 60), 255, np.uint8)
    cv2.rectangle(img, (26, 30), (34, 430), 0, 2)
    path = tmp_path / "thin_strip.png"
    cv2.imwrite(str(path), img)
    cmp_ = _compute_aligned_view_comparison(
        path, {"x": 24, "y": 25, "w": 12, "h": 410},
        _box_cad_result(120.0, 120.0, 2.4), proj_axes=(1, 2))
    assert cmp_["available"]
    assert cmp_["aspect_deviation_pct"] <= 15.0
    assert cmp_["status"] == "PASS"


@pytest.mark.parametrize("prefix,checks_pass", [
    ("FAIR_13", ["CHECK_A_FRONT_PROJECTION", "CHECK_B_SIDE_PROJECTION",
                 "CHECK_C_TOP_PROJECTION"]),
    ("FAIR_15", ["CHECK_A_FRONT_PROJECTION", "CHECK_B_SIDE_PROJECTION",
                 "CHECK_C_TOP_PROJECTION"]),
])
def test_fair13_15_projection_checks_pass(prefix, checks_pass, tmp_path):
    hits = sorted(FAIR.glob(prefix + "*.pdf"))
    if not hits:
        pytest.skip(f"{prefix} sheet not present")
    res = _reconstruct(hits[0], tmp_path)
    checks = res["report"]["checks"]
    for name in checks_pass:
        assert checks[name]["status"] == "PASS", (name, checks[name])
    assert checks["CHECK_E_DIMENSIONS"]["status"] == "PASS"
    assert not [b for b in res["report"]["verified_blockers"]
                if b.startswith("check_")]


def test_fair07_top_iou_evidence_fixed(tmp_path):
    # Bore (not body-OD step) is punched: IoU 0.569 -> 0.760. It stays
    # WARN honestly while the built body bore is Ø2 vs drawn Ø6.10
    # (builder clamp, outside verifier); a correct annulus would PASS.
    hits = sorted(FAIR.glob("FAIR_07*.pdf"))
    if not hits:
        pytest.skip("FAIR_07 sheet not present")
    res = _reconstruct(hits[0], tmp_path)
    checks = res["report"]["checks"]
    assert checks["CHECK_A_FRONT_PROJECTION"]["status"] == "PASS"
    top = checks["CHECK_C_TOP_PROJECTION"]
    assert top["available"] and top["silhouette_iou"] >= 0.74
    assert checks["CHECK_E_DIMENSIONS"]["status"] == "PASS"


# --- REAL_10 step-block side regression ---
# Side elevation is a plain rectangle tiled by the step line, hidden
# (dashed) hole/slot lines and a diagonal leader. Closing bridges the
# dashes, so the white face becomes 14 sibling compartments; several
# polygonal compartments (extent < 0.88 after corner rounding) were
# punched as compact holes, erasing solid material (IoU 0.565 WARN,
# PARTIALLY after unit confirmation instead of Phase 11 VERIFIED).
# Depth-1 compartments abutting the outline, or tiling a partitioned
# face without a dominant interior, are material faces, not voids.
# Thresholds unchanged (IoU >= 0.78).


def _partitioned_elevation(tmp_path):
    img = np.full((300, 360), 255, np.uint8)
    cv2.rectangle(img, (30, 30), (330, 270), 0, 3)   # 300x240 outline
    cv2.line(img, (30, 150), (330, 150), 0, 3)       # step line
    for x in (110, 210):                             # hidden lines
        for y in range(34, 266, 18):
            cv2.line(img, (x, y), (x, y + 10), 0, 2)
    cv2.line(img, (30, 270), (240, 30), 0, 2)        # diagonal leader
    cv2.circle(img, (200, 90), 18, 0, 3)             # cross-hole face
    path = tmp_path / "partitioned.png"
    cv2.imwrite(str(path), img)
    return path, {"x": 25, "y": 25, "w": 310, "h": 250}


def test_partitioned_elevation_compartments_not_punched(tmp_path):
    path, bounds = _partitioned_elevation(tmp_path)
    cmp_ = _compute_aligned_view_comparison(
        path, bounds, _box_cad_result(100.0, 80.0, 5.0), proj_axes=(0, 1))
    assert cmp_["available"]
    assert cmp_.get("partitioned_face_compartments", 0) >= 3
    assert cmp_["silhouette_iou"] >= 0.78
    assert cmp_["status"] == "PASS"


def test_partitioned_elevation_wrong_shape_still_fails(tmp_path):
    # Same partitioned drawing vs a model with a large through-window:
    # compartments staying filled must not blanket-pass a wrong shape.
    path, bounds = _partitioned_elevation(tmp_path)
    bad = _compute_aligned_view_comparison(
        path, bounds, _frame_cad_result(100.0, 80.0, 60.0, 40.0),
        proj_axes=(0, 1))
    assert bad["status"] != "PASS" and bad["silhouette_iou"] < 0.78


def test_real10_step_block_side_projection_passes(tmp_path):
    path = REAL / "planex2d_step-block.pdf"
    if not path.exists():
        pytest.skip("REAL_10 sheet not present")
    res = _reconstruct(path, tmp_path)
    checks = res["report"]["checks"]
    side = checks["CHECK_B_SIDE_PROJECTION"]
    assert side["status"] == "PASS" and side["silhouette_iou"] >= 0.78
    assert checks["CHECK_A_FRONT_PROJECTION"]["status"] == "PASS"
    assert checks["CHECK_C_TOP_PROJECTION"]["status"] == "PASS"
    assert checks["CHECK_E_DIMENSIONS"]["status"] == "PASS"
    # Only the unconfirmed-units question may cap the verdict (it was
    # VERIFIED after unit confirmation in Phase 11); no check blocker.
    assert not [b for b in res["report"]["verified_blockers"]
                if b.startswith("check_")]
    assert res["verification_status"] in (
        "VERIFIED", "NEEDS CLARIFICATION")


# --- Phase 13 worker X: clevis slot-void silhouette (FAIR_18) ---
# Side view: fork slot interior is the largest partitioned compartment
# (68x313 px, frac 0.302), bridged at its open mouth by the 120-degree
# dimension arc, so the filled outer contour counted the 4x16 slot
# void as material (CHECK_B IoU 0.713 WARN, sole blocker). An elongated
# partitioned compartment flanked by prong compartments abutting the
# opposite outer edges, with a mouth corridor to one outer edge free
# of sibling compartments, is an open slot void and is punched
# (corridor included). Material compartments abutting the outline
# (REAL_10) and interior pad faces surrounded by compartments are not.
# Stroke-centerline erosion restores the band adjacent to the slot
# void (compartment edge is already inside the slot-wall stroke;
# eroding thinned prongs from both sides). Thresholds unchanged
# (IoU >= 0.78, aspect <= 15%).


def _fork_cad_result(sx, sy, slot_w, slot_depth):
    """Fork silhouette: two prongs + base, slot open at the top."""
    bars = [(0, 0, (sx - slot_w) / 2, sy),
            ((sx + slot_w) / 2, 0, sx, sy),
            (0, 0, sx, sy - slot_depth)]
    verts, idx = [], []
    for x0, y0, x1, y1 in bars:
        b = len(verts)
        verts += [[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]]
        idx += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    return {"properties": {"bounding_box": {
                "size_x": sx, "size_y": sy, "size_z": 5.0}},
            "mesh": {"vertices": verts, "indices": idx}}


def _clevis_side_drawing(tmp_path):
    img = np.full((460, 360), 255, np.uint8)
    cv2.line(img, (100, 30), (150, 30), 0, 3)    # prong tops (mouth open)
    cv2.line(img, (210, 30), (260, 30), 0, 3)
    cv2.line(img, (100, 30), (100, 430), 0, 3)
    cv2.line(img, (260, 30), (260, 430), 0, 3)
    cv2.line(img, (100, 430), (260, 430), 0, 3)
    cv2.line(img, (150, 30), (150, 330), 0, 3)   # slot walls + bottom
    cv2.line(img, (210, 30), (210, 330), 0, 3)
    cv2.line(img, (150, 330), (210, 330), 0, 3)
    cv2.line(img, (140, 70), (220, 70), 0, 2)    # dimension bridge
    for y in (150, 250):                          # prong partition lines
        cv2.line(img, (100, y), (150, y), 0, 2)
        cv2.line(img, (210, y), (260, y), 0, 2)
    cv2.line(img, (100, 380), (260, 380), 0, 2)
    path = tmp_path / "clevis_side.png"
    cv2.imwrite(str(path), img)
    return path, {"x": 95, "y": 25, "w": 170, "h": 410}


def test_open_slot_void_compartment_punched(tmp_path):
    path, bounds = _clevis_side_drawing(tmp_path)
    cmp_ = _compute_aligned_view_comparison(
        path, bounds, _fork_cad_result(32.0, 80.0, 12.0, 60.0),
        proj_axes=(0, 1))
    assert cmp_.get("partitioned_face_compartments", 0) >= 3
    assert cmp_.get("slot_void_compartments_punched") == 1
    assert cmp_["silhouette_iou"] >= 0.78
    assert cmp_["status"] == "PASS"
    # Wrong shape stays flagged: same drawing vs solid model (no slot).
    bad = _compute_aligned_view_comparison(
        path, bounds, _box_cad_result(32.0, 80.0, 5.0), proj_axes=(0, 1))
    assert bad["status"] != "PASS" and bad["silhouette_iou"] < 0.78


def test_open_slot_void_horizontal_orientation(tmp_path):
    path, _bounds = _clevis_side_drawing(tmp_path)
    img = np.rot90(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)).copy()
    hpath = tmp_path / "clevis_side_h.png"
    cv2.imwrite(str(hpath), img)
    cmp_ = _compute_aligned_view_comparison(
        hpath, {"x": 25, "y": 95, "w": 410, "h": 170},
        _fork_cad_result(32.0, 80.0, 12.0, 60.0), proj_axes=(0, 1))
    assert cmp_.get("slot_void_compartments_punched") == 1
    assert cmp_["status"] == "PASS" and cmp_["silhouette_iou"] >= 0.78


def test_interior_pad_face_not_punched_as_slot(tmp_path):
    # Elongated interior pad/step face surrounded by material
    # compartments: mouth corridor is blocked on every side, so the
    # silhouette stays solid.
    img = np.full((240, 360), 255, np.uint8)
    cv2.rectangle(img, (30, 30), (330, 210), 0, 3)
    cv2.rectangle(img, (155, 55), (205, 185), 0, 3)  # pad face
    cv2.line(img, (90, 30), (90, 210), 0, 2)
    cv2.line(img, (270, 30), (270, 210), 0, 2)
    cv2.line(img, (30, 120), (155, 120), 0, 2)
    cv2.line(img, (205, 120), (330, 120), 0, 2)
    path = tmp_path / "pad.png"
    cv2.imwrite(str(path), img)
    cmp_ = _compute_aligned_view_comparison(
        path, {"x": 25, "y": 25, "w": 310, "h": 190},
        _box_cad_result(100.0, 60.0, 5.0), proj_axes=(0, 1))
    assert cmp_.get("partitioned_face_compartments", 0) >= 3
    assert not cmp_.get("slot_void_compartments_punched")
    assert cmp_["status"] == "PASS" and cmp_["silhouette_iou"] >= 0.78


def test_fair18_clevis_now_verified(tmp_path):
    hits = sorted(FAIR.glob("FAIR_18*.pdf"))
    if not hits:
        pytest.skip("FAIR_18 sheet not present")
    res = _reconstruct(hits[0], tmp_path)
    rep = res["report"]
    assert rep["missing_information"] == []
    assert rep["verified_blockers"] == []
    assert res["verification_status"] == "VERIFIED"
    checks = rep["checks"]
    assert checks["CHECK_A_FRONT_PROJECTION"]["status"] == "PASS"
    side = checks["CHECK_B_SIDE_PROJECTION"]
    assert side["status"] == "PASS" and side["silhouette_iou"] >= 0.78
    assert side.get("slot_void_compartments_punched") == 1
    assert checks["CHECK_D_SECTION_CUT"]["status"] == "PASS"
    assert checks["CHECK_E_DIMENSIONS"]["status"] == "PASS"
    assert checks["CHECK_E_DIMENSIONS"]["mode"] == "feature_linked"
    assert checks["CHECK_E_DIMENSIONS"]["failed_count"] == 0
    assert checks["CHECK_E_DIMENSIONS"]["unverified_count"] == 0
    assert checks["CHECK_F_SOLID_INTEGRITY"]["status"] == "PASS"
    for c in checks["CHECK_E_DIMENSIONS"]["checks"]:
        assert c["status"] == "PASS" and c["delta_mm"] <= 0.1
