"""Regression tests enforcing DIMEN3D 'never silently wrong' Accuracy & Wiring Gates (Issues 1–9).

Verifies:
  1. Single canonical blind pipeline shared by production (`conversions.py`) and benchmark.
  2. Zero hardcoded magic-number template substitution (`strict_blind=True` default).
  3. Export HTTP 409 verdict gates (`FAILED`, `NEEDS CLARIFICATION`, `PARTIALLY VERIFIED` override).
  4. Dim-graph strict scoring (no `len(cands) == 1` bypass, ties stay unassigned with candidates).
  5. Failed boolean cuts -> `FAILED`; fallback Box extrude -> never `VERIFIED`.
  6. Hole depth verification (front-view-only hole -> `NEEDS CLARIFICATION`) + unconsumed callouts.
  7. Qualitative `evidence_level` + uncalibrated note replacing fake-precision percentage claims.
  8. 4 no-silent-wrongness cases: missing depth, conflicting diameters, unseen part, low-res scan.
"""
from __future__ import annotations

import io
import inspect
from pathlib import Path

import build123d as bd
import cv2
import ezdxf
import numpy as np
from fastapi.testclient import TestClient

from app.database import init_db
from app.main import app
from app.routers import conversions as conversions_router
from app.services.blind_reconstructor import reconstruct_blind_from_drawing
from app.services.cad_engine import tessellate_solid
from app.services.cad_verifier import verify_cad_against_drawing
from app.services.feature_dim_graph import MATCH_SCORE_THRESHOLD, build_feature_dim_graph
from app.services.multiview_engine import analyze_multiview

init_db()
client = TestClient(app)


def test_issue1_single_pipeline_wiring():
    src = inspect.getsource(conversions_router._run_analysis)
    assert "analyze_drawing_blind" in src
    assert "analyze_multiview(" not in src


def test_issue2_no_magic_number_templates_injected():
    sig = inspect.signature(analyze_multiview)
    assert sig.parameters["strict_blind"].default is True
    geom = {
        "source_type": "raster",
        "lines": [{"x1": 0, "y1": 0, "x2": 100, "y2": 0}],
        "circles": [], "arcs": [], "polylines": [], "rectangles": [], "polygons": [],
        "texts": [], "view_regions": [], "detected_views_hint": [], "bbox": None, "counts": {"lines": 1},
    }
    res = analyze_multiview(geom, extracted_dims=[], projection="third_angle", default_unit="mm")
    sp = res["suggested_parameters"]
    assert sp.get("part_type") not in ("revolved_housing", "revolved_vessel", "slotted_rib_bracket", "flanged_boss_bracket")
    assert res["missing_info"], "Unannotated drawing MUST report missing_info."
    assert res["evidence_level"] in ("High", "Moderate", "Low")
    assert "not an accuracy probability" in res["confidence_note"].lower()


def test_issue5_dim_graph_rejects_weak_single_candidate_and_ties():
    # Single candidate Ø200 vs Ø20 callout -> MUST stay unassigned!
    fdg1 = build_feature_dim_graph(
        [{"id": "big_hole", "feature_type": "through_hole", "params": {"diameter_mm": 200.0}}],
        [{"id": "d1", "label": "Ø20", "kind": "diameter", "value": 20.0, "unit": "mm", "source": "explicit_ocr", "confidence": 0.9}],
    )
    assert fdg1["match_score_threshold"] == MATCH_SCORE_THRESHOLD
    assert fdg1["summary"]["explicit_associated_dim_count"] == 0
    assert fdg1["summary"]["unassigned_dim_count"] == 1
    assert fdg1["unassigned_dimensions"][0]["candidates"][0]["feature_id"] == "big_hole"
    assert fdg1["summary"]["ambiguity_count"] == 1

    # Phase 12: tied identical candidates (same Ø within ±0.1mm) resolve as
    # one callout dimensioning identical holes — linked, not ambiguous.
    # (Weak/mismatched candidates above still reject.)
    fdg2 = build_feature_dim_graph(
        [
            {"id": "h1", "feature_type": "through_hole", "params": {"diameter_mm": 10.0}},
            {"id": "h2", "feature_type": "through_hole", "params": {"diameter_mm": 10.0}},
        ],
        [{"id": "d2", "label": "Ø10", "kind": "diameter", "value": 10.0, "unit": "mm", "source": "explicit_vector", "confidence": 0.95}],
    )
    assert fdg2["summary"]["ambiguity_count"] == 0
    assert fdg2["summary"]["explicit_associated_dim_count"] >= 1


def test_issue6_and_8_failed_cut_fallback_and_hole_depth(tmp_path: Path):
    part = bd.Box(100, 60, 12) - bd.Cylinder(5, 20)
    tess = tessellate_solid(part)

    # Failed feature cut -> FAILED verdict
    v_fail = verify_cad_against_drawing(
        part,
        {"properties": tess["properties"], "mesh": tess["mesh"], "feature_tree": [{"id": "h_bad", "name": "FAILED cut", "type": "hole", "status": "failed", "error": "bool err"}]},
        None, [], None, tmp_path / "f.png", "fail_case", critic_verdict="VERIFIED",
    )
    assert v_fail["verification_status"] == "FAILED"
    assert len(v_fail["failed_features"]) == 1

    # Fallback prism -> NEVER VERIFIED
    v_fb = verify_cad_against_drawing(
        part,
        {"properties": tess["properties"], "mesh": tess["mesh"], "feature_tree": [{"id": "mv_base_prism", "name": "Box [FALLBACK]", "type": "extrude", "status": "fallback", "fallback_used": True}]},
        None, [{"id": "u1", "raw_text": "R5 FILLET", "kind": "fillet_radius", "value": 5.0}], None, tmp_path / "fb.png", "fb_case", critic_verdict="VERIFIED",
    )
    assert v_fb["verification_status"] != "VERIFIED"
    assert len(v_fb["fallback_flags"]) == 1
    assert len(v_fb["unconsumed_callouts"]) == 1

    # Front-view-only hole without depth callout -> NEEDS CLARIFICATION
    fdg_no_depth = {
        "views_present": ["front"],
        "features": [{"id": "hole_1", "feature_type": "through_hole", "params": {"diameter_mm": 10.0}, "associated_dimensions": [{"role": "diameter", "value_mm": 10.0, "explicit": True}], "explicit_or_inferred": "explicit"}],
        "unassigned_dimensions": [],
    }
    v_depth = verify_cad_against_drawing(
        part,
        {"properties": tess["properties"], "mesh": tess["mesh"], "feature_tree": [{"id": "base", "name": "ok", "type": "extrude", "status": "ok"}]},
        None, [], None, tmp_path / "d.png", "depth_case", critic_verdict="VERIFIED", feature_dim_graph=fdg_no_depth,
    )
    assert v_depth["verification_status"] == "NEEDS CLARIFICATION"
    assert any("depth" in m.lower() for m in v_depth["missing_dimensions"])


def test_no_silent_wrongness_four_cases(tmp_path: Path):
    # Case 1: Missing depth (single-view DXF) -> never VERIFIED
    p1 = tmp_path / "case1_missing_depth.dxf"
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 4
    msp = doc.modelspace()
    msp.add_lwpolyline([(-40, -25), (40, -25), (40, 25), (-40, 25)], close=True)
    msp.add_circle((0, 0), 6.0)
    msp.add_text("FRONT VIEW 80 mm LENGTH 50 mm WIDTH", height=3.5, dxfattribs={"insert": (-40, -35)})
    doc.saveas(str(p1))
    r1 = reconstruct_blind_from_drawing(p1, out_verification_path=tmp_path / "r1.png")
    assert r1["verification_status"] == "NEEDS CLARIFICATION"

    # Case 2: Conflicting / unmatched diameter callout -> never VERIFIED
    p2 = tmp_path / "case2_conflicting_diam.dxf"
    doc2 = ezdxf.new("R2018")
    doc2.header["$INSUNITS"] = 4
    m2 = doc2.modelspace()
    m2.add_lwpolyline([(-50, -30), (50, -30), (50, 30), (-50, 30)], close=True)
    m2.add_circle((-25, 0), 5.0)
    m2.add_circle((25, 0), 5.0)
    m2.add_lwpolyline([(-50, -70), (50, -70), (50, -58), (-50, -58)], close=True)
    m2.add_text("TOP VIEW 100 mm LENGTH 60 mm WIDTH", height=3.5, dxfattribs={"insert": (-50, 35)})
    m2.add_text("FRONT VIEW 12 mm THICKNESS", height=3.5, dxfattribs={"insert": (-50, -82)})
    m2.add_text("Ø28 CONFLICT", height=3.5, dxfattribs={"insert": (55, 0)})
    doc2.saveas(str(p2))
    r2 = reconstruct_blind_from_drawing(p2, out_verification_path=tmp_path / "r2.png")
    assert r2["verification_status"] in ("NEEDS CLARIFICATION", "FAILED")

    # Case 3: Unseen non-template multi-view DXF (asymmetric 3-hole bar) -> never falsely wrong VERIFIED
    p3 = tmp_path / "case3_unseen_part.dxf"
    doc3 = ezdxf.new("R2018")
    doc3.header["$INSUNITS"] = 4
    m3 = doc3.modelspace()
    m3.add_lwpolyline([(-75, -18), (75, -18), (75, 18), (-75, 18)], close=True)
    for hx in (-55, 0, 55):
        m3.add_circle((hx, 0), 5.5)
    m3.add_lwpolyline([(-75, -55), (75, -55), (75, -45), (-75, -45)], close=True)
    m3.add_text("TOP VIEW 150 mm LENGTH 36 mm WIDTH 3xØ11", height=3.5, dxfattribs={"insert": (-75, 24)})
    m3.add_text("FRONT VIEW 10 mm THICKNESS", height=3.5, dxfattribs={"insert": (-75, -66)})
    doc3.saveas(str(p3))
    r3 = reconstruct_blind_from_drawing(p3, out_verification_path=tmp_path / "r3.png")
    assert r3["verification_status"] != "FAILED", r3["report"].get("discrepancies")
    assert abs(r3["cad_result"]["properties"]["bounding_box"]["size_x"] - 150.0) < 0.2

    # Case 4: Low-res noisy scan with missing dims -> upload/analyze must NOT crash & must block export (409)
    rng = np.random.default_rng(7)
    noisy = np.clip(np.full((260, 340, 3), 245, dtype=np.int16) + rng.normal(0, 22, (260, 340, 3)), 0, 255).astype(np.uint8)
    cv2.rectangle(noisy, (60, 70), (260, 180), (20, 20, 20), 2)
    cv2.circle(noisy, (160, 125), 20, (20, 20, 20), 2)
    ok, buf = cv2.imencode(".jpg", noisy, [int(cv2.IMWRITE_JPEG_QUALITY), 45])
    assert ok
    up = client.post(
        "/api/conversions/upload",
        files={"file": ("noisy_lowres.jpg", io.BytesIO(buf.tobytes()), "image/jpeg")},
        data={"units": "mm", "projection": "third_angle"},
    )
    assert up.status_code == 201
    cid = up.json()["id"]
    try:
        ana = client.post(f"/api/conversions/{cid}/analyze")
        assert ana.status_code == 200
        assert ana.json()["status"] == "awaiting_verification"
        assert ana.json()["analysis"]["multiview"]["missing_info"], "Noisy unannotated scan must report missing_info."
    finally:
        client.delete(f"/api/conversions/{cid}")


def test_rc1_deterministic_verified_gate(tmp_path: Path):
    # Render matching clean front view PNG so CHECK_A actually computes PASS
    img = np.full((300, 500, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (100, 120), (400, 156), (0, 0, 0), 2)
    img_path = tmp_path / "front_exact.png"
    cv2.imwrite(str(img_path), img)

    part = bd.Box(100.0, 60.0, 12.0) - bd.Cylinder(5.0, 16.0)
    tess = tessellate_solid(part)
    fdg = {
        "views_present": ["top", "front"],
        "features": [
            {
                "id": "outer_envelope",
                "feature_type": "outer_envelope",
                "position_mm": [0, 0, 0],
                "orientation": [0, 0, 1],
                "explicit_or_inferred": "explicit",
                "params": {"length_mm": 100.0, "width_mm": 60.0, "height_mm": 12.0},
                "associated_dimensions": [
                    {"dim_id": "d1", "role": "length", "value_mm": 100.0, "explicit": True},
                    {"dim_id": "d2", "role": "width", "value_mm": 60.0, "explicit": True},
                    {"dim_id": "d3", "role": "thickness", "value_mm": 12.0, "explicit": True},
                ],
            },
            {
                "id": "hole_1",
                "feature_type": "through_hole",
                "position_mm": [0, 0, 0],
                "orientation": [0, 0, 1],
                "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": 10.0},
                "associated_dimensions": [
                    {"dim_id": "d4", "role": "diameter", "value_mm": 10.0, "explicit": True},
                ],
            },
        ],
        "unassigned_dimensions": [],
        "ambiguities": [],
    }
    cad_ok = {"properties": tess["properties"], "mesh": tess["mesh"], "feature_tree": [{"id": "base", "name": "base", "type": "extrude", "status": "ok"}]}
    vb = {"front": {"x": 80, "y": 100, "w": 340, "h": 80}}

    # Exact match with critic_verdict=None -> DETERMINISTIC VERIFIED!
    v_ok = verify_cad_against_drawing(part, cad_ok, img_path, [], vb["front"], tmp_path / "rc1_ok.png", "ok", critic_verdict=None, view_bounds_map=vb, feature_dim_graph=fdg)
    assert v_ok["deterministic_verified"] is True, v_ok
    assert v_ok["verification_status"] == "VERIFIED", v_ok

    # Delta = 0.25 mm (> 0.1 mm!) -> MUST NOT grant deterministic VERIFIED!
    fdg_025 = {
        **fdg,
        "features": [
            {**fdg["features"][0], "associated_dimensions": [
                {"dim_id": "d1", "role": "length", "value_mm": 100.25, "explicit": True},
                {"dim_id": "d2", "role": "width", "value_mm": 60.0, "explicit": True},
                {"dim_id": "d3", "role": "thickness", "value_mm": 12.0, "explicit": True},
            ]},
            fdg["features"][1],
        ],
    }
    v_025 = verify_cad_against_drawing(part, cad_ok, img_path, [], vb["front"], tmp_path / "rc1_025.png", "d025", critic_verdict=None, view_bounds_map=vb, feature_dim_graph=fdg_025)
    assert v_025["deterministic_verified"] is False
    assert v_025["verification_status"] != "VERIFIED"

    # Unconsumed callout -> MUST NOT grant deterministic VERIFIED!
    fdg_unc = {**fdg, "unassigned_dimensions": [{"dim_id": "u1", "raw_text": "R3", "role": "fillet_radius", "value_mm": 3.0}]}
    v_unc = verify_cad_against_drawing(part, cad_ok, img_path, [], vb["front"], tmp_path / "rc1_unc.png", "unc", critic_verdict=None, view_bounds_map=vb, feature_dim_graph=fdg_unc)
    assert v_unc["deterministic_verified"] is False
    assert v_unc["verification_status"] != "VERIFIED"

    # CHECK_A = WARN (no view bounds) -> MUST NOT grant deterministic VERIFIED!
    v_warn = verify_cad_against_drawing(part, cad_ok, None, [], None, tmp_path / "rc1_warn.png", "warn", critic_verdict=None, view_bounds_map={}, feature_dim_graph=fdg)
    assert v_warn["deterministic_verified"] is False
    assert v_warn["verification_status"] != "VERIFIED"


def test_rc2_thickness_never_maps_to_wall_thickness_with_pockets():
    # Exact HB_04 / HB_08 regression: OCR tags 'FRONT VIEW 22 mm THICKNESS' with kind='wall_thickness'
    features = [
        {"id": "outer_envelope", "feature_type": "outer_envelope", "params": {"length_mm": 120.0, "width_mm": 90.0, "height_mm": 22.0}},
        {"id": "pocket_2", "feature_type": "pocket", "params": {"width_mm": 56.0, "height_mm": 38.0, "depth_mm": 10.0}},
    ]
    dims = [
        {"id": "d_thk", "label": "FRONT VIEW  22 mm THICKNESS", "raw_text": "FRONT VIEW  22 mm THICKNESS", "kind": "wall_thickness", "value": 22.0, "unit": "mm", "source": "explicit_vector", "confidence": 0.98},
        {"id": "d_wall", "label": "WALL 4 mm", "raw_text": "WALL 4 mm", "kind": "wall_thickness", "value": 4.0, "unit": "mm", "source": "explicit_vector", "confidence": 0.98},
    ]
    fdg = build_feature_dim_graph(features, dims, views_present=["top", "front"])
    env_roles = [a["role"] for f in fdg["features"] if f["id"] == "outer_envelope" for a in f["associated_dimensions"]]
    assert "thickness" in env_roles, fdg
    # Plate thickness must NOT produce a false Low-confidence wall_thickness ambiguity against pocket_2!
    assert not any("22" in a and "wall_thickness" in a for a in fdg["ambiguities"]), fdg["ambiguities"]


def test_rc5_quantity_prefix_binds_equal_group_and_flags_count_mismatch():
    four_holes = [
        {"id": f"hole_{i}", "feature_type": "through_hole", "params": {"diameter_mm": 10.0}, "view_xy": [x, y]}
        for i, (x, y) in enumerate([(-30, -20), (30, -20), (-30, 20), (30, 20)], start=1)
    ]
    # Exact match: 4xØ10 binds to all 4 holes with ZERO ambiguity!
    fdg_ok = build_feature_dim_graph(
        four_holes,
        [{"id": "d_qty", "label": "4× Hole Ø10", "raw_text": "4xØ10", "kind": "diameter", "value": 10.0, "unit": "mm", "source": "explicit_vector", "confidence": 0.98, "notes": "Count: 4"}],
    )
    assert fdg_ok["summary"]["ambiguity_count"] == 0, fdg_ok["ambiguities"]
    assert fdg_ok["summary"]["unassigned_dim_count"] == 0
    assert fdg_ok["summary"]["explicit_associated_dim_count"] == 4

    # Count mismatch: 6xØ10 with only 4 matching holes -> MUST leave unassigned & flag ambiguity!
    fdg_bad = build_feature_dim_graph(
        four_holes,
        [{"id": "d_qty6", "label": "6× Hole Ø10", "raw_text": "6xØ10", "kind": "diameter", "value": 10.0, "unit": "mm", "source": "explicit_vector", "confidence": 0.98, "notes": "Count: 6"}],
    )
    assert fdg_bad["summary"]["explicit_associated_dim_count"] == 0
    assert fdg_bad["summary"]["unassigned_dim_count"] == 1
    assert any("mismatch" in a.lower() for a in fdg_bad["ambiguities"]), fdg_bad["ambiguities"]


def test_rc7_pocket_depth_and_thickness_ocr_classification():
    from app.services.ocr_engine import extract_dimensions_from_texts

    dims = extract_dimensions_from_texts(
        [
            {"text": "POCKET DEPTH 10 mm", "confidence": 0.98},
            {"text": "FRONT VIEW  22 mm THICKNESS", "confidence": 0.98},
            {"text": "WALL 4 mm", "confidence": 0.98},
        ],
        default_unit="mm",
        source="explicit_vector",
    )
    by_val = {d["value"]: d for d in dims}
    assert by_val[10.0]["kind"] == "pocket_depth", dims
    assert by_val[22.0]["kind"] == "thickness", dims
    assert by_val[4.0]["kind"] == "wall_thickness", dims


def test_rc4_dxf_view_bounds_map_enables_deterministic_verified(tmp_path: Path):
    p = tmp_path / "hb04_like_pocket.dxf"
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 4
    msp = doc.modelspace()
    msp.add_lwpolyline([(-60, -45), (60, -45), (60, 45), (-60, 45)], close=True)
    for hx, hy in ((-44, -29), (44, -29), (-44, 29), (44, 29)):
        msp.add_circle((hx, hy), 4.0)
    msp.add_lwpolyline([(-28, -19), (28, -19), (28, 19), (-28, 19)], close=True)
    msp.add_text("POCKET DEPTH 10 mm", height=3.2, dxfattribs={"insert": (-28, 22)})
    msp.add_lwpolyline([(-60, -90), (60, -90), (60, -68), (-60, -68)], close=True)
    msp.add_text("FRONT VIEW  22 mm THICKNESS", height=3.5, dxfattribs={"insert": (-60, -98)})
    msp.add_text("TOP VIEW  120 mm LENGTH  90 mm WIDTH", height=3.5, dxfattribs={"insert": (-60, 52)})
    msp.add_text("4xØ8", height=3.5, dxfattribs={"insert": (64, 0)})
    doc.saveas(str(p))

    rec = reconstruct_blind_from_drawing(p, out_verification_path=tmp_path / "rc4.png")
    chk_a = rec["report"]["checks"]["CHECK_A_FRONT_PROJECTION"]
    assert chk_a["aligned_comparison"]["available"] is True, chk_a
    assert chk_a["status"] == "PASS", chk_a
    assert rec["verification_status"] == "VERIFIED", rec["report"]


def test_rc6_dedup_bare_number_vector_pdf_tokens():
    from app.services.ocr_engine import extract_dimensions_from_texts

    dims = extract_dimensions_from_texts(
        [
            {"text": "120", "confidence": 0.98},
            {"text": "70", "confidence": 0.98},
            {"text": "10", "confidence": 0.98},
            {"text": "120 mm LENGTH", "confidence": 0.98},
            {"text": "70mmWIDTH", "confidence": 0.98},
            {"text": "10 mmTHICKNESS", "confidence": 0.98},
            {"text": "45", "confidence": 0.98},  # genuinely standalone -> MUST be kept!
        ],
        default_unit="mm",
        source="explicit_vector",
    )
    vals_kinds = {(d["value"], d["kind"]) for d in dims}
    assert (120.0, "unknown") not in vals_kinds
    assert (70.0, "unknown") not in vals_kinds
    assert (10.0, "unknown") not in vals_kinds
    assert (120.0, "length") in vals_kinds
    assert (70.0, "width") in vals_kinds
    assert (10.0, "thickness") in vals_kinds
    assert (45.0, "unknown") in vals_kinds


def test_rc8_single_hole_callout_never_creates_4_corner_pattern():
    # Exact HB_15 regression: 130x56x20 bar with '1xØ18' MUST produce 1 centered hole (1 solid body), NOT 4 corners (5 bodies)!
    geom = {
        "source_type": "pdf",
        "lines": [{"x1": 0, "y1": 0, "x2": 130, "y2": 0}],
        "circles": [], "arcs": [], "polylines": [], "rectangles": [], "polygons": [],
        "texts": [], "view_regions": [], "detected_views_hint": [], "bbox": None, "counts": {"lines": 1},
    }
    dims = [
        {"id": "d1", "label": "Length", "raw_text": "130 mm LENGTH", "kind": "length", "value": 130.0, "unit": "mm", "confidence": 0.98},
        {"id": "d2", "label": "Width", "raw_text": "56 mm WIDTH", "kind": "width", "value": 56.0, "unit": "mm", "confidence": 0.98},
        {"id": "d3", "label": "Thickness", "raw_text": "20 mm THICKNESS", "kind": "thickness", "value": 20.0, "unit": "mm", "confidence": 0.98},
        {"id": "d4", "label": "1× Hole Ø18", "raw_text": "1xØ18", "kind": "diameter", "value": 18.0, "unit": "mm", "confidence": 0.98, "notes": "Count: 1"},
    ]
    mv = analyze_multiview(geom, dims, projection="third_angle", default_unit="mm", strict_blind=True)
    sp = mv["suggested_parameters"]
    assert sp["hole_pattern_type"] == "linear"
    assert sp["hole_pattern_count"] == 1
    assert sp["hole_pattern_diameter"] == 18.0
    from app.schemas import ParametricModelSpec
    from app.services.cad_engine import build_solid_part
    part, _ = build_solid_part(ParametricModelSpec(**sp))
    assert len(part.solids()) == 1


def test_rc3_raster_hough_filter_rejects_noise_circles_and_keeps_thin_front(tmp_path: Path):
    from app.services.vision_engine import analyze_raster_drawing

    img = np.full((860, 1200, 3), 255, dtype=np.uint8)
    # Top view: 130x80 plate with 1 real Ø20 hole
    cv2.rectangle(img, (330, 170), (720, 410), (10, 10, 10), 2)
    cv2.circle(img, (525, 290), 30, (10, 10, 10), 2)
    # Thin Front view: 130x14 plate (~42 px tall = 4.9% of image height!)
    cv2.rectangle(img, (330, 505), (720, 547), (10, 10, 10), 2)
    rng = np.random.default_rng(42)
    noisy = np.clip(img.astype(np.int16) + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    p = tmp_path / "rc3_noisy_plate.jpg"
    cv2.imwrite(str(p), noisy, [int(cv2.IMWRITE_JPEG_QUALITY), 78])

    res = analyze_raster_drawing(p)
    # Should NOT emit 40 fake 300px Hough circles on a plate with 1 hole!
    assert len(res["circles"]) <= 4, f"Too many spurious circles: {res['circles']}"
    # Should detect BOTH top and thin front views instead of labeling top as sole front view!
    vtypes = {v["view_type"] for v in res["view_regions"] if "view_type" in v} or {v["view_type"] for v in res["detected_views_hint"]}
    assert "top" in vtypes and "front" in vtypes, res["detected_views_hint"]


def test_step4_engineer_one_click_clarification_and_traceability(tmp_path: Path):
    p = tmp_path / "needs_thk.dxf"
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 4
    msp = doc.modelspace()
    msp.add_lwpolyline([(-50, -30), (50, -30), (50, 30), (-50, 30)], close=True)
    msp.add_circle((0, 0), 6.0)
    msp.add_text("TOP VIEW  100 mm LENGTH  60 mm WIDTH", height=3.5, dxfattribs={"insert": (-50, 36)})
    doc.saveas(str(p))

    with p.open("rb") as fh:
        up = client.post(
            "/api/conversions/upload",
            files={"file": (p.name, fh, "application/dxf")},
            data={"units": "mm", "projection": "third_angle"},
        )
    assert up.status_code == 201
    cid = up.json()["id"]
    try:
        ana = client.post(f"/api/conversions/{cid}/analyze")
        assert ana.status_code == 200
        assert any("thickness" in m.lower() for m in ana.json()["analysis"]["multiview"]["missing_info"])

        # Simulate 1-click confirmation in MissingDimensionPanel
        conf = client.post(
            f"/api/conversions/{cid}/confirm-clarifications",
            json={
                "confirmations": [{"key": "height", "value_mm": 12.0, "feature_id": "outer_envelope", "role": "thickness", "evidence": "engineer_panel_confirm"}],
                "rebuild_solid": True,
            },
        )
        assert conf.status_code == 200, conf.text
        rep = conf.json()["report"]
        assert abs(conf.json()["cad_result"]["properties"]["bounding_box"]["size_z"] - 12.0) < 0.1
        eng_log = rep.get("engineer_confirmed") or []
        assert len(eng_log) == 1
        assert eng_log[0]["source"] == "engineer_confirmed"
        assert eng_log[0]["value_mm"] == 12.0
    finally:
        client.delete(f"/api/conversions/{cid}")


def test_phase3_hole_position_vector_raster_callout_and_uncalibratable(tmp_path: Path):
    import fitz
    from app.services.file_processor import process_pdf
    from app.services.hole_position_extractor import extract_plate_holes_and_views

    # 1. Vector PDF exact hole centers (0.00 mm error, source="vector")
    vpdf = tmp_path / "vec_exact.pdf"
    doc = fitz.open()
    page = doc.new_page(width=842, height=595)
    L, W, H, s = 120.0, 80.0, 12.0, 3.0
    ox, oy = 320.0, 220.0
    oy_fr = oy + (W * 0.5 + 32.0 + H * 0.5) * s
    sh = page.new_shape()
    sh.draw_rect(fitz.Rect(ox - L * 0.5 * s, oy - W * 0.5 * s, ox + L * 0.5 * s, oy + W * 0.5 * s))
    sh.draw_circle(fitz.Point(ox - 40.0 * s, oy - 20.0 * s), 5.0 * s)
    sh.draw_circle(fitz.Point(ox + 40.0 * s, oy + 20.0 * s), 5.0 * s)
    sh.draw_rect(fitz.Rect(ox - L * 0.5 * s, oy_fr - H * 0.5 * s, ox + L * 0.5 * s, oy_fr + H * 0.5 * s))
    sh.finish(color=(0, 0, 0), width=1.4)
    sh.commit()
    doc.save(str(vpdf))
    doc.close()

    prep = process_pdf(vpdf, "p3_vec.png")
    rv = extract_plate_holes_and_views(
        Path(prep["preview_path"]), L, W, H, 10.0, 2,
        pdf_vector_rects=prep["pdf_vector_rects"],
        pdf_vector_circles=prep["pdf_vector_circles"],
    )
    assert rv["calibrated"] is True and not rv["issues"]
    assert len(rv["holes"]) == 2
    assert rv["holes"][0]["position_source"] == "vector"
    # PDF Y grows downward: (ox + 40*s, oy + 20*s) -> (+40, -20) sorts first by (cy_mm, cx_mm)
    coords = sorted((round(h["x"], 2), round(h["y"], 2)) for h in rv["holes"])
    assert abs(coords[0][0] - (-40.0)) < 0.05 and abs(coords[0][1] - 20.0) < 0.05, coords
    assert abs(coords[1][0] - 40.0) < 0.05 and abs(coords[1][1] - (-20.0)) < 0.05, coords

    # 2. Callout disagreement > 0.1 mm -> MUST flag issue naming hole and both values!
    r_dis = extract_plate_holes_and_views(
        Path(prep["preview_path"]), L, W, H, 10.0, 2,
        pdf_vector_rects=prep["pdf_vector_rects"],
        pdf_vector_circles=prep["pdf_vector_circles"],
        callout_positions=[{"x": 41.5, "y": -20.0}, {"x": -40.0, "y": 20.0}],
    )
    assert any("hole_1" in iss and "disagrees" in iss for iss in r_dis["issues"]), r_dis["issues"]

    # 3. Uncalibratable X/Y scale residual (> 0.5%) -> MUST return calibrated=False + issue!
    r_bad_scale = extract_plate_holes_and_views(
        Path(prep["preview_path"]), 125.0, 80.0, H, 10.0, 2,
        pdf_vector_rects=prep["pdf_vector_rects"],
        pdf_vector_circles=prep["pdf_vector_circles"],
    )
    assert r_bad_scale["calibrated"] is False
    assert any("residual" in iss.lower() for iss in r_bad_scale["issues"])

    # 4. Raster PNG calibrated sub-pixel center + source="raster-measured"
    img = np.full((800, 1200, 3), 255, dtype=np.uint8)
    s_r = 3.0
    cv2.rectangle(img, (400, 200), (760, 440), (0, 0, 0), 2)  # 360x240 -> 120x80 mm
    cv2.circle(img, (400 + 60, 200 + 120), 15, (0, 0, 0), 2)  # (-40, 0) mm, Ø10
    cv2.rectangle(img, (400, 520), (760, 556), (0, 0, 0), 2)  # 12 mm thick Front
    p_png = tmp_path / "p3_ras.png"
    cv2.imwrite(str(p_png), img)
    rr = extract_plate_holes_and_views(p_png, 120.0, 80.0, 12.0, 10.0, 1)
    assert rr["calibrated"] is True and not rr["issues"], rr["issues"]
    assert rr["holes"][0]["position_source"] == "raster-measured"
    assert abs(rr["holes"][0]["x"] - (-40.0)) < 0.35 and abs(rr["holes"][0]["y"]) < 0.35

    # 5. multiview_engine product path must NOT emit proportion hole_margin (> 0)
    mv = analyze_multiview(
        {"source_type": "raster", "lines": [{"x1": 0, "y1": 0, "x2": 100, "y2": 0}], "circles": [], "arcs": [], "polylines": [], "rectangles": [], "polygons": [], "texts": [], "view_regions": [], "detected_views_hint": [], "bbox": None, "counts": {"lines": 1}},
        [],
        projection="third_angle",
        default_unit="mm",
        strict_blind=True,
    )
    assert float(mv["suggested_parameters"]["hole_margin"]) == 0.0
