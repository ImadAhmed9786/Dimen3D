"""Tests for Feature-to-Dimension Association, honest 4-tier Verification Status,
OpenCASCADE Boolean Solid Comparison, Discrepancy-Driven Repair, and Zero-Leakage Blind Reconstruction.
"""
from __future__ import annotations

import math
from pathlib import Path

import build123d as bd
import ezdxf

from app.schemas import HoleFeature, ParametricModelSpec
from app.services.blind_reconstructor import reconstruct_blind_from_drawing
from app.services.cad_engine import build_solid_part, tessellate_solid
from app.services.cad_verifier import compare_solids_ocp, map_verification_status
from app.services.feature_dim_graph import build_feature_dim_graph, verify_feature_dim_graph
from app.services.validation_engine import reconstruct_and_revalidate_multiview


def test_feature_dim_association_and_mismatch_detection():
    features = [
        {"id": "outer_envelope", "feature_type": "outer_envelope", "position_mm": [0, 0, 0], "orientation": [0, 0, 1], "params": {"length_mm": 100.0, "width_mm": 60.0, "height_mm": 12.0}},
        {"id": "hole_a", "feature_type": "through_hole", "position_mm": [-30.0, 0.0, 0.0], "orientation": [0, 0, 1], "params": {"diameter_mm": 10.0}},
    ]
    dims = [
        {"id": "d1", "label": "LENGTH", "kind": "length", "value": 100.0, "unit": "mm", "source": "explicit_vector", "confidence": 0.98},
        {"id": "d2", "label": "HOLE_A Ø10", "kind": "diameter", "value": 10.0, "unit": "mm", "source": "explicit_vector", "confidence": 0.98},
    ]
    fdg = build_feature_dim_graph(features, dims, views_present=["top", "side"])
    assert fdg["summary"]["explicit_associated_dim_count"] == 2

    # 1. Exact matching solid -> zero failures!
    spec_ok = ParametricModelSpec(
        part_type="plate_with_holes", length=100.0, width=60.0, height=12.0,
        hole_pattern_type="none", hole_pattern_count=0,
        holes=[HoleFeature(id="hole_a", x=-30.0, y=0.0, diameter=10.0)],
    )
    p_ok, _ = build_solid_part(spec_ok)
    t_ok = tessellate_solid(p_ok)
    res_ok = verify_feature_dim_graph(p_ok, {"properties": t_ok["properties"]}, fdg)
    assert res_ok["failed_count"] == 0

    # 2. Displaced hole (x=-15 instead of -30) + wrong diameter (Ø14 instead of Ø10) -> catches BOTH!
    spec_bad = ParametricModelSpec(
        part_type="plate_with_holes", length=100.0, width=60.0, height=12.0,
        hole_pattern_type="none", hole_pattern_count=0,
        holes=[HoleFeature(id="hole_a", x=-15.0, y=0.0, diameter=14.0)],
    )
    p_bad, _ = build_solid_part(spec_bad)
    t_bad = tessellate_solid(p_bad)
    res_bad = verify_feature_dim_graph(p_bad, {"properties": t_bad["properties"]}, fdg)
    codes = {m["code"] for m in res_bad["mismatches"]}
    assert "HOLE_DIAMETER_ERROR" in codes
    assert "HOLE_POSITION_ERROR" in codes

    # 3. Wrong overall length (80 instead of 100) -> catches LENGTH_ERROR!
    spec_len = ParametricModelSpec(
        part_type="plate_with_holes", length=80.0, width=60.0, height=12.0,
        hole_pattern_type="none", hole_pattern_count=0,
        holes=[HoleFeature(id="hole_a", x=-30.0, y=0.0, diameter=10.0)],
    )
    p_len, _ = build_solid_part(spec_len)
    t_len = tessellate_solid(p_len)
    res_len = verify_feature_dim_graph(p_len, {"properties": t_len["properties"]}, fdg)
    assert any(m["code"] == "LENGTH_ERROR" for m in res_len["mismatches"])


def test_honest_four_tier_verification_status():
    assert map_verification_status("VERIFIED", "PASS", 0, 0, [], False) == "VERIFIED"
    assert map_verification_status("NEEDS_CORRECTION", "FAIL", 0, 0, [], False) == "FAILED"
    assert map_verification_status("VERIFIED", "PASS", 1, 0, [], False) == "FAILED"
    assert map_verification_status("VERIFIED", "PASS", 0, 0, [], True) == "FAILED"
    assert map_verification_status("INSUFFICIENT_INFO", "PASS", 0, 0, ["thickness"], False) == "NEEDS CLARIFICATION"
    assert map_verification_status("NEEDS_CORRECTION", "PASS", 0, 1, [], False) == "PARTIALLY VERIFIED"


def test_correction_loop_repairs_displaced_hole_and_wrong_length(tmp_path: Path):
    features = [
        {"id": "outer_envelope", "feature_type": "outer_envelope", "position_mm": [0, 0, 0], "orientation": [0, 0, 1], "params": {"length_mm": 110.0, "width_mm": 60.0, "height_mm": 12.0}},
        {"id": "hole_1", "feature_type": "through_hole", "position_mm": [-30.0, 0.0, 0.0], "orientation": [0, 0, 1], "params": {"diameter_mm": 10.0}},
    ]
    dims = [
        {"id": "d1", "label": "LENGTH", "kind": "length", "value": 110.0, "unit": "mm", "source": "explicit_vector", "confidence": 0.98},
        {"id": "d2", "label": "Ø10", "kind": "diameter", "value": 10.0, "unit": "mm", "source": "explicit_vector", "confidence": 0.98},
    ]
    fdg = build_feature_dim_graph(features, dims, views_present=["top", "side"])
    bad_spec = ParametricModelSpec(
        part_type="plate_with_holes", length=85.0, width=60.0, height=12.0,
        hole_pattern_type="none", hole_pattern_count=0,
        holes=[HoleFeature(id="hole_1", x=-12.0, y=0.0, diameter=16.0)],
        feature_graph={"feature_dim_graph": fdg},
    ).model_dump()
    bad_spec["feature_dim_graph"] = fdg

    part, cad_res, report, updated, hist = reconstruct_and_revalidate_multiview(
        spec_dict=bad_spec,
        filename="corrupted_plate.dxf",
        analysis={"confidence_score": 0.8, "view_count": 2, "missing_info": [], "feature_dim_graph": fdg},
        dimensions=dims,
        original_image_path=None,
        view_bounds_map={},
        out_verification_path=tmp_path / "repair.png",
        max_iterations=5,
    )
    assert len(hist) >= 2
    assert hist[0]["dim_failed"] >= 2
    assert hist[-1]["dim_failed"] == 0
    assert abs(cad_res["properties"]["bounding_box"]["size_x"] - 110.0) < 0.2
    assert updated["holes"][0]["x"] == -30.0
    assert updated["holes"][0]["diameter"] == 10.0


def test_compare_solids_ocp_rotation_invariant_iou():
    b1 = bd.Box(100, 40, 20) - bd.Cylinder(8, 26)
    b2 = b1.rotate(bd.Axis.Z, 90).moved(bd.Location((25, -18, 11)))
    m_same = compare_solids_ocp(b1, b2, sample_pts=300)
    assert m_same["boolean_iou_3d"] >= 0.99
    assert m_same["volume_error_pct"] < 0.1
    assert m_same["max_bbox_error_mm"] < 0.1

    b_wrong = bd.Box(60, 40, 20)
    m_diff = compare_solids_ocp(b1, b_wrong, sample_pts=300)
    assert m_diff["boolean_iou_3d"] < 0.70
    assert m_diff["max_bbox_error_mm"] >= 39.0


def test_blind_dxf_missing_thickness_returns_needs_clarification(tmp_path: Path):
    p = tmp_path / "single_view_missing_thk.dxf"
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 4
    msp = doc.modelspace()
    msp.add_lwpolyline([(-50, -30), (50, -30), (50, 30), (-50, 30)], close=True)
    msp.add_circle((0, 0), 8.0)
    msp.add_text("TOP VIEW 100 mm LENGTH 60 mm WIDTH", height=3.5, dxfattribs={"insert": (-50, -44)})
    doc.saveas(str(p))

    res = reconstruct_blind_from_drawing(p, out_verification_path=tmp_path / "inc.png")
    assert res["verification_status"] == "NEEDS CLARIFICATION"
    assert any("thickness" in m.lower() for m in res["missing_info"])
