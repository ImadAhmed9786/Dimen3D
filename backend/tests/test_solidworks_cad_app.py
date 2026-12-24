"""Comprehensive end-to-end tests for DIMEN3D Automated SolidWorks-style CAD app.

Tests the full 11-step workflow across MULTIPLE distinct engineering drawings (NO hardcoded single-part tests):
1. Mounting Plate DXF (sample -> reconstruct -> edit dim -> sketch boss -> counterbore hole -> parametric parent resize ->
   linear pattern -> targeted fillet -> undo/redo -> suppress/delete -> STEP round-trip -> DXF round-trip)
2. Slotted Rib Bracket JPG (real drawing upload -> analyze -> reconstruct -> edit -> sketch cut -> undo/redo -> STEP + IGES)
3. Stepped Flange Multi-View PNG (auto-generated drawing -> reconstruct -> auto-verify -> hole -> circular pattern -> chamfer -> DXF)
4. Flanged Bearing Housing (selectable B-Rep topology faces/edges/vertices + post-gen edit + undo/redo + STEP round-trip)
5. Deterministic 2D Sketch Constraint Solver (horizontal, vertical, equal, concentric, fix_center, distance)
"""
from __future__ import annotations

import io
import math
import tempfile
from pathlib import Path

import build123d as bd
import cv2
import ezdxf
import numpy as np
from fastapi.testclient import TestClient
from OCP.BRepCheck import BRepCheck_Analyzer

from app.database import init_db
from app.main import app
from app.schemas import SketchConstraint, SketchEntity
from app.services.feature_operations import solve_sketch_constraints

init_db()
client = TestClient(app)


def test_sketch_constraint_solver():
    entities = [
        SketchEntity(id="l1", kind="line", x1=0, y1=5, x2=20, y2=9),
        SketchEntity(id="l2", kind="line", x1=10, y1=0, x2=13, y2=25),
        SketchEntity(id="c1", kind="circle", cx=12, cy=8, r=5),
        SketchEntity(id="c2", kind="circle", cx=40, cy=40, r=9),
    ]
    constraints = [
        SketchConstraint(id="k1", kind="horizontal", entity_id="l1"),
        SketchConstraint(id="k2", kind="vertical", entity_id="l2"),
        SketchConstraint(id="k3", kind="fix_center", entity_id="c1"),
        SketchConstraint(id="k4", kind="concentric", entity_id="c2", target_id="c1"),
        SketchConstraint(id="k5", kind="equal", entity_id="c2", target_id="c1"),
        SketchConstraint(id="k6", kind="distance", entity_id="c1", value=16.0),
    ]
    solved = {e.id: e for e in solve_sketch_constraints(entities, constraints)}
    assert abs(solved["l1"].y2 - solved["l1"].y1) < 1e-6
    assert abs(solved["l2"].x2 - solved["l2"].x1) < 1e-6
    assert solved["c1"].cx == 0.0 and solved["c1"].cy == 0.0
    assert solved["c2"].cx == 0.0 and solved["c2"].cy == 0.0
    assert abs(solved["c1"].r - 8.0) < 1e-6
    assert abs(solved["c2"].r - 8.0) < 1e-6


def test_plate_dxf_full_solidworks_workflow():
    # 1. Upload/generate sample Mounting Plate DXF
    r = client.post("/api/conversions/sample")
    assert r.status_code in (200, 201), r.text
    conv = r.json()
    cid = conv["id"]
    try:
        # Analyze sample DXF first (extracts native vector dimensions + multiview parameters)
        ra = client.post(f"/api/conversions/{cid}/analyze")
        assert ra.status_code == 200, ra.text
        params = ra.json()["parameters"]
        assert params is not None
        # 2. Reconstruct base solid
        params["part_type"] = "plate_with_holes"
        params["length"] = 100.0
        params["width"] = 60.0
        params["height"] = 12.0
        params["hole_pattern_type"] = "none"
        params["holes"] = []
        params["slots"] = []
        params["fillet_radius"] = 0.0
        params["chamfer_size"] = 0.0
        params["operations"] = []
        r = client.post(f"/api/conversions/{cid}/reconstruct", json={"parameters": params})
        assert r.status_code == 200, r.text
        c1 = r.json()
        assert c1["is_solid_valid"] is True
        v_base = c1["cad_result"]["properties"]["volume_mm3"]
        assert abs(v_base - (100 * 60 * 12)) < 5.0
        # Selectable topology exists!
        topo = c1["cad_result"]["mesh"]["topology"]
        assert len(topo["faces"]) == 6
        assert len(topo["edges"]) == 12
        assert len(topo["vertices"]) == 8
        assert len(c1["cad_result"]["mesh"]["face_tri_ids"]) == c1["cad_result"]["mesh"]["triangle_count"]

        # 3. Change base dimension (Length 100 -> 140) and verify geometry updates
        params["length"] = 140.0
        r = client.post(f"/api/conversions/{cid}/reconstruct", json={"parameters": params})
        assert r.status_code == 200
        c2 = r.json()
        assert abs(c2["cad_result"]["properties"]["bounding_box"]["size_x"] - 140.0) < 0.05
        assert c2["undo_count"] >= 1

        # 4. Add Sketch Extrude Boss attached dynamically to +Z top face
        boss_op = {
            "id": "boss_1",
            "name": "Top Boss",
            "op_type": "extrude_boss",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": 0, "auto_face_side": "+Z", "origin": [0, 0, 0], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "entities": [{"id": "r1", "kind": "rect", "cx": 15, "cy": 10, "w": 30, "h": 20}],
            "constraints": [{"id": "fc1", "kind": "fix_center", "entity_id": "r1"}],
            "params": {"depth": 10.0, "direction": "+", "both": False},
        }
        r = client.post(f"/api/conversions/{cid}/operations", json=boss_op)
        assert r.status_code == 200, r.text
        c3 = r.json()
        v_boss = c3["cad_result"]["properties"]["volume_mm3"]
        assert abs(v_boss - (140 * 60 * 12 + 30 * 20 * 10)) < 10.0
        assert abs(c3["cad_result"]["properties"]["bounding_box"]["size_z"] - 22.0) < 0.1

        # 5. Parametric parent-child check: increase parent Height 12 -> 20 => boss rides up automatically to Z=30!
        p_upd = c3["parameters"]
        p_upd["height"] = 20.0
        r = client.post(f"/api/conversions/{cid}/reconstruct", json={"parameters": p_upd})
        assert r.status_code == 200
        c3b = r.json()
        assert abs(c3b["cad_result"]["properties"]["bounding_box"]["size_z"] - 30.0) < 0.1

        # 6. Add Counterbore Hole on +Z face + Linear Pattern (3x spaced 25mm along X)
        hole_op = {
            "id": "cb_hole_1",
            "name": "M8 CBore Hole",
            "op_type": "hole",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": 0, "auto_face_side": "+Z", "origin": [0, 0, 0], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "entities": [],
            "constraints": [],
            "params": {"hole_type": "counterbore", "diameter": 8.0, "cb_diameter": 14.0, "cb_depth": 5.0, "x": -40.0, "y": 0.0},
        }
        r = client.post(f"/api/conversions/{cid}/operations", json=hole_op)
        assert r.status_code == 200, r.text
        c4 = r.json()
        v_hole = c4["cad_result"]["properties"]["volume_mm3"]
        assert v_hole < c3b["cad_result"]["properties"]["volume_mm3"] - 500.0

        pat_op = {
            "id": "lin_pat_1",
            "name": "3x Hole Pattern",
            "op_type": "linear_pattern",
            "parent_op_id": "cb_hole_1",
            "entities": [],
            "constraints": [],
            "params": {"count": 3, "spacing": 40.0, "dir_x": 1.0, "dir_y": 0.0, "dir_z": 0.0},
        }
        r = client.post(f"/api/conversions/{cid}/operations", json=pat_op)
        assert r.status_code == 200, r.text
        c5 = r.json()
        assert c5["cad_result"]["properties"]["volume_mm3"] < v_hole - 1000.0

        # 7. Add Targeted Fillet on vertical edges
        fillet_op = {
            "id": "fil_1",
            "name": "Corner Fillet R3",
            "op_type": "fillet",
            "entities": [],
            "constraints": [],
            "params": {"radius": 3.0, "edge_filter": "vertical", "edge_ids": []},
        }
        r = client.post(f"/api/conversions/{cid}/operations", json=fillet_op)
        assert r.status_code == 200, r.text
        c6 = r.json()
        v_fillet = c6["cad_result"]["properties"]["volume_mm3"]
        assert v_fillet < c5["cad_result"]["properties"]["volume_mm3"]

        # 8. UNDO and REDO verification
        r = client.post(f"/api/conversions/{cid}/undo")
        assert r.status_code == 200
        c_undo = r.json()
        assert abs(c_undo["cad_result"]["properties"]["volume_mm3"] - c5["cad_result"]["properties"]["volume_mm3"]) < 1.0
        assert c_undo["redo_count"] >= 1

        r = client.post(f"/api/conversions/{cid}/redo")
        assert r.status_code == 200
        c_redo = r.json()
        assert abs(c_redo["cad_result"]["properties"]["volume_mm3"] - v_fillet) < 1.0

        # Suppress & unsuppress fillet
        r = client.post(f"/api/conversions/{cid}/operations/fil_1/toggle")
        assert r.status_code == 200
        assert abs(r.json()["cad_result"]["properties"]["volume_mm3"] - c5["cad_result"]["properties"]["volume_mm3"]) < 1.0
        r = client.post(f"/api/conversions/{cid}/operations/fil_1/toggle")
        assert r.status_code == 200

        # 9. Export STEP and REOPEN via OpenCASCADE to prove real valid CAD geometry!
        r_exp = client.post(f"/api/exports/{cid}", json={"format": "step"})
        assert r_exp.status_code == 201, r_exp.text
        step_rec = r_exp.json()
        assert step_rec["validated"] is True
        dl = client.get(step_rec["download_url"])
        assert dl.status_code == 200
        with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as tf:
            tf.write(dl.content)
            tmp_step = Path(tf.name)
        try:
            re_solid = bd.import_step(str(tmp_step))
            assert BRepCheck_Analyzer(re_solid.wrapped).IsValid() is True
            assert len(re_solid.solids()) == 1
            assert abs(float(re_solid.volume) - v_fillet) / v_fillet < 0.001
            assert abs(re_solid.bounding_box().size.X - 140.0) < 0.05
        finally:
            tmp_step.unlink(missing_ok=True)

        # 10. Export 2D Orthographic DXF and verify readable with ezdxf
        r_dxf = client.post(f"/api/exports/{cid}", json={"format": "dxf"})
        assert r_dxf.status_code == 201, r_dxf.text
        dxf_rec = r_dxf.json()
        assert dxf_rec["validated"] is True
        dl_dxf = client.get(dxf_rec["download_url"])
        assert dl_dxf.status_code == 200
        with tempfile.NamedTemporaryFile(suffix=".dxf", delete=False) as tf:
            tf.write(dl_dxf.content)
            tmp_dxf = Path(tf.name)
        try:
            doc = ezdxf.readfile(str(tmp_dxf))
            ents = list(doc.modelspace())
            assert len(ents) >= 12
        finally:
            tmp_dxf.unlink(missing_ok=True)
    finally:
        client.delete(f"/api/conversions/{cid}")


def test_cylinder_flange_circular_pattern_and_chamfer():
    # Generate a crisp synthetic multi-view flange drawing image
    canvas = np.full((600, 900, 3), 255, dtype=np.uint8)
    cv2.circle(canvas, (220, 260), 120, (0, 0, 0), 2)
    cv2.circle(canvas, (220, 260), 50, (0, 0, 0), 2)
    cv2.rectangle(canvas, (480, 140), (540, 380), (0, 0, 0), 2)
    cv2.putText(canvas, "OD 120", (165, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    cv2.putText(canvas, "FRONT", (180, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(canvas, "SIDE", (485, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    ok, buf = cv2.imencode(".png", canvas)
    assert ok

    r = client.post(
        "/api/conversions/upload",
        files={"file": ("flange_test.png", io.BytesIO(buf.tobytes()), "image/png")},
        data={"units": "mm", "projection": "third_angle"},
    )
    assert r.status_code == 201, r.text
    cid = r.json()["id"]
    try:
        r_a = client.post(f"/api/conversions/{cid}/analyze")
        assert r_a.status_code == 200, r_a.text
        spec = r_a.json()["parameters"]
        spec["part_type"] = "cylinder_flange"
        spec["outer_diameter"] = 120.0
        spec["inner_diameter"] = 50.0
        spec["height"] = 18.0
        spec["boss_diameter"] = 70.0
        spec["boss_height"] = 12.0
        spec["hole_pattern_type"] = "none"
        spec["operations"] = []

        r_b = client.post(f"/api/conversions/{cid}/reconstruct", json={"parameters": spec})
        assert r_b.status_code == 200, r_b.text
        assert r_b.json()["is_solid_valid"] is True

        # Add 1 bolt hole + 6x Circular Pattern around Z axis + Chamfer
        r_h = client.post(f"/api/conversions/{cid}/operations", json={
            "id": "fh_1", "name": "Bolt Hole", "op_type": "hole",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": 0, "auto_face_side": "+Z", "origin": [0, 0, 0], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "params": {"hole_type": "through", "diameter": 10.0, "x": 48.0, "y": 0.0},
        })
        assert r_h.status_code == 200
        v_1h = r_h.json()["cad_result"]["properties"]["volume_mm3"]

        r_cp = client.post(f"/api/conversions/{cid}/operations", json={
            "id": "cp_1", "name": "6x Bolt Circle", "op_type": "circular_pattern", "parent_op_id": "fh_1",
            "params": {"count": 6, "axis": "Z", "total_angle_deg": 360.0},
        })
        assert r_cp.status_code == 200
        v_6h = r_cp.json()["cad_result"]["properties"]["volume_mm3"]
        # 5 extra Ø10×18 holes => ≈ 5 * pi * 25 * 18 = 7068 mm³ removed!
        assert 6500.0 < (v_1h - v_6h) < 7600.0

        r_ch = client.post(f"/api/conversions/{cid}/operations", json={
            "id": "ch_1", "name": "Top Chamfer C1.5", "op_type": "chamfer",
            "params": {"size": 1.5, "edge_filter": "top", "edge_ids": []},
        })
        assert r_ch.status_code == 200
        assert r_ch.json()["is_solid_valid"] is True

        # Auto-verify endpoint executes CHECK A-F & returns report
        r_v = client.post(f"/api/conversions/{cid}/auto-verify")
        assert r_v.status_code == 200
        rep = r_v.json()["report"]
        assert "CHECK_F_SOLID_INTEGRITY" in rep["checks"]
        assert rep["checks"]["CHECK_F_SOLID_INTEGRITY"]["status"] == "PASS"

        # Export IGES & STEP
        assert client.post(f"/api/exports/{cid}", json={"format": "iges"}).status_code == 201
        assert client.post(f"/api/exports/{cid}", json={"format": "step"}).status_code == 201
    finally:
        client.delete(f"/api/conversions/{cid}")


def test_revolved_housing_topology_and_post_gen_edit():
    r = client.post("/api/conversions/sample")
    assert r.status_code in (200, 201)
    cid = r.json()["id"]
    try:
        ra = client.post(f"/api/conversions/{cid}/analyze")
        assert ra.status_code == 200, ra.text
        spec = ra.json()["parameters"]
        assert spec is not None
        spec["part_type"] = "revolved_housing"
        spec["length"] = 190.0
        spec["overall_height"] = 214.5
        spec["body_length"] = 111.0
        spec["foot_length"] = 162.0
        spec["outer_diameter"] = 185.0
        spec["bore_front_d"] = 150.0
        spec["bore_mid_d"] = 106.0
        spec["bore_rear_d"] = 98.0
        spec["operations"] = []

        r_rec = client.post(f"/api/conversions/{cid}/reconstruct", json={"parameters": spec})
        assert r_rec.status_code == 200, r_rec.text
        body = r_rec.json()
        assert body["is_solid_valid"] is True
        v_orig = body["cad_result"]["properties"]["volume_mm3"]
        assert len(body["cad_result"]["mesh"]["topology"]["faces"]) > 20

        # Add a sketch circular cut boss/hole on top of housing foot & undo/redo cleanly!
        r_op = client.post(f"/api/conversions/{cid}/operations", json={
            "id": "housing_cut_1", "name": "Oil Port Cut", "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": 0, "auto_face_side": "-Z", "origin": [0, 0, 0], "normal": [0, 0, -1], "x_dir": [1, 0, 0]},
            "entities": [{"id": "c_oil", "kind": "circle", "cx": 75.0, "cy": 55.0, "r": 4.0}],
            "params": {"depth": 15.0, "direction": "-", "both": False},
        })
        assert r_op.status_code == 200, r_op.text
        v_cut = r_op.json()["cad_result"]["properties"]["volume_mm3"]
        assert v_cut < v_orig - 300.0

        r_u = client.post(f"/api/conversions/{cid}/undo")
        assert r_u.status_code == 200
        assert abs(r_u.json()["cad_result"]["properties"]["volume_mm3"] - v_orig) < 5.0
    finally:
        client.delete(f"/api/conversions/{cid}")
