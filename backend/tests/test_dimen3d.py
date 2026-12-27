"""Automated tests for DIMEN3D backend services and FastAPI endpoints."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import ParametricModelSpec
from app.services.cad_engine import generate_cad_result
from app.services.export_engine import ExportError, perform_export
from app.services.file_processor import FileProcessingError, prepare_drawing, validate_extension
from app.services.multiview_engine import analyze_multiview
from app.services.ocr_engine import extract_dimensions_from_texts
from app.services.sample_generator import create_mounting_plate_dxf


def test_validate_extension():
    assert validate_extension("drawing.DXF") == ".dxf"
    assert validate_extension("part.png") == ".png"
    assert validate_extension("plan.pdf") == ".pdf"
    with pytest.raises(FileProcessingError):
        validate_extension("malware.exe")


def test_ocr_dimension_parser():
    texts = [
        {"text": "4xØ10 THRU", "confidence": 0.95},
        {"text": "120 mm LENGTH", "confidence": 0.95},
        {"text": "R4", "confidence": 0.9},
        {"text": "C2", "confidence": 0.9},
        {"text": "M8x1.25", "confidence": 0.92},
        {"text": "45°", "confidence": 0.9},
    ]
    dims = extract_dimensions_from_texts(texts, default_unit="mm")
    kinds = {d["kind"] for d in dims}
    assert "diameter" in kinds
    assert "length" in kinds
    assert "fillet_radius" in kinds
    assert "chamfer" in kinds
    assert "thread" in kinds
    assert "angle" in kinds


def test_sample_dxf_and_multiview():
    with tempfile.TemporaryDirectory() as td:
        dxf_path = Path(td) / "plate.dxf"
        create_mounting_plate_dxf(dxf_path)
        parsed = prepare_drawing(dxf_path, ".dxf", "test_dxf_01")
        assert parsed["source_type"] == "vector_dxf"
        assert parsed["counts"]["circles"] == 5
        assert parsed["bbox"]["width"] == pytest.approx(120.0, abs=0.5)
        assert parsed["bbox"]["height"] == pytest.approx(80.0, abs=0.5)

        dims = extract_dimensions_from_texts(parsed["texts"])
        mv = analyze_multiview(parsed, dims, projection="third_angle", default_unit="mm")
        assert mv["view_count"] >= 1
        assert mv["suggested_parameters"]["length"] == pytest.approx(120.0, abs=1.0)
        assert mv["suggested_parameters"]["width"] == pytest.approx(80.0, abs=1.0)


def test_cad_kernel_valid_solids_and_exports():
    for part_type in ("plate_with_holes", "cylinder_flange", "l_bracket", "revolved_shaft", "enclosure_shell"):
        spec = ParametricModelSpec(
            part_type=part_type,
            part_name=f"test_{part_type}",
            length=100.0,
            width=60.0,
            height=12.0,
            outer_diameter=80.0,
            inner_diameter=30.0,
            hole_pattern_type="corners" if part_type == "plate_with_holes" else "none",
            hole_pattern_count=4 if part_type == "plate_with_holes" else 0,
            hole_pattern_diameter=8.0,
        )
        _, result = generate_cad_result(spec)
        assert result["properties"]["is_valid_solid"] is True
        assert result["properties"]["volume_mm3"] > 0
        assert result["mesh"]["triangle_count"] > 0
        assert len(result["feature_tree"]) >= 1

    # Export STEP, IGES, STL
    spec = ParametricModelSpec(
        part_type="plate_with_holes",
        part_name="test_export_plate",
        length=120.0,
        width=80.0,
        height=12.0,
        hole_pattern_type="corners",
        hole_pattern_count=4,
        hole_pattern_diameter=10.0,
    )
    for fmt in ("step", "iges", "stl"):
        info = perform_export("pytest01", spec, fmt)
        assert info["validated"] is True
        assert info["file_size_bytes"] > 100
        assert Path(info["path"]).exists()

    # SLDPRT must NOT silently rename STEP when SolidWorks is not installed
    from app.config import _check_solidworks
    if not _check_solidworks()["available"]:
        with pytest.raises(ExportError):
            perform_export("pytest01", spec, "sldprt")


def test_api_end_to_end():
    with TestClient(app) as client:
        r = client.get("/api/system/health")
        assert r.status_code == 200
        assert r.json()["app"] == "DIMEN3D"

        r = client.get("/api/system/capabilities")
        assert r.status_code == 200
        assert "cad_kernel" in r.json()

        # Create sample DXF -> analyze -> reconstruct -> export STEP
        r = client.post("/api/conversions/sample")
        assert r.status_code == 201
        cid = r.json()["id"]

        r = client.post(f"/api/conversions/{cid}/analyze")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "awaiting_verification"
        assert len(data["dimensions"]) >= 3

        params = data["parameters"]
        r = client.post(f"/api/conversions/{cid}/reconstruct", json={"parameters": params})
        assert r.status_code == 200
        rec = r.json()
        assert rec["status"] == "completed"
        assert rec["is_solid_valid"] is True
        assert rec["cad_result"]["properties"]["volume_mm3"] > 0

        r = client.post("/api/auth/signup", json={"email": "e2e_plate@dimen3d.test", "password": "password123", "full_name": "E2E Tester"})
        if r.status_code == 409:
            r = client.post("/api/auth/login", json={"email": "e2e_plate@dimen3d.test", "password": "password123"})
        assert r.status_code in (200, 201), r.text
        auth_headers = {"Authorization": f"Bearer {r.json()['access_token']}"}
        # Ensure at least 1 credit if test re-runs on persisted DB
        if r.json()["user"]["credits"] < 1:
            client.post("/api/auth/credits/add", json={"pack_id": "starter_10"}, headers=auth_headers)

        # Export gating: PARTIALLY VERIFIED requires explicit override=true
        r_blk = client.post(f"/api/exports/{cid}", json={"format": "step"}, headers=auth_headers)
        assert r_blk.status_code == 409, r_blk.text

        r = client.post(f"/api/exports/{cid}", json={"format": "step", "override": True, "override_reason": "test"}, headers=auth_headers)
        assert r.status_code == 201, r.text
        exp = r.json()
        assert exp["format"] == "step"
        assert exp["validated"] is True
        assert exp["override_used"] is True
        assert exp["credits_remaining"] is not None

        # Download STEP file and verify ISO-10303-21 signature
        dl = client.get(exp["download_url"], headers=auth_headers)
        assert dl.status_code == 200
        assert b"ISO-10303-21" in dl.content[:512]
