"""Verification tests for multi-page PDF breakdown, rotation, AI CAD coder & regression fixes."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from unittest.mock import patch

import fitz
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.ai_cad_coder import (
    CadScriptError,
    execute_cad_script,
    generate_and_verify_cad_script,
    validate_cad_script,
)
from app.services.ai_interpreter import classify_part_family_heuristic


def _make_multipage_pdf(path: Path) -> bytes:
    """Create a real 3-page vector engineering drawing PDF for E2E breakdown testing."""
    doc = fitz.open()

    # Page 1: General Assembly sheet
    p1 = doc.new_page(width=842, height=595)
    p1.draw_rect(fitz.Rect(40, 40, 800, 555), width=2)
    p1.insert_text((80, 90), "GENERAL ASSEMBLY 4339-00", fontsize=18)
    p1.insert_text((80, 130), "BOM: Plate, Flange", fontsize=12)

    # Page 2: Rectangular mounting plate
    p2 = doc.new_page(width=842, height=595)
    p2.draw_rect(fitz.Rect(160, 160, 560, 400), color=(0, 0, 0), width=3)
    p2.draw_circle((220, 220), 15, color=(0, 0, 0), width=2)
    p2.draw_circle((500, 220), 15, color=(0, 0, 0), width=2)
    p2.draw_circle((220, 340), 15, color=(0, 0, 0), width=2)
    p2.draw_circle((500, 340), 15, color=(0, 0, 0), width=2)
    p2.insert_text((180, 120), "PART 4339-1-10 MOUNTING PLATE", fontsize=14)
    p2.insert_text((320, 440), "120 mm LENGTH", fontsize=12)
    p2.insert_text((590, 280), "80 mm WIDTH", fontsize=12)
    p2.insert_text((180, 490), "12 mm THICKNESS", fontsize=12)

    # Page 3: Round flange
    p3 = doc.new_page(width=842, height=595)
    p3.draw_circle((420, 300), 130, color=(0, 0, 0), width=3)
    p3.draw_circle((420, 300), 55, color=(0, 0, 0), width=2)
    p3.insert_text((180, 100), "PART 4339-1-11 FLANGE", fontsize=14)
    p3.insert_text((360, 140), "Ø90 mm", fontsize=12)
    p3.insert_text((430, 310), "Ø40 mm", fontsize=12)
    p3.insert_text((180, 500), "14 mm THICKNESS", fontsize=12)

    data = doc.tobytes()
    doc.close()
    path.write_bytes(data)
    return data


def test_multipage_pdf_breakdown_and_zip_export(tmp_path: Path):
    pdf_bytes = _make_multipage_pdf(tmp_path / "machine_pack.pdf")

    with TestClient(app) as client:
        # 1. Upload multi-page PDF
        up = client.post(
            "/api/conversions/upload",
            files={"file": ("machine_pack.pdf", pdf_bytes, "application/pdf")},
            data={"units": "mm", "projection": "third_angle"},
        )
        assert up.status_code == 201, up.text
        conv = up.json()
        cid = conv["id"]
        assert conv["analysis"]["pdf_info"]["page_count"] == 3

        # 2. List PDF pages + upright thumbnail
        pages_resp = client.get(f"/api/conversions/{cid}/pdf-pages")
        assert pages_resp.status_code == 200, pages_resp.text
        pages_data = pages_resp.json()
        assert pages_data["page_count"] == 3
        assert pages_data["pages"][1]["drawing_number"] == "4339-1-10"
        assert "Plate" in pages_data["pages"][1]["title_hint"]
        assert pages_data["pages"][2]["drawing_number"] == "4339-1-11"

        thumb_resp = client.get(f"/api/conversions/{cid}/pdf-pages/1/thumb")
        assert thumb_resp.status_code == 200
        assert thumb_resp.headers["content-type"] == "image/png"

        # 3. Rotate preview 90° persists rotate_deg
        rot_resp = client.post(f"/api/conversions/{cid}/rotate", json={"degrees": 90})
        assert rot_resp.status_code == 200
        assert rot_resp.json()["analysis"]["rotate_deg"] == 90

        # 4. Break down pages 2 & 3 into individual standalone conversions + genuine 3D solids
        bd_resp = client.post(
            f"/api/conversions/{cid}/pdf-breakdown",
            json={
                "page_indices": [1, 2],
                "project_name": "Test PDF Pack",
                "auto_analyze": True,
                "auto_build": True,
                "use_ai_coder": False,
            },
        )
        assert bd_resp.status_code == 200, bd_resp.text
        bd_data = bd_resp.json()
        assert bd_data["total_requested"] == 2
        assert bd_data["succeeded"] == 2
        assert bd_data["failed"] == 0
        for pt in bd_data["parts"]:
            assert pt["is_solid_valid"] is True
            assert pt["bbox"] is not None

        # Verify PDF analysis extracted real geometry (either multiview_feature_graph or single-view front profile)
        part1_id = bd_data["parts"][0]["conversion_id"]
        part1 = client.get(f"/api/conversions/{part1_id}").json()
        assert part1["analysis"]["source_type"] == "pdf"
        assert (
            part1["parameters"]["part_type"] == "multiview_feature_graph"
            or part1["analysis"].get("extracted_profile") is not None
        )

        # 5. Export entire project as SolidWorks-ready STEP .zip
        zip_resp = client.get(bd_data["zip_download_url"])
        assert zip_resp.status_code == 200, zip_resp.text
        zf = zipfile.ZipFile(io.BytesIO(zip_resp.content))
        names = zf.namelist()
        assert len(names) == 2
        for nm in names:
            assert nm.endswith(".step")
            assert b"ISO-10303-21" in zf.read(nm)[:256]

        # Clean up test project & parent conversion
        client.delete(f"/api/projects/{bd_data['project_id']}")
        client.delete(f"/api/conversions/{cid}")


def test_ai_cad_script_ast_security():
    unsafe_scripts = [
        "import os\ndef build_part(params):\n    return None",
        "from subprocess import run\ndef build_part(params):\n    return None",
        "def build_part(params):\n    open('x.txt', 'w')\n    return None",
        "def build_part(params):\n    return eval('1+1')",
        "def build_part(params):\n    return ().__class__.__mro__",
        "import build123d as bd\nX = 5",  # missing build_part
    ]
    for bad in unsafe_scripts:
        with pytest.raises(CadScriptError):
            validate_cad_script(bad)


def test_ai_cad_script_executes_and_respects_param_overrides():
    script = """
import build123d as bd

PARAMS = {"length": 100.0, "width": 50.0, "height": 20.0, "hole_d": 12.0}

def build_part(params):
    L = float(params.get("length", 100.0))
    W = float(params.get("width", 50.0))
    H = float(params.get("height", 20.0))
    D = float(params.get("hole_d", 12.0))
    part = bd.Box(L, W, H) - bd.Cylinder(radius=D / 2.0, height=H + 4.0)
    return part
"""
    solid1, log1, merged1 = execute_cad_script(script)
    assert solid1.is_valid()
    assert abs(solid1.bounding_box().size.X - 100.0) < 0.05
    assert merged1["hole_d"] == 12.0
    assert len(log1) == 2

    solid2, _, merged2 = execute_cad_script(script, {"length": 155.0, "hole_d": 18.0})
    assert abs(solid2.bounding_box().size.X - 155.0) < 0.05
    assert merged2["length"] == 155.0
    assert solid2.volume > solid1.volume


def test_ai_cad_coder_self_repair_loop(tmp_path: Path):
    img = tmp_path / "dummy.png"
    # Tiny valid 1x1 PNG
    img.write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
            "0000000c4944415408d763f8ffff3f0005fe02fea73581840000000049454e44ae426082"
        )
    )
    calls = {"n": 0}

    def fake_gemini(image_path, api_key, prompt, model="gemini-2.5-flash"):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "part_name": "Broken Attempt",
                "params": {"length": 80.0},
                "cad_script": "import build123d as bd\nPARAMS={'length':80.0}\ndef build_part(params):\n    return bd.Box(80,40,10).rotated(bd.Axis.Z, 45)\n",
            }
        assert "PREVIOUS ATTEMPT FAILED" in prompt
        return {
            "part_name": "Stepped Flanged Hub",
            "reasoning": "Fixed rotate() call.",
            "assumptions": ["Fillet inferred as R2"],
            "missing_dimensions": [],
            "params": {"length": 80.0, "width": 40.0, "height": 10.0},
            "cad_script": "import build123d as bd\nPARAMS={'length':80.0,'width':40.0,'height':10.0}\ndef build_part(params):\n    return bd.Box(params['length'], params['width'], params['height']).rotate(bd.Axis.Z, 0)\n",
        }

    def fake_critic(orig_p, verif_p, api_key, prompt):
        return {
            "verdict": "VERIFIED",
            "discrepancies": [],
            "missing_dimensions": [],
            "assumptions": ["Fillet inferred as R2"],
            "fix_plan": "",
        }

    with patch("app.services.ai_cad_coder._call_gemini_vision", side_effect=fake_gemini), \
         patch("app.services.ai_cad_coder._call_gemini_critic_and_repair", side_effect=fake_critic):
        out = generate_and_verify_cad_script(img, "fake-key", [], [], max_attempts=3)
    assert out["attempts"] == 1
    # Phase 7 Step 1: mocked AI critic VERIFIED without feature_dim_graph cannot bypass deterministic checks!
    assert out["accuracy_status"] != "VERIFIED"
    assert out["verification"]["verification_status"] != "VERIFIED"
    assert out["part_name"] == "Stepped Flanged Hub"
    assert out["script_params"]["length"] == 80.0


def test_rotate_drum_not_misclassified_as_housing():
    """Regression test for conversion 93c5bbd0 (Liquid Separator Rotate Drum OCR)."""
    analysis = {
        "counts": {"section_lines": 10, "hidden_lines": 40, "lines": 180},
        "raw_texts": [
            "PROJECTION", "ITEMNO", "DESCRIPTION", "FINISH SIZE", "MATERIAL", "QTY",
            "540", "Flange plate", "6Thk", "SS304", "Shell plate", "2Thk",
        ],
        "multiview": {"view_count": 3, "detected_views": [{"view_type": "front"}, {"view_type": "section"}]},
    }
    dims = [
        {"value": 20.0, "kind": "unknown", "unit": "mm", "confidence": 0.85},
        {"value": 94.0, "kind": "unknown", "unit": "mm", "confidence": 0.85},
        {"value": 540.0, "kind": "length", "unit": "mm", "confidence": 0.90},
        {"value": 274.0, "kind": "diameter", "unit": "mm", "confidence": 0.90},
    ]
    cls = classify_part_family_heuristic(analysis, dims)
    assert cls["part_type"] == "revolved_vessel"


def test_drum_sleeve_and_guide_shaft_not_misclassified():
    """Regression tests for P05 (Drum Sleeve) & P06 (Guide Shaft) from real PDF breakdown."""
    p05_analysis = {
        "counts": {"section_lines": 8, "hidden_lines": 60, "lines": 220},
        "raw_texts": ["THIRD ANGLE", "PROJECTION", "SECTION A-A", "Rotate drum", "30", "23", "70-0.1"],
        "multiview": {"view_count": 4, "detected_views": [{"view_type": "front"}, {"view_type": "section"}]},
    }
    p05_dims = [{"value": 70.0, "kind": "unknown", "unit": "mm", "confidence": 0.85}, {"value": 30.0, "kind": "unknown", "unit": "mm", "confidence": 0.85}]
    assert classify_part_family_heuristic(p05_analysis, p05_dims)["part_type"] != "revolved_vessel"

    p06_analysis = {
        "counts": {"section_lines": 0, "hidden_lines": 328, "lines": 540},
        "raw_texts": ["THIRD ANGLE", "PROJECTION", "110", "40", "80"],
        "multiview": {"view_count": 4, "detected_views": [{"view_type": "front"}, {"view_type": "top"}, {"view_type": "side"}]},
    }
    p06_dims = [{"value": 110.0, "kind": "unknown", "unit": "mm", "confidence": 0.9}, {"value": 22.0, "kind": "unknown", "unit": "mm", "confidence": 0.8}]
    assert classify_part_family_heuristic(p06_analysis, p06_dims)["part_type"] != "slotted_rib_bracket"


def test_pdf_breakdown_single_page_endpoint(tmp_path: Path):
    pdf_bytes = _make_multipage_pdf(tmp_path / "stream_pack.pdf")
    with TestClient(app) as client:
        up = client.post(
            "/api/conversions/upload",
            files={"file": ("stream_pack.pdf", pdf_bytes, "application/pdf")},
            data={"units": "mm", "projection": "third_angle"},
        )
        cid = up.json()["id"]
        r1 = client.post(
            f"/api/conversions/{cid}/pdf-breakdown-page",
            json={"page_index": 1, "project_name": "Stream Test", "auto_analyze": True, "auto_build": True},
        )
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["part"]["page_number"] == 2
        assert d1["part"]["is_solid_valid"] is True

        r2 = client.post(
            f"/api/conversions/{cid}/pdf-breakdown-page",
            json={"page_index": 2, "project_id": d1["project_id"], "auto_analyze": True, "auto_build": True},
        )
        assert r2.status_code == 200, r2.text
        assert r2.json()["project_id"] == d1["project_id"]
        assert r2.json()["part"]["is_solid_valid"] is True

        client.delete(f"/api/projects/{d1['project_id']}")
        client.delete(f"/api/conversions/{cid}")

