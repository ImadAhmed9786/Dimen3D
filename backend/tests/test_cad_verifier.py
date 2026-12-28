"""Tests for the mandatory CHECK A–F CAD verifier, honest status gates, and visual self-repair loop."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import build123d as bd

from app.schemas import ParametricModelSpec
from app.services.ai_cad_coder import generate_and_verify_cad_script
from app.services.cad_engine import generate_cad_result
from app.services.cad_verifier import (
    run_solid_integrity_checks,
    verify_cad_against_drawing,
)


def test_verifier_detects_disconnected_solids(tmp_path: Path):
    # Two separated boxes = invalid single-part assembly (solid_count == 2)
    b1 = bd.Box(20, 20, 20)
    b2 = bd.Box(20, 20, 20).moved(bd.Location((60, 0, 0)))
    compound = b1 + b2
    spec = ParametricModelSpec(part_type="block", length=80, width=20, height=20)
    _, cad_res = generate_cad_result(spec)
    integ = run_solid_integrity_checks(compound, cad_res)
    assert integ["solid_count"] == 2
    assert integ["status"] == "FAIL"
    assert any("Disconnected" in msg for msg in integ["issues"])


def test_verifier_honest_status_gates_and_section_cut(tmp_path: Path):
    # Hollow cylinder flange: section cut must show closed area & internal cavity!
    spec = ParametricModelSpec(
        part_type="cylinder_flange",
        outer_diameter=100.0,
        inner_diameter=40.0,
        height=16.0,
        boss_diameter=60.0,
        boss_height=20.0,
        hole_pattern_type="none",
        hole_pattern_count=0,
    )
    from app.services.cad_engine import build_solid_part, tessellate_solid
    part, _ = build_solid_part(spec)
    tess = tessellate_solid(part)
    cad_res = {"properties": tess["properties"], "mesh": tess["mesh"]}
    dims = [
        {"value": 100.0, "kind": "diameter", "unit": "mm", "confidence": 0.95, "label": "OD"},
        {"value": 40.0, "kind": "diameter", "unit": "mm", "confidence": 0.95, "label": "Bore"},
    ]

    # Without independent critic verification, a valid solid MUST NOT claim VERIFIED!
    v_offline = verify_cad_against_drawing(
        part=part,
        cad_result=cad_res,
        original_image_path=None,
        explicit_dims=dims,
        front_view_bounds=None,
        out_image_path=tmp_path / "offline_v.png",
        title="Flange Offline",
        section_plane="YZ",
        critic_verdict=None,
    )
    assert v_offline["accuracy_status"] == "NEEDS_CORRECTION"
    assert v_offline["checks"]["CHECK_D_SECTION_CUT"]["status"] == "PASS"
    assert v_offline["checks"]["CHECK_E_DIMENSIONS"]["failed_count"] == 0
    assert (tmp_path / "offline_v.png").is_file()

    # Phase 7 Step 1: AI critic verdict alone WITHOUT feature_dim_graph MUST NOT issue VERIFIED!
    v_ok = verify_cad_against_drawing(
        part=part,
        cad_result=cad_res,
        original_image_path=None,
        explicit_dims=dims,
        front_view_bounds=None,
        out_image_path=tmp_path / "ok_v.png",
        title="Flange Verified",
        section_plane="YZ",
        critic_verdict="VERIFIED",
    )
    assert v_ok["accuracy_status"] == "NEEDS_CORRECTION"
    assert v_ok["verification_status"] != "VERIFIED"
    assert any("legacy_global_pool" in m for m in v_ok["missing_dimensions"])

    # With a WRONG explicit dimension (120 vs actual 100) -> MUST block VERIFIED even if critic said VERIFIED!
    wrong_dims = [{"value": 120.0, "kind": "diameter", "unit": "mm", "confidence": 0.95, "label": "OD"}]
    v_bad = verify_cad_against_drawing(
        part=part,
        cad_result=cad_res,
        original_image_path=None,
        explicit_dims=wrong_dims,
        front_view_bounds=None,
        out_image_path=tmp_path / "bad_v.png",
        title="Flange Bad Dim",
        section_plane="YZ",
        critic_verdict="VERIFIED",
    )
    assert v_bad["checks"]["CHECK_E_DIMENSIONS"]["failed_count"] == 1
    assert v_bad["accuracy_status"] == "NEEDS_CORRECTION"


def test_iterative_repair_loop_tracks_best_iteration(tmp_path: Path):
    img = tmp_path / "dwg.png"
    img.write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
            "0000000c4944415408d763f8ffff3f0005fe02fea73581840000000049454e44ae426082"
        )
    )
    # Initial build: wrong length 60 mm instead of 100 mm
    def fake_init(image_path, api_key, prompt, model="gemini-3-flash-preview"):
        return {
            "part_name": "Test Block",
            "reasoning": "Initial guess",
            "section_plane": "YZ",
            "params": {"length": 60.0, "width": 40.0, "height": 20.0},
            "cad_script": "import build123d as bd\nPARAMS={'length':60.0,'width':40.0,'height':20.0}\ndef build_part(params):\n    return bd.Box(params['length'],params['width'],params['height'])\n",
        }

    critic_calls = {"n": 0}
    def fake_critic(orig_p, verif_p, api_key, prompt):
        critic_calls["n"] += 1
        if critic_calls["n"] == 1:
            return {
                "verdict": "NEEDS_CORRECTION",
                "discrepancies": [{"view": "front", "category": "dimension_extraction", "severity": "major", "description": "Length is 60 instead of 100"}],
                "fix_plan": "Update length to 100 mm",
                "params": {"length": 100.0, "width": 40.0, "height": 20.0},
                "cad_script": "import build123d as bd\nPARAMS={'length':100.0,'width':40.0,'height':20.0}\ndef build_part(params):\n    return bd.Box(params['length'],params['width'],params['height'])\n",
            }
        return {
            "verdict": "VERIFIED",
            "discrepancies": [],
            "missing_dimensions": [],
            "assumptions": [],
            "fix_plan": "",
        }

    dims = [{"value": 100.0, "kind": "length", "unit": "mm", "confidence": 0.95, "label": "Length"}]
    with patch("app.services.ai_cad_coder._call_gemini_vision", side_effect=fake_init), \
         patch("app.services.ai_cad_coder._call_gemini_critic_and_repair", side_effect=fake_critic):
        bundle = generate_and_verify_cad_script(
            image_path=img,
            api_key="fake",
            extracted_dims=dims,
            raw_texts=[],
            max_attempts=5,
            verification_image_path=tmp_path / "proof.png",
        )
    # Phase 7 Step 1: critic VERIFIED without feature_dim_graph caps below VERIFIED!
    assert bundle["accuracy_status"] != "VERIFIED"
    assert bundle["verification"]["verification_status"] != "VERIFIED"
    assert len(bundle["iteration_history"]) == 2
    assert bundle["iteration_history"][0]["dim_failed"] == 1
    assert bundle["iteration_history"][1]["dim_failed"] == 0
    assert bundle["script_params"]["length"] == 100.0
    assert (tmp_path / "proof.png").is_file()
