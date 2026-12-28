"""Phase 12 round 3 worker J — FAILED verdict mapping.

FAIR_12 (shaft collar, dual 8.0mm/0.31in labels) regressed to FAILED with
only a unit-conflict missing_info outstanding. Root cause: CHECK_F FAIL
(2 disconnected but B-Rep-valid bodies; CHECK_E 3/3 PASS) hit hard-FAIL ->
FAILED mappings in cad_verifier/validation_engine, the Phase 9 downgrade
only covered suspect/parametric/multipart (not generic missing_info), and
critical error taxonomy re-forced FAILED. CHECK_A FAIL never mapped to
FAILED by itself.

Rule: hard check FAIL + missing_info -> NEEDS CLARIFICATION with reasons
(export blocked); FAILED reserved for geometry impossibility (invalid
B-Rep / zero solids / zero volume / failed feature) or hard FAIL with
complete information. Never VERIFIED, never silent-wrong.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.cad_verifier import geometry_is_impossible, map_verification_status
from app.services.validation_engine import generate_validation_report

REPO = Path(__file__).resolve().parents[2]
FAIR12 = REPO / "benchmark/real/fair-heldout-drawings/drawings/FAIR_12_fairb07_rev411327_shaft_collar.pdf"
REAL01 = REPO / "benchmark/real/real-drawings/real-drawings/drawings/partwork_flange-plate-drawing.pdf"
UNIT_CONFLICT = "Units assumed mm — confirm? (conflicting evidence (mm 2.1 vs in 2.1))"


# ---- verdict mapping matrix ---------------------------------------------

@pytest.mark.parametrize("integrity,dim_failed,critical", [
    ("FAIL", 0, False),   # e.g. CHECK_F disconnected bodies (FAIR_12)
    ("PASS", 1, False),   # CHECK_E dimension miss
    ("PASS", 0, True),    # critical feature mismatch
])
def test_hard_fail_plus_missing_info_is_needs_clarification(integrity, dim_failed, critical):
    assert map_verification_status(
        "NEEDS_CORRECTION", integrity, dim_failed, 0, [UNIT_CONFLICT], critical,
    ) == "NEEDS CLARIFICATION"


@pytest.mark.parametrize("integrity,dim_failed,critical", [
    ("FAIL", 0, False), ("PASS", 1, False), ("PASS", 0, True),
])
def test_hard_fail_complete_info_stays_failed(integrity, dim_failed, critical):
    assert map_verification_status(
        "NEEDS_CORRECTION", integrity, dim_failed, 0, [], critical,
    ) == "FAILED"


def test_hard_fail_plus_missing_but_impossible_geometry_stays_failed():
    assert map_verification_status(
        "NEEDS_CORRECTION", "FAIL", 0, 0, [UNIT_CONFLICT], False,
        geometry_impossible=True,
    ) == "FAILED"


def test_verified_path_unchanged_and_missing_blocks_it():
    assert map_verification_status("VERIFIED", "PASS", 0, 0, [], False) == "VERIFIED"
    assert map_verification_status(
        "VERIFIED", "PASS", 0, 0, [UNIT_CONFLICT], False,
    ) != "VERIFIED"


def test_geometry_is_impossible_only_for_true_impossibility():
    disconnected_valid = {"is_valid_solid": True, "brep_check_valid": True,
                          "solid_count": 2, "volume_mm3": 353.52}
    assert geometry_is_impossible(disconnected_valid, []) is False
    assert geometry_is_impossible({**disconnected_valid, "is_valid_solid": False}, []) is True
    assert geometry_is_impossible({**disconnected_valid, "brep_check_valid": False}, []) is True
    assert geometry_is_impossible({**disconnected_valid, "solid_count": 0}, []) is True
    assert geometry_is_impossible({**disconnected_valid, "volume_mm3": 0.0}, []) is True
    assert geometry_is_impossible(disconnected_valid, [{"id": "cut1"}]) is True


# ---- synthetic incomplete still flagged ----------------------------------

def _report(*, is_valid=True, missing=(), feature_tree=()):
    return generate_validation_report(
        filename="synthetic.pdf",
        analysis={"missing_info": list(missing), "view_count": 2},
        dimensions=[{"kind": "length", "value": 100.0, "unit": "mm"}],
        parameters={"part_type": "plate_with_holes", "length": 100.0,
                    "width": 60.0, "height": 10.0},
        cad_result={
            "properties": {"is_valid_solid": is_valid,
                           "bounding_box": {"size_x": 100.0, "size_y": 60.0, "size_z": 10.0}},
            "feature_tree": list(feature_tree),
        },
    )


def test_synthetic_incomplete_flagged_needs_clarification():
    rep = _report(missing=[UNIT_CONFLICT])
    assert rep["verification_status"] == "NEEDS CLARIFICATION"
    assert rep["missing_information"] == [UNIT_CONFLICT]


def test_synthetic_invalid_solid_plus_missing_stays_failed():
    rep = _report(is_valid=False, missing=[UNIT_CONFLICT])
    assert rep["verification_status"] == "FAILED"


def test_synthetic_failed_feature_plus_missing_stays_failed():
    rep = _report(missing=[UNIT_CONFLICT], feature_tree=[
        {"id": "h1", "name": "hole", "type": "hole", "status": "failed", "error": "bool err"},
    ])
    assert rep["verification_status"] == "FAILED"


def test_disconnected_valid_solid_plus_missing_is_needs(tmp_path):
    """FAIR_12 shape in miniature: valid B-Rep, 2 bodies, unit conflict."""
    import build123d as bd

    from app.services.cad_engine import tessellate_solid
    from app.services.cad_verifier import verify_cad_against_drawing

    part = bd.Box(13, 13, 6) + bd.Pos(0, 0, 20) * bd.Box(8, 8, 2)
    tess = tessellate_solid(part)
    cad = {"properties": tess["properties"], "mesh": tess["mesh"], "feature_tree": []}

    v = verify_cad_against_drawing(
        part, cad, None, [], None, tmp_path / "d.png", "disconnected",
        missing_dimensions=[UNIT_CONFLICT],
    )
    assert v["checks"]["CHECK_F_SOLID_INTEGRITY"]["status"] == "FAIL"
    assert v["checks"]["CHECK_F_SOLID_INTEGRITY"]["solid_count"] == 2
    assert v["verification_status"] == "NEEDS CLARIFICATION"
    assert v["accuracy_status"] == "INSUFFICIENT_INFO"

    # Same geometry, no genuine drawing-information gap: proven wrong ->
    # FAILED. (The internal legacy-binding note blocks VERIFIED but does
    # not excuse a hard FAIL.)
    v2 = verify_cad_against_drawing(
        part, cad, None, [], None, tmp_path / "d2.png", "disconnected",
        missing_dimensions=[],
    )
    assert v2["verification_status"] == "FAILED"
    assert v2["accuracy_status"] == "NEEDS_CORRECTION"


# ---- integration: FAIR_12 + REAL_01 --------------------------------------

def _run_sheet(path: Path) -> dict:
    from fastapi.testclient import TestClient

    from app.database import init_db
    from app.main import app

    init_db()
    client = TestClient(app)
    with path.open("rb") as fh:
        r = client.post("/api/conversions/upload",
                        files={"file": (path.name, fh, "application/pdf")},
                        data={"units": "mm", "projection": "third_angle"})
    assert r.status_code == 201, r.text[:300]
    cid = r.json()["id"]
    try:
        r = client.post(f"/api/conversions/{cid}/analyze")
        assert r.status_code == 200, r.text[:300]
        spec = r.json()["parameters"]
        r = client.post(f"/api/conversions/{cid}/reconstruct", json={"parameters": spec})
        assert r.status_code == 200, r.text[:300]
        return r.json()["report"]
    finally:
        client.delete(f"/api/conversions/{cid}")


@pytest.mark.skipif(not FAIR12.exists(), reason="FAIR_12 sheet not present")
def test_fair12_needs_clarification_not_failed():
    rep = _run_sheet(FAIR12)
    assert rep["verification_status"] == "NEEDS CLARIFICATION", rep["discrepancies"]
    assert any("Units assumed" in m for m in rep["missing_information"])
    # Reasons carried, export-blocking verdict, never VERIFIED.
    assert rep["missing_information"]
    assert rep["is_valid_solid"] is True


@pytest.mark.skipif(not REAL01.exists(), reason="REAL_01 sheet not present")
def test_real01_verified_unchanged():
    rep = _run_sheet(REAL01)
    assert rep["verification_status"] == "VERIFIED", rep.get("discrepancies")
    assert rep["missing_information"] == []
