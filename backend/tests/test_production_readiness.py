"""Tests for production readiness: noisy drawing fallback, mass properties,
/api/health/capabilities, JWT auth, 3 free credits, credit deduction, and 402 paywall.
"""
from __future__ import annotations

import io
import uuid

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.database import init_db
from app.main import app
from app.schemas import ParametricModelSpec
from app.services.cad_engine import compute_mass_properties, generate_cad_result

init_db()
client = TestClient(app)


def test_health_capabilities_endpoint():
    r = client.get("/api/health/capabilities")
    assert r.status_code == 200
    body = r.json()
    assert "summary" in body
    assert "ocr" in body["summary"]
    assert "dwg_conversion" in body["summary"]
    assert "brep_export" in body["summary"]
    assert body["summary"]["brep_export"] is True
    assert body["summary"]["overall_status"] in ("healthy", "degraded", "unhealthy")


def test_mass_properties_calculation():
    # 100 x 50 x 20 mm block = 100,000 mm³ = 100 cm³
    mp = compute_mass_properties(100_000.0)
    assert mp["volume_cm3"] == 100.0
    assert abs(mp["aluminum_6061_kg"] - 0.27) < 1e-4
    assert abs(mp["mild_steel_kg"] - 0.785) < 1e-4

    spec = ParametricModelSpec(part_type="block", length=100.0, width=50.0, height=20.0)
    _, res = generate_cad_result(spec)
    assert res["properties"]["mass_properties"]["volume_cm3"] == 100.0
    assert abs(res["properties"]["mass_properties"]["aluminum_6061_kg"] - 0.27) < 1e-3
    assert abs(res["properties"]["mass_properties"]["mild_steel_kg"] - 0.785) < 1e-3


def test_noisy_low_res_drawing_resilience():
    # Create a tiny, low-contrast, noisy 220x160 scan with no readable text
    rng = np.random.default_rng(7)
    noisy = np.full((160, 220, 3), 235, dtype=np.uint8)
    noise = rng.integers(-12, 12, size=noisy.shape, dtype=np.int16)
    noisy = np.clip(noisy.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.rectangle(noisy, (50, 40), (170, 120), (175, 175, 175), 1)
    ok, buf = cv2.imencode(".png", noisy)
    assert ok

    r_up = client.post(
        "/api/conversions/upload",
        files={"file": ("tiny_noisy_scan.png", io.BytesIO(buf.tobytes()), "image/png")},
        data={"units": "mm", "projection": "third_angle"},
    )
    assert r_up.status_code == 201, r_up.text
    cid = r_up.json()["id"]
    try:
        r_an = client.post(f"/api/conversions/{cid}/analyze")
        assert r_an.status_code == 200, r_an.text
        data = r_an.json()
        assert data["status"] == "awaiting_verification"
        assert isinstance(data.get("detected_dimensions"), list)
        assert len(data["detected_dimensions"]) >= 3
        # Must carry warnings about low-res / missing info instead of crashing!
        warns = " ".join(data["analysis"]["multiview"]["warnings"]).lower()
        assert "low-resolution" in warns or "contrast" in warns or "sparse" in warns

        # Reconstruct using safe fallback parameters — OpenCASCADE must produce a valid solid
        r_rec = client.post(f"/api/conversions/{cid}/reconstruct", json={"parameters": data["parameters"]})
        assert r_rec.status_code == 200, r_rec.text
        assert r_rec.json()["is_solid_valid"] is True
        assert r_rec.json()["cad_result"]["properties"]["mass_properties"]["volume_cm3"] > 0
    finally:
        client.delete(f"/api/conversions/{cid}")


def test_auth_free_preview_credit_deduction_and_402_paywall():
    email = f"beta_{uuid.uuid4().hex[:8]}@dimen3d.test"
    other_email = f"other_{uuid.uuid4().hex[:8]}@dimen3d.test"

    # 1. Anonymous user can upload, analyze, and reconstruct (free 3D preview!)
    r_sample = client.post("/api/conversions/sample")
    assert r_sample.status_code == 201
    cid = r_sample.json()["id"]
    try:
        r_an = client.post(f"/api/conversions/{cid}/analyze")
        assert r_an.status_code == 200
        params = r_an.json()["parameters"]
        r_rec = client.post(f"/api/conversions/{cid}/reconstruct", json={"parameters": params})
        assert r_rec.status_code == 200
        assert r_rec.json()["is_solid_valid"] is True

        # 2. Unauthenticated export must fail with 401
        assert client.post(f"/api/exports/{cid}", json={"format": "step"}).status_code == 401

        # 3. Signup grants exactly 3 free credits
        r_su = client.post("/api/auth/signup", json={"email": email, "password": "secretPassword1!", "full_name": "Beta Engineer"})
        assert r_su.status_code == 201, r_su.text
        tok = r_su.json()["access_token"]
        assert r_su.json()["user"]["credits"] == 3
        hdrs = {"Authorization": f"Bearer {tok}"}

        # Verify login works too
        r_li = client.post("/api/auth/login", json={"email": email, "password": "secretPassword1!"})
        assert r_li.status_code == 200
        assert r_li.json()["user"]["credits"] == 3

        # 4. Failed SLDPRT export (when SW absent) or unverified solid must NOT deduct a credit!
        from app.config import _check_solidworks
        if not _check_solidworks()["available"]:
            r_sw = client.post(f"/api/exports/{cid}", json={"format": "sldprt", "override": True}, headers=hdrs)
            assert r_sw.status_code == 422
            assert client.get("/api/auth/me", headers=hdrs).json()["credits"] == 3

        # 5. Deduct 3 -> 2 -> 1 -> 0 across STEP, IGES, STL (with explicit override for PARTIALLY VERIFIED)
        assert client.post(f"/api/exports/{cid}", json={"format": "step"}, headers=hdrs).status_code == 409
        last_exp = None
        for expected_rem, fmt in ((2, "step"), (1, "iges"), (0, "stl")):
            r_e = client.post(f"/api/exports/{cid}", json={"format": fmt, "override": True, "override_reason": "beta test"}, headers=hdrs)
            assert r_e.status_code == 201, r_e.text
            assert r_e.json()["credits_remaining"] == expected_rem
            last_exp = r_e.json()

        # Download requires auth and enforces ownership
        assert client.get(last_exp["download_url"]).status_code == 401
        assert client.get(last_exp["download_url"], headers=hdrs).status_code == 200

        r_other = client.post("/api/auth/signup", json={"email": other_email, "password": "secretPassword1!", "full_name": "Other"})
        assert r_other.status_code == 201
        other_hdrs = {"Authorization": f"Bearer {r_other.json()['access_token']}"}
        assert client.get(last_exp["download_url"], headers=other_hdrs).status_code == 403

        # 6. 4th export with 0 credits (even with override=True) must return 402 Payment Required
        r_402 = client.post(f"/api/exports/{cid}", json={"format": "step", "override": True}, headers=hdrs)
        assert r_402.status_code == 402

        # 7. Adding starter_10 credit pack restores exports immediately
        r_top = client.post("/api/auth/credits/add", json={"pack_id": "starter_10"}, headers=hdrs)
        assert r_top.status_code == 200
        assert r_top.json()["credits"] == 10

        r_ok = client.post(f"/api/exports/{cid}", json={"format": "step", "override": True}, headers=hdrs)
        assert r_ok.status_code == 201
        assert r_ok.json()["credits_remaining"] == 9
    finally:
        client.delete(f"/api/conversions/{cid}")
