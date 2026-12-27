"""System diagnostics & application settings router."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.config import ALLOWED_EXTENSIONS, detect_capabilities, settings
from app.database import get_db
from app.models import AppSetting
from app.schemas import SettingsUpdate

router = APIRouter(prefix="/api/system", tags=["System"])
health_router = APIRouter(prefix="/api/health", tags=["Health"])


def _build_capabilities_payload() -> dict:
    caps = detect_capabilities()
    caps["supported_input_formats"] = sorted(ALLOWED_EXTENSIONS)
    caps["max_upload_mb"] = settings.max_upload_bytes // (1024 * 1024)
    ocr_active = bool(caps.get("ocr", {}).get("tesseract_available"))
    dwg_active = bool(caps.get("dwg_converter", {}).get("available"))
    brep_active = bool(caps.get("cad_kernel", {}).get("available"))
    caps["summary"] = {
        "ocr": ocr_active,
        "dwg_conversion": dwg_active,
        "brep_export": brep_active,
        "overall_status": "healthy" if (brep_active and ocr_active) else ("degraded" if brep_active else "unhealthy"),
    }
    return caps


@router.get("/health")
def health_check():
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "tagline": settings.tagline,
    }


@router.get("/capabilities")
def get_capabilities():
    return _build_capabilities_payload()


@health_router.get("/capabilities")
def health_capabilities():
    """Production readiness probe reporting OCR, DWG conversion, and B-Rep kernel health."""
    return _build_capabilities_payload()


@router.get("/settings")
def get_settings(db: Session = Depends(get_db)):
    import os
    rows = {r.key: r.value for r in db.query(AppSetting).all()}
    has_key = bool(rows.get("gemini_api_key") or os.environ.get("GEMINI_API_KEY"))
    return {
        "default_units": rows.get("default_units", settings.default_units),
        "default_projection": rows.get("default_projection", settings.default_projection),
        "gemini_configured": has_key,
    }


@router.put("/settings")
def update_settings(payload: SettingsUpdate, db: Session = Depends(get_db)):
    updates = {}
    if payload.default_units:
        updates["default_units"] = payload.default_units
    if payload.default_projection:
        updates["default_projection"] = payload.default_projection
    if payload.gemini_api_key is not None:
        updates["gemini_api_key"] = payload.gemini_api_key.strip()
    for k, v in updates.items():
        existing = db.query(AppSetting).filter(AppSetting.key == k).first()
        if existing:
            existing.value = v
        else:
            db.add(AppSetting(key=k, value=v))
    db.commit()
    return get_settings(db)


@router.post("/test-gemini")
def test_gemini_connection(db: Session = Depends(get_db)):
    """Verify the saved Gemini API key with a real generateContent call (catches deprecated 404 models too)."""
    import os
    from app.services.gemini_client import call_gemini_generate

    rows = {r.key: r.value for r in db.query(AppSetting).all()}
    api_key = (rows.get("gemini_api_key") or "").strip() or (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return {"ok": False, "message": "No Gemini API key saved yet. Paste your key and click Save Preferences first."}

    try:
        _, working_model = call_gemini_generate(
            api_key=api_key,
            parts=[{"text": "Reply OK"}],
            temperature=0.0,
            timeout_sec=18.0,
        )
        return {"ok": True, "message": f"Connected to Gemini API ({working_model} ready)."}
    except Exception as exc:
        return {"ok": False, "message": f"Gemini test failed: {exc}"}
