"""System diagnostics & application settings router."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.config import ALLOWED_EXTENSIONS, detect_capabilities, settings
from app.database import get_db
from app.models import AppSetting
from app.schemas import SettingsUpdate

router = APIRouter(prefix="/api/system", tags=["System"])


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
    caps = detect_capabilities()
    caps["supported_input_formats"] = sorted(ALLOWED_EXTENSIONS)
    caps["max_upload_mb"] = settings.max_upload_bytes // (1024 * 1024)
    return caps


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
    """Verify the saved Gemini API key against the Gemini API without storing or exposing it."""
    import os
    import httpx

    rows = {r.key: r.value for r in db.query(AppSetting).all()}
    api_key = (rows.get("gemini_api_key") or "").strip() or (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return {"ok": False, "message": "No Gemini API key saved yet. Paste your key and click Save Preferences first."}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash?key={api_key}"
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(url)
        if resp.status_code == 200:
            return {"ok": True, "message": "Connected to Gemini API (gemini-2.5-flash ready)."}
        return {"ok": False, "message": f"Gemini API returned HTTP {resp.status_code}. Check that your key is valid and enabled."}
    except Exception as exc:
        return {"ok": False, "message": f"Could not reach Gemini API: {exc}"}
