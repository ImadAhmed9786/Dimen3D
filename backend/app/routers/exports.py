"""Verdict-gated & credit-gated CAD exports router (STEP, IGES, STL, DXF, optional SLDPRT).

Strict Issue 3 acceptance gates:
  - FAILED / invalid / unverified conversions -> HTTP 409 Conflict (export blocked).
  - NEEDS CLARIFICATION conversions           -> HTTP 409 Conflict (export blocked until resolved).
  - PARTIALLY VERIFIED conversions            -> HTTP 409 Conflict unless override=true,
                                                 logged with UTC timestamp & unverified item list.
  - VERIFIED conversions                      -> exports exact cached verified OpenCASCADE B-Rep.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import EXPORT_DIR
from app.database import get_db
from app.models import Conversion, CreditBalance, CreditTransaction, ExportRecord, User
from app.schemas import ExportRecordResponse, ExportRequest, ParametricModelSpec
from app.services.auth import get_current_user
from app.services.export_engine import ExportError, load_verified_brep, perform_export

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/exports", tags=["Exports"])


def _collect_unverified_items(report: dict) -> list[str]:
    items: list[str] = []
    for m in report.get("missing_information") or []:
        items.append(f"MISSING: {m}")
    for d in report.get("discrepancies") or []:
        items.append(f"DISCREPANCY: {d}")
    for chk in (report.get("checks") or {}).get("CHECK_E_DIMENSIONS", {}).get("checks", []):
        if chk.get("status") not in ("PASS", "pass"):
            items.append(f"DIM_{chk.get('status', 'UNCHECKED')}: {chk.get('parameter')}")
    for e in report.get("error_taxonomy") or []:
        if e.get("message"):
            items.append(f"{e.get('category')}: {e['message']}")
    if not items:
        items.append("Verification report did not reach full VERIFIED gate (projection/critic sign-off incomplete).")
    return items[:25]


def _build_traceability(report: dict) -> list[dict]:
    rows: list[dict] = []
    for chk in (report.get("checks") or {}).get("CHECK_E_DIMENSIONS", {}).get("checks", []):
        rows.append({
            "parameter": chk.get("parameter"),
            "feature_id": chk.get("feature_id"),
            "kind": chk.get("kind"),
            "extracted_mm": chk.get("expected_mm"),
            "modeled_mm": chk.get("actual_mm"),
            "delta_mm": chk.get("delta_mm"),
            "status": chk.get("status"),
            "source": chk.get("source"),
        })
    for uc in report.get("unconsumed_callouts") or []:
        rows.append({
            "parameter": uc.get("raw_text") or uc.get("label") or "unconsumed",
            "feature_id": None,
            "kind": uc.get("kind") or "unknown",
            "extracted_mm": uc.get("value_mm"),
            "modeled_mm": None,
            "delta_mm": None,
            "status": "UNCONSUMED",
            "source": "drawing_callout",
        })
    return rows


def _to_export_response(rec: ExportRecord, credits_remaining: int | None = None) -> ExportRecordResponse:
    unv = json.loads(rec.override_unverified_json) if rec.override_unverified_json else []
    trc = json.loads(rec.traceability_json) if rec.traceability_json else []
    return ExportRecordResponse(
        id=rec.id,
        conversion_id=rec.conversion_id,
        format=rec.format,
        filename=rec.filename,
        file_size_bytes=rec.file_size_bytes,
        is_native=bool(rec.is_native),
        validated=bool(rec.validated),
        created_at=rec.created_at,
        download_url=f"/api/exports/{rec.id}/download",
        credits_remaining=credits_remaining,
        verification_status=rec.verification_status,
        override_used=bool(rec.override_used),
        override_at=rec.override_at,
        override_unverified_items=unv,
        traceability=trc,
    )


@router.post("/{conversion_id}", response_model=ExportRecordResponse, status_code=201)
def export_conversion(
    conversion_id: str,
    payload: ExportRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conv = db.query(Conversion).filter(Conversion.id == conversion_id).first()
    if not conv:
        raise HTTPException(status_code=404, detail="Conversion not found.")
    if not conv.parameters_json:
        raise HTTPException(
            status_code=400,
            detail="No parametric CAD model exists yet. Reconstruct the 3D model before exporting.",
        )

    # STRICT VERDICT GATE (Issue 3): never export FAILED or NEEDS CLARIFICATION solids!
    if not conv.report_json:
        raise HTTPException(
            status_code=409,
            detail="Export blocked: conversion has no verification report. Run reconstruction & verification first.",
        )
    report = json.loads(conv.report_json)
    v_status = str(report.get("verification_status") or "FAILED").upper()

    if v_status == "FAILED" or conv.status == "failed" or not conv.is_solid_valid:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "EXPORT_BLOCKED_FAILED",
                "verification_status": "FAILED",
                "message": "Export blocked: reconstruction verdict is FAILED. Fix the flagged geometric errors and re-verify before exporting.",
                "discrepancies": (report.get("discrepancies") or [])[:10],
            },
        )
    if v_status == "NEEDS CLARIFICATION":
        raise HTTPException(
            status_code=409,
            detail={
                "code": "EXPORT_BLOCKED_NEEDS_CLARIFICATION",
                "verification_status": "NEEDS CLARIFICATION",
                "message": "Export blocked: drawing has missing or ambiguous dimensions (NEEDS CLARIFICATION). Resolve all flagged items before exporting.",
                "missing_information": (report.get("missing_information") or [])[:10],
            },
        )

    # Phase 16: an unverified placeholder solid never exports, even
    # if a future verdict path mislabels it.
    if report.get("preview_is_placeholder"):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "EXPORT_BLOCKED_PLACEHOLDER",
                "verification_status": v_status,
                "message": "Export blocked: preview solid is an "
                           "UNVERIFIED PLACEHOLDER (classification "
                           "evidence too weak), not the part.",
                "missing_information": (report.get("missing_information") or [])[:10],
            },
        )

    unverified_items: list[str] = []
    override_used = False
    override_at = None
    if v_status == "PARTIALLY VERIFIED":
        unverified_items = _collect_unverified_items(report)
        if not payload.override:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "EXPORT_REQUIRES_OVERRIDE",
                    "verification_status": "PARTIALLY VERIFIED",
                    "message": "Export requires explicit override=true because this solid is PARTIALLY VERIFIED.",
                    "unverified_items": unverified_items,
                },
            )
        override_used = True
        override_at = datetime.now(timezone.utc)
        logger.warning(
            "PARTIALLY VERIFIED export override by user=%s conversion=%s format=%s reason=%r unverified=%d",
            user.id, conv.id, payload.format, payload.override_reason, len(unverified_items),
        )

    bal = db.query(CreditBalance).filter(CreditBalance.user_id == user.id).first()
    if not bal or int(bal.credits) < 1:
        raise HTTPException(
            status_code=402,
            detail="Insufficient export credits (0 remaining). Add credits or upgrade to download clean CAD files.",
        )

    spec = ParametricModelSpec(**json.loads(conv.parameters_json))
    verified_part = load_verified_brep(conv.id)
    # Build & validate the CAD file FIRST — never charge a credit for a failed export!
    try:
        info = perform_export(
            conv.id,
            spec,
            payload.format,
            verified_part=verified_part,
            require_cached_solid=True,
        )
    except ExportError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"CAD export failed: {exc}")

    # Atomically decrement 1 credit inside the same DB transaction
    updated_rows = (
        db.query(CreditBalance)
        .filter(CreditBalance.user_id == user.id, CreditBalance.credits >= 1)
        .update(
            {
                CreditBalance.credits: CreditBalance.credits - 1,
                CreditBalance.lifetime_used: CreditBalance.lifetime_used + 1,
            },
            synchronize_session=False,
        )
    )
    if updated_rows == 0:
        raise HTTPException(
            status_code=402,
            detail="Insufficient export credits (0 remaining). Add credits or upgrade to download clean CAD files.",
        )

    traceability = _build_traceability(report)
    rec = ExportRecord(
        id=str(uuid.uuid4()),
        conversion_id=conv.id,
        user_id=user.id,
        format=info["format"],
        filename=info["filename"],
        file_size_bytes=info["file_size_bytes"],
        is_native=info["is_native"],
        validated=info["validated"],
        verification_status=v_status,
        override_used=override_used,
        override_at=override_at,
        override_unverified_json=json.dumps(unverified_items) if unverified_items else None,
        traceability_json=json.dumps(traceability),
    )
    db.add(rec)
    db.add(
        CreditTransaction(
            id=str(uuid.uuid4()),
            user_id=user.id,
            delta=-1,
            reason=f"export_{info['format']}{'_override' if override_used else ''}",
            export_id=rec.id,
        )
    )
    db.commit()
    db.refresh(rec)
    db.expire_all()
    bal_after = db.query(CreditBalance).filter(CreditBalance.user_id == user.id).first()
    remaining = int(bal_after.credits) if bal_after else 0

    return _to_export_response(rec, credits_remaining=remaining)


@router.get("/{export_id}/download")
def download_export(
    export_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rec = db.query(ExportRecord).filter(ExportRecord.id == export_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Export record not found.")
    if rec.user_id and rec.user_id != user.id:
        raise HTTPException(status_code=403, detail="You do not have permission to download this export.")
    file_path = EXPORT_DIR / rec.filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Exported file no longer exists on disk.")
    media_map = {
        "step": "application/step",
        "iges": "model/iges",
        "stl": "model/stl",
        "dxf": "application/dxf",
        "sldprt": "application/octet-stream",
    }
    return FileResponse(
        path=str(file_path),
        filename=rec.filename,
        media_type=media_map.get(rec.format, "application/octet-stream"),
    )


@router.get("", response_model=list[ExportRecordResponse])
def list_exports(db: Session = Depends(get_db)):
    rows = db.query(ExportRecord).order_by(ExportRecord.created_at.desc()).limit(50).all()
    return [_to_export_response(r) for r in rows]
