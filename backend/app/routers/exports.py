"""CAD exports router (STEP, IGES, STL, and optional native SolidWorks SLDPRT)."""
from __future__ import annotations

import json
import uuid

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import EXPORT_DIR
from app.database import get_db
from app.models import Conversion, ExportRecord
from app.schemas import ExportRecordResponse, ExportRequest, ParametricModelSpec
from app.services.export_engine import ExportError, perform_export

router = APIRouter(prefix="/api/exports", tags=["Exports"])


@router.post("/{conversion_id}", response_model=ExportRecordResponse, status_code=201)
def export_conversion(
    conversion_id: str,
    payload: ExportRequest,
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

    spec = ParametricModelSpec(**json.loads(conv.parameters_json))
    try:
        info = perform_export(conv.id, spec, payload.format)
    except ExportError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"CAD export failed: {exc}")

    rec = ExportRecord(
        id=str(uuid.uuid4()),
        conversion_id=conv.id,
        format=info["format"],
        filename=info["filename"],
        file_size_bytes=info["file_size_bytes"],
        is_native=info["is_native"],
        validated=info["validated"],
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)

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
    )


@router.get("/{export_id}/download")
def download_export(export_id: str, db: Session = Depends(get_db)):
    rec = db.query(ExportRecord).filter(ExportRecord.id == export_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Export record not found.")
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
    return [
        ExportRecordResponse(
            id=r.id,
            conversion_id=r.conversion_id,
            format=r.format,
            filename=r.filename,
            file_size_bytes=r.file_size_bytes,
            is_native=bool(r.is_native),
            validated=bool(r.validated),
            created_at=r.created_at,
            download_url=f"/api/exports/{r.id}/download",
        )
        for r in rows
    ]
