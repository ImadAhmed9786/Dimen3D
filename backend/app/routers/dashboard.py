"""Dashboard analytics & overview router."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.database import get_db
from app.models import Project, Conversion, ExportRecord

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("")
def get_dashboard(db: Session = Depends(get_db)):
    total_projects = db.query(func.count(Project.id)).scalar() or 0
    total_conversions = db.query(func.count(Conversion.id)).scalar() or 0
    completed_conversions = db.query(func.count(Conversion.id)).filter(Conversion.status == "completed").scalar() or 0
    valid_solids = db.query(func.count(Conversion.id)).filter(Conversion.is_solid_valid.is_(True)).scalar() or 0
    total_exports = db.query(func.count(ExportRecord.id)).scalar() or 0
    avg_conf = db.query(func.avg(Conversion.confidence_score)).filter(Conversion.confidence_score.isnot(None)).scalar()

    recent_projects = (
        db.query(Project).order_by(Project.updated_at.desc()).limit(5).all()
    )
    recent_conversions = (
        db.query(Conversion).order_by(Conversion.created_at.desc()).limit(8).all()
    )
    recent_exports = (
        db.query(ExportRecord).order_by(ExportRecord.created_at.desc()).limit(8).all()
    )

    return {
        "stats": {
            "total_projects": total_projects,
            "total_conversions": total_conversions,
            "completed_conversions": completed_conversions,
            "valid_solids": valid_solids,
            "total_exports": total_exports,
            "average_confidence": round(float(avg_conf), 2) if avg_conf is not None else None,
        },
        "recent_projects": [
            {
                "id": p.id,
                "name": p.name,
                "description": p.description,
                "units": p.units,
                "projection": p.projection,
                "updated_at": p.updated_at.isoformat(),
                "conversion_count": len(p.conversions),
            }
            for p in recent_projects
        ],
        "recent_conversions": [
            {
                "id": c.id,
                "project_id": c.project_id,
                "original_filename": c.original_filename,
                "file_extension": c.file_extension,
                "status": c.status,
                "confidence_score": c.confidence_score,
                "is_solid_valid": c.is_solid_valid,
                "has_preview": bool(c.preview_filename),
                "preview_url": f"/api/conversions/{c.id}/preview" if c.preview_filename else None,
                "created_at": c.created_at.isoformat(),
            }
            for c in recent_conversions
        ],
        "recent_exports": [
            {
                "id": e.id,
                "conversion_id": e.conversion_id,
                "format": e.format,
                "filename": e.filename,
                "file_size_bytes": e.file_size_bytes,
                "is_native": e.is_native,
                "validated": e.validated,
                "created_at": e.created_at.isoformat(),
                "download_url": f"/api/exports/{e.id}/download",
            }
            for e in recent_exports
        ],
    }
