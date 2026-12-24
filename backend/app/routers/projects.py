"""Projects CRUD router."""
from __future__ import annotations

import json
import zipfile

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import EXPORT_DIR
from app.database import get_db
from app.models import Project
from app.schemas import ParametricModelSpec, ProjectCreate, ProjectUpdate, ProjectResponse
from app.services.export_engine import perform_export

router = APIRouter(prefix="/api/projects", tags=["Projects"])


@router.get("", response_model=list[ProjectResponse])
def list_projects(db: Session = Depends(get_db)):
    projects = db.query(Project).order_by(Project.updated_at.desc()).all()
    return [
        ProjectResponse(
            id=p.id,
            name=p.name,
            description=p.description or "",
            units=p.units,
            projection=p.projection,
            conversion_count=len(p.conversions),
            created_at=p.created_at,
            updated_at=p.updated_at,
        )
        for p in projects
    ]


@router.post("", response_model=ProjectResponse, status_code=201)
def create_project(payload: ProjectCreate, db: Session = Depends(get_db)):
    project = Project(
        name=payload.name.strip(),
        description=payload.description.strip(),
        units=payload.units,
        projection=payload.projection,
    )
    db.add(project)
    db.commit()
    db.refresh(project)
    return ProjectResponse(
        id=project.id,
        name=project.name,
        description=project.description or "",
        units=project.units,
        projection=project.projection,
        conversion_count=0,
        created_at=project.created_at,
        updated_at=project.updated_at,
    )


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(project_id: str, db: Session = Depends(get_db)):
    p = db.query(Project).filter(Project.id == project_id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Project not found.")
    return ProjectResponse(
        id=p.id,
        name=p.name,
        description=p.description or "",
        units=p.units,
        projection=p.projection,
        conversion_count=len(p.conversions),
        created_at=p.created_at,
        updated_at=p.updated_at,
    )


@router.patch("/{project_id}", response_model=ProjectResponse)
def update_project(project_id: str, payload: ProjectUpdate, db: Session = Depends(get_db)):
    p = db.query(Project).filter(Project.id == project_id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Project not found.")
    if payload.name is not None:
        p.name = payload.name.strip()
    if payload.description is not None:
        p.description = payload.description.strip()
    if payload.units is not None:
        p.units = payload.units
    if payload.projection is not None:
        p.projection = payload.projection
    db.commit()
    db.refresh(p)
    return ProjectResponse(
        id=p.id,
        name=p.name,
        description=p.description or "",
        units=p.units,
        projection=p.projection,
        conversion_count=len(p.conversions),
        created_at=p.created_at,
        updated_at=p.updated_at,
    )


@router.get("/{project_id}/export-zip")
def export_project_step_zip(project_id: str, db: Session = Depends(get_db)):
    """Export all valid reconstructed solids in a project as a single SolidWorks-ready STEP .zip pack."""
    p = db.query(Project).filter(Project.id == project_id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Project not found.")

    valid_convs = [c for c in p.conversions if c.is_solid_valid and c.parameters_json]
    if not valid_convs:
        raise HTTPException(
            status_code=400,
            detail="No valid reconstructed 3D solids found in this project yet.",
        )

    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in p.name)[:50] or "dimen3d_pack"
    zip_path = EXPORT_DIR / f"{safe_name}_{p.id[:8]}_STEP_pack.zip"
    added = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for conv in valid_convs:
            try:
                spec = ParametricModelSpec(**json.loads(conv.parameters_json))
                info = perform_export(conv.id, spec, "step")
                zf.write(info["path"], arcname=info["filename"])
                added += 1
            except Exception:
                continue

    if added == 0:
        raise HTTPException(status_code=500, detail="Failed to export any STEP files for this project.")

    return FileResponse(
        path=str(zip_path),
        filename=zip_path.name,
        media_type="application/zip",
    )


@router.delete("/{project_id}")
def delete_project(project_id: str, db: Session = Depends(get_db)):
    p = db.query(Project).filter(Project.id == project_id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Project not found.")
    db.delete(p)
    db.commit()
    return {"deleted": True, "id": project_id}
