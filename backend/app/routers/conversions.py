"""Conversions router: upload, preview, analyze, verify, reconstruct, parametric edit, report."""
from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import PREVIEW_DIR, UPLOAD_DIR, settings
from app.database import get_db
from app.models import Conversion, Project
from app.schemas import (
    ConversionDetail,
    ConversionSummary,
    EstimateMissingRequest,
    ExportRecordResponse,
    ParametricModelSpec,
    ReconstructRequest,
    VerifyDimensionsRequest,
)
from app.models import AppSetting
from app.services.ai_interpreter import (
    evaluate_missing_and_estimate,
    interpret_drawing_with_gemini,
)
from app.services.profile_extractor import extract_front_view_profile
from app.services.cad_engine import generate_cad_result
from app.services.file_processor import FileProcessingError, prepare_drawing, validate_extension
from app.services.multiview_engine import analyze_multiview
from app.services.ocr_engine import extract_dimensions_from_texts, run_ocr_on_image
from app.services.sample_generator import create_mounting_plate_dxf
from app.services.validation_engine import generate_validation_report
from app.services.vision_engine import analyze_raster_drawing

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/conversions", tags=["Conversions"])


def _to_summary(c: Conversion) -> ConversionSummary:
    return ConversionSummary(
        id=c.id,
        project_id=c.project_id,
        original_filename=c.original_filename,
        file_extension=c.file_extension,
        file_size_bytes=c.file_size_bytes,
        status=c.status,
        units=c.units,
        projection=c.projection,
        confidence_score=c.confidence_score,
        is_solid_valid=bool(c.is_solid_valid),
        has_preview=bool(c.preview_filename),
        error_message=c.error_message,
        created_at=c.created_at,
        updated_at=c.updated_at,
    )


def _to_detail(c: Conversion) -> ConversionDetail:
    exports = [
        ExportRecordResponse(
            id=e.id,
            conversion_id=e.conversion_id,
            format=e.format,
            filename=e.filename,
            file_size_bytes=e.file_size_bytes,
            is_native=bool(e.is_native),
            validated=bool(e.validated),
            created_at=e.created_at,
            download_url=f"/api/exports/{e.id}/download",
        )
        for e in c.exports
    ]
    return ConversionDetail(
        id=c.id,
        project_id=c.project_id,
        original_filename=c.original_filename,
        file_extension=c.file_extension,
        file_size_bytes=c.file_size_bytes,
        status=c.status,
        units=c.units,
        projection=c.projection,
        confidence_score=c.confidence_score,
        is_solid_valid=bool(c.is_solid_valid),
        has_preview=bool(c.preview_filename),
        preview_url=f"/api/conversions/{c.id}/preview" if c.preview_filename else None,
        error_message=c.error_message,
        created_at=c.created_at,
        updated_at=c.updated_at,
        analysis=json.loads(c.analysis_json) if c.analysis_json else None,
        dimensions=json.loads(c.dimensions_json) if c.dimensions_json else [],
        parameters=json.loads(c.parameters_json) if c.parameters_json else None,
        cad_result=json.loads(c.cad_result_json) if c.cad_result_json else None,
        report=json.loads(c.report_json) if c.report_json else None,
        exports=exports,
    )


def _get_or_404(conversion_id: str, db: Session) -> Conversion:
    c = db.query(Conversion).filter(Conversion.id == conversion_id).first()
    if not c:
        raise HTTPException(status_code=404, detail="Conversion not found.")
    return c


@router.get("", response_model=list[ConversionSummary])
def list_conversions(project_id: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(Conversion)
    if project_id:
        q = q.filter(Conversion.project_id == project_id)
    rows = q.order_by(Conversion.created_at.desc()).all()
    return [_to_summary(c) for c in rows]


@router.post("/upload", response_model=ConversionDetail, status_code=201)
async def upload_drawing(
    file: UploadFile = File(...),
    project_id: Optional[str] = Form(None),
    units: str = Form("mm"),
    projection: str = Form("third_angle"),
    db: Session = Depends(get_db),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    try:
        ext = validate_extension(file.filename)
    except FileProcessingError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_bytes // (1024 * 1024)} MB.",
        )

    if project_id:
        exists = db.query(Project).filter(Project.id == project_id).first()
        if not exists:
            project_id = None

    conv_id = str(uuid.uuid4())
    safe_stored = f"{conv_id}{ext}"
    stored_path = UPLOAD_DIR / safe_stored
    stored_path.write_bytes(raw_bytes)

    conv = Conversion(
        id=conv_id,
        project_id=project_id,
        original_filename=Path(file.filename).name[:250],
        stored_filename=safe_stored,
        file_extension=ext,
        file_size_bytes=len(raw_bytes),
        mime_type=file.content_type or "application/octet-stream",
        units=units if units in ("mm", "in") else "mm",
        projection=projection if projection in ("first_angle", "third_angle") else "third_angle",
        status="uploaded",
    )
    db.add(conv)
    db.commit()
    db.refresh(conv)

    # Immediately prepare preview & validate format
    try:
        prep = prepare_drawing(stored_path, ext, conv_id)
        conv.preview_filename = prep.get("preview_filename")
        conv.drawing_width_px = prep.get("preview_width_px")
        conv.drawing_height_px = prep.get("preview_height_px")
        db.commit()
        db.refresh(conv)
    except FileProcessingError as exc:
        conv.status = "failed"
        conv.error_message = str(exc)
        db.commit()
        db.refresh(conv)
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("Error preparing uploaded drawing")
        conv.status = "failed"
        conv.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=500, detail=f"Failed to process drawing: {exc}")

    return _to_detail(conv)


@router.post("/sample", response_model=ConversionDetail, status_code=201)
def create_sample_conversion(
    project_id: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """Generate a real dimensioned DXF mounting plate drawing for instant end-to-end testing."""
    conv_id = str(uuid.uuid4())
    stored_filename = f"{conv_id}.dxf"
    stored_path = UPLOAD_DIR / stored_filename
    create_mounting_plate_dxf(stored_path)

    conv = Conversion(
        id=conv_id,
        project_id=project_id,
        original_filename="mounting_plate_120x80x12.dxf",
        stored_filename=stored_filename,
        file_extension=".dxf",
        file_size_bytes=stored_path.stat().st_size,
        mime_type="application/dxf",
        units="mm",
        projection="third_angle",
        status="uploaded",
    )
    db.add(conv)
    db.commit()
    prep = prepare_drawing(stored_path, ".dxf", conv_id)
    conv.preview_filename = prep.get("preview_filename")
    conv.drawing_width_px = prep.get("preview_width_px")
    conv.drawing_height_px = prep.get("preview_height_px")
    db.commit()
    db.refresh(conv)
    return _to_detail(conv)


@router.get("/{conversion_id}", response_model=ConversionDetail)
def get_conversion(conversion_id: str, db: Session = Depends(get_db)):
    return _to_detail(_get_or_404(conversion_id, db))


@router.get("/{conversion_id}/preview")
def get_preview_image(conversion_id: str, db: Session = Depends(get_db)):
    c = _get_or_404(conversion_id, db)
    if not c.preview_filename:
        raise HTTPException(status_code=404, detail="No preview available.")
    preview_path = PREVIEW_DIR / c.preview_filename
    if not preview_path.exists():
        raise HTTPException(status_code=404, detail="Preview image missing from storage.")
    return FileResponse(str(preview_path), media_type="image/png")


@router.post("/{conversion_id}/analyze", response_model=ConversionDetail)
def analyze_conversion(conversion_id: str, db: Session = Depends(get_db)):
    """Run vision / vector parsing, OCR, dimension extraction, and multi-view analysis."""
    c = _get_or_404(conversion_id, db)
    stored_path = UPLOAD_DIR / c.stored_filename
    if not stored_path.exists():
        raise HTTPException(status_code=404, detail="Original drawing file not found.")

    c.status = "analyzing"
    c.error_message = None
    db.commit()

    try:
        prep = prepare_drawing(stored_path, c.file_extension, c.id)
        source_type = prep.get("source_type", "raster")
        preview_path = PREVIEW_DIR / prep["preview_filename"]

        if source_type in ("vector_dxf", "vector_svg"):
            geometry = prep
            texts = prep.get("texts", [])
            dims = extract_dimensions_from_texts(texts, default_unit=c.units, source="explicit_vector")
            # Also include native DXF DIMENSION entities
            for d in prep.get("dxf_dimensions", []):
                if d.get("measurement") is not None:
                    dims.append({
                        "id": uuid.uuid4().hex[:8],
                        "label": d.get("text") or "DXF Dimension",
                        "kind": "unknown",
                        "value": float(d["measurement"]),
                        "unit": prep.get("detected_unit", c.units),
                        "raw_text": d.get("text") or str(d["measurement"]),
                        "source": "explicit_vector",
                        "confidence": 0.98,
                        "tolerance": None,
                        "verified": False,
                        "notes": "Extracted from native DXF DIMENSION entity.",
                    })
        else:
            geometry = analyze_raster_drawing(preview_path)
            geometry["source_type"] = source_type
            texts = list(prep.get("texts", []))
            ocr_texts = run_ocr_on_image(preview_path)
            all_texts = texts + ocr_texts
            geometry["texts"] = all_texts
            src = "explicit_vector" if texts else "explicit_ocr"
            dims = extract_dimensions_from_texts(all_texts, default_unit=c.units, source=src)

        mv = analyze_multiview(
            geometry=geometry,
            extracted_dims=dims,
            projection=c.projection,
            default_unit=c.units,
        )

        # Keep analysis payload compact (cap raw line segments stored in DB)
        analysis_payload = {
            "source_type": source_type,
            "layers": geometry.get("layers", []),
            "bbox": geometry.get("bbox"),
            "counts": geometry.get("counts", {}),
            "circle_count": len(geometry.get("circles", [])),
            "circles_preview": geometry.get("circles", [])[:24],
            "text_count": len(geometry.get("texts", [])),
            "raw_texts": [t.get("text", "") for t in geometry.get("texts", [])[:40]],
            "multiview": {
                "projection": mv["projection"],
                "projection_label": mv["projection_label"],
                "detected_views": mv["detected_views"],
                "view_count": mv["view_count"],
                "warnings": mv["warnings"],
                "inconsistencies": mv["inconsistencies"],
                "missing_info": mv["missing_info"],
            },
        }

        suggested_params = dict(mv["suggested_parameters"])

        # For raster drawings, also trace the REAL front-view silhouette & inner holes so custom_profile
        # extrudes the actual shape instead of ever dumping a random flat rectangle!
        if source_type == "raster":
            front_v = next((v for v in mv["detected_views"] if v.get("view_type") == "front"), None)
            front_bounds = front_v.get("bounds") if front_v else geometry.get("bbox")
            prof = extract_front_view_profile(
                preview_path,
                front_bounds,
                target_width_mm=float(suggested_params.get("length", 100.0)),
            )
            if prof:
                suggested_params["profile_polygon"] = prof["outer_polygon"]
                suggested_params["profile_holes"] = prof["hole_polygons"]
                analysis_payload["extracted_profile"] = {
                    "vertex_count": len(prof["outer_polygon"]),
                    "hole_count": prof["hole_count"],
                    "aspect_h_over_w": prof["aspect_h_over_w"],
                }

        # Automatically compute missing-dimension audit + aspect-ratio suggestions right on analyze!
        missing_report = evaluate_missing_and_estimate(
            parameters=suggested_params,
            analysis=analysis_payload,
            dims=dims,
            anchor_mm=float(suggested_params.get("length", 100.0)),
            anchor_axis="front_w",
            apply_aspect_ratio=False,
        )
        analysis_payload["missing_dimension_report"] = {
            "part_type": missing_report["part_type"],
            "anchor_mm": missing_report["anchor_mm"],
            "anchor_axis": missing_report["anchor_axis"],
            "mm_per_px": missing_report["mm_per_px"],
            "missing_count": missing_report["missing_count"],
            "resolution": missing_report["resolution"],
        }

        c.preview_filename = prep.get("preview_filename")
        c.analysis_json = json.dumps(analysis_payload)
        c.dimensions_json = json.dumps(dims)
        c.parameters_json = json.dumps(suggested_params)
        c.confidence_score = mv["confidence_score"]
        c.status = "awaiting_verification"
        db.commit()
        db.refresh(c)
        return _to_detail(c)

    except Exception as exc:
        logger.exception("Analysis failed for %s", conversion_id)
        c.status = "failed"
        c.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=500, detail=f"Drawing analysis failed: {exc}")


@router.put("/{conversion_id}/dimensions", response_model=ConversionDetail)
def verify_dimensions(
    conversion_id: str,
    payload: VerifyDimensionsRequest,
    db: Session = Depends(get_db),
):
    c = _get_or_404(conversion_id, db)
    c.dimensions_json = json.dumps([d.model_dump() for d in payload.dimensions])
    if payload.units:
        c.units = payload.units
    if payload.projection:
        c.projection = payload.projection
    if payload.parameters:
        c.parameters_json = json.dumps(payload.parameters.model_dump())
    db.commit()
    db.refresh(c)
    return _to_detail(c)


@router.post("/{conversion_id}/estimate-missing")
def estimate_missing_dimensions(
    conversion_id: str,
    payload: EstimateMissingRequest,
    db: Session = Depends(get_db),
):
    """Audit required parameters, estimate missing dimensions via aspect ratio, or call Gemini Vision AI."""
    import os

    c = _get_or_404(conversion_id, db)
    analysis_data = json.loads(c.analysis_json) if c.analysis_json else {}
    dims_data = json.loads(c.dimensions_json) if c.dimensions_json else []
    params_dict = payload.parameters.model_dump()

    ai_vision_used = False
    ai_reasoning = None

    if payload.use_ai_vision:
        key_row = db.query(AppSetting).filter(AppSetting.key == "gemini_api_key").first()
        api_key = (key_row.value if key_row and key_row.value else None) or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(
                status_code=400,
                detail="Gemini Vision API key not configured. Add it in Settings or use Aspect-Ratio Estimation (offline).",
            )
        preview_path = PREVIEW_DIR / (c.preview_filename or "")
        if not preview_path.is_file():
            raise HTTPException(status_code=404, detail="Drawing preview image not found.")
        try:
            ai_out = interpret_drawing_with_gemini(preview_path, api_key, dims_data)
            ai_vision_used = True
            ai_reasoning = ai_out.get("reasoning")
            if ai_out.get("part_type"):
                params_dict["part_type"] = ai_out["part_type"]
            if ai_out.get("part_name"):
                params_dict["part_name"] = ai_out["part_name"]
            for k, v in (ai_out.get("parameters") or {}).items():
                if k in params_dict and v is not None:
                    params_dict[k] = v
            if ai_out.get("dimensions"):
                new_dims = []
                for idx, d in enumerate(ai_out["dimensions"]):
                    new_dims.append({
                        "id": f"ai_{idx}_{uuid.uuid4().hex[:4]}",
                        "label": d.get("label", "AI Dimension"),
                        "kind": d.get("kind", "unknown"),
                        "value": float(d.get("value", 0)),
                        "unit": d.get("unit", c.units),
                        "raw_text": str(d.get("value", "")),
                        "source": "geometry_measured" if d.get("source") == "aspect_ratio" else "explicit_ocr",
                        "confidence": float(d.get("confidence", 0.78)),
                        "tolerance": None,
                        "verified": False,
                        "notes": d.get("notes") or "Gemini Vision AI",
                    })
                dims_data = new_dims
                c.dimensions_json = json.dumps(dims_data)
        except Exception as exc:
            logger.exception("Gemini Vision AI failed")
            raise HTTPException(status_code=502, detail=f"Gemini Vision AI failed: {exc}")

    est = evaluate_missing_and_estimate(
        parameters=params_dict,
        analysis=analysis_data,
        dims=dims_data,
        anchor_mm=payload.anchor_mm,
        anchor_axis=payload.anchor_axis,
        apply_aspect_ratio=payload.apply_aspect_ratio,
    )
    est["ai_vision_used"] = ai_vision_used
    est["ai_reasoning"] = ai_reasoning

    # Persist updated parameters when user applied estimation or AI vision
    if payload.apply_aspect_ratio or ai_vision_used:
        c.parameters_json = json.dumps(est["updated_parameters"])
        db.commit()

    return est


@router.post("/{conversion_id}/reconstruct", response_model=ConversionDetail)
def reconstruct_3d_model(
    conversion_id: str,
    payload: ReconstructRequest,
    db: Session = Depends(get_db),
):
    """Build genuine OpenCASCADE B-Rep solid, validate geometry, tessellate for 3D viewer, generate report."""
    c = _get_or_404(conversion_id, db)
    c.status = "reconstructing"
    c.error_message = None
    db.commit()

    try:
        spec: ParametricModelSpec = payload.parameters
        if payload.dimensions is not None:
            c.dimensions_json = json.dumps([d.model_dump() for d in payload.dimensions])

        _, cad_result = generate_cad_result(spec)
        is_valid = bool(cad_result["properties"]["is_valid_solid"])

        analysis_data = json.loads(c.analysis_json) if c.analysis_json else {}
        mv_data = analysis_data.get("multiview", {})
        dims_data = json.loads(c.dimensions_json) if c.dimensions_json else []
        report = generate_validation_report(
            filename=c.original_filename,
            analysis={
                "confidence_score": c.confidence_score or 0.75,
                "view_count": mv_data.get("view_count", 1),
                "missing_info": mv_data.get("missing_info", []),
                "warnings": mv_data.get("warnings", []),
                "inconsistencies": mv_data.get("inconsistencies", []),
            },
            dimensions=dims_data,
            parameters=spec.model_dump(),
            cad_result=cad_result,
        )

        c.parameters_json = json.dumps(spec.model_dump())
        c.cad_result_json = json.dumps(cad_result)
        c.report_json = json.dumps(report)
        c.is_solid_valid = is_valid
        c.confidence_score = report["confidence_score"]
        c.status = "completed" if is_valid else "failed"
        if not is_valid:
            c.error_message = "OpenCASCADE reported an invalid solid body."

        db.commit()
        db.refresh(c)
        return _to_detail(c)

    except Exception as exc:
        logger.exception("CAD reconstruction failed for %s", conversion_id)
        c.status = "failed"
        c.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=500, detail=f"CAD reconstruction failed: {exc}")


@router.delete("/{conversion_id}")
def delete_conversion(conversion_id: str, db: Session = Depends(get_db)):
    c = _get_or_404(conversion_id, db)
    # Clean up stored files safely
    for p in (UPLOAD_DIR / c.stored_filename, PREVIEW_DIR / (c.preview_filename or "")):
        if p.is_file():
            try:
                p.unlink()
            except Exception:
                pass
    db.delete(c)
    db.commit()
    return {"deleted": True, "id": conversion_id}
