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
    AnnotationUpdateRequest,
    CadOperation,
    ConversionDetail,
    ConversionSummary,
    EstimateMissingRequest,
    ExportRecordResponse,
    OperationMoveRequest,
    ParametricModelSpec,
    PdfBreakdownPageRequest,
    PdfBreakdownRequest,
    ReconstructRequest,
    RotateRequest,
    VerifyDimensionsRequest,
)
from app.models import AppSetting
from app.services.ai_cad_coder import CadScriptError, generate_and_verify_cad_script
from app.services.ai_interpreter import (
    evaluate_missing_and_estimate,
    interpret_drawing_with_gemini,
)
from app.services.profile_extractor import extract_front_view_profile
from app.services.cad_engine import generate_cad_result
from app.services.file_processor import (
    FileProcessingError,
    extract_pdf_page_to_file,
    inspect_pdf_pages,
    prepare_drawing,
    rotate_preview_image,
    validate_extension,
)
from app.services.multiview_engine import analyze_multiview
from app.services.ocr_engine import extract_dimensions_from_texts, run_ocr_on_image
from app.services.sample_generator import create_mounting_plate_dxf
from app.services.validation_engine import (
    generate_validation_report,
    reconstruct_and_revalidate_multiview,
)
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


def _get_history(c: Conversion) -> dict:
    if not c.history_json:
        return {"past": [], "future": []}
    try:
        obj = json.loads(c.history_json)
        return {"past": list(obj.get("past", [])), "future": list(obj.get("future", []))}
    except Exception:
        return {"past": [], "future": []}


def _push_undo(c: Conversion, label: str, prev_params: Optional[dict] = None) -> None:
    snap_params = prev_params if prev_params is not None else (json.loads(c.parameters_json) if c.parameters_json else None)
    if not snap_params:
        return
    hist = _get_history(c)
    hist["past"].append({"label": label, "parameters": snap_params})
    if len(hist["past"]) > 40:
        hist["past"] = hist["past"][-40:]
    hist["future"] = []
    c.history_json = json.dumps(hist)


def _build_detected_dimensions_list(
    params: Optional[dict],
    dims: list,
    analysis: Optional[dict],
) -> list[dict]:
    """Structured editable feature & dimension list (JSON) for the CAD workspace sidebar."""
    items: list[dict] = []
    if params:
        pt = str(params.get("part_type") or "")
        ext_fields = [
            ("length", "Base Length (X)", "extrusion", "mm"),
            ("width", "Base Width (Y)", "extrusion", "mm"),
            ("height", "Base Extrusion Height (Z)", "extrusion", "mm"),
        ]
        if pt in ("cylinder_flange", "revolved_shaft", "revolved_housing", "revolved_vessel", "flanged_boss_bracket"):
            ext_fields.extend([
                ("outer_diameter", "Outer Diameter (Ø)", "diameter", "mm"),
                ("inner_diameter", "Inner Bore Diameter (Ø)", "diameter", "mm"),
                ("boss_diameter", "Boss Diameter (Ø)", "diameter", "mm"),
                ("boss_height", "Boss Height", "extrusion", "mm"),
            ])
        if pt in ("l_bracket", "enclosure_shell", "revolved_vessel"):
            ext_fields.append(("wall_thickness", "Wall Thickness", "thickness", "mm"))
        if pt in ("stepped_block", "revolved_shaft"):
            ext_fields.extend([
                ("step_length", "Step Length", "extrusion", "mm"),
                ("step_height", "Step Height", "extrusion", "mm"),
            ])
        if pt == "revolved_housing":
            ext_fields.extend([
                ("overall_height", "Overall Height", "extrusion", "mm"),
                ("body_length", "Body Length", "extrusion", "mm"),
                ("foot_length", "Foot Length", "extrusion", "mm"),
                ("bore_front_d", "Front Opening Ø", "diameter", "mm"),
                ("bore_mid_d", "Mid Bore Ø", "diameter", "mm"),
                ("bore_rear_d", "Rear Bore Ø", "diameter", "mm"),
                ("cavity_len", "Main Cavity Depth", "pocket_depth", "mm"),
            ])
        if params.get("hole_pattern_type") and params.get("hole_pattern_type") != "none":
            ext_fields.append(("hole_pattern_diameter", "Pattern Hole Diameter (Ø)", "hole_diameter", "mm"))
            if params.get("hole_pattern_type") == "circular":
                ext_fields.append(("hole_pattern_pcd", "Bolt Circle PCD (Ø)", "hole_spacing", "mm"))
        ext_fields.extend([
            ("fillet_radius", "Fillet Radius (R)", "fillet_radius", "mm"),
            ("chamfer_size", "Chamfer Size (C)", "chamfer", "mm"),
        ])

        warnings_map = {}
        mdr = (analysis or {}).get("missing_dimension_report") or {}
        for entry in mdr.get("resolution", []):
            if entry.get("key"):
                warnings_map[entry["key"]] = entry

        for key, label, category, unit in ext_fields:
            if key not in params or params[key] is None:
                continue
            mdr_e = warnings_map.get(key)
            status = mdr_e["status"] if mdr_e else "explicit"
            conf = float(mdr_e["confidence"]) if mdr_e else (0.9 if dims else 0.55)
            items.append({
                "key": key,
                "scope": "param",
                "label": label,
                "category": category,
                "value": float(params[key]),
                "unit": unit,
                "source": "estimated" if status != "explicit" else "parsed",
                "confidence": round(conf, 2),
                "warning": (mdr_e.get("note") if mdr_e and status != "explicit" else None),
            })

        # Individual holes (diameter + depth)
        for idx, h in enumerate(params.get("holes") or []):
            items.append({
                "key": f"holes.{idx}.diameter",
                "scope": "hole_diameter",
                "index": idx,
                "label": f"{h.get('label') or f'Hole {idx + 1}'} Ø",
                "category": "hole_diameter",
                "value": float(h.get("diameter", 10.0)),
                "unit": "mm",
                "source": "parsed",
                "confidence": 0.85,
                "warning": None,
            })
            if h.get("depth") is not None:
                items.append({
                    "key": f"holes.{idx}.depth",
                    "scope": "hole_depth",
                    "index": idx,
                    "label": f"{h.get('label') or f'Hole {idx + 1}'} Depth",
                    "category": "pocket_depth",
                    "value": float(h.get("depth", 6.0)),
                    "unit": "mm",
                    "source": "parsed",
                    "confidence": 0.78,
                    "warning": None,
                })

        # Individual slots / pockets (depth)
        for idx, s in enumerate(params.get("slots") or []):
            if s.get("depth") is not None:
                items.append({
                    "key": f"slots.{idx}.depth",
                    "scope": "slot_depth",
                    "index": idx,
                    "label": f"{s.get('label') or f'Slot {idx + 1}'} Pocket Depth",
                    "category": "pocket_depth",
                    "value": float(s.get("depth", 6.0)),
                    "unit": "mm",
                    "source": "parsed",
                    "confidence": 0.78,
                    "warning": None,
                })
    return items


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
    hist = _get_history(c)
    analysis_obj = json.loads(c.analysis_json) if c.analysis_json else None
    dims_obj = json.loads(c.dimensions_json) if c.dimensions_json else []
    params_obj = json.loads(c.parameters_json) if c.parameters_json else None
    overlay_obj = (analysis_obj or {}).get("dimension_overlay")
    if overlay_obj is None and (dims_obj or params_obj):
        try:
            from app.services.dimension_propagation import build_dimension_overlay_payload
            overlay_obj = build_dimension_overlay_payload(
                dims=dims_obj,
                fdg=(analysis_obj or {}).get("feature_dim_graph"),
                prop_result=(analysis_obj or {}).get("propagation_result"),
                unrecognised=(analysis_obj or {}).get("unrecognised_annotations"),
                image_width_px=c.drawing_width_px,
                image_height_px=c.drawing_height_px,
            )
        except Exception:
            overlay_obj = None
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
        analysis=analysis_obj,
        dimensions=dims_obj,
        detected_dimensions=_build_detected_dimensions_list(params_obj, dims_obj, analysis_obj),
        dimension_overlay=overlay_obj,
        parameters=params_obj,
        cad_result=json.loads(c.cad_result_json) if c.cad_result_json else None,
        report=json.loads(c.report_json) if c.report_json else None,
        exports=exports,
        undo_count=len(hist["past"]),
        redo_count=len(hist["future"]),
        last_history_label=hist["past"][-1]["label"] if hist["past"] else None,
    )


def _get_gemini_key(db: Session) -> Optional[str]:
    import os
    key_row = db.query(AppSetting).filter(AppSetting.key == "gemini_api_key").first()
    return (key_row.value.strip() if key_row and key_row.value else None) or os.environ.get("GEMINI_API_KEY")


def _run_analysis(c: Conversion, db: Session, page_index: int = 0, fast_ocr: bool = False) -> None:
    """Internal helper to run vector/CV parsing, OCR, multiview, and silhouette extraction."""
    stored_path = UPLOAD_DIR / c.stored_filename
    if not stored_path.exists():
        raise HTTPException(status_code=404, detail="Original drawing file not found.")

    existing_analysis = json.loads(c.analysis_json) if c.analysis_json else {}
    rotate_deg = int(existing_analysis.get("rotate_deg", 0) or 0)
    saved_pdf_info = existing_analysis.get("pdf_info")

    prep = prepare_drawing(stored_path, c.file_extension, c.id, page_index=page_index, rotate_deg=rotate_deg)
    source_type = prep.get("source_type", "raster")
    preview_path = PREVIEW_DIR / prep["preview_filename"]

    if source_type in ("vector_dxf", "vector_svg"):
        geometry = prep
        texts = prep.get("texts", [])
        dims = extract_dimensions_from_texts(texts, default_unit=c.units, source="explicit_vector")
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
        parser_warnings_extra: list[str] = []
        try:
            geometry = analyze_raster_drawing(preview_path)
            parser_warnings_extra.extend(geometry.get("parser_warnings", []))
        except Exception as exc:
            logger.warning("Vision parser fallback on %s: %s", c.id, exc)
            geometry = {
                "image_width_px": prep.get("preview_width_px", 800),
                "image_height_px": prep.get("preview_height_px", 600),
                "lines": [], "circles": [], "arcs": [], "polylines": [],
                "rectangles": [], "polygons": [], "view_regions": [],
                "detected_views_hint": [], "bbox": None, "counts": {},
            }
            parser_warnings_extra.append(f"Noisy/unreadable drawing fallback applied ({exc}); review dimensions before export.")
        geometry["source_type"] = source_type
        texts = list(prep.get("texts", []))
        try:
            ocr_texts = run_ocr_on_image(preview_path, fast_mode=fast_ocr)
        except Exception as exc:
            logger.warning("OCR fallback on %s: %s", c.id, exc)
            ocr_texts = []
            parser_warnings_extra.append("OCR could not read text from this scan; using safe default dimensions until confirmed.")
        all_texts = texts + ocr_texts
        geometry["texts"] = all_texts
        src = "explicit_vector" if texts else "explicit_ocr"
        dims = extract_dimensions_from_texts(all_texts, default_unit=c.units, source=src)
        geometry["parser_warnings"] = parser_warnings_extra

    mv = analyze_multiview(
        geometry=geometry,
        extracted_dims=dims,
        projection=c.projection,
        default_unit=c.units,
        image_path=preview_path if source_type in ("raster", "pdf") else None,
        strict_blind=True,  # Zero hardcoded component-family magic-number templates in production!
    )
    if geometry.get("parser_warnings"):
        mv["warnings"] = list(mv.get("warnings", [])) + list(geometry["parser_warnings"])

    analysis_payload: dict = {
        "source_type": source_type,
        "rotate_deg": rotate_deg,
        "layers": geometry.get("layers", []),
        "bbox": geometry.get("bbox"),
        "counts": geometry.get("counts", {}),
        "circle_count": len(geometry.get("circles", [])),
        "circles_preview": geometry.get("circles", [])[:24],
        "text_count": len(geometry.get("texts", [])),
        "raw_texts": [t.get("text", "") for t in geometry.get("texts", [])[:120]],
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
    if source_type == "pdf":
        analysis_payload["pdf_info"] = saved_pdf_info or {
            "page_count": prep.get("page_count", 1),
            "page_index": prep.get("page_index", page_index),
            "auto_rotated": prep.get("auto_rotated", False),
        }

    suggested_params = dict(mv["suggested_parameters"])
    drawing_ir = mv.get("drawing_ir")
    fdg_built = None

    # For multi-view / stepped / slotted vector DXF drawings, use the general-purpose zero-hardcode
    # vector multi-view IR engine so production DXF uploads reconstruct shafts, flanges, housings,
    # L-brackets, cavities, blind holes, slots & pockets instead of only flat plates!
    if source_type == "vector_dxf":
        try:
            from app.services.blind_reconstructor import _reconstruct_from_vector_dxf
            dx_built = _reconstruct_from_vector_dxf(prep, dims, prep.get("detected_unit", c.units), c.projection)
            dx_spec = dx_built["spec"]
            # Only adopt DXF multi-view result when it produced a real valid multi-feature model
            if dx_spec and not dx_built.get("missing_info"):
                suggested_params = dx_spec.model_dump()
                fdg_built = dx_built.get("feature_dim_graph")
                if dx_built.get("drawing_ir"):
                    drawing_ir = dx_built["drawing_ir"]
                if dx_built.get("views_present"):
                    analysis_payload["multiview"]["detected_views"] = [
                        {"view_type": vt, "detection_source": "vector_dxf_cluster", "confidence": 0.92}
                        for vt in dx_built["views_present"]
                    ]
                    analysis_payload["multiview"]["view_count"] = len(dx_built["views_present"])
                # Replace stale legacy missing_info when vector DXF multi-view IR resolved geometry cleanly!
                analysis_payload["multiview"]["missing_info"] = list(dx_built.get("missing_info", []))
            elif dx_spec and dx_built.get("missing_info"):
                # Incomplete DXF: still preserve the truthful DXF DrawingIR & missing_info (never lie!)
                if dx_built.get("drawing_ir"):
                    drawing_ir = dx_built["drawing_ir"]
                analysis_payload["multiview"]["missing_info"] = list(dx_built["missing_info"])
                if dx_built.get("views_present"):
                    analysis_payload["multiview"]["detected_views"] = [
                        {"view_type": vt, "detection_source": "vector_dxf_cluster", "confidence": 0.92}
                        for vt in dx_built["views_present"]
                    ]
                    analysis_payload["multiview"]["view_count"] = len(dx_built["views_present"])
        except Exception as exc:
            logger.warning("DXF DrawingIR builder fallback on %s: %s", c.id, exc)

    if drawing_ir:
        analysis_payload["drawing_ir"] = drawing_ir
    if fdg_built:
        analysis_payload["feature_dim_graph"] = fdg_built

    # Run general-purpose Feature Equality, Intelligent Dimension Propagation & Consistency Check
    try:
        from app.services.dimension_propagation import (
            apply_propagated_dimensions_to_spec,
            build_dimension_overlay_payload,
            propagate_dimensions_and_check_consistency,
        )
        from app.services.feature_dim_graph import build_feature_dim_graph
        from app.services.ocr_engine import detect_unrecognised_annotations

        if fdg_built is None:
            seed_feats = [{
                "id": "outer_envelope",
                "feature_type": "outer_envelope",
                "position_mm": [0.0, 0.0, 0.0],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": "front",
                "params": {
                    "length_mm": float(suggested_params.get("length", 100.0)),
                    "width_mm": float(suggested_params.get("width", 60.0)),
                    "height_mm": float(suggested_params.get("height", 12.0)),
                },
            }]
            for idx_h, h in enumerate(suggested_params.get("holes") or []):
                seed_feats.append({
                    "id": str(h.get("id") or f"hole_{idx_h + 1}"),
                    "feature_type": "blind_hole" if h.get("depth") else "through_hole",
                    "position_mm": [float(h.get("x", 0.0)), float(h.get("y", 0.0)), 0.0],
                    "orientation": [0.0, 0.0, 1.0],
                    "source_view": "top",
                    "params": {"diameter_mm": float(h.get("diameter", 10.0)), "depth_mm": h.get("depth")},
                })
            for idx_s, s in enumerate(suggested_params.get("slots") or []):
                seed_feats.append({
                    "id": str(s.get("id") or f"slot_{idx_s + 1}"),
                    "feature_type": "slot",
                    "position_mm": [float(s.get("x", 0.0)), float(s.get("y", 0.0)), 0.0],
                    "orientation": [0.0, 0.0, 1.0],
                    "source_view": "top",
                    "params": {"length_mm": float(s.get("length", 20.0)), "width_mm": float(s.get("width", 8.0)), "depth_mm": s.get("depth")},
                })
            fdg_built = build_feature_dim_graph(seed_feats, dims, default_unit=c.units)
            analysis_payload["feature_dim_graph"] = fdg_built

        prop_res = propagate_dimensions_and_check_consistency(fdg_built.get("features", []))
        fdg_built["features"] = prop_res["features"]
        suggested_params = apply_propagated_dimensions_to_spec(suggested_params, prop_res)
        unrec_list = detect_unrecognised_annotations(geometry.get("texts", []), dims) if source_type in ("raster", "pdf") else []
        analysis_payload["unrecognised_annotations"] = unrec_list
        analysis_payload["propagation_result"] = {
            "groups": prop_res["groups"],
            "propagated_count": prop_res["propagated_count"],
            "conflicts": prop_res["conflicts"],
            "missing_dimensions": prop_res["missing_dimensions"],
            "needs_confirmation": prop_res["needs_confirmation"],
        }
        analysis_payload["dimension_overlay"] = build_dimension_overlay_payload(
            dims=dims,
            fdg=fdg_built,
            prop_result=prop_res,
            unrecognised=unrec_list,
            image_width_px=prep.get("preview_width_px"),
            image_height_px=prep.get("preview_height_px"),
        )
        for cf in prop_res.get("conflicts", []):
            analysis_payload["multiview"]["inconsistencies"].append(cf["message"])
    except Exception as exc:
        logger.warning("Dimension propagation/overlay build skipped on %s: %s", c.id, exc)

    # Extract real front-view silhouette ONLY for single-view / fallback drawings (NOT multi-view feature graphs!)
    if source_type in ("raster", "pdf") and suggested_params.get("part_type") != "multiview_feature_graph":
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
    c.drawing_width_px = prep.get("preview_width_px")
    c.drawing_height_px = prep.get("preview_height_px")
    c.analysis_json = json.dumps(analysis_payload)
    c.dimensions_json = json.dumps(dims)
    c.parameters_json = json.dumps(suggested_params)
    c.confidence_score = mv["confidence_score"]
    c.status = "awaiting_verification"
    db.commit()
    db.refresh(c)


def _run_reconstruct(
    c: Conversion,
    spec: ParametricModelSpec,
    db: Session,
    extra_assumptions: Optional[list[str]] = None,
    ai_bundle: Optional[dict] = None,
) -> None:
    """Build genuine OpenCASCADE B-Rep solid, run CHECK A-F verification, render 6-panel sheet & report."""
    from app.services.cad_verifier import verify_cad_against_drawing

    analysis_data = json.loads(c.analysis_json) if c.analysis_json else {}
    mv_data = analysis_data.get("multiview", {})
    dims_data = json.loads(c.dimensions_json) if c.dimensions_json else []
    preview_path = PREVIEW_DIR / c.preview_filename if c.preview_filename else None
    verif_path = PREVIEW_DIR / f"{c.id}_verification.png"

    front_v = next((v for v in mv_data.get("detected_views", []) if v.get("view_type") == "front"), None)
    front_bounds = front_v.get("bounds") if front_v else analysis_data.get("bbox")
    view_bounds_map = {
        v["view_type"]: v["bounds"]
        for v in mv_data.get("detected_views", [])
        if v.get("view_type") and v.get("bounds")
    }

    if ai_bundle and ai_bundle.get("verification"):
        part, cad_result = generate_cad_result(spec)
        is_valid = bool(cad_result["properties"]["is_valid_solid"])
        verif = ai_bundle["verification"]
        iteration_history = ai_bundle.get("iteration_history", [])
        discrepancies_extra = [
            f"[{d.get('view', 'all').upper()} / {d.get('severity', 'major')}] {d.get('description', '')}"
            for d in (ai_bundle.get("discrepancies") or [])
        ]
        report = generate_validation_report(
            filename=c.original_filename,
            analysis={
                "confidence_score": c.confidence_score or 0.75,
                "view_count": mv_data.get("view_count", 1),
                "missing_info": list(verif.get("missing_dimensions") or mv_data.get("missing_info", [])),
                "warnings": mv_data.get("warnings", []),
                "inconsistencies": mv_data.get("inconsistencies", []),
            },
            dimensions=dims_data,
            parameters=spec.model_dump(),
            cad_result=cad_result,
        )
    elif spec.part_type == "multiview_feature_graph":
        # Run deterministic offline discrepancy-driven multi-view reconstruction & revalidation loop!
        part, cad_result, report, updated_spec_dict, iteration_history = reconstruct_and_revalidate_multiview(
            spec_dict=spec.model_dump(),
            filename=c.original_filename,
            analysis={
                "confidence_score": c.confidence_score or 0.65,
                "view_count": mv_data.get("view_count", 1),
                "missing_info": mv_data.get("missing_info", []),
                "warnings": mv_data.get("warnings", []),
                "inconsistencies": mv_data.get("inconsistencies", []),
                "drawing_ir": analysis_data.get("drawing_ir"),
                "feature_dim_graph": analysis_data.get("feature_dim_graph"),
            },
            dimensions=dims_data,
            original_image_path=preview_path if (preview_path and preview_path.is_file()) else None,
            view_bounds_map=view_bounds_map,
            out_verification_path=verif_path,
            max_iterations=6,
        )
        spec = ParametricModelSpec(**updated_spec_dict)
        is_valid = bool(cad_result["properties"]["is_valid_solid"])
        verif = {
            "accuracy_status": report["accuracy_status"],
            "checks": report.get("checks", {}),
            "missing_dimensions": report.get("missing_information", []),
        }
        discrepancies_extra = []
    else:
        part, cad_result = generate_cad_result(spec)
        is_valid = bool(cad_result["properties"]["is_valid_solid"])
        report = generate_validation_report(
            filename=c.original_filename,
            analysis={
                "confidence_score": c.confidence_score or 0.75,
                "view_count": mv_data.get("view_count", 1),
                "missing_info": mv_data.get("missing_info", []),
                "warnings": mv_data.get("warnings", []),
                "inconsistencies": mv_data.get("inconsistencies", []),
                "drawing_ir": analysis_data.get("drawing_ir"),
                "feature_dim_graph": analysis_data.get("feature_dim_graph"),
            },
            dimensions=dims_data,
            parameters=spec.model_dump(),
            cad_result=cad_result,
            part=part,
            original_image_path=preview_path if (preview_path and preview_path.is_file()) else None,
            view_bounds_map=view_bounds_map,
            out_verification_path=verif_path,
            critic_verdict=None,
            iteration=1,
        )
        verif = {
            "accuracy_status": report["accuracy_status"],
            "checks": report.get("checks", {}),
            "missing_dimensions": report.get("missing_information", []),
        }
        iteration_history = []
        discrepancies_extra = []

    if extra_assumptions:
        report["assumptions"] = list(report.get("assumptions") or []) + list(extra_assumptions)
    if discrepancies_extra:
        report["discrepancies"] = list(report.get("discrepancies") or []) + discrepancies_extra

    # Attach honest CHECK A–F metrics, separate contour metric, iteration history & 6-panel proof image URL
    report["accuracy_status"] = verif["accuracy_status"]
    report["verification_image_url"] = f"/api/conversions/{c.id}/verification-image"
    report["checks"] = verif["checks"]
    report["iteration_history"] = iteration_history
    report["solid_properties"] = {
        **report.get("solid_properties", {}),
        "solid_count": verif["checks"]["CHECK_F_SOLID_INTEGRITY"]["solid_count"],
        "shell_count": verif["checks"]["CHECK_F_SOLID_INTEGRITY"]["shell_count"],
        "brep_check_valid": verif["checks"]["CHECK_F_SOLID_INTEGRITY"]["brep_check_valid"],
        "detected_cyl_diameters_mm": verif["checks"]["CHECK_F_SOLID_INTEGRITY"]["detected_cyl_diameters_mm"],
    }
    if verif["checks"]["CHECK_E_DIMENSIONS"]["checks"]:
        report["dimensional_checks"] = verif["checks"]["CHECK_E_DIMENSIONS"]["checks"]

    c.parameters_json = json.dumps(spec.model_dump())
    c.cad_result_json = json.dumps(cad_result)
    c.report_json = json.dumps(report)
    c.is_solid_valid = is_valid
    c.confidence_score = report["confidence_score"]
    # Persist exact verified OpenCASCADE B-Rep so export never silently rebuilds a different solid!
    from app.services.export_engine import delete_verified_brep, save_verified_brep
    v_status = str(report.get("verification_status") or ("PARTIALLY VERIFIED" if is_valid else "FAILED")).upper()
    if is_valid and v_status != "FAILED":
        save_verified_brep(c.id, part)
    else:
        delete_verified_brep(c.id)
    # Conversion status MUST reflect verifier verdict, NOT mere watertightness!
    if not is_valid or v_status == "FAILED":
        c.status = "failed"
        c.error_message = (
            "OpenCASCADE reported an invalid solid body."
            if not is_valid
            else f"Verification verdict FAILED: {'; '.join((report.get('discrepancies') or ['Geometric checks failed'])[:3])}"
        )
    elif v_status == "NEEDS CLARIFICATION":
        c.status = "awaiting_verification"
        c.error_message = None
    else:
        c.status = "completed"
        c.error_message = None
    db.commit()
    db.refresh(c)


def _run_ai_auto_build(c: Conversion, db: Session, max_iterations: int = 10) -> None:
    """Automated SolidWorks mode: Gemini Vision generates, verifies (6-panel + CHECK A-F) & self-repairs up to 10x."""
    api_key = _get_gemini_key(db)
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail=(
                "Gemini Vision API key is required for AI Auto-Build (Automated CAD Coder). "
                "Add your Gemini API key in Settings, or use offline analysis + Verify/Edit Parameters."
            ),
        )
    if not c.analysis_json:
        _run_analysis(c, db)
    preview_path = PREVIEW_DIR / (c.preview_filename or "")
    if not preview_path.is_file():
        raise HTTPException(status_code=404, detail="Drawing preview image not found.")

    analysis_data = json.loads(c.analysis_json) if c.analysis_json else {}
    mv_data = analysis_data.get("multiview", {})
    dims_data = json.loads(c.dimensions_json) if c.dimensions_json else []
    raw_texts = analysis_data.get("raw_texts", [])
    front_v = next((v for v in mv_data.get("detected_views", []) if v.get("view_type") == "front"), None)
    front_bounds = front_v.get("bounds") if front_v else analysis_data.get("bbox")
    verif_path = PREVIEW_DIR / f"{c.id}_verification.png"

    ai_out = generate_and_verify_cad_script(
        image_path=preview_path,
        api_key=api_key,
        extracted_dims=dims_data,
        raw_texts=raw_texts,
        units=c.units,
        projection=c.projection,
        max_attempts=max_iterations,
        verification_image_path=verif_path,
        front_view_bounds=front_bounds,
    )
    sp = ai_out.get("script_params") or {}
    base_spec = ParametricModelSpec(
        part_type="custom_script",
        part_name=ai_out["part_name"],
        classification_note=(
            f"AI Auto-Built parametric build123d solid (best of {len(ai_out.get('iteration_history', []))} visual checks, "
            f"status={ai_out.get('accuracy_status', 'NEEDS_CORRECTION')}). {ai_out.get('reasoning', '')}"
        ).strip(),
        cad_script=ai_out["cad_script"],
        script_params=sp,
        units=c.units,
        projection=c.projection,
        length=float(sp.get("length", 100.0)) if float(sp.get("length", 0)) > 0.1 else 100.0,
        width=float(sp.get("width", 60.0)) if float(sp.get("width", 0)) > 0.1 else 60.0,
        height=float(sp.get("height", 20.0)) if float(sp.get("height", 0)) > 0.1 else 20.0,
        hole_pattern_type="none",
        hole_pattern_count=0,
    )
    extra_notes = [f"AI Assumption: {a}" for a in (ai_out.get("assumptions") or [])]
    extra_notes += [f"Unresolved on drawing: {m}" for m in (ai_out.get("missing_dimensions") or [])]
    _run_reconstruct(c, base_spec, db, extra_assumptions=extra_notes, ai_bundle=ai_out)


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
        if ext == ".pdf":
            page_count = int(prep.get("page_count", 1))
            conv.analysis_json = json.dumps({
                "source_type": "pdf",
                "rotate_deg": 0,
                "pdf_info": {
                    "page_count": page_count,
                    "page_index": int(prep.get("page_index", 0)),
                    "auto_rotated": bool(prep.get("auto_rotated", False)),
                },
                "layers": [],
                "bbox": None,
                "counts": {},
                "circle_count": 0,
                "circles_preview": [],
                "text_count": len(prep.get("texts", [])),
                "raw_texts": [t.get("text", "") for t in prep.get("texts", [])[:120]],
                "multiview": {
                    "projection": conv.projection,
                    "projection_label": "Third-Angle Projection (ISO/ASME)" if conv.projection == "third_angle" else "First-Angle Projection (ISO)",
                    "detected_views": [],
                    "view_count": 0,
                    "warnings": (
                        [f"Multi-page PDF detected ({page_count} pages). Use the PDF Breakdown panel below to select pages and build individual 3D parts."]
                        if page_count > 1
                        else []
                    ),
                    "inconsistencies": [],
                    "missing_info": [],
                },
            })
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


@router.get("/{conversion_id}/verification-image")
def get_verification_image(conversion_id: str, db: Session = Depends(get_db)):
    """Serve the 6-panel Original vs Front/Top/Side/Section/Iso CAD verification sheet."""
    c = _get_or_404(conversion_id, db)
    verif_path = PREVIEW_DIR / f"{c.id}_verification.png"
    if not verif_path.exists():
        raise HTTPException(status_code=404, detail="Verification sheet has not been generated yet.")
    return FileResponse(str(verif_path), media_type="image/png")


@router.get("/{conversion_id}/pdf-pages")
def list_pdf_pages(
    conversion_id: str,
    scan_titles: bool = False,
    db: Session = Depends(get_db),
):
    """Inspect pages of an uploaded PDF and generate upright thumbnails for breakdown selection."""
    c = _get_or_404(conversion_id, db)
    if c.file_extension.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Page breakdown is only available for PDF drawings.")
    stored_path = UPLOAD_DIR / c.stored_filename
    if not stored_path.exists():
        raise HTTPException(status_code=404, detail="Uploaded PDF not found on disk.")
    try:
        return inspect_pdf_pages(stored_path, c.id, scan_titles=scan_titles)
    except Exception as exc:
        logger.exception("Failed inspecting PDF pages for %s", conversion_id)
        raise HTTPException(status_code=500, detail=f"PDF page inspection failed: {exc}")


@router.get("/{conversion_id}/pdf-pages/{page_index}/thumb")
def get_pdf_page_thumb(conversion_id: str, page_index: int, db: Session = Depends(get_db)):
    """Serve compact upright thumbnail PNG for a specific PDF page."""
    c = _get_or_404(conversion_id, db)
    if c.file_extension.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Not a PDF conversion.")
    thumb_path = PREVIEW_DIR / f"{c.id}_p{page_index + 1}_thumb.png"
    if not thumb_path.exists():
        inspect_pdf_pages(UPLOAD_DIR / c.stored_filename, c.id)
    if not thumb_path.exists():
        raise HTTPException(status_code=404, detail="PDF thumbnail not found.")
    return FileResponse(str(thumb_path), media_type="image/png")


@router.post("/{conversion_id}/rotate", response_model=ConversionDetail)
def rotate_drawing_preview(
    conversion_id: str,
    payload: RotateRequest,
    db: Session = Depends(get_db),
):
    """Rotate drawing preview clockwise by 90/180/270° and persist rotation for subsequent OCR/analysis."""
    c = _get_or_404(conversion_id, db)
    if not c.preview_filename:
        raise HTTPException(status_code=400, detail="No preview image available to rotate.")
    preview_path = PREVIEW_DIR / c.preview_filename
    if not preview_path.exists():
        raise HTTPException(status_code=404, detail="Preview image missing.")
    pw, ph = rotate_preview_image(preview_path, payload.degrees)
    c.drawing_width_px = pw
    c.drawing_height_px = ph
    analysis_data = json.loads(c.analysis_json) if c.analysis_json else {}
    analysis_data["rotate_deg"] = (int(analysis_data.get("rotate_deg", 0) or 0) + int(payload.degrees)) % 360
    c.analysis_json = json.dumps(analysis_data)
    db.commit()
    db.refresh(c)
    return _to_detail(c)


def _process_single_pdf_page(
    parent: Conversion,
    parent_pdf: Path,
    project: Project,
    page_idx: int,
    auto_analyze: bool,
    auto_build: bool,
    use_ai_coder: bool,
    db: Session,
) -> dict:
    part_conv_id = str(uuid.uuid4())
    part_stored = f"{part_conv_id}.pdf"
    part_pdf_path = UPLOAD_DIR / part_stored
    part_filename = f"{Path(parent.original_filename).stem}_P{page_idx + 1:02d}.pdf"
    part_conv = Conversion(
        id=part_conv_id,
        project_id=project.id,
        original_filename=part_filename[:250],
        stored_filename=part_stored,
        file_extension=".pdf",
        file_size_bytes=0,
        mime_type="application/pdf",
        units=parent.units,
        projection=parent.projection,
        status="uploaded",
    )
    try:
        extract_pdf_page_to_file(parent_pdf, page_idx, part_pdf_path)
        part_conv.file_size_bytes = part_pdf_path.stat().st_size
        db.add(part_conv)
        db.commit()
        db.refresh(part_conv)

        if auto_analyze or auto_build:
            # _run_analysis renders the preview once (no double prepare_drawing!) and uses fast_ocr for batch speed
            _run_analysis(part_conv, db, page_index=0, fast_ocr=True)
        else:
            prep = prepare_drawing(part_pdf_path, ".pdf", part_conv_id, page_index=0)
            part_conv.preview_filename = prep.get("preview_filename")
            part_conv.drawing_width_px = prep.get("preview_width_px")
            part_conv.drawing_height_px = prep.get("preview_height_px")
            db.commit()

        if auto_build:
            if use_ai_coder:
                _run_ai_auto_build(part_conv, db, max_iterations=4)
            elif part_conv.parameters_json:
                spec = ParametricModelSpec(**json.loads(part_conv.parameters_json))
                _run_reconstruct(part_conv, spec, db)

        bbox_out = None
        if part_conv.cad_result_json:
            cad_obj = json.loads(part_conv.cad_result_json)
            bbox_out = cad_obj.get("properties", {}).get("bounding_box")
        return {
            "page_index": page_idx,
            "page_number": page_idx + 1,
            "conversion_id": part_conv.id,
            "filename": part_conv.original_filename,
            "status": part_conv.status,
            "is_solid_valid": bool(part_conv.is_solid_valid),
            "part_type": (json.loads(part_conv.parameters_json).get("part_type") if part_conv.parameters_json else None),
            "bbox": bbox_out,
            "error": part_conv.error_message,
        }
    except Exception as exc:
        logger.exception("PDF breakdown failed on page %d of %s", page_idx + 1, parent.id)
        if part_pdf_path.exists():
            try:
                part_conv.status = "failed"
                part_conv.error_message = str(exc)
                db.merge(part_conv)
                db.commit()
            except Exception:
                db.rollback()
        return {
            "page_index": page_idx,
            "page_number": page_idx + 1,
            "conversion_id": part_conv.id if part_pdf_path.exists() else None,
            "filename": part_filename,
            "status": "failed",
            "is_solid_valid": False,
            "part_type": None,
            "bbox": None,
            "error": str(exc),
        }


@router.post("/{conversion_id}/pdf-breakdown-page")
def breakdown_single_pdf_page(
    conversion_id: str,
    payload: PdfBreakdownPageRequest,
    db: Session = Depends(get_db),
):
    """Process one PDF page into its own conversion & 3D solid (supports live per-page progress in UI)."""
    parent = _get_or_404(conversion_id, db)
    if parent.file_extension.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="PDF breakdown only supports .pdf files.")
    parent_pdf = UPLOAD_DIR / parent.stored_filename
    if not parent_pdf.exists():
        raise HTTPException(status_code=404, detail="Original PDF not found on disk.")
    if payload.use_ai_coder and not _get_gemini_key(db):
        raise HTTPException(
            status_code=400,
            detail="Gemini Vision API key not configured. Add it in Settings or uncheck AI Auto-Build.",
        )

    project = None
    if payload.project_id:
        project = db.query(Project).filter(Project.id == payload.project_id).first()
    if project is None:
        proj_name = (payload.project_name or "").strip() or f"{Path(parent.original_filename).stem} (PDF Pack)"
        project = Project(
            id=str(uuid.uuid4()),
            name=proj_name[:180],
            description=f"Auto-extracted from multi-page PDF '{parent.original_filename}'.",
            units=parent.units,
            projection=parent.projection,
        )
        db.add(project)
        db.commit()
        db.refresh(project)

    part = _process_single_pdf_page(
        parent=parent,
        parent_pdf=parent_pdf,
        project=project,
        page_idx=int(payload.page_index),
        auto_analyze=payload.auto_analyze,
        auto_build=payload.auto_build,
        use_ai_coder=payload.use_ai_coder,
        db=db,
    )
    return {
        "project_id": project.id,
        "project_name": project.name,
        "zip_download_url": f"/api/projects/{project.id}/export-zip",
        "part": part,
    }


@router.post("/{conversion_id}/pdf-breakdown")
def breakdown_pdf_into_parts(
    conversion_id: str,
    payload: PdfBreakdownRequest,
    db: Session = Depends(get_db),
):
    """Split a multi-page PDF into standalone part conversions, analyze each, and optionally build 3D solids."""
    parent = _get_or_404(conversion_id, db)
    if parent.file_extension.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="PDF breakdown only supports .pdf files.")
    parent_pdf = UPLOAD_DIR / parent.stored_filename
    if not parent_pdf.exists():
        raise HTTPException(status_code=404, detail="Original PDF not found on disk.")

    if payload.use_ai_coder and not _get_gemini_key(db):
        raise HTTPException(
            status_code=400,
            detail="Gemini Vision API key not configured. Add it in Settings to use AI Auto-Build, or uncheck AI Auto-Build for offline breakdown.",
        )

    proj_name = (payload.project_name or "").strip() or f"{Path(parent.original_filename).stem} (PDF Pack)"
    project = Project(
        id=str(uuid.uuid4()),
        name=proj_name[:180],
        description=f"Auto-extracted from multi-page PDF '{parent.original_filename}'.",
        units=parent.units,
        projection=parent.projection,
    )
    db.add(project)
    db.commit()
    db.refresh(project)

    results = []
    succeeded = 0
    failed = 0
    seen_indices = sorted({int(i) for i in payload.page_indices if int(i) >= 0})

    for page_idx in seen_indices:
        part = _process_single_pdf_page(
            parent=parent,
            parent_pdf=parent_pdf,
            project=project,
            page_idx=page_idx,
            auto_analyze=payload.auto_analyze,
            auto_build=payload.auto_build,
            use_ai_coder=payload.use_ai_coder,
            db=db,
        )
        results.append(part)
        if part["status"] == "failed":
            failed += 1
        else:
            succeeded += 1

    return {
        "project_id": project.id,
        "project_name": project.name,
        "total_requested": len(seen_indices),
        "succeeded": succeeded,
        "failed": failed,
        "parts": results,
        "zip_download_url": f"/api/projects/{project.id}/export-zip",
    }


@router.post("/{conversion_id}/ai-build", response_model=ConversionDetail)
def ai_auto_build_model(conversion_id: str, db: Session = Depends(get_db)):
    """Automated SolidWorks mode: Gemini Vision generates, validates & self-repairs real parametric build123d code."""
    c = _get_or_404(conversion_id, db)
    c.status = "reconstructing"
    c.error_message = None
    db.commit()
    try:
        _run_ai_auto_build(c, db)
        return _to_detail(c)
    except HTTPException:
        c.status = "awaiting_verification" if c.analysis_json else "uploaded"
        db.commit()
        raise
    except CadScriptError as exc:
        c.status = "failed"
        c.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("AI Auto-Build failed for %s", conversion_id)
        c.status = "failed"
        c.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=502, detail=f"AI Auto-Build failed: {exc}")


@router.post("/{conversion_id}/analyze", response_model=ConversionDetail)
def analyze_conversion(conversion_id: str, page_index: int = 0, db: Session = Depends(get_db)):
    """Run vision / vector parsing, OCR, dimension extraction, and multi-view analysis."""
    c = _get_or_404(conversion_id, db)
    c.status = "analyzing"
    c.error_message = None
    db.commit()
    try:
        _run_analysis(c, db, page_index=page_index)
        return _to_detail(c)
    except HTTPException:
        raise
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
        if c.parameters_json and json.loads(c.parameters_json) != spec.model_dump():
            _push_undo(c, "Parameter Edit")
        if payload.dimensions is not None:
            c.dimensions_json = json.dumps([d.model_dump() for d in payload.dimensions])

        _run_reconstruct(c, spec, db)
        return _to_detail(c)

    except Exception as exc:
        logger.exception("CAD reconstruction failed for %s", conversion_id)
        c.status = "failed"
        c.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=500, detail=f"CAD reconstruction failed: {exc}")


def _load_spec_or_400(c: Conversion) -> ParametricModelSpec:
    if not c.parameters_json:
        raise HTTPException(status_code=400, detail="No base parametric CAD model exists yet. Generate the 3D model first.")
    return ParametricModelSpec(**json.loads(c.parameters_json))


@router.post("/{conversion_id}/operations", response_model=ConversionDetail)
def add_cad_operation(
    conversion_id: str,
    op: CadOperation,
    db: Session = Depends(get_db),
):
    """Append a genuine parametric CAD operation (sketch extrude/cut/revolve, hole, fillet, chamfer, pattern, transform)."""
    c = _get_or_404(conversion_id, db)
    spec = _load_spec_or_400(c)
    if not op.id:
        op.id = f"op_{uuid.uuid4().hex[:8]}"
    _push_undo(c, f"Add {op.name}")
    spec.operations.append(op)
    try:
        _run_reconstruct(c, spec, db)
        return _to_detail(c)
    except Exception as exc:
        logger.exception("Add operation failed for %s", conversion_id)
        raise HTTPException(status_code=422, detail=f"Operation failed: {exc}")


@router.put("/{conversion_id}/operations/{op_id}", response_model=ConversionDetail)
def update_cad_operation(
    conversion_id: str,
    op_id: str,
    op: CadOperation,
    db: Session = Depends(get_db),
):
    """Edit an existing parametric operation or sketch and rebuild dependent B-Rep geometry."""
    c = _get_or_404(conversion_id, db)
    spec = _load_spec_or_400(c)
    idx = next((i for i, existing in enumerate(spec.operations) if existing.id == op_id), None)
    if idx is None:
        raise HTTPException(status_code=404, detail=f"Operation '{op_id}' not found.")
    _push_undo(c, f"Edit {op.name}")
    op.id = op_id
    spec.operations[idx] = op
    try:
        _run_reconstruct(c, spec, db)
        return _to_detail(c)
    except Exception as exc:
        logger.exception("Update operation failed for %s/%s", conversion_id, op_id)
        raise HTTPException(status_code=422, detail=f"Operation update failed: {exc}")


@router.delete("/{conversion_id}/operations/{op_id}", response_model=ConversionDetail)
def delete_cad_operation(
    conversion_id: str,
    op_id: str,
    db: Session = Depends(get_db),
):
    """Remove an operation from the feature tree and rebuild the B-Rep solid."""
    c = _get_or_404(conversion_id, db)
    spec = _load_spec_or_400(c)
    target = next((o for o in spec.operations if o.id == op_id), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"Operation '{op_id}' not found.")
    _push_undo(c, f"Delete {target.name}")
    spec.operations = [o for o in spec.operations if o.id != op_id and o.parent_op_id != op_id]
    _run_reconstruct(c, spec, db)
    return _to_detail(c)


@router.post("/{conversion_id}/operations/{op_id}/toggle", response_model=ConversionDetail)
def toggle_cad_operation(
    conversion_id: str,
    op_id: str,
    db: Session = Depends(get_db),
):
    """Suppress or unsuppress an operation in the feature manager tree."""
    c = _get_or_404(conversion_id, db)
    spec = _load_spec_or_400(c)
    target = next((o for o in spec.operations if o.id == op_id), None)
    if not target:
        raise HTTPException(status_code=404, detail=f"Operation '{op_id}' not found.")
    _push_undo(c, f"{'Unsuppress' if target.suppressed else 'Suppress'} {target.name}")
    target.suppressed = not target.suppressed
    _run_reconstruct(c, spec, db)
    return _to_detail(c)


@router.post("/{conversion_id}/operations/{op_id}/move", response_model=ConversionDetail)
def move_cad_operation(
    conversion_id: str,
    op_id: str,
    payload: OperationMoveRequest,
    db: Session = Depends(get_db),
):
    """Reorder an operation up or down in the parametric feature tree and rebuild."""
    c = _get_or_404(conversion_id, db)
    spec = _load_spec_or_400(c)
    idx = next((i for i, o in enumerate(spec.operations) if o.id == op_id), None)
    if idx is None:
        raise HTTPException(status_code=404, detail=f"Operation '{op_id}' not found.")
    swap_idx = idx - 1 if payload.direction == "up" else idx + 1
    if 0 <= swap_idx < len(spec.operations):
        _push_undo(c, f"Reorder {spec.operations[idx].name}")
        spec.operations[idx], spec.operations[swap_idx] = spec.operations[swap_idx], spec.operations[idx]
        _run_reconstruct(c, spec, db)
    return _to_detail(c)


@router.post("/{conversion_id}/undo", response_model=ConversionDetail)
def undo_cad_change(conversion_id: str, db: Session = Depends(get_db)):
    """Revert to previous parametric model state and rebuild the OpenCASCADE solid."""
    c = _get_or_404(conversion_id, db)
    hist = _get_history(c)
    if not hist["past"]:
        raise HTTPException(status_code=400, detail="Nothing to undo.")
    current_params = json.loads(c.parameters_json) if c.parameters_json else None
    entry = hist["past"].pop()
    if current_params:
        hist["future"].append({"label": entry["label"], "parameters": current_params})
    c.history_json = json.dumps(hist)
    spec = ParametricModelSpec(**entry["parameters"])
    _run_reconstruct(c, spec, db)
    return _to_detail(c)


@router.post("/{conversion_id}/redo", response_model=ConversionDetail)
def redo_cad_change(conversion_id: str, db: Session = Depends(get_db)):
    """Re-apply an undone parametric model state and rebuild the OpenCASCADE solid."""
    c = _get_or_404(conversion_id, db)
    hist = _get_history(c)
    if not hist["future"]:
        raise HTTPException(status_code=400, detail="Nothing to redo.")
    current_params = json.loads(c.parameters_json) if c.parameters_json else None
    entry = hist["future"].pop()
    if current_params:
        hist["past"].append({"label": entry["label"], "parameters": current_params})
    c.history_json = json.dumps(hist)
    spec = ParametricModelSpec(**entry["parameters"])
    _run_reconstruct(c, spec, db)
    return _to_detail(c)


@router.post("/{conversion_id}/annotations/update", response_model=ConversionDetail)
def update_dimension_annotation(
    conversion_id: str,
    payload: AnnotationUpdateRequest,
    db: Session = Depends(get_db),
):
    """Live Dimension & Geometry Synchronization: edit/confirm/reject/add annotation & rebuild CAD."""
    from app.services.dimension_propagation import (
        apply_propagated_dimensions_to_spec,
        build_dimension_overlay_payload,
        propagate_dimensions_and_check_consistency,
    )

    c = _get_or_404(conversion_id, db)
    analysis_data = json.loads(c.analysis_json) if c.analysis_json else {}
    dims = json.loads(c.dimensions_json) if c.dimensions_json else []
    params = json.loads(c.parameters_json) if c.parameters_json else None
    fdg = analysis_data.get("feature_dim_graph") or {"features": []}
    feats = list(fdg.get("features") or [])
    unrec = list(analysis_data.get("unrecognised_annotations") or [])
    rejected = list(analysis_data.get("rejected_inference_ids") or [])

    if payload.action == "reject_inference":
        if payload.feature_id and payload.feature_id not in rejected:
            rejected.append(payload.feature_id)
        elif payload.annotation_id:
            # Find target feature holding this inferred annotation
            for f in feats:
                if any(str(a.get("dim_id")) == payload.annotation_id for a in f.get("associated_dimensions", [])):
                    if f["id"] not in rejected:
                        rejected.append(f["id"])
                    break
        analysis_data["rejected_inference_ids"] = rejected

    elif payload.action == "confirm":
        for f in feats:
            for a in f.get("associated_dimensions", []):
                if str(a.get("dim_id")) == payload.annotation_id:
                    a["origin_status"] = "user_supplied"
                    a["explicit"] = True
                    a["source"] = "user_defined"
                    a["confidence"] = 1.0
                    a["note"] = "Confirmed by engineer."
        for d in dims:
            if str(d.get("id")) == payload.annotation_id:
                d["verified"] = True
                d["source"] = "user_defined"
                d["confidence"] = 1.0

    elif payload.action in ("update", "add_missing"):
        if payload.value is None:
            raise HTTPException(status_code=400, detail="Dimension value is required.")
        val_mm = float(payload.value) * (25.4 if payload.unit == "in" else 1.0)
        new_kind = payload.kind or "unknown"

        # Remove from unrecognised list if user just supplied a value for NEEDS INPUT!
        unrec = [u for u in unrec if str(u.get("id")) != payload.annotation_id]
        analysis_data["unrecognised_annotations"] = unrec

        # Update or insert into dimensions_json
        found_d = next((d for d in dims if str(d.get("id")) == payload.annotation_id), None)
        if found_d:
            found_d["value"] = float(payload.value)
            found_d["unit"] = payload.unit or found_d.get("unit", "mm")
            if payload.kind:
                found_d["kind"] = payload.kind
            found_d["source"] = "user_defined"
            found_d["confidence"] = 1.0
            found_d["verified"] = True
            if payload.raw_text:
                found_d["raw_text"] = payload.raw_text
        else:
            dims.append({
                "id": payload.annotation_id or uuid.uuid4().hex[:8],
                "label": payload.raw_text or f"User {new_kind} ({payload.value:g})",
                "kind": new_kind,
                "value": float(payload.value),
                "unit": payload.unit or "mm",
                "raw_text": payload.raw_text or f"{payload.value:g} {payload.unit or 'mm'}",
                "source": "user_defined",
                "confidence": 1.0,
                "verified": True,
                "notes": "Entered via interactive annotation overlay.",
            })

        # Update or reassign on feature_dim_graph
        target_fid = payload.feature_id
        for f in feats:
            f["associated_dimensions"] = [
                a for a in f.get("associated_dimensions", [])
                if not (target_fid and f["id"] != target_fid and str(a.get("dim_id")) == payload.annotation_id)
            ]
        target_feat = next((f for f in feats if f["id"] == target_fid), None) if target_fid else None
        if target_feat:
            existing_a = next((a for a in target_feat.get("associated_dimensions", []) if str(a.get("dim_id")) == payload.annotation_id), None)
            if existing_a:
                existing_a["value_mm"] = round(val_mm, 4)
                existing_a["role"] = payload.kind or existing_a.get("role", "unknown")
                existing_a["origin_status"] = "user_supplied"
                existing_a["explicit"] = True
                existing_a["source"] = "user_defined"
                existing_a["confidence"] = 1.0
            else:
                target_feat.setdefault("associated_dimensions", []).append({
                    "dim_id": payload.annotation_id,
                    "role": payload.kind or "diameter",
                    "value_mm": round(val_mm, 4),
                    "raw_text": payload.raw_text or f"{payload.value:g} {payload.unit or 'mm'}",
                    "source": "user_defined",
                    "explicit": True,
                    "origin_status": "user_supplied",
                    "confidence": 1.0,
                    "note": "User supplied via interactive overlay.",
                })
            # Directly sync matching feature params so B-Rep updates immediately
            tp = target_feat.setdefault("params", {})
            rk = payload.kind or ""
            if rk in ("diameter", "inner_diameter"):
                tp["diameter_mm"] = round(val_mm, 4)
            elif rk in ("slot_width", "width") and target_feat["feature_type"] == "slot":
                tp["width_mm"] = round(val_mm, 4)
            elif rk in ("slot_length", "length") and target_feat["feature_type"] == "slot":
                tp["length_mm"] = round(val_mm, 4)
            elif rk in ("pocket_depth", "hole_depth", "depth"):
                tp["depth_mm"] = round(val_mm, 4)
        else:
            # Update any existing feature holding this annotation_id in-place
            for f in feats:
                for a in f.get("associated_dimensions", []):
                    if str(a.get("dim_id")) == payload.annotation_id:
                        a["value_mm"] = round(val_mm, 4)
                        if payload.kind:
                            a["role"] = payload.kind
                        a["origin_status"] = "user_supplied"
                        a["explicit"] = True
                        a["source"] = "user_defined"
                        a["confidence"] = 1.0
                        rk = a.get("role", "")
                        if rk in ("diameter", "inner_diameter"):
                            f.setdefault("params", {})["diameter_mm"] = round(val_mm, 4)

    # Re-run intelligent propagation & consistency checking cleanly!
    prop_res = propagate_dimensions_and_check_consistency(feats, rejected_feature_ids=rejected)
    fdg["features"] = prop_res["features"]
    analysis_data["feature_dim_graph"] = fdg
    analysis_data["propagation_result"] = {
        "groups": prop_res["groups"],
        "propagated_count": prop_res["propagated_count"],
        "conflicts": prop_res["conflicts"],
        "missing_dimensions": prop_res["missing_dimensions"],
        "needs_confirmation": prop_res["needs_confirmation"],
    }
    analysis_data["dimension_overlay"] = build_dimension_overlay_payload(
        dims=dims,
        fdg=fdg,
        prop_result=prop_res,
        unrecognised=unrec,
        image_width_px=c.drawing_width_px,
        image_height_px=c.drawing_height_px,
    )

    c.dimensions_json = json.dumps(dims)
    c.analysis_json = json.dumps(analysis_data)

    if params:
        updated_params = apply_propagated_dimensions_to_spec(params, prop_res)
        # Push undo snapshot before live CAD rebuild
        if payload.rebuild_solid:
            _push_undo(c, f"Annotation {payload.action}: {payload.annotation_id}", params)
        c.parameters_json = json.dumps(updated_params)
        db.commit()
        if payload.rebuild_solid:
            spec = ParametricModelSpec(**updated_params)
            _run_reconstruct(c, spec, db)
            return _to_detail(c)
    else:
        db.commit()

    db.refresh(c)
    return _to_detail(c)


@router.post("/{conversion_id}/auto-verify", response_model=ConversionDetail)
def run_auto_verification(conversion_id: str, db: Session = Depends(get_db)):
    """Run full CHECK A-F projection/section verification & discrepancy report against original drawing."""
    c = _get_or_404(conversion_id, db)
    spec = _load_spec_or_400(c)
    _run_reconstruct(c, spec, db)
    return _to_detail(c)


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
    for thumb in PREVIEW_DIR.glob(f"{c.id}_p*_thumb.png"):
        try:
            thumb.unlink()
        except Exception:
            pass
    verif_file = PREVIEW_DIR / f"{c.id}_verification.png"
    if verif_file.is_file():
        try:
            verif_file.unlink()
        except Exception:
            pass
    db.delete(c)
    db.commit()
    return {"deleted": True, "id": conversion_id}
