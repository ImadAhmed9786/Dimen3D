"""Multi-view orthographic understanding, consistency checks, and parameter inference."""
from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _to_mm(val: float, unit: str) -> float:
    return val * 25.4 if unit == "in" else val


def analyze_multiview(
    geometry: Dict[str, Any],
    extracted_dims: List[Dict[str, Any]],
    projection: str = "third_angle",
    default_unit: str = "mm",
    image_path: Optional[Any] = None,
    strict_blind: bool = True,
) -> Dict[str, Any]:
    """Identify orthographic views, check projection consistency, and flag missing info."""
    regions = geometry.get("view_regions", [])
    texts = geometry.get("texts", [])
    circles = geometry.get("circles", [])
    counts = geometry.get("counts", {})
    bbox = geometry.get("bbox")
    source_type = geometry.get("source_type", "raster")

    # Detect explicit view labels with STRICT word boundaries & exclude title-block standards (e.g. "DIN ISO 2768-mK")
    import re

    view_patterns = {
        "front": [r"\bfront\s*view\b", r"\belevation\b", r"\bview\s+a\b"],
        "top": [r"\btop\s*view\b", r"\bplan\s*view\b"],
        "side": [r"\bside\s*view\b", r"\bright\s*view\b", r"\bleft\s*view\b", r"\bend\s*view\b"],
        "isometric": [r"\bisometric\b", r"\biso\s*view\b", r"\b3d\s*view\b"],
        "section": [r"\bsection\s*[a-z]\s*-\s*[a-z]\b", r"\bsec\.?\s*[a-z]\s*-\s*[a-z]\b", r"^\s*[a-z]\s*-\s*[a-z]\s*$"],
    }
    standard_ignore = re.compile(r"\b(din\s*iso|iso\s*\d+|din\s*\d+|proj\.?\s*methode|en\s*\d+)\b", re.IGNORECASE)

    detected_views: List[Dict[str, Any]] = []
    found_labels: set[str] = set()

    # Auto-detect First-Angle Projection from DIN 6 T1 / Proj.methode 1
    for t in texts:
        raw_t = str(t.get("text", ""))
        if re.search(r"proj\.?\s*methode\s*1|din\s*6\s*t1|first\s*angle", raw_t, re.IGNORECASE):
            projection = "first_angle"

    for t in texts:
        raw_t = str(t.get("text", "")).strip()
        if not raw_t or standard_ignore.search(raw_t):
            continue
        txt_l = raw_t.lower()
        for vname, pats in view_patterns.items():
            if any(re.search(p, txt_l) for p in pats) and vname not in found_labels:
                found_labels.add(vname)
                detected_views.append({
                    "view_type": vname,
                    "detection_source": "text_label",
                    "label": raw_t,
                    "label_x": t.get("x"),
                    "label_y": t.get("y"),
                    "confidence": 0.92,
                })

    # Merge CV layout-classified regions onto text-label views using SPATIAL PROXIMITY to the label (x, y) first!
    hints = geometry.get("detected_views_hint", [])
    if hints:
        if not detected_views:
            detected_views = list(hints)
        else:
            import math as _m
            used_hint_idx: set[int] = set()
            for v in detected_views:
                if v.get("bounds"):
                    continue
                lx, ly = v.get("label_x"), v.get("label_y")
                if lx is not None and ly is not None:
                    cands = [(i, h) for i, h in enumerate(hints) if i not in used_hint_idx and h.get("bounds")]
                    if cands:
                        def _dist_lb(hb: Dict[str, Any]) -> float:
                            bx0, by0 = float(hb["x"]), float(hb["y"])
                            bx1, by1 = bx0 + float(hb["w"]), by0 + float(hb["h"])
                            return _m.hypot(max(bx0 - float(lx), 0.0, float(lx) - bx1), max(by0 - float(ly), 0.0, float(ly) - by1))
                        best_i, best_h = min(cands, key=lambda ih: _dist_lb(ih[1]["bounds"]))
                        v["bounds"] = best_h["bounds"]
                        used_hint_idx.add(best_i)
            # Fallback match remaining unbound text views by view_type
            for v in detected_views:
                if v.get("bounds"):
                    continue
                for i, h in enumerate(hints):
                    if i not in used_hint_idx and h.get("bounds") and h.get("view_type") == v["view_type"]:
                        v["bounds"] = h["bounds"]
                        used_hint_idx.add(i)
                        break
            existing_types = {v["view_type"] for v in detected_views}
            for i, h in enumerate(hints):
                if i not in used_hint_idx and h["view_type"] not in existing_types:
                    detected_views.append(h)
                    existing_types.add(h["view_type"])

    # If still no views, fall back to contour region layout
    if not detected_views:
        if len(regions) >= 3:
            names = ["front", "top", "side"]
            for i, r in enumerate(regions[:3]):
                detected_views.append({
                    "view_type": names[i],
                    "detection_source": "layout_region",
                    "bounds": r,
                    "confidence": 0.65,
                })
        elif len(regions) == 2:
            for i, r in enumerate(regions[:2]):
                detected_views.append({
                    "view_type": "front" if i == 0 else "top",
                    "detection_source": "layout_region",
                    "bounds": r,
                    "confidence": 0.62,
                })
        else:
            detected_views.append({
                "view_type": "front",
                "detection_source": "single_view_assumed",
                "bounds": bbox,
                "confidence": 0.70,
            })

    view_types = {v["view_type"] for v in detected_views}
    warnings: List[str] = []
    inconsistencies: List[str] = []
    missing_info: List[str] = []

    if len(view_types) == 1:
        warnings.append(
            "Single orthographic view detected. Depth / thickness cannot be inferred from geometry alone—verify explicitly before 3D reconstruction."
        )
        missing_info.append("Height / thickness (3rd dimension) requires explicit confirmation.")

    if "side" not in view_types and "top" not in view_types and len(view_types) < 2:
        missing_info.append("Missing Top and Side orthographic projections for full cross-view verification.")

    if counts.get("section_lines", 0) > 0 and "section" not in view_types:
        warnings.append("Diagonal hatching (section lines) detected—review whether internal cavities or bores exist.")

    if counts.get("hidden_lines", 0) > 0:
        warnings.append(
            f"{counts.get('hidden_lines')} dashed/hidden line segments detected—verify internal holes, steps, or pockets."
        )

    # Check if we have explicit dimensions for key roles
    dim_kinds = {d.get("kind") for d in extracted_dims}
    if not extracted_dims:
        missing_info.append(
            "No explicit dimension text was extracted. Verify all primary dimensions manually before generating the CAD solid."
        )
    else:
        if "length" not in dim_kinds and "diameter" not in dim_kinds:
            missing_info.append("Primary length or outer diameter not explicitly tagged.")
        if "height" not in dim_kinds and "thickness" not in dim_kinds and "wall_thickness" not in dim_kinds and "hole_depth" not in dim_kinds:
            missing_info.append("Part thickness / height not explicitly tagged.")

    # Cross-check DXF actual geometry bbox vs explicit dimensions when available
    if source_type in ("vector_dxf", "vector_svg") and bbox:
        if extracted_dims:
            big_dims = [
                _to_mm(float(d["value"]), d.get("unit", default_unit))
                for d in extracted_dims
                if d.get("kind") in ("length", "width", "unknown", "diameter")
            ]
            if big_dims:
                max_dim = max(big_dims)
                max_bbox = max(bbox["width"], bbox["height"])
                if max_bbox > 0 and max_dim > 0:
                    ratio = max_dim / max_bbox
                    if ratio < 0.25 or ratio > 4.0:
                        inconsistencies.append(
                            f"Scale mismatch detected: largest vector extent is {max_bbox:.1f} units while largest annotated dimension is {max_dim:.1f} mm. Drawing may be scaled."
                        )

    # Build a sensible initial ParametricModelSpec strictly prioritizing explicit dimensions
    suggested = _infer_parameters(geometry, extracted_dims, default_unit, projection)
    for k_def in suggested.pop("_assumed_defaults_used", []):
        missing_info.append(
            f"Primary '{k_def}' dimension was not extracted from the drawing (UI placeholder only — engineer confirmation required)."
        )

    # True general-purpose multi-view geometric reconstruction (replaces blind custom_profile silhouette extrusion!)
    section_profile = None
    circular_info = None
    ortho_corr = None
    if source_type in ("raster", "pdf") and image_path is not None and (len(view_types) >= 2 or "section" in view_types):
        try:
            from pathlib import Path as _P
            from app.services.section_geometry import (
                correlate_orthographic_extents,
                extract_circular_and_bolt_patterns,
                extract_section_profile,
            )

            img_p = _P(str(image_path))
            ortho_corr = correlate_orthographic_extents(detected_views, extracted_dims)
            inconsistencies.extend(ortho_corr.get("inconsistencies", []))
            views_map = ortho_corr.get("views_with_bounds", {})

            # First detect circular/concentric companion features in Front/Top BEFORE deciding if section revolve is valid!
            front_b = views_map.get("front") or views_map.get("top") or bbox
            circular_info = extract_circular_and_bolt_patterns(img_p, front_b, circles, scale_mm_per_px=None)
            has_circ_comp = bool(circular_info and circular_info.get("has_concentric_rings"))

            # Pick the best section view candidate (explicit 'section', else view with hatched cues / side)
            sec_bounds = views_map.get("section") or (views_map.get("side") if counts.get("section_lines", 0) > 0 else None)
            if sec_bounds is None and has_circ_comp and views_map.get("side"):
                sec_bounds = views_map.get("side")

            if sec_bounds is not None:
                section_profile = extract_section_profile(
                    img_p,
                    sec_bounds,
                    extracted_dims,
                    has_circular_companion=has_circ_comp,
                )
                # Guard: never scale an outer envelope from a small internal hole/bore Ø when far larger
                # explicit linear dimensions exist on the same drawing (e.g. Ø15 bore inside an 80×40×35 part!).
                if section_profile is not None and section_profile.get("scale_verified"):
                    max_lin = max(
                        (
                            _to_mm(float(d["value"]), d.get("unit", default_unit))
                            for d in extracted_dims
                            if d.get("unit") != "deg" and d.get("kind") != "diameter"
                            and float(d.get("confidence", 0.8)) >= 0.45
                            and 5.0 <= float(d.get("value", 0)) <= 5000.0
                        ),
                        default=0.0,
                    )
                    sp_od = float(section_profile.get("outer_diameter_mm", 0.0))
                    if max_lin > 0.0 and sp_od < max_lin * 0.40:
                        logger.info("Rejected section scale lock (OD %.1f mm << max linear %.1f mm — likely an inner bore Ø).", sp_od, max_lin)
                        section_profile = None

            scale_est = section_profile["scale_mm_per_px"] if section_profile else None
            if scale_est:
                circular_info = extract_circular_and_bolt_patterns(img_p, front_b, circles, scale_mm_per_px=scale_est)

            # Build parametric feature graph whenever multi-view or sectional geometry exists!
            if section_profile is not None or len(views_map) >= 2:
                fg: Dict[str, Any] = {
                    "source": "multiview_section_reconstruction",
                    "section_extracted": bool(section_profile is not None),
                    "ortho_views_used": sorted(views_map.keys()),
                }
                if section_profile is not None:
                    fg["revolve_segments"] = section_profile["segments"]
                    fg["revolve_axis"] = "Y"
                    fg["symmetry_score"] = section_profile["symmetry_score"]
                    fg["hatch_detected"] = section_profile["use_hatch"]
                    fg["scale_verified"] = section_profile["scale_verified"]
                    missing_info.extend(section_profile.get("missing_dimensions", []))
                    max_od = float(section_profile["outer_diameter_mm"])
                    rev_len = float(section_profile["total_length_mm"])
                    suggested["outer_diameter"] = round(max_od, 2)
                    suggested["inner_diameter"] = round(float(section_profile["min_bore_mm"]), 2)
                    suggested["width"] = round(max(10.0, rev_len), 2)
                    suggested["length"] = round(max(10.0, max_od), 2)
                    suggested["height"] = round(max(10.0, max_od), 2)

                    # Detect mounting base / feet if front view height exceeds revolved OD significantly
                    if ortho_corr.get("h_over_w") and ortho_corr["h_over_w"] > 1.04:
                        est_h = round(max_od * min(1.5, float(ortho_corr["h_over_w"])), 1)
                        # Snap overall height / width to explicit linear callouts when available
                        exp_lin = sorted({
                            _to_mm(float(d["value"]), d.get("unit", default_unit))
                            for d in extracted_dims
                            if d.get("unit") != "deg" and d.get("kind") != "diameter"
                            and float(d.get("confidence", 0.8)) >= 0.50
                            and 10.0 <= float(d.get("value", 0)) <= 9000.0
                        })
                        if exp_lin:
                            cand_h = min(exp_lin, key=lambda v: abs(v - est_h))
                            if abs(cand_h - est_h) <= max(10.0, est_h * 0.14):
                                est_h = cand_h
                        if est_h > max_od + 6.0:
                            base_w = max_od
                            if exp_lin:
                                cand_w = [v for v in exp_lin if max_od * 0.85 <= v <= max_od * 1.45 and abs(v - est_h) > 4.0]
                                if cand_w:
                                    base_w = max(cand_w)
                            base_d = max(rev_len, base_w * 0.65)
                            if exp_lin:
                                cand_d = [v for v in exp_lin if rev_len * 0.8 <= v <= max_od * 1.35 and v not in (est_h, base_w)]
                                if cand_d:
                                    base_d = min(cand_d, key=lambda v: abs(v - base_d))
                            bt = max(8.0, min(28.0, round(est_h * 0.09, 1)))
                            drop = round(est_h - max_od / 2.0, 2)
                            fg["base_plate"] = {
                                "enabled": True,
                                "width_x": round(base_w, 2),
                                "depth_y": round(base_d, 2),
                                "thickness_z": bt,
                                "center_to_bottom_z": drop,
                                "barrel_overlap": 4.0,
                                "bolt_count": 4,
                                "bolt_diameter_mm": round(max(6.0, min(16.0, base_w * 0.06)), 1),
                            }
                            fg["ribs"] = {"enabled": True, "thickness": max(6.0, round(bt * 0.6, 1))}
                            suggested["length"] = round(base_w, 2)
                            suggested["width"] = round(base_d, 2)
                            suggested["height"] = round(est_h, 2)
                            missing_info.append("Base mounting foot thickness, hole spacing & rib thickness inferred from orthographic proportions — verify against drawing.")
                else:
                    # Pure multi-view prismatic part (no hatched section detected)
                    fw_mm = float(suggested.get("length", 100.0))
                    h_ratio = float(ortho_corr["h_over_w"]) if ortho_corr.get("h_over_w") else 0.75
                    d_ratio = float(ortho_corr["d_over_w"]) if ortho_corr.get("d_over_w") else 0.50
                    # Only estimate height/width from view proportions when NOT explicitly extracted!
                    assumed_set = set(suggested.get("_assumed_defaults_used") or [])
                    if "height" in assumed_set and h_ratio > 0.2:
                        suggested["height"] = round(max(10.0, fw_mm * h_ratio), 2)
                    if "width" in assumed_set and d_ratio > 0.15:
                        suggested["width"] = round(max(10.0, fw_mm * d_ratio), 2)
                    if not (
                        suggested.get("part_type") == "plate_with_holes"
                        and (suggested.get("holes") or int(suggested.get("hole_pattern_count") or 0) > 0)
                        and not counts.get("hidden_lines")
                    ):
                        missing_info.append("No hatched sectional view detected — internal bores/cavities require manual confirmation or section view.")

                if circular_info and circular_info.get("bolt_patterns"):
                    fg["bolt_patterns"] = circular_info["bolt_patterns"]
                    if not any(bp.get("verified") for bp in circular_info["bolt_patterns"]):
                        missing_info.append("Bolt-circle PCD and hole diameters require explicit scale confirmation.")

                has_complex_mv = bool(section_profile or fg.get("base_plate") or fg.get("ribs") or fg.get("bolt_patterns"))
                has_explicit_plate_holes = bool(
                    suggested.get("part_type") == "plate_with_holes"
                    and (suggested.get("holes") or (suggested.get("hole_pattern_type") not in (None, "none") and int(suggested.get("hole_pattern_count") or 0) > 0))
                )
                if has_complex_mv or not has_explicit_plate_holes:
                    suggested["part_type"] = "multiview_feature_graph"
                    suggested["feature_graph"] = fg
                    suggested["hole_pattern_type"] = "none"
                    suggested["hole_pattern_count"] = 0
                    suggested["classification_note"] = (
                        f"Multi-view CAD feature reconstruction using {len(views_map)} orthographic/section views "
                        f"({'revolve from section profile' if section_profile else 'prismatic multi-view extrude'}"
                        f"{' + mounting base/ribs' if fg.get('base_plate') else ''}"
                        f"{' + bolt circle' if fg.get('bolt_patterns') else ''}). "
                        "Silhouette extrusion bypassed."
                    )
                else:
                    # Preserve explicit plate hole pattern on plain multi-view plates (never drop cut holes!)
                    suggested["feature_graph"] = fg
                    suggested["classification_note"] = (
                        f"Multi-view prismatic plate using {len(views_map)} orthographic views; "
                        f"preserved explicit {suggested.get('hole_pattern_count')}× Ø{suggested.get('hole_pattern_diameter')} mm hole pattern."
                    )
        except Exception as exc:
            logger.warning("Multi-view section geometry extraction failed: %s", exc)
            warnings.append(f"Section geometry extraction failed ({exc}); manual verification required.")
            missing_info.append("Section profile could not be extracted — verify internal geometry and dimensions manually.")

    # Never inject hardcoded component-family magic-number dimensions into customer drawings.
    # (Legacy heuristic classifier removed from product reconstruction path; missing dimensions
    #  MUST surface as NEEDS CLARIFICATION instead of silently substituting template sizes.)

    # Never overwrite a multi-view drawing with blind custom_profile silhouette extrusion!
    if suggested.get("part_type") == "custom_profile" and (len(view_types) >= 2 or "section" in view_types):
        suggested["part_type"] = "multiview_feature_graph"
        suggested["feature_graph"] = suggested.get("feature_graph") or {"source": "multiview_guard"}
        suggested["classification_note"] = (
            "Multi-view/section drawing detected: blocked flat silhouette extrusion (custom_profile). "
            "Verify missing dimensions to refine the multi-view solid."
        )

    # Uncalibrated qualitative evidence completeness index (NOT a probability of CAD accuracy!).
    conf = 0.50
    if source_type in ("vector_dxf", "vector_svg"):
        conf += 0.25
    elif counts.get("lines", 0) > 4:
        conf += 0.12
    if extracted_dims:
        conf += min(0.18, 0.04 * len(extracted_dims))
    if len(view_types) >= 2:
        conf += 0.08
    if missing_info:
        conf -= min(0.20, 0.05 * len(missing_info))
    conf = round(max(0.20, min(0.96, conf)), 2)
    evidence_level = "High" if (conf >= 0.78 and not missing_info) else ("Moderate" if conf >= 0.55 else "Low")

    # Build Universal DrawingIR BEFORE returning parameters (explicit evidence gates & strategy reason!)
    from app.services.drawing_ir import (
        build_drawing_ir,
        decide_reconstruction_strategy,
        evaluate_revolve_evidence,
    )
    has_circ_ir = bool(
        (circular_info and circular_info.get("has_concentric_rings"))
        or (source_type in ("vector_dxf", "vector_svg") and len(circles) >= 2)
    )
    has_comp_ir = bool(len(view_types - {"isometric"}) >= 2)
    has_hatch_ir = bool(section_profile and section_profile.get("use_hatch"))
    sym_ir = float(section_profile.get("symmetry_score", 0.0)) if section_profile else 0.0
    ev = evaluate_revolve_evidence(
        has_circular_view=has_circ_ir,
        has_companion_view=has_comp_ir,
        has_true_periodic_hatch=has_hatch_ir,
        symmetry_score=sym_ir,
    )
    has_depth_ir = bool(
        ("side" in view_types or "top" in view_types or "section" in view_types)
        or any(d.get("kind") in ("height", "thickness", "wall_thickness", "hole_depth") for d in extracted_dims)
    )
    strat = decide_reconstruction_strategy(
        evidence=ev,
        has_non_rect_profile=(suggested.get("part_type") == "custom_profile"),
        has_depth_constraint=has_depth_ir,
        has_prismatic_envelope=True,
        missing_info=missing_info,
    )
    ir_features: List[Dict[str, Any]] = [
        {
            "id": "base_body",
            "feature_type": "revolved_body" if ev["is_revolve_justified"] and section_profile else "outer_envelope",
            "operation": "add",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 1.0, 0.0] if ev["is_revolve_justified"] and section_profile else [0.0, 0.0, 1.0],
            "source_view": "section" if section_profile else "front",
            "explicit_or_inferred": "explicit" if (section_profile and section_profile.get("scale_verified")) else "inferred",
            "confidence": conf,
            "params": {
                "length_mm": suggested.get("length"),
                "width_mm": suggested.get("width"),
                "height_mm": suggested.get("height"),
                "outer_diameter_mm": suggested.get("outer_diameter"),
            },
        }
    ]
    if section_profile and section_profile.get("has_internal_bore"):
        ir_features.append({
            "id": "central_bore",
            "feature_type": "central_bore",
            "operation": "subtract",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 1.0, 0.0],
            "source_view": "section",
            "explicit_or_inferred": "explicit" if section_profile.get("scale_verified") else "inferred",
            "confidence": conf,
            "params": {"diameter_mm": section_profile.get("min_bore_mm", 0.0)},
        })
    drawing_ir = build_drawing_ir(
        source_type=source_type,
        projection=projection,
        units=default_unit,
        views=detected_views,
        dimensions=extracted_dims,
        features=ir_features,
        evidence=ev,
        strategy_info=strat,
        consistency={
            "inconsistencies": inconsistencies,
            "h_over_w": ortho_corr.get("h_over_w") if ortho_corr else None,
            "d_over_w": ortho_corr.get("d_over_w") if ortho_corr else None,
        },
        missing_info=missing_info,
        scale_mm_per_px=section_profile["scale_mm_per_px"] if section_profile else None,
        scale_verified=bool(section_profile and section_profile.get("scale_verified")),
    )

    return {
        "projection": projection,
        "projection_label": "Third-Angle Projection (ISO/ASME)" if projection == "third_angle" else "First-Angle Projection (ISO)",
        "detected_views": detected_views,
        "view_count": len(detected_views),
        "warnings": warnings,
        "inconsistencies": inconsistencies,
        "missing_info": missing_info,
        "confidence_score": conf,
        "evidence_level": evidence_level,
        "confidence_note": "Uncalibrated heuristic evidence completeness score (not an accuracy probability).",
        "suggested_parameters": suggested,
        "section_profile": section_profile,
        "circular_features": circular_info,
        "orthographic_correlation": ortho_corr,
        "drawing_ir": drawing_ir,
    }


def _infer_parameters(
    geometry: Dict[str, Any],
    dims: List[Dict[str, Any]],
    default_unit: str,
    projection: str,
) -> Dict[str, Any]:
    circles = geometry.get("circles", [])
    bbox = geometry.get("bbox")
    source_type = geometry.get("source_type", "raster")

    # Classify explicit dimensions in mm
    lengths, widths, heights, diameters, fillets, chamfers, thicks = [], [], [], [], [], [], []
    unknowns = []

    for d in dims:
        # Never seed primary dimensions from flagged low-confidence OCR outliers (like glued "1025" or "21702.5")
        if float(d.get("confidence", 0.8)) < 0.45:
            continue
        v = _to_mm(float(d["value"]), d.get("unit", default_unit))
        if v <= 0.1 or v > 9000.0:
            continue
        k = d.get("kind", "unknown")
        if k == "length":
            lengths.append(v)
        elif k == "width":
            widths.append(v)
        elif k == "height":
            heights.append(v)
        elif k == "diameter":
            diameters.append(v)
        elif k == "fillet_radius":
            fillets.append(v)
        elif k == "chamfer":
            chamfers.append(v)
        elif k in ("wall_thickness", "thickness"):
            thicks.append(v)
        elif k == "unknown" and d.get("unit") != "deg":
            unknowns.append(v)

    # Sort unknowns descending to help seed primary dims when explicit tags are absent
    unknowns_sorted = sorted(unknowns, reverse=True)

    # Primary dimensions strictly from explicit callouts or vector DXF/SVG geometry (flag any missing!)
    assumed_defaults: List[str] = []
    length = lengths[0] if lengths else None
    width = widths[0] if widths else None
    height = heights[0] if heights else (thicks[0] if thicks else None)

    if length is None and source_type in ("vector_dxf", "vector_svg") and bbox and bbox["width"] >= 1:
        length = round(float(bbox["width"]), 2)
    if width is None and source_type in ("vector_dxf", "vector_svg") and bbox and bbox["height"] >= 1:
        width = round(float(bbox["height"]), 2)

    if length is None and len(unknowns_sorted) >= 1:
        length = unknowns_sorted[0]
    if width is None and len(unknowns_sorted) >= 2:
        width = unknowns_sorted[1]
    if height is None and len(unknowns_sorted) >= 3 and unknowns_sorted[2] <= (length or 100) * 0.6:
        height = unknowns_sorted[2]

    if not (length and length > 0):
        assumed_defaults.append("length")
        length = 100.0
    if not (width and width > 0):
        assumed_defaults.append("width")
        width = 60.0
    if not (height and height > 0):
        assumed_defaults.append("height")
        height = 12.0
    length = round(float(length), 2)
    width = round(float(width), 2)
    height = round(float(height), 2)

    # Decide part type
    part_type = "plate_with_holes"
    outer_d = 80.0
    inner_d = 0.0
    if len(diameters) >= 2 and max(diameters) >= 40 and not lengths:
        part_type = "cylinder_flange"
        outer_d = round(max(diameters), 2)
        inner_d = round(sorted(diameters)[len(diameters) // 2], 2)
    elif len(circles) >= 2 and source_type == "vector_dxf":
        radii = sorted([c["radius"] for c in circles], reverse=True)
        if radii[0] * 2 >= max(length, width) * 0.85:
            part_type = "cylinder_flange"
            outer_d = round(radii[0] * 2, 2)
            inner_d = round(radii[1] * 2, 2) if len(radii) > 1 else round(outer_d * 0.4, 2)

    # Hole pattern inference — respect explicit quantity prefixes (1x, 2x, 4x, etc.)!
    # NEVER invent 4 corner holes for a "1xØ18" callout (root cause of HB_15 5-body split).
    explicit_hole_qty: Optional[int] = None
    for d in dims:
        if d.get("kind") != "diameter" or float(d.get("confidence", 0.8)) < 0.45:
            continue
        notes_s = str(d.get("notes") or "")
        m_cnt = re.search(r"count\s*:\s*(\d+)", notes_s, re.IGNORECASE)
        if m_cnt:
            explicit_hole_qty = int(m_cnt.group(1))
            break
        for fld in (d.get("raw_text"), d.get("label")):
            m_q = re.search(r"\b(\d+)\s*[x×\-]\s*(?:holes?\s*)?(?:Ø|ø|∅|Φ|φ|dia\.?)\s*\d", str(fld or ""), re.IGNORECASE)
            if m_q:
                explicit_hole_qty = int(m_q.group(1))
                break
        if explicit_hole_qty is not None:
            break

    hole_pattern_type = "none"
    hole_pattern_count = 0
    hole_pattern_diameter = 8.0
    if part_type == "cylinder_flange":
        hole_pattern_type = "circular"
        hole_pattern_count = explicit_hole_qty if explicit_hole_qty else (max(4, min(12, len(circles) - 1)) if len(circles) > 2 else 4)
        hole_pattern_diameter = round(min(diameters), 2) if diameters else 8.0
    elif explicit_hole_qty is not None and diameters:
        hd_cand = round(min(diameters), 2)
        if explicit_hole_qty == 1:
            hole_pattern_type = "linear"
            hole_pattern_count = 1
            hole_pattern_diameter = hd_cand
        elif explicit_hole_qty == 2:
            hole_pattern_type = "linear"
            hole_pattern_count = 2
            hole_pattern_diameter = hd_cand
        elif explicit_hole_qty == 4 and hd_cand < min(length, width) * 0.40:
            hole_pattern_type = "corners"
            hole_pattern_count = 4
            hole_pattern_diameter = hd_cand
        elif explicit_hole_qty >= 3:
            hole_pattern_type = "linear"
            hole_pattern_count = explicit_hole_qty
            hole_pattern_diameter = hd_cand
    elif len(circles) >= 4 and not diameters:
        hole_pattern_type = "corners"
        hole_pattern_count = 4
        hole_pattern_diameter = 8.0
    elif diameters and min(diameters) <= min(length, width) * 0.25:
        hole_pattern_type = "linear"
        hole_pattern_count = 1
        hole_pattern_diameter = round(min(diameters), 2)

    # Explicit holes from vector DXF circles when few circles exist
    explicit_holes: List[Dict[str, Any]] = []
    if source_type == "vector_dxf" and 0 < len(circles) <= 12 and part_type == "plate_with_holes" and bbox:
        cx_mid = (bbox["min_x"] + bbox["max_x"]) / 2.0
        cy_mid = (bbox["min_y"] + bbox["max_y"]) / 2.0
        for idx, c in enumerate(circles):
            d = round(float(c["diameter"]), 2)
            if 0.5 <= d <= min(length, width) * 0.9:
                explicit_holes.append({
                    "id": f"hole_{idx + 1}",
                    "label": f"Hole {idx + 1} (Ø{d:g})",
                    "x": round(float(c["cx"] - cx_mid), 2),
                    "y": round(float(c["cy"] - cy_mid), 2),
                    "diameter": d,
                    "depth": None,
                    "pattern": None,
                    "count": 1,
                })
        if explicit_holes:
            hole_pattern_type = "none"
            hole_pattern_count = 0

    return {
        "part_type": part_type,
        "part_name": "Reconstructed Part",
        "units": default_unit,
        "projection": projection,
        "length": length,
        "width": width,
        "height": height,
        "outer_diameter": outer_d,
        "inner_diameter": inner_d,
        "boss_diameter": round(outer_d * 0.55, 2),
        "boss_height": round(max(10.0, height * 1.4), 2),
        "wall_thickness": round(thicks[0], 2) if thicks else 4.0,
        "step_height": round(max(8.0, height * 0.8), 2),
        "step_length": round(length * 0.45, 2),
        "fillet_radius": round(fillets[0], 2) if fillets else 0.0,
        "chamfer_size": round(chamfers[0], 2) if chamfers else 0.0,
        "mirror_x": False,
        "mirror_y": False,
        "hole_pattern_type": hole_pattern_type,
        "hole_pattern_count": hole_pattern_count,
        "hole_pattern_diameter": hole_pattern_diameter,
        "hole_pattern_pcd": round(outer_d * 0.72, 2),
        "hole_margin": 0.0,  # Phase 3: proportion hole placement deleted from product path!
        "holes": explicit_holes,
        "slots": [],
        "_assumed_defaults_used": assumed_defaults,
    }
