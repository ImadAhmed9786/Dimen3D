"""Independent Geometric Validation & Discrepancy-Driven Multi-View Repair Engine.

Upgrades validation beyond basic bbox checks:
- Projects true orthographic Front (X-Z), Top (X-Y), Side (Y-Z) CAD edges and cuts real OpenCASCADE sections.
- Computes GEOMETRIC edge deviation via Euclidean Chamfer distance transform (mm), drawing edge coverage (%),
  and model edge precision (%) — strictly SEPARATE from explicit dimensional errors and image similarity.
- Never marks a model VERIFIED simply because OpenCASCADE reports is_valid() == True.
- Runs an offline, deterministic discrepancy-driven correction loop (fuse disconnected solids, enforce
  missing internal bores, snap diameter/overall bbox errors to explicit drawing dimensions) and revalidates
  after every single correction.
"""
from __future__ import annotations

import copy
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def compute_geometric_edge_deviation(
    original_image_path: Optional[Path],
    view_bounds: Optional[Dict[str, Any]],
    cad_result: Dict[str, Any],
    proj_axes: Tuple[int, int] = (0, 2),
    scale_mm_per_px: Optional[float] = None,
    canvas_size: int = 256,
) -> Dict[str, Any]:
    """Compute true geometric Chamfer contour deviation (mm) between original view edges & projected CAD edges.

    Uses OpenCV Euclidean distanceTransform on Canny edges inside the cropped orthographic view region.
    Reported strictly separately from explicit dimensional checks!
    """
    out: Dict[str, Any] = {
        "available": False,
        "mean_contour_deviation_mm": None,
        "p95_contour_deviation_mm": None,
        "drawing_edge_coverage_pct": None,
        "model_edge_precision_pct": None,
        "note": "View bounds or original drawing image unavailable for geometric edge overlay.",
    }
    if not original_image_path or not original_image_path.is_file() or not view_bounds:
        return out
    if view_bounds.get("w", 0) < 30 or view_bounds.get("h", 0) < 30:
        return out

    try:
        import cv2

        img = cv2.imread(str(original_image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return out
        ih, iw = img.shape[:2]
        x0 = max(0, int(view_bounds["x"]))
        y0 = max(0, int(view_bounds["y"]))
        x1 = min(iw, int(view_bounds["x"] + view_bounds["w"]))
        y1 = min(ih, int(view_bounds["y"] + view_bounds["h"]))
        roi = img[y0:y1, x0:x1]
        if roi.size == 0 or roi.shape[0] < 24 or roi.shape[1] < 24:
            return out
        if float(np.mean(roi)) < 110:
            roi = cv2.bitwise_not(roi)

        # Tighten to main ink region of the drawing view (ignoring empty margin padding)
        edges_raw = cv2.Canny(cv2.GaussianBlur(roi, (3, 3), 0), 60, 160)
        ys, xs = np.where(edges_raw > 0)
        if ys.size < 40:
            return out
        rx0, rx1 = int(xs.min()), int(xs.max())
        ry0, ry1 = int(ys.min()), int(ys.max())
        bw, bh = max(1, rx1 - rx0 + 1), max(1, ry1 - ry0 + 1)
        draw_crop = edges_raw[ry0:ry1 + 1, rx0:rx1 + 1]

        # Normalize drawing edges into canvas_size × canvas_size preserving aspect ratio
        pad = int(canvas_size * 0.08)
        usable = canvas_size - 2 * pad
        d_scale = usable / float(max(bw, bh))
        dw, dh = max(1, int(round(bw * d_scale))), max(1, int(round(bh * d_scale)))
        draw_res = cv2.resize(draw_crop, (dw, dh), interpolation=cv2.INTER_AREA)
        draw_bin = (draw_res > 20).astype(np.uint8) * 255
        d_canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
        dox, doy = (canvas_size - dw) // 2, (canvas_size - dh) // 2
        d_canvas[doy:doy + dh, dox:dox + dw] = draw_bin

        # Project actual 3D B-Rep edge segments orthographically into same normalized canvas
        raw_edges = cad_result.get("mesh", {}).get("edges") or []
        if len(raw_edges) < 6:
            return out
        segs = np.array(raw_edges, dtype=np.float64).reshape(-1, 2, 3)
        au, av = proj_axes
        u_vals = segs[:, :, au]
        v_vals = segs[:, :, av]
        umin, umax = float(u_vals.min()), float(u_vals.max())
        vmin, vmax = float(v_vals.min()), float(v_vals.max())
        span_mm = max(umax - umin, vmax - vmin, 1e-3)
        m_scale = usable / span_mm
        mox = (canvas_size - (umax - umin) * m_scale) / 2.0
        moy = (canvas_size - (vmax - vmin) * m_scale) / 2.0

        m_canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
        for p0, p1 in segs:
            x_a = int(round((p0[au] - umin) * m_scale + mox))
            y_a = int(round((vmax - p0[av]) * m_scale + moy))
            x_b = int(round((p1[au] - umin) * m_scale + mox))
            y_b = int(round((vmax - p1[av]) * m_scale + moy))
            cv2.line(m_canvas, (x_a, y_a), (x_b, y_b), 255, 1)

        if np.count_nonzero(m_canvas) < 20 or np.count_nonzero(d_canvas) < 20:
            return out

        # Euclidean distance fields (in canvas pixels -> converted to real mm via m_scale!)
        dt_to_draw = cv2.distanceTransform(255 - d_canvas, cv2.DIST_L2, 5)
        dt_to_model = cv2.distanceTransform(255 - m_canvas, cv2.DIST_L2, 5)
        m_to_d_px = dt_to_draw[m_canvas > 0]
        d_to_m_px = dt_to_model[d_canvas > 0]

        mm_per_canvas_px = 1.0 / m_scale
        mean_dev_mm = float(np.mean(m_to_d_px)) * mm_per_canvas_px
        p95_dev_mm = float(np.percentile(m_to_d_px, 95)) * mm_per_canvas_px
        tol_px = max(4.0, canvas_size * 0.032)
        draw_cov = float(np.mean(d_to_m_px <= tol_px)) * 100.0
        model_prec = float(np.mean(m_to_d_px <= tol_px)) * 100.0

        return {
            "available": True,
            "mean_contour_deviation_mm": round(mean_dev_mm, 2),
            "p95_contour_deviation_mm": round(p95_dev_mm, 2),
            "drawing_edge_coverage_pct": round(draw_cov, 1),
            "model_edge_precision_pct": round(model_prec, 1),
            "note": "Geometric Euclidean Chamfer distance on projected B-Rep edges vs drawing Canny edges (separate from explicit dimension errors).",
        }
    except Exception as exc:
        logger.debug("Geometric edge deviation skipped: %s", exc)
        return out


def generate_validation_report(
    filename: str,
    analysis: Dict[str, Any],
    dimensions: List[Dict[str, Any]],
    parameters: Dict[str, Any],
    cad_result: Dict[str, Any],
    part: Any = None,
    original_image_path: Optional[Path] = None,
    view_bounds_map: Optional[Dict[str, Dict[str, Any]]] = None,
    out_verification_path: Optional[Path] = None,
    critic_verdict: Optional[str] = None,
    iteration: int = 1,
) -> Dict[str, Any]:
    """Compare reconstructed B-Rep solid against extracted drawing dimensions & orthographic/section projections.

    Never marks a model VERIFIED simply because OpenCASCADE reports a valid solid!
    """
    props = cad_result.get("properties", {})
    bb = props.get("bounding_box", {})
    size_x = float(bb.get("size_x", 0.0))
    size_y = float(bb.get("size_y", 0.0))
    size_z = float(bb.get("size_z", 0.0))

    target_l = float(parameters.get("length", size_x))
    target_w = float(parameters.get("width", size_y))
    target_h = float(parameters.get("height", size_z))
    part_type = parameters.get("part_type", "plate_with_holes")

    comparisons: List[Dict[str, Any]] = []
    discrepancies: List[str] = []

    if part_type == "cylinder_flange":
        od = float(parameters.get("outer_diameter", size_x))
        diff = abs(size_x - od)
        comparisons.append({
            "parameter": "Outer Diameter",
            "expected_mm": round(od, 3),
            "actual_mm": round(size_x, 3),
            "delta_mm": round(diff, 3),
            "status": "pass" if diff <= 0.1 else "warn",
        })
        if diff > 0.1:
            discrepancies.append(f"Outer diameter deviates by {diff:.3f} mm.")
    else:
        for label, exp, act in [
            ("Length (X)", target_l, size_x),
            ("Width (Y)", target_w, size_y),
            ("Height (Z)", target_h, size_z),
        ]:
            diff = abs(act - exp)
            ok = diff <= 0.5 or (part_type in ("stepped_block", "l_bracket") and label == "Height (Z)")
            comparisons.append({
                "parameter": label,
                "expected_mm": round(exp, 3),
                "actual_mm": round(act, 3),
                "delta_mm": round(diff, 3),
                "status": "pass" if ok else "info",
            })

    assumptions: List[str] = []
    if analysis.get("view_count", 1) == 1:
        assumptions.append("Single orthographic view provided; third dimension uses user-verified thickness/height.")
    if not dimensions:
        assumptions.append("No explicit annotation text detected; reconstruction driven directly by user-confirmed parameters.")
    if parameters.get("hole_pattern_type") not in (None, "none"):
        assumptions.append(
            f"Applied {parameters.get('hole_pattern_count')}× Ø{parameters.get('hole_pattern_diameter')} mm {parameters.get('hole_pattern_type')} hole pattern."
        )

    is_valid = bool(props.get("is_valid_solid", False))
    missing_info = list(analysis.get("missing_info", []))
    checks: Dict[str, Any] = {}
    geo_edge_metrics: Dict[str, Any] = {}
    accuracy_status = "NEEDS_CORRECTION"
    verification_status = "PARTIALLY VERIFIED"
    verif_image_path = None
    feature_verification = None
    verified_blockers: List[str] = []
    fdg = parameters.get("feature_dim_graph") or analysis.get("feature_dim_graph")

    if part is not None and out_verification_path is not None:
        from app.services.cad_verifier import verify_cad_against_drawing

        vb = dict(view_bounds_map or {})
        front_b = vb.get("front")
        verif = verify_cad_against_drawing(
            part=part,
            cad_result=cad_result,
            original_image_path=original_image_path,
            explicit_dims=dimensions,
            front_view_bounds=front_b,
            out_image_path=out_verification_path,
            title=str(parameters.get("part_name") or filename),
            section_plane="YZ",
            iteration=iteration,
            critic_verdict=critic_verdict,
            missing_dimensions=missing_info,
            view_bounds_map=vb,
            feature_dim_graph=fdg,
        )
        checks = verif["checks"]
        verif_image_path = verif["verification_image_path"]
        accuracy_status = verif["accuracy_status"]
        verification_status = verif.get("verification_status", "PARTIALLY VERIFIED")
        feature_verification = verif.get("feature_verification")
        verified_blockers = list(verif.get("verified_blockers") or [])
        failed_features = list(verif.get("failed_features") or [])
        fallback_flags = list(analysis.get("fallback_flags") or []) + list(parameters.get("_fallback_flags") or []) + list(verif.get("fallback_flags") or [])
        unconsumed_callouts = list(verif.get("unconsumed_callouts") or [])
        orphan_features = list(verif.get("orphan_features") or [])
        for md in (verif.get("missing_dimensions") or []):
            if md not in missing_info:
                missing_info.append(md)
        for ff in failed_features:
            discrepancies.append(f"FAILED_FEATURE {ff.get('id')}: {ff.get('name')} ({ff.get('error')})")

        # Geometric Euclidean Chamfer contour comparison per orthographic view (separate from dim checks!)
        for vname, axes in (("front", (0, 2)), ("top", (0, 1)), ("side", (1, 2))):
            if vname in vb:
                geo_edge_metrics[vname] = compute_geometric_edge_deviation(
                    original_image_path=original_image_path,
                    view_bounds=vb[vname],
                    cad_result=cad_result,
                    proj_axes=axes,
                )

        if checks.get("CHECK_E_DIMENSIONS", {}).get("checks"):
            comparisons = checks["CHECK_E_DIMENSIONS"]["checks"]
        for iss in checks.get("CHECK_F_SOLID_INTEGRITY", {}).get("issues", []):
            discrepancies.append(iss)
        for chk in checks.get("CHECK_E_DIMENSIONS", {}).get("checks", []):
            if chk.get("status") == "FAIL":
                discrepancies.append(
                    f"{chk['parameter']}: expected {chk['expected_mm']} mm vs actual {chk['actual_mm']} mm (Δ={chk['delta_mm']} mm)"
                )
        for mm in (feature_verification or {}).get("mismatches", []):
            if mm.get("message") and mm["message"] not in discrepancies:
                discrepancies.append(mm["message"])

        # Tighten status honestly when critical info is missing, cuts failed, or fallback was used.
        # Phase 12: hard check FAIL + missing info -> NEEDS CLARIFICATION
        # (export still blocked); FAILED is reserved for geometry
        # impossibility (invalid B-Rep / no solid / failed feature) or a
        # hard FAIL with complete information. CHECK_A FAIL alone never
        # maps to FAILED here either; it only blocks VERIFIED upstream.
        from app.services.cad_verifier import geometry_is_impossible

        # Phase 15: an invalid-topology B-Rep that still contains a
        # usable solid (solid_count >= 1, volume > 0) is NOT geometry
        # impossibility — the part geometry is possible; the builder
        # produced bad topology, typically with drawing information
        # still outstanding (unmodeled companion features etc.). With
        # info outstanding that is NEEDS CLARIFICATION (export still
        # blocked: verdict is not VERIFIED and no B-Rep is saved for
        # an invalid solid); with complete information the hard-FAIL
        # branch below still maps it to FAILED. Impossibility is
        # reserved for no usable solid at all (zero solids / zero
        # volume) or a failed feature operation.
        _integ = checks.get("CHECK_F_SOLID_INTEGRITY", {}) or {}
        _vol = _integ.get("volume_mm3")
        if _vol is None:
            _vol = props.get("volume_mm3")
        _solids = _integ.get("solid_count")
        if _solids is None:
            _solids = props.get("solid_count")
        _usable_solid = bool(
            isinstance(_solids, (int, float)) and _solids >= 1
            and isinstance(_vol, (int, float)) and float(_vol) > 0.01
        )
        if _usable_solid and not failed_features:
            geometry_impossible = False
        else:
            geometry_impossible = (not is_valid) or geometry_is_impossible(
                _integ, failed_features
            )
        hard_fail = (
            checks.get("CHECK_F_SOLID_INTEGRITY", {}).get("status") != "PASS"
            or failed_features
            or checks.get("CHECK_E_DIMENSIONS", {}).get("failed_count", 0) > 0
        )
        # Internal legacy-binding note blocks VERIFIED but does not excuse
        # a hard FAIL; only genuine drawing-information gaps downgrade it.
        info_missing = [
            m for m in missing_info
            if not str(m).startswith("Feature-to-dimension graph missing")
        ]
        if hard_fail and info_missing and not geometry_impossible:
            accuracy_status = "INSUFFICIENT_INFO"
            verification_status = "NEEDS CLARIFICATION"
            discrepancies.append(
                "Verdict NEEDS CLARIFICATION (not FAILED): hard check failure with "
                f"missing information outstanding: {'; '.join(str(m) for m in info_missing)}"
            )
        elif hard_fail:
            accuracy_status = "NEEDS_CORRECTION"
            verification_status = "FAILED"
        elif missing_info and accuracy_status != "VERIFIED":
            accuracy_status = "INSUFFICIENT_INFO"
            verification_status = "NEEDS CLARIFICATION"
        elif fallback_flags and verification_status == "VERIFIED":
            verification_status = "PARTIALLY VERIFIED"
        elif verification_status == "VERIFIED" and (unconsumed_callouts or orphan_features or missing_info):
            verification_status = "NEEDS CLARIFICATION" if missing_info else "PARTIALLY VERIFIED"

    else:
        failed_features = [
            {"id": ft.get("id"), "name": ft.get("name"), "type": ft.get("type"), "error": ft.get("error")}
            for ft in (cad_result.get("feature_tree") or [])
            if str(ft.get("status") or "").lower() == "failed"
        ]
        fallback_flags = list(analysis.get("fallback_flags") or []) + list(parameters.get("_fallback_flags") or [])
        unconsumed_callouts = []
        orphan_features = []
        accuracy_status = "INSUFFICIENT_INFO" if (missing_info or not dimensions) else "NEEDS_CORRECTION"
        # No verifier ran: FAILED only for impossibility (no usable
        # solid / failed feature) or an invalid solid with complete
        # information; missing info alone is NEEDS CLARIFICATION.
        # Phase 15: invalid topology with a usable solid + info
        # outstanding clarifies instead of failing (see above).
        _vol = props.get("volume_mm3")
        _solids = props.get("solid_count")
        _usable_solid = bool(
            isinstance(_solids, (int, float)) and _solids >= 1
            and isinstance(_vol, (int, float)) and float(_vol) > 0.01
        )
        geometry_impossible = bool(failed_features) or (
            not is_valid and not _usable_solid)
        if geometry_impossible or (not is_valid and not missing_info
                                   and dimensions):
            verification_status = "FAILED"
        elif missing_info or not dimensions:
            verification_status = "NEEDS CLARIFICATION"
        else:
            verification_status = "PARTIALLY VERIFIED"

    # Phase 9/12: suspect dims / unselected variant / unselected part / any
    # missing_info (e.g. unconfirmed unit conflict) mean information is
    # missing, not that geometry is proven wrong:
    # FAILED -> NEEDS CLARIFICATION (export still blocked), unless the
    # geometry itself is impossible (invalid B-Rep / failed feature).
    _needs_info = bool(
        any(
            not str(m).startswith("Feature-to-dimension graph missing")
            for m in missing_info
        )
        or analysis.get("suspect_dimensions")
        or (analysis.get("parametric") and not analysis.get("selected_variant"))
        or (analysis.get("multipart") and not analysis.get("selected_part"))
    )
    if _needs_info and verification_status == "FAILED" and not geometry_impossible:
        verification_status = "NEEDS CLARIFICATION"
        accuracy_status = "INSUFFICIENT_INFO"

    # Phase 4 Step 3: Non-empty unclassified callouts strictly block VERIFIED (never silently drop!)
    non_geo_callouts = list(analysis.get("non_geometric_callouts") or [])
    unclassified_callouts = list(analysis.get("unclassified_callouts") or [])
    # Phase 23: an unclassified token whose text is a dimension
    # consumed by a buildable bound candidate (e.g. section-view
    # keyway floor height duplicating the radial ordinate) is
    # resolved evidence, not dropped -- only when EVERY
    # unclassified text was consumed as a bound dimension.
    _consumed_raws = {
        str(r) for r in (
            (parameters.get("feature_graph") or {}).get(
                "bound_dimension_raws") or [])}
    if unclassified_callouts and _consumed_raws and all(
            str(u.get("text") or "").strip() in _consumed_raws
            for u in unclassified_callouts
            if isinstance(u, dict)):
        unclassified_callouts = []
    if unclassified_callouts and verification_status == "VERIFIED":
        verification_status = "NEEDS CLARIFICATION"

    # Honest confidence (never claims 100% accuracy just because solid is valid!)
    base_conf = float(analysis.get("confidence_score", 0.65))
    if verification_status == "VERIFIED":
        base_conf = min(0.95, max(base_conf, 0.85))
    elif verification_status == "NEEDS CLARIFICATION":
        base_conf = min(base_conf, 0.60)
    elif verification_status == "FAILED":
        base_conf = min(base_conf, 0.45)
    else:
        base_conf = min(base_conf, 0.72)
    if not is_valid:
        base_conf = max(0.1, base_conf - 0.4)

    from app.services.drawing_ir import classify_error_taxonomy
    drawing_ir = analysis.get("drawing_ir")
    error_taxonomy = classify_error_taxonomy(
        checks=checks,
        feature_verification=feature_verification,
        drawing_ir=drawing_ir,
        rec_part_type=parameters.get("part_type"),
    )
    has_crit_tax = any(e.get("severity") == "critical" for e in error_taxonomy)
    # Critical taxonomy (e.g. disconnected bodies) must not re-force FAILED
    # over a NEEDS CLARIFICATION verdict when information is outstanding
    # and the geometry is possible (Phase 12).
    if has_crit_tax and (geometry_impossible or not _needs_info):
        accuracy_status = "NEEDS_CORRECTION"
        verification_status = "FAILED"

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_filename": filename,
        "kernel": cad_result.get("kernel", "build123d / OpenCASCADE (OCP)"),
        "is_valid_solid": is_valid,
        "accuracy_status": accuracy_status,
        "verification_status": verification_status,
        "confidence_score": round(base_conf, 2),
        "evidence_level": "High" if (verification_status == "VERIFIED" and base_conf >= 0.80) else ("Moderate" if (verification_status == "PARTIALLY VERIFIED" and base_conf >= 0.55) else "Low"),
        "confidence_note": "Uncalibrated heuristic evidence index — rely on verification_status and dimensional checks, not this score as a percentage.",
        "extracted_dimension_count": len(dimensions),
        "recognised_features": [f["name"] for f in cad_result.get("feature_tree", [])],
        "missing_information": missing_info,
        "warnings": analysis.get("warnings", []),
        "inconsistencies": analysis.get("inconsistencies", []),
        "assumptions": assumptions,
        "discrepancies": discrepancies,
        "error_taxonomy": error_taxonomy,
        "failed_features": failed_features,
        "fallback_flags": fallback_flags,
        "unconsumed_callouts": unconsumed_callouts,
        "orphan_features": orphan_features,
        "non_geometric_callouts": non_geo_callouts,
        "unclassified_callouts": unclassified_callouts,
        "units_converted_from": analysis.get("units_converted_from"),
        "is_assembly": bool(analysis.get("is_assembly")),
        "dimensional_checks": comparisons,
        "feature_verification": feature_verification,
        "verified_blockers": verified_blockers,
        "geometric_edge_metrics": geo_edge_metrics,
        "checks": checks,
        "verification_image_path": verif_image_path,
        "solid_properties": props,
    }


def reconstruct_and_revalidate_multiview(
    spec_dict: Dict[str, Any],
    filename: str,
    analysis: Dict[str, Any],
    dimensions: List[Dict[str, Any]],
    original_image_path: Optional[Path],
    view_bounds_map: Dict[str, Dict[str, Any]],
    out_verification_path: Path,
    max_iterations: int = 6,
) -> Tuple[Any, Dict[str, Any], Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Deterministic offline discrepancy-driven multi-view reconstruction & revalidation loop.

    Builds solid -> generates Front/Top/Side/Section projections & geometric edge/dimension checks ->
    applies targeted corrections for concrete detected discrepancies -> revalidates -> keeps best!
    """
    from app.schemas import ParametricModelSpec
    from app.services.cad_engine import generate_cad_result

    cur_spec_dict = copy.deepcopy(spec_dict)
    history: List[Dict[str, Any]] = []
    best_rank: Optional[Tuple[int, int, int, float]] = None
    best_bundle: Optional[Tuple[Any, Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = None

    tmp_png = out_verification_path.with_name(f"{out_verification_path.stem}_iter_tmp.png")
    exp_diams = sorted({
        float(d["value"]) * (25.4 if d.get("unit") == "in" else 1.0)
        for d in dimensions
        if d.get("kind") == "diameter" and float(d.get("confidence", 0.8)) >= 0.55 and 1.0 <= float(d.get("value", 0)) <= 5000.0
    })

    for it in range(1, max(1, max_iterations) + 1):
        spec = ParametricModelSpec(**cur_spec_dict)
        part, cad_result = generate_cad_result(spec)
        report = generate_validation_report(
            filename=filename,
            analysis=analysis,
            dimensions=dimensions,
            parameters=spec.model_dump(),
            cad_result=cad_result,
            part=part,
            original_image_path=original_image_path,
            view_bounds_map=view_bounds_map,
            out_verification_path=tmp_png,
            critic_verdict=None,
            iteration=it,
        )

        integ = report["checks"].get("CHECK_F_SOLID_INTEGRITY", {})
        dimc = report["checks"].get("CHECK_E_DIMENSIONS", {})
        sec = report["checks"].get("CHECK_D_SECTION_CUT", {})
        front_geo = report.get("geometric_edge_metrics", {}).get("front", {})
        dev_val = float(front_geo.get("mean_contour_deviation_mm") or 999.0)
        dim_fail = int(dimc.get("failed_count", 0))
        integ_ok = 0 if integ.get("status") == "PASS" else 1
        rank = (integ_ok, dim_fail, 0 if sec.get("status") == "PASS" else 1, dev_val)

        if best_rank is None or rank < best_rank:
            best_rank = rank
            if tmp_png.exists():
                out_verification_path.write_bytes(tmp_png.read_bytes())
            best_report = copy.deepcopy(report)
            best_report["verification_image_path"] = str(out_verification_path)
            best_bundle = (part, cad_result, best_report, copy.deepcopy(cur_spec_dict))

        actions: List[str] = []
        fg = cur_spec_dict.setdefault("feature_graph", {})

        # Targeted Correction 1: Fuse disconnected solids (solid_count > 1)
        if integ.get("solid_count", 1) > 1 and isinstance(fg.get("base_plate"), dict):
            old_ov = float(fg["base_plate"].get("barrel_overlap", 4.0))
            fg["base_plate"]["barrel_overlap"] = round(old_ov + 6.0, 1)
            actions.append(f"Increased base barrel_overlap {old_ov} -> {fg['base_plate']['barrel_overlap']} mm to fuse disconnected solids.")

        # Targeted Correction 2: Missing internal cavity ONLY when explicit bore/inner/thru Ø callout exists!
        # Never treat the smaller outer step of a solid stepped shaft (e.g. Ø25/Ø20) as a hollow bore!
        has_explicit_inner = (
            float(cur_spec_dict.get("inner_diameter", 0.0) or 0.0) > 0.2
            or any(
                d.get("kind") == "inner_diameter"
                or any(k in str(d.get("raw_text") or d.get("label") or "").lower() for k in ("bore", "inner", "thru", "through", "i.d"))
                for d in (dimensions or [])
            )
        )
        segs_cur = list(fg.get("revolve_segments") or [])
        min_seg_od = min((float(s.get("r_out", 0.0)) * 2.0 for s in segs_cur if float(s.get("r_out", 0.0)) > 0), default=0.0)
        if has_explicit_inner and exp_diams and len(exp_diams) >= 2 and not sec.get("has_internal_cavity", False):
            inner_target = exp_diams[0]
            if (min_seg_od == 0.0 or inner_target < min_seg_od - 1.5) and float(fg.get("forced_bore_mm", 0.0)) < inner_target - 0.5:
                fg["forced_bore_mm"] = round(inner_target, 2)
                actions.append(f"Added through-bore cut Ø{inner_target:g} mm to match explicit internal diameter callout.")

        # Targeted Correction 3: Snap failing explicit diameter checks onto nearest revolve segment
        segs = fg.get("revolve_segments")
        if isinstance(segs, list) and segs and dim_fail > 0:
            for chk in dimc.get("checks", []):
                if chk.get("status") == "FAIL" and chk.get("kind") == "diameter":
                    target_d = float(chk["expected_mm"])
                    target_r = target_d / 2.0
                    # Find closest outer or inner radius across segments
                    best_ref = None
                    best_delta = 1e9
                    for s_i, s in enumerate(segs):
                        for rk in ("r_out", "r_in"):
                            cur_r = float(s.get(rk, 0.0))
                            if rk == "r_in" and cur_r <= 0.5:
                                continue
                            d_r = abs(cur_r - target_r)
                            if d_r < best_delta and d_r <= max(18.0, target_r * 0.35):
                                best_delta = d_r
                                best_ref = (s_i, rk, cur_r)
                    if best_ref is not None:
                        s_i, rk, cur_r = best_ref
                        segs[s_i][rk] = round(target_r, 2)
                        if segs[s_i]["r_in"] >= segs[s_i]["r_out"] - 1.5:
                            segs[s_i]["r_in"] = max(0.0, segs[s_i]["r_out"] - 3.0)
                        actions.append(f"Snapped revolve step {s_i}.{rk} from {cur_r*2:.1f} to explicit Ø{target_d:g} mm.")

        # Targeted Correction 4: Snap overall bbox extents to explicit failing overall dimensions
        if dim_fail > 0:
            bb = cad_result["properties"]["bounding_box"]
            for chk in dimc.get("checks", []):
                if chk.get("status") == "FAIL" and chk.get("kind") in ("length", "width", "height"):
                    exp_v = float(chk["expected_mm"])
                    if chk["kind"] == "height" and isinstance(fg.get("base_plate"), dict):
                        cur_drop = float(fg["base_plate"].get("center_to_bottom_z", 100.0))
                        new_drop = round(max(10.0, cur_drop + (exp_v - float(bb["size_z"]))), 2)
                        if abs(new_drop - cur_drop) > 0.3:
                            fg["base_plate"]["center_to_bottom_z"] = new_drop
                            cur_spec_dict["height"] = exp_v
                            actions.append(f"Adjusted base drop {cur_drop:.1f} -> {new_drop:.1f} mm to hit height {exp_v:g} mm.")
                    elif chk["kind"] == "length" and isinstance(fg.get("base_plate"), dict):
                        old_w = float(fg["base_plate"].get("width_x", cur_spec_dict["length"]))
                        if abs(exp_v - old_w) > 0.3:
                            fg["base_plate"]["width_x"] = exp_v
                            cur_spec_dict["length"] = exp_v
                            actions.append(f"Adjusted base width_x {old_w:.1f} -> {exp_v:g} mm.")
                    elif chk["kind"] == "width" and isinstance(fg.get("base_plate"), dict):
                        old_d = float(fg["base_plate"].get("depth_y", cur_spec_dict["width"]))
                        if abs(exp_v - old_d) > 0.3:
                            fg["base_plate"]["depth_y"] = exp_v
                            cur_spec_dict["width"] = exp_v
                            actions.append(f"Adjusted base depth_y {old_d:.1f} -> {exp_v:g} mm.")

        # Targeted Correction 5: Structured feature-to-dimension mismatches (plates, holes, slots, steps, envelopes!)
        fv = report.get("feature_verification") or {}
        for mm in fv.get("mismatches", []):
            code = mm.get("code", "")
            fid = str(mm.get("feature_id", ""))
            exp_v = float(mm.get("expected_mm", 0.0) or 0.0)
            if code == "LENGTH_ERROR" and exp_v > 0.5:
                old = float(cur_spec_dict.get("length", 0.0))
                if abs(exp_v - old) > 0.25:
                    cur_spec_dict["length"] = round(exp_v, 3)
                    if isinstance(fg.get("base_plate"), dict):
                        fg["base_plate"]["width_x"] = round(exp_v, 3)
                    actions.append(f"Corrected envelope length {old:.2f} -> {exp_v:.2f} mm ({fid}).")
            elif code == "WIDTH_ERROR" and exp_v > 0.5:
                old = float(cur_spec_dict.get("width", 0.0))
                if abs(exp_v - old) > 0.25:
                    cur_spec_dict["width"] = round(exp_v, 3)
                    if isinstance(fg.get("base_plate"), dict):
                        fg["base_plate"]["depth_y"] = round(exp_v, 3)
                    actions.append(f"Corrected envelope width {old:.2f} -> {exp_v:.2f} mm ({fid}).")
            elif code == "HEIGHT_ERROR" and exp_v > 0.5:
                old = float(cur_spec_dict.get("height", 0.0))
                if abs(exp_v - old) > 0.25:
                    cur_spec_dict["height"] = round(exp_v, 3)
                    actions.append(f"Corrected envelope height {old:.2f} -> {exp_v:.2f} mm ({fid}).")
            elif code in ("HOLE_DIAMETER_ERROR", "BORE_DIAMETER_ERROR") and exp_v > 0.2:
                # Update matching hole or central bore directly
                for h in cur_spec_dict.get("holes", []):
                    if h.get("id") == fid:
                        old_d = float(h.get("diameter", 0.0))
                        if abs(exp_v - old_d) > 0.2:
                            h["diameter"] = round(exp_v, 3)
                            actions.append(f"Corrected hole '{fid}' Ø {old_d:.2f} -> {exp_v:.2f} mm.")
                if fid == "central_bore" and cur_spec_dict.get("part_type") in ("cylinder_flange",):
                    old_d = float(cur_spec_dict.get("inner_diameter", 0.0))
                    if abs(exp_v - old_d) > 0.2:
                        cur_spec_dict["inner_diameter"] = round(exp_v, 3)
                        actions.append(f"Corrected central bore Ø {old_d:.2f} -> {exp_v:.2f} mm.")
            elif code == "HOLE_POSITION_ERROR":
                # Snap hole position from feature_dim_graph definition
                fdg_feats = (cur_spec_dict.get("feature_dim_graph") or analysis.get("feature_dim_graph") or {}).get("features", [])
                target_f = next((f for f in fdg_feats if f.get("id") == fid), None)
                if target_f and target_f.get("position_mm"):
                    px, py = float(target_f["position_mm"][0]), float(target_f["position_mm"][1])
                    for h in cur_spec_dict.get("holes", []):
                        if h.get("id") == fid and (abs(float(h.get("x", 0)) - px) > 0.25 or abs(float(h.get("y", 0)) - py) > 0.25):
                            h["x"], h["y"] = round(px, 3), round(py, 3)
                            actions.append(f"Repositioned hole '{fid}' to ({px:.2f}, {py:.2f}) mm.")
            elif code == "BORE_MISSING" and exp_v > 0.5:
                if float(fg.get("forced_bore_mm", 0.0)) < exp_v - 0.3:
                    fg["forced_bore_mm"] = round(exp_v, 3)
                    actions.append(f"Added missing bore Ø{exp_v:.2f} mm ({fid}).")
            elif code == "SLOT_MISSING":
                fdg_feats = (cur_spec_dict.get("feature_dim_graph") or analysis.get("feature_dim_graph") or {}).get("features", [])
                target_f = next((f for f in fdg_feats if f.get("id") == fid), None)
                if target_f and not any(s.get("id") == fid for s in cur_spec_dict.get("slots", [])):
                    sp_pos = target_f.get("position_mm") or [0.0, 0.0, 0.0]
                    sp_p = target_f.get("params") or {}
                    cur_spec_dict.setdefault("slots", []).append({
                        "id": fid,
                        "label": fid,
                        "x": float(sp_pos[0]),
                        "y": float(sp_pos[1]),
                        "length": float(sp_p.get("length_mm", 20.0)),
                        "width": float(sp_p.get("width_mm", 8.0)),
                        "depth": sp_p.get("depth_mm"),
                    })
                    actions.append(f"Added missing slot '{fid}'.")

        history.append({
            "iteration": it,
            "accuracy_status": report["accuracy_status"],
            "solid_count": integ.get("solid_count", 1),
            "solid_valid": bool(integ.get("is_valid_solid")) and bool(integ.get("brep_check_valid")),
            "volume_mm3": integ.get("volume_mm3", 0.0),
            "bbox_mm": [
                cad_result["properties"]["bounding_box"]["size_x"],
                cad_result["properties"]["bounding_box"]["size_y"],
                cad_result["properties"]["bounding_box"]["size_z"],
            ],
            "section_area_mm2": sec.get("section_area_mm2", 0.0),
            "has_internal_cavity": bool(sec.get("has_internal_cavity", False)),
            "dim_failed": dim_fail,
            "front_mean_edge_dev_mm": front_geo.get("mean_contour_deviation_mm"),
            "front_edge_coverage_pct": front_geo.get("drawing_edge_coverage_pct"),
            "actions": actions,
        })

        if not actions:
            break

    try:
        tmp_png.unlink(missing_ok=True)
    except Exception as exc:
        logger.debug("Temp verification PNG cleanup skipped: %s", exc)

    assert best_bundle is not None
    return (*best_bundle, history)
