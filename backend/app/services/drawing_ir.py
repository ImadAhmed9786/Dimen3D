"""Universal Intermediate Representation (DrawingIR) & Evidence-Gated Reconstruction Strategy.

Every engineering drawing (vector DXF/SVG, PDF, or raster PNG/JPG scan) is converted into this
component-family-agnostic intermediate representation BEFORE any CAD solid is constructed.

Key invariants:
- Zero hardcoded part dimensions or benchmark lookup tables.
- Strict evidence gates prevent revolving asymmetric/prismatic drawings into fake cylinders.
- Every geometric feature links back to its source view(s), operation (add/subtract/modify),
  associated dimensions, confidence, and explicit-vs-inferred status.
- Error taxonomy classifies every post-generation discrepancy so the correction loop targets
  the real root cause rather than blindly regenerating.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def evaluate_revolve_evidence(
    has_circular_view: bool,
    has_companion_view: bool,
    has_true_periodic_hatch: bool,
    symmetry_score: float,
    aspect_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """Strict evidence gate deciding whether a drawing genuinely represents a revolved solid."""
    sym_ok = float(symmetry_score) >= 0.72
    reason_flags: List[str] = []
    if has_circular_view and has_companion_view:
        reason_flags.append("circular_view_paired_with_companion_profile")
    if has_true_periodic_hatch and sym_ok:
        reason_flags.append("periodic_parallel_section_hatch_with_symmetry")
    if not sym_ok:
        reason_flags.append(f"rejected_low_symmetry ({symmetry_score:.2f} < 0.72)")
    if not has_circular_view and not has_true_periodic_hatch:
        reason_flags.append("no_circular_view_and_no_periodic_section_hatch")

    # Never revolve unless BOTH geometry cues agree!
    justified = bool(
        (has_circular_view and has_companion_view)
        or (has_true_periodic_hatch and sym_ok)
    )
    return {
        "has_circular_view": bool(has_circular_view),
        "has_companion_view": bool(has_companion_view),
        "has_true_periodic_hatch": bool(has_true_periodic_hatch),
        "symmetry_score": round(float(symmetry_score), 3),
        "has_bilateral_symmetry": sym_ok,
        "is_revolve_justified": justified,
        "evidence_reasons": reason_flags,
    }


def decide_reconstruction_strategy(
    evidence: Dict[str, Any],
    has_non_rect_profile: bool,
    has_depth_constraint: bool,
    has_prismatic_envelope: bool,
    missing_info: List[str],
) -> Dict[str, str]:
    """Select CAD reconstruction strategy strictly from verified geometric evidence (never by part name!)."""
    if evidence.get("is_revolve_justified"):
        return {
            "strategy": "revolved_stepped",
            "reason": f"Evidence-verified revolve: {', '.join(evidence.get('evidence_reasons', []))}.",
        }
    if has_non_rect_profile and has_depth_constraint:
        return {
            "strategy": "extruded_profile",
            "reason": "Closed non-rectangular 2D contour paired with verified depth constraint (extrude + cuts).",
        }
    if has_prismatic_envelope and has_depth_constraint:
        return {
            "strategy": "prismatic_multifeature",
            "reason": "Orthogonal multi-view envelope with explicit depth (base extrude + additive/subtractive features).",
        }
    if not has_depth_constraint and (has_prismatic_envelope or has_non_rect_profile):
        return {
            "strategy": "insufficient_info",
            "reason": "2D contour found, but depth/thickness constraint is missing (no companion view or explicit thickness).",
        }
    if missing_info:
        return {
            "strategy": "insufficient_info",
            "reason": f"Insufficient drawing evidence: {missing_info[0]}",
        }
    return {
        "strategy": "prismatic_multifeature",
        "reason": "Conservative prismatic fallback — manual verification required.",
    }


def build_drawing_ir(
    source_type: str,
    projection: str,
    units: str,
    views: List[Dict[str, Any]],
    dimensions: List[Dict[str, Any]],
    features: List[Dict[str, Any]],
    evidence: Dict[str, Any],
    strategy_info: Dict[str, str],
    consistency: Dict[str, Any],
    missing_info: Optional[List[str]] = None,
    ambiguities: Optional[List[str]] = None,
    scale_mm_per_px: Optional[float] = None,
    scale_verified: bool = False,
) -> Dict[str, Any]:
    """Construct the canonical, component-independent DrawingIR JSON object."""
    ir_features: List[Dict[str, Any]] = []
    for f in features:
        ft = str(f.get("feature_type") or "unknown")
        # Classify additive vs subtractive vs modify explicitly
        if ft in ("through_hole", "blind_hole", "central_bore", "counterbore", "slot", "pocket", "bolt_circle", "shell_cavity"):
            op = "subtract"
        elif ft in ("fillet", "chamfer"):
            op = "modify"
        else:
            op = "add"
        ir_features.append({
            "id": str(f.get("id") or f"feat_{len(ir_features) + 1}"),
            "feature_type": ft,
            "operation": f.get("operation") or op,
            "position_mm": list(f.get("position_mm") or [0.0, 0.0, 0.0]),
            "orientation": list(f.get("orientation") or [0.0, 0.0, 1.0]),
            "dimensions": dict(f.get("params") or {}),
            "associated_dimensions": list(f.get("associated_dimensions") or []),
            "relationships": list(f.get("relationships") or []),
            "source_view": f.get("source_view") or "front",
            "explicit_or_inferred": f.get("explicit_or_inferred") or "inferred",
            "confidence": round(float(f.get("confidence", 0.75)), 2),
        })

    return {
        "schema_version": "1.0",
        "source_type": source_type,
        "projection": projection,
        "units": units,
        "scale_mm_per_px": round(float(scale_mm_per_px), 6) if scale_mm_per_px else None,
        "scale_verified": bool(scale_verified),
        "views": views,
        "view_count": len(views),
        "dimensions": dimensions,
        "features": ir_features,
        "evidence_gates": evidence,
        "reconstruction_strategy": strategy_info["strategy"],
        "strategy_reason": strategy_info["reason"],
        "consistency": consistency,
        "missing_info": list(missing_info or []),
        "ambiguities": list(ambiguities or []),
    }


def classify_error_taxonomy(
    checks: Dict[str, Any],
    feature_verification: Optional[Dict[str, Any]] = None,
    drawing_ir: Optional[Dict[str, Any]] = None,
    rec_part_type: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Map verification discrepancies into explicit engineering error categories."""
    errors: List[Dict[str, str]] = []

    integ = checks.get("CHECK_F_SOLID_INTEGRITY") or {}
    if integ.get("solid_count", 1) > 1:
        errors.append({
            "category": "EXTRA_GEOMETRY",
            "severity": "critical",
            "message": f"Disconnected multi-body solid ({integ['solid_count']} bodies; expected 1 connected part).",
        })
    if not integ.get("brep_check_valid", True) or not integ.get("is_valid_solid", True):
        errors.append({
            "category": "INVALID_SOLID",
            "severity": "critical",
            "message": "OpenCASCADE BRepCheck reported invalid topology.",
        })

    # Detect WRONG_FEATURE_TYPE: revolved solid built when DrawingIR proved revolve was NOT justified!
    if drawing_ir:
        ev = drawing_ir.get("evidence_gates") or {}
        if rec_part_type in ("revolved_housing", "revolved_vessel", "revolved_shaft") and not ev.get("is_revolve_justified", True):
            errors.append({
                "category": "WRONG_FEATURE_TYPE",
                "severity": "critical",
                "message": "Revolved solid generated without circular-view or periodic-hatch evidence.",
            })

    # Projection mismatches
    for check_key, view_lbl in (
        ("CHECK_A_FRONT_PROJECTION", "Front"),
        ("CHECK_B_SIDE_PROJECTION", "Side"),
        ("CHECK_C_TOP_PROJECTION", "Top"),
    ):
        vc = checks.get(check_key) or {}
        aligned = vc.get("aligned_comparison") if check_key == "CHECK_A_FRONT_PROJECTION" else vc
        if aligned and aligned.get("available"):
            iou = aligned.get("silhouette_iou")
            rot = aligned.get("best_rotation_deg", 0)
            if rot not in (0, None) and iou is not None and iou >= 0.65:
                errors.append({
                    "category": "WRONG_ORIENTATION",
                    "severity": "major",
                    "message": f"{view_lbl} projection best aligns after {rot}° rotation.",
                })
            if iou is not None and iou < 0.62:
                errors.append({
                    "category": "PROJECTION_MISMATCH",
                    "severity": "major",
                    "message": f"{view_lbl} silhouette IoU is {iou:.3f} (< 0.62 threshold).",
                })

    # Internal profile check (only for through central bores / shell cavities that must cross the center cut plane)
    sec = checks.get("CHECK_D_SECTION_CUT") or {}
    if drawing_ir and any(f.get("feature_type") in ("central_bore", "shell_cavity") for f in drawing_ir.get("features", [])):
        if sec.get("status") == "PASS" and not sec.get("has_internal_cavity", False):
            errors.append({
                "category": "WRONG_INTERNAL_PROFILE",
                "severity": "critical",
                "message": "DrawingIR contains an internal bore/cavity, but B-Rep section cut is solid.",
            })

    # Feature-level typed mismatches
    code_to_cat = {
        "BORE_MISSING": "MISSING_GEOMETRY",
        "HOLE_MISSING": "MISSING_GEOMETRY",
        "SLOT_MISSING": "MISSING_GEOMETRY",
        "HOLE_POSITION_ERROR": "WRONG_POSITION",
        "LENGTH_ERROR": "WRONG_DIMENSION",
        "WIDTH_ERROR": "WRONG_DIMENSION",
        "HEIGHT_ERROR": "WRONG_DIMENSION",
        "OUTER_DIAMETER_ERROR": "WRONG_DIMENSION",
        "STEP_DIAMETER_ERROR": "WRONG_DIMENSION",
        "HOLE_DIAMETER_ERROR": "WRONG_DIMENSION",
        "BORE_DIAMETER_ERROR": "WRONG_DIMENSION",
    }
    for mm in (feature_verification or {}).get("mismatches", []):
        cat = code_to_cat.get(str(mm.get("code", "")), "WRONG_DIMENSION")
        errors.append({
            "category": cat,
            "severity": str(mm.get("severity", "major")),
            "message": str(mm.get("message", "")),
        })

    return errors
