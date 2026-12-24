"""Validation and reconstruction report generator."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List


def generate_validation_report(
    filename: str,
    analysis: Dict[str, Any],
    dimensions: List[Dict[str, Any]],
    parameters: Dict[str, Any],
    cad_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare reconstructed B-Rep solid against extracted drawing dimensions."""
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
            ok = diff <= 0.15 or (part_type in ("stepped_block", "l_bracket") and label == "Height (Z)")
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
    if parameters.get("hole_pattern_type") != "none":
        assumptions.append(
            f"Applied {parameters.get('hole_pattern_count')}× Ø{parameters.get('hole_pattern_diameter')} mm {parameters.get('hole_pattern_type')} hole pattern."
        )

    is_valid = bool(props.get("is_valid_solid", False))
    base_conf = float(analysis.get("confidence_score", 0.7))
    verified_count = sum(1 for d in dimensions if d.get("verified"))
    if dimensions:
        base_conf = min(0.99, base_conf + 0.08 * (verified_count / max(1, len(dimensions))))
    if not is_valid:
        base_conf = max(0.1, base_conf - 0.4)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_filename": filename,
        "kernel": cad_result.get("kernel", "build123d / OpenCASCADE (OCP)"),
        "is_valid_solid": is_valid,
        "confidence_score": round(base_conf, 2),
        "extracted_dimension_count": len(dimensions),
        "recognised_features": [f["name"] for f in cad_result.get("feature_tree", [])],
        "missing_information": analysis.get("missing_info", []),
        "warnings": analysis.get("warnings", []),
        "inconsistencies": analysis.get("inconsistencies", []),
        "assumptions": assumptions,
        "discrepancies": discrepancies,
        "dimensional_checks": comparisons,
        "solid_properties": props,
    }
