"""Phase 16 classification-evidence guard (honesty/UX).

User testing showed the failure mode this guards against: a complex
raster drawing classified ``plate_with_holes`` with a seeded envelope
and no modeled holes, built into a plain brick and presented in the
viewer as if it were the part.  The verdict was already NEEDS
CLARIFICATION and export was blocked server-side, but nothing in the
analysis/report/UI said "this solid is a placeholder", and
aspect-ratio auto-fill happily fabricated the missing thickness.

This module is a pure, generic evidence audit.  It never loosens any
gate; it only *adds* blockers when the classification evidence cannot
support the seeded spec:

1. Explicit diameter callouts exist but no circular feature (hole,
   bore, boss, bolt pattern, revolve segment) is modeled, on a part
   type whose builder would silently drop them (plate/block/...).
   A plate_with_holes spec with zero holes while the drawing calls
   out diameters is a contradiction, not a part.
2. The largest explicit linear dimension exceeds the modeled
   envelope by >50%.  A spacing/envelope dimension cannot be larger
   than the part; if the drawing says 540 and the spec says 120, the
   envelope binding is wrong, full stop.  (Diameter/radius/fillet
   callouts are excluded: a bolt-circle diameter can exceed a
   plate width legitimately in some orientations, and radii are
   not extents.)
3. A single detected view carrying dense geometry (>=200 line
   segments and >=8 circles) is almost certainly several views
   collapsed into one region; envelope roles cannot be trusted.
4. Many detected circles (>=12) with none modeled: circular
   outlines dominate the drawing but the feature tree has none.

Thresholds are deliberately conservative (safe-direction): firing
means NEEDS CLARIFICATION + placeholder labeling, never a wrong
VERIFIED.  Engineer confirmation of the full envelope (length,
width and height keys) clears rule 2; modeling circular features
(or confirming a holes/diameter key) clears rules 1/4.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

# Part types whose builders model circular features from diameter
# evidence themselves; diameter callouts are not "dropped" there.
_CIRCULAR_BUILDER_TYPES = {
    "cylinder_flange", "revolved_shaft", "revolved_housing",
    "revolved_vessel", "flanged_boss_bracket", "multiview_feature_graph",
    "custom_script",
}
_LINEAR_KINDS = {"unknown", "length", "width", "height", "hole_spacing",
                 "linear", "thickness", "wall_thickness", "hole_depth"}


def _mm(dim: Dict[str, Any]) -> Optional[float]:
    try:
        v = float(dim.get("value"))
    except (TypeError, ValueError):
        return None
    if v <= 0:
        return None
    if str(dim.get("unit") or "mm").lower() in ("in", "inch", '"'):
        v *= 25.4
    return v


def _modeled_circular_count(params: Dict[str, Any]) -> int:
    n = len(params.get("holes") or [])
    # Silhouette profile_holes are only cut by the custom_profile
    # builder; on a plate spec they are inert preview metadata and
    # must not masquerade as modeled holes (housing brick case).
    if str(params.get("part_type") or "") == "custom_profile":
        n += len(params.get("profile_holes") or [])
    if str(params.get("hole_pattern_type") or "none") != "none":
        n += int(params.get("hole_pattern_count") or 0)
    for op in params.get("operations") or []:
        if not isinstance(op, dict) or op.get("suppressed"):
            continue
        if op.get("op_type") in ("hole", "revolve_boss", "revolve_cut",
                                 "circular_pattern"):
            n += 1
        elif any(isinstance(e, dict) and e.get("kind") == "circle"
                 for e in op.get("entities") or []):
            n += 1
    fg = params.get("feature_graph") or {}
    if isinstance(fg, dict):
        n += len(fg.get("revolve_segments") or [])
        n += len(fg.get("bolt_patterns") or [])
        base = fg.get("base_plate") or {}
        if isinstance(base, dict) and base.get("enabled"):
            n += int(base.get("bolt_count") or 0)
    return n


def assess_classification_evidence(
    analysis: Optional[Dict[str, Any]],
    dims: Optional[List[Dict[str, Any]]],
    params: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Return {weak, reasons, question, metrics}. Pure; no I/O."""
    analysis = analysis or {}
    dims = dims or []
    params = params or {}
    part_type = str(params.get("part_type") or "")
    envelope = [float(params.get(k) or 0.0)
                for k in ("length", "width", "height")]
    envelope_max = max(envelope) if envelope else 0.0

    counts = analysis.get("counts") or {}
    lines = int(counts.get("lines") or 0)
    circles = int(counts.get("circles")
                  or analysis.get("circle_count") or 0)
    mv = analysis.get("multiview") or {}
    view_count = int(analysis.get("view_count")
                     or mv.get("view_count") or 0)

    diameters = sorted({
        round(v, 3) for d in dims
        if str(d.get("kind") or "") == "diameter"
        and float(d.get("confidence", 0.8) or 0) >= 0.45
        for v in [_mm(d)] if v is not None
    })
    linear_max = max(
        (v for d in dims
         if str(d.get("kind") or "unknown") in _LINEAR_KINDS
         and str(d.get("unit") or "mm").lower() != "deg"
         and float(d.get("confidence", 0.8) or 0) >= 0.45
         for v in [_mm(d)] if v is not None),
        default=0.0,
    )
    modeled = _modeled_circular_count(params)
    confirmed_keys = {
        str(e.get("key") or "")
        for e in analysis.get("engineer_confirmed") or []
        if isinstance(e, dict)
    }
    envelope_confirmed = {"length", "width", "height"} <= confirmed_keys
    holes_confirmed = bool(confirmed_keys & {"holes", "diameter",
                                             "hole_pattern"})

    reasons: List[str] = []
    # Assembly/weldment sheets (BOM / parts list / multi-part
    # detection) are not single parts: never brick them as a plate.
    _sheet = analysis.get("sheet_summary") or {}
    # Generic BOM-table evidence from OCR text (text-as-outlines PDFs
    # have no extractable text, but glyph OCR recovers the table):
    # a FINISH SIZE parts table, or an ITEM NO/DESCRIPTION table with
    # many drawing-number rows, is a weldment/assembly sheet.  A
    # single detail part has only the title-block item row.
    _texts = [str(t).upper() for t in analysis.get("raw_texts") or []]
    _joined = " | ".join(_texts)
    import re as _re
    _drg_rows = len(_re.findall(r"\b\d{3,}\s*[-–]\s*\d", _joined))
    _bom_table = (
        "FINISH SIZE" in _joined
        or ("ITEM" in _joined and "DESCRIPTION" in _joined
            and _drg_rows >= 4))
    if (analysis.get("multipart") or analysis.get("is_assembly")
            or _sheet.get("is_assembly") or _bom_table):
        reasons.append(
            "multi-part assembly/weldment sheet detected (parts "
            "list / BOM evidence) — route to PDF breakdown / "
            "individual detail drawings, not a single solid")
    if (part_type not in _CIRCULAR_BUILDER_TYPES and modeled == 0
            and diameters and not holes_confirmed
            and (len(diameters) >= 2 or circles >= 4
                 or part_type == "plate_with_holes")):
        reasons.append(
            "explicit diameter callout(s) "
            + ", ".join(f"Ø{d:g}" for d in diameters[:6])
            + " mm are not modeled as any hole/bore/boss feature")
    if (envelope_max > 0 and linear_max > 1.5 * envelope_max
            and linear_max - envelope_max > 1.0
            and not envelope_confirmed):
        reasons.append(
            f"largest explicit dimension {linear_max:g} mm exceeds the "
            f"modeled envelope ({envelope[0]:g}×{envelope[1]:g}×"
            f"{envelope[2]:g} mm) — envelope binding is inconsistent "
            "with the drawing")
    if view_count <= 1 and lines >= 200 and circles >= 8:
        reasons.append(
            f"only {view_count} view detected but the sheet carries "
            f"{lines} line segments and {circles} circles — views "
            "have likely collapsed into one region, so envelope "
            "roles are untrusted")
    if (circles >= 12 and modeled == 0 and not holes_confirmed
            and part_type not in _CIRCULAR_BUILDER_TYPES):
        reasons.append(
            f"{circles} circles detected but none are modeled in "
            "the feature tree")

    # Phase 29 catalog-class recognition: a seeded plate placeholder
    # on a sheet whose own text names a catalog class (flange unit,
    # pillow block, bushing/hub, shaft, bracket) is routed by that
    # class in the question instead of defaulting to a plate spec.
    # Recognition never builds anything; it names the precise
    # feature roles that remain unbound.
    _class_rules = [
        ("pillow_block", r"pillow\s*block|plummer|bearing\s*unit|"
         r"mounted\s*bearing|take[- ]?up"),
        ("flange_unit", r"flange\s*(unit|bearing|cartridge)|"
         r"square\s*flange|round\s*flange|oval\s*flange|"
         r"flanged\s*bearing"),
        ("hub_bushing", r"\b(bushing|hub|collar|coupling|qd\s*bushing)\b"),
        ("shaft", r"\b(shaft|guide\s*post|linear\s*shaft|"
         r"precision\s*shaft)\b"),
        ("bracket", r"\b(bracket|foot\s*mount|mounting\s*foot|"
         r"angle\s*bracket)\b"),
        ("flange", r"\bflange\b"),
        ("plate", r"\b(mounting\s*plate|base\s*plate|cover\s*plate|"
         r"plate)\b"),
    ]
    recognized_class = None
    for _cls, _pat in _class_rules:
        if _re.search(_pat, _joined, _re.IGNORECASE):
            recognized_class = _cls
            break
    _seeded_placeholder = (
        part_type == "plate_with_holes"
        and envelope == [100.0, 60.0, 12.0])
    if _seeded_placeholder and recognized_class not in (None, "plate"):
        reasons.append(
            f"sheet text recognizes a {recognized_class.replace('_', ' ')} "
            "catalog part, but no builder bound its geometry — the "
            "100\u00d760\u00d712 mm plate envelope is a seeded placeholder, "
            "not this part")
    weak = bool(reasons)
    question = ""
    if weak:
        question = (
            "Classification evidence is too weak to build this drawing "
            f"as {part_type or 'the seeded part type'} "
            f"({envelope[0]:g}×{envelope[1]:g}×{envelope[2]:g} mm): "
            + "; ".join(reasons)
            + ". Confirm the part type, the overall envelope "
            "(length × width × height) and which circular features "
            "exist — or upload a clearer/vector drawing. Until then "
            "the preview solid is an UNVERIFIED PLACEHOLDER, "
            "aspect-ratio auto-fill is blocked, and export is blocked."
        )
    return {
        "weak": weak,
        "reasons": reasons,
        "question": question,
        "metrics": {
            "part_type": part_type,
            "envelope_mm": envelope,
            "explicit_diameters_mm": diameters,
            "largest_linear_mm": linear_max,
            "modeled_circular_features": modeled,
            "detected_circles": circles,
            "detected_lines": lines,
            "view_count": view_count,
            "recognized_class": recognized_class,
            "seeded_placeholder": _seeded_placeholder,
        },
    }
