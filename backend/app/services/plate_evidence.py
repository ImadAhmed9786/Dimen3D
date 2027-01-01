"""Phase 20 — plate envelope / hole-pattern evidence assessment.

Dev plate sheets split two ways: envelope explicitly dimensioned
(blockers are annotation tail / counterbore depth), or envelope
seeded for display only with thickness/hole pitch unbound, where
generic seeded-width/height/thickness messages bury the one real
question.  This pure assessment separates the two honestly:

* envelope axis is *bound* only when an explicit confident dimension
  equals the modeled axis within 0.1 mm and no seeded/display-only
  message names that axis;
* hole pattern is bound only when count, diameter and pitch/position
  evidence are all present in dims/spec (never inferred from a
  seeded pattern);
* when anything is unbound, exactly one precise question names the
  unbound items.  Seeded width/height are never buildable evidence:
  assessment status "bound" requires every axis + thickness bound.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

CONF_MIN = 0.80
TOL_MM = 0.1
_AXES = (("length", "length"), ("width", "width"), ("height", "thickness"))
_SEEDED_RE = re.compile(
    r"Primary '(width|height|length)' dimension could not be tagged|"
    r"seeded [\d.]+ mm for display only|UI placeholder only",
    re.IGNORECASE)
_THICKNESS_RE = re.compile(
    r"thickness / height not explicitly tagged|"
    r"plate thickness not determined|thickness not determined",
    re.IGNORECASE)


def _f(v: Any) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x > 0 else None


def assess_plate_evidence(dims, suggested_params,
                          missing_info) -> Dict[str, Any]:
    """Return {status, envelope, holes, question, seeded_axes}."""
    sp = suggested_params or {}
    msgs = [str(m) for m in (missing_info or [])]
    seeded_axes = set()
    for m in msgs:
        mm = _SEEDED_RE.search(m)
        if mm:
            if mm.group(1):
                seeded_axes.add(mm.group(1))
            else:
                # Display-only seed without a named axis in the match:
                # attribute by any axis word in the message.
                for axis, _ in _AXES:
                    if axis in m.lower():
                        seeded_axes.add(axis)
    thickness_unbound = any(_THICKNESS_RE.search(m) for m in msgs)

    explicit = []
    for d in dims or []:
        if not isinstance(d, dict):
            continue
        v = _f(d.get("value"))
        conf = _f(d.get("confidence")) or 0.0
        if v is None or conf < CONF_MIN:
            continue
        if str(d.get("kind") or "") in ("angle", "thread", "radius"):
            continue
        explicit.append({"value": v, "raw_text": str(d.get("raw_text")
                                                     or v),
                         "kind": str(d.get("kind") or "")})

    envelope: Dict[str, Any] = {}
    unbound: List[str] = []
    for axis, label in _AXES:
        modeled = _f(sp.get(axis))
        hit = None
        if modeled is not None and axis not in seeded_axes:
            hit = next((e for e in explicit
                        if abs(e["value"] - modeled) <= TOL_MM), None)
        bound = hit is not None and not (
            axis == "height" and thickness_unbound)
        envelope[axis] = {
            "modeled_mm": modeled,
            "bound": bool(bound),
            "evidence_raw_text": hit["raw_text"] if hit else None,
            "seeded": axis in seeded_axes,
        }
        if not bound:
            unbound.append(label)

    # Hole pattern: count x diameter callout + pitch/position dims.
    hole_callouts = []
    for d in dims or []:
        if not isinstance(d, dict):
            continue
        count = int(d.get("count") or 1)
        if str(d.get("kind") or "") == "diameter" and count > 1:
            hole_callouts.append({"count": count,
                                  "diameter_mm": _f(d.get("value")),
                                  "raw_text": str(d.get("raw_text")
                                                  or "")})
    spec_holes = sp.get("holes") or []
    pitch_bound = bool(spec_holes) and all(
        isinstance(h, dict)
        and h.get("position_source") in ("vector", "engineer-confirmed",
                                         "explicit")
        for h in spec_holes)
    holes = {
        "callouts": hole_callouts,
        "modeled_count": len(spec_holes),
        "positions_bound": pitch_bound,
        "bound": (not hole_callouts)
        or (pitch_bound and len(spec_holes) >=
            max(c["count"] for c in hole_callouts)),
    }
    if hole_callouts and not holes["bound"]:
        c = hole_callouts[0]
        unbound.append(
            f"hole pattern positions ({c['count']}x "
            f"Ø{c['diameter_mm']:g} mm pitch/centres)"
            if c["diameter_mm"] else "hole pattern positions")

    if not unbound:
        return {"status": "bound", "envelope": envelope,
                "holes": holes, "question": None,
                "seeded_axes": sorted(seeded_axes)}
    question = (
        "Plate evidence incomplete: " + ", ".join(unbound)
        + " not bound by explicit dimension/view evidence (seeded "
          "values are display-only and never buildable); what are "
          "the explicit " + " and ".join(unbound) + "?")
    return {"status": "needs_clarification", "envelope": envelope,
            "holes": holes, "question": question,
            "seeded_axes": sorted(seeded_axes)}


def consolidate_plate_questions(missing_info, assessment):
    """Replace generic seeded/thickness plate messages with the one
    precise plate question.  Distinct blockers stay untouched."""
    if not assessment or assessment.get("status") != \
            "needs_clarification" or not assessment.get("question"):
        return list(missing_info or [])
    kept = []
    replaced = False
    for m in missing_info or []:
        if _SEEDED_RE.search(str(m)) or _THICKNESS_RE.search(str(m)):
            replaced = True
            continue
        kept.append(m)
    if replaced and assessment["question"] not in kept:
        kept.append(assessment["question"])
    return kept
