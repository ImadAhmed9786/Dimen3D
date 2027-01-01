"""Phase 19 — route bound diameter/fit callouts into ring evidence.

Diagnosis (Phase 18 dev corpus): on extractable-text sheets the
diameter/fit callouts are read correctly but land in the bound-
callout clarification channel (``diameter_dimension`` /
``fit_dimension`` records) or as ``length``/``height`` dims whose raw
text carries a diameter glyph / fit suffix.  They never enter
``dims[]`` as ``kind="diameter"``, so the revolved-ring candidate
(section view + >=3 confident diameters) starves even on genuine
revolved sheets.

This module is a pure routing layer.  It does not loosen any gate:
routed evidence is fed to the same candidate, which still requires a
section view, >=3 confident count-1 diameters, and either section-
geometry datum binding (full consumption + margin) or the ordering
fallback whose ``datum=None`` makes the builder ask instead of
guessing.  Original clarification blockers stay in place unless the
section binding actually consumes the callout.  Ambiguous patterns
(bare numbers, tolerance fragments without a fit class, quantity
prefixes >1, thread designations) are never routed.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# Diameter glyph variants seen across CAD fonts / OCR.
_DIA_GLYPH = r"[Øø⌀∅ϕΦφ]"
# Strict fit callout: nominal + ISO fit class (letter(s)+grade),
# optional diameter glyph, optional trailing deviation fragment.
# e.g. "175 h7", "101 H7", "Ø52H7", "6 h8 - 0.018", "4.50 h7 - 0.012".
_FIT_RE = re.compile(
    r"^\s*(" + _DIA_GLYPH + r")?\s*(\d+(?:\.\d+)?)\s*"
    r"([A-Za-z]{1,2}\d{1,2})\b\s*(?:[-+]\s*\d+(?:\.\d+)?)?\s*$")
# Diameter-glyph callout without fit: "Ø70", "Ø70-0.1", "ø 25.5".
_DIA_RE = re.compile(
    r"^\s*" + _DIA_GLYPH + r"\s*(\d+(?:\.\d+)?)\s*"
    r"(?:[-+]\s*\d+(?:\.\d+)?)?\s*$")
_QTY_RE = re.compile(r"^\s*(\d+)\s*[xX×]\b")
_SECTION_MARKER_RE = re.compile(
    r"\bSECTION\s*(?:[A-Z]\s*[-–]\s*[A-Z])?\b|\b[A-Z]\s*[-–]\s*[A-Z]\b"
    r".{0,12}\bSECTION\b", re.IGNORECASE)
_HALF_SECTION_RE = re.compile(
    r"^Single (\w+) elevation read as a half-section:", re.IGNORECASE)

_BOUND_DIAMETER_KINDS = {
    "diameter_dimension", "circle_diameter", "radial_diameter",
    "countersink_diameter",
}


def _f(value: Any) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def parse_diameter_callout(text: Any) -> Optional[Dict[str, Any]]:
    """Parse a strict diameter/fit callout text, else None.

    Returns {value, fit, glyph} where value is the nominal in the
    sheet's printed unit.  Quantity-prefixed (>1), thread, radius
    and bare-number texts are not diameter evidence here.
    """
    raw = str(text or "").strip()
    if not raw:
        return None
    m = _QTY_RE.match(raw)
    if m and int(m.group(1)) > 1:
        return None
    if re.match(r"^\s*[Mm]\d", raw) or re.match(r"^\s*[Rr]\d", raw):
        return None  # thread / radius designation
    m = _FIT_RE.match(raw)
    if m:
        # Fit class letters: ISO hole classes are uppercase, shaft
        # lowercase; reject unit-like suffixes ("25 mm", "10 in").
        fit = m.group(3)
        if fit.lower() in ("mm", "in", "cm"):
            return None
        # ISO fit grades run 1..18; a larger grade ("8e25") is a
        # misread quantity/diameter annotation, not a fit callout.
        grade = int(re.search(r"\d+$", fit).group(0))
        if grade < 1 or grade > 18:
            return None
        return {"value": float(m.group(2)), "fit": fit,
                "glyph": bool(m.group(1))}
    m = _DIA_RE.match(raw)
    if m:
        return {"value": float(m.group(1)), "fit": None, "glyph": True}
    return None


_LIMIT_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*[-+]\s*0\.\d+\s*$")
_FIT_FRAGMENT_RE = re.compile(r"^\s*[A-Za-z]{1,2}\d{1,2}\b")


def route_diameter_evidence(
        dims: List[Dict[str, Any]],
        bound_callouts: Optional[List[Dict[str, Any]]] = None,
        unclassified: Optional[List[Dict[str, Any]]] = None,
        has_section_view: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (evidence_dims, routing_record).

    evidence_dims = original dims plus routed diameter copies for
    callouts that were bound/classified but never entered dims[] as
    diameters.  Originals are never mutated or removed, so every
    existing consumer and blocker is untouched; only the ring
    candidate sees the enriched list.  Dedupe is by value against
    existing diameter dims and among routed entries (same value =
    same step read twice; section binding separately refuses two
    distinct same-value callouts it cannot place).
    """
    evidence = list(dims or [])
    record: List[Dict[str, Any]] = []
    seen_values = set()
    for d in evidence:
        if isinstance(d, dict) and d.get("kind") == "diameter" \
                and int(d.get("count") or 1) <= 1:
            v = _f(d.get("value"))
            if v:
                seen_values.add(round(v, 3))

    def _add(value, raw, conf, provenance, fit=None):
        if value is None or round(value, 3) in seen_values:
            return
        seen_values.add(round(value, 3))
        evidence.append({
            "kind": "diameter", "value": value, "raw_text": raw,
            "confidence": conf, "count": 1, "unit": "mm",
            "source": "diameter_evidence_routing",
            "provenance": provenance, "fit": fit,
            # No x/y: bound-callout bboxes are PDF points, dims are
            # preview px.  Location unknown => section binding must
            # consume or name it, never silently drop it.
        })
        record.append({"raw_text": raw, "value_mm": value,
                       "confidence": conf, "provenance": provenance,
                       "fit": fit})

    # (a) dims whose raw text is a diameter/fit callout but whose
    # kind landed as length/height/unknown (dim-line axis tagging).
    for d in list(dims or []):
        if not isinstance(d, dict):
            continue
        if d.get("kind") in ("diameter", "angle", "thread", "radius"):
            continue
        if int(d.get("count") or 1) > 1:
            continue
        parsed = parse_diameter_callout(d.get("raw_text"))
        if not parsed:
            continue
        v = _f(d.get("value"))
        conf = _f(d.get("confidence")) or 0.0
        if v is None or conf < 0.80:
            continue
        # Printed nominal must agree with the dim value (unit
        # conversion may scale it; agreement within 1% or exact
        # inch->mm).  Disagreement = ambiguous, do not route.
        nominal = parsed["value"]
        if not (abs(v - nominal) <= 0.01 * max(v, nominal)
                or abs(v - nominal * 25.4) <= 0.01 * v):
            continue
        _add(v, str(d.get("raw_text")), conf,
             "dim_raw_diameter_or_fit", parsed.get("fit"))

    # (b) bound callouts: classifier already proved diameter/fit
    # semantics (glyph + measured circle, or fit class).  Consumed
    # records already reconciled to a modeled feature; routing them
    # again would double-count, so only unconsumed blockers route.
    for b in bound_callouts or []:
        if not isinstance(b, dict) or b.get("consumed"):
            continue
        kind = str(b.get("kind") or "")
        if kind not in _BOUND_DIAMETER_KINDS and kind != "fit_dimension":
            continue
        qty = b.get("quantity")
        if qty is not None and int(qty or 1) > 1:
            continue
        v = _f(b.get("diameter_mm")) or _f(b.get("value_mm"))
        if v is None:
            continue
        conf = 0.90 if kind in _BOUND_DIAMETER_KINDS else 0.85
        _add(v, str(b.get("text") or v), conf,
             f"bound_callout:{kind}", b.get("fit"))

    # (c) unclassified strict fit/glyph callouts (classifier tail):
    # nominal + fit class is unambiguous drafting semantics for a
    # mating diameter/width; the candidate + section binding decide
    # whether it is a revolved step, and blockers remain regardless.
    for u in unclassified or []:
        text = u.get("text") if isinstance(u, dict) else u
        parsed = parse_diameter_callout(text)
        if not parsed:
            continue
        _add(parsed["value"], str(text).strip(), 0.82,
             "unclassified_fit_or_glyph", parsed.get("fit"))

    # (d) limit dimensions ("25 - 0.025") are mating-feature dims,
    # but diameter-vs-length is ambiguous alone.  Route only with
    # corroborating context: a section view AND fit-class evidence
    # on the same sheet.  Candidate gates + blockers unchanged.
    fit_context = any(
        isinstance(b, dict) and b.get("kind") == "fit_dimension"
        for b in bound_callouts or []) or any(
        _FIT_FRAGMENT_RE.match(str(
            u.get("text") if isinstance(u, dict) else u or ""))
        or parse_diameter_callout(
            u.get("text") if isinstance(u, dict) else u)
        for u in unclassified or [])
    if has_section_view and fit_context:
        for u in unclassified or []:
            text = str(u.get("text") if isinstance(u, dict)
                       else u or "").strip()
            m = _LIMIT_RE.match(text)
            if m:
                _add(float(m.group(1)), text, 0.82,
                     "unclassified_limit_dim_section_fit_context")

    return evidence, record


def section_view_evidence(
        views_present: List[str],
        view_bounds_map: Optional[Dict[str, Any]] = None,
        missing_info: Optional[List[str]] = None,
        raw_texts: Optional[List[Any]] = None,
        segmented_bounds: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], Dict[str, Any], List[Dict[str, Any]]]:
    """Generic section-view labeling for the ring candidate.

    Returns (views, bounds_map, labeling_record).  Rules, each
    requiring positive evidence and never removing a view:
    * duplicate view entries collapse (detail-view explosion: many
      boundless ``detail`` entries are not distinct projections);
    * a ``section`` view with no bounds reuses the front elevation
      bounds (the segmenter already implies this pairing);
    * a half-section elevation (geometry analysis message) is also
      labeled ``section`` reusing its bounds — the section side is
      exactly what the ring binding measures, and the confirmation
      blocker stays in missing_info;
    * an explicit SECTION marker in sheet text with no section view
      and exactly one elevation labels that elevation ``section``.
    """
    views: List[str] = []
    for vt in views_present or []:
        if vt and vt not in views:
            views.append(vt)
    bounds = dict(view_bounds_map or {})
    record: List[Dict[str, Any]] = []
    if len(views) != len(views_present or []):
        record.append({"rule": "dedupe_duplicate_views",
                       "from": list(views_present or []), "to": views})

    # Phase 20: a real segmented section view's bounds beat reusing
    # the front elevation (the vb map only carries front/top/side, so
    # section strips were measured as the front elevation).
    if segmented_bounds and segmented_bounds.get("section"):
        if bounds.get("section") != segmented_bounds["section"]:
            bounds["section"] = segmented_bounds["section"]
            record.append({"rule": "section_bounds_from_segmented_view"})
        if "section" not in views:
            views.append("section")
    if "section" in views and "section" not in bounds \
            and bounds.get("front"):
        bounds["section"] = bounds["front"]
        record.append({"rule": "section_bounds_from_front_elevation"})

    if "section" not in views:
        half = None
        for msg in missing_info or []:
            m = _HALF_SECTION_RE.match(str(msg))
            if m:
                half = m.group(1).lower()
                break
        if half and half in views:
            views.append("section")
            if bounds.get(half):
                bounds.setdefault("section", bounds[half])
            record.append({"rule": "half_section_elevation_is_section",
                           "elevation": half})
        else:
            texts = [str(t.get("text") if isinstance(t, dict) else t)
                     for t in raw_texts or []]
            elevations = [v for v in views if v in ("front", "side")]
            if len(elevations) == 1 and any(
                    _SECTION_MARKER_RE.search(t) for t in texts):
                views.append("section")
                if bounds.get(elevations[0]):
                    bounds.setdefault("section", bounds[elevations[0]])
                record.append({"rule": "section_marker_single_elevation",
                               "elevation": elevations[0]})
    return views, bounds, record
