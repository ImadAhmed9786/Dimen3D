"""Phase 38 — symbol-span target geometry + variant symbol binding.

Generic completion layer for parametric catalog sheets.  A symbol
label on the depiction (``Ød1``, ``4xN``, ``dH7``, ``Ao`` for ``A0``,
``B'`` on a duplicate depiction) must resolve to the engineer-bound
variant-row symbol before its dimension line / leader can identify a
feature; previously only the exact bare symbol resolved, so quantity,
diameter, fit-suffixed and glyph-confusable forms stayed unbound /
unclassified and blocked VERIFIED even when the row value was known.

Binding rules (never-guess, gates locked):
- a label resolves only to a symbol present in the bound row;
  glyph confusables (O/o->0, l/I/i->1) resolve only when unique
  (``parametric_table.resolve_symbol``);
- a glyph-OCR candidate binds to its arrow span only when the bound
  row value fits the measured span at a scale corroborated by
  >=2 independent dimension spans agreeing within the locked
  +/-0.5% scale gate (existing bound dims, or a joint cluster of
  >=3 glyph spans), the fit is within max(0.1 mm, 0.5%), exactly
  one distinct symbol fits, and OCR confidence >= 0.85.  A rival
  candidate naming a different symbol that also fits the span
  keeps the clarification;
- span endpoints classify the dimensioned feature geometrically
  (diameter across a circle, hole-center spacing, envelope extent,
  center-to-circumference radius); classification is evidence for
  role assignment, never a value source.
"""
from __future__ import annotations

import math
import re
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCALE_GATE_REL = 0.005   # locked +/-0.5%
FIT_TOL_MM = 0.1         # locked VERIFIED tolerance
GLYPH_MIN_CONFIDENCE = 0.85

_QTY_RE = re.compile(r"^(\d{1,2})\s*[-x×X]\s*(.+)$")
_DIA_PREFIX = "Øø∅Φφ⌀"


def parse_symbol_label(text: Any,
                       values: Optional[Dict[str, float]]
                       ) -> Optional[Dict[str, Any]]:
    """Resolve a depiction label to a bound variant symbol.

    Accepts bare (``A1``), diameter (``Ød1``/``φd``), quantity
    (``4xN``, ``2-N``, ``4×ØN``), fit-suffixed (``dH7`` -> ``d``),
    prime-marked duplicate-depiction (``B'``), subscript-split
    (``A 1`` / ``A_1``) and unique glyph-confusable (``Ao``->``A0``)
    forms.  Returns None when no bound symbol matches or the
    confusable resolution is ambiguous.
    """
    if not values or text is None:
        return None
    from app.services.parametric_table import (
        parse_fit_symbol, resolve_symbol)
    t = str(text).strip().strip(",;:()[]")
    if not t or len(t) > 12:
        return None
    quantity = None
    m = _QTY_RE.match(t)
    if m and not re.fullmatch(r"\d+(?:[.,]\d+)?", m.group(2).strip()):
        quantity = int(m.group(1))
        t = m.group(2).strip()
    is_diameter = bool(t) and t[0] in _DIA_PREFIX
    if is_diameter:
        t = t[1:].strip()
    # Phase 40: a prime symbol that is itself a table column ("B'")
    # resolves exactly before prime-stripping to the duplicate
    # depiction of "B".
    if t in values:
        return {"symbol": t, "quantity": quantity,
                "is_diameter": is_diameter, "fit_class": None,
                "value_mm": float(values[t])}
    t = t.rstrip("'′’")
    t = re.sub(r"[\s_]+", "", t)
    if not t:
        return None
    fit = parse_fit_symbol(t)
    candidates = [t]
    if fit and fit.get("symbolic"):
        candidates.append(str(fit["nominal"]))
    for cand in candidates:
        sym = resolve_symbol(cand, values)
        if sym is not None:
            return {"symbol": sym, "quantity": quantity,
                    "is_diameter": is_diameter,
                    "fit_class": (fit or {}).get("fit_class")
                    if fit and fit.get("symbolic") else None,
                    "value_mm": float(values[sym])}
    return None


def accounted_label_symbols(text: Any,
                            values: Optional[Dict[str, float]]
                            ) -> Optional[List[str]]:
    """Symbols for a label cluster (``J L``, ``t1 B``) when EVERY
    token resolves to a bound symbol; otherwise None (the cluster
    stays unclassified/blocking)."""
    if not values or text is None:
        return None
    tokens = str(text).strip().split()
    if not tokens or len(tokens) > 4:
        return None
    out = []
    for tok in tokens:
        parsed = parse_symbol_label(tok, values)
        if parsed is None:
            return None
        out.append(parsed["symbol"])
    return out


def _candidate_symbols(candidates: Sequence[Dict[str, Any]],
                       values: Dict[str, float]
                       ) -> List[Dict[str, Any]]:
    """Distinct bound-symbol readings among OCR candidates."""
    out: Dict[str, Dict[str, Any]] = {}
    for cand in candidates or []:
        conf = float(cand.get("confidence") or 0.0)
        if conf < GLYPH_MIN_CONFIDENCE:
            continue
        parsed = parse_symbol_label(cand.get("text"), values)
        if parsed is None:
            continue
        sym = parsed["symbol"]
        if sym not in out or conf > out[sym]["confidence"]:
            out[sym] = {**parsed, "confidence": conf,
                        "text": str(cand.get("text") or "")}
    return list(out.values())


def _fits(value_mm: float, span_pt: float, scale: float) -> bool:
    return abs(value_mm - span_pt * scale) <= max(
        FIT_TOL_MM, SCALE_GATE_REL * value_mm)


def arbitrate_glyph_spans(
        glyph_labels: Sequence[Dict[str, Any]],
        symbol_values: Optional[Dict[str, float]],
        known_scales: Sequence[float] = (),
) -> Dict[str, Dict[str, Any]]:
    """Bind unbound glyph labels by symbol-span scale consensus.

    ``glyph_labels`` entries carry ``span_id``, ``measured_span_pt``
    and OCR ``candidates``.  ``known_scales`` are mm/pt ratios from
    already-bound dimension spans.  Returns {span_id: binding} for
    spans whose exactly-one symbol reading fits a corroborated
    scale; every other span stays a clarification.

    Corroboration: a scale cluster (within +/-0.5%) supported by
    >=2 known dimension spans, or by >=3 glyph spans each with a
    unique fitting symbol, or >=2 glyph spans plus >=1 known span.
    The winning cluster must strictly out-support any rival cluster
    that would bind a span to a different symbol.
    """
    values = {str(k): float(v) for k, v in (symbol_values or {}).items()
              if isinstance(v, (int, float)) and float(v) > 0}
    if not values:
        return {}
    spans = []
    for lab in glyph_labels or []:
        span_pt = float(lab.get("measured_span_pt") or 0.0)
        if span_pt <= 3.0:
            continue
        readings = _candidate_symbols(lab.get("candidates") or [], values)
        if readings:
            spans.append({"span_id": str(lab.get("span_id")),
                          "span_pt": span_pt, "readings": readings,
                          "label": lab})
    if not spans:
        return {}
    known = [float(s) for s in known_scales if s and float(s) > 0]

    # Every (span, symbol) reading implies a scale; cluster them
    # with known-span scales.  A cluster binds a span only when
    # exactly one of its readings fits the cluster scale.
    seeds: List[Tuple[float, Optional[int]]] = [(s, None) for s in known]
    for i, sp in enumerate(spans):
        for r in sp["readings"]:
            seeds.append((r["value_mm"] / sp["span_pt"], i))

    def evaluate(scale: float) -> Dict[str, Any]:
        bound: Dict[str, Dict[str, Any]] = {}
        ambiguous = 0
        for sp in spans:
            fits = [r for r in sp["readings"]
                    if _fits(r["value_mm"], sp["span_pt"], scale)]
            if len(fits) == 1:
                r = fits[0]
                bound[sp["span_id"]] = {
                    "symbol": r["symbol"], "value_mm": r["value_mm"],
                    "quantity": r.get("quantity"),
                    "is_diameter": r.get("is_diameter"),
                    "confidence": r["confidence"],
                    "raw_text": r["text"],
                    "scale_mm_per_pt": scale,
                    "residual_mm": round(abs(
                        r["value_mm"] - sp["span_pt"] * scale), 3),
                }
            elif len(fits) > 1:
                ambiguous += 1
        known_support = sum(
            1 for s in known
            if abs(s - scale) <= SCALE_GATE_REL * scale)
        return {"scale": scale, "bound": bound,
                "known_support": known_support,
                "glyph_support": len(bound), "ambiguous": ambiguous,
                "support": known_support + len(bound)}

    clusters: List[Dict[str, Any]] = []
    seen_scales: List[float] = []
    for scale, _ in seeds:
        if any(abs(scale - s) <= SCALE_GATE_REL * s
               for s in seen_scales):
            continue
        seen_scales.append(scale)
        ev = evaluate(scale)
        # Refine to the median implied scale of the bound readings
        # + known scales, then re-evaluate once at that scale.
        implied = [b["value_mm"] / next(
            sp["span_pt"] for sp in spans
            if sp["span_id"] == sid)
            for sid, b in ev["bound"].items()]
        implied += [s for s in known
                    if abs(s - scale) <= SCALE_GATE_REL * scale]
        if implied:
            ev = evaluate(float(median(implied)))
        clusters.append(ev)
    # Corroborated clusters only.
    clusters = [c for c in clusters
                if c["known_support"] >= 2
                or c["glyph_support"] >= 3
                or (c["glyph_support"] >= 2
                    and c["known_support"] >= 1)]
    if not clusters:
        return {}
    clusters.sort(key=lambda c: (c["support"], c["known_support"],
                                 -c["ambiguous"]), reverse=True)
    best = clusters[0]
    # A rival cluster of comparable support binding any shared span
    # to a different symbol is a genuine two-scale conflict: bind
    # only spans every comparable cluster agrees on.
    rivals = [c for c in clusters[1:]
              if c["support"] * 2 > best["support"]]
    out = {}
    for sid, binding in best["bound"].items():
        conflict = any(
            sid in c["bound"]
            and c["bound"][sid]["symbol"] != binding["symbol"]
            for c in rivals)
        if not conflict:
            binding = dict(binding)
            binding["scale_support"] = best["support"]
            binding["known_scale_support"] = best["known_support"]
            out[sid] = binding
    return out


def classify_span_target(
        tip1: Sequence[float], tip2: Sequence[float],
        circles: Sequence[Dict[str, Any]] = (),
        view_bbox: Optional[Sequence[float]] = None,
) -> Optional[Dict[str, Any]]:
    """Identify the feature a dimension span's endpoints target.

    - both endpoints on one circle's circumference, span through
      its center -> ``diameter`` of that circle;
    - endpoints at two equal circles' centers -> ``hole_spacing``;
    - one endpoint at a circle center, other on its circumference
      -> ``radius``;
    - endpoints on opposite view-extent edges (within tolerance)
      -> ``envelope`` extent on that axis.
    Returns None when endpoints identify no unique feature.
    """
    try:
        x1, y1 = float(tip1[0]), float(tip1[1])
        x2, y2 = float(tip2[0]), float(tip2[1])
    except (TypeError, ValueError, IndexError):
        return None
    span = math.hypot(x2 - x1, y2 - y1)
    if span <= 3.0:
        return None
    circ = []
    for c in circles or []:
        try:
            cx, cy = float(c["cx"]), float(c["cy"])
            dia = float(c.get("diameter")
                        or 2.0 * float(c.get("radius") or 0))
        except (TypeError, ValueError, KeyError):
            continue
        if dia > 3.0:
            circ.append((cx, cy, dia))

    def on_circ(px: float, py: float, c: Tuple[float, float, float]
                ) -> bool:
        return abs(math.hypot(px - c[0], py - c[1]) - c[2] / 2.0) \
            <= max(1.5, 0.03 * c[2])

    def at_center(px: float, py: float,
                  c: Tuple[float, float, float]) -> bool:
        return math.hypot(px - c[0], py - c[1]) \
            <= max(1.5, 0.03 * c[2])

    dia_hits = [c for c in circ
                if on_circ(x1, y1, c) and on_circ(x2, y2, c)
                and abs(span - c[2]) <= max(2.0, 0.03 * c[2])]
    if len(dia_hits) == 1:
        c = dia_hits[0]
        return {"target": "diameter", "diameter_units": round(c[2], 3),
                "cx": c[0], "cy": c[1]}
    spacing_hits = []
    for i, a in enumerate(circ):
        for b in circ[i + 1:]:
            if abs(a[2] - b[2]) > max(1.0, 0.08 * a[2]):
                continue
            if (at_center(x1, y1, a) and at_center(x2, y2, b)) or \
                    (at_center(x1, y1, b) and at_center(x2, y2, a)):
                spacing_hits.append((a, b))
    if len(spacing_hits) == 1:
        a, b = spacing_hits[0]
        return {"target": "hole_spacing",
                "spacing_units": round(span, 3),
                "hole_diameter_units": round(a[2], 3)}
    radius_hits = [c for c in circ
                   if (at_center(x1, y1, c) and on_circ(x2, y2, c))
                   or (at_center(x2, y2, c) and on_circ(x1, y1, c))]
    if len(radius_hits) == 1:
        return {"target": "radius",
                "diameter_units": round(radius_hits[0][2], 3)}
    if view_bbox and len(view_bbox) == 4:
        vx0, vy0, vx1, vy1 = (float(v) for v in view_bbox)
        tol = max(2.0, 0.02 * max(vx1 - vx0, vy1 - vy0))
        if abs(y1 - y2) <= tol and \
                abs(min(x1, x2) - vx0) <= tol and \
                abs(max(x1, x2) - vx1) <= tol:
            return {"target": "envelope", "axis": "H",
                    "extent_units": round(vx1 - vx0, 3)}
        if abs(x1 - x2) <= tol and \
                abs(min(y1, y2) - vy0) <= tol and \
                abs(max(y1, y2) - vy1) <= tol:
            return {"target": "envelope", "axis": "V",
                    "extent_units": round(vy1 - vy0, 3)}
    return None
