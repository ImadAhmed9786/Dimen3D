"""Phase 33 — boss/seat diameter from depiction circle/leader evidence.

Catalog sheets dimension the housing total height (A/Z), seat depth
(A2) and sometimes seat-diameter candidates (A4/A5/D/E), a bolt
circle (P) or a hole spacing, but the raised-hub diameter itself is
often only *drawn*: concentric companion circles in the plan view.
This module is a pure, generic assignment layer over depiction
geometry (segmented view circles in sheet units, leader arrow tips,
thin leader segments, leader labels):

- per-view scale is calibrated from independent anchors only
  (envelope extent vs bound length/width, depicted hole diameter /
  spacing vs bound hole roles, depicted bore vs bound bore).  A
  scale is exact-usable only when >=2 anchors agree within the
  locked +/-0.5% scale gate.
- companion circles are grouped concentrically; off-center equal
  circles are the hole pattern (count, diameter, spacing, bolt
  circle from hole centers about the concentric center).
- every concentric diameter, converted at the calibrated scale, is
  matched against the remaining row symbols with a residual and a
  margin over the runner-up symbol.  A depiction diameter is never
  modeled at its measured value: modeling requires an exact match
  (<=0.1 mm) to an explicit symbol/leader value, exact scale, and
  a clear margin.  Anything else stays a precise question naming
  the measured candidates.
- leader target geometry: an arrow tip lying on a circle's
  circumference, chained through thin leader segments to a label,
  assigns that label's explicit value/symbol to that circle.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

EXACT_RESIDUAL_MM = 0.1       # locked VERIFIED tolerance
EXACT_SCALE_SPREAD = 0.005    # locked +/-0.5% scale gate
CANDIDATE_WINDOW_REL = 0.06   # candidate identification window
MARGIN_MM = 0.5               # runner-up must trail by this much


def _f(v: Any) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x > 0 else None


def _circles(view: Dict[str, Any]) -> List[Dict[str, float]]:
    out = []
    for c in view.get("circles") or []:
        if not isinstance(c, dict):
            continue
        cx, cy = c.get("cx"), c.get("cy")
        dia = _f(c.get("diameter")) or (
            2.0 * _f(c.get("radius")) if _f(c.get("radius")) else None)
        if cx is None or cy is None or not dia:
            continue
        out.append({"cx": float(cx), "cy": float(cy), "diameter": dia})
    # Dedupe near-identical circles (same center + diameter read by
    # two detectors is one depicted circle).
    ded: List[Dict[str, float]] = []
    for c in sorted(out, key=lambda c: -c["diameter"]):
        if any(math.hypot(c["cx"] - e["cx"], c["cy"] - e["cy"])
               <= max(1.5, 0.02 * c["diameter"])
               and abs(c["diameter"] - e["diameter"])
               <= max(1.0, 0.02 * c["diameter"]) for e in ded):
            continue
        ded.append(c)
    return ded


def _concentric_group(circles: List[Dict[str, float]]
                      ) -> Tuple[List[Dict[str, float]],
                                 List[Dict[str, float]]]:
    """Largest center-coincident group + the rest (hole pattern)."""
    best: List[Dict[str, float]] = []
    for c in circles:
        tol = max(2.0, 0.03 * c["diameter"])
        grp = [o for o in circles
               if math.hypot(o["cx"] - c["cx"], o["cy"] - c["cy"]) <= tol]
        if len(grp) > len(best):
            best = grp
    if len(best) < 2:
        return [], circles
    rest = [c for c in circles if c not in best]
    return sorted(best, key=lambda c: c["diameter"]), rest


def _hole_pattern(rest: List[Dict[str, float]],
                  center: Optional[Tuple[float, float]]
                  ) -> Optional[Dict[str, Any]]:
    """Equal-diameter off-center circles = depicted hole pattern."""
    if len(rest) < 2:
        return None
    clusters: List[List[Dict[str, float]]] = []
    for c in rest:
        for cl in clusters:
            if abs(c["diameter"] - cl[0]["diameter"]) \
                    <= max(1.0, 0.08 * cl[0]["diameter"]):
                cl.append(c)
                break
        else:
            clusters.append([c])
    cl = max(clusters, key=len)
    if len(cl) < 2:
        return None
    dia = sum(c["diameter"] for c in cl) / len(cl)
    dists = [math.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"])
             for i, a in enumerate(cl) for b in cl[i + 1:]]
    spacing = min(dists) if dists else None
    bolt = None
    if center is not None:
        radii = [math.hypot(c["cx"] - center[0], c["cy"] - center[1])
                 for c in cl]
        if max(radii) - min(radii) <= max(2.0, 0.05 * max(radii)):
            bolt = 2.0 * sum(radii) / len(radii)
    return {"count": len(cl), "diameter_units": dia,
            "spacing_units": spacing, "bolt_circle_units": bolt,
            "centers": [(c["cx"], c["cy"]) for c in cl]}


def _scale_consensus(anchors: List[Tuple[str, float]]
                     ) -> Tuple[Optional[float], List[str], float]:
    """Cluster anchor scales; best = most anchors, tightest spread."""
    if not anchors:
        return None, [], 1.0
    best = None
    for name, s in anchors:
        grp = [(n, v) for n, v in anchors
               if abs(v - s) <= 0.02 * s]
        vals = sorted(v for _, v in grp)
        med = vals[len(vals) // 2]
        spread = (vals[-1] - vals[0]) / med if med else 1.0
        known = sum(1 for n, _ in grp if n.startswith("extent_")
                    or n in ("hole_diameter", "hole_spacing",
                              "bolt_circle")
                    or n.startswith("bore_candidate")
                    or n.startswith("symbol_span_"))
        key = (known > 0, len(grp), -spread)
        if best is None or key > best[0]:
            best = (key, med, [n for n, _ in grp], spread)
    return best[1], best[2], best[3]


def _view_assignment(view: Dict[str, Any], known: Dict[str, float],
                     remaining: Dict[str, float],
                     scale_anchors: Sequence[Tuple[str, float]] = ()
                     ) -> Dict[str, Any]:
    circles = _circles(view)
    conc, rest = _concentric_group(circles)
    center = (sum(c["cx"] for c in conc) / len(conc),
              sum(c["cy"] for c in conc) / len(conc)) if conc else None
    holes = _hole_pattern(rest, center)
    bbox = view.get("bbox") or []
    vw = _f(view.get("w")) or (float(bbox[2]) - float(bbox[0])
                               if len(bbox) == 4 else None)
    vh = _f(view.get("h")) or (float(bbox[3]) - float(bbox[1])
                               if len(bbox) == 4 else None)
    length, width = known.get("length"), known.get("width")
    # Scale hypotheses: extent orientation is part of the hypothesis;
    # hole/bore anchors arbitrate.  Square envelopes give one.
    hyps: List[List[Tuple[str, float]]] = []
    if vw and length:
        hyps.append([("extent_w=length", length / vw)])
    if vh and width and width != length:
        hyps.append([("extent_h=width", width / vh)])
    if vw and vh and length and width and length != width:
        hyps.append([("extent_w=length", length / vw),
                     ("extent_h=width", width / vh)])
        hyps.append([("extent_w=width", width / vw),
                     ("extent_h=length", length / vh)])
    # Phase 38: bound symbol dimension spans are exact scale
    # anchors (row value / measured span pt); view-extent anchors
    # include annotation margins and poison exact-scale spread.
    shared: List[Tuple[str, float]] = [
        (str(n), float(v)) for n, v in scale_anchors if v and float(v) > 0]
    if holes and known.get("hole_diameter"):
        shared.append(("hole_diameter",
                       known["hole_diameter"] / holes["diameter_units"]))
    if holes and holes.get("spacing_units") and known.get("hole_spacing"):
        shared.append(("hole_spacing",
                       known["hole_spacing"] / holes["spacing_units"]))
    if holes and holes.get("bolt_circle_units") \
            and known.get("bolt_circle"):
        shared.append(("bolt_circle",
                       known["bolt_circle"] / holes["bolt_circle_units"]))
    # Remaining-symbol candidate anchors: a depicted hole diameter /
    # spacing / bolt circle matching a remaining symbol corroborates
    # scale, but alternatives within a group are mutually exclusive
    # (counted once in support below).
    if holes:
        for sym, val in remaining.items():
            shared.append((f"hole_dia_candidate_{sym}",
                           val / holes["diameter_units"]))
            if holes.get("spacing_units"):
                shared.append((f"spacing_candidate_{sym}",
                               val / holes["spacing_units"]))
            if holes.get("bolt_circle_units"):
                shared.append((f"bolt_circle_candidate_{sym}",
                               val / holes["bolt_circle_units"]))
    if conc and known.get("bore_diameter"):
        # Bore anchor only if one concentric circle is plausibly it
        # under an extent scale (avoid anchoring on the boss).
        for c in conc:
            shared.append((f"bore_candidate_{c['diameter']:.1f}",
                           known["bore_diameter"] / c["diameter"]))
    best = None
    for hyp in hyps or [[]]:
        scale, names, spread = _scale_consensus(hyp + shared)
        if scale is None:
            continue
        # Bore-candidate anchors are mutually exclusive alternatives;
        # at most one may support the consensus.
        support = len(names)
        for prefix in ("bore_candidate", "hole_dia_candidate",
                       "spacing_candidate", "bolt_circle_candidate"):
            grp = [n for n in names if n.startswith(prefix)]
            support -= max(0, len(grp) - 1)
        # Same remaining symbol corroborating via two candidate
        # groups (2-hole spacing == bolt circle) is one evidence.
        _cand_syms = [n.rsplit("_", 1)[-1] for n in names
                      if "_candidate_" in n]
        support -= len(_cand_syms) - len(set(_cand_syms))
        # Candidate anchors alone never calibrate scale: at least
        # one known-role anchor (extent / bound hole / bore) must
        # sit in the consensus, else support collapses to 1.
        if not any(n.startswith("extent_") or n in (
                "hole_diameter", "hole_spacing", "bolt_circle")
                or n.startswith("bore_candidate")
                or n.startswith("symbol_span_") for n in names):
            support = min(support, 1)
        key = (support, -spread)
        if best is None or key > best[0]:
            best = (key, scale, names, spread, support)
    if best is None:
        return {"view_type": view.get("view_type"), "scale": None,
                "anchors": [], "scale_spread_rel": None,
                "exact_scale": False, "concentric": [], "holes": None}
    _, scale, names, spread, support = best
    exact = support >= 2 and spread <= EXACT_SCALE_SPREAD
    conc_out = []
    for c in conc:
        dia_mm = c["diameter"] * scale
        matches = sorted(
            ({"symbol": s, "value_mm": v,
              "residual_mm": round(abs(dia_mm - v), 3)}
             for s, v in remaining.items()),
            key=lambda m: m["residual_mm"])
        near = [m for m in matches
                if m["residual_mm"] <= max(2.0, CANDIDATE_WINDOW_REL
                                           * m["value_mm"])]
        margin = (near[1]["residual_mm"] - near[0]["residual_mm"]
                  if len(near) > 1 else None)
        conc_out.append({
            "diameter_units": round(c["diameter"], 3),
            "diameter_mm": round(dia_mm, 3),
            "cx": c["cx"], "cy": c["cy"],
            "matches": near,
            "margin_mm": round(margin, 3) if margin is not None else None,
            "exact_symbol": (near[0]["symbol"] if near and exact
                             and near[0]["residual_mm"]
                             <= EXACT_RESIDUAL_MM
                             and (margin is None or margin >= MARGIN_MM)
                             else None),
        })
    holes_out = None
    if holes:
        holes_out = {
            "count": holes["count"],
            "diameter_mm": round(holes["diameter_units"] * scale, 3),
            "spacing_mm": (round(holes["spacing_units"] * scale, 3)
                           if holes.get("spacing_units") else None),
            "bolt_circle_mm": (round(holes["bolt_circle_units"] * scale, 3)
                               if holes.get("bolt_circle_units") else None),
            "centers_rel_mm": (
                [[round((x - center[0]) * scale, 3),
                  round((y - center[1]) * scale, 3)]
                 for x, y in holes["centers"]] if center else None),
        }
    return {"view_type": view.get("view_type"),
            "scale_mm_per_unit": round(scale, 6),
            "anchors": names, "anchor_support": support,
            "scale_spread_rel": round(spread, 5),
            "exact_scale": exact,
            "concentric": conc_out, "holes": holes_out,
            "center": list(center) if center else None}


def leader_targets(views: List[Dict[str, Any]],
                   leaders: List[Dict[str, Any]],
                   arrow_tips: List[Tuple[float, float]],
                   thin_segs: List[Tuple[float, float, float, float]]
                   ) -> List[Dict[str, Any]]:
    """Assign leader labels to circles via tip-on-circumference +
    thin-segment chain from tip to label bbox."""
    # Endpoint graph over thin segments (quantized to 1 unit).
    graph: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
    for s in thin_segs or []:
        try:
            x1, y1, x2, y2 = (float(s[0]), float(s[1]),
                              float(s[2]), float(s[3]))
        except (TypeError, ValueError, IndexError):
            continue
        graph.setdefault((round(x1), round(y1)), []).append((x2, y2))
        graph.setdefault((round(x2), round(y2)), []).append((x1, y1))
    all_circles = []
    for vi, v in enumerate(views or []):
        for c in _circles(v):
            all_circles.append((vi, c))
    out = []
    for tip in arrow_tips or []:
        tx, ty = float(tip[0]), float(tip[1])
        on = [(vi, c) for vi, c in all_circles
              if abs(math.hypot(tx - c["cx"], ty - c["cy"])
                     - c["diameter"] / 2.0)
              <= max(1.5, 0.03 * c["diameter"])]
        if len(on) != 1:
            continue  # no circle or ambiguous circumference
        # BFS through leader segments from the tip (bounded).
        seen = {(round(tx), round(ty))}
        frontier = [(tx, ty)]
        reached = [(tx, ty)]
        for _ in range(6):
            nxt = []
            for px, py in frontier:
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for q in graph.get((round(px) + dx,
                                            round(py) + dy), []):
                            k = (round(q[0]), round(q[1]))
                            if k not in seen:
                                seen.add(k)
                                nxt.append(q)
                                reached.append(q)
            frontier = nxt
            if not frontier or len(seen) > 400:
                break
        labels = []
        for ld in leaders or []:
            bb = ld.get("bbox") or []
            if len(bb) != 4:
                continue
            if any(bb[0] - 8 <= px <= bb[2] + 8
                   and bb[1] - 8 <= py <= bb[3] + 8
                   for px, py in reached[1:]):
                labels.append(ld)
        if len(labels) == 1:
            vi, c = on[0]
            out.append({"view_index": vi,
                        "circle_diameter_units": round(c["diameter"], 3),
                        "cx": c["cx"], "cy": c["cy"],
                        "leader": labels[0]})
    return out


def assign_depiction(views: Optional[List[Dict[str, Any]]],
                     known: Dict[str, float],
                     remaining: Dict[str, float],
                     leaders: Optional[List[Dict[str, Any]]] = None,
                     arrow_tips: Optional[List[Tuple[float, float]]] = None,
                     thin_segs: Optional[List[Tuple[float, float,
                                                     float, float]]] = None,
                     scale_anchors: Sequence[Tuple[str, float]] = ()
                     ) -> Dict[str, Any]:
    """Full depiction assignment; best view = most exact evidence."""
    views = views or []
    per_view = [_view_assignment(v, known, remaining,
                                 scale_anchors=scale_anchors)
                for v in views]
    targets = leader_targets(views, leaders or [], arrow_tips or [],
                             thin_segs or [])
    # Attach leader-explicit values to concentric circles: a leader
    # naming a remaining symbol (or an explicit diameter value)
    # targeted at a circle is exact evidence for that circle,
    # independent of scale calibration.
    for t in targets:
        va = per_view[t["view_index"]]
        for c in va.get("concentric") or []:
            if abs(c["diameter_units"]
                   - t["circle_diameter_units"]) <= 1.0 \
                    and math.hypot(c["cx"] - t["cx"],
                                   c["cy"] - t["cy"]) <= 2.0:
                c["leader"] = t["leader"]
    def score(va: Dict[str, Any]) -> Tuple[int, int, int, int, float]:
        conc = va.get("concentric") or []
        known = any(n.startswith("extent_") or n in (
            "hole_diameter", "hole_spacing", "bolt_circle")
            or n.startswith("bore_candidate")
            or n.startswith("symbol_span_")
            for n in va.get("anchors") or [])
        return (sum(1 for c in conc if c.get("exact_symbol")
                    or c.get("leader")),
                1 if known else 0,
                1 if va.get("exact_scale") else 0,
                len(conc),
                -(va.get("scale_spread_rel") or 1.0))
    best_idx = max(range(len(per_view)),
                   key=lambda i: score(per_view[i]), default=None)
    return {"views": per_view, "best_view_index": best_idx,
            "leader_targets": targets}
