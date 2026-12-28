"""Multi-view orthographic understanding, consistency checks, and parameter inference."""
from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _to_mm(val: float, unit: str) -> float:
    return val * 25.4 if unit == "in" else val


# ---------------------------------------------------------------------------
# Phase 13: clarification consolidation. When every blocker on a sheet
# (apart from a units confirmation, which stays separate) is the same
# class -- an undimensioned feature depth (counterbore / tapped bore /
# cross-hole) plus bound-callout echoes of that same feature -- the
# engineer gets ONE precise question naming each feature and its missing
# depth, instead of a stack of near-duplicate statements. Any blocker
# outside that class (unclosed profile, unassigned circles, ...) leaves
# the list untouched: consolidation must never bury a distinct blocker.
# ---------------------------------------------------------------------------

_DEPTH_ITEM_RE = re.compile(
    r"counterbore depth not determined"
    r"|tapped bore depth"
    r"|cross-hole face/depth"
    r"|depth(?:/axial extent)? not (?:determined|dimensioned)"
    r"|step/pocket depth .*? not dimensioned",
    re.IGNORECASE,
)
_BOUND_ECHO_RE = re.compile(
    r"^Bound dimension '(?P<text>[^']*)' \((?P<kind>[a-z_]+), (?P<desc>[^)]*)\)"
    r" is not modeled within",
)
# Bound echoes that can belong to an undimensioned-depth feature: the
# thread callout itself, its dual-unit major diameter, a set-screw hex
# socket (explicit-unit + hex callout pair), or a depth callout.
_ECHO_KINDS_THREAD = {"thread_callout", "dual_unit_dimension",
                      "explicit_unit_dimension", "hex_callout", "depth_callout"}
_ECHO_KINDS_PLAIN = {"depth_callout"}


def _depth_clause(item: str) -> str:
    """One precise 'what is the missing depth of X' clause per depth item."""
    m = re.match(
        r"(\d+) identical counterbore\(s\) (Ø[\d.]+ mm) around hole (Ø[\d.]+ mm)",
        item)
    if m:
        return (f"the depth of the {m.group(1)} identical counterbore(s) "
                f"{m.group(2)} around hole {m.group(3)} "
                f"(counterbore depth not determined by callout or "
                f"companion elevation)")
    m = re.match(r"(Counterbored slot modeled [^—]+?)\s*—\s*counterbore depth", item)
    if m:
        return (f"the depth of the {m.group(1).strip()} "
                f"(counterbore depth not determined by callout or "
                f"companion elevation)")
    m = re.match(
        r"Thread (\S+) depiction circle\(s\) ([^—]+?)\s*—\s*tapped bore depth", item)
    if m:
        return (f"the tapped-bore depth/axial extent of the {m.group(1)} "
                f"thread (depiction circle(s) {m.group(2).strip()}; "
                f"not dimensioned in the elevation)")
    m = re.search(
        r"paired edge lines at ([\d., ]+) mm from the short ends", item)
    if m:
        # Section plane inside the strip proves the strip band itself is
        # at base thickness; the adjacent face level across those edges
        # is what no view dimensions.
        return (f"the step height/depth of the base-region face behind "
                f"the paired edge lines at {m.group(1).strip()} mm from "
                f"the short ends (the section plane lies within the "
                f"strip, so it shows the strip band at base thickness "
                f"but not the adjacent face level; that step is not "
                f"modeled)")
    # Generic depth blocker: keep its own wording, minus the boilerplate tail.
    clause = re.sub(r";?\s*confirm (?:thread )?depth before VERIFIED\.?$", "", item)
    return f"the missing depth in: {clause.rstrip('.')}"


def consolidate_depth_clarifications(missing_info: List[str]) -> List[str]:
    """Collapse same-class undimensioned-depth blockers into one question.

    Fires only when (a) at least one explicit depth blocker exists and
    (b) every other non-units blocker is a bound-callout echo that can
    belong to that depth feature. Otherwise returns the list unchanged.
    """
    items = [str(m) for m in (missing_info or []) if str(m).strip()]
    if len(items) < 1:
        return items
    units = [m for m in items
             if "units assumed" in m.lower() or "units not stated" in m.lower()]
    rest = [m for m in items if m not in units]
    depth_items: List[str] = []
    echoes: List[re.Match] = []
    cross_holes: Dict[str, Dict[str, Any]] = {}
    for m in rest:
        ch = re.search(
            r"companion circle\(s\) .*? at (\([\d.]+, [\d.]+\) mm) not assigned"
            r" — thread (\S+) depiction \(major (Ø[\d.]+ mm)\);"
            r" cross-hole face/depth", m)
        if ch:
            grp = cross_holes.setdefault(
                ch.group(2), {"major": ch.group(3), "positions": []})
            grp["positions"].append(ch.group(1))
            continue
        if _DEPTH_ITEM_RE.search(m):
            depth_items.append(m)
            continue
        echo = _BOUND_ECHO_RE.match(m)
        if echo:
            echoes.append(echo)
            continue
        return items  # distinct blocker class: never consolidate
    if not depth_items and not cross_holes:
        return items
    has_thread_depth = bool(cross_holes) or any(
        "thread" in m.lower() or "tapped" in m.lower() for m in depth_items)
    allowed = _ECHO_KINDS_THREAD if has_thread_depth else _ECHO_KINDS_PLAIN
    if any(e.group("kind") not in allowed for e in echoes):
        return items

    clauses = [_depth_clause(m) for m in depth_items]
    for designation, grp in cross_holes.items():
        pos = ", ".join(grp["positions"])
        n = len(grp["positions"])
        clauses.append(
            f"the face and depth of the {n}× {designation} cross-hole(s) "
            f"(side-view companion circles at {pos}; thread {designation} "
            f"depiction, major {grp['major']}; cross-hole face/depth not "
            f"determined by the generic plate builder)")
    question = ("One clarification needed — what is "
                + ", and what is ".join(clauses) + "?")
    if echoes:
        named = "; ".join(
            f"'{e.group('text')}' ({e.group('kind')}, {e.group('desc')})"
            for e in echoes)
        question += (
            f" The bound callout(s) {named} are likewise not modeled "
            f"within ±0.1 mm — please confirm they dimension the "
            f"feature(s) above and not a separate feature.")
    question += " VERIFIED is blocked until this depth is confirmed."
    return units + [question]


# ---------------------------------------------------------------------------
# Phase 12: envelope / thickness tagging + view pairing / scale consistency.
#
# Dimension data reaching this engine is usually unbound text extraction
# ({kind, value, unit, raw_text, confidence}); bound dimension-line data may
# additionally carry a measured span (span_px / measured_span_pt / tip1+tip2 /
# line_bbox+orientation, axis, view_type). Tagging therefore works in tiers:
#   1. explicit kind tags (length/width/height/thickness),
#   2. bound-span vs view-extent (span ~= view extent -> envelope on that
#      axis; side/front minor-axis span -> thickness/height), cross-checked
#      against the per-view scale from other bound dims at the +-0.5% gate,
#   3. unbound cross-checks (largest corroborated candidate -> length;
#      aspect-ratio-consistent candidate -> width; aligned companion-view
#      minor extent -> height), each requiring a unique winner.
# Anything ambiguous stays untagged -> NEEDS CLARIFICATION, and untagged
# envelope values are reported as assumed defaults so downstream code never
# calibrates a scale on a mismatched envelope/view pairing.
# ---------------------------------------------------------------------------

_SCALE_GATE_REL = 0.005  # +-0.5% scale gate (unchanged)
_LINEAR_KINDS = {"unknown", "linear", "length", "width", "height", "thickness", "wall_thickness"}


def _dim_span(d: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Measured dimension-line span, if this dim is bound to a dimension line."""
    span = None
    for key in ("span_px", "measured_span_pt", "measured_span_px", "length_px", "span"):
        if d.get(key):
            try:
                span = float(d[key])
            except (TypeError, ValueError):
                span = None
            if span:
                break
    axis = str(d.get("axis") or d.get("orientation") or "").upper()
    axis = {"H": "H", "HORIZONTAL": "H", "V": "V", "VERTICAL": "V"}.get(axis)
    t1, t2 = d.get("tip1"), d.get("tip2")
    if t1 and t2:
        try:
            dx, dy = abs(float(t2[0]) - float(t1[0])), abs(float(t2[1]) - float(t1[1]))
        except (TypeError, ValueError, IndexError):
            dx = dy = 0.0
        if span is None and (dx or dy):
            span = max(dx, dy)
        if axis is None and (dx or dy):
            axis = "H" if dx >= dy else "V"
    if span is None and d.get("line_bbox"):
        lb = d["line_bbox"]
        try:
            dx, dy = abs(float(lb[2]) - float(lb[0])), abs(float(lb[3]) - float(lb[1]))
            span = max(dx, dy) or None
            if axis is None and span:
                axis = "H" if dx >= dy else "V"
        except (TypeError, ValueError, IndexError):
            pass
    if not span or span <= 0:
        return None
    return {"span": span, "axis": axis, "view_type": d.get("view_type")}


def _linear_candidates(
    dims: List[Dict[str, Any]], default_unit: str
) -> Dict[str, Any]:
    """Sanitized linear-dimension candidates in mm.

    Removes title-block years, dual-unit duplicates (the same physical dim
    stated in mm and inches is ONE candidate, corroborated), diameter-value
    duplicates, and lone uncorroborated outliers far above every other dim
    (misparsed callouts). Rejections are recorded with reasons.
    """
    dia_values = [
        _to_mm(float(d["value"]), d.get("unit", default_unit))
        for d in dims
        if d.get("kind") == "diameter" and float(d.get("confidence", 0.8)) >= 0.45
    ]
    raw: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for d in dims:
        kind = d.get("kind", "unknown")
        if kind not in _LINEAR_KINDS or d.get("unit") == "deg":
            continue
        if float(d.get("confidence", 0.8)) < 0.45:
            continue
        try:
            v = _to_mm(float(d["value"]), d.get("unit", default_unit))
        except (TypeError, ValueError, KeyError):
            continue
        if v <= 0.1 or v > 9000.0:
            continue
        raw_text = str(d.get("raw_text") or d.get("label") or "")
        # Parsed value must agree with the number actually written: fraction
        # and decimal misparses (e.g. a fractional-inch callout read as whole
        # inches) must never seed the envelope.
        m_num = re.search(r"\d+(?:\.\d+)?|\.\d+", raw_text)
        if m_num and not (d.get("tolerance") and "-" in raw_text):
            written = float(m_num.group(0))
            try:
                parsed = float(d["value"])
            except (TypeError, ValueError, KeyError):
                parsed = written
            if abs(written - parsed) > max(0.01, 0.01 * parsed):
                rejected.append({"value_mm": round(v, 3), "raw_text": raw_text,
                                 "reason": "parsed value inconsistent with written number"})
                continue
        # A bare number that merely restates a diameter callout is not linear.
        if kind in ("unknown", "linear") and any(
            abs(v - dv) <= max(0.1, 0.005 * dv) for dv in dia_values
        ) and ("Ø" in raw_text or "ø" in raw_text or "dia" in raw_text.lower()):
            rejected.append({"value_mm": round(v, 3), "raw_text": raw_text,
                             "reason": "restates a diameter callout"})
            continue
        raw.append({
            "value_mm": v, "kind": kind, "unit": d.get("unit", default_unit),
            "raw_text": raw_text, "dim": d, "span_info": _dim_span(d),
        })

    # Cluster near-equal values: dual-unit pairs / repeats corroborate a dim.
    raw.sort(key=lambda c: c["value_mm"])
    clusters: List[List[Dict[str, Any]]] = []
    for c in raw:
        if clusters and abs(c["value_mm"] - clusters[-1][0]["value_mm"]) <= max(
            0.15, 0.006 * clusters[-1][0]["value_mm"]
        ):
            clusters[-1].append(c)
        else:
            clusters.append([c])
    candidates: List[Dict[str, Any]] = []
    for cl in clusters:
        units = {c["unit"] for c in cl}
        explicit = [c for c in cl if c["kind"] not in ("unknown", "linear")]
        # Canonical value: explicit-kind first, then mm-stated, then median.
        canon = explicit[0] if explicit else next(
            (c for c in cl if c["unit"] == "mm"), cl[len(cl) // 2])
        candidates.append({
            "value_mm": round(float(canon["value_mm"]), 3),
            "kind": canon["kind"],
            "corroborated": len(units) > 1 or len(cl) > 1 or bool(explicit),
            "dual_unit": len(units) > 1,
            "occurrences": len(cl),
            "raw_texts": [c["raw_text"] for c in cl],
            "members": cl,
        })
    candidates.sort(key=lambda c: -c["value_mm"])

    # Reject title-block years and lone uncorroborated mega-outliers: a real
    # envelope dim is corroborated (dual-unit / repeat / explicit kind) or at
    # least within a plausible ratio of the next-largest real dim.
    # Reject only values far above the corroborated bulk (a year and a
    # misparsed mega-value can both sit above the real envelope dim). Normal
    # gaps between spacing and thickness dims must never cascade.
    corroborated = [c["value_mm"] for c in candidates if c["corroborated"]]
    ref = max(corroborated) if corroborated else None
    kept: List[Dict[str, Any]] = []
    for i, c in enumerate(candidates):
        is_year = any(re.fullmatch(r"(19|20)\d\d", t.strip()) for t in c["raw_texts"])
        reason = None
        if ref is not None and not c["corroborated"] and c["value_mm"] > 4.0 * ref:
            reason = ("title-block year, not a dimension" if is_year else
                      "lone uncorroborated outlier >4x largest corroborated dimension")
        elif is_year and ref is not None and c["value_mm"] > 3.0 * ref:
            reason = "title-block year, not a dimension"
        elif (ref is None and i == 0 and len(candidates) > 1
              and c["value_mm"] > 4.0 * candidates[1]["value_mm"]):
            reason = ("title-block year, not a dimension" if is_year else
                      "lone uncorroborated outlier >4x next-largest dimension")
        if reason:
            rejected.append({"value_mm": c["value_mm"],
                             "raw_text": c["raw_texts"][0] if c["raw_texts"] else "",
                             "reason": reason})
        else:
            kept.append(c)
    return {"candidates": kept, "rejected": rejected}


def _usable_views(
    detected_views: List[Dict[str, Any]], geometry: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Orthographic views with bounds, excluding isometric and title strips."""
    sheet_h = float(geometry.get("image_height_px") or 0) or None
    views = []
    for v in detected_views:
        b = v.get("bounds") or {}
        if v.get("view_type") == "isometric" or not b:
            continue
        try:
            w, h, x, y = float(b["w"]), float(b["h"]), float(b["x"]), float(b["y"])
        except (KeyError, TypeError, ValueError):
            continue
        if w <= 20 or h <= 20:
            continue
        # Wide shallow strip along the sheet bottom is a title block, not a view.
        if sheet_h and y >= 0.80 * sheet_h and w / h > 2.5 and h < 0.16 * sheet_h:
            continue
        views.append({"view_type": v.get("view_type"), "x": x, "y": y, "w": w, "h": h,
                      "confidence": float(v.get("confidence", 0.7))})
    # A 'top' view at sheet scale shares one extent with the front width
    # and the other with the side width. An ordinate-dimension label
    # strip segments as a wide shallow 'top' matching neither; only a
    # gross (>40%) mismatch on the better orientation excludes it.
    by_type = {v["view_type"]: v for v in views}
    if all(k in by_type for k in ("front", "side", "top")):
        fw, sw = by_type["front"]["w"], by_type["side"]["w"]
        tw, th = by_type["top"]["w"], by_type["top"]["h"]
        if min(fw, sw, tw, th) > 0:
            err = min(max(abs(tw - fw) / fw, abs(th - sw) / sw),
                      max(abs(tw - sw) / sw, abs(th - fw) / fw))
            if err > 0.40:
                views = [v for v in views if v["view_type"] != "top"]
    return views


def _view_pairing(views: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Projection-alignment pairing: views sharing an x-range are vertically
    aligned (same width axis); sharing a y-range, horizontally aligned."""
    pairs = []
    for i, a in enumerate(views):
        for b in views[i + 1:]:
            xo = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
            yo = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
            if xo >= 0.6 * min(a["w"], b["w"]):
                pairs.append({"views": [a["view_type"], b["view_type"]],
                              "alignment": "vertical", "shared_axis": "width",
                              "overlap_frac": round(xo / min(a["w"], b["w"]), 3)})
            elif yo >= 0.6 * min(a["h"], b["h"]):
                pairs.append({"views": [a["view_type"], b["view_type"]],
                              "alignment": "horizontal", "shared_axis": "height",
                              "overlap_frac": round(yo / min(a["h"], b["h"]), 3)})
    return pairs


def _tag_envelope(
    detected_views: List[Dict[str, Any]],
    dims: List[Dict[str, Any]],
    geometry: Dict[str, Any],
    default_unit: str,
) -> Dict[str, Any]:
    """Tag length/width/height with provenance; ambiguous roles stay untagged."""
    cand_info = _linear_candidates(dims, default_unit)
    candidates = cand_info["candidates"]
    views = _usable_views(detected_views, geometry)
    pairing = _view_pairing(views)
    tags: Dict[str, Optional[Dict[str, Any]]] = {"length": None, "width": None, "height": None}
    ambiguous: List[str] = []

    def _set(role: str, value: float, provenance: str, **extra: Any) -> bool:
        cur = tags[role]
        if cur is not None:
            if abs(cur["value_mm"] - value) <= max(0.1, _SCALE_GATE_REL * value):
                return True  # agreeing cross-check
            ambiguous.append(
                f"{role}: conflicting tags {cur['value_mm']:g} mm ({cur['provenance']}) "
                f"vs {value:g} mm ({provenance})")
            tags[role] = None
            return False
        tags[role] = {"value_mm": round(float(value), 3), "provenance": provenance, **extra}
        return True

    # Tier 1: explicit kind tags.
    for c in candidates:
        role = {"length": "length", "width": "width", "height": "height",
                "thickness": "height", "wall_thickness": "height"}.get(c["kind"])
        if role:
            _set(role, c["value_mm"], "explicit_kind")

    # Tier 2: bound dimension spans vs view extents.
    bound = []
    for c in candidates:
        for m in c["members"]:
            si = m.get("span_info")
            if si and si["axis"]:
                bound.append({"value_mm": c["value_mm"], "span": si["span"],
                              "axis": si["axis"], "view_type": si["view_type"]})
    scale_info: Dict[str, Any] = {"calibrated": False, "residual_rel": None,
                                  "basis": None}
    if bound:
        # Per-view scale from bound dims; inliers must agree within +-0.5%.
        ratios = sorted(b["value_mm"] / b["span"] for b in bound)
        med = ratios[len(ratios) // 2]
        inliers = [b for b in bound
                   if abs(b["value_mm"] / b["span"] - med) <= _SCALE_GATE_REL * med]
        if len(inliers) >= 2:
            resid = max(abs(b["value_mm"] / b["span"] - med) / med for b in inliers)
            scale_info = {"calibrated": True, "residual_rel": round(resid, 6),
                          "mm_per_span_unit": round(med, 6), "basis": "bound_dim_spans",
                          "n_inliers": len(inliers)}
        role_by_view_axis = {
            ("top", "H"): "length", ("top", "V"): "width",
            ("front", "H"): "length", ("front", "V"): "height",
            ("side", "H"): "width", ("side", "V"): "height",
            ("section", "H"): "length", ("section", "V"): "height",
        }
        by_view = {v["view_type"]: v for v in views}
        for b in bound:
            vt = b["view_type"]
            view = by_view.get(vt) if vt else None
            if view is None or (vt, b["axis"]) not in role_by_view_axis:
                continue
            extent = view["w"] if b["axis"] == "H" else view["h"]
            # Never tag/calibrate from a span whose implied scale disagrees
            # with the inlier scale: that is a mismatched pairing.
            if scale_info["calibrated"] and abs(
                b["value_mm"] / b["span"] - med) > _SCALE_GATE_REL * med:
                ambiguous.append(
                    f"bound dim {b['value_mm']:g} mm in {vt} view rejected: implied scale "
                    f"disagrees with bound-dim scale by >0.5% (mismatched pairing)")
                continue
            if b["span"] >= 0.90 * extent:
                # Span ~= view extent on this axis -> envelope dimension.
                # A thin side profile's minor-axis envelope is thickness.
                role = role_by_view_axis[(vt, b["axis"])]
                if vt == "side" and b["axis"] == "H" and view["w"] < 0.35 * view["h"]:
                    role = "height"
                _set(role, b["value_mm"],
                     "bound_span_vs_view_extent", view_type=vt, axis=b["axis"],
                     span=round(b["span"], 2), view_extent=round(extent, 2))

    # Tier 3: unbound cross-checks (unique winner required).
    principal = max(
        (v for v in views if v["view_type"] in ("top", "front")),
        key=lambda v: v["w"] * v["h"], default=None)
    if tags["length"] is None and candidates:
        top = candidates[0]
        second = candidates[1]["value_mm"] if len(candidates) > 1 else None
        if top["corroborated"] or second is None or top["value_mm"] <= 2.5 * second:
            _set("length", top["value_mm"], "largest_corroborated_candidate"
                 if top["corroborated"] else "largest_candidate")
        else:
            ambiguous.append(
                f"length: largest candidate {top['value_mm']:g} mm is uncorroborated and "
                f">2.5x the next candidate; envelope ambiguous")

    rejected_roles: List[str] = []
    # A top principal shows length x width; a front principal shows
    # length x height. Aspect-tag whichever role that view actually shows.
    aspect_role = "width" if (principal and principal["view_type"] == "top") else "height"
    if tags[aspect_role] is None and tags["length"] is not None and principal is not None:
        length = tags["length"]["value_mm"]
        sx = length / principal["w"]
        scored = []
        for c in candidates:
            if c["value_mm"] > length * 1.001:
                continue
            sy = c["value_mm"] / principal["h"]
            resid = abs(sx - sy) / max(sx, sy)
            scored.append((resid, c))
        scored.sort(key=lambda t: t[0])
        if scored:
            best_resid, best = scored[0]
            margin = (scored[1][0] - best_resid) if len(scored) > 1 else 1.0
            # View bounds include annotations, so aspect residuals of a true
            # pairing can reach ~15%; uniqueness margin is the discriminator.
            # Downstream tight-outline calibration still enforces +-0.5%.
            if best_resid <= 0.20 and margin >= 0.05:
                _set(aspect_role, best["value_mm"], "aspect_consistent_candidate",
                     view_type=principal["view_type"],
                     aspect_residual_rel=round(best_resid, 4))
            else:
                rejected_roles.append(aspect_role)
                ambiguous.append(
                    f"{aspect_role}: no unique aspect-consistent candidate for "
                    f"{principal['view_type']} view (best {best['value_mm']:g} mm at "
                    f"{best_resid * 100:.1f}% aspect residual, margin {margin * 100:.1f} pts)")

    if tags["height"] is None and tags["length"] is not None and principal is not None:
        # Aligned companion view (front/side paired with principal by
        # projection alignment): its minor extent predicts thickness/height.
        companions = [v for v in views if v is not principal
                      and v["view_type"] in ("front", "side")]
        aligned = []
        for v in companions:
            xo = min(principal["x"] + principal["w"], v["x"] + v["w"]) - max(principal["x"], v["x"])
            yo = min(principal["y"] + principal["h"], v["y"] + v["h"]) - max(principal["y"], v["y"])
            if xo >= 0.6 * min(principal["w"], v["w"]) or yo >= 0.6 * min(principal["h"], v["h"]):
                aligned.append(v)
        if aligned:
            comp = max(aligned, key=lambda v: v["w"] * v["h"])
            scale_p = tags["length"]["value_mm"] / principal["w"]
            pred = min(comp["w"], comp["h"]) * scale_p
            used = {tags[r]["value_mm"] for r in ("length", "width") if tags[r]}
            scored = sorted(
                ((abs(c["value_mm"] - pred) / max(pred, 1e-9), c) for c in candidates
                 if c["value_mm"] not in used and c["value_mm"] < tags["length"]["value_mm"]),
                key=lambda t: t[0])
            if scored:
                best_resid, best = scored[0]
                margin = (scored[1][0] - best_resid) if len(scored) > 1 else 1.0
                # Minor extents are proportionally far more annotation-inflated
                # than principal aspects, so this cross-check stays strict.
                if best_resid <= 0.08 and margin >= 0.05:
                    _set("height", best["value_mm"], "companion_minor_extent",
                         view_type=comp["view_type"], predicted_mm=round(pred, 2))
                elif "height" not in rejected_roles:
                    rejected_roles.append("height")

    # Scale consistency of the final pairing: try the swapped assignment and
    # reject (never calibrate) a grossly mismatched inferred pairing.
    if (tags["length"] and tags["width"] and principal is not None
            and principal["view_type"] == "top"):
        length, width = tags["length"]["value_mm"], tags["width"]["value_mm"]
        def _resid(a: float, b: float) -> float:
            sx_, sy_ = a / principal["w"], b / principal["h"]
            return abs(sx_ - sy_) / max(sx_, sy_)
        resid, resid_swap = _resid(length, width), _resid(width, length)
        if resid_swap <= _SCALE_GATE_REL and resid > _SCALE_GATE_REL and resid_swap < resid / 3:
            tags["length"], tags["width"] = tags["width"], tags["length"]
            tags["length"]["provenance"] += "+repaired_swap"
            tags["width"]["provenance"] += "+repaired_swap"
            length, width, resid = width, length, resid_swap
        inferred = all(t["provenance"].split("+")[0] in (
            "largest_corroborated_candidate", "largest_candidate",
            "aspect_consistent_candidate") for t in (tags["length"], tags["width"]))
        if resid > 0.40 and inferred:
            ambiguous.append(
                f"width: envelope/view pairing rejected (aspect residual "
                f"{resid * 100:.1f}%); refusing to calibrate on mismatched pairing")
            tags["width"] = None
            if "width" not in rejected_roles:
                rejected_roles.append("width")
        elif not scale_info["calibrated"]:
            scale_info = {"calibrated": resid <= _SCALE_GATE_REL,
                          "residual_rel": round(resid, 6),
                          "sx_mm_per_px": round(length / principal["w"], 6),
                          "sy_mm_per_px": round(width / principal["h"], 6),
                          "basis": "envelope_vs_principal_view_bounds",
                          "note": ("view bounds include annotations; tight-outline "
                                   "calibration must still pass +-0.5%")}

    return {
        "tags": tags,
        "candidates_mm": [c["value_mm"] for c in candidates],
        "rejected_candidates": cand_info["rejected"],
        "view_pairing": pairing,
        "usable_views": views,
        "scale": scale_info,
        "ambiguous": ambiguous,
        "rejected_roles": rejected_roles,
    }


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

    # Envelope/thickness tagging from bound spans, explicit kinds, and
    # cross-checked candidates (ambiguous roles stay untagged).
    envelope = _tag_envelope(detected_views, extracted_dims, geometry, default_unit)
    env_tags = envelope["tags"]

    # Check if we have explicit dimensions for key roles
    dim_kinds = {d.get("kind") for d in extracted_dims}
    if not extracted_dims:
        missing_info.append(
            "No explicit dimension text was extracted. Verify all primary dimensions manually before generating the CAD solid."
        )
    else:
        if env_tags["length"] is None and "diameter" not in dim_kinds:
            missing_info.append("Primary length or outer diameter not explicitly tagged.")
        if env_tags["height"] is None and "hole_depth" not in dim_kinds:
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
    suggested = _infer_parameters(geometry, extracted_dims, default_unit, projection, envelope)
    for k_def in suggested.pop("_assumed_defaults_used", []):
        if (k_def in ("length", "width", "height")
                and suggested.get(k_def) in envelope["candidates_mm"]):
            missing_info.append(
                f"Primary '{k_def}' dimension could not be tagged unambiguously from "
                f"dimension/view evidence (seeded {suggested.get(k_def):g} mm for display "
                f"only — engineer confirmation required; no scale calibration on this pairing)."
            )
        else:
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
                    # Demand a section only when internal geometry is actually
                    # undetermined. Fully dimensioned prismatic parts and
                    # through-hole-only parts need no section view.
                    _dims_complete = all(env_tags[r] is not None
                                         for r in ("length", "width", "height"))
                    _internal_text = " ".join(
                        str(t.get("text", "")) for t in texts).lower()
                    _undetermined_internal = bool(re.search(
                        r"\b(blind|cavity|pocket|internal bore|bore depth)\b",
                        _internal_text)) or (
                        "hole_depth" in dim_kinds and not _dims_complete)
                    _through_holes_only = bool(
                        dim_kinds & {"diameter", "thread"}) and not _undetermined_internal
                    if _undetermined_internal or not (_dims_complete or _through_holes_only or (
                        suggested.get("part_type") == "plate_with_holes"
                        and (suggested.get("holes") or int(suggested.get("hole_pattern_count") or 0) > 0)
                        and not counts.get("hidden_lines")
                    )):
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

    # Phase 13: one precise depth question when that is the sole blocker class.
    missing_info = consolidate_depth_clarifications(missing_info)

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
        "envelope_tagging": envelope,
        "drawing_ir": drawing_ir,
    }


def _infer_parameters(
    geometry: Dict[str, Any],
    dims: List[Dict[str, Any]],
    default_unit: str,
    projection: str,
    envelope: Optional[Dict[str, Any]] = None,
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

    # Seed candidates are the sanitized linear candidates (dual-unit deduped,
    # title-block years / diameter restatements / lone outliers removed), so a
    # copyright year or inch restatement can never seed the envelope.
    if envelope is None:
        envelope = _tag_envelope([], dims, geometry, default_unit)
    env_tags = envelope["tags"]
    unknowns_sorted = list(envelope["candidates_mm"])

    # Primary dimensions strictly from explicit callouts or vector DXF/SVG geometry (flag any missing!)
    assumed_defaults: List[str] = []
    length = lengths[0] if lengths else None
    width = widths[0] if widths else None
    height = heights[0] if heights else (thicks[0] if thicks else None)

    # Tagged envelope roles (bound-span / cross-checked) win over seeding.
    if env_tags["length"] is not None:
        length = env_tags["length"]["value_mm"]
    if env_tags["width"] is not None:
        width = env_tags["width"]["value_mm"]
    if env_tags["height"] is not None:
        height = env_tags["height"]["value_mm"]

    bbox_seeded = set()
    if length is None and source_type in ("vector_dxf", "vector_svg") and bbox and bbox["width"] >= 1:
        length = round(float(bbox["width"]), 2)
        bbox_seeded.add("length")
    if width is None and source_type in ("vector_dxf", "vector_svg") and bbox and bbox["height"] >= 1:
        width = round(float(bbox["height"]), 2)
        bbox_seeded.add("width")

    if length is None and len(unknowns_sorted) >= 1:
        length = unknowns_sorted[0]
    if width is None and len(unknowns_sorted) >= 2:
        width = unknowns_sorted[1]
    if height is None and len(unknowns_sorted) >= 3 and unknowns_sorted[2] <= (length or 100) * 0.6:
        height = unknowns_sorted[2]

    # Envelope roles whose pairing evidence was examined and rejected are
    # assumed defaults even when a display seed exists: downstream scale
    # calibration must never run on a mismatched envelope/view pairing (the
    # 93-98% sx/sy residual failure mode). Roles with no pairing evidence
    # either way keep their seed (missing_info still blocks the verdict).
    rejected_roles = set(envelope.get("rejected_roles") or [])
    for role, val in (("length", length), ("width", width), ("height", height)):
        if (val and env_tags[role] is None and role not in bbox_seeded
                and (role == "length" or role in rejected_roles)):
            assumed_defaults.append(role)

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
        "_envelope_tags": {r: (env_tags[r] or {}).get("provenance") for r in env_tags},
        "_assumed_defaults_used": assumed_defaults,
    }
