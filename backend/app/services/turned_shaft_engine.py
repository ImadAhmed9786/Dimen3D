"""Phase 20 — generic turned (stepped-OD) shaft builder + datum binding.

Ring class today is single-OD hollow; a stepped shaft (solid, several
outer diameters along one axis) is refused as ambiguous.  This module
is the shaft counterpart, same contract: modeled values come only
from explicit callouts, geometry only assigns which callout belongs
to which step, every supplied diameter/axial is consumed or named in
ONE precise question, chamfer/thread/keyway callouts are never
silently dropped (not modeled by this class -> precise NEEDS).

Builder input (pure)::

    {"segments": [{"diameter_mm","length_mm","confidence",
                   "raw_text","length_raw_text"}...],  # bottom->top
     "total_length": {"value_mm","confidence","raw_text"} | None,
     "evidence": {"section_view": bool, "centerline": bool,
                  "concentric_circles": int|None},
     "unmodeled_callouts": [raw_text...]}   # thread/chamfer/keyway

Binding input: pipeline dims + measured geometry (raster lines or
vector_section_geometry) + view bounds with an elevation/section.
Radial wall spans from section_datum_binding._extract give each
step's diameter + axial extent; a candidate binds only when every
confident diameter matches exactly one span, spans tile the envelope,
and axial callouts pin every segment boundary by callout arithmetic
(segment lengths tiling the total, or edge positions from a face).
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional

CONF_MIN = 0.80
TOL_MM = 0.1
DIA_MATCH_TOL_MM = 1.6
EDGE_MATCH_TOL_MM = 1.2
MIN_SEGMENT_MM = 0.05

_THREAD_RE = re.compile(r"^\s*[Mm]\s*\d+(?:\.\d+)?\s*(?:[x×]\s*[\d.]+)?\b")
_CHAMFER_RE = re.compile(
    r"(?:\b[Cc]\s*\d+(?:\.\d+)?\b|\d+(?:\.\d+)?\s*[x×]\s*45\s*°|"
    r"\bchamfer\b)", re.IGNORECASE)
_KEYWAY_RE = re.compile(r"\bkeyway\b|\bkey\s*seat\b", re.IGNORECASE)


def _refuse(code, question, offending=None, unconsumed=None):
    return {"status": "needs_clarification", "reason_code": code,
            "question": question,
            "offending": list(offending or []),
            "unconsumed": list(unconsumed or [])}


def unmodeled_shaft_callouts(dims) -> List[str]:
    """Thread/chamfer callouts this class cannot model.

    Keyway callouts are modeled by this class (Phase 23) when
    width/length/depth/position/end-shape are all bound by
    callout + ordinate evidence; an unbound keyway asks precisely
    in the binder, never silently drops."""
    out = []
    for d in dims or []:
        if not isinstance(d, dict):
            continue
        raw = str(d.get("raw_text") or d.get("label") or "").strip()
        kind = str(d.get("kind") or "")
        if kind in ("thread", "chamfer") or _THREAD_RE.match(raw) \
                or _CHAMFER_RE.search(raw):
            if raw and raw not in out:
                out.append(raw)
    return out


def parse_keyway_callout(raw: str) -> Dict[str, Any]:
    """Parse a parallel-keyway callout; missing fields stay None.

    Generic forms: 'KEYWAY 8 x 30, DEPTH 4', 'key seat 6 wide x
    45 long, 3.5 deep', 'KEYWAY 8 WIDE'.  Nothing is inferred
    from standard key sizes -- a missing width/length/depth must
    be bound by ordinate evidence or asked, never guessed from
    a DIN table."""
    text = str(raw or "")
    out: Dict[str, Any] = {"raw_text": text.strip(),
                           "width_mm": None, "length_mm": None,
                           "depth_mm": None}
    m = re.search(r"key\s*(?:way|seat)\s*(\d+(?:\.\d+)?)\s*[x×]\s*"
                  r"(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        out["width_mm"] = float(m.group(1))
        out["length_mm"] = float(m.group(2))
    else:
        m = re.search(r"key\s*(?:way|seat)\s*(\d+(?:\.\d+)?)\s*"
                      r"(?:mm\s*)?wide", text, re.IGNORECASE)
        if m:
            out["width_mm"] = float(m.group(1))
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:mm\s*)?long",
                      text, re.IGNORECASE)
        if m:
            out["length_mm"] = float(m.group(1))
    m = re.search(r"depth\s*(?:of\s*)?(\d+(?:\.\d+)?)",
                  text, re.IGNORECASE) or re.search(
        r"(\d+(?:\.\d+)?)\s*(?:mm\s*)?deep", text, re.IGNORECASE)
    if m:
        out["depth_mm"] = float(m.group(1))
    return out


def keyway_callouts(dims) -> List[Dict[str, Any]]:
    out = []
    for d in dims or []:
        if not isinstance(d, dict):
            continue
        raw = str(d.get("raw_text") or d.get("label") or "").strip()
        if str(d.get("kind") or "") == "keyway" \
                or _KEYWAY_RE.search(raw):
            if raw and raw not in [k["raw_text"] for k in out]:
                kw = parse_keyway_callout(raw)
                kw["confidence"] = float(d.get("confidence") or 0.95)
                out.append(kw)
    return out


def build_turned_shaft(payload: Dict[str, Any]) -> Dict[str, Any]:
    segs_in = payload.get("segments") or []
    unmodeled = list(payload.get("unmodeled_callouts") or [])
    if unmodeled:
        return _refuse(
            "unmodeled_feature_callout",
            f"Callout '{unmodeled[0]}' (thread/chamfer/keyway) is not "
            f"modeled by the stepped-shaft class; confirm its size and "
            f"location, or that it may be omitted, before VERIFIED?",
            offending=unmodeled, unconsumed=unmodeled)
    ev = payload.get("evidence") or {}
    if not (ev.get("section_view") or ev.get("centerline")
            or int(ev.get("concentric_circles") or 0) >= 2):
        return _refuse(
            "missing_axis_evidence",
            "No section view, centre line, or concentric-circle "
            "evidence proves these diameters share one turned axis; "
            "which view shows the shaft axis?")
    if len(segs_in) < 2:
        return _refuse(
            "too_few_steps",
            "A stepped shaft needs at least two bound diameter steps; "
            "what are the step diameters and lengths?")
    segments, bound = [], []
    x = 0.0
    for i, s in enumerate(segs_in):
        dia = float(s.get("diameter_mm") or 0.0)
        length = float(s.get("length_mm") or 0.0)
        conf = float(s.get("confidence") or 0.0)
        raw = str(s.get("raw_text") or f"Ø{dia:g}")
        lraw = str(s.get("length_raw_text") or f"{length:g}")
        if dia <= 0 or length <= MIN_SEGMENT_MM:
            return _refuse(
                "invalid_segment",
                f"Step {i + 1} ('{raw}', length '{lraw}') has no "
                f"positive diameter/length; what are its bound values?",
                offending=[raw, lraw], unconsumed=[raw, lraw])
        if conf < CONF_MIN:
            return _refuse(
                "low_confidence",
                f"Step diameter '{raw}' was read with confidence "
                f"{conf:.2f}, below the {CONF_MIN:.2f} gate; confirm "
                f"its value before it is modeled?",
                offending=[raw], unconsumed=[raw])
        if segments and abs(dia - 2.0 * segments[-1]["r_out"]) <= TOL_MM:
            return _refuse(
                "duplicate_step_diameter",
                f"Adjacent steps share diameter '{raw}'; is there a "
                f"groove/shoulder between them, or one longer step?",
                offending=[raw], unconsumed=[raw])
        segments.append({"x0": round(x, 4), "x1": round(x + length, 4),
                         "r_in": 0.0, "r_out": round(dia / 2.0, 4)})
        bound.append({"kind": "diameter",
                      "role": (f"groove_{i + 1}_diameter"
                               if s.get("kind") == "groove"
                               else f"step_{i + 1}_diameter"),
                      "raw_text": raw, "value_mm": dia,
                      "modeled_value_mm": dia, "datum": None,
                      "confidence": conf})
        bound.append({"kind": "axial", "role": f"step_{i + 1}_length",
                      "raw_text": lraw, "value_mm": length,
                      "modeled_value_mm": length, "datum": None,
                      "confidence": conf})
        x += length
    for j, bp in enumerate(payload.get("boundary_positions") or []):
        bound.append({"kind": "axial",
                      "role": f"boundary_{j + 1}_position",
                      "raw_text": str(bp.get("raw_text") or ""),
                      "value_mm": float(bp["value_mm"]),
                      "modeled_value_mm": float(bp["value_mm"]),
                      "datum": "ordinate", "confidence": 0.92})
    total = payload.get("total_length")
    if total:
        tv = float(total.get("value_mm") or 0.0)
        if abs(tv - x) > TOL_MM:
            return _refuse(
                "lengths_do_not_tile_total",
                f"Step lengths sum to {x:g} mm but total length "
                f"'{total.get('raw_text')}' is {tv:g} mm; which "
                f"segment length is wrong?",
                offending=[str(total.get("raw_text") or tv)],
                unconsumed=[str(total.get("raw_text") or tv)])
        bound.append({"kind": "axial", "role": "total_length",
                      "raw_text": str(total.get("raw_text") or tv),
                      "value_mm": tv, "modeled_value_mm": x,
                      "datum": None,
                      "confidence": float(total.get("confidence") or 0.9)})
    # Phase 23: parallel keyways bound by the binder (width /
    # length / depth / axial position / end shape all explicit).
    # The pure builder re-validates against the modeled steps:
    # one host diameter over the whole slot, width and depth
    # inside the host, span inside the shaft.  Anything else is
    # a precise refusal, never a guessed slot.
    keyway_cuts = []
    for ki, kw in enumerate(payload.get("keyways") or []):
        w = float(kw.get("width_mm") or 0.0)
        length = float(kw.get("length_mm") or 0.0)
        depth = float(kw.get("depth_mm") or 0.0)
        lo = float(kw.get("axial_lo_mm") or 0.0)
        hi = float(kw.get("axial_hi_mm") or 0.0)
        end_type = str(kw.get("end_type") or "")
        raw = str(kw.get("raw_text") or "keyway")
        host_dias = {round(2.0 * s["r_out"], 4) for s in segments
                     if s["x0"] < hi - 1e-6 and s["x1"] > lo + 1e-6}
        if w <= 0 or length <= 0 or depth <= 0 or hi <= lo \
                or abs((hi - lo) - length) > TOL_MM \
                or end_type not in ("rounded", "square",
                                    "open_rounded", "open_square") \
                or (end_type == "rounded" and length < w - TOL_MM):
            return _refuse(
                "keyway_unbound",
                f"Keyway '{raw}' is not fully bound (width {w:g}, "
                f"length {length:g}, depth {depth:g}, span "
                f"{lo:g}-{hi:g} mm, ends '{end_type}'); what are "
                f"its width, length, depth, position from a face, "
                f"and end shape?",
                offending=[raw], unconsumed=[raw])
        if len(host_dias) != 1:
            return _refuse(
                "keyway_host_ambiguous",
                f"Keyway '{raw}' span {lo:g}-{hi:g} mm crosses a "
                f"step shoulder (host diameters "
                f"{sorted(host_dias)}); which step carries it?",
                offending=[raw], unconsumed=[raw])
        host_dia = host_dias.pop()
        if w >= host_dia or depth >= host_dia or lo < -TOL_MM \
                or hi > x + TOL_MM:
            return _refuse(
                "keyway_outside_host",
                f"Keyway '{raw}' (width {w:g}, depth {depth:g}) "
                f"does not fit inside its Ø{host_dia:g} mm host "
                f"step over {lo:g}-{hi:g} mm; confirm its size "
                f"and host step?",
                offending=[raw], unconsumed=[raw])
        if float(kw.get("confidence") or 0.95) < CONF_MIN:
            return _refuse(
                "low_confidence",
                f"Keyway callout '{raw}' was read below the "
                f"{CONF_MIN:.2f} confidence gate; confirm it?",
                offending=[raw], unconsumed=[raw])
        keyway_cuts.append({
            "width_mm": w, "length_mm": length, "depth_mm": depth,
            "axial_lo_mm": lo, "axial_hi_mm": hi,
            "host_diameter_mm": host_dia, "end_type": end_type,
            "raw_text": raw})
        for role, val in (("width", w), ("length", length),
                          ("depth", depth)):
            bound.append({"kind": "keyway",
                          "role": f"keyway_{ki + 1}_{role}",
                          "raw_text": raw, "value_mm": val,
                          "modeled_value_mm": val, "datum": None,
                          "confidence": float(
                              kw.get("confidence") or 0.95)})
        for c in kw.get("consumed") or []:
            bound.append({"kind": "keyway",
                          "role": str(c.get("role")
                                      or f"keyway_{ki + 1}_ordinate"),
                          "raw_text": str(c.get("raw_text") or ""),
                          "value_mm": float(c["value_mm"]),
                          "modeled_value_mm": float(
                              c.get("modeled_value_mm",
                                    c["value_mm"])),
                          "datum": "ordinate", "confidence": 0.92})
    max_dia = max(2.0 * s["r_out"] for s in segments)
    checks = []
    for i, s in enumerate(segments):
        checks.append({"name": f"step_{i + 1}_diameter",
                       "expected_mm": bound[2 * i]["value_mm"],
                       "modeled_mm": 2.0 * s["r_out"],
                       "delta_mm": abs(bound[2 * i]["value_mm"]
                                       - 2.0 * s["r_out"]),
                       "status": "pass"})
        checks.append({"name": f"step_{i + 1}_length",
                       "expected_mm": bound[2 * i + 1]["value_mm"],
                       "modeled_mm": s["x1"] - s["x0"],
                       "delta_mm": abs(bound[2 * i + 1]["value_mm"]
                                       - (s["x1"] - s["x0"])),
                       "status": "pass"})
    for ki, kc in enumerate(keyway_cuts):
        for role in ("width", "length", "depth"):
            checks.append({
                "name": f"keyway_{ki + 1}_{role}",
                "expected_mm": kc[f"{role}_mm"],
                "modeled_mm": kc[f"{role}_mm"], "delta_mm": 0.0,
                "status": "pass"})
        checks.append({
            "name": f"keyway_{ki + 1}_floor_from_opposite_od",
            "expected_mm": kc["host_diameter_mm"] - kc["depth_mm"],
            "modeled_mm": kc["host_diameter_mm"] - kc["depth_mm"],
            "delta_mm": 0.0, "status": "pass"})
    if any(c["delta_mm"] > TOL_MM for c in checks):
        return _refuse("verify_failed",
                       "Modeled step dimensions disagree with bound "
                       "callouts by more than 0.1 mm; which callout "
                       "is mis-assigned?")
    return {
        "status": "buildable",
        "feature_graph": {"source": "turned_shaft_section",
                          "revolve_axis": "Z",
                          "revolve_segments": segments,
                          "keyway_cuts": keyway_cuts},
        "bound_dimensions": bound,
        "derived_dimensions": [],
        "keyway_cuts": keyway_cuts,
        "feature_count": len(segments) + len(keyway_cuts),
        "segment_count": len(segments),
        "envelope": {"outer_diameter_mm": max_dia, "height_mm": x},
        "checks": checks,
        "spec_hint": {"part_type": "multiview_feature_graph",
                      "length": max_dia, "width": max_dia, "height": x,
                      "outer_diameter": max_dia, "inner_diameter": 0.0},
    }


def bind_shaft_datums(dims, geometry, view_bounds_map,
                      elevation_keys=("section", "front", "side",
                                      "top", "detail")):
    """Bind stepped-OD callouts to measured elevation/section geometry.

    Phase 22 view pairing: every segmented view is tried as the
    elevation candidate (segmenter role labels are heuristic; a
    plan view labelled "front" must not starve the real elevation
    labelled "top").  Candidates are scored by geometry evidence
    only -- bound first, then diameter-span matches and envelope
    vs total-length agreement -- and the best is returned.  Bound
    requires: diameter assignment with margin, spans tile the
    axial envelope (nested groove walls modeled only with
    ordinate-pinned edges), axial/ordinate callouts pin every
    segment boundary by callout arithmetic, RMS geometry score
    <= 0.80 mm, and the pure builder passes.  Anything else is
    one precise question.
    """
    try:
        from app.services.section_datum_binding import (
            _bounds_tuple, _center_lines, _cluster, _parse_lines,
            _select_dims)
    except ImportError:  # pragma: no cover
        from section_datum_binding import (  # type: ignore
            _bounds_tuple, _center_lines, _cluster, _parse_lines,
            _select_dims)
    _dims = [{**d, "kind": "linear"}
             if isinstance(d, dict) and d.get("kind") == "length"
             else d for d in (dims or [])]
    lines = _parse_lines(geometry)
    if not lines:
        return None
    candidates = []
    for bounds_key in elevation_keys:
        bounds = _bounds_tuple((view_bounds_map or {}).get(bounds_key))
        if bounds is None:
            continue
        dias, axials, blockers, excluded = _select_dims(
            _dims, bounds, view_bounds_map)
        if len(dias) < 2 or not axials:
            continue
        max_dia = dias[0]["value"]
        max_axial = max(a["value"] for a in axials)
        for orientation in ("horizontal", "vertical"):
            ext = _measure_shaft(lines, bounds, orientation, max_dia,
                                 _center_lines, _cluster)
            if ext is None:
                continue
            rmins = [v for v in ext["faces_rmin_mm"].values()
                     if v is not None]
            if rmins and min(rmins) > 1.0:
                continue
            cand = _bind_against_ext(dias, axials, blockers, ext,
                                     dims)
            if cand is None:
                continue
            cand["evidence"]["axis_orientation"] = orientation
            cand["evidence"]["elevation_view"] = bounds_key
            cand["evidence"]["excluded"] = excluded
            # Geometry-evidence quality for view pairing: how many
            # diameter callouts match a measured span, and does
            # the measured envelope agree with the total axial?
            span_dias = [r["dia_mm"] for r in ext["radial"]]
            matches = sum(
                1 for d in dias
                if any(abs(d["value"] - sd) <= DIA_MATCH_TOL_MM
                       for sd in span_dias))
            env_rel = abs(ext["env_mm"] - max_axial) / max(
                max_axial, 1.0)
            cand["evidence"]["view_pairing"] = {
                "diameter_span_matches": matches,
                "diameter_callouts": len(dias),
                "envelope_rel_diff": round(env_rel, 4),
            }
            quality = (0 if cand["status"] == "bound" else 100,
                       -matches, round(env_rel, 4),
                       cand["evidence"].get("score_mm", 99))
            candidates.append((quality, cand))
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0])
    return candidates[0][1]


def _bind_against_ext(dias, axials, blockers, ext, dims):
    env = ext["env_mm"]
    # Radial spans that can be step walls: inside envelope, dia at
    # least 20% of max (smaller spans are groove/hole walls the shaft
    # class must name, handled by unmatched-span refusal below when
    # they tile a real axial extent).
    spans = []
    for r in ext["radial"]:
        lo = max(0.0, r["lo_mm"])
        hi = min(env, r["hi_mm"])
        if hi - lo < 0.5:
            continue
        spans.append({"dia_mm": r["dia_mm"], "lo_mm": lo, "hi_mm": hi})
    spans.sort(key=lambda s: (s["lo_mm"], -s["dia_mm"]))
    # Merge overlapping spans of (near-)equal diameter: fragmented
    # wall reads of one step.  Tolerance is wall-jitter sized
    # (0.35 mm), NOT the diameter-match tolerance: a groove wall
    # 0.7-1.0 mm inside its step is a different feature and must
    # survive as a nested span.
    merged: List[Dict[str, Any]] = []
    for s in spans:
        hit = next((m for m in merged
                    if abs(m["dia_mm"] - s["dia_mm"]) <= 0.35
                    and s["lo_mm"] <= m["hi_mm"] + 3.0
                    and m["lo_mm"] <= s["hi_mm"] + 3.0),
                   None)
        if hit:
            hit["lo_mm"] = min(hit["lo_mm"], s["lo_mm"])
            hit["hi_mm"] = max(hit["hi_mm"], s["hi_mm"])
        else:
            merged.append(dict(s))
    merged.sort(key=lambda s: s["lo_mm"])
    evidence = {
        "scale_px_per_mm": ext["scale_px_per_mm"],
        "part_envelope_px": ext["part_envelope_px"],
        "axis_coord_px": ext["axis_coord_px"],
        "axis_evidence": ext["axis_evidence"],
        "envelope_mm_measured": env,
        "radial_spans_mm": [round(s["dia_mm"], 3) for s in merged],
        "edge_positions_mm": [round(e["pos_mm"], 3)
                              for e in ext["edges"]],
    }

    def ambiguous(question, unconsumed):
        return {"status": "ambiguous", "payload": None,
                "evidence": evidence, "question": question,
                "unconsumed": unconsumed, "derived": []}

    if blockers:
        names = [b["raw_text"] for b in blockers]
        return ambiguous(
            f"Dimension '{names[0]}' near the shaft elevation is not "
            f"confidently bound; confirm its value and feature before "
            f"the stepped shaft can be verified?", names)
    # Phase 22: main step walls tile [0, env]; a smaller span nested
    # strictly inside one step is a groove wall (modeled below only
    # with a matching diameter callout + ordinate-pinned edges),
    # not an overlap ambiguity.  Anything else overlapping/gapping
    # is one precise question, never a guess.
    main_spans = []
    cursor = 0.0
    remaining = list(merged)
    while cursor < env - EDGE_MATCH_TOL_MM:
        covering = [sp for sp in remaining
                    if sp["lo_mm"] <= cursor + EDGE_MATCH_TOL_MM
                    and sp["hi_mm"] > cursor + EDGE_MATCH_TOL_MM]
        if not covering:
            nxt = min((sp["lo_mm"] for sp in remaining
                       if sp["lo_mm"] > cursor), default=env)
            return ambiguous(
                f"The measured shaft profile has an unexplained axial "
                f"span {cursor:.1f}-{nxt:.1f} mm with no bound "
                f"diameter; what diameter is that step?",
                [f"axial span {cursor:.1f}-{nxt:.1f} mm (measured)"])
        # Outer wall at this axial position = largest covering span.
        pick = max(covering, key=lambda sp: sp["dia_mm"])
        main_spans.append(pick)
        remaining.remove(pick)
        cursor = max(cursor, pick["hi_mm"])
    nested = []
    for sp in remaining:
        host = next((m for m in main_spans
                     if sp["lo_mm"] >= m["lo_mm"] - EDGE_MATCH_TOL_MM
                     and sp["hi_mm"] <= m["hi_mm"] + EDGE_MATCH_TOL_MM
                     and sp["dia_mm"] < m["dia_mm"] - 0.3), None)
        if host is None:
            return ambiguous(
                f"Measured diameter Ø{sp['dia_mm']:.1f} mm overlaps "
                f"another step wall axially (groove/bore inside a "
                f"step?); which feature does it describe?",
                [f"Ø{sp['dia_mm']:.1f} (measured)"])
        nested.append({**sp, "host": host})
    if len(main_spans) < 2:
        return None
    merged = main_spans
    evidence["nested_spans_mm"] = [
        {"dia_mm": round(n["dia_mm"], 3),
         "lo_mm": round(n["lo_mm"], 3), "hi_mm": round(n["hi_mm"], 3)}
        for n in nested]
    # Diameter-to-step assignment with margin (geometry_assignment):
    # identical-diameter swaps are the same geometry (symmetric
    # ends, not ambiguity); a rival modeling different geometry
    # within the margin asks, never guesses.
    try:
        from app.services.geometry_assignment import (
            assign_diameters_to_steps)
    except ImportError:  # pragma: no cover
        from geometry_assignment import assign_diameters_to_steps  # type: ignore
    assign = assign_diameters_to_steps(merged, dias,
                                       match_tol_mm=DIA_MATCH_TOL_MM)
    evidence["diameter_assignment"] = assign
    if assign["status"] == "ambiguous":
        return ambiguous(assign["question"],
                         assign.get("unconsumed") or [])
    if assign["status"] != "bound":
        # Name the first uncalled measured step precisely.
        for sp in merged:
            if not any(abs(d["value"] - sp["dia_mm"])
                       <= DIA_MATCH_TOL_MM for d in dias):
                return ambiguous(
                    f"Measured step diameter Ø{sp['dia_mm']:.1f} mm "
                    f"({sp['lo_mm']:.1f}-{sp['hi_mm']:.1f} mm along "
                    f"the axis) has no bound diameter callout; what "
                    f"is its diameter?",
                    [f"Ø{sp['dia_mm']:.1f} (measured, uncalled)"])
        return ambiguous(assign["question"],
                         assign.get("unconsumed") or [])
    seg_dias = []
    used_raws = []
    for a in assign["assignment"]:
        match = next(d for d in dias
                     if d["raw_text"] == a["raw_text"]
                     and abs(d["value"] - a["value_mm"]) <= 0.05
                     and id(d) not in used_raws)
        used_raws.append(id(match))
        seg_dias.append(match)
    surplus = [d for d in dias if id(d) not in used_raws]
    # Surplus diameters must be nested groove walls, else leftover.
    groove_dias = []
    for d in surplus:
        hit = next((n for n in nested
                    if abs(d["value"] - n["dia_mm"])
                    <= DIA_MATCH_TOL_MM
                    and n not in [g["span"] for g in groove_dias]),
                   None)
        if hit is None:
            return ambiguous(
                f"Diameter callout '{d['raw_text']}' matches no "
                f"measured step or groove wall; which step does it "
                f"describe?", [d["raw_text"]])
        groove_dias.append({"dia": d, "span": hit})
    uncalled_nested = [n for n in nested
                       if n not in [g["span"] for g in groove_dias]]
    # A narrow nested span (width << host diameter) with a keyway
    # callout on the sheet is the keyway walls: evidence for the
    # unmodeled-feature question at the end, not a groove.
    _keyway_present = any(
        "keyway" in str(d.get("raw_text") or "").lower()
        or str(d.get("kind") or "") == "keyway"
        for d in dims or [])
    if _keyway_present:
        evidence["keyway_wall_spans_mm"] = [
            {"width_mm": round(n["dia_mm"], 3),
             "lo_mm": round(n["lo_mm"], 3),
             "hi_mm": round(n["hi_mm"], 3)}
            for n in uncalled_nested
            if n["dia_mm"] < 0.5 * n["host"]["dia_mm"]]
        uncalled_nested = [
            n for n in uncalled_nested
            if n["dia_mm"] >= 0.5 * n["host"]["dia_mm"]]
    if uncalled_nested:
        n = uncalled_nested[0]
        return ambiguous(
            f"Measured groove diameter Ø{n['dia_mm']:.1f} mm inside "
            f"the Ø{n['host']['dia_mm']:.1f} mm step "
            f"({n['lo_mm']:.1f}-{n['hi_mm']:.1f} mm along the axis) "
            f"has no bound diameter callout; what is its diameter "
            f"and width?",
            [f"Ø{n['dia_mm']:.1f} (measured groove, uncalled)"])
    # Axial pinning by callout arithmetic.  Ordinate axials are
    # datum positions (never lengths): they pin boundaries/groove
    # edges by position, and leftover positions name the feature
    # (keyway edge etc.) they dimension.
    _axial_axis = "H" if ext.get("orientation") == "horizontal" \
        else "V"
    ordinate_ax = [a for a in axials
                   if a.get("ordinate_position_mm") is not None
                   and a.get("axis") in (None, _axial_axis)]
    plain_ax = [a for a in axials
                if a.get("ordinate_position_mm") is None]
    total = None
    rest_ax = list(plain_ax)
    for a in axials:
        if abs(a["value"] - env) <= max(EDGE_MATCH_TOL_MM, 0.04 * env) \
                and (total is None or a["value"] > total["value"]):
            total = a
    if total is not None:
        rest_ax = [a for a in plain_ax if a is not total
                   and not (abs(a["value"] - total["value"]) <= 0.05
                            and a["raw_text"] == total["raw_text"])]
    seg_len_meas = [s["hi_mm"] - s["lo_mm"] for s in merged]
    boundaries = [s["hi_mm"] for s in merged[:-1]]
    length_callout: List[Optional[Dict[str, Any]]] = [None] * len(merged)
    boundary_callout: List[Optional[Dict[str, Any]]] = \
        [None] * len(boundaries)
    unconsumed_ax = []
    for a in rest_ax:
        v = a["value"]
        len_hits = [i for i, lm in enumerate(seg_len_meas)
                    if abs(v - lm) <= EDGE_MATCH_TOL_MM
                    and length_callout[i] is None]
        bnd_hits = [i for i, b in enumerate(boundaries)
                    if abs(v - b) <= EDGE_MATCH_TOL_MM
                    or abs(v - (env - b)) <= EDGE_MATCH_TOL_MM]
        if len(len_hits) == 1 and not bnd_hits:
            length_callout[len_hits[0]] = a
        elif len(bnd_hits) == 1 and not len_hits:
            i = bnd_hits[0]
            if boundary_callout[i] is not None:
                unconsumed_ax.append(a)
            else:
                boundary_callout[i] = a
        elif len_hits and bnd_hits:
            # Length-vs-position ambiguity is real unless both
            # readings give the same modeled boundary (a step length
            # from its own start face IS its shoulder position).
            _same = any(
                abs((merged[i]["lo_mm"] + v) - boundaries[j])
                <= EDGE_MATCH_TOL_MM
                or abs((merged[i]["hi_mm"] - v) - boundaries[j])
                <= EDGE_MATCH_TOL_MM
                for i in len_hits for j in bnd_hits)
            if _same and len(len_hits) == 1:
                length_callout[len_hits[0]] = a
                continue
            return ambiguous(
                f"Axial dimension '{a['raw_text']}' could be a step "
                f"length or a shoulder position from a face; which "
                f"feature does it dimension?",
                [a["raw_text"]])
        else:
            unconsumed_ax.append(a)
    # Ordinate datum side: direct (position from lo face) vs
    # mirrored (from hi face), scored by boundary matches; a tie
    # on a symmetric chain models the same geometry either way.
    boundary_positions = []
    unconsumed_positions = []
    groove_edges = {}  # id(span) -> (lo_pos, hi_pos) in lo-face coords
    if ordinate_ax:
        def _hits(mirror):
            n = 0
            for a in ordinate_ax:
                v = env - a["value"] if mirror else a["value"]
                if any(abs(v - b) <= EDGE_MATCH_TOL_MM
                       for b in boundaries):
                    n += 1
            return n
        mirror = _hits(True) > _hits(False)
        evidence["ordinate_datum_side"] = "hi" if mirror else "lo"
        # Systematic offset between measured spans (chamfer-trimmed
        # faces) and ordinate positions, from boundary matches:
        # groove edges are compared in ordinate coordinates.
        _diffs = []
        for a in ordinate_ax:
            v = env - a["value"] if mirror else a["value"]
            for b in boundaries:
                if abs(v - b) <= EDGE_MATCH_TOL_MM:
                    _diffs.append(v - b)
        _diffs.sort()
        _offset = _diffs[len(_diffs) // 2] if _diffs else 0.0
        evidence["ordinate_offset_mm"] = round(_offset, 3)
        for a in ordinate_ax:
            v = env - a["value"] if mirror else a["value"]
            a["_pos_lo"] = v
            if total is not None and a is total:
                continue
            if abs(a["value"] - (total["value"] if total else -1)) <= 0.05:
                continue  # duplicate total position
            bnd = next((i for i, b in enumerate(boundaries)
                        if abs(v - b) <= EDGE_MATCH_TOL_MM), None)
            if bnd is not None:
                if boundary_callout[bnd] is None:
                    boundary_callout[bnd] = {
                        **a, "value": v, "_ordinate": True}
                boundary_positions.append(
                    {"value_mm": round(v, 4),
                     "raw_text": a["raw_text"]})
                continue
            # Groove edge inside its host step?
            ghit = None
            for g in groove_dias:
                sp = g["span"]
                for edge_name, edge_v in (
                        ("lo", sp["lo_mm"] + _offset),
                        ("hi", sp["hi_mm"] + _offset)):
                    if abs(v - edge_v) <= EDGE_MATCH_TOL_MM and (
                            ghit is None
                            or abs(v - edge_v) < ghit[3]):
                        ghit = (g, edge_name, v, abs(v - edge_v))
            if ghit is not None:
                g, edge_name, v = ghit[0], ghit[1], ghit[2]
                cur = groove_edges.setdefault(id(g["span"]), {})
                cur[edge_name] = v
                cur["raw_" + edge_name] = a["raw_text"]
                continue
            unconsumed_positions.append(a)
    # Groove width from its callout (Ø17 x 1.3): one ordinate-
    # pinned edge + width pins the other edge by arithmetic; a
    # centre position + width pins both.  Width is never taken
    # from pixels.
    for g in groove_dias:
        width = None
        for d in dims or []:
            raw = str(d.get("raw_text") or "")
            if str(d.get("kind") or "") != "groove" \
                    and "groove" not in raw.lower():
                continue
            m = re.search(r"[Ø⌀∅]?\s*(\d+(?:\.\d+)?)\s*[x×]\s*"
                          r"(\d+(?:\.\d+)?)", raw, re.IGNORECASE)
            if m and abs(float(m.group(1)) - g["dia"]["value"]) <= 0.1:
                width = float(m.group(2))
                break
        g["width_mm"] = width
        edges = groove_edges.setdefault(id(g["span"]), {})
        if width and len([k for k in ("lo", "hi") if k in edges]) == 1:
            if "lo" in edges:
                edges["hi"] = round(edges["lo"] + width, 4)
            else:
                edges["lo"] = round(edges["hi"] - width, 4)
            edges["width_callout_mm"] = width
    evidence["groove_edges"] = [
        {"dia_mm": g["dia"]["value"], "width_mm": g.get("width_mm"),
         "edges": groove_edges.get(id(g["span"]))}
        for g in groove_dias]
    evidence["boundary_positions_mm"] = boundary_positions
    evidence["unconsumed_positions_mm"] = [
        a["value"] for a in unconsumed_positions]
    # unconsumed_ax refusal is deferred: a plain linear dimension
    # equal to a keyway floor height (section-view floor dim) is
    # consumed by keyway binding below; anything left after that
    # still asks precisely.
    # Solve modeled lengths.
    lengths: List[Optional[float]] = [None] * len(merged)
    length_raw: List[Optional[str]] = [None] * len(merged)
    for i, a in enumerate(length_callout):
        if a is not None:
            lengths[i] = a["value"]
            length_raw[i] = a["raw_text"]
    # Boundary positions from bottom (value~=boundary) or top.
    pos = [0.0] + [None] * (len(merged) - 1) + \
        [total["value"] if total else None]
    for i, a in enumerate(boundary_callout):
        if a is None:
            continue
        v = a["value"]
        if abs(v - boundaries[i]) <= EDGE_MATCH_TOL_MM:
            pos[i + 1] = v
        elif total is not None:
            pos[i + 1] = total["value"] - v
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            if lengths[i] is None and pos[i] is not None \
                    and pos[i + 1] is not None:
                lengths[i] = pos[i + 1] - pos[i]
                length_raw[i] = "derived from shoulder positions"
                changed = True
            if pos[i + 1] is None and pos[i] is not None \
                    and lengths[i] is not None:
                pos[i + 1] = pos[i] + lengths[i]
                changed = True
            if pos[i] is None and pos[i + 1] is not None \
                    and lengths[i] is not None:
                pos[i] = pos[i + 1] - lengths[i]
                changed = True
        if total is not None and lengths.count(None) == 1:
            i = lengths.index(None)
            lengths[i] = total["value"] - sum(
                l for l in lengths if l is not None)
            length_raw[i] = "derived: total minus bound step lengths"
            changed = True
    if any(l is None or l <= MIN_SEGMENT_MM for l in lengths):
        i = next(i for i, l in enumerate(lengths)
                 if l is None or l <= MIN_SEGMENT_MM)
        return ambiguous(
            f"Step {i + 1} (Ø{seg_dias[i]['value']:g} mm) length is "
            f"not pinned by any axial callout; what is its length, or "
            f"its shoulder position from a face?",
            [seg_dias[i]["raw_text"]])
    if total is None and abs(sum(lengths) - env) > \
            max(EDGE_MATCH_TOL_MM, 0.04 * env):
        return ambiguous(
            f"Bound step lengths sum to {sum(lengths):g} mm but the "
            f"measured envelope is {env:.1f} mm with no total-length "
            f"callout; what is the total length?",
            ["total length (missing)"])
    # Geometry score: diameter + boundary deltas, RMS gate as ring.
    terms = [abs(seg_dias[i]["value"] - merged[i]["dia_mm"])
             for i in range(len(merged))]
    acc = 0.0
    for i in range(len(merged) - 1):
        acc += lengths[i]
        terms.append(abs(acc - boundaries[i]))
    score = math.sqrt(sum(t * t for t in terms) / len(terms)) \
        if terms else 99.0
    evidence["score_mm"] = round(score, 4)
    evidence["assignments"] = [
        {"raw_text": seg_dias[i]["raw_text"],
         "role": f"step_{i + 1}_diameter",
         "measured_mm": round(merged[i]["dia_mm"], 3),
         "delta_mm": round(abs(seg_dias[i]["value"]
                               - merged[i]["dia_mm"]), 3)}
        for i in range(len(merged))]
    if score > 0.80:
        return ambiguous(
            "The bound step diameters/lengths do not fit the measured "
            "shaft profile within tolerance; which callout belongs to "
            "which step?",
            [d["raw_text"] for d in seg_dias])
    # Expand nested groove walls into profile segments only when
    # both groove edges are ordinate-pinned (callout arithmetic);
    # a groove whose width/position is only pixel-measured asks.
    segments_out = []
    acc = 0.0
    for i in range(len(merged)):
        host_lo, host_hi = acc, acc + lengths[i]
        grooves = [g for g in groove_dias
                   if g["span"]["host"] is merged[i]]
        if not grooves:
            segments_out.append(
                {"diameter_mm": seg_dias[i]["value"],
                 "length_mm": lengths[i],
                 "confidence": seg_dias[i]["confidence"],
                 "raw_text": seg_dias[i]["raw_text"],
                 "length_raw_text": length_raw[i]
                 or f"{lengths[i]:g}"})
        else:
            cuts = []
            for g in grooves:
                edges = groove_edges.get(id(g["span"])) or {}
                if "lo" not in edges or "hi" not in edges:
                    return ambiguous(
                        f"Groove {g['dia']['raw_text']} inside the "
                        f"Ø{seg_dias[i]['value']:g} mm step is "
                        f"measured but its edges are not pinned by "
                        f"ordinate/axial callouts; what are its "
                        f"width and position from a face?",
                        [g["dia"]["raw_text"]])
                cuts.append((edges["lo"], edges["hi"], g))
            cuts.sort()
            cur = host_lo
            for glo, ghi, g in cuts:
                if glo > cur + MIN_SEGMENT_MM:
                    segments_out.append(
                        {"diameter_mm": seg_dias[i]["value"],
                         "length_mm": round(glo - cur, 4),
                         "confidence": seg_dias[i]["confidence"],
                         "raw_text": seg_dias[i]["raw_text"],
                         "length_raw_text": "derived: ordinate "
                                            "groove edge position"})
                segments_out.append(
                    {"diameter_mm": g["dia"]["value"],
                     "length_mm": round(ghi - glo, 4),
                     "confidence": g["dia"]["confidence"],
                     "raw_text": g["dia"]["raw_text"],
                     "length_raw_text": "derived: ordinate "
                                        "groove edge positions",
                     "kind": "groove"})
                cur = ghi
            if host_hi > cur + MIN_SEGMENT_MM:
                segments_out.append(
                    {"diameter_mm": seg_dias[i]["value"],
                     "length_mm": round(host_hi - cur, 4),
                     "confidence": seg_dias[i]["confidence"],
                     "raw_text": seg_dias[i]["raw_text"],
                     "length_raw_text": "derived: ordinate "
                                        "groove edge position"})
        acc = host_hi
    # Phase 23 keyway binding.  A parallel keyway binds only when
    # every field is explicit evidence: width/length/depth from
    # the callout or radial ordinate floor/width-edge positions,
    # axial ends from ordinate positions (pair distance = length,
    # or open at a face), end shape from end-centre ordinates
    # (inset width/2 = rounded) or measured keyway wall span
    # (full length = square).  Missing/ambiguous datum, depth or
    # end shape asks one precise question -- never a DIN-table
    # guess.
    _steps_txt = " + ".join(
        f"Ø{seg['diameter_mm']:g}x{seg['length_mm']:g}"
        for seg in segments_out)
    _seg_spans = []
    _acc = 0.0
    for seg in segments_out:
        _seg_spans.append((_acc, _acc + seg["length_mm"],
                           seg["diameter_mm"]))
        _acc += seg["length_mm"]
    _total_len = _acc
    _radial_axis = "V" if _axial_axis == "H" else "H"
    radial_ord = [a for a in axials
                  if a.get("ordinate_position_mm") is not None
                  and a.get("axis") == _radial_axis]
    radial_left = list(radial_ord)
    keyways_out = []
    for kw in keyway_callouts(dims):
        raw = kw["raw_text"]
        w, length, depth = (kw["width_mm"], kw["length_mm"],
                            kw["depth_mm"])
        consumed = []

        def kw_ask(what):
            return ambiguous(
                f"Stepped shaft bound ({_steps_txt} mm), but "
                f"keyway '{raw}' {what}; confirm it before "
                f"VERIFIED?", [raw])

        # Axial ends: unconsumed ordinate pair at callout length,
        # or one ordinate at length from a shaft face (open end).
        pos_vals = [(a.get("_pos_lo", a["value"]), a)
                    for a in unconsumed_positions]
        end_pair = None
        open_face = None
        if length:
            pairs = [(p, q) for p, _ in pos_vals
                     for q, _ in pos_vals
                     if abs((q - p) - length) <= 0.15]
            # A pair whose ends also carry end-centre ordinates
            # is the proven slot; prefer it over coincidental
            # equal-distance pairs.
            if w:
                centred = [(p, q) for p, q in pairs
                           if any(abs(v - (p + w / 2.0)) <= 0.15
                                  for v, _ in pos_vals)
                           and any(abs(v - (q - w / 2.0)) <= 0.15
                                   for v, _ in pos_vals)]
                if len(centred) == 1:
                    pairs = centred
            if len(pairs) == 1:
                end_pair = pairs[0]
            elif len(pairs) > 1:
                return kw_ask(
                    f"ends match ordinate pairs "
                    f"{[(round(p, 2), round(q, 2)) for p, q in pairs]} "
                    f"equally; which pair dimensions its ends")
            else:
                for v, _a in pos_vals:
                    if abs(v - length) <= 0.15:
                        end_pair, open_face = (0.0, v), "lo"
                    elif abs((_total_len - v) - length) <= 0.15:
                        end_pair, open_face = (v, _total_len), "hi"
                if end_pair is None:
                    return kw_ask(
                        f"length {length:g} mm matches no ordinate "
                        f"end pair or face distance among positions "
                        f"{[round(v, 2) for v, _ in pos_vals]}; "
                        f"where are its ends from the datum face")
        else:
            # Length from a unique end pair carrying centres.
            if not w:
                return kw_ask("states neither width nor length; "
                              "what are its width, length and depth")
            cand = [(p, q) for p, _ in pos_vals for q, _ in pos_vals
                     if q - p > w
                     and any(abs(v - (p + w / 2.0)) <= 0.15
                             for v, _ in pos_vals)
                     and any(abs(v - (q - w / 2.0)) <= 0.15
                             for v, _ in pos_vals)]
            if len(cand) != 1:
                return kw_ask(
                    "states no length and no unique ordinate end "
                    "pair with end centres proves it; what is its "
                    "length and end position from the datum face")
            end_pair = cand[0]
            length = round(end_pair[1] - end_pair[0], 4)
        lo, hi = end_pair
        hosts = {d for s0, s1, d in _seg_spans
                 if s0 < hi - 1e-6 and s1 > lo + 1e-6}
        if len(hosts) != 1:
            return kw_ask(
                f"span {lo:g}-{hi:g} mm crosses a step shoulder "
                f"(host diameters {sorted(hosts)}); which step "
                f"carries it")
        host_dia = hosts.pop()
        # Width from radial width-edge ordinates (pair symmetric
        # about host centre, difference = width).
        if not w:
            edge_pairs = [(a, b) for a in radial_left
                          for b in radial_left
                          if b["value"] > a["value"]
                          and abs(a["value"] + b["value"]
                                  - host_dia) <= 0.15
                          and b["value"] - a["value"] < host_dia]
            if len(edge_pairs) != 1:
                return kw_ask(
                    "states no width and radial ordinates prove "
                    "no unique centred width-edge pair; what is "
                    "its width")
            a, b = edge_pairs[0]
            w = round(b["value"] - a["value"], 4)
        # Depth from radial floor ordinate (floor height from
        # opposite OD = host - depth) when callout omits it.
        floor_val = host_dia - depth if depth else None
        if not depth:
            # Width-edge ordinates (centred pair) and step
            # diameters are not floor candidates.
            _edge_vals = {round(host_dia / 2.0 - w / 2.0, 4),
                          round(host_dia / 2.0 + w / 2.0, 4)} if w \
                else set()
            cands = [a for a in radial_left
                     if 0.5 < host_dia - a["value"] < 0.75 * host_dia
                     and abs(a["value"] - host_dia) > 0.15
                     and not any(abs(a["value"] - ev) <= 0.15
                                 for ev in _edge_vals)
                     and not any(abs(a["value"] - d) <= 0.15
                                 for _s0, _s1, d in _seg_spans)]
            if len(cands) != 1:
                return kw_ask(
                    "states no depth and radial ordinates prove "
                    "no unique floor height from the opposite OD; "
                    "what is its depth (or floor height)")
            floor_val = cands[0]["value"]
            depth = round(host_dia - floor_val, 4)
        # Consume radial evidence that matches the bound keyway:
        # floor height, centred width edges, host diameter.
        for a in list(radial_left):
            v = a["value"]
            role = None
            if abs(v - floor_val) <= 0.15:
                role = "keyway_floor_position"
            elif abs(v - (host_dia / 2.0 - w / 2.0)) <= 0.15 \
                    or abs(v - (host_dia / 2.0 + w / 2.0)) <= 0.15:
                role = "keyway_width_edge_position"
            elif abs(v - host_dia) <= 0.15:
                role = "keyway_host_diameter_position"
            if role:
                consumed.append({"raw_text": a["raw_text"],
                                 "value_mm": v, "role": role})
                radial_left.remove(a)
        # Plain linear floor dimension (section view) matching
        # host-depth is the same evidence in arrowed form.
        for a in list(unconsumed_ax):
            if abs(a["value"] - floor_val) <= 0.15:
                consumed.append({"raw_text": a["raw_text"],
                                 "value_mm": a["value"],
                                 "role": "keyway_floor_dimension"})
                unconsumed_ax.remove(a)
        # End shape: end-centre ordinates inset width/2 prove
        # rounded (end-mill) ends; measured wall span over the
        # full length proves square ends; otherwise ask.
        centres = []
        for v, a in pos_vals:
            if open_face != "lo" and abs(v - (lo + w / 2.0)) <= 0.15:
                centres.append(a)
            elif open_face != "hi" \
                    and abs(v - (hi - w / 2.0)) <= 0.15:
                centres.append(a)
        need_centres = 1 if open_face else 2
        if len(centres) >= need_centres:
            end_type = "open_rounded" if open_face else "rounded"
            for a in centres:
                consumed.append({
                    "raw_text": a["raw_text"],
                    "value_mm": a.get("_pos_lo", a["value"]),
                    "role": "keyway_end_centre_position"})
                if a in unconsumed_positions:
                    unconsumed_positions.remove(a)
        else:
            walls = [s for s in evidence.get(
                "keyway_wall_spans_mm") or []
                if abs(s["width_mm"] - w) <= 1.6]
            square = any(abs(s["lo_mm"] - lo) <= EDGE_MATCH_TOL_MM
                         and abs(s["hi_mm"] - hi)
                         <= EDGE_MATCH_TOL_MM for s in walls)
            rounded = any(
                abs(s["lo_mm"] - (lo + w / 2.0))
                <= EDGE_MATCH_TOL_MM
                and abs(s["hi_mm"] - (hi - w / 2.0))
                <= EDGE_MATCH_TOL_MM for s in walls)
            if open_face and rounded and not square:
                end_type = "open_rounded"
            elif open_face and square:
                end_type = "open_square"
            elif square and not rounded:
                end_type = "square"
            elif rounded and not square:
                end_type = "rounded"
            else:
                return kw_ask(
                    f"end shape is unproven (no end-centre "
                    f"ordinates at {lo + w / 2.0:g}/"
                    f"{hi - w / 2.0:g} mm and no decisive wall "
                    f"span); are its ends rounded (end-mill) or "
                    f"square")
        for v, a in pos_vals:
            if a in unconsumed_positions and (
                    abs(v - lo) <= 0.15 or abs(v - hi) <= 0.15):
                consumed.append({"raw_text": a["raw_text"],
                                 "value_mm": v,
                                 "role": "keyway_end_position"})
                unconsumed_positions.remove(a)
        keyways_out.append({
            "width_mm": w, "length_mm": length, "depth_mm": depth,
            "axial_lo_mm": round(lo, 4), "axial_hi_mm": round(hi, 4),
            "end_type": end_type, "raw_text": raw,
            "confidence": kw["confidence"], "consumed": consumed})
    evidence["keyways"] = [
        {k: v for k, v in k2.items() if k != "consumed"}
        for k2 in keyways_out]
    # Groove-edge ordinate positions are modeled boundary
    # positions; record them so bound-callout reconciliation
    # sees them consumed (Phase 23).
    for _edges in groove_edges.values():
        for _side in ("lo", "hi"):
            _raw = _edges.get("raw_" + _side)
            if _raw and _side in _edges and not any(
                    bp["raw_text"] == _raw
                    and abs(bp["value_mm"] - _edges[_side]) <= 0.15
                    for bp in boundary_positions):
                boundary_positions.append(
                    {"value_mm": round(_edges[_side], 4),
                     "raw_text": _raw})
    # Radial ordinates matching a bound step/groove diameter (or
    # its centre height) are consumed; any other radial position
    # dimensions a feature this class has not modeled -- name it.
    _bound_dias = [d for _s0, _s1, d in _seg_spans] + [
        g["dia"]["value"] for g in groove_dias]
    radial_left = [a for a in radial_left
                   if not any(abs(a["value"] - d) <= 0.15
                              or abs(a["value"] - d / 2.0) <= 0.15
                              for d in _bound_dias)]
    _unmodeled = unmodeled_shaft_callouts(dims)
    if unconsumed_positions or unconsumed_ax or radial_left \
            or _unmodeled:
        _names = (list(_unmodeled)
                  + [a["raw_text"] for a in unconsumed_positions]
                  + [a["raw_text"] for a in unconsumed_ax]
                  + [a["raw_text"] for a in radial_left])
        _feat = _names[0]
        return ambiguous(
            f"Stepped shaft bound ({_steps_txt} mm; diameter "
            f"assignment margin {assign.get('margin_mm')} mm), but "
            f"callout/position '{_feat}' is not modeled by the "
            f"stepped-shaft class; confirm its size/location, or "
            f"that it may be omitted, before VERIFIED?", _names)
    payload = {
        "segments": segments_out,
        "keyways": keyways_out,
        "boundary_positions": boundary_positions,
        "total_length": ({"value_mm": total["value"],
                          "confidence": total["confidence"],
                          "raw_text": total["raw_text"]}
                         if total else None),
        "evidence": {"section_view": True, "centerline": True},
        "unmodeled_callouts": unmodeled_shaft_callouts(dims),
    }
    built = build_turned_shaft(payload)
    if built.get("status") != "buildable":
        return {"status": "ambiguous", "payload": None,
                "evidence": evidence,
                "question": built.get("question"),
                "unconsumed": built.get("unconsumed") or [],
                "derived": []}
    return {"status": "bound", "payload": payload,
            "evidence": evidence, "question": None,
            "unconsumed": [], "derived": []}


def _measure_shaft(lines, bounds, orientation, max_dia_mm,
                   _center_lines, _cluster):
    """Measure step walls/envelope for one axis orientation.

    Unlike the ring measurement (OD wall spans the full height), a
    shaft's largest diameter may occupy only one step, so the axial
    envelope is the extent of all symmetric profile walls and scale
    comes from the largest radial span vs the largest diameter
    callout.  Returns ext dict or None (no axis evidence / hollow /
    no symmetric walls).
    """
    horiz = orientation == "horizontal"
    centers = _center_lines(lines, bounds, orientation)
    center_coord = None
    if centers:
        coords = sorted(c["coord"] for c in centers)
        center_coord = coords[len(coords) // 2]

    def ar(ln):
        if horiz:
            return (ln["x1"], ln["x2"], ln["y1"], ln["y2"])
        return (ln["y1"], ln["y2"], ln["x1"], ln["x2"])

    excluded = ("dim", "extension", "leader", "hatch", "border",
                "frame", "text", "arrow", "center", "centre", "axis",
                "chain", "phantom")
    part = []
    for ln in lines:
        if any(t in ln["type"] for t in excluded):
            continue
        mid = ((ln["x1"] + ln["x2"]) / 2.0, (ln["y1"] + ln["y2"]) / 2.0)
        if not (bounds[0] - 0.12 * bounds[2] - 15 <= mid[0]
                <= bounds[0] + bounds[2] + 0.12 * bounds[2] + 15
                and bounds[1] - 0.12 * bounds[3] - 15 <= mid[1]
                <= bounds[1] + bounds[3] + 0.12 * bounds[3] + 15):
            continue
        a1, a2, r1, r2 = ar(ln)
        part.append({**ln, "a1": a1, "a2": a2, "r1": r1, "r2": r2,
                     "a_mid": (a1 + a2) / 2.0, "r_mid": (r1 + r2) / 2.0,
                     "da": abs(a2 - a1), "dr": abs(r2 - r1)})
    parallel = [p for p in part if p["da"] >= 6.0 * p["dr"]
                and p["length"] >= 8.0]
    perp = [p for p in part if p["dr"] >= 6.0 * p["da"]
            and p["length"] >= 4.0]
    if len(parallel) < 4:
        return None
    if center_coord is not None:
        axis_coord = center_coord
        axis_evidence = "centre line"
    else:
        # Symmetric pair of long walls = axis evidence.
        r_lo = min(p["r_mid"] for p in parallel)
        r_hi = max(p["r_mid"] for p in parallel)
        if r_hi - r_lo < 24.0:
            return None
        axis_coord = (r_lo + r_hi) / 2.0
        axis_evidence = "symmetric OD line pair"
    # Symmetric walls only (dimension/extension lines have no mirror).
    def _symmetric(p):
        if abs(p["r_mid"] - axis_coord) <= 4.0:
            return False
        mirror = 2.0 * axis_coord - p["r_mid"]
        for q in parallel:
            if abs(q["r_mid"] - mirror) > 8.0:
                continue
            overlap = (min(max(p["a1"], p["a2"]), max(q["a1"], q["a2"]))
                       - max(min(p["a1"], p["a2"]),
                             min(q["a1"], q["a2"])))
            if overlap >= 0.4 * min(p["length"], q["length"]):
                return True
        return False

    walls = [p for p in parallel if _symmetric(p)]
    if len(walls) < 4:
        return None
    r_px = max(abs(p["r_mid"] - axis_coord) for p in walls)
    if r_px < 12.0:
        return None
    scale = 2.0 * r_px / max_dia_mm
    a_lo = min(min(p["a1"], p["a2"]) for p in walls)
    a_hi = max(max(p["a1"], p["a2"]) for p in walls)
    if a_hi - a_lo < 20.0:
        return None
    # Face radii: solid shaft faces reach the axis (rmin ~ 0).
    faces = {"bottom": None, "top": None}
    for name, face_a in (("bottom", a_lo), ("top", a_hi)):
        rmins = []
        for p in perp:
            if abs(p["a_mid"] - face_a) > max(3.0, 0.6 * scale):
                continue
            o1, o2 = p["r1"] - axis_coord, p["r2"] - axis_coord
            lo, hi = min(o1, o2), max(o1, o2)
            rmin = 0.0 if lo <= 0.0 <= hi else min(abs(lo), abs(hi))
            if rmin <= r_px:
                rmins.append(rmin)
        if rmins:
            faces[name] = min(rmins) / scale
    wall_items = []
    for p in walls:
        offset = abs(p["r_mid"] - axis_coord)
        if offset < 0.12 * r_px:
            continue
        wall_items.append({**p, "pos": offset})
    radial = []
    # Phase 22: tighter radial clustering (a groove wall 0.35 mm
    # inside its step wall is a different diameter, not jitter)
    # and axial splitting: the same diameter at both shaft ends is
    # two spans, not one span covering the whole envelope.
    for g in _cluster(wall_items, min(6.0, max(2.5, 0.3 * scale)),
                      "pos"):
        intervals = sorted(
            (max(a_lo, min(i["a1"], i["a2"])),
             min(a_hi, max(i["a1"], i["a2"])))
            for i in g["items"])
        merged_iv = []
        for lo, hi in intervals:
            if merged_iv and lo <= merged_iv[-1][1] + 0.6 * scale:
                merged_iv[-1] = (merged_iv[-1][0],
                                 max(merged_iv[-1][1], hi))
            else:
                merged_iv.append((lo, hi))
        for lo, hi in merged_iv:
            if hi - lo < 0.4 * scale:
                continue
            radial.append({"dia_mm": 2.0 * g["pos"] / scale,
                           "lo_mm": (lo - a_lo) / scale,
                           "hi_mm": (hi - a_lo) / scale})
    radial.sort(key=lambda r: -r["dia_mm"])
    edges = [{"pos_mm": (p["a_mid"] - a_lo) / scale}
             for p in perp if a_lo + 4.0 < p["a_mid"] < a_hi - 4.0]
    if horiz:
        envelope = {"x": a_lo, "y": axis_coord - r_px,
                    "w": a_hi - a_lo, "h": 2.0 * r_px}
    else:
        envelope = {"x": axis_coord - r_px, "y": a_lo,
                    "w": 2.0 * r_px, "h": a_hi - a_lo}
    return {"orientation": orientation, "axis_coord_px": axis_coord,
            "axis_evidence": axis_evidence, "scale_px_per_mm": scale,
            "env_mm": (a_hi - a_lo) / scale, "edges": edges,
            "faces_rmin_mm": faces, "radial": radial,
            "part_envelope_px": envelope}
