"""Phase 18 — bind ring/hub callout roles + datum faces from section
geometry (pure; no CAD kernel, no I/O).

Phase 17 assigned diameter/axial roles by ordering only, with
``datum=None``, so an internal groove could be mis-roled as a
counterbore and the builder then asked for a counterbore depth.  This
module instead *measures* the section view (axial edge-cluster
positions, radial diameter spans and their axial extents, face radii,
part envelope), enumerates candidate role/datum assignments of the
explicit callouts, predicts each candidate's profile edges, and scores
prediction against measurement.  A candidate is only ``bound`` when it
consumes every confident explicit diameter/axial near the section,
matches the measured geometry within the stated tolerance, beats the
second-best distinct interpretation by a stated margin, and passes
``build_revolved_ring``.  Anything else is ``ambiguous`` with ONE
precise question — never a guess.  Modeled values always come from
callouts (or exact arithmetic on callouts, reported in ``derived``),
never from pixels; pixel measurements only *disambiguate* roles.

Contract / thresholds (justified):
  * Confidence gate 0.80, same as the builder.  A low-confidence
    diameter/axial near the section that is not a duplicate read of a
    confident callout blocks binding and is named in ``unconsumed``:
    modeling without it could silently drop a real feature.
  * Geometry is raster-measured with ~0.3-0.7 mm error, so an edge
    matches a measured cluster within 1.2 mm (~2x worst error), a
    diameter within 1.6 mm (two radii), RMS score must be <= 0.80 mm,
    and the margin over the second-best distinct profile must be
    >= 0.50 mm measured in quadrature over all evidence terms
    (sqrt of the difference of summed squared terms), so one edge
    displaced by ~0.6 mm counts as real separation while an RMS
    average over many exact terms would dilute it.  A fit-marked axial
    (e.g. a width with an H-fit) assigned to a role other than
    groove_width adds a 0.8 mm penalty term: fit tolerances belong on
    mating widths, which is drafting semantics, not part-specific
    tuning.  These are disambiguation tolerances only; the builder
    still verifies modeled dimensions to +/-0.1 mm.
  * Scale comes from the radial envelope / largest diameter (the
    outer diameter in this class); a height candidate whose implied
    axial scale disagrees by >4% is rejected (envelope measurement
    error is a few px on a few hundred, i.e. ~1-2%).
  * Datum "bottom" = the low axial-coordinate face of the section,
    "top" = the high axial-coordinate face, for both orientations.
  * Dims far from the section bounds (e.g. title-block quantities),
    dims inside another view, hole-pattern diameters (count > 1), and
    non-diameter/axial kinds are excluded *with a recorded reason* in
    ``evidence["excluded"]``; geometry is the backstop — if an excluded
    callout really was a section feature, its edge/diameter shows up
    unexplained and the result is ambiguous, not silently wrong.

API::

    bind_section_datums(dims, geometry, view_bounds_map) -> dict | None

``dims``: pipeline dim dicts (kind/value/confidence/raw_text/x/y/
bbox_px/optional axis/count).  ``geometry``: {"lines": [{x1,y1,x2,y2,
length,angle_deg,line_type}], optional "circles": [{cx,cy,radius}]}
in preview px.  ``view_bounds_map``: {view_type: {x,y,w,h}}; a
"section" view is required.

Returns None when not applicable (no section view, <3 confident
diameters near it, or no axis evidence).  Otherwise::

    {"status": "bound"|"ambiguous",
     "payload": builder payload (bound only, else None),
     "derived": [{role, value_mm, derivation, explicit_raw_text}],
     "evidence": {axis_orientation, axis_coord_px, scale_px_per_mm,
                  part_envelope_px, circular_view_bounds_px,
                  edge_positions_px, edge_positions_mm,
                  radial_spans_mm, assignments, score_mm, margin_mm,
                  excluded, ...},
     "question": str|None,          # one question when ambiguous
     "unconsumed": [raw_text, ...]}

``edge_positions_px``/``edge_positions_mm`` include both faces plus
interior edge clusters (mm measured from the bottom face).
``part_envelope_px`` is the tight part envelope (faces x OD lines),
for verifier view-bounds checks.  ``circular_view_bounds_px`` is the
square bounds of the outermost large circle outside the section whose
diameter matches the outer diameter at section scale within 15%, or
None when there is no such circle or more than one candidate centre.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

try:  # package import (backend on sys.path) with direct-module fallback
    from app.services.revolved_ring_engine import build_revolved_ring
except ImportError:  # pragma: no cover
    from revolved_ring_engine import build_revolved_ring  # type: ignore

CONF_MIN = 0.80
EDGE_MATCH_TOL_MM = 1.2
DIA_MATCH_TOL_MM = 1.6
SPAN_MATCH_TOL_MM = 1.6
SCORE_MAX_MM = 0.80
MARGIN_MIN_MM = 0.50
SCALE_CONSISTENCY = 0.04
UNCONSUMED_PENALTY_MM = 3.0
UNMATCHED_PREDICTED_PENALTY_MM = 2.5
MAX_CANDIDATES = 250_000

_CENTER_TYPES = ("center", "centre", "axis", "chain", "phantom")
_EXCLUDED_LINE_TYPES = ("dim", "extension", "leader", "hatch", "border",
                        "frame", "text", "arrow") + _CENTER_TYPES
_AXIAL_KINDS = ("linear", "unknown", "height", "thickness")


# ----------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------
def _f(value: Any) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _median(values: List[float]) -> float:
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _dim_center(d: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    x, y = _f(d.get("x")), _f(d.get("y"))
    if x is not None and y is not None:
        return (x, y)
    bb = d.get("bbox_px")
    if isinstance(bb, dict):
        bx, by = _f(bb.get("x")), _f(bb.get("y"))
        bw, bh = _f(bb.get("w")) or 0.0, _f(bb.get("h")) or 0.0
        if bx is not None and by is not None:
            return (bx + bw / 2.0, by + bh / 2.0)
    if isinstance(bb, (list, tuple)) and len(bb) >= 4:
        vals = [_f(v) for v in bb[:4]]
        if all(v is not None for v in vals):
            return (vals[0] + vals[2] / 2.0, vals[1] + vals[3] / 2.0)
    return None


def _bounds_tuple(b: Any) -> Optional[Tuple[float, float, float, float]]:
    if not isinstance(b, dict):
        return None
    x, y, w, h = (_f(b.get("x")), _f(b.get("y")),
                  _f(b.get("w")), _f(b.get("h")))
    if None in (x, y, w, h) or w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


def _inside(pt: Tuple[float, float],
            bounds: Tuple[float, float, float, float],
            mx: float = 0.0, my: float = 0.0) -> bool:
    x, y, w, h = bounds
    return (x - mx <= pt[0] <= x + w + mx
            and y - my <= pt[1] <= y + h + my)


# ----------------------------------------------------------------------
# dim selection: near-section, confident, deduped; everything else is
# either excluded with a reason or a named blocker.
# ----------------------------------------------------------------------
def _select_dims(dims, section, view_bounds_map):
    excluded: List[Dict[str, str]] = []
    near: List[Dict[str, Any]] = []
    mx = max(80.0, 0.45 * section[2])
    my = max(80.0, 0.45 * section[3])
    other_views = []
    for vt, b in (view_bounds_map or {}).items():
        if vt == "section":
            continue
        bt = _bounds_tuple(b)
        if bt:
            other_views.append((vt, bt))
    for d in dims or []:
        if not isinstance(d, dict):
            continue
        kind = str(d.get("kind") or "unknown")
        raw = str(d.get("raw_text") or d.get("label") or "").strip()
        value = _f(d.get("value"))
        conf = _f(d.get("confidence")) or 0.0
        if kind != "diameter" and kind not in _AXIAL_KINDS:
            excluded.append({"raw_text": raw,
                             "reason": f"kind '{kind}' is not a diameter/"
                                       f"axial of the ring class"})
            continue
        if kind == "diameter" and int(d.get("count") or 1) > 1:
            excluded.append({"raw_text": raw,
                             "reason": "hole-pattern diameter (count>1), "
                                       "not a single revolved step"})
            continue
        center = _dim_center(d)
        if center is not None:
            in_other = next((vt for vt, bt in other_views
                             if _inside(center, bt)), None)
            if in_other and not _inside(center, section):
                excluded.append({"raw_text": raw,
                                 "reason": f"located in '{in_other}' view, "
                                           f"not the section"})
                continue
            if not _inside(center, section, mx, my):
                excluded.append({"raw_text": raw,
                                 "reason": "far from section bounds "
                                           "(title block / other view)"})
                continue
        # No location: cannot prove it belongs elsewhere, so it must be
        # consumed or named — never silently dropped.
        near.append({
            "kind": "diameter" if kind == "diameter" else "axial",
            "value": value, "confidence": conf,
            "raw_text": raw or (f"{value:g}" if value else "?"),
            "center": center, "axis": d.get("axis"),
            "ordinate_position_mm": d.get("ordinate_position_mm"),
            "source": d.get("source"), "bbox": d.get("bbox"),
            "fit": bool(d.get("fit"))
                   or bool(re.search(r"[A-Za-z]\d", raw)),
        })
    # Dedupe duplicate reads: same kind+value with centres/bboxes
    # close, or the same ordinate position read twice.  Same value
    # far apart (or location unknown) = two callouts -- symmetric
    # shaft ends each carry their own Ø callout -- both must be
    # consumed or named, never collapsed into one.
    diag = math.hypot(section[2], section[3])
    dup_dist = max(40.0, 0.08 * diag)
    kept: List[Dict[str, Any]] = []
    for item in sorted(near, key=lambda i: -i["confidence"]):
        dup = None
        for k in kept:
            if (k["kind"] == item["kind"] and item["value"] is not None
                    and k["value"] is not None
                    and abs(k["value"] - item["value"]) <= 0.05):
                _bbox_close = (
                    isinstance(k.get("bbox"), (list, tuple))
                    and isinstance(item.get("bbox"), (list, tuple))
                    and len(k["bbox"]) >= 2 and len(item["bbox"]) >= 2
                    and abs(float(k["bbox"][0])
                            - float(item["bbox"][0])) <= 6.0
                    and abs(float(k["bbox"][1])
                            - float(item["bbox"][1])) <= 6.0)
                if (k.get("ordinate_position_mm") is not None
                        and item.get("ordinate_position_mm") is not None
                        or _bbox_close
                        or (k["center"] is not None
                            and item["center"] is not None
                            and math.hypot(
                                k["center"][0] - item["center"][0],
                                k["center"][1] - item["center"][1])
                            <= dup_dist)):
                    dup = k
                    break
        if dup is not None:
            excluded.append({"raw_text": item["raw_text"],
                             "reason": "duplicate read of "
                                       f"'{dup['raw_text']}'"})
        else:
            kept.append(item)
    dias = [i for i in kept if i["kind"] == "diameter"
            and i["confidence"] >= CONF_MIN
            and i["value"] is not None and i["value"] > 0]
    axials = [i for i in kept if i["kind"] == "axial"
              and i["confidence"] >= CONF_MIN
              and i["value"] is not None and i["value"] > 0]
    blockers = [i for i in kept if i not in dias and i not in axials]
    dias.sort(key=lambda i: -i["value"])
    axials.sort(key=lambda i: -i["value"])
    return dias, axials, blockers, excluded


# ----------------------------------------------------------------------
# geometry extraction for one axis orientation
# ----------------------------------------------------------------------
def _parse_lines(geometry) -> List[Dict[str, Any]]:
    lines = []
    for ln in (geometry or {}).get("lines") or []:
        if not isinstance(ln, dict):
            continue
        x1, y1 = _f(ln.get("x1")), _f(ln.get("y1"))
        x2, y2 = _f(ln.get("x2")), _f(ln.get("y2"))
        if None in (x1, y1, x2, y2):
            continue
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 1.0:
            continue
        lines.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                      "length": length,
                      "type": str(ln.get("line_type") or "").lower()})
    return lines


def _center_lines(lines, section, orientation):
    """Long centre/axis lines near the section, parallel to orientation."""
    axial_extent = section[2] if orientation == "horizontal" else section[3]
    out = []
    for ln in lines:
        if not any(t in ln["type"] for t in _CENTER_TYPES):
            continue
        if ln["length"] < 0.5 * axial_extent:
            continue
        mid = ((ln["x1"] + ln["x2"]) / 2.0, (ln["y1"] + ln["y2"]) / 2.0)
        if not _inside(mid, section, 0.3 * section[2], 0.3 * section[3]):
            continue
        da = abs(ln["x2"] - ln["x1"]) if orientation == "horizontal" \
            else abs(ln["y2"] - ln["y1"])
        dr = abs(ln["y2"] - ln["y1"]) if orientation == "horizontal" \
            else abs(ln["x2"] - ln["x1"])
        if da < 6.0 * dr:  # not parallel to this orientation (~10 deg)
            continue
        out.append({"coord": mid[1] if orientation == "horizontal"
                    else mid[0], "length": ln["length"]})
    if not out:
        return out
    # Phase 18 integration fix (real sheet): extension/dimension lines
    # are often misclassified as centre lines, but they sit at many
    # distinct coordinates; a true axis centre line (possibly doubled
    # by stroke edges) clusters at ONE coordinate.  Keep only the
    # largest coordinate cluster as axis evidence.
    clusters: List[List[Dict[str, Any]]] = []
    for item in sorted(out, key=lambda i: i["coord"]):
        if clusters and item["coord"] - clusters[-1][-1]["coord"] <= 8.0:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    # Phase 20: the longest centre-dashed cluster is not always the
    # axis (hole-pattern centre lines can outrun it); a turned axis
    # sits at the radial centre of its elevation.  Among clusters
    # with at least half the best total length, pick the one closest
    # to the section centre coordinate.
    totals = [sum(i["length"] for i in g) for g in clusters]
    best_total = max(totals)
    centre = (section[1] + section[3] / 2.0 if orientation == "horizontal"
              else section[0] + section[2] / 2.0)
    eligible = [g for g, t in zip(clusters, totals)
                if t >= 0.5 * best_total]
    return min(eligible,
               key=lambda g: abs(_median([i["coord"] for i in g])
                                 - centre))


def _cluster(items, tol, pos_key, weight_key="length"):
    """Group sorted items whose positions chain within tol px."""
    groups: List[List[Dict[str, Any]]] = []
    for it in sorted(items, key=lambda i: i[pos_key]):
        if groups and it[pos_key] - groups[-1][-1][pos_key] <= tol:
            groups[-1].append(it)
        else:
            groups.append([it])
    out = []
    for g in groups:
        wsum = sum(i[weight_key] for i in g) or 1.0
        out.append({
            "pos": sum(i[pos_key] * i[weight_key] for i in g) / wsum,
            "items": g, "total_length": wsum,
        })
    return out


def _extract(lines, section, orientation, max_dia_mm, axial_values=None):
    """Measure envelope/edges/radial spans.  Returns (ext|None, reason,
    axis_evidence_bool).  ext is in px + mm (scale from OD envelope)."""
    horiz = orientation == "horizontal"
    centers = _center_lines(lines, section, orientation)
    center_coord = (_median([c["coord"] for c in centers])
                    if centers else None)

    def ar(ln):
        if horiz:
            return (ln["x1"], ln["x2"], ln["y1"], ln["y2"])
        return (ln["y1"], ln["y2"], ln["x1"], ln["x2"])

    part = []
    for ln in lines:
        if any(t in ln["type"] for t in _EXCLUDED_LINE_TYPES):
            continue
        mid = ((ln["x1"] + ln["x2"]) / 2.0, (ln["y1"] + ln["y2"]) / 2.0)
        if not _inside(mid, section, 0.12 * section[2] + 15,
                       0.12 * section[3] + 15):
            continue
        a1, a2, r1, r2 = ar(ln)
        part.append({**ln, "a1": a1, "a2": a2, "r1": r1, "r2": r2,
                     "a_mid": (a1 + a2) / 2.0, "r_mid": (r1 + r2) / 2.0,
                     "da": abs(a2 - a1), "dr": abs(r2 - r1)})
    parallel = [p for p in part if p["da"] >= 6.0 * p["dr"]
                and p["length"] >= 8.0]
    perp = [p for p in part if p["dr"] >= 6.0 * p["da"]
            and p["length"] >= 4.0]
    if not parallel:
        return None, "no axis-parallel profile lines in section", \
            center_coord is not None
    max_par = max(p["length"] for p in parallel)
    long_par = [p for p in parallel if p["length"] >= 0.55 * max_par]
    if center_coord is not None:
        # Phase 18 integration fix (real sheet): dimension/extension
        # lines are long and axis-parallel too, but only true profile
        # walls come in pairs symmetric about the centre line with
        # overlapping axial extent.  Keep symmetric pairs only.
        def _symmetric(p):
            mirror = 2.0 * center_coord - p["r_mid"]
            if abs(p["r_mid"] - center_coord) <= 4.0:
                return False  # the centre line itself
            for q in parallel:
                if abs(q["r_mid"] - mirror) > 8.0:
                    continue
                overlap = (min(max(p["a1"], p["a2"]),
                               max(q["a1"], q["a2"]))
                           - max(min(p["a1"], p["a2"]),
                                 min(q["a1"], q["a2"])))
                if overlap >= 0.4 * min(p["length"], q["length"]):
                    return True
            return False
        sym_par = [p for p in long_par if _symmetric(p)]
        if sym_par:
            long_par = sym_par
    r_lo = min(p["r_mid"] for p in long_par)
    r_hi = max(p["r_mid"] for p in long_par)
    if center_coord is not None:
        axis_coord = center_coord
        r_px = max(abs(r_lo - axis_coord), abs(r_hi - axis_coord))
        both_sides = (r_lo < axis_coord - 4.0
                      and r_hi > axis_coord + 4.0)
        if both_sides and abs((r_lo + r_hi) / 2.0
                              - center_coord) <= 8.0:
            # Part symmetry is the measured axis (centre line may be
            # a few px off from stroke doubling).
            axis_coord = (r_lo + r_hi) / 2.0
            r_px = (r_hi - r_lo) / 2.0
    else:
        # Axis evidence = symmetric pair of long parallel lines with
        # overlapping axial extent (the two OD walls).
        lo_lines = [p for p in long_par if abs(p["r_mid"] - r_lo) <= 4.0]
        hi_lines = [p for p in long_par if abs(p["r_mid"] - r_hi) <= 4.0]
        overlap = 0.0
        for a in lo_lines:
            for b in hi_lines:
                overlap = max(overlap,
                              min(max(a["a1"], a["a2"]),
                                  max(b["a1"], b["a2"]))
                              - max(min(a["a1"], a["a2"]),
                                    min(b["a1"], b["a2"])))
        if r_hi - r_lo < 24.0 or overlap < 0.5 * max_par:
            return None, "no centre line and no symmetric OD line pair", \
                False
        axis_coord = (r_lo + r_hi) / 2.0
        r_px = (r_hi - r_lo) / 2.0
    if r_px < 12.0:
        return None, "radial envelope too small to measure", \
            center_coord is not None
    od_lines = [p for p in long_par
                if abs(abs(p["r_mid"] - axis_coord) - r_px) <= 4.0]
    if not od_lines:
        return None, "no outer-diameter lines at the radial envelope", \
            center_coord is not None
    a_lo = min(min(p["a1"], p["a2"]) for p in od_lines)
    a_hi = max(max(p["a1"], p["a2"]) for p in od_lines)
    # Phase 18 integration fix: OD extension lines merge with the OD
    # wall and overshoot the faces axially.  True faces are long
    # perpendicular lines spanning most of the radial envelope;
    # when at least two exist inside the OD extent, they bound the
    # axial envelope.
    _face_cands = []
    for p in perp:
        if p["length"] < 0.75 * 2.0 * r_px:
            continue
        if not (a_lo - 8.0 <= p["a_mid"] <= a_hi + 8.0):
            continue
        _rlo = min(p["r1"], p["r2"]) - axis_coord
        _rhi = max(p["r1"], p["r2"]) - axis_coord
        if _rlo <= -0.75 * r_px and _rhi >= 0.75 * r_px:
            _face_cands.append(p["a_mid"])
    if len(_face_cands) >= 2:
        # Dimension lines also span the full radial envelope, so the
        # outermost pair is not the part.  Choose the face pair whose
        # span matches an axial callout (the height) at OD scale and
        # which encloses the most profile-wall length.
        _scale0 = 2.0 * r_px / max_dia_mm
        _clusters = []
        for _pos in sorted(_face_cands):
            if _clusters and _pos - _clusters[-1][-1] <= 8.0:
                _clusters[-1].append(_pos)
            else:
                _clusters.append([_pos])
        _centers = [sum(g) / len(g) for g in _clusters]
        _best = None
        for _i, _flo in enumerate(_centers):
            for _fhi in _centers[_i + 1:]:
                _span_mm = (_fhi - _flo) / _scale0
                if _span_mm < 2.0:
                    continue
                _match = min(
                    (abs(_span_mm - v) / v for v in (axial_values or [])
                     if v > 0), default=None)
                if _match is None or _match > 0.06:
                    continue
                _wall = sum(
                    p["length"] for p in parallel
                    if _flo - 8.0 <= p["a_mid"] <= _fhi + 8.0
                    and abs(p["r_mid"] - axis_coord) > 0.12 * r_px)
                _score = _wall - 4000.0 * _match
                if _best is None or _score > _best[0]:
                    _best = (_score, _flo, _fhi)
        if _best is not None:
            a_lo, a_hi = _best[1], _best[2]
        else:
            _flo, _fhi = min(_face_cands), max(_face_cands)
            if _fhi - _flo >= 20.0:
                a_lo, a_hi = _flo, _fhi
    env_px = a_hi - a_lo
    if env_px < 20.0:
        return None, "axial envelope too small to measure", \
            center_coord is not None
    scale = 2.0 * r_px / max_dia_mm  # px per mm, from bound OD
    cluster_tol = min(8.0, max(3.0, 0.6 * scale))

    def radial_interval(p):
        o1, o2 = p["r1"] - axis_coord, p["r2"] - axis_coord
        lo, hi = min(o1, o2), max(o1, o2)
        if lo <= 0.0 <= hi:
            return 0.0, max(abs(lo), abs(hi))
        return min(abs(lo), abs(hi)), max(abs(lo), abs(hi))

    # Interior axial edge clusters (faces/shoulders/groove edges).
    min_edge_len = max(4.0, 0.3 * scale)
    edge_items = []
    for p in perp:
        if p["length"] < min_edge_len:
            continue
        if not (a_lo + 4.0 < p["a_mid"] < a_hi - 4.0):
            continue
        rmin, rmax = radial_interval(p)
        # Phase 18 integration fix: step/groove edge lines merge with
        # their extension lines and overshoot the OD radially; clip
        # to the envelope instead of discarding the edge.  A line
        # wholly outside the radial envelope is still furniture.
        if rmin > r_px or rmax < 0.28 * r_px:
            continue
        rmax = min(rmax, r_px)
        if rmax - rmin < max(3.5, 0.3 * scale):
            continue
        edge_items.append({**p, "pos": p["a_mid"],
                           "rmin_px": rmin, "rmax_px": rmax})
    edges = []
    for g in _cluster(edge_items, cluster_tol, "pos"):
        edges.append({
            "pos_px": g["pos"],
            "pos_mm": (g["pos"] - a_lo) / scale,
            "rmin_mm": min(i["rmin_px"] for i in g["items"]) / scale,
            "rmax_mm": max(i["rmax_px"] for i in g["items"]) / scale,
            "extent_mm": (max(i["rmax_px"] for i in g["items"])
                          - min(i["rmin_px"] for i in g["items"])) / scale,
        })
    # Face radii (inner diameter at each face) from face lines.
    faces: Dict[str, Optional[float]] = {"bottom": None, "top": None}
    for name, face_a in (("bottom", a_lo), ("top", a_hi)):
        rmins = []
        for p in perp:
            if abs(p["a_mid"] - face_a) > cluster_tol:
                continue
            rmin, rmax = radial_interval(p)
            if rmin > r_px:
                continue
            rmax = min(rmax, r_px)
            if rmax - rmin >= max(3.5, 0.3 * scale):
                rmins.append(rmin)
        if rmins:
            faces[name] = min(rmins) / scale
    # Radial diameter spans: parallel walls clustered by |offset|,
    # with axial coverage (which face a diameter opens from is decided
    # by where its wall lies, not by ordering).
    wall_items = []
    for p in parallel:
        if p["length"] < max(5.0, 0.35 * scale):
            continue
        if not (a_lo - 4.0 <= p["a_mid"] <= a_hi + 4.0):
            continue
        offset = abs(p["r_mid"] - axis_coord)
        if offset < 0.12 * r_px or offset > r_px + max(4.0, 0.5 * scale):
            continue
        wall_items.append({**p, "pos": offset})
    radial = []
    for g in _cluster(wall_items, min(8.0, max(3.0, 0.45 * scale)), "pos"):
        lo = max(a_lo, min(min(i["a1"], i["a2"]) for i in g["items"]))
        hi = min(a_hi, max(max(i["a1"], i["a2"]) for i in g["items"]))
        radial.append({
            "dia_mm": 2.0 * g["pos"] / scale,
            "lo_mm": (lo - a_lo) / scale,
            "hi_mm": (hi - a_lo) / scale,
            "total_length_px": g["total_length"],
        })
    radial.sort(key=lambda r: -r["dia_mm"])
    if horiz:
        envelope = {"x": a_lo, "y": axis_coord - r_px,
                    "w": env_px, "h": 2.0 * r_px}
    else:
        envelope = {"x": axis_coord - r_px, "y": a_lo,
                    "w": 2.0 * r_px, "h": env_px}
    ext = {
        "orientation": orientation, "axis_coord_px": axis_coord,
        "axis_evidence": ("centre line" if center_coord is not None
                          else "symmetric OD line pair"),
        "scale_px_per_mm": scale, "a_lo_px": a_lo, "a_hi_px": a_hi,
        "env_px": env_px, "env_mm": env_px / scale, "r_px": r_px,
        "edges": edges, "faces_rmin_mm": faces, "radial": radial,
        "part_envelope_px": envelope,
    }
    return ext, "", True


def _circular_view_bounds(geometry, section, scale, od_mm):
    circles = []
    for c in (geometry or {}).get("circles") or []:
        if not isinstance(c, dict):
            continue
        cx = _f(c.get("cx", c.get("x")))
        cy = _f(c.get("cy", c.get("y")))
        r = _f(c.get("radius", c.get("r")))
        if None in (cx, cy, r) or r <= 0:
            continue
        if _inside((cx, cy), section):
            continue  # inside the section: not the circular view
        expected = od_mm * scale
        if abs(2.0 * r - expected) > 0.15 * expected:
            continue
        circles.append((cx, cy, r))
    if not circles:
        return None
    # Group concentric circles; >1 distinct centre is ambiguous.
    groups: List[List[Tuple[float, float, float]]] = []
    for c in circles:
        for g in groups:
            if math.hypot(c[0] - g[0][0], c[1] - g[0][1]) \
                    <= max(10.0, 0.1 * c[2]):
                g.append(c)
                break
        else:
            groups.append([c])
    if len(groups) != 1:
        return None
    cx, cy, r = max(groups[0], key=lambda c: c[2])
    return {"x": cx - r, "y": cy - r, "w": 2.0 * r, "h": 2.0 * r}


# ----------------------------------------------------------------------
# candidate enumeration + scoring
# ----------------------------------------------------------------------
def _payload_item(role, dim, datum=None, value=None, raw=None, conf=None):
    return {"role": role,
            "value_mm": dim["value"] if value is None else value,
            "confidence": dim["confidence"] if conf is None else conf,
            "raw_text": dim["raw_text"] if raw is None else raw,
            "datum": datum}


def _describe(payload, derived):
    dias = {d["role"]: d for d in payload["diameters"]}
    ax = {a["role"]: a for a in payload["axials"]}
    parts = []
    for role in ("outer", "counterbore", "groove", "bore", "opening"):
        if role in dias:
            parts.append(f"{dias[role]['raw_text']} as {role}")
    for role in ("height", "bore_depth", "counterbore_depth",
                 "opening_depth", "groove_width", "groove_position"):
        if role in ax:
            datum = ax[role].get("datum")
            parts.append(f"{ax[role]['raw_text']} as {role}"
                         + (f" from the {datum} face" if datum else ""))
    return "; ".join(parts)


def _score_candidate(payload, derived, dia_dims, axial_dims,
                     unconsumed_dims, ext, extra_terms=()):
    """Validate through the builder and score predicted vs measured.
    Returns candidate dict, or ('refused', builder_result)."""
    built = build_revolved_ring(payload)
    if built.get("status") != "buildable":
        return ("refused", built)
    segments = built["feature_graph"]["revolve_segments"]
    height = built["envelope"]["height_mm"]
    dias = {d["role"]: d for d in payload["diameters"]}
    ax = {a["role"]: a for a in payload["axials"]}
    terms: List[float] = []
    flagged: List[str] = []

    # Predicted interior edges with role labels.
    labeled: List[Tuple[float, List[str]]] = []
    if "bore_depth" in ax:
        d = ax["bore_depth"]
        pos = d["value_mm"] if d["datum"] == "bottom" \
            else height - d["value_mm"]
        labels = ["bore_depth"] + (["opening_depth"]
                                   if "opening_depth" in ax else [])
        labeled.append((pos, labels))
    elif "opening_depth" in ax:
        d = ax["opening_depth"]
        pos = d["value_mm"] if d["datum"] == "bottom" \
            else height - d["value_mm"]
        labeled.append((pos, ["opening_depth"]))
    if "counterbore_depth" in ax:
        d = ax["counterbore_depth"]
        pos = d["value_mm"] if d["datum"] == "bottom" \
            else height - d["value_mm"]
        labeled.append((pos, ["counterbore_depth"]))
    groove_span = None
    if "groove" in dias:
        gp, gw = ax["groove_position"], ax["groove_width"]["value_mm"]
        if gp["datum"] == "bottom":
            groove_span = (gp["value_mm"], gp["value_mm"] + gw)
        else:
            groove_span = (height - gp["value_mm"] - gw,
                           height - gp["value_mm"])
        labeled.append((groove_span[0],
                        ["groove_width", "groove_position"]))
        labeled.append((groove_span[1],
                        ["groove_width", "groove_position"]))
    pred_edges = []
    for i in range(len(segments) - 1):
        pos = segments[i]["x1"]
        labels: List[str] = []
        for lpos, ll in labeled:
            if abs(lpos - pos) <= 0.11:
                labels.extend(ll)
        pred_edges.append({
            "pos_mm": pos,
            "rmin_mm": min(segments[i]["r_in"], segments[i + 1]["r_in"]),
            "rmax_mm": max(segments[i]["r_in"],
                           segments[i + 1]["r_in"]),
            "labels": labels, "matched": None,
        })
    # Axial scale correction: OD-extension lines bias the radial
    # scale a few percent on real sheets; within the ±4% scale-
    # consistency gate, measured axial positions are rescaled so the
    # measured envelope matches the candidate height.  Modelled
    # values always come from callouts, never from pixels.
    _ax_factor = (height / ext["env_mm"]
                  if ext["env_mm"] > 0
                  and abs(height / ext["env_mm"] - 1.0) <= 0.04
                  else 1.0)

    def _corr(pos_mm):
        return pos_mm * _ax_factor

    # Greedy nearest matching predicted <-> measured edges.
    pairs = []
    for pi, pe in enumerate(pred_edges):
        for mi, me in enumerate(ext["edges"]):
            delta = abs(pe["pos_mm"] - _corr(me["pos_mm"]))
            if delta <= EDGE_MATCH_TOL_MM:
                pairs.append((delta, pi, mi))
    used_m = set()
    max_edge_term = 0.0
    for delta, pi, mi in sorted(pairs):
        if pred_edges[pi]["matched"] is not None or mi in used_m:
            continue
        pred_edges[pi]["matched"] = mi
        used_m.add(mi)
        me = ext["edges"][mi]
        # Extension-merged edge lines span the full radial envelope;
        # their radial interval carries no information, position does.
        _outer_r = dias["outer"]["value_mm"] / 2.0
        if me["rmin_mm"] <= 1.0 and me["rmax_mm"] >= 0.95 * _outer_r:
            radial_delta = 0.0
        else:
            radial_delta = (
                abs(pred_edges[pi]["rmin_mm"] - me["rmin_mm"])
                + abs(pred_edges[pi]["rmax_mm"] - me["rmax_mm"])) / 2.0
        term = math.hypot(delta, radial_delta)
        terms.append(term)
        max_edge_term = max(max_edge_term, term)
    unmatched_pred = [pe for pe in pred_edges if pe["matched"] is None]
    for pe in unmatched_pred:
        terms.append(UNMATCHED_PREDICTED_PENALTY_MM)
        for role in pe["labels"]:
            item = ax.get(role) or dias.get(
                {"groove_position": "groove",
                 "counterbore_depth": "counterbore"}.get(role, ""))
            if item and item["raw_text"] not in flagged:
                flagged.append(item["raw_text"])
    strong_unmatched_measured = []
    for mi, me in enumerate(ext["edges"]):
        if mi in used_m:
            continue
        near_known = (min(_corr(me["pos_mm"]),
                          height - _corr(me["pos_mm"])) <= 2.0
                      or any(abs(_corr(me["pos_mm"]) - pe["pos_mm"]) <= 2.0
                             for pe in pred_edges))
        # Face stroke-doubling / chamfer-like edge hugging a face or
        # a known edge: small penalty, never a strong unexplained
        # feature.  A strong edge is interior and far from knowns.
        if near_known:
            terms.append(0.3)
        else:
            terms.append(min(2.0, 0.8 + 0.15 * me["extent_mm"]))
            strong_unmatched_measured.append(me)
    # Diameter evidence: radial wall spans + edge/face radii.
    measured_dias = [r["dia_mm"] for r in ext["radial"]]
    for me in ext["edges"]:
        if me["rmin_mm"] > 1.0:
            measured_dias.append(2.0 * me["rmin_mm"])
        if me["rmax_mm"] < 0.95 * dias["outer"]["value_mm"] / 2.0:
            measured_dias.append(2.0 * me["rmax_mm"])
    for rmin in ext["faces_rmin_mm"].values():
        if rmin is not None and rmin > 1.0:
            measured_dias.append(2.0 * rmin)
    dia_measured: Dict[str, Tuple[float, float]] = {}
    span_deltas: Dict[str, float] = {}
    for role, item in dias.items():
        value = item["value_mm"]
        nearest = min(measured_dias, key=lambda m: abs(m - value),
                      default=None)
        delta = abs(nearest - value) if nearest is not None else 999.0
        dia_measured[role] = (nearest, delta)
        terms.append(min(delta, 3.0) * 0.7)
        if delta > DIA_MATCH_TOL_MM and item["raw_text"] not in flagged:
            flagged.append(item["raw_text"])
        # Axial extent of this diameter's wall(s).
        if role == "outer":
            pred_span = (0.0, height)
        else:
            spans = [(s["x0"], s["x1"]) for s in segments
                     if abs(2.0 * s["r_in"] - value) <= 0.11]
            pred_span = (min(s[0] for s in spans),
                         max(s[1] for s in spans)) if spans else None
        wall = min(ext["radial"], key=lambda r: abs(r["dia_mm"] - value),
                   default=None)
        if pred_span and wall and abs(wall["dia_mm"] - value) \
                <= DIA_MATCH_TOL_MM:
            # Wall coverage on real sheets is fragmented by stroke
            # doubling and extension merges; it is weak evidence
            # (half weight, capped) and only flags a callout when
            # the wall is near-continuous over its measured span.
            sd = (abs(pred_span[0] - _corr(wall["lo_mm"]))
                  + abs(pred_span[1] - _corr(wall["hi_mm"]))) / 2.0
            span_deltas[role] = sd
            terms.append(min(sd, 3.0) * 0.35)
            # No flagging from wall coverage: fragmented/merged walls
            # on real sheets make it score evidence only.  Edge
            # positions carry the role discrimination.
    # Face radii (skip axis-crossing extension-merged lines: rmin~0
    # is furniture, not a solid face).
    for name, seg in (("bottom", segments[0]), ("top", segments[-1])):
        rmin = ext["faces_rmin_mm"].get(name)
        if rmin is not None and rmin > 1.0:
            terms.append(abs(rmin - seg["r_in"]))
    envelope_delta = abs(height - ext["env_mm"])
    # Half weight: the same scale bias is already corrected in edge
    # positions; the ±4% consistency gate bounds it separately.
    terms.append(envelope_delta * 0.5)
    for _ in unconsumed_dims:
        terms.append(UNCONSUMED_PENALTY_MM)
    terms.extend(extra_terms)
    score = math.sqrt(sum(t * t for t in terms) / len(terms)) if terms \
        else 999.0

    # Per-callout measured values for evidence.
    def edge_pos_for(role):
        for pe in pred_edges:
            if role in pe["labels"] and pe["matched"] is not None:
                return ext["edges"][pe["matched"]]["pos_mm"]
        return None

    assignments = []
    for role, item in dias.items():
        nearest, delta = dia_measured[role]
        assignments.append({"raw_text": item["raw_text"], "role": role,
                            "measured_mm": nearest, "delta_mm": delta})
    for role, item in ax.items():
        measured = None
        if role == "height":
            measured = ext["env_mm"]
        elif role in ("bore_depth", "opening_depth",
                      "counterbore_depth"):
            pos = edge_pos_for(role)
            if pos is not None:
                measured = pos if item["datum"] == "bottom" \
                    else ext["env_mm"] - pos
        elif role == "groove_width":
            gpos = [ext["edges"][pe["matched"]]["pos_mm"]
                    for pe in pred_edges
                    if "groove_width" in pe["labels"]
                    and pe["matched"] is not None]
            if len(gpos) == 2:
                measured = abs(gpos[1] - gpos[0])
        elif role == "groove_position":
            gpos = [ext["edges"][pe["matched"]]["pos_mm"]
                    for pe in pred_edges
                    if "groove_position" in pe["labels"]
                    and pe["matched"] is not None]
            if len(gpos) == 2:
                measured = min(gpos) if item["datum"] == "bottom" \
                    else ext["env_mm"] - max(gpos)
        assignments.append({
            "raw_text": item["raw_text"], "role": role,
            "measured_mm": measured,
            "delta_mm": (abs(measured - item["value_mm"])
                         if measured is not None else None),
        })
    signature = (tuple((round(s["x0"], 2), round(s["x1"], 2),
                        round(s["r_in"], 2)) for s in segments),
                 frozenset(d["raw_text"] for d in dia_dims + axial_dims))
    return {
        "payload": payload, "derived": derived, "score": score,
        "ss": sum(t * t for t in terms),
        "max_edge_term": max_edge_term,
        "unmatched_pred": len(unmatched_pred),
        "strong_unmatched_measured": strong_unmatched_measured,
        "dia_deltas": {r: d for r, (_m, d) in dia_measured.items()},
        "span_deltas": span_deltas, "envelope_delta": envelope_delta,
        "height": height, "assignments": assignments,
        "unconsumed": [d["raw_text"] for d in unconsumed_dims],
        "flagged": flagged, "signature": signature,
        "summary": _describe(payload, derived),
    }


def _enumerate(dias, axials, ext):
    """All buildable candidates (full consumption, plus variants leaving
    at most one diameter and one axial unconsumed so an extra callout
    is named precisely instead of forcing a wrong role)."""
    candidates: List[Dict[str, Any]] = []
    refusals: List[Dict[str, Any]] = []
    state = {"count": 0, "truncated": False}
    outer = dias[0]
    rest = dias[1:]

    # Diameter role assignments.
    dia_assignments: List[Dict[str, Dict[str, Any]]] = []

    def assign_dias(idx, used_roles, current, skipped):
        if idx == len(rest):
            if "bore" in current:
                dia_assignments.append(dict(current))
            return
        dim = rest[idx]
        for role in ("counterbore", "groove", "bore", "opening"):
            if role in used_roles:
                continue
            current[role] = dim
            assign_dias(idx + 1, used_roles | {role}, current, skipped)
            del current[role]
        if skipped < 1:
            current["_skipped"] = dim
            assign_dias(idx + 1, used_roles, current, skipped + 1)
            del current["_skipped"]

    assign_dias(0, set(), {}, 0)

    for dia_roles in dia_assignments:
        bore = dia_roles["bore"]["value"]
        if bore >= outer["value"] - 0.1:
            continue
        ok = True
        for role in ("counterbore", "groove"):
            if role in dia_roles and not (
                    bore + 0.1 < dia_roles[role]["value"]
                    < outer["value"] - 0.1):
                ok = False
        if "opening" in dia_roles and \
                dia_roles["opening"]["value"] >= bore - 0.1:
            ok = False
        if "counterbore" in dia_roles and "groove" in dia_roles and \
                abs(dia_roles["counterbore"]["value"]
                    - dia_roles["groove"]["value"]) <= 0.1:
            ok = False
        if not ok:
            continue
        has_opening = "opening" in dia_roles
        has_cb = "counterbore" in dia_roles
        has_groove = "groove" in dia_roles
        # Axial slots in pruning order: height first (scale gate).
        slots = ["height"]
        if has_opening:
            slots += ["bore_depth", "opening_depth"]
        if has_cb:
            slots.append("counterbore_depth")
        if has_groove:
            slots += ["groove_width", "groove_loc"]

        def slot_options(slot, chosen, used_idx, height_val):
            opts = []
            for i, dim in enumerate(axials):
                if i in used_idx:
                    continue
                v = dim["value"]
                if slot == "height":
                    implied = ext["env_px"] / v
                    if abs(implied - ext["scale_px_per_mm"]) \
                            / ext["scale_px_per_mm"] > SCALE_CONSISTENCY:
                        continue
                    opts.append((i, "height", None, None))
                elif slot == "groove_width":
                    if height_val is not None and v >= height_val:
                        continue
                    opts.append((i, "groove_width", None, None))
                elif slot == "groove_loc":
                    if height_val is not None and v >= height_val:
                        continue
                    for datum in ("bottom", "top"):
                        opts.append((i, "groove_position", datum, None))
                    if "bore_depth" in chosen:
                        # Explicit groove-to-shoulder distance; near-edge
                        # and far-edge readings both enumerated, geometry
                        # + margin decide.
                        opts.append((i, "groove_to_shoulder", None,
                                     "near"))
                        opts.append((i, "groove_to_shoulder", None,
                                     "far"))
                else:  # depth slots
                    if height_val is not None and v >= height_val:
                        continue
                    for datum in ("bottom", "top"):
                        opts.append((i, slot, datum, None))
            return opts

        def finish(chosen):
            # chosen: slot -> (axial_idx, role, datum, variant)
            used = {c[0] for c in chosen.values()}
            unconsumed_ax = [axials[i] for i in range(len(axials))
                             if i not in used]
            if len(unconsumed_ax) > 1:
                return
            if has_opening and "bore_depth" not in chosen \
                    and "opening_depth" not in chosen:
                return
            if has_cb and "counterbore_depth" not in chosen:
                return
            if has_groove and ("groove_width" not in chosen
                               or "groove_loc" not in chosen):
                return
            derived: List[Dict[str, Any]] = []
            axial_items: List[Dict[str, Any]] = []
            height_val = None
            if "height" in chosen:
                i = chosen["height"][0]
                height_val = axials[i]["value"]
                axial_items.append(_payload_item("height", axials[i]))
            elif "bore_depth" in chosen and "opening_depth" in chosen:
                bd = axials[chosen["bore_depth"][0]]
                od = axials[chosen["opening_depth"][0]]
                if chosen["bore_depth"][2] == chosen["opening_depth"][2]:
                    return
                height_val = bd["value"] + od["value"]
                implied = ext["env_px"] / height_val
                if abs(implied - ext["scale_px_per_mm"]) \
                        / ext["scale_px_per_mm"] > SCALE_CONSISTENCY:
                    return
                derived.append({
                    "role": "height", "value_mm": height_val,
                    "derivation": f"bore_depth {bd['value']:g} + "
                                  f"opening_depth {od['value']:g}",
                    "explicit_raw_text": f"{bd['raw_text']} + "
                                         f"{od['raw_text']}"})
                axial_items.append(_payload_item(
                    "height", bd, value=height_val,
                    raw=f"{bd['raw_text']} + {od['raw_text']} "
                        f"(derived height)",
                    conf=min(bd["confidence"], od["confidence"])))
            else:
                return
            for slot in ("bore_depth", "opening_depth",
                         "counterbore_depth", "groove_width"):
                if slot in chosen:
                    i, role, datum, _v = chosen[slot]
                    axial_items.append(
                        _payload_item(role, axials[i], datum=datum))
            if has_opening and "bore_depth" in chosen \
                    and "opening_depth" not in chosen:
                bd = axials[chosen["bore_depth"][0]]
                derived.append({
                    "role": "opening_depth",
                    "value_mm": height_val - bd["value"],
                    "derivation": f"height {height_val:g} - bore_depth "
                                  f"{bd['value']:g}",
                    "explicit_raw_text": bd["raw_text"]})
            if has_groove:
                i, role, datum, variant = chosen["groove_loc"]
                gw_dim = axials[chosen["groove_width"][0]]
                if role == "groove_position":
                    axial_items.append(_payload_item(
                        "groove_position", axials[i], datum=datum))
                else:
                    gts = axials[i]
                    bd_idx, _r, bd_datum, _v = chosen["bore_depth"]
                    bd = axials[bd_idx]
                    d_near = gts["value"] if variant == "near" \
                        else gts["value"] - gw_dim["value"]
                    if d_near < 0:
                        return
                    # Position from the bore face: shoulder at bore_depth
                    # from that face, groove inside the bore span.
                    pos = bd["value"] - d_near - gw_dim["value"]
                    if pos <= 0:
                        return
                    if variant == "near":
                        derivation = (
                            f"bore_depth {bd['value']:g} - "
                            f"groove-to-shoulder {gts['value']:g} - "
                            f"groove_width {gw_dim['value']:g}")
                    else:
                        derivation = (
                            f"bore_depth {bd['value']:g} - "
                            f"groove-to-shoulder(far edge) "
                            f"{gts['value']:g}")
                    derived.append({
                        "role": "groove_position", "value_mm": pos,
                        "derivation": derivation,
                        "explicit_raw_text": gts["raw_text"]})
                    axial_items.append(_payload_item(
                        "groove_position", gts, datum=bd_datum,
                        value=pos,
                        raw=f"{gts['raw_text']} (derived groove "
                            f"position)",
                        conf=min(gts["confidence"], bd["confidence"],
                                 gw_dim["confidence"])))
            # Diameter payload items with face datums where known.
            dia_items = [_payload_item("outer", outer)]
            datum_for = {}
            if "bore_depth" in chosen:
                datum_for["bore"] = chosen["bore_depth"][2]
                datum_for["opening"] = ("top" if datum_for["bore"]
                                        == "bottom" else "bottom")
            if "opening_depth" in chosen:
                datum_for["opening"] = chosen["opening_depth"][2]
            if "counterbore_depth" in chosen:
                datum_for["counterbore"] = \
                    chosen["counterbore_depth"][2]
            for role in ("counterbore", "groove", "bore", "opening"):
                if role in dia_roles:
                    dia_items.append(_payload_item(
                        role, dia_roles[role],
                        datum=datum_for.get(role)))
            payload = {
                "diameters": dia_items, "axials": axial_items,
                "evidence": {"section_view": True,
                             "concentric_circles": None},
            }
            unconsumed = unconsumed_ax + (
                [dia_roles["_skipped"]] if "_skipped" in dia_roles
                else [])
            consumed_dias = [outer] + [dia_roles[r] for r in dia_roles
                                       if r != "_skipped"]
            consumed_ax = [axials[i] for i in used]
            state["count"] += 1
            if state["count"] > MAX_CANDIDATES:
                state["truncated"] = True
                return
            extra_terms = []
            gw_idx = chosen["groove_width"][0] \
                if "groove_width" in chosen else None
            if any(axials[i].get("fit") for i in used if i != gw_idx):
                extra_terms.append(0.8)
            result = _score_candidate(payload, derived, consumed_dias,
                                      consumed_ax, unconsumed, ext,
                                      extra_terms=extra_terms)
            if isinstance(result, tuple):
                refusals.append(result[1])
            else:
                candidates.append(result)

        def recurse(slot_idx, chosen, used_idx, height_val):
            if state["truncated"]:
                return
            if slot_idx == len(slots):
                finish(chosen)
                return
            slot = slots[slot_idx]
            optional = slot in ("bore_depth", "opening_depth", "height")
            for opt in slot_options(slot, chosen, used_idx, height_val):
                chosen[slot] = opt
                hv = axials[opt[0]]["value"] if slot == "height" \
                    else height_val
                recurse(slot_idx + 1, chosen, used_idx | {opt[0]}, hv)
                del chosen[slot]
            if optional:
                recurse(slot_idx + 1, chosen, used_idx, height_val)

        recurse(0, {}, set(), None)
        if state["truncated"]:
            break
    return candidates, refusals, state["truncated"]


# ----------------------------------------------------------------------
# one orientation -> result dict | None (not applicable)
# ----------------------------------------------------------------------
def _bind_orientation(dias, axials, blockers, excluded, lines, section,
                      geometry, orientation):
    ext, reason, axis_evidence = _extract(
        lines, section, orientation, dias[0]["value"],
        axial_values=[a["value"] for a in axials])
    if ext is None:
        if not axis_evidence:
            return None
        return {
            "status": "ambiguous", "payload": None, "derived": [],
            "evidence": {
                "axis_orientation": orientation,
                "axis_coord_px": None, "scale_px_per_mm": None,
                "part_envelope_px": None,
                "circular_view_bounds_px": None,
                "edge_positions_px": [], "edge_positions_mm": [],
                "radial_spans_mm": [], "assignments": [],
                "score_mm": None, "margin_mm": None,
                "excluded": excluded,
            },
            "question": f"The section view has an axis but its profile "
                        f"could not be measured ({reason}); please "
                        f"confirm the outer diameter and height faces "
                        f"in the section?",
            "unconsumed": [d["raw_text"] for d in dias + axials],
        }
    evidence = {
        "axis_orientation": orientation,
        "axis_coord_px": ext["axis_coord_px"],
        "axis_evidence": ext["axis_evidence"],
        "scale_px_per_mm": ext["scale_px_per_mm"],
        "part_envelope_px": ext["part_envelope_px"],
        "circular_view_bounds_px": _circular_view_bounds(
            geometry, section, ext["scale_px_per_mm"], dias[0]["value"]),
        "edge_positions_px": sorted(
            [ext["a_lo_px"], ext["a_hi_px"]]
            + [e["pos_px"] for e in ext["edges"]]),
        "edge_positions_mm": sorted(
            [0.0, ext["env_mm"]] + [e["pos_mm"] for e in ext["edges"]]),
        "radial_spans_mm": [r["dia_mm"] for r in ext["radial"]],
        "assignments": [], "score_mm": None, "margin_mm": None,
        "excluded": excluded,
    }
    if blockers:
        b = blockers[0]
        return {
            "status": "ambiguous", "payload": None, "derived": [],
            "evidence": evidence,
            "question": f"Dimension '{b['raw_text']}' near the section "
                        f"was read with confidence "
                        f"{b['confidence']:.2f}, below the "
                        f"{CONF_MIN:.2f} gate, and is not a duplicate "
                        f"of a confident callout; please confirm its "
                        f"value and what feature it describes?",
            "unconsumed": [b["raw_text"] for b in blockers],
        }
    candidates, refusals, truncated = _enumerate(dias, axials, ext)
    if not candidates:
        if refusals:
            best_refusal = min(
                refusals,
                key=lambda r: (len(r.get("offending") or []),
                               0 if r.get("reason_code")
                               == "missing_dimension" else 1))
            question = best_refusal.get("question") or \
                "Which feature do the section callouts describe?"
            unconsumed = list(best_refusal.get("unconsumed") or [])
            for d in dias + axials:
                if d["raw_text"] not in unconsumed:
                    unconsumed.append(d["raw_text"])
        else:
            question = ("No assignment of the section callouts to ring "
                        "roles fits the measured section geometry; "
                        "which feature does each diameter describe?")
            unconsumed = [d["raw_text"] for d in dias + axials]
        return {"status": "ambiguous", "payload": None, "derived": [],
                "evidence": evidence, "question": question,
                "unconsumed": unconsumed}
    candidates.sort(key=lambda c: c["score"])
    best = candidates[0]
    # Margin vs second-best distinct, fully-consuming interpretation.
    second = None
    for cand in candidates[1:]:
        if cand["unconsumed"]:
            continue
        if cand["signature"] == best["signature"]:
            continue
        second = cand
        break
    margin = (math.sqrt(max(0.0, second["ss"] - best["ss"]))
              if second else None)
    evidence["assignments"] = best["assignments"]
    evidence["score_mm"] = best["score"]
    evidence["margin_mm"] = margin
    evidence["second_best_score_mm"] = second["score"] if second else None

    bound_ok = (
        not truncated
        and not best["unconsumed"]
        and best["unmatched_pred"] == 0
        and not best["strong_unmatched_measured"]
        and best["score"] <= SCORE_MAX_MM
        and best["max_edge_term"] <= EDGE_MATCH_TOL_MM
        and all(d <= DIA_MATCH_TOL_MM
                for d in best["dia_deltas"].values())
        # Wall-span deltas are score evidence only (fragmented walls
        # on real sheets); edge positions gate the binding.
        and best["envelope_delta"] <= max(1.2, 0.04 * best["height"])
        and (margin is None or margin >= MARGIN_MIN_MM)
    )
    if bound_ok:
        return {"status": "bound", "payload": best["payload"],
                "derived": best["derived"], "evidence": evidence,
                "question": None, "unconsumed": []}

    # Ambiguous: one precise question naming the blocker.
    if truncated:
        question = ("Too many role/datum interpretations fit the "
                    "section callouts to enumerate safely; please "
                    "confirm which diameter is the bore and which face "
                    "each depth is measured from?")
        unconsumed = [d["raw_text"] for d in dias + axials]
    elif best["unconsumed"]:
        question = (f"Dimension '{best['unconsumed'][0]}' near the "
                    f"section is not explained by the section geometry "
                    f"({best['summary']}); what feature does it "
                    f"describe, or does it belong to another view/part?")
        unconsumed = list(best["unconsumed"])
    elif margin is not None and margin < MARGIN_MIN_MM and second \
            and best["score"] <= SCORE_MAX_MM:
        question = (f"The section geometry matches two interpretations "
                    f"almost equally (scores {best['score']:.2f} mm vs "
                    f"{second['score']:.2f} mm): (1) {best['summary']}; "
                    f"(2) {second['summary']}. Which is correct?")
        unconsumed = list(best["flagged"])
    elif best["strong_unmatched_measured"]:
        me = best["strong_unmatched_measured"][0]
        question = (f"The section shows a step edge "
                    f"{me['pos_mm']:.1f} mm from the bottom face "
                    f"(radial span {2 * me['rmin_mm']:.1f}-"
                    f"{2 * me['rmax_mm']:.1f} mm diameter) with no "
                    f"matching callout in the best interpretation "
                    f"({best['summary']}); what feature is this edge?")
        unconsumed = list(best["flagged"])
    elif best["flagged"]:
        question = (f"Callout '{best['flagged'][0]}' does not match "
                    f"the measured section geometry in the best "
                    f"interpretation ({best['summary']}, score "
                    f"{best['score']:.2f} mm); what feature does it "
                    f"describe, or is its value/role wrong?")
        unconsumed = list(best["flagged"])
    else:
        question = (f"The best interpretation ({best['summary']}) "
                    f"matches the measured section geometry only to "
                    f"{best['score']:.2f} mm RMS, outside the "
                    f"{SCORE_MAX_MM:.2f} mm disambiguation tolerance; "
                    f"please confirm the roles and datum faces?")
        unconsumed = list(best["flagged"])
    return {"status": "ambiguous", "payload": None,
            "derived": best["derived"], "evidence": evidence,
            "question": question, "unconsumed": unconsumed}


def bind_section_datums(dims, geometry, view_bounds_map):
    """Bind ring/hub roles+datums from section geometry.

    Returns None when not applicable (no section view, <3 confident
    diameters near it, or no axis evidence); otherwise a bound or
    ambiguous result dict as documented in the module docstring.
    """
    section = _bounds_tuple((view_bounds_map or {}).get("section"))
    if section is None:
        return None
    dias, axials, blockers, excluded = _select_dims(
        dims, section, view_bounds_map)
    if len(dias) < 3:
        return None
    lines = _parse_lines(geometry)

    # Axis orientation hypotheses: centre lines first, then the
    # dimension-line axis majority, else both (scoring + margin decide;
    # a symmetric OD pair is itself axis evidence).
    center_h = _center_lines(lines, section, "horizontal")
    center_v = _center_lines(lines, section, "vertical")
    len_h = sum(c["length"] for c in center_h)
    len_v = sum(c["length"] for c in center_v)
    if len_h and len_h >= 1.5 * len_v:
        orientations = ["horizontal"]
    elif len_v and len_v >= 1.5 * len_h:
        orientations = ["vertical"]
    elif len_h or len_v:
        orientations = ["horizontal", "vertical"]
    else:
        axis_votes = [str(a.get("axis") or "").upper() for a in axials]
        votes_h = axis_votes.count("H")
        votes_v = axis_votes.count("V")
        total = votes_h + votes_v
        if total >= 2 and max(votes_h, votes_v) >= 0.65 * total:
            orientations = ["horizontal" if votes_h > votes_v
                            else "vertical"]
        else:
            orientations = ["horizontal", "vertical"]

    results = []
    for orientation in orientations:
        result = _bind_orientation(dias, axials, blockers, excluded,
                                   lines, section, geometry,
                                   orientation)
        if result is not None:
            results.append(result)
    if not results:
        return None
    bound = [r for r in results if r["status"] == "bound"]
    if len(bound) == 1:
        # The other orientation is a genuine competitor only if it also
        # produced a plausible (within-tolerance) interpretation.
        others = [r for r in results if r is not bound[0]
                  and r["evidence"].get("score_mm") is not None
                  and r["evidence"]["score_mm"] <= SCORE_MAX_MM]
        if not others:
            return bound[0]
        other = others[0]
        return {
            "status": "ambiguous", "payload": None,
            "derived": bound[0]["derived"],
            "evidence": bound[0]["evidence"],
            "question": "The section geometry fits both a "
                        f"{bound[0]['evidence']['axis_orientation']}-axis "
                        f"and a "
                        f"{other['evidence']['axis_orientation']}-axis "
                        f"interpretation; which way does the part axis "
                        f"run in the section view?",
            "unconsumed": [],
        }
    if len(bound) > 1:
        first, second = bound[0], bound[1]
        if first["payload"] == second["payload"]:
            return first
        return {
            "status": "ambiguous", "payload": None,
            "derived": first["derived"], "evidence": first["evidence"],
            "question": "The section geometry fits both a "
                        f"{first['evidence']['axis_orientation']}-axis "
                        f"and a "
                        f"{second['evidence']['axis_orientation']}-axis "
                        f"interpretation with different profiles; which "
                        f"way does the part axis run in the section "
                        f"view?",
            "unconsumed": [],
        }
    # All ambiguous: report the one with the best (lowest) score.
    return min(results,
               key=lambda r: (r["evidence"].get("score_mm")
                              if r["evidence"].get("score_mm") is not None
                              else 999.0))
