"""General-purpose CAD Vector Dimension-Line, Arrowhead & Leader Parser (Step 2).

Parses real engineering PDF dimensions directly from geometry (zero prose-label guessing!):
  - Linear dimensions: opposing collinear arrowheads/terminators + extension lines + numeric
    text near the dimension line -> {value, unit, axis ('H'|'V'|'D'), tip1, tip2,
    measured_span_pt, view_type, extension_traced, bound_to?}. 'D' is a diagonal pair along
    any axis; dimension text may sit up to 45% of span from the midpoint (score-penalized).
  - Diameter / Radius / Hole / Chamfer leader callouts: single arrowhead + leader line ->
    parsed {quantity, kind, diameter_mm/radius_mm/chamfer_size/angle_deg, depth_mm, thru, typ}.
  - Scale calibration is PER VIEW (Phase 10): dims grouped by view instance (named ortho
    views merged by type), robust median per view, ±0.5% consistency gate unchanged. Dims
    deviating >0.5% from their view median (view n>=3) are flagged `scale_outlier`, kept in
    `linear_dims`, and excluded from calibration only when inliers form a strict majority.
    `per_view_scale` reports each view; top-level `mm_per_pt` is the largest dim-bearing
    view's scale and `scale_calibrated` additionally requires that view calibrated and no
    multi-dim view internally contradictory (disagreement > 0.1 mm -> flagged issue!).
  - Exact unit conversion (`in -> mm` via `* 25.4`, reported explicitly!). If title-block unit
    is absent and scale is consistent with mm, marks `unit_assumed = "mm"` (requires engineer
    confirmation before granting `VERIFIED`).
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

SCALE_CONSISTENCY_MAX_REL = 0.005  # ±0.5% across parsed linear dims
DIM_CROSSCHECK_TOL_MM = 0.1        # ±0.1 mm parsed value vs measured geometry × scale

_NUM_RE = re.compile(r"^(\d+(?:[.,]\d+)?|\.\d+)$")
_HOLE_CALLOUT_RE = re.compile(
    r"(?:(\d+)\s*[x×X\-]\s*)?(?:Ø|ø|∅|Φ|φ|⌀|DIA\.?)\s*(\d+(?:[.,]\d+)?|\.\d+)"
    r"(?:\s*(THRU(?:\s+ALL)?|THROUGH))?"
    r"(?:\s*(?:↧|DEPTH|DP\.?)\s*(\d+(?:[.,]\d+)?|\.\d+))?",
    re.IGNORECASE,
)
_RADIUS_RE = re.compile(
    r"\bR\s*(\d+(?:[.,]\d+)?|\.\d+)(?:\s*(TYP\.?))?(?:\s*(\d+)\s*[x×X])?",
    re.IGNORECASE,
)
_THICKNESS_NOTE_RE = re.compile(
    r"^\s*(\d+(?:[.,]\d+)?|\.\d+)\s*(THK|THICK|WALL|FLOOR)(?:\s+TYP\.?)?\s*$",
    re.IGNORECASE,
)
_KEYWAY_NOTE_RE = re.compile(
    r"\bKEYWAY\s+(\d+(?:[.,]\d+)?)\s*(?:MM\s*)?WIDE",
    re.IGNORECASE,
)
# Catalog dimension label: symbol prefix + explicit numeric value ("tf 26.9", "O 210").
_SYM_NUM_RE = re.compile(r"^([A-Za-z][A-Za-z0-9]{0,2})\s+(\d+(?:[.,]\d+)?|\.\d+)$")
_SYM_NUM_EXCLUDE = {"R", "DP", "DIA", "THK", "TYP", "MAX", "MIN", "REF"}
_CHAMFER_RE = re.compile(
    r"(?:(\d+)\s*[x×X]\s*)?(\d+(?:[.,]\d+)?)\s*[x×X]\s*(\d+(?:[.,]\d+)?)\s*°\s*(CHAM(?:FER)?)?",
    re.IGNORECASE,
)


def _to_float(s: str) -> float:
    return float(s.replace(",", "."))


def _point_in_excluded(x: float, y: float, excluded: List[Dict[str, Any]]) -> bool:
    for b in excluded:
        bx0, by0, bx1, by1 = b["bbox"]
        if bx0 <= x <= bx1 and by0 <= y <= by1:
            return True
    return False


def _nearest_view(x: float, y: float, views: List[Dict[str, Any]]) -> Tuple[Optional[int], Optional[Dict[str, Any]]]:
    """Nearest view instance by bbox distance (tolerates views without a usable bbox)."""
    best_i, best_v, best_d = None, None, 1e18
    for idx, v in enumerate(views):
        bbox = v.get("bbox") if isinstance(v, dict) else None
        if not bbox or len(bbox) < 4:
            continue
        bx0, by0, bx1, by1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        dx = max(bx0 - x, 0.0, x - bx1)
        dy = max(by0 - y, 0.0, y - by1)
        d = math.hypot(dx, dy)
        if d < best_d:
            best_i, best_v, best_d = idx, v, d
    return best_i, best_v


def _nearest_view_type(x: float, y: float, views: List[Dict[str, Any]]) -> Optional[str]:
    _, v = _nearest_view(x, y, views)
    return v.get("view_type") if v else None


def _view_area(v: Optional[Dict[str, Any]]) -> float:
    if not v:
        return 0.0
    if v.get("w") and v.get("h"):
        return float(v["w"]) * float(v["h"])
    bbox = v.get("bbox") or []
    if len(bbox) >= 4:
        return abs(float(bbox[2]) - float(bbox[0])) * abs(float(bbox[3]) - float(bbox[1]))
    return 0.0


def _circle_geom(c: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    """(cx, cy, radius) tolerating {cx,cy,radius|diameter} and {center:[x,y],r} shapes."""
    try:
        if c.get("cx") is not None and c.get("cy") is not None:
            cx, cy = float(c["cx"]), float(c["cy"])
        elif c.get("center") is not None:
            cx, cy = float(c["center"][0]), float(c["center"][1])
        else:
            return None
        if c.get("radius") is not None:
            r = float(c["radius"])
        elif c.get("r") is not None:
            r = float(c["r"])
        elif c.get("diameter") is not None:
            r = float(c["diameter"]) / 2.0
        else:
            return None
    except (TypeError, ValueError, IndexError):
        return None
    return (cx, cy, r) if r > 0 else None


def _norm_thin_segs(raw: Any) -> List[Tuple[float, float, float, float]]:
    """Normalize thin_segs: (x1,y1,x2,y2) tuples/lists or {x1,y1,x2,y2}/{p1,p2} dicts."""
    out: List[Tuple[float, float, float, float]] = []
    for s in raw or []:
        try:
            if isinstance(s, dict):
                if s.get("p1") is not None and s.get("p2") is not None:
                    out.append((float(s["p1"][0]), float(s["p1"][1]), float(s["p2"][0]), float(s["p2"][1])))
                else:
                    out.append((float(s["x1"]), float(s["y1"]), float(s["x2"]), float(s["y2"])))
            elif len(s) >= 4:
                out.append((float(s[0]), float(s[1]), float(s[2]), float(s[3])))
        except (TypeError, ValueError, KeyError, IndexError):
            continue
    return out


def _trace_extensions(
    ld: Dict[str, Any],
    thin_segs: List[Tuple[float, float, float, float]],
    views: List[Dict[str, Any]],
) -> None:
    """Witness-line tracing (additive): for each tip, find a thin segment parallel to the
    extension direction (perpendicular to the dim axis), collinear with the tip within
    3 pt, spanning near the tip. If a traced segment endpoint lands within 3 pt of a view
    circle center / circle edge / view bbox edge, record a `bound_to` hint."""
    ti, tj = ld["tip1"], ld["tip2"]
    span = math.hypot(tj[0] - ti[0], tj[1] - ti[1])
    traced = {"tip1": False, "tip2": False}
    ld["extension_traced"] = traced
    if span < 1e-9 or not thin_segs:
        return
    ux, uy = (tj[0] - ti[0]) / span, (tj[1] - ti[1]) / span
    px, py = -uy, ux  # extension direction
    bound_by_tip: Dict[str, Dict[str, Any]] = {}
    for tip_key, tip in (("tip1", ti), ("tip2", tj)):
        best_bound: Optional[Dict[str, Any]] = None
        best_bbox_edge: Optional[Dict[str, Any]] = None
        for x1, y1, x2, y2 in thin_segs:
            sx, sy = x2 - x1, y2 - y1
            slen = math.hypot(sx, sy)
            if slen < 4.0 or abs((sx * px + sy * py) / slen) < 0.92:
                continue  # not parallel to extension direction
            # Collinearity: tip's perpendicular distance to the segment line, and the
            # tip's projection must fall near the segment span (gap/overshoot allowed).
            rx, ry = tip[0] - x1, tip[1] - y1
            if abs(rx * ux + ry * uy) > 3.0:
                continue
            proj = (rx * sx + ry * sy) / slen
            if proj < -8.0 or proj > slen + 8.0:
                continue
            traced[tip_key] = True
            for ex, ey in ((x1, y1), (x2, y2)):
                for v in views:
                    for c in (v.get("circles") or []):
                        g = _circle_geom(c)
                        if g is None:
                            continue
                        d_center = math.hypot(ex - g[0], ey - g[1])
                        if d_center <= 3.0:
                            cand = {"kind": "circle_center", "tip": tip_key,
                                    "view_type": v.get("view_type"),
                                    "circle": {"cx": g[0], "cy": g[1], "radius": g[2],
                                               "diameter": round(2.0 * g[2], 3)},
                                    "point": [round(ex, 3), round(ey, 3)],
                                    "distance_pt": round(d_center, 3)}
                        elif abs(d_center - g[2]) <= 3.0:
                            cand = {"kind": "edge", "tip": tip_key,
                                    "view_type": v.get("view_type"),
                                    "circle": {"cx": g[0], "cy": g[1], "radius": g[2],
                                               "diameter": round(2.0 * g[2], 3)},
                                    "point": [round(ex, 3), round(ey, 3)],
                                    "distance_pt": round(abs(d_center - g[2]), 3)}
                        else:
                            continue
                        if best_bound is None or cand["distance_pt"] < best_bound["distance_pt"]:
                            best_bound = cand
                    bbox = v.get("bbox") or []
                    if len(bbox) >= 4 and best_bbox_edge is None:
                        bx0, by0, bx1, by1 = (float(bbox[0]), float(bbox[1]),
                                              float(bbox[2]), float(bbox[3]))
                        on_v = (abs(ex - bx0) <= 3.0 or abs(ex - bx1) <= 3.0) and by0 - 3.0 <= ey <= by1 + 3.0
                        on_h = (abs(ey - by0) <= 3.0 or abs(ey - by1) <= 3.0) and bx0 - 3.0 <= ex <= bx1 + 3.0
                        if on_v or on_h:
                            best_bbox_edge = {"kind": "edge", "tip": tip_key,
                                          "view_type": v.get("view_type"),
                                          "point": [round(ex, 3), round(ey, 3)],
                                          "distance_pt": round(min(abs(ex - bx0), abs(ex - bx1),
                                                                   abs(ey - by0), abs(ey - by1)), 3)}
        if best_bound is None:
            best_bound = best_bbox_edge
        if best_bound is not None:
            bound_by_tip[tip_key] = best_bound
    if bound_by_tip:
        ld["bound_to_by_tip"] = bound_by_tip
        # Prefer a circle_center hint, then closest.
        ld["bound_to"] = min(
            bound_by_tip.values(),
            key=lambda b: (0 if b["kind"] == "circle_center" else 1, b["distance_pt"]),
        )


def _merge_nearby_callout_lines(
    words: List[Tuple[float, float, float, float, str]],
    excluded: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Group horizontally adjacent words on the same baseline (e.g. '4X', 'Ø9', 'THRU') into clean callouts."""
    work = []
    for x0, y0, x1, y1, txt in words:
        t = txt.strip()
        if not t:
            continue
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if _point_in_excluded(cx, cy, excluded):
            continue
        work.append((x0, y0, x1, y1, t))

    work.sort(key=lambda w: (round(w[1] / 6.0), w[0]))
    lines: List[Dict[str, Any]] = []
    for x0, y0, x1, y1, t in work:
        cy = 0.5 * (y0 + y1)
        lh = max(6.0, y1 - y0)
        placed = False
        for ln in lines:
            lcy = 0.5 * (ln["bbox"][1] + ln["bbox"][3])
            gap_x = x0 - ln["bbox"][2]
            prev_last = ln["text"].rsplit(" ", 1)[-1].strip()
            # Never glue two separate bare dimension numbers on adjacent parallel lines (e.g. '60 40', '90 70')
            if _NUM_RE.match(prev_last) and _NUM_RE.match(t):
                continue
            if abs(cy - lcy) <= max(4.5, lh * 0.55) and -4.0 <= gap_x <= max(18.0, lh * 1.4):
                ln["text"] = f"{ln['text']} {t}"
                ln["bbox"] = [min(ln["bbox"][0], x0), min(ln["bbox"][1], y0), max(ln["bbox"][2], x1), max(ln["bbox"][3], y1)]
                ln["cx"] = 0.5 * (ln["bbox"][0] + ln["bbox"][2])
                ln["cy"] = 0.5 * (ln["bbox"][1] + ln["bbox"][3])
                placed = True
                break
        if not placed:
            lines.append({"text": t, "bbox": [x0, y0, x1, y1], "cx": 0.5 * (x0 + x1), "cy": cy})
    return lines


def parse_vector_pdf_dimensions(
    sheet: Dict[str, Any],
    symbol_values: Optional[Dict[str, float]] = None,
    pdf_path: Optional[Any] = None,
    page_index: int = 0,
) -> Dict[str, Any]:
    """Parse linear dimensions, leader hole/radius/chamfer callouts, and calibrate `mm_per_pt` from geometry.

    Returns:
      linear_dims: [{value_raw, value_mm, unit, axis, tip1, tip2, measured_span_pt, view_type, raw_text, bbox, callout_delta_mm?}]
      leader_callouts: [{kind, quantity, value_raw, value_mm, depth_mm, thru, typ, angle_deg, raw_text, view_type, bbox, target_circle?}]
      mm_per_pt: float | None
      scale_residual_rel: float | None
      scale_calibrated: bool
      per_view_scale: {view_type: {mm_per_pt, residual_rel, n_dims, calibrated, ...}}
      primary_view_type: str | None  (view whose scale is top-level mm_per_pt)
      unit_used: str
      unit_explicit: bool
      unit_assumed: bool
      issues: [str]
      consumed_texts: set[str]  (exact raw line strings parsed as dimensional)
    """
    arrows = sheet.get("arrowheads") or []
    views = sheet.get("views") or []
    excluded = sheet.get("excluded_boxes") or []
    words = sheet.get("words") or []
    units = sheet.get("units")
    units_explicit = bool(sheet.get("units_explicit"))
    unit_used = units or "mm"
    unit_assumed = not units_explicit
    unit_factor = 25.4 if unit_used == "in" else 1.0

    callouts = _merge_nearby_callout_lines(words, excluded)
    consumed_idxs: set[int] = set()
    issues: List[str] = []

    # 1. Pair opposing collinear terminators along H/V or diagonal dimension lines!
    #    Supports BOTH outward-pointing (standard) AND inward-pointing (ISO short-feature)
    #    arrows. Tolerates {tip, dir, len_pt?, kind?}: tick/dot terminators pair only when
    #    they carry a usable axis direction; directionless/malformed entries are skipped.
    used_arrows: set[int] = set()
    linear_dims: List[Dict[str, Any]] = []
    # Collect (dist_score, span_pt, i, j, axis, ci, span_pt, sym) globally so the closest
    # text-to-dim-line match wins!
    matched_triples: List[Tuple[float, float, int, int, str, int, float, Optional[str], Optional[float]]] = []

    norm_arrows: List[Tuple[int, List[float], Tuple[float, float]]] = []
    for idx, a in enumerate(arrows):
        try:
            tip = [float(a["tip"][0]), float(a["tip"][1])]
            d = a.get("dir") or (0.0, 0.0)
            dn = math.hypot(float(d[0]), float(d[1]))
            if dn < 1e-6:
                continue
            norm_arrows.append((idx, tip, (float(d[0]) / dn, float(d[1]) / dn)))
        except (TypeError, ValueError, KeyError, IndexError, AttributeError):
            continue

    for ai in range(len(norm_arrows)):
        i, ti, di = norm_arrows[ai]
        for aj in range(ai + 1, len(norm_arrows)):
            j, tj, dj = norm_arrows[aj]
            if (di[0] * dj[0] + di[1] * dj[1]) > -0.85:
                continue
            dx = tj[0] - ti[0]
            dy = tj[1] - ti[1]
            span = math.hypot(dx, dy)
            if span < 5.0:
                continue
            ux, uy = dx / span, dy / span
            # Both terminator directions must align with the tip-to-tip axis (collinearity).
            align_i = di[0] * ux + di[1] * uy
            align_j = dj[0] * ux + dj[1] * uy
            if abs(align_i) < 0.85 or abs(align_j) < 0.85:
                continue
            is_outward = align_i < 0 and align_j > 0
            is_inward = align_i > 0 and align_j < 0 and span <= 65.0
            if align_i > 0 and align_j < 0 and span > 65.0:
                # Large ISO inward-arrow dimension (arrows outside extension
                # lines pointing in): accept only with extension-line
                # evidence at BOTH tips (thin segment perpendicular to the
                # dimension axis crossing near the tip).
                def _ext_evidence(tip):
                    for sx1, sy1, sx2, sy2 in (sheet.get("thin_segs") or []):
                        sdx, sdy = sx2 - sx1, sy2 - sy1
                        sl = math.hypot(sdx, sdy)
                        if sl < 8.0:
                            continue
                        if abs((sdx / sl) * ux + (sdy / sl) * uy) > 0.2:
                            continue  # not perpendicular
                        # distance tip to segment line, projection within seg
                        px, py = tip[0] - sx1, tip[1] - sy1
                        proj = px * sdx / sl + py * sdy / sl
                        dist = abs(px * -sdy / sl + py * sdx / sl)
                        if dist <= 3.0 and -4.0 <= proj <= sl + 4.0:
                            return True
                    return False
                is_inward = _ext_evidence(ti) and _ext_evidence(tj)
            if not (is_outward or is_inward):
                continue
            if abs(dy) <= 4.0 and abs(di[0]) >= 0.85:
                axis = "H"
            elif abs(dx) <= 4.0 and abs(di[1]) >= 0.85:
                axis = "V"
            elif min(abs(align_i), abs(align_j)) >= 0.97:
                # Diagonal pairs need near-exact alignment, else arrowheads from
                # neighbouring parallel H/V dims cross-pair into spurious diagonals.
                axis = "D"
            else:
                continue
            axis_penalty = 14.0 if axis == "D" else 0.0  # H/V readings win ties for text/arrows
            mx, my = 0.5 * (ti[0] + tj[0]), 0.5 * (ti[1] + tj[1])
            for ci, c in enumerate(callouts):
                s_clean = c["text"].strip()
                # Phase 9: engineer-selected parametric variant binds symbol
                # labels (D, L, dH7, ØD) to concrete mm values.
                sym = None
                if symbol_values:
                    cand = s_clean.lstrip("Øø∅Φφ⌀").strip()
                    if cand in symbol_values:
                        sym = cand
                    else:
                        m_fit = re.match(r"^([A-Za-z][A-Za-z0-9]?)[A-Za-z]\d{1,2}$", cand)
                        if m_fit and m_fit.group(1) in symbol_values:
                            sym = m_fit.group(1)
                label_val = None
                if not _NUM_RE.match(s_clean) and sym is None:
                    m_sn = _SYM_NUM_RE.match(s_clean)
                    if m_sn and m_sn.group(1).upper() not in _SYM_NUM_EXCLUDE:
                        sym = m_sn.group(1)
                        label_val = _to_float(m_sn.group(2))
                    else:
                        continue
                rx, ry = c["cx"] - mx, c["cy"] - my
                perp = abs(rx * -uy + ry * ux)
                # Large catalog text (height ~15 pt) sits farther off the line: scale
                # the perpendicular gate with text height (16 pt floor = legacy gate).
                text_h = max(0.0, c["bbox"][3] - c["bbox"][1])
                if perp > max(16.0, text_h * 1.5):
                    continue
                along_off = abs(rx * ux + ry * uy)
                centered_lim = max(16.0, span * 0.25)
                if along_off <= max(16.0, span * 0.45):
                    # Text on this dimension line; labels offset past the centered zone
                    # (catalog labels near one end) pay a score penalty so a centered
                    # label on a competing line still wins the global assignment.
                    score = (perp * 1.4 + along_off * 0.25
                             + max(0.0, along_off - centered_lim) * 0.35
                             + (0.0 if is_outward else 3.0) + axis_penalty)
                    matched_triples.append((score, span, i, j, axis, ci, span, sym, label_val))
                elif span <= 50.0:
                    # Narrow/short feature: allow text just outside one extension line
                    d_tip = min(math.hypot(c["cx"] - ti[0], c["cy"] - ti[1]), math.hypot(c["cx"] - tj[0], c["cy"] - tj[1]))
                    if d_tip <= 36.0:
                        score = perp * 1.5 + d_tip * 0.6 + (4.0 if is_outward else 2.0) + axis_penalty
                        matched_triples.append((score, span, i, j, axis, ci, span, sym, label_val))

    # Global best-first assignment (never let a nearby inner span steal an outer line's centered label!)
    matched_triples.sort(key=lambda t: (t[0], t[1]))
    tip_by_idx = {idx: tip for idx, tip, _ in norm_arrows}
    for _, _, i, j, axis, ci, span_pt, sym, label_val in matched_triples:
        if i in used_arrows or j in used_arrows or ci in consumed_idxs:
            continue
        used_arrows.add(i)
        used_arrows.add(j)
        consumed_idxs.add(ci)
        ti, tj = tip_by_idx[i], tip_by_idx[j]
        mx, my = 0.5 * (ti[0] + tj[0]), 0.5 * (ti[1] + tj[1])
        c = callouts[ci]
        if label_val is not None:
            # Explicit "symbol number" label: number is in drawing units.
            val_raw = label_val
            val_mm = round(val_raw * unit_factor, 4)
        elif sym is not None and symbol_values and sym in symbol_values:
            val_raw = float(symbol_values[sym])
            val_mm = round(val_raw, 4)  # already mm (variant binding converted)
        else:
            val_raw = _to_float(c["text"].strip())
            val_mm = round(val_raw * unit_factor, 4)
        if val_raw > 0.0:
            v_idx, v_near = _nearest_view(mx, my, views)
            linear_dims.append({
                "value_raw": val_raw,
                "value_mm": val_mm,
                "symbol": sym,
                "unit": unit_used,
                "axis": axis,
                "tip1": ti,
                "tip2": tj,
                "measured_span_pt": round(span_pt, 3),
                "view_type": v_near.get("view_type") if v_near else None,
                "view_index": v_idx,
                "raw_text": c["text"].strip(),
                "bbox": c["bbox"],
            })

    # 2. Parse leader / hole / radius / chamfer callouts across remaining callout lines!
    leader_callouts: List[Dict[str, Any]] = []
    for ci, c in enumerate(callouts):
        if ci in consumed_idxs:
            continue
        txt = c["text"].strip()
        # Phase 9: symbol diameter leader (Ød, dH7) bound by variant selection.
        if symbol_values:
            cand = txt.lstrip("Øø∅Φφ⌀").strip()
            sym = cand if cand in symbol_values else None
            if sym is None:
                m_fit = re.match(r"^([A-Za-z][A-Za-z0-9]?)[A-Za-z]\d{1,2}$", cand)
                if m_fit and m_fit.group(1) in symbol_values:
                    sym = m_fit.group(1)
            if sym is not None and ("Ø" in txt or "ø" in txt or "⌀" in txt or re.search(r"[A-Za-z]\d{1,2}$", cand)):
                leader_callouts.append({
                    "kind": "diameter",
                    "quantity": 1,
                    "value_raw": float(symbol_values[sym]),
                    "value_mm": round(float(symbol_values[sym]), 4),
                    "symbol": sym,
                    "thru": True,
                    "depth_mm": None,
                    "raw_text": txt,
                    "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                    "bbox": c["bbox"],
                })
                consumed_idxs.add(ci)
                continue
        # Phase 11: bare angle callout (bevel/taper angle, e.g. "37.5°").
        m_ang = re.match(r"^\s*(\d+(?:[.,]\d+)?)\s*(?:°|deg(?:rees?)?\.?)\s*$", txt, re.IGNORECASE)
        if m_ang:
            leader_callouts.append({
                "kind": "angle",
                "quantity": 1,
                "value_raw": _to_float(m_ang.group(1)),
                "value_mm": _to_float(m_ang.group(1)),
                "angle_deg": _to_float(m_ang.group(1)),
                "unit": "deg",
                "raw_text": txt,
                "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                "bbox": c["bbox"],
            })
            consumed_idxs.add(ci)
            continue
        m_ch = _CHAMFER_RE.search(txt)
        if m_ch and ("°" in txt or "CHAM" in txt.upper()):
            qty = int(m_ch.group(1)) if m_ch.group(1) else 1
            size_raw = _to_float(m_ch.group(2))
            ang_deg = _to_float(m_ch.group(3))
            leader_callouts.append({
                "kind": "chamfer",
                "quantity": qty,
                "value_raw": size_raw,
                "value_mm": round(size_raw * unit_factor, 4),
                "angle_deg": ang_deg,
                "raw_text": txt,
                "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                "bbox": c["bbox"],
            })
            consumed_idxs.add(ci)
            continue

        m_hs = list(_HOLE_CALLOUT_RE.finditer(txt))
        if m_hs:
            for m_h in m_hs:
                qty = int(m_h.group(1)) if m_h.group(1) else 1
                if qty == 1:
                    # "8 holes" on the line above "Ø22.2": quantity is in a
                    # neighbouring callout line, not the diameter line itself.
                    for oc in callouts:
                        if oc is c:
                            continue
                        m_q = re.match(r"^\s*(\d{1,3})\s+holes?\s*$",
                                       str(oc.get("text") or ""), re.IGNORECASE)
                        if m_q and abs(oc["cx"] - c["cx"]) <= 60 and \
                                abs(oc["cy"] - c["cy"]) <= 34:
                            qty = int(m_q.group(1))
                            break
                diam_raw = _to_float(m_h.group(2))
                thru = bool(m_h.group(3))
                dp_raw = _to_float(m_h.group(4)) if m_h.group(4) else None
                if diam_raw > 0.05:
                    leader_callouts.append({
                        "kind": "diameter",
                        "quantity": qty,
                        "value_raw": diam_raw,
                        "value_mm": round(diam_raw * unit_factor, 4),
                        "thru": thru,
                        "depth_mm": round(dp_raw * unit_factor, 4) if dp_raw is not None else None,
                        "raw_text": m_h.group(0).strip(),
                        "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                        "bbox": c["bbox"],
                    })
            consumed_idxs.add(ci)
            continue

        m_thk = _THICKNESS_NOTE_RE.match(txt)
        if m_thk:
            t_raw = _to_float(m_thk.group(1))
            kw = m_thk.group(2).upper()
            kind = "wall_thickness" if kw == "WALL" else ("floor_thickness" if kw == "FLOOR" else "thickness")
            if t_raw > 0.05:
                leader_callouts.append({
                    "kind": kind,
                    "quantity": 1,
                    "value_raw": t_raw,
                    "value_mm": round(t_raw * unit_factor, 4),
                    "raw_text": txt,
                    "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                    "bbox": c["bbox"],
                })
                consumed_idxs.add(ci)
                continue

        m_kw = _KEYWAY_NOTE_RE.search(txt)
        if m_kw:
            kw_raw = _to_float(m_kw.group(1))
            leader_callouts.append({
                "kind": "keyway",
                "quantity": 1,
                "value_raw": kw_raw,
                "value_mm": round(kw_raw * unit_factor, 4),
                "raw_text": txt,
                "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                "bbox": c["bbox"],
            })
            consumed_idxs.add(ci)
            continue

        m_r = _RADIUS_RE.search(txt)
        if m_r:
            rad_raw = _to_float(m_r.group(1))
            typ = bool(m_r.group(2))
            qty = int(m_r.group(3)) if m_r.group(3) else 1
            if rad_raw > 0.05:
                leader_callouts.append({
                    "kind": "fillet_radius",
                    "quantity": qty,
                    "value_raw": rad_raw,
                    "value_mm": round(rad_raw * unit_factor, 4),
                    "typ": typ,
                    "raw_text": txt,
                    "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                    "bbox": c["bbox"],
                })
                consumed_idxs.add(ci)
                continue

    # 2b. Phase 11 glyph-label OCR: catalog sheets whose dimension labels
    # are glyphs/images (no extractable text) leave arrowhead spans
    # unmatched. OCR label regions bound to those spans, confidence-gated;
    # bound numeric/symbol labels become linear dims, unbound spans become
    # blocking clarifications. Gated to sheets with few text dims (or a
    # bound variant) so normal sheets never pay OCR cost or risk.
    glyph_labels: List[Dict[str, Any]] = []
    if pdf_path is not None and arrows and (len(linear_dims) <= 2 or symbol_values):
        try:
            from app.services.glyph_label_ocr import ocr_glyph_labels, pair_arrowhead_spans
            _spans = pair_arrowhead_spans(arrows)
            _matched_tips = []
            for _ld in linear_dims:
                _matched_tips.extend([_ld.get("tip1"), _ld.get("tip2")])
            def _span_unmatched(sp: Dict[str, Any]) -> bool:
                for _k in ("tip1", "tip2", "p1", "p2"):
                    _p = sp.get(_k)
                    if _p and any(_t and abs(_p[0] - _t[0]) < 2.0 and abs(_p[1] - _t[1]) < 2.0
                                  for _t in _matched_tips):
                        return False
                return True
            _unmatched = [sp for sp in _spans if _span_unmatched(sp)][:24]
            if len(_unmatched) >= 2:
                import fitz as _fitz
                _doc = _fitz.open(str(pdf_path))
                _page = _doc[max(0, min(int(page_index), len(_doc) - 1))]
                _res = ocr_glyph_labels(_page, _unmatched)
                _doc.close()
                glyph_labels = _res.get("labels") or []
                for _lab in glyph_labels:
                    if _lab.get("status") != "bound":
                        continue
                    _sym = _lab.get("symbol")
                    _val = _lab.get("value")
                    if _val is not None and float(_val) > 0:
                        _val_raw, _val_mm = float(_val), round(float(_val) * unit_factor, 4)
                    elif _sym and symbol_values and _sym in symbol_values:
                        _val_raw = float(symbol_values[_sym])
                        _val_mm = round(_val_raw, 4)  # variant values already mm
                    else:
                        issues.append(
                            f"Glyph dimension label '{_lab.get('raw_text')}' is a symbol "
                            "with no bound variant value; select a variant to bind it.")
                        continue
                    _ti, _tj = _lab.get("tip1"), _lab.get("tip2")
                    if not _ti or not _tj:
                        continue
                    _mx, _my = 0.5 * (_ti[0] + _tj[0]), 0.5 * (_ti[1] + _tj[1])
                    _v_idx, _v_near = _nearest_view(_mx, _my, views)
                    linear_dims.append({
                        "value_raw": _val_raw, "value_mm": _val_mm, "symbol": _sym,
                        "unit": unit_used, "axis": _lab.get("axis") or "H",
                        "tip1": tuple(_ti), "tip2": tuple(_tj),
                        "measured_span_pt": round(float(_lab.get("measured_span_pt") or 0), 3),
                        "view_type": _v_near.get("view_type") if _v_near else None,
                        "view_index": _v_idx,
                        "raw_text": _lab.get("raw_text") or "",
                        "bbox": _lab.get("label_bbox_pt") or _lab.get("region_bbox_pt"),
                        "source": "glyph_ocr",
                        "ocr_confidence": _lab.get("confidence"),
                    })
                for _cl in _res.get("clarifications") or []:
                    issues.append(
                        "Glyph dimension label unreadable: " + str(_cl.get("question") or _cl.get("reason")))
        except Exception as exc:
            logger.warning("Phase 11 glyph OCR failed: %s", exc)

    # 3. Per-view scale calibration (Phase 10) & cross-check consistency!
    #    Dims group by view instance (bbox proximity via nearest view); named ortho views
    #    (top/front/side/section) merge by type so fragmented clusters of one projection
    #    still cross-check each other, while detail/unnamed views keep separate scales.
    #    Fallback ONLY when no usable linear dims: match explicit Ø leader callouts to
    #    detected circles with the same ±0.5% gate (purely circular flange sheets!).
    per_view_scale: Dict[str, Dict[str, Any]] = {}
    primary_view_type: Optional[str] = None
    mm_per_pt: Optional[float] = None
    scale_residual_rel: Optional[float] = None
    scale_calibrated = False
    usable_dims = [ld for ld in linear_dims if ld["measured_span_pt"] > 3.0]

    def _group_key(ld: Dict[str, Any]) -> Tuple[str, Optional[int]]:
        vt = ld.get("view_type")
        if vt in ("top", "front", "side", "section"):
            return (vt, None)
        return (vt or "unknown", ld.get("view_index"))

    if usable_dims:
        groups: Dict[Tuple[str, Optional[int]], Dict[str, Any]] = {}
        for ld in usable_dims:
            key = _group_key(ld)
            g = groups.setdefault(key, {"view_type": ld.get("view_type"),
                                        "view_index": ld.get("view_index"), "dims": []})
            g["dims"].append(ld)
            vi = ld.get("view_index")
            g["area"] = max(g.get("area", 0.0),
                            _view_area(views[vi]) if vi is not None and vi < len(views) else 0.0)

        def _group_median(g: Dict[str, Any]) -> float:
            return float(np.median([d["value_mm"] / d["measured_span_pt"] for d in g["dims"]]))

        # One-shot deterministic swap ONLY for parallel-line label swaps, now against the
        # dim's own view median: if a dim disagrees while an unconsumed bare numeric
        # callout near that line matches within ±0.1 mm, swap labels (never invents values!).
        if len(linear_dims) >= 3:
            for g in groups.values():
                if len(g["dims"]) < 3:
                    continue
                view_med = _group_median(g)
                for ld in g["dims"]:
                    meas_mm = ld["measured_span_pt"] * view_med
                    if abs(ld["value_mm"] - meas_mm) <= DIM_CROSSCHECK_TOL_MM:
                        continue
                    ti, tj = ld["tip1"], ld["tip2"]
                    mx, my = 0.5 * (ti[0] + tj[0]), 0.5 * (ti[1] + tj[1])
                    swap_ci, swap_d = None, 1e9
                    for ci, c in enumerate(callouts):
                        if ci in consumed_idxs:
                            continue
                        s_c = c["text"].strip()
                        if not _NUM_RE.match(s_c):
                            continue
                        if abs(_to_float(s_c) * unit_factor - meas_mm) <= DIM_CROSSCHECK_TOL_MM:
                            d_c = math.hypot(c["cx"] - mx, c["cy"] - my)
                            if d_c <= 55.0 and d_c < swap_d:
                                swap_d, swap_ci = d_c, ci
                    if swap_ci is not None:
                        old_text = ld["raw_text"]
                        c_new = callouts[swap_ci]
                        new_raw = _to_float(c_new["text"].strip())
                        for old_ci, oc in enumerate(callouts):
                            if old_ci in consumed_idxs and oc["bbox"] == ld["bbox"] and oc["text"].strip() == old_text:
                                consumed_idxs.discard(old_ci)
                                break
                        consumed_idxs.add(swap_ci)
                        ld["value_raw"] = new_raw
                        ld["value_mm"] = round(new_raw * unit_factor, 4)
                        ld["raw_text"] = c_new["text"].strip()
                        ld["bbox"] = c_new["bbox"]

        # Robust per-view median + outlier rejection. Outliers (n>=3, ratio >0.5% from
        # view median) are flagged and excluded from calibration, never dropped; the
        # view calibrates only if inliers form a strict majority within the ±0.5% gate.
        vt_counts: Dict[str, int] = {}
        for vt_key, _ in groups:
            vt_counts[vt_key] = vt_counts.get(vt_key, 0) + 1
        group_results: List[Dict[str, Any]] = []
        for (vt_key, v_idx), g in groups.items():
            dims = g["dims"]
            ratios = [d["value_mm"] / d["measured_span_pt"] for d in dims]
            med_all = float(np.median(ratios))
            outlier_flags = [
                len(dims) >= 3 and abs(r - med_all) / max(med_all, 1e-9) > SCALE_CONSISTENCY_MAX_REL
                for r in ratios
            ]
            inlier_ratios = [r for r, o in zip(ratios, outlier_flags) if not o]
            scale = float(np.median(inlier_ratios)) if inlier_ratios else med_all
            inlier_resid = (max(abs(r - scale) / max(scale, 1e-9) for r in inlier_ratios)
                            if inlier_ratios else float("inf"))
            full_resid = max(abs(r - med_all) / max(med_all, 1e-9) for r in ratios)
            calibrated = bool(inlier_ratios) and inlier_resid <= SCALE_CONSISTENCY_MAX_REL \
                and (len(dims) < 3 or len(inlier_ratios) * 2 > len(dims))
            report_key = vt_key if vt_counts[vt_key] == 1 else f"{vt_key}#{v_idx}"
            entry = {
                "mm_per_pt": round(scale, 6),
                "residual_rel": round(inlier_resid, 6) if inlier_ratios else round(full_resid, 6),
                "n_dims": len(dims),
                "n_inliers": len(inlier_ratios),
                "n_outliers": int(sum(outlier_flags)),
                "calibrated": calibrated,
                "view_type": g["view_type"],
                "view_index": v_idx,
            }
            per_view_scale[report_key] = entry
            group_results.append({**entry, "_scale": scale, "_area": g.get("area", 0.0),
                                  "_full_resid": full_resid, "_key": report_key})
            for ld, ratio, is_outlier in zip(dims, ratios, outlier_flags):
                ld["scale_outlier"] = bool(is_outlier)
                ld["mm_per_pt"] = round(scale, 6)
                ld["view_scale_key"] = report_key
                meas_mm = ld["measured_span_pt"] * scale
                delta = abs(ld["value_mm"] - meas_mm)
                ld["measured_mm"] = round(meas_mm, 3)
                ld["callout_delta_mm"] = round(delta, 3)
                if is_outlier:
                    dev = abs(ratio - med_all) / max(med_all, 1e-9) * 100.0
                    issues.append(
                        f"Linear dim '{ld['raw_text']}' ({ld['value_mm']:.2f} mm) is a scale outlier in "
                        f"view '{vt_key}': ratio deviates {dev:.2f}% from view median "
                        f"(measured {meas_mm:.2f} mm, Δ={delta:.2f} mm); excluded from scale calibration."
                    )
                elif delta > DIM_CROSSCHECK_TOL_MM:
                    issues.append(
                        f"Linear dim '{ld['raw_text']}' ({ld['value_mm']:.2f} mm) disagrees with measured span "
                        f"({meas_mm:.2f} mm, Δ={delta:.2f} mm > 0.1 mm)."
                    )

        # Top-level scale = largest dim-bearing view (builders' primary); calibrated only
        # if that view calibrated and no multi-dim view is internally contradictory.
        # Differing scales BETWEEN calibrated views (detail enlargements) do not block.
        primary = max(group_results, key=lambda e: (e["_area"], e["n_dims"]))
        mm_per_pt = primary["_scale"]
        primary_view_type = primary["view_type"]
        contradiction = any(e["n_dims"] >= 2 and not e["calibrated"] for e in group_results)
        # Phase 10 tightening: a single dimension cannot calibrate a sheet.
        # Require >=2 inlier dims in the primary view, or a second calibrated
        # view agreeing with the primary scale within the ±0.5% gate.
        _evidence = primary["n_inliers"] >= 2 or any(
            e is not primary and e["calibrated"] and e["n_inliers"] >= 1
            and abs(e["_scale"] - primary["_scale"]) / max(primary["_scale"], 1e-9)
            <= SCALE_CONSISTENCY_MAX_REL
            for e in group_results)
        if not _evidence:
            # Corroboration from a diameter leader matching a drawn circle:
            # an independent label/geometry pair agreeing with the primary
            # scale within ±0.5% is second evidence (e.g. flange sheets with
            # one linear dim plus Ø leaders).
            for lc in leader_callouts:
                if lc.get("kind") != "diameter" or not lc.get("value_mm"):
                    continue
                for v in views:
                    for c in v.get("circles") or []:
                        g = _circle_geom(c)
                        if g and g[2] > 3.0:
                            _r = lc["value_mm"] / (2.0 * g[2])
                            if abs(_r - primary["_scale"]) / max(primary["_scale"], 1e-9) \
                                    <= SCALE_CONSISTENCY_MAX_REL:
                                _evidence = True
                                break
                    if _evidence:
                        break
                if _evidence:
                    break
        scale_calibrated = bool(primary["calibrated"] and not contradiction and _evidence
                                and any(e["calibrated"] for e in group_results))
        scale_residual_rel = round(max(
            e["residual_rel"] if e["calibrated"] else e["_full_resid"] for e in group_results
        ), 6)
        if not scale_calibrated and not issues:
            issues.append(
                f"Dimension-line scale residual {scale_residual_rel * 100.0:.2f}% exceeds ±0.5% tolerance."
            )
    else:
        circ_ratios: List[float] = []
        for lc in leader_callouts:
            if lc["kind"] != "diameter" or lc["value_mm"] <= 1.0:
                continue
            vt = lc.get("view_type")
            tv = next((v for v in views if v.get("view_type") == vt and v.get("circles")), None)
            if not tv:
                tv = next((v for v in views if v.get("circles")), None)
            if not tv:
                continue
            qty = int(lc.get("quantity", 1))
            diams_pt = sorted(
                2.0 * g[2] for g in (_circle_geom(c) for c in tv["circles"]) if g and 2.0 * g[2] > 3.0
            )
            if qty == 1 and diams_pt and lc["value_mm"] >= max(
                    x["value_mm"] for x in leader_callouts if x["kind"] == "diameter") * 0.99:
                circ_ratios.append(lc["value_mm"] / max(diams_pt))
            elif qty >= 2:
                dia_groups: List[List[float]] = []
                for dp in diams_pt:
                    if dia_groups and abs(dp - dia_groups[-1][-1]) <= max(0.8, dp * 0.03):
                        dia_groups[-1].append(dp)
                    else:
                        dia_groups.append([dp])
                eq_g = [grp for grp in dia_groups if len(grp) == qty]
                if len(eq_g) == 1:
                    circ_ratios.append(lc["value_mm"] / float(np.median(eq_g[0])))
        if len(circ_ratios) >= 2:
            mm_per_pt = float(np.median(circ_ratios))
            max_rel = max(abs(r - mm_per_pt) / max(mm_per_pt, 1e-9) for r in circ_ratios)
            scale_residual_rel = round(max_rel, 6)
            scale_calibrated = max_rel <= SCALE_CONSISTENCY_MAX_REL
            if not scale_calibrated and not issues:
                issues.append(
                    f"Dimension-line scale residual {max_rel * 100.0:.2f}% exceeds ±0.5% tolerance."
                )

    for ld in linear_dims:
        ld.setdefault("scale_outlier", False)

    # Extension/witness tracing (additive hints; never gates calibration).
    thin_segs = _norm_thin_segs(sheet.get("thin_segs"))
    for ld in linear_dims:
        _trace_extensions(ld, thin_segs, views)

    if unit_assumed:
        _uctx = sheet.get("unit_context") or {}
        _why = _uctx.get("reason") or "Drawing units not stated in title block"
        issues.append(
            f"Units assumed {unit_used} — confirm? ({_why}; "
            "engineer confirmation required for VERIFIED.)"
        )

    # Match leader Ø callouts against circles in their view, using that view's own
    # calibrated scale when available (detail views may differ from the primary scale).
    if mm_per_pt and scale_calibrated:
        for lc in leader_callouts:
            if lc["kind"] != "diameter":
                continue
            target_v = next((v for v in views if v.get("view_type") == lc.get("view_type")), None)
            if not target_v:
                continue
            view_entries = [e for e in per_view_scale.values()
                            if e["view_type"] == lc.get("view_type") and e["calibrated"]]
            lc_scale = view_entries[0]["mm_per_pt"] if len(view_entries) == 1 else mm_per_pt
            matched_c = [
                c for c in (target_v.get("circles") or [])
                if (g := _circle_geom(c)) is not None
                and abs(2.0 * g[2] * lc_scale - lc["value_mm"]) <= max(0.35, lc["value_mm"] * 0.025)
            ]
            lc["matched_circle_count"] = len(matched_c)
            # A diameter leader matching N identical circles in its view is a
            # pattern callout ("8 holes Ø22.2" with quantity on another line):
            # quantity is the matched count, so FDG binds the pattern instead
            # of reporting ambiguity between identical holes.
            if len(matched_c) > 1 and int(lc.get("quantity") or 1) == 1:
                lc["quantity"] = len(matched_c)

    return {
        "linear_dims": linear_dims,
        "leader_callouts": leader_callouts,
        "mm_per_pt": round(mm_per_pt, 6) if mm_per_pt is not None else None,
        "per_view_scale": per_view_scale,
        "primary_view_type": primary_view_type,
        "scale_residual_rel": scale_residual_rel,
        "scale_calibrated": scale_calibrated,
        "unit_used": unit_used,
        "unit_explicit": units_explicit,
        "unit_assumed": unit_assumed,
        "issues": issues,
        "glyph_labels": glyph_labels,
        "remaining_callouts": [c for ci, c in enumerate(callouts) if ci not in consumed_idxs],
    }
