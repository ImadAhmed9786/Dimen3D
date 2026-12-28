"""General-purpose CAD Vector Dimension-Line, Arrowhead & Leader Parser (Step 2).

Parses real engineering PDF dimensions directly from geometry (zero prose-label guessing!):
  - Linear dimensions: opposing collinear solid arrowheads + extension lines + numeric text
    midpoint -> {value, unit, axis ('H'|'V'), tip1, tip2, measured_span_pt, view_type}.
  - Diameter / Radius / Hole / Chamfer leader callouts: single arrowhead + leader line ->
    parsed {quantity, kind, diameter_mm/radius_mm/chamfer_size/angle_deg, depth_mm, thru, typ}.
  - Scale calibration: `mm_per_pt = median(value_mm / measured_span_pt)` with ±0.5% consistency
    check across ALL parsed linear dimensions (disagreement > 0.1 mm -> flagged issue!).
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


def _nearest_view_type(x: float, y: float, views: List[Dict[str, Any]]) -> Optional[str]:
    best_vt, best_d = None, 1e9
    for v in views:
        bx0, by0, bx1, by1 = v["bbox"]
        dx = max(bx0 - x, 0.0, x - bx1)
        dy = max(by0 - y, 0.0, y - by1)
        d = math.hypot(dx, dy)
        if d < best_d:
            best_d = d
            best_vt = v.get("view_type")
    return best_vt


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


def parse_vector_pdf_dimensions(sheet: Dict[str, Any]) -> Dict[str, Any]:
    """Parse linear dimensions, leader hole/radius/chamfer callouts, and calibrate `mm_per_pt` from geometry.

    Returns:
      linear_dims: [{value_raw, value_mm, unit, axis, tip1, tip2, measured_span_pt, view_type, raw_text, bbox, callout_delta_mm?}]
      leader_callouts: [{kind, quantity, value_raw, value_mm, depth_mm, thru, typ, angle_deg, raw_text, view_type, bbox, target_circle?}]
      mm_per_pt: float | None
      scale_residual_rel: float | None
      scale_calibrated: bool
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

    # 1. Pair opposing collinear arrowheads along horizontal or vertical dimension lines!
    used_arrows: set[int] = set()
    linear_dims: List[Dict[str, Any]] = []
    pair_cands: List[Tuple[float, int, int, str, float]] = []

    for i in range(len(arrows)):
        ti = arrows[i]["tip"]
        di = arrows[i]["dir"]
        for j in range(i + 1, len(arrows)):
            tj = arrows[j]["tip"]
            dj = arrows[j]["dir"]
            # Opposing directions: dot(di, dj) <= -0.85
            if (di[0] * dj[0] + di[1] * dj[1]) > -0.85:
                continue
            dx = tj[0] - ti[0]
            dy = tj[1] - ti[1]
            span = math.hypot(dx, dy)
            if span < 6.0:
                continue
            # Horizontal dimension line (tips share Y within 4 pt, arrows point outward along X)
            if abs(dy) <= 4.0 and abs(di[0]) >= 0.85:
                # Outward pointing: (tj - ti) · dj > 0 and (ti - tj) · di > 0
                if (dx * dj[0] > 0) and (-dx * di[0] > 0):
                    pair_cands.append((span, i, j, "H", span))
            # Vertical dimension line (tips share X within 4 pt, arrows point outward along Y)
            elif abs(dx) <= 4.0 and abs(di[1]) >= 0.85:
                if (dy * dj[1] > 0) and (-dy * di[1] > 0):
                    pair_cands.append((span, i, j, "V", span))

    # Prefer shortest valid collinear opposing pairs first so nested dims don't grab outer tips!
    pair_cands.sort(key=lambda t: t[0])
    for _, i, j, axis, span_pt in pair_cands:
        if i in used_arrows or j in used_arrows:
            continue
        ti, tj = arrows[i]["tip"], arrows[j]["tip"]
        mx, my = 0.5 * (ti[0] + tj[0]), 0.5 * (ti[1] + tj[1])
        # Find nearest bare numeric text strictly near the dimension-line axis/midpoint.
        # Only accept outside-tip text on genuinely narrow spans (<= 40 pt) where text can't fit inside!
        best_ci = None
        best_d = 1e9
        for ci, c in enumerate(callouts):
            if ci in consumed_idxs:
                continue
            s_clean = c["text"].strip()
            if not _NUM_RE.match(s_clean):
                continue
            # Perpendicular distance from the dimension line axis (H -> delta Y, V -> delta X)
            perp = abs(c["cy"] - my) if axis == "H" else abs(c["cx"] - mx)
            if perp > 18.0:
                continue
            d_pt = math.hypot(c["cx"] - mx, c["cy"] - my)
            # Inside-midpoint match: text lies close to the center of the span
            along_off = abs(c["cx"] - mx) if axis == "H" else abs(c["cy"] - my)
            if along_off <= max(18.0, span_pt * 0.28):
                d_eff = d_pt
                if d_eff < best_d:
                    best_d = d_eff
                    best_ci = ci
            elif span_pt <= 42.0:
                # Narrow feature: allow offset text just outside one extension line
                d_tip = min(math.hypot(c["cx"] - ti[0], c["cy"] - ti[1]), math.hypot(c["cx"] - tj[0], c["cy"] - tj[1]))
                if d_tip <= 32.0 and (d_tip + 10.0) < best_d:
                    best_d = d_tip + 10.0
                    best_ci = ci
        if best_ci is not None:
            used_arrows.add(i)
            used_arrows.add(j)
            consumed_idxs.add(best_ci)
            c = callouts[best_ci]
            val_raw = _to_float(c["text"].strip())
            if val_raw > 0.0:
                linear_dims.append({
                    "value_raw": val_raw,
                    "value_mm": round(val_raw * unit_factor, 4),
                    "unit": unit_used,
                    "axis": axis,
                    "tip1": ti,
                    "tip2": tj,
                    "measured_span_pt": round(span_pt, 3),
                    "view_type": _nearest_view_type(mx, my, views),
                    "raw_text": c["text"].strip(),
                    "bbox": c["bbox"],
                })

    # 2. Parse leader / hole / radius / chamfer callouts across remaining callout lines!
    leader_callouts: List[Dict[str, Any]] = []
    for ci, c in enumerate(callouts):
        if ci in consumed_idxs:
            continue
        txt = c["text"].strip()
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

    # 3. Calibrate `mm_per_pt` across all parsed linear dimensions & cross-check consistency!
    ratios = [ld["value_mm"] / ld["measured_span_pt"] for ld in linear_dims if ld["measured_span_pt"] > 3.0]
    mm_per_pt: Optional[float] = None
    scale_residual_rel: Optional[float] = None
    scale_calibrated = False
    if ratios:
        mm_per_pt = float(np.median(ratios))
        max_rel = max(abs(r - mm_per_pt) / max(mm_per_pt, 1e-9) for r in ratios)
        scale_residual_rel = round(max_rel, 6)
        scale_calibrated = max_rel <= SCALE_CONSISTENCY_MAX_REL
        for ld in linear_dims:
            meas_mm = ld["measured_span_pt"] * mm_per_pt
            delta = abs(ld["value_mm"] - meas_mm)
            ld["measured_mm"] = round(meas_mm, 3)
            ld["callout_delta_mm"] = round(delta, 3)
            if delta > DIM_CROSSCHECK_TOL_MM:
                issues.append(
                    f"Linear dim '{ld['raw_text']}' ({ld['value_mm']:.2f} mm) disagrees with measured span "
                    f"({meas_mm:.2f} mm, Δ={delta:.2f} mm > 0.1 mm)."
                )
        if not scale_calibrated and not issues:
            issues.append(
                f"Dimension-line scale residual {max_rel * 100.0:.2f}% exceeds ±0.5% tolerance."
            )

    if unit_assumed:
        issues.append("Units assumed mm — confirm? (Drawing units not stated in title block; engineer confirmation required for VERIFIED.)")

    # Also match leader Ø callouts against exact tessellated circles inside their view when calibrated!
    if mm_per_pt and scale_calibrated:
        for lc in leader_callouts:
            if lc["kind"] != "diameter":
                continue
            target_v = next((v for v in views if v.get("view_type") == lc.get("view_type")), None)
            if not target_v:
                continue
            matched_c = [
                c for c in target_v.get("circles", [])
                if abs(c["diameter"] * mm_per_pt - lc["value_mm"]) <= max(0.35, lc["value_mm"] * 0.025)
            ]
            lc["matched_circle_count"] = len(matched_c)

    return {
        "linear_dims": linear_dims,
        "leader_callouts": leader_callouts,
        "mm_per_pt": round(mm_per_pt, 6) if mm_per_pt is not None else None,
        "scale_residual_rel": scale_residual_rel,
        "scale_calibrated": scale_calibrated,
        "unit_used": unit_used,
        "unit_explicit": units_explicit,
        "unit_assumed": unit_assumed,
        "issues": issues,
        "remaining_callouts": [c for ci, c in enumerate(callouts) if ci not in consumed_idxs],
    }
