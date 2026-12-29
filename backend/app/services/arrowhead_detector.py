"""Phase 10: vector arrowhead / terminator detection for catalog sheets.

Phase 9 diagnosis: arrowheads on catalog/manufacturer sheets were missed
because they are commonly filled AND stroked in the same dark colour
(rejected by the old "filled but not stroked" rule), drawn as closed
triangles inside large merged stroke paths, or rendered as tick/slash or
dot terminators.  Conversely, text-glyph outline paths were counted as
arrowheads, inflating counts on dense sheets.

Detection here is purely geometric (no vendor/filename knowledge):
  - filled triangle/dart: 3-5 unique vertices, sharp tip angle, elongated
    aspect, polygon area a plausible fraction of its bbox.  Stroke may be
    absent or dark (same-colour fill+stroke is the catalog norm).
  - stroked closed triangle subpaths inside merged paths (consecutive
    line items whose chain closes into a small elongated triangle).
  - dot terminator: small filled near-circle.
  - tick/slash terminator: short diagonal stroke segment; reported with
    kind="tick" and only promoted by the dimension parser when it sits on
    a dimension line (here we only collect candidates).

Every result: {tip:[x,y], dir:[dx,dy] unit pointing from base to tip,
len_pt, kind: "arrow"|"dot"|"tick", width_pt}.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

Pt = Tuple[float, float]

MAX_ARROW_LEN_PT = 34.0
MIN_ARROW_LEN_PT = 2.2


def _is_dark(col: Any, thresh: float = 0.45) -> bool:
    if not col:
        return False
    try:
        vals = [float(c) for c in col]
    except (TypeError, ValueError):
        return False
    return bool(vals) and (sum(vals) / len(vals)) < thresh


def _uniq(pts: Sequence[Pt], tol: float = 0.3) -> List[Pt]:
    out: List[Pt] = []
    for p in pts:
        if not any(math.hypot(p[0] - u[0], p[1] - u[1]) < tol for u in out):
            out.append(p)
    return out


def _poly_area(pts: Sequence[Pt]) -> float:
    if len(pts) < 3:
        return 0.0
    # Order by angle around centroid for a simple (star-shaped) polygon.
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    ordered = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    a = 0.0
    for i in range(len(ordered)):
        x1, y1 = ordered[i]
        x2, y2 = ordered[(i + 1) % len(ordered)]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


def _angle_at(tip: Pt, a: Pt, b: Pt) -> float:
    v1 = (a[0] - tip[0], a[1] - tip[1])
    v2 = (b[0] - tip[0], b[1] - tip[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cosang = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cosang))


def classify_triangle(pts_in: Sequence[Pt]) -> Optional[Dict[str, Any]]:
    """Return arrowhead dict if pts form an elongated sharp triangle/dart."""
    pts = _uniq(pts_in)
    if not (3 <= len(pts) <= 5):
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bw, bh = max(xs) - min(xs), max(ys) - min(ys)
    if bw < 0.8 or bh < 0.8:
        return None
    if max(bw, bh) > MAX_ARROW_LEN_PT:
        return None
    # Tip = vertex with smallest interior angle (sharpest), using its two
    # nearest neighbours as the base corners.
    best = None
    for i, p in enumerate(pts):
        others = sorted((q for j, q in enumerate(pts) if j != i),
                        key=lambda q: math.hypot(q[0] - p[0], q[1] - p[1]))
        if len(others) < 2:
            continue
        ang = _angle_at(p, others[0], others[1])
        if best is None or ang < best[0]:
            best = (ang, p, others)
    if best is None:
        return None
    ang, tip, others = best
    if ang > 62.0:
        return None
    bcx = sum(q[0] for q in others) / len(others)
    bcy = sum(q[1] for q in others) / len(others)
    vx, vy = tip[0] - bcx, tip[1] - bcy
    length = math.hypot(vx, vy)
    if length < MIN_ARROW_LEN_PT or length > MAX_ARROW_LEN_PT:
        return None
    # Base width: max pairwise distance among non-tip vertices.
    width = 0.0
    for i in range(len(others)):
        for j in range(i + 1, len(others)):
            width = max(width, math.hypot(others[i][0] - others[j][0],
                                          others[i][1] - others[j][1]))
    if width < 0.7:
        return None
    aspect = length / width
    if not (1.35 <= aspect <= 5.5):
        return None
    area = _poly_area(pts)
    bbox_area = bw * bh
    if bbox_area <= 0 or not (0.18 <= area / bbox_area <= 0.85):
        return None
    return {
        "tip": [round(tip[0], 3), round(tip[1], 3)],
        "dir": [round(vx / length, 4), round(vy / length, 4)],
        "len_pt": round(length, 2),
        "width_pt": round(width, 2),
        "kind": "arrow",
    }


def _item_vertices(items: Sequence[Any]) -> List[Pt]:
    pts: List[Pt] = []
    for it in items:
        op = it[0]
        if op == "l":
            pts.append((float(it[1].x), float(it[1].y)))
            pts.append((float(it[2].x), float(it[2].y)))
        elif op == "c":
            pts.append((float(it[1].x), float(it[1].y)))
            pts.append((float(it[4].x), float(it[4].y)))
        elif op == "qu":
            q = it[1]
            pts.extend([(float(p.x), float(p.y)) for p in (q.ul, q.ur, q.lr, q.ll)])
        elif op == "re":
            r = it[1]
            pts.extend([(float(r.x0), float(r.y0)), (float(r.x1), float(r.y0)),
                        (float(r.x1), float(r.y1)), (float(r.x0), float(r.y1))])
    return pts


def detect_arrowheads(drawings: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Detect arrowheads/terminators from PyMuPDF page.get_drawings() output."""
    out: List[Dict[str, Any]] = []
    for dr in drawings:
        items = dr.get("items") or []
        if not items:
            continue
        fill = dr.get("fill")
        stroke = dr.get("color")
        rect = dr.get("rect")
        rw = float(rect.width) if rect is not None else 0.0
        rh = float(rect.height) if rect is not None else 0.0

        # 1) Small filled path: arrow triangle/dart or dot terminator.
        #    Fill+stroke in same dark colour is accepted (catalog norm);
        #    shape classification rejects glyph outlines.
        if _is_dark(fill) and max(rw, rh) <= MAX_ARROW_LEN_PT and len(items) <= 8:
            pts = _item_vertices(items)
            arrow = classify_triangle(pts)
            if arrow is not None:
                out.append(arrow)
                continue
            # Dot terminator: small filled near-square blob of curves.
            if (1.2 <= rw <= 7.0 and 1.2 <= rh <= 7.0
                    and abs(rw - rh) <= max(1.0, 0.35 * max(rw, rh))
                    and any(it[0] == "c" for it in items)):
                cx = float(rect.x0) + rw / 2.0
                cy = float(rect.y0) + rh / 2.0
                out.append({"tip": [round(cx, 3), round(cy, 3)],
                            "dir": [0.0, 0.0], "len_pt": round(max(rw, rh), 2),
                            "width_pt": round(min(rw, rh), 2), "kind": "dot"})
                continue

        # 2) Closed triangle subpaths inside merged stroke paths: scan
        #    consecutive line items for a 3-segment chain that closes.
        if _is_dark(stroke) and len(items) >= 3:
            lines = [(it[1], it[2]) for it in items if it[0] == "l"]
            # Only scan when path is merged/large or unfilled; small filled
            # paths were handled above.
            if len(items) > 8 or not _is_dark(fill):
                for i in range(len(lines) - 2):
                    tri = lines[i:i + 3]
                    pts = [(float(a.x), float(a.y)) for a, _ in tri] + \
                          [(float(tri[-1][1].x), float(tri[-1][1].y))]
                    # Chain must be contiguous and close back to start.
                    contiguous = all(
                        math.hypot(float(tri[k][1].x) - float(tri[k + 1][0].x),
                                   float(tri[k][1].y) - float(tri[k + 1][0].y)) < 0.6
                        for k in range(2))
                    closed = math.hypot(pts[0][0] - pts[-1][0],
                                        pts[0][1] - pts[-1][1]) < 0.6
                    if not (contiguous and closed):
                        continue
                    arrow = classify_triangle(pts)
                    if arrow is not None:
                        arrow["kind"] = "arrow"
                        out.append(arrow)
    # Deduplicate same tip+direction (fill+stroke double-drawn, overlaps).
    dedup: List[Dict[str, Any]] = []
    for a in out:
        dup = False
        for b in dedup:
            # Same tip but opposite direction = two arrowheads sharing an
            # extension line (adjacent dimensions); both are real.
            _dot = (a.get("dir") or (0, 0))[0] * (b.get("dir") or (0, 0))[0] + \
                   (a.get("dir") or (0, 0))[1] * (b.get("dir") or (0, 0))[1]
            if (math.hypot(a["tip"][0] - b["tip"][0], a["tip"][1] - b["tip"][1]) < 1.2
                    and a.get("kind") == b.get("kind") and _dot > 0.7):
                dup = True
                break
        if not dup:
            dedup.append(a)
    return dedup


def detect_tick_terminators(thin_segs: Sequence[Tuple[float, float, float, float]],
                            ) -> List[Dict[str, Any]]:
    """Short diagonal strokes that may be architectural tick terminators.

    Returned as candidates (kind='tick'); the dimension parser only uses
    them when two ticks sit on a common dimension line with numeric text.
    """
    out: List[Dict[str, Any]] = []
    for x1, y1, x2, y2 in thin_segs:
        dx, dy = x2 - x1, y2 - y1
        ln = math.hypot(dx, dy)
        if not (3.0 <= ln <= 16.0):
            continue
        # Tick is diagonal (~45°) — neither H nor V geometry/annotation.
        if abs(dx) < 0.35 * ln or abs(dy) < 0.35 * ln:
            continue
        out.append({
            "tip": [round(0.5 * (x1 + x2), 3), round(0.5 * (y1 + y2), 3)],
            "dir": [round(dx / ln, 4), round(dy / ln, 4)],
            "len_pt": round(ln, 2),
            "width_pt": 0.0,
            "kind": "tick",
        })
    return out


def classify_arrow_pair(a: Dict[str, Any], b: Dict[str, Any],
                        min_span_pt: float = 5.0,
                        max_span_pt: float = 120.0,
                        max_perp_pt: float = 2.5) -> Optional[Dict[str, Any]]:
    """Classify two arrowheads as a dimension span, or reject (None).

    Generic drafting geometry, mirroring the main dimension parser:
    - both arrow directions must align with the tip-to-tip axis
      (near-exact for diagonal spans; checking only one side pairs a
      leader arrow with any opposing arrow whose tip happens to lie
      along the leader shaft);
    - outward pairs (arrows inside the span, pointing at the extension
      lines) are dimension spans at any accepted length;
    - inward pairs (arrows outside the extension lines, pointing in)
      are only plausible when the span is too small to hold internal
      arrows plus a label.  A long inward pair is two leader arrows
      pointing at features on opposite sides of a view (e.g. diameter /
      pitch-circle leaders whose shafts are collinear through the
      centre) -- pairing them invents a dimension that is not on the
      sheet.  H/V inward spans are capped like the main parser (65 pt;
      longer needs extension-line evidence this classifier does not
      have); diagonal inward spans are capped tighter, since diagonal
      dimensions are drawn with internal arrows except for very small
      spans.
    """
    da, db = a.get("dir") or (0, 0), b.get("dir") or (0, 0)
    if not (da[0] or da[1]) or not (db[0] or db[1]):
        return None
    if da[0] * db[0] + da[1] * db[1] > -0.85:
        return None  # not opposing
    tx, ty = b["tip"][0] - a["tip"][0], b["tip"][1] - a["tip"][1]
    span = math.hypot(tx, ty)
    if span < min_span_pt or span > max_span_pt:
        return None
    ux, uy = tx / span, ty / span
    align_a = ux * da[0] + uy * da[1]
    align_b = ux * db[0] + uy * db[1]
    # H/V only within ~7 degrees of an axis; a 15-20 degree span is a
    # diagonal dimension/leader, not a horizontal one.
    axis = "H" if abs(uy) <= 0.12 else ("V" if abs(ux) <= 0.12 else "D")
    min_align = 0.97 if axis == "D" else 0.90
    if abs(align_a) < min_align or abs(align_b) < min_align:
        return None
    if abs(-da[1] * tx + da[0] * ty) > max_perp_pt:
        return None  # tips not collinear with the arrow shafts
    if align_a < 0 and align_b > 0:
        kind = "outward_dimension"
    elif align_a > 0 and align_b < 0:
        mean_len = 0.5 * (float(a.get("len_pt") or 0.0)
                          + float(b.get("len_pt") or 0.0))
        if axis == "D":
            cap = max(36.0, 5.0 * mean_len)
        else:
            cap = max(65.0, 6.0 * mean_len)
        if span > cap:
            return None  # leader-arrow pair, not a dimension span
        kind = "inward_dimension"
    else:
        return None
    return {"kind": kind, "axis": axis, "measured_span_pt": round(span, 3),
            "align_a": round(align_a, 4), "align_b": round(align_b, 4)}
