"""General-purpose Engineering Drawing Sheet Understanding & View Segmentation (Step 1).

Zero vendor/filename hacks. Works on ANY CAD-exported vector PDF by using universal
engineering drawing conventions:
  - Excludes outer sheet border/frame, margin zone letters/numbers, title block,
    revision table, BOM/parts list, general-notes block, and isometric/exploded views.
  - Detects multi-part assembly drawings (BOM / PARTS LIST / EXPLODED / SUB-ASSY).
  - Detects explicit drawing units from title block / notes (`mm` vs `in`; never guesses silently).
  - Separates thick visible part geometry strokes from thin annotation/extension/leader strokes.
  - Clusters thick visible strokes into distinct orthographic views and classifies them using
    explicit view labels (`TOP VIEW`, `FRONT VIEW`, `LEFT/RIGHT/SIDE VIEW`, `SECTION`) and
    projection alignment / relative position.
  - Extracts tessellated circles (`'l'` segment chains) inside each segmented view.
"""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_ASSEMBLY_RE = re.compile(r"\b(parts\s+list|bill\s+of\s+materials|sub[- ]?assy|sub[- ]?assembly|exploded|assembly)\b", re.IGNORECASE)
_NOTES_HDR_RE = re.compile(r"^\s*(general\s+)?notes\s*:?\s*$", re.IGNORECASE)
_REV_HDR_RE = re.compile(r"^\s*revisions?\s*$", re.IGNORECASE)
_TITLE_KW_RE = re.compile(
    r"\b(dwg\.?\s*no\.?|drawn\s+by|checked|engr|approved|sheet\s+\d+\s+of\s+\d+|"
    r"unless\s+otherwise\s+specified|do\s+not\s+scale|material\s*:|surface\s+finish|"
    r"tolerances\s*:|part\s+name\s*:|drawing\s+no\.?|rev\s+description|scale\s+\d+\s*:\s*\d+|"
    r"print\s+at\s+\d+\s*%)\b",
    re.IGNORECASE,
)
_VIEW_LABEL_RE = re.compile(
    r"\b(top|front|left|right|side|rear|back|bottom|isometric|iso|section(?:\s+[a-z]\s*-\s*[a-z])?|detail(?:\s+[a-z])?)\s*(?:view)?\b",
    re.IGNORECASE,
)
_UNITS_MM_RE = re.compile(r"\b(dimensions?\s+(?:are\s+)?in\s+(?:mm|millimet(?:er|re)s?)|units?\s*:?\s*(?:mm|millimet(?:er|re)s?)|all\s+dim(?:ension)?s?\s+mm)\b", re.IGNORECASE)
_UNITS_IN_RE = re.compile(r"\b(dimensions?\s+(?:are\s+)?in\s+inch(?:es)?|units?\s*:?\s*inch(?:es)?|all\s+dim(?:ension)?s?\s+inch(?:es)?)\b", re.IGNORECASE)
_ZONE_TOKEN_RE = re.compile(r"^[A-H1-8]$")


def _detect_units(full_text: str) -> Tuple[Optional[str], bool]:
    """Return (unit_or_None, explicitly_stated). Never fabricates inches/mm silently."""
    if _UNITS_IN_RE.search(full_text):
        return "in", True
    if _UNITS_MM_RE.search(full_text):
        return "mm", True
    return None, False


def _is_dark_color(col: Any) -> bool:
    if not col:
        return False
    return sum(float(c) for c in col) / max(len(col), 1) < 0.35


def _detect_excluded_boxes(
    blocks: List[Tuple[float, float, float, float, str]],
    page_w: float,
    page_h: float,
    rects: List[Tuple[float, float, float, float]],
    words: Optional[List[Tuple[float, float, float, float, str]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Identify non-geometry zones (title block, revisions, BOM, general notes, isometric labels).

    Returns (excluded_boxes, view_label_anchors).
    """
    excluded: List[Dict[str, Any]] = []
    view_labels: List[Dict[str, Any]] = []

    def _classify_vl(lbl_raw: str) -> str:
        lu = lbl_raw.upper()
        if "TOP" in lu:
            return "top"
        if "FRONT" in lu:
            return "front"
        if "LEFT" in lu or "RIGHT" in lu or "SIDE" in lu:
            return "side"
        if "ISO" in lu:
            return "isometric"
        if "SECTION" in lu:
            return "section"
        return "detail"

    # Extract view labels from word-level boxes first so two labels on the same horizontal line
    # (e.g. "Top view        Isometric view") NEVER merge into one block!
    if words:
        # Group nearby words on the same line within 22 pt X gap
        ws_sorted = sorted(words, key=lambda w: (round(w[1] / 6.0), w[0]))
        used_w = [False] * len(ws_sorted)
        for wi, (wx0, wy0, wx1, wy1, wtxt) in enumerate(ws_sorted):
            if used_w[wi]:
                continue
            phrase_w = [(wx0, wy0, wx1, wy1, wtxt)]
            used_w[wi] = True
            cur_x1 = wx1
            cy_ref = 0.5 * (wy0 + wy1)
            for wj in range(wi + 1, len(ws_sorted)):
                if used_w[wj]:
                    continue
                nx0, ny0, nx1, ny1, ntxt = ws_sorted[wj]
                if abs(0.5 * (ny0 + ny1) - cy_ref) <= max(6.0, (wy1 - wy0) * 0.65) and -2.0 <= (nx0 - cur_x1) <= 18.0:
                    phrase_w.append((nx0, ny0, nx1, ny1, ntxt))
                    used_w[wj] = True
                    cur_x1 = nx1
                elif nx0 - cur_x1 > 20.0 and abs(0.5 * (ny0 + ny1) - cy_ref) <= 8.0:
                    break
            ptxt = " ".join(p[4] for p in phrase_w)
            m_vl = re.search(
                r"\b(TOP\s+VIEW|FRONT\s+VIEW|LEFT\s+VIEW|RIGHT\s+VIEW|SIDE\s+VIEW|REAR\s+VIEW|BOTTOM\s+VIEW|ISOMETRIC\s+VIEW|ISO\s+VIEW|SECTION\s+VIEW|SECTION\s+[A-Z]-[A-Z]|DETAIL\s+[A-Z])\b",
                ptxt,
                re.IGNORECASE,
            )
            if m_vl:
                lx0 = min(p[0] for p in phrase_w)
                ly0 = min(p[1] for p in phrase_w)
                lx1 = max(p[2] for p in phrase_w)
                ly1 = max(p[3] for p in phrase_w)
                lbl_raw = m_vl.group(1).upper()
                view_labels.append({"view_type": _classify_vl(lbl_raw), "label": lbl_raw, "x": 0.5 * (lx0 + lx1), "y": 0.5 * (ly0 + ly1), "bbox": [lx0, ly0, lx1, ly1]})

    for x0, y0, x1, y1, raw_t in blocks:
        txt = " ".join(raw_t.split())
        if not txt:
            continue
        # Outer margin zone letters/numbers
        if _ZONE_TOKEN_RE.match(txt) and (
            x0 < page_w * 0.045 or x1 > page_w * 0.955 or y0 < page_h * 0.045 or y1 > page_h * 0.955
        ):
            continue
        # Explicit view labels (fallback when word list was unavailable)
        if not words:
            for m_vl in re.finditer(
                r"\b(TOP\s+VIEW|FRONT\s+VIEW|LEFT\s+VIEW|RIGHT\s+VIEW|SIDE\s+VIEW|REAR\s+VIEW|BOTTOM\s+VIEW|ISOMETRIC\s+VIEW|ISO\s+VIEW|SECTION\s+VIEW|SECTION\s+[A-Z]-[A-Z]|DETAIL\s+[A-Z])\b",
                txt,
                re.IGNORECASE,
            ):
                lbl_raw = m_vl.group(1).upper()
                tlen = max(len(txt), 1)
                fx0 = x0 + (x1 - x0) * (m_vl.start() / tlen)
                fx1 = x0 + (x1 - x0) * (m_vl.end() / tlen)
                view_labels.append({"view_type": _classify_vl(lbl_raw), "label": lbl_raw, "x": 0.5 * (fx0 + fx1), "y": 0.5 * (y0 + y1), "bbox": [fx0, y0, fx1, y1]})
                continue
        if re.search(
            r"\b(TOP\s+VIEW|FRONT\s+VIEW|LEFT\s+VIEW|RIGHT\s+VIEW|SIDE\s+VIEW|REAR\s+VIEW|BOTTOM\s+VIEW|ISOMETRIC\s+VIEW|ISO\s+VIEW|SECTION\s+VIEW|SECTION\s+[A-Z]-[A-Z]|DETAIL\s+[A-Z])\b",
            txt,
            re.IGNORECASE,
        ):
            continue

        # Header anchors for table/notes exclusion zones
        if _REV_HDR_RE.match(txt) and x0 > page_w * 0.55 and y0 < page_h * 0.25:
            excluded.append({"kind": "revision_table", "bbox": [x0 - 280.0, 0.0, page_w, y1 + 140.0]})
        elif _NOTES_HDR_RE.match(txt) and y0 > page_h * 0.55:
            excluded.append({"kind": "general_notes", "bbox": [max(0.0, x0 - 20.0), max(0.0, y0 - 12.0), min(page_w, x0 + page_w * 0.45), page_h]})
        elif re.search(r"\b(PARTS\s+LIST|ITEM\s+NO\.?|BILL\s+OF\s+MATERIALS)\b", txt, re.IGNORECASE):
            excluded.append({"kind": "bom_table", "bbox": [max(0.0, x0 - 250.0), max(0.0, y0 - 240.0), page_w, page_h]})

    # Bottom-right title block heuristic (only if title-block keywords live inside bottom-right quadrant)
    tb_hits = [
        (x0, y0, x1, y1)
        for x0, y0, x1, y1, t in blocks
        if x0 > page_w * 0.55 and y0 > page_h * 0.72 and _TITLE_KW_RE.search(t)
    ]
    if len(tb_hits) >= 2:
        tx0 = max(page_w * 0.58, min(b[0] for b in tb_hits) - 18.0)
        ty0 = max(page_h * 0.74, min(b[1] for b in tb_hits) - 24.0)
        excluded.append({"kind": "title_block", "bbox": [tx0, ty0, page_w, page_h]})

    # Full-width footer strip (common on clean textbook/exercise sheets)
    foot_hits = [
        (x0, y0, x1, y1)
        for x0, y0, x1, y1, t in blocks
        if y0 > page_h * 0.86 and re.search(r"(©|exercise|scale\s+\d|print\s+at|drawing\s+not\s+to\s+scale|sheet\s+\d)", t, re.IGNORECASE)
    ]
    if foot_hits:
        excluded.append({"kind": "footer_strip", "bbox": [0.0, min(b[1] for b in foot_hits) - 12.0, page_w, page_h]})

    return excluded, view_labels


def _point_in_any(x: float, y: float, boxes: List[Dict[str, Any]]) -> bool:
    for b in boxes:
        bx0, by0, bx1, by1 = b["bbox"]
        if bx0 <= x <= bx1 and by0 <= y <= by1:
            return True
    return False


def _detect_closed_circles_from_segments(segs: List[Tuple[float, float, float, float]]) -> List[Dict[str, float]]:
    """Reconstruct exact circles from tessellated CAD PDF `'l'` segment chains!

    Groups connected line segments into closed loops; accepts loops where all vertices sit
    at constant radius from centroid (spread <= 5% and roundness <= 6%) and vertex count >= 8.
    """
    if len(segs) < 8:
        return []
    # Quantize endpoints to 0.25 pt grid to link contiguous arc/circle segments quickly
    def _key(x: float, y: float) -> Tuple[int, int]:
        return (int(round(x * 4.0)), int(round(y * 4.0)))

    adj: Dict[Tuple[int, int], List[int]] = {}
    for i, (x1, y1, x2, y2) in enumerate(segs):
        k1, k2 = _key(x1, y1), _key(x2, y2)
        if k1 == k2:
            continue
        adj.setdefault(k1, []).append(i)
        adj.setdefault(k2, []).append(i)

    used = [False] * len(segs)
    circles: List[Dict[str, float]] = []
    for start_i in range(len(segs)):
        if used[start_i]:
            continue
        comp_pts: List[Tuple[float, float]] = []
        comp_segs: List[int] = []
        stack = [start_i]
        used[start_i] = True
        while stack:
            si = stack.pop()
            comp_segs.append(si)
            x1, y1, x2, y2 = segs[si]
            comp_pts.append((x1, y1))
            comp_pts.append((x2, y2))
            for k in (_key(x1, y1), _key(x2, y2)):
                for nb in adj.get(k, ()):
                    if not used[nb]:
                        used[nb] = True
                        stack.append(nb)
        if len(comp_segs) < 8:
            continue
        xs = [p[0] for p in comp_pts]
        ys = [p[1] for p in comp_pts]
        bw = max(xs) - min(xs)
        bh = max(ys) - min(ys)
        if bw < 6.0 or bh < 6.0:
            continue
        if abs(bw - bh) > max(1.0, max(bw, bh) * 0.08):
            continue
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        radii = [math.hypot(p[0] - cx, p[1] - cy) for p in comp_pts]
        r_med = float(np.median(radii))
        if r_med < 3.0:
            continue
        r_spread = (max(radii) - min(radii)) / r_med
        if r_spread <= 0.06:
            circles.append({
                "cx": round(cx, 3),
                "cy": round(cy, 3),
                "radius": round(r_med, 3),
                "diameter": round(r_med * 2.0, 3),
                "segment_count": len(comp_segs),
                "source": "vector_chain",
            })

    # Deduplicate overlapping concentric duplicates within 1 pt (same physical circle)
    dedup: List[Dict[str, float]] = []
    for c in circles:
        if not any(math.hypot(c["cx"] - e["cx"], c["cy"] - e["cy"]) < 1.0 and abs(c["radius"] - e["radius"]) < 0.8 for e in dedup):
            dedup.append(c)
    return dedup


def _cluster_segs_into_views(
    thick_segs: List[Tuple[float, float, float, float]],
    gap_pt: float = 28.0,
) -> List[Dict[str, Any]]:
    """Cluster thick visible-geometry segments into separate orthographic view bounding boxes."""
    if not thick_segs:
        return []
    boxes = [
        [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        for x1, y1, x2, y2 in thick_segs
    ]
    n = len(boxes)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # Group connected segments into initial object bboxes first (fast O(n) spatial union)
    def _cell(v: float) -> int:
        return int(math.floor(v / max(gap_pt, 10.0)))

    # First merge by fine proximity buckets (grid-accelerated union-find)
    grid: Dict[Tuple[int, int], List[int]] = {}
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        for gx in range(_cell(x0), _cell(x1) + 1):
            for gy in range(_cell(y0), _cell(y1) + 1):
                grid.setdefault((gx, gy), []).append(i)
    for idxs in grid.values():
        if len(idxs) > 1:
            base = idxs[0]
            for other in idxs[1:]:
                union(base, other)

    # Collapse to cluster boxes
    clusters: Dict[int, Dict[str, Any]] = {}
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        r = find(i)
        c = clusters.get(r)
        if c is None:
            clusters[r] = {"bbox": [x0, y0, x1, y1], "segs": [thick_segs[i]]}
        else:
            b = c["bbox"]
            b[0] = min(b[0], x0)
            b[1] = min(b[1], y0)
            b[2] = max(b[2], x1)
            b[3] = max(b[3], y1)
            c["segs"].append(thick_segs[i])

    # Second pass: merge overlapping or tightly nested cluster bboxes (e.g. inner holes inside outer plate!)
    cl_list = [c for c in clusters.values() if (c["bbox"][2] - c["bbox"][0]) >= 3.0 or (c["bbox"][3] - c["bbox"][1]) >= 3.0]
    changed = True
    while changed:
        changed = False
        for i in range(len(cl_list)):
            for j in range(i + 1, len(cl_list)):
                a, b = cl_list[i]["bbox"], cl_list[j]["bbox"]
                if not (a[2] + gap_pt * 0.45 < b[0] or b[2] + gap_pt * 0.45 < a[0] or a[3] + gap_pt * 0.45 < b[1] or b[3] + gap_pt * 0.45 < a[1]):
                    a[0], a[1] = min(a[0], b[0]), min(a[1], b[1])
                    a[2], a[3] = max(a[2], b[2]), max(a[3], b[3])
                    cl_list[i]["segs"].extend(cl_list[j]["segs"])
                    cl_list.pop(j)
                    changed = True
                    break
            if changed:
                break

    out: List[Dict[str, Any]] = []
    for c in cl_list:
        x0, y0, x1, y1 = c["bbox"]
        w_v, h_v = x1 - x0, y1 - y0
        if w_v >= 12.0 and h_v >= 6.0 and len(c["segs"]) >= 3:
            out.append({
                "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                "w": round(w_v, 2),
                "h": round(h_v, 2),
                "cx": round(0.5 * (x0 + x1), 2),
                "cy": round(0.5 * (y0 + y1), 2),
                "segs": c["segs"],
                "circles": _detect_closed_circles_from_segments(c["segs"]),
            })
    out.sort(key=lambda v: v["w"] * v["h"], reverse=True)
    return out


def segment_pdf_sheet(pdf_path: Path, page_index: int = 0) -> Dict[str, Any]:
    """Full Step 1 sheet understanding on a vector PDF (returns views, thick/thin strokes, arrowheads, units, assembly flag)."""
    import fitz

    doc = fitz.open(str(pdf_path))
    page = doc[max(0, min(int(page_index), len(doc) - 1))]
    pw, ph = float(page.rect.width), float(page.rect.height)
    blocks = [(float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4])) for b in page.get_text("blocks")]
    words = [(float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4])) for w in page.get_text("words")]
    full_text = "\n".join(b[4] for b in blocks)

    units, units_explicit = _detect_units(full_text)
    is_assembly = bool(_ASSEMBLY_RE.search(full_text)) and (
        bool(re.search(r"\b(parts\s+list|item\s+no\.?|exploded)\b", full_text, re.IGNORECASE))
    )

    drawings = page.get_drawings() or []
    rects: List[Tuple[float, float, float, float]] = []
    all_line_items: List[Tuple[float, float, float, float, float]] = []  # (x1,y1,x2,y2, width)
    arrowheads: List[Dict[str, Any]] = []

    for dr in drawings:
        sw = float(dr.get("width") or 0.0)
        fill = dr.get("fill")
        stroke = dr.get("color")
        items = dr.get("items") or []
        drect = dr.get("rect")

        # Detect filled black arrowhead polygons (small 3–4 vertex filled triangles/darts with no stroke or thin stroke)
        if _is_dark_color(fill) and drect is not None:
            rw = float(drect.width)
            rh = float(drect.height)
            area = rw * rh
            if 1.5 <= area <= 400.0 and max(rw, rh) <= 28.0 and 2 <= len(items) <= 6 and not _is_dark_color(stroke):
                pts: List[Tuple[float, float]] = []
                for it in items:
                    if it[0] == "l":
                        pts.append((float(it[1].x), float(it[1].y)))
                        pts.append((float(it[2].x), float(it[2].y)))
                    elif it[0] == "qu":
                        q = it[1]
                        pts.extend([(float(p.x), float(p.y)) for p in (q.ul, q.ur, q.lr, q.ll)])
                if len(pts) >= 3:
                    # Deduplicate vertices
                    uniq: List[Tuple[float, float]] = []
                    for p in pts:
                        if not any(math.hypot(p[0] - u[0], p[1] - u[1]) < 0.25 for u in uniq):
                            uniq.append(p)
                    if len(uniq) >= 3:
                        # Sharpest tip vertex = furthest from centroid of the other vertices
                        best_tip = max(
                            uniq,
                            key=lambda p: math.hypot(
                                p[0] - sum(u[0] for u in uniq if u != p) / (len(uniq) - 1),
                                p[1] - sum(u[1] for u in uniq if u != p) / (len(uniq) - 1),
                            ),
                        )
                        bcx = sum(u[0] for u in uniq if u != best_tip) / max(len(uniq) - 1, 1)
                        bcy = sum(u[1] for u in uniq if u != best_tip) / max(len(uniq) - 1, 1)
                        vx, vy = best_tip[0] - bcx, best_tip[1] - bcy
                        vn = math.hypot(vx, vy)
                        if vn >= 1.5:
                            arrowheads.append({
                                "tip": [round(best_tip[0], 3), round(best_tip[1], 3)],
                                "dir": [round(vx / vn, 4), round(vy / vn, 4)],
                                "len_pt": round(vn, 2),
                            })
                continue

        # Collect stroked lines & rects (skip pure white background fills)
        if not _is_dark_color(stroke):
            continue
        for it in items:
            if it[0] == "re":
                r = it[1]
                rx0, ry0, rx1, ry1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
                rects.append((rx0, ry0, rx1, ry1))
                # Expand stroked CAD rectangles into their 4 boundary segments (full-sheet borders are filtered below).
                all_line_items.append((rx0, ry0, rx1, ry0, sw))
                all_line_items.append((rx1, ry0, rx1, ry1, sw))
                all_line_items.append((rx1, ry1, rx0, ry1, sw))
                all_line_items.append((rx0, ry1, rx0, ry0, sw))
            elif it[0] == "qu":
                q = it[1]
                qpts = [(float(p.x), float(p.y)) for p in (q.ul, q.ur, q.lr, q.ll)]
                for qa, qb in zip(qpts, qpts[1:] + qpts[:1]):
                    all_line_items.append((qa[0], qa[1], qb[0], qb[1], sw))
            elif it[0] == "l":
                all_line_items.append((float(it[1].x), float(it[1].y), float(it[2].x), float(it[2].y), sw))

    doc.close()

    excluded_boxes, view_labels = _detect_excluded_boxes(blocks, pw, ph, rects, words=words)

    # Filter out sheet border frame lines (within 4% of page margin & spanning > 40% of page)
    def _is_border_line(x1: float, y1: float, x2: float, y2: float) -> bool:
        ln = math.hypot(x2 - x1, y2 - y1)
        if ln > max(pw, ph) * 0.45:
            if abs(y1 - y2) < 1.5 and (y1 < ph * 0.06 or y1 > ph * 0.94):
                return True
            if abs(x1 - x2) < 1.5 and (x1 < pw * 0.06 or x1 > pw * 0.94):
                return True
        # Short margin tick marks (zone dividers)
        if ln < 24.0 and (max(x1, x2) < pw * 0.04 or min(x1, x2) > pw * 0.96 or max(y1, y2) < ph * 0.04 or min(y1, y2) > ph * 0.96):
            return True
        return False

    work_lines = [
        ln for ln in all_line_items
        if not _is_border_line(ln[0], ln[1], ln[2], ln[3])
        and not _point_in_any(0.5 * (ln[0] + ln[2]), 0.5 * (ln[1] + ln[3]), excluded_boxes)
    ]

    # Automatic thick vs thin stroke-width threshold (CAD exports use ~1.3–2.0 pt for visible edges, ~0.7–1.08 pt for dims!)
    sw_vals = sorted(set(round(ln[4], 2) for ln in work_lines if ln[4] > 0.05))
    if len(sw_vals) >= 2:
        # Split strictly above the lower median width (robust across 0.71/1.42 and 0.86/1.08/1.30/1.58 sets!)
        thick_thresh = max(sw_vals[0] * 1.25, float(np.percentile([ln[4] for ln in work_lines if ln[4] > 0.05], 55)))
        # Ensure we actually keep meaningful thick lines
        thick_try = [ln for ln in work_lines if ln[4] >= thick_thresh - 0.01]
        if len(thick_try) < max(8, len(work_lines) // 20):
            thick_thresh = float(np.percentile([ln[4] for ln in work_lines if ln[4] > 0.05], 35))
    elif len(sw_vals) == 1:
        thick_thresh = sw_vals[0]
    else:
        thick_thresh = 0.0

    thick_segs = [(ln[0], ln[1], ln[2], ln[3]) for ln in work_lines if ln[4] >= thick_thresh - 0.01]
    thin_segs = [(ln[0], ln[1], ln[2], ln[3]) for ln in work_lines if ln[4] < thick_thresh - 0.01]

    # Filter arrowheads inside excluded zones
    work_arrows = [a for a in arrowheads if not _point_in_any(a["tip"][0], a["tip"][1], excluded_boxes)]

    # Cluster thick geometry strokes into orthographic views (drop stray tiny table/border leftovers)
    raw_views = _cluster_segs_into_views(thick_segs, gap_pt=max(16.0, min(pw, ph) * 0.022))

    # Classify each view using nearest explicit view label (handles BOTH labels BELOW and labels ABOVE views!)
    # Removing the old blind 0.48×0.44 page rectangle prevents slicing adjacent orthographic views;
    # instead, explicit `ISOMETRIC VIEW` labels exclude ONLY their own tight clustered view bbox!
    used_lbls = set()
    used_types = set()
    views: List[Dict[str, Any]] = []
    # Match smallest/tightest label-to-view pairs globally so a label never steals a neighboring view!
    pairs: List[Tuple[float, int, int]] = []
    for vi, v in enumerate(raw_views):
        for li, vl in enumerate(view_labels):
            dx = abs(vl["x"] - v["cx"])
            dy_below = vl["y"] - v["bbox"][3]
            dy_above = v["bbox"][1] - vl["y"]
            if dx <= max(v["w"] * 0.60, 80.0):
                if -12.0 <= dy_below <= 70.0:
                    pairs.append((dx * 0.4 + abs(dy_below), vi, li))
                elif -12.0 <= dy_above <= 85.0:
                    # Slight tiebreak so labels strictly BELOW a view beat accidental labels above an adjacent view
                    pairs.append((dx * 0.4 + abs(dy_above) + 25.0, vi, li))
    pairs.sort(key=lambda t: t[0])
    assigned_v: Dict[int, Dict[str, Any]] = {}
    for _, vi, li in pairs:
        if vi in assigned_v or li in used_lbls:
            continue
        vl = view_labels[li]
        vt = vl["view_type"]
        if vt in ("top", "front", "side") and vt in used_types:
            continue
        used_lbls.add(li)
        if vt in ("top", "front", "side"):
            used_types.add(vt)
        assigned_v[vi] = vl

    iso_boxes: List[Dict[str, Any]] = []
    for vi, v in enumerate(raw_views):
        vl = assigned_v.get(vi)
        if vl is not None:
            vt = vl["view_type"]
            if vt == "isometric":
                bx0, by0, bx1, by1 = v["bbox"]
                iso_b = {"kind": "isometric_view", "bbox": [max(0.0, bx0 - 6.0), max(0.0, by0 - 6.0), min(pw, bx1 + 6.0), min(ph, by1 + 6.0)]}
                excluded_boxes.append(iso_b)
                iso_boxes.append(iso_b)
                continue
            v["view_type"] = vt
            v["classification_source"] = "explicit_label"
        else:
            v["view_type"] = None
            v["classification_source"] = "projection_alignment"
        views.append(v)

    # Fallback classification for unlabeled views by shared X/Y projection alignment FIRST
    # (so unaligned isometric views never hijack 'front' just by having a large bbox!)
    # Only consider substantive views (>= 25 pt) as alignment peers, and respect already-assigned `used_types`!
    unlabeled = [v for v in views if v["view_type"] is None]
    if unlabeled:
        big_unlabeled = [v for v in unlabeled if max(v["w"], v["h"]) >= 25.0]
        def _align_peers(v: Dict[str, Any]) -> Tuple[int, float]:
            peers = 0
            for o in big_unlabeled:
                if o is v:
                    continue
                same_x = abs(o["w"] - v["w"]) / max(v["w"], o["w"], 1.0) <= 0.06 and abs(o["cx"] - v["cx"]) <= max(v["w"] * 0.12, 20.0)
                same_y = abs(o["h"] - v["h"]) / max(v["h"], o["h"], 1.0) <= 0.06 and abs(o["cy"] - v["cy"]) <= max(v["h"] * 0.12, 20.0)
                if same_x or same_y:
                    peers += 1
            return (peers, v["w"] * v["h"])

        def _ortho_hv_frac(v: Dict[str, Any]) -> float:
            segs = v.get("segs") or []
            if not segs:
                return 0.0
            hv = sum(1 for x1, y1, x2, y2 in segs if abs(x1 - x2) < 0.35 or abs(y1 - y2) < 0.35)
            return hv / float(len(segs))

        if not any(v["view_type"] in ("front", "top") for v in views) and big_unlabeled:
            aligned_candidates = [v for v in big_unlabeled if _align_peers(v)[0] > 0]
            if aligned_candidates:
                # Prefer aligned orthographic views with actual H/V edges over diagonal isometric views!
                primary = max(aligned_candidates, key=lambda v: (_align_peers(v)[0], 1 if _ortho_hv_frac(v) >= 0.25 else 0, len(v["circles"]), v["w"] * v["h"]))
            else:
                primary = max(big_unlabeled, key=lambda v: (1 if _ortho_hv_frac(v) >= 0.25 else 0, v["w"] * v["h"]))
            primary_vt = "top" if primary["circles"] and "top" not in used_types else ("front" if "front" not in used_types else "detail")
            primary["view_type"] = primary_vt
            if primary_vt in ("top", "front", "side"):
                used_types.add(primary_vt)
            for other in unlabeled:
                if other is primary:
                    continue
                if max(other["w"], other["h"]) < 25.0:
                    other["view_type"] = "detail"
                    continue
                same_x = abs(other["w"] - primary["w"]) / max(primary["w"], 1.0) <= 0.08 and abs(other["cx"] - primary["cx"]) <= max(primary["w"] * 0.15, 25.0)
                same_y = abs(other["h"] - primary["h"]) / max(primary["h"], 1.0) <= 0.08 and abs(other["cy"] - primary["cy"]) <= max(primary["h"] * 0.15, 25.0)
                alt_vt = "front" if primary["view_type"] == "top" else "top"
                if same_x and alt_vt not in used_types:
                    other["view_type"] = alt_vt
                    used_types.add(alt_vt)
                elif same_y and "side" not in used_types:
                    other["view_type"] = "side"
                    used_types.add("side")
                elif not same_x and not same_y and other["cx"] > pw * 0.45 and other["cy"] < ph * 0.65 and not other["circles"]:
                    other["view_type"] = "isometric"
                    excluded_boxes.append({"kind": "isometric_view", "bbox": other["bbox"]})
                elif not same_x and not same_y and aligned_candidates and other["w"] * other["h"] > primary["w"] * primary["h"] * 0.6:
                    other["view_type"] = "isometric"
                    excluded_boxes.append({"kind": "isometric_view", "bbox": other["bbox"]})
                else:
                    other["view_type"] = "detail"
        else:
            # Partially labeled sheet: assign remaining missing standard types cleanly without duplicates!
            for v in unlabeled:
                if max(v["w"], v["h"]) < 25.0:
                    v["view_type"] = "detail"
                    continue
                for cand_vt in ("front", "top", "side"):
                    if cand_vt not in used_types:
                        v["view_type"] = cand_vt
                        used_types.add(cand_vt)
                        break
                else:
                    v["view_type"] = "detail"
        views = [v for v in views if v["view_type"] != "isometric"]

    # Also drop thin annotation strokes and arrowheads falling strictly inside any post-cluster isometric view!
    if iso_boxes:
        thin_segs = [ln for ln in thin_segs if not _point_in_any(0.5 * (ln[0] + ln[2]), 0.5 * (ln[1] + ln[3]), iso_boxes)]
        work_arrows = [a for a in work_arrows if not _point_in_any(a["tip"][0], a["tip"][1], iso_boxes)]

    # Strip heavy seg lists when serializing summary, keep them internally for Step 2 dim_line_parser
    return {
        "page_width_pt": pw,
        "page_height_pt": ph,
        "units": units,
        "units_explicit": units_explicit,
        "is_assembly": is_assembly,
        "thick_stroke_thresh_pt": round(thick_thresh, 3),
        "excluded_boxes": excluded_boxes,
        "view_labels": view_labels,
        "views": views,
        "thin_segs": thin_segs,
        "arrowheads": work_arrows,
        "blocks": blocks,
        "words": words,
    }
