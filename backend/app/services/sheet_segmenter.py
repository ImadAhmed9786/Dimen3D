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
    # Bare title-block field labels (no colon / "by"): "DRAWN", "APPROVAL",
    # "ITEM #", "APPROX WEIGHT", "DRAWING PROJECTION". Only counted in the
    # bottom-right quadrant and only with >=2 hits, so a lone prose use of
    # e.g. "drawn" elsewhere never excludes geometry.
    r"print\s+at\s+\d+\s*%|drawn|approval|item\s*#|approx\.?\s+weight|"
    r"drawing\s+projection)\b",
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


def _diag_length_frac(segs: List[Tuple[float, float, float, float]]) -> float:
    """Length-weighted fraction of non-H/V stroke (isometric/circle tell)."""
    tot = diag = 0.0
    for x1, y1, x2, y2 in segs or []:
        ln = math.hypot(x2 - x1, y2 - y1)
        tot += ln
        if abs(x1 - x2) >= 0.35 and abs(y1 - y2) >= 0.35:
            diag += ln
    return diag / tot if tot > 0 else 0.0


def _extract_thickness_notes(
    blocks: List[Tuple[float, float, float, float, str]],
    sheet_units: Optional[str],
) -> List[Dict[str, Any]]:
    """Structured stock/thickness evidence from notes/material text.

    Additive evidence only: e.g. ``12AWG (.08") Aluminum`` -> 0.08 in /
    2.032 mm with gauge 12; ``3mm THK``; ``Material: 2.0 sheet``. A bare
    gauge with no stated decimal is reported with ``value_mm=None``
    (sheet-gauge thickness is material-dependent; never fabricated).
    Tolerance/fillet/break-edge lines are not stock specs.
    """
    out: List[Dict[str, Any]] = []
    seen = set()

    def _add(raw: str, value: Optional[float], unit: Optional[str],
             kind: str, gauge: Optional[int], conf: float) -> None:
        unit = unit or sheet_units
        value_mm = None
        if value is not None and unit in ("in", "mm"):
            value_mm = round(value * 25.4 if unit == "in" else value, 4)
            if not (0.1 <= value_mm <= 100.0):
                return
        key = (raw.strip().lower(), value, unit, gauge)
        if key in seen:
            return
        seen.add(key)
        out.append({
            "kind": kind, "raw_text": " ".join(raw.split()),
            "value": value, "unit": unit if value is not None else None,
            "value_mm": value_mm, "gauge_awg": gauge,
            "source": "notes", "confidence": conf,
        })

    num = r"(\d+(?:\.\d+)?|\.\d+)"
    unit_re = r'\s*("|in(?:ch(?:es)?)?|mm)(?![A-Za-z])'
    unit_opt = r'(?:\s*("|in(?:ch(?:es)?)?|mm)(?![A-Za-z]))?'
    for _x0, _y0, _x1, _y1, raw_block in blocks:
        for line in str(raw_block).splitlines():
            txt = " ".join(line.split())
            if not txt or re.search(
                    r"\b(tolerances?|fillet|break\s+edges?|chamfer|radius)\b",
                    txt, re.IGNORECASE):
                continue
            m = re.search(r"\b(\d{1,2})\s*[- ]?\s*(?:AWG|GA\.?|GAUGE)\b", txt, re.IGNORECASE) or \
                re.search(r"\b(?:AWG|GAUGE)\s*:?\s*(\d{1,2})\b", txt, re.IGNORECASE)
            if m:
                gauge = int(m.group(1))
                # Stated decimal beside the gauge, e.g. 12AWG (.08")
                dm = re.search(r"\(\s*" + num + unit_re, txt, re.IGNORECASE) or \
                    re.search(num + unit_re, txt[m.end():], re.IGNORECASE)
                if dm:
                    u = "in" if dm.group(2).startswith(('"', "in")) else "mm"
                    _add(txt, float(dm.group(1)), u, "gauge_stock", gauge, 0.95)
                else:
                    _add(txt, None, None, "gauge_stock", gauge, 0.7)
                continue
            m = re.search(num + unit_opt + r"\s*(?:THK|THICK(?:NESS)?|STK|STOCK|WALL)\b",
                          txt, re.IGNORECASE) or \
                re.search(r"\b(?:(?:wall|sheet|plate)\s+)?(?:thickness|thk|stock)\s*(?:is|:|=)?\s*" + num + unit_opt,
                          txt, re.IGNORECASE) or \
                re.search(r"\bthick\s*(?:is|:|=)?\s*" + num + unit_opt,
                          txt, re.IGNORECASE)
            if m:
                u = None
                if m.group(2):
                    u = "in" if m.group(2).startswith(('"', "in")) else "mm"
                _add(txt, float(m.group(1)), u, "thickness_note", None, 0.95)
                continue
            if re.search(r"\b(material|sheet|plate|stock)\b", txt, re.IGNORECASE):
                m = re.search(num + unit_re + r"\s*(?:thick|sheet|plate|stock)?\b",
                              txt, re.IGNORECASE)
                if m and re.search(r"\b(thick|sheet|plate|stock|material)\b",
                                   txt, re.IGNORECASE):
                    u = "in" if m.group(2).startswith(('"', "in")) else "mm"
                    # Only when the number is tied to the stock wording,
                    # not e.g. a material grade number elsewhere in line.
                    tail = txt[m.end():m.end() + 24]
                    head = txt[max(0, m.start() - 24):m.start()]
                    if re.search(r"\b(thick|sheet|plate|stock)\b", tail, re.IGNORECASE) or \
                            re.search(r"\b(material|sheet|plate|stock)\b[^0-9]*$",
                                      head, re.IGNORECASE):
                        _add(txt, float(m.group(1)), u, "material_stock", None, 0.85)
    return out


def _cluster_segs_into_views(
    thick_segs: List[Tuple[float, float, float, float]],
    gap_pt: float = 28.0,
    page_w: Optional[float] = None,
    page_h: Optional[float] = None,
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

    def _is_frame_bbox(bb: List[float]) -> bool:
        # Sheet frame / panel rectangle: spans nearly the whole page in
        # both axes. It must never swallow the views nested inside it.
        return bool(page_w and page_h
                    and (bb[2] - bb[0]) > 0.80 * page_w
                    and (bb[3] - bb[1]) > 0.80 * page_h)

    changed = True
    while changed:
        changed = False
        for i in range(len(cl_list)):
            for j in range(i + 1, len(cl_list)):
                a, b = cl_list[i]["bbox"], cl_list[j]["bbox"]
                if _is_frame_bbox(a) or _is_frame_bbox(b):
                    continue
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
        if _is_frame_bbox(c["bbox"]):
            continue
        # Normal views, plus thin plate/sheet elevation strips: a flat
        # plate seen edge-on can be only ~3 pt wide but 100+ pt long.
        substantive = (w_v >= 12.0 and h_v >= 6.0) or \
            (w_v >= 40.0 and h_v >= 2.0) or (h_v >= 40.0 and w_v >= 2.0)
        if substantive and len(c["segs"]) >= 3:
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
    unit_context = None
    if True:  # Phase 12: unit_context resolves dual declarations the naive
        # regex misreads (e.g. "DUAL DIMENSIONS ARE IN INCHES [MM]" with mm
        # primary); prefer its resolved unit when it has one.
        # Phase 11: richer unit evidence (dual dims, suffixes, fractions,
        # thread/tolerance conventions). Per-page call: multi-page catalogs
        # alternate inch/mm product pages. Ambiguous -> stays None and the
        # clarification is surfaced; never silently assumed here.
        try:
            from app.services.unit_context import detect_unit_context
            unit_context = detect_unit_context([full_text])
            if unit_context.get("unit"):
                units = unit_context["unit"]
                units_explicit = bool(unit_context.get("explicit")) and \
                    float(unit_context.get("confidence") or 0) >= 0.9
        except Exception as exc:
            logger.warning("Phase 11 unit context failed: %s", exc)
    is_assembly = bool(_ASSEMBLY_RE.search(full_text)) and (
        bool(re.search(r"\b(parts\s+list|item\s+no\.?|exploded)\b", full_text, re.IGNORECASE))
    )

    drawings = page.get_drawings() or []
    rects: List[Tuple[float, float, float, float]] = []
    all_line_items: List[Tuple[float, float, float, float, float]] = []  # (x1,y1,x2,y2, width)

    # Phase 10: geometric arrowhead/terminator detection (filled+stroked
    # triangles, merged-path subpath triangles, dots; glyph outlines rejected).
    from app.services.arrowhead_detector import detect_arrowheads, detect_tick_terminators
    arrowheads: List[Dict[str, Any]] = detect_arrowheads(drawings)
    _arrow_tips = [(a["tip"][0], a["tip"][1]) for a in arrowheads]
    curve_circles: List[Dict[str, float]] = []

    for dr in drawings:
        sw = float(dr.get("width") or 0.0)
        fill = dr.get("fill")
        stroke = dr.get("color")
        items = dr.get("items") or []
        drect = dr.get("rect")

        # Small dark-filled paths that produced an arrowhead/dot are
        # annotation terminators, not part geometry.
        if _is_dark_color(fill) and drect is not None and len(items) <= 8 \
                and max(float(drect.width), float(drect.height)) <= 34.0:
            if any(float(drect.x0) - 1 <= tx <= float(drect.x1) + 1
                   and float(drect.y0) - 1 <= ty <= float(drect.y1) + 1
                   for tx, ty in _arrow_tips):
                continue

        # Bezier circle/arc paths (catalog CAD exports draw circles as
        # cubic curves, not tessellated lines): record exact circles from
        # closed all-curve square-bbox paths.
        if drect is not None and items and all(it[0] == "c" for it in items):
            rw, rh = float(drect.width), float(drect.height)
            if rw >= 5.0 and abs(rw - rh) <= max(1.0, 0.04 * rw) and len(items) >= 4:
                curve_circles.append({
                    "cx": round(float(drect.x0) + rw / 2.0, 3),
                    "cy": round(float(drect.y0) + rh / 2.0, 3),
                    "radius": round(rw / 2.0, 3),
                    "diameter": round(rw, 3),
                    "segment_count": len(items),
                    "source": "bezier_circle",
                })

        # Collect stroked lines & rects (skip pure white background fills).
        # Unstroked dark-filled paths are glyphs/solids, not line geometry.
        if not _is_dark_color(stroke):
            continue
        for it in items:
            if it[0] == "re":
                r = it[1]
                rx0, ry0, rx1, ry1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
                rects.append((rx0, ry0, rx1, ry1))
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
            elif it[0] == "c":
                # Sample cubic bezier into polyline segments so arcs/circles
                # participate in view clustering and circle detection.
                p0 = (float(it[1].x), float(it[1].y))
                p1 = (float(it[2].x), float(it[2].y))
                p2 = (float(it[3].x), float(it[3].y))
                p3 = (float(it[4].x), float(it[4].y))
                prev = p0
                for k in range(1, 9):
                    t = k / 8.0
                    mt = 1.0 - t
                    x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
                    y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
                    all_line_items.append((prev[0], prev[1], x, y, sw))
                    prev = (x, y)

    doc.close()

    excluded_boxes, view_labels = _detect_excluded_boxes(blocks, pw, ph, rects, words=words)

    # Phase 10: dense aligned text-table exclusion (catalog size tables).
    # Spatially clustered rows of >=6 short tokens (>=4 rows, regular
    # spacing, overlapping x-range) are a table, not geometry; excluding
    # it stops table borders clustering as fake views.
    _rows: Dict[int, List[Tuple[float, float, float, float, str]]] = {}
    for _w in words:
        if len(str(_w[4])) <= 12:
            _rows.setdefault(round(0.5 * (_w[1] + _w[3]) / 5.0), []).append(_w)
    _dense = []
    for _r in _rows.values():
        _numeric = sum(1 for w in _r if any(ch.isdigit() for ch in str(w[4])))
        if len(_r) >= 6 and _numeric >= 0.5 * len(_r):
            _dense.append((min(w[1] for w in _r), max(w[3] for w in _r),
                           min(w[0] for w in _r), max(w[2] for w in _r)))
    _dense.sort()
    _clusters: List[List[Tuple[float, float, float, float]]] = []
    for _row in _dense:
        placed = False
        for _cl in _clusters:
            _cy1 = max(r[1] for r in _cl)
            _cx0 = min(r[2] for r in _cl); _cx1 = max(r[3] for r in _cl)
            _overlap = min(_cx1, _row[3]) - max(_cx0, _row[2])
            if 0 <= _row[0] - _cy1 <= 26.0 and _overlap > 0.4 * (_row[3] - _row[2]):
                _cl.append(_row); placed = True; break
        if not placed:
            _clusters.append([_row])
    for _cl in _clusters:
        if len(_cl) < 8:
            continue
        _tx0 = min(r[2] for r in _cl); _tx1 = max(r[3] for r in _cl)
        _ty0 = min(r[0] for r in _cl); _ty1 = max(r[1] for r in _cl)
        if (_tx1 - _tx0) > pw * 0.22 and (_ty1 - _ty0) > ph * 0.06:
            excluded_boxes.append({"kind": "dense_table",
                                   "bbox": [max(0.0, _tx0 - 12.0), max(0.0, _ty0 - 12.0),
                                            min(pw, _tx1 + 12.0), min(ph, _ty1 + 12.0)]})

    # Sheet frame / panel rectangles (a rect spanning >82% of the page in
    # either axis): their edges are sheet furniture, not part geometry.
    # Without this, a black frame rect clusters as one page-size "view"
    # and its nested-merge swallows every real view inside it.
    frame_rects = [(rx0, ry0, rx1, ry1) for rx0, ry0, rx1, ry1 in rects
                   if ((rx1 - rx0) > 0.82 * pw and (ry1 - ry0) > 0.50 * ph)
                   or ((ry1 - ry0) > 0.82 * ph and (rx1 - rx0) > 0.50 * pw)]

    def _is_frame_rect_edge(x1: float, y1: float, x2: float, y2: float) -> bool:
        for rx0, ry0, rx1, ry1 in frame_rects:
            on_h = (abs(y1 - y2) < 1.5 and min(abs(y1 - ry0), abs(y1 - ry1)) < 1.5
                    and min(x1, x2) >= rx0 - 1.5 and max(x1, x2) <= rx1 + 1.5
                    and abs(x2 - x1) > 0.5 * (rx1 - rx0))
            on_v = (abs(x1 - x2) < 1.5 and min(abs(x1 - rx0), abs(x1 - rx1)) < 1.5
                    and min(y1, y2) >= ry0 - 1.5 and max(y1, y2) <= ry1 + 1.5
                    and abs(y2 - y1) > 0.5 * (ry1 - ry0))
            if on_h or on_v:
                return True
        return False

    # Filter out sheet border frame lines (near page margin & spanning > 40% of page)
    def _is_border_line(x1: float, y1: float, x2: float, y2: float) -> bool:
        if _is_frame_rect_edge(x1, y1, x2, y2):
            return True
        ln = math.hypot(x2 - x1, y2 - y1)
        if ln > max(pw, ph) * 0.45:
            if abs(y1 - y2) < 1.5 and (y1 < ph * 0.07 or y1 > ph * 0.93):
                return True
            if abs(x1 - x2) < 1.5 and (x1 < pw * 0.07 or x1 > pw * 0.93):
                return True
        # Short margin tick marks (zone dividers)
        if ln < 24.0 and (max(x1, x2) < pw * 0.04 or min(x1, x2) > pw * 0.96 or max(y1, y2) < ph * 0.04 or min(y1, y2) > ph * 0.96):
            return True
        return False

    _candidate_lines = [
        ln for ln in all_line_items
        if not _is_border_line(ln[0], ln[1], ln[2], ln[3])
    ]
    # Title-block boxes are heuristic rectangles padded past the keyword
    # hits; the padding can clip the corner of a real view drawn beside
    # the title block, severing its profile. A segment inside the box
    # that belongs to a connected component living overwhelmingly
    # outside it (stroke length outside >= 3x inside, extending >=40 pt
    # past the box's left/top edge) is that view's geometry, not title
    # furniture — title frame/symbol components sit inside the box.
    # Segments also inside any other exclusion kind stay excluded.
    _title_boxes = [b for b in excluded_boxes
                    if b.get("kind") == "title_block"]
    _other_boxes = [b for b in excluded_boxes
                    if b.get("kind") != "title_block"]
    _rescued: set = set()
    if _title_boxes:
        _parent = list(range(len(_candidate_lines)))

        def _find(a: int) -> int:
            while _parent[a] != a:
                _parent[a] = _parent[_parent[a]]
                a = _parent[a]
            return a

        _grid: Dict[Tuple[int, int], List[int]] = {}
        for _i, _ln in enumerate(_candidate_lines):
            for _x, _y in ((_ln[0], _ln[1]), (_ln[2], _ln[3])):
                _grid.setdefault((round(_x / 2.0), round(_y / 2.0)),
                                 []).append(_i)
        for _i, _ln in enumerate(_candidate_lines):
            for _x, _y in ((_ln[0], _ln[1]), (_ln[2], _ln[3])):
                for _dx in (-1, 0, 1):
                    for _dy in (-1, 0, 1):
                        for _j in _grid.get(
                                (round(_x / 2.0) + _dx,
                                 round(_y / 2.0) + _dy), []):
                            if _j <= _i:
                                continue
                            _o = _candidate_lines[_j]
                            if min(math.hypot(_o[0] - _x, _o[1] - _y),
                                   math.hypot(_o[2] - _x,
                                              _o[3] - _y)) <= 2.5:
                                _ra, _rb = _find(_i), _find(_j)
                                if _ra != _rb:
                                    _parent[_ra] = _rb
        _comp: Dict[int, List[int]] = {}
        for _i in range(len(_candidate_lines)):
            _comp.setdefault(_find(_i), []).append(_i)
        for _tb in _title_boxes:
            _tx0, _ty0 = _tb["bbox"][0], _tb["bbox"][1]
            for _idxs in _comp.values():
                _in_len = _out_len = 0.0
                _min_x = _min_y = float("inf")
                for _i in _idxs:
                    _ln = _candidate_lines[_i]
                    _seg_len = math.hypot(_ln[2] - _ln[0],
                                          _ln[3] - _ln[1])
                    if _point_in_any(0.5 * (_ln[0] + _ln[2]),
                                     0.5 * (_ln[1] + _ln[3]), [_tb]):
                        _in_len += _seg_len
                    else:
                        _out_len += _seg_len
                    _min_x = min(_min_x, _ln[0], _ln[2])
                    _min_y = min(_min_y, _ln[1], _ln[3])
                if (_in_len > 0.0 and _out_len >= 3.0 * _in_len
                        and (_min_x <= _tx0 - 40.0
                             or _min_y <= _ty0 - 40.0)):
                    for _i in _idxs:
                        _ln = _candidate_lines[_i]
                        if _point_in_any(0.5 * (_ln[0] + _ln[2]),
                                         0.5 * (_ln[1] + _ln[3]),
                                         [_tb]) and not _point_in_any(
                                0.5 * (_ln[0] + _ln[2]),
                                0.5 * (_ln[1] + _ln[3]), _other_boxes):
                            _rescued.add(_i)
    work_lines = [
        ln for _i, ln in enumerate(_candidate_lines)
        if _i in _rescued
        or not _point_in_any(0.5 * (ln[0] + ln[2]),
                             0.5 * (ln[1] + ln[3]), excluded_boxes)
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
    _gap = max(16.0, min(pw, ph) * 0.022)
    raw_views = _cluster_segs_into_views(thick_segs, gap_pt=_gap, page_w=pw, page_h=ph)

    # Stroke-class fallback: some CAD exports draw ALL part geometry at
    # the annotation weight, with the only heavier strokes being a small
    # projection symbol / logo. The percentile threshold then keeps just
    # that symbol and no profile view exists. If the thick class yields
    # no substantive view but the next lower width class yields a much
    # larger one, cluster geometry from that class instead. thin_segs is
    # deliberately left unchanged so the dimension parser still sees the
    # annotation strokes it expects.
    stroke_fallback = None
    def _substantive(views_: List[Dict[str, Any]]) -> bool:
        return any(max(v["w"], v["h"]) >= 60.0 and min(v["w"], v["h"]) >= 12.0
                   for v in views_)

    def _trim_annotation_bbox(v: Dict[str, Any]) -> None:
        # Annotation-weight geometry clusters include centre / extension
        # lines poking past the part outline, inflating the bbox. Trim
        # each bbox to edges supported by real stroke length
        # (vertical-seg length per x, horizontal per y); segment lists
        # themselves are unchanged.
        if max(v["w"], v["h"]) < 60.0:
            return
        # Edge-on strips: the end edges are short by construction, so
        # stroke-length support cannot distinguish them from interior
        # hole edges; trimming would shorten the strip's long extent
        # (its projection-match length) to an interior feature.
        if min(v["w"], v["h"]) < 40.0 and \
                min(v["w"], v["h"]) < 0.25 * max(v["w"], v["h"]):
            return
        x_len: Dict[float, float] = {}
        y_len: Dict[float, float] = {}
        for x1, y1, x2, y2 in v["segs"]:
            if abs(x1 - x2) < 0.35 and abs(y1 - y2) >= 2.0:
                k = round(0.5 * (x1 + x2), 1)
                x_len[k] = x_len.get(k, 0.0) + abs(y1 - y2)
            elif abs(y1 - y2) < 0.35 and abs(x1 - x2) >= 2.0:
                k = round(0.5 * (y1 + y2), 1)
                y_len[k] = y_len.get(k, 0.0) + abs(x1 - x2)
        xs = [x for x, ln in x_len.items() if ln >= 0.20 * v["h"]]
        ys = [y for y, ln in y_len.items() if ln >= 0.20 * v["w"]]
        if len(xs) >= 2 and len(ys) >= 2:
            nx0, nx1 = max(v["bbox"][0], min(xs)), min(v["bbox"][2], max(xs))
            ny0, ny1 = max(v["bbox"][1], min(ys)), min(v["bbox"][3], max(ys))
            if nx1 - nx0 >= 0.5 * v["w"] and ny1 - ny0 >= 0.5 * v["h"]:
                v["bbox"] = [round(nx0, 2), round(ny0, 2),
                             round(nx1, 2), round(ny1, 2)]
                v["w"] = round(nx1 - nx0, 2)
                v["h"] = round(ny1 - ny0, 2)
                v["cx"] = round(0.5 * (nx0 + nx1), 2)
                v["cy"] = round(0.5 * (ny0 + ny1), 2)

    if not _substantive(raw_views) and len(sw_vals) >= 2:
        lower = [w for w in sw_vals if w < thick_thresh - 0.01]
        if lower:
            fb_thresh = max(lower)
            fb_segs = [(ln[0], ln[1], ln[2], ln[3]) for ln in work_lines
                       if ln[4] >= fb_thresh - 0.01]
            fb_views = _cluster_segs_into_views(fb_segs, gap_pt=_gap,
                                                page_w=pw, page_h=ph)
            base_area = max((v["w"] * v["h"] for v in raw_views), default=0.0)
            fb_area = max((v["w"] * v["h"] for v in fb_views), default=0.0)
            if _substantive(fb_views) and fb_area >= 4.0 * max(base_area, 1.0):
                stroke_fallback = {"from_thresh_pt": round(thick_thresh, 3),
                                   "to_thresh_pt": round(fb_thresh, 3)}
                thick_thresh = fb_thresh
                thick_segs = fb_segs
                raw_views = fb_views
                for v in raw_views:
                    _trim_annotation_bbox(v)
    elif len(sw_vals) == 1:
        # Single stroke class: geometry and annotation share one weight
        # (e.g. after the heavier title-block symbol is excluded), so
        # clusters carry the same extension-line bbox inflation the
        # fallback trim above removes. Apply the identical trim.
        # thin_segs must likewise carry the shared class: the fallback
        # path above deliberately leaves annotation strokes in thin_segs
        # for the dimension parser, and excluding the heavier symbol
        # must not silently strip every leader/dimension line (and with
        # it the evidence binding callouts to modeled features).
        thin_segs = list(thick_segs)
        for v in raw_views:
            _trim_annotation_bbox(v)

    # Title/notes panel rectangles: a large cluster of only a few
    # axis-aligned frame/table lines, no circles, dense alphabetic
    # text inside is sheet furniture, not a view — it must not steal
    # a standard view type (front/top/side) from real geometry.
    _kept_raw: List[Dict[str, Any]] = []
    for v in raw_views:
        bb = v["bbox"]
        alpha_words = sum(
            1 for w in words
            if bb[0] <= w[0] and w[2] <= bb[2]
            and bb[1] <= w[1] and w[3] <= bb[3]
            and any(ch.isalpha() for ch in str(w[4])))
        if (not v.get("circles") and len(v.get("segs") or []) <= 24
                and _diag_length_frac(v.get("segs") or []) == 0.0
                and alpha_words >= 20
                and v["w"] * v["h"] > 0.04 * pw * ph):
            excluded_boxes.append({"kind": "title_block",
                                   "bbox": list(bb)})
            continue
        _kept_raw.append(v)
    raw_views = _kept_raw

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

    def _is_strip(v: Dict[str, Any]) -> bool:
        # Edge-on plate/sheet elevation: long, thin, H/V-dominated.
        # Such a strip is orthographic by construction, never isometric,
        # even when its extent only roughly matches the face view (bent
        # sheet-metal sections, stepped plates).
        if max(v["w"], v["h"]) < 40.0:
            return False
        if max(v["w"], v["h"]) < 4.0 * max(min(v["w"], v["h"]), 1.0):
            return False
        return _diag_length_frac(v.get("segs") or []) <= 0.40

    def _assign_strip(v: Dict[str, Any], primary: Optional[Dict[str, Any]]) -> bool:
        if not _is_strip(v):
            return False
        if primary is not None:
            # The strip must projection-match the primary view: most of
            # its long extent overlaps the primary's, and the extents
            # are comparable. This rejects table/title strips that merely
            # overlap a small detail view.
            if v["w"] >= v["h"]:
                overlap = min(v["bbox"][2], primary["bbox"][2]) - \
                    max(v["bbox"][0], primary["bbox"][0])
                long_v, long_p = v["w"], primary["w"]
            else:
                overlap = min(v["bbox"][3], primary["bbox"][3]) - \
                    max(v["bbox"][1], primary["bbox"][1])
                long_v, long_p = v["h"], primary["h"]
            if overlap < 0.5 * long_v:
                return False
            if not (0.55 * long_p <= long_v <= 1.45 * long_p):
                return False
        cands = ("front", "top", "section") if v["w"] >= v["h"] \
            else ("side", "front", "section")
        for cand in cands:
            if cand == "section" or cand not in used_types:
                v["view_type"] = cand
                if cand in ("top", "front", "side"):
                    used_types.add(cand)
                return True
        return False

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
                if _assign_strip(other, primary):
                    continue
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
                elif not same_x and not same_y and aligned_candidates and not other["circles"] and other["w"] * other["h"] > primary["w"] * primary["h"] * 0.6:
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
                _ref = next((o for o in views
                             if o is not v and o.get("view_type") in ("top", "front", "side")),
                            None)
                if _assign_strip(v, _ref):
                    continue
                if _is_strip(v):
                    # Unaligned strip: detail, never steals a standard
                    # type from a substantive view on a labeled sheet.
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

    # Phase 10: tiny clusters (title-block cells, symbols) must not hold
    # standard view types needed by substantive geometry views.
    for v in views:
        if max(v["w"], v["h"]) < 25.0 and v.get("view_type") in ("top", "front", "side"):
            used_types.discard(v["view_type"])
            v["view_type"] = "detail"
    # Largest circle-bearing view claims "top" over a much smaller holder.
    _circ_views = [v for v in views if len(v.get("circles") or []) >= 2]
    if _circ_views:
        _best_circ = max(_circ_views, key=lambda v: v["w"] * v["h"])
        _cur_top = next((v for v in views if v.get("view_type") == "top"), None)
        if _cur_top is not None and _cur_top is not _best_circ and \
                _best_circ["w"] * _best_circ["h"] > 4.0 * _cur_top["w"] * _cur_top["h"]:
            _cur_top["view_type"] = "detail"
            used_types.discard("top")
        # Phase 10: a view dominated by concentric circles is an orthographic
    # face/top view, never isometric/detail filler.
    for v in views:
        if len(v.get("circles") or []) >= 3 and v.get("view_type") in ("detail", None):
            if "top" not in used_types:
                v["view_type"] = "top"
                used_types.add("top")
    # Phase 12: an unlabeled, circle-free, diagonal-dominated cluster
    # that projection-aligns with no standard view is an isometric
    # pictorial, not a detail: exclude it so its extents/circles never
    # pollute profile or scale evidence. Explicitly labeled details and
    # aligned ortho profiles (gussets etc.) are protected.
    _std_views = [v for v in views if v.get("view_type") in ("top", "front", "side")]
    _kept_views: List[Dict[str, Any]] = []
    for v in views:
        # Unaligned thin-strip fragments (split detail edges, symbols)
        # admitted by the strip cluster rule are not views.
        if (v.get("view_type") == "detail"
                and v.get("classification_source") != "explicit_label"
                and min(v["w"], v["h"]) <= 12.0
                and max(v["w"], v["h"]) >= 6.0 * max(min(v["w"], v["h"]), 1.0)
                and _is_strip(v)):
            def _strip_aligned(o: Dict[str, Any]) -> bool:
                if v["w"] >= v["h"]:
                    ov = min(v["bbox"][2], o["bbox"][2]) - max(v["bbox"][0], o["bbox"][0])
                    return ov >= 0.4 * min(v["w"], o["w"])
                ov = min(v["bbox"][3], o["bbox"][3]) - max(v["bbox"][1], o["bbox"][1])
                return ov >= 0.4 * min(v["h"], o["h"])
            if not any(_strip_aligned(o) for o in _std_views):
                continue
        if (v.get("view_type") == "detail"
                and v.get("classification_source") != "explicit_label"
                and max(v["w"], v["h"]) >= 80.0
                and not v.get("circles")
                and _diag_length_frac(v.get("segs") or []) >= 0.50):
            def _aligned(o: Dict[str, Any]) -> bool:
                same_x = abs(o["w"] - v["w"]) / max(v["w"], o["w"], 1.0) <= 0.08 \
                    and abs(o["cx"] - v["cx"]) <= max(v["w"] * 0.15, 25.0)
                same_y = abs(o["h"] - v["h"]) / max(v["h"], o["h"], 1.0) <= 0.08 \
                    and abs(o["cy"] - v["cy"]) <= max(v["h"] * 0.15, 25.0)
                return same_x or same_y
            if not any(_aligned(o) for o in _std_views):
                iso_b = {"kind": "isometric_view", "bbox": list(v["bbox"])}
                excluded_boxes.append(iso_b)
                iso_boxes.append(iso_b)
                continue
        _kept_views.append(v)
    views = _kept_views

    # Phase 10: merge split section halves — two equal-size, aligned,
    # circle-free clusters separated by a bore/center gap are one section
    # view (their union width equals the part diameter).
    merged = True
    while merged:
        merged = False
        for i in range(len(views)):
            for j in range(i + 1, len(views)):
                a, b = views[i], views[j]
                if a.get("circles") or b.get("circles"):
                    continue
                if abs(a["h"] - b["h"]) > max(3.0, 0.05 * a["h"]):
                    continue
                if abs(a["cy"] - b["cy"]) > 3.0:
                    continue
                if abs(a["w"] - b["w"]) > max(3.0, 0.05 * a["w"]):
                    continue
                gap = max(b["bbox"][0] - a["bbox"][2], a["bbox"][0] - b["bbox"][2])
                if not (15.0 <= gap <= max(140.0, 1.6 * a["w"])):
                    continue
                x0 = min(a["bbox"][0], b["bbox"][0]); y0 = min(a["bbox"][1], b["bbox"][1])
                x1 = max(a["bbox"][2], b["bbox"][2]); y1 = max(a["bbox"][3], b["bbox"][3])
                a["bbox"] = [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]
                a["w"] = round(x1 - x0, 2); a["h"] = round(y1 - y0, 2)
                a["cx"] = round(0.5 * (x0 + x1), 2); a["cy"] = round(0.5 * (y0 + y1), 2)
                a["segs"] = (a.get("segs") or []) + (b.get("segs") or [])
                if a.get("view_type") in (None, "detail", "side"):
                    a["view_type"] = "section"
                views.pop(j)
                merged = True
                break
            if merged:
                break

    # Also drop thin annotation strokes and arrowheads falling strictly inside any post-cluster isometric view!
    if iso_boxes:
        thin_segs = [ln for ln in thin_segs if not _point_in_any(0.5 * (ln[0] + ln[2]), 0.5 * (ln[1] + ln[3]), iso_boxes)]
        work_arrows = [a for a in work_arrows if not _point_in_any(a["tip"][0], a["tip"][1], iso_boxes)]

    # Phase 10: attach bezier circles to the view containing their center;
    # tick terminator candidates ride along for the dimension parser.
    for v in views:
        bx0, by0, bx1, by1 = v["bbox"]
        for c in curve_circles:
            if bx0 - 2 <= c["cx"] <= bx1 + 2 and by0 - 2 <= c["cy"] <= by1 + 2:
                if not any(math.hypot(c["cx"] - e["cx"], c["cy"] - e["cy"]) < 1.0
                           and abs(c["radius"] - e["radius"]) < 0.8 for e in v["circles"]):
                    v["circles"].append(c)
    tick_candidates = [t for t in detect_tick_terminators(thin_segs)
                       if not _point_in_any(t["tip"][0], t["tip"][1], excluded_boxes)]

    return {
        "page_width_pt": pw,
        "page_height_pt": ph,
        "units": units,
        "units_explicit": units_explicit,
        "unit_context": unit_context,
        "is_assembly": is_assembly,
        "thick_stroke_thresh_pt": round(thick_thresh, 3),
        "excluded_boxes": excluded_boxes,
        "view_labels": view_labels,
        "views": views,
        "thin_segs": thin_segs,
        "arrowheads": work_arrows,
        "tick_candidates": tick_candidates,
        "curve_circles": curve_circles,
        "blocks": blocks,
        "words": words,
        # Additive Phase 12 evidence (no downstream consumer yet; the
        # plate builder's thickness evidence currently comes from leader
        # callouts / companion-view extents only).
        "thickness_notes": _extract_thickness_notes(blocks, units),
        "stroke_fallback": stroke_fallback,
    }
