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
import unicodedata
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
# "ALL DIMENSIONS ARE IN ENGLISH" = inches, "...IN METRIC" = mm:
# the standard title-block declaration pair on US catalog drawings.
_UNITS_MM_RE = re.compile(r"\b(dimensions?\s+(?:are\s+)?in\s+(?:mm|millimet(?:er|re)s?|metric)|units?\s*:?\s*(?:mm|millimet(?:er|re)s?|metric)|all\s+dim(?:ension)?s?\s+mm)\b", re.IGNORECASE)
_UNITS_IN_RE = re.compile(r"\b(dimensions?\s+(?:are\s+)?in\s+(?:inch(?:es)?|english)|units?\s*:?\s*(?:inch(?:es)?|english)|all\s+dim(?:ension)?s?\s+inch(?:es)?)\b", re.IGNORECASE)
_ZONE_TOKEN_RE = re.compile(r"^[A-H1-8]$")


def _detect_units(full_text: str) -> Tuple[Optional[str], bool]:
    """Return (unit_or_None, explicitly_stated). Never fabricates inches/mm silently."""
    if _UNITS_IN_RE.search(full_text):
        return "in", True
    if _UNITS_MM_RE.search(full_text):
        return "mm", True
    return None, False


def _attach_scale_annotations(
        views: List[Dict[str, Any]],
        words: List[Tuple[float, float, float, float, str]],
) -> List[Dict[str, Any]]:
    """Phase 15: detail/section scale annotations ('A-A (2:1)',
    'DETAIL B (1:2)', sheet 'SCALE: 1:1').

    Each detail/section annotation attaches to its nearest view
    (within 80 pt of the view bbox) as ``scale_annotation`` plus
    ``scale_factor`` relative to the main views (detail ratio / sheet
    ratio; sheet ratio defaults to the 1:1 the annotation convention
    asserts). The parser uses the factor to keep that view's dims out
    of main-scale calibration groups and to read them at their own
    scale. Returns all annotations for the sheet dict."""
    try:
        from app.services.dim_line_parser import (
            _detail_scale_factors, _parse_scale_annotations)
        annotations = _parse_scale_annotations(words)
        factors = _detail_scale_factors(annotations)
    except Exception as exc:  # never break segmentation on annotation
        logger.warning("Phase 15 scale annotation parse failed: %s", exc)
        return []
    for ann in factors:
        best = None
        for v in views:
            vb = v.get("bbox") or []
            if len(vb) < 4:
                continue
            dx = max(vb[0] - ann["bbox"][2], ann["bbox"][0] - vb[2], 0.0)
            dy = max(vb[1] - ann["bbox"][3], ann["bbox"][1] - vb[3], 0.0)
            gap = math.hypot(dx, dy)
            if gap <= 80.0 and (best is None or gap < best[0]):
                best = (gap, v)
        if best is not None:
            v = best[1]
            v["scale_annotation"] = (
                f"{ann['label']} ({ann['ratio_text']})")
            v["scale_factor"] = ann["factor"]
    return annotations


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


def _is_panel_frame_cluster(
    view: Dict[str, Any],
    words: List[Tuple[float, float, float, float, str]],
    thin_segs: List[Tuple[float, float, float, float]],
) -> bool:
    """Catalog panel/banner/table frame masquerading as a view.

    The cluster is only its own rectangular perimeter (a handful of
    axis-aligned strokes on the bbox edges, no circles) yet encloses
    substantial interior content -- prose/table words or a dense
    thin-stroke pictorial (assembly illustration inside a ruled
    panel). A real rectangular plate outline encloses nothing but
    its own holes (thick geometry, more segments) or empty space,
    so interior-content evidence is what separates furniture from
    geometry. Such panels must never claim front/top/side or push
    the real (often small) orthographic view into isometric exile.
    """
    segs = view.get("segs") or []
    bb = view["bbox"]

    def _word_center_inside(w: Any) -> bool:
        # Banner text often overflows its ruled box by a few points;
        # the word centre is the robust interior test.
        return bb[0] < 0.5 * (w[0] + w[2]) < bb[2] \
            and bb[1] < 0.5 * (w[1] + w[3]) < bb[3]

    alpha_interior = sum(
        1 for w in words if _word_center_inside(w)
        and any(ch.isalpha() for ch in str(w[4])))
    # Banner/table strip: wide, shallow, H/V-dominated cluster whose
    # interior is alphabetic prose (glyph strokes may inflate the
    # segment count past the ruled-frame limit below). A ruled table
    # grid (all H/V, interior row/column lines) with prose inside is
    # furniture at any aspect.
    if not view.get("circles") and view["w"] >= 80.0 \
            and view["w"] >= 2.8 * max(view["h"], 1.0) \
            and _diag_length_frac(segs) <= 0.12 \
            and alpha_interior >= 3:
        return True
    if not view.get("circles") and alpha_interior >= 2 \
            and view["w"] >= 60.0 \
            and view["w"] >= 2.5 * max(view["h"], 1.0) \
            and segs and _diag_length_frac(segs) == 0.0:
        interior_grid = sum(
            1 for x1, y1, x2, y2 in segs
            if (abs(y1 - y2) < 0.35
                and bb[1] + 2.0 < y1 < bb[3] - 2.0
                and abs(x2 - x1) >= 0.6 * view["w"])
            or (abs(x1 - x2) < 0.35
                and bb[0] + 2.0 < x1 < bb[2] - 2.0
                and abs(y2 - y1) >= 0.6 * view["h"]))
        if interior_grid >= 2:
            return True
    # Lettering/callout strip: very shallow, glyph-fragment strokes
    # with no long edge spanning the strip (a real edge-on plate
    # elevation has full-span H/V edges).  The full-span edge may be
    # split into collinear halves at a centreline (plate elevation
    # top/bottom edges meeting the bore centre mark), so coverage is
    # measured per collinear line, not per segment: chained segments
    # on one line covering >=80% of the strip width are a real edge,
    # never lettering.
    if not view.get("circles") and view["h"] <= 22.0 \
            and view["w"] >= 100.0 \
            and view["w"] >= 5.0 * max(view["h"], 1.0) \
            and _diag_length_frac(segs) <= 0.12 and segs:
        longest = max(math.hypot(x2 - x1, y2 - y1)
                      for x1, y1, x2, y2 in segs)
        if longest < 0.5 * view["w"]:
            lines: Dict[float, List[Tuple[float, float]]] = {}
            for x1, y1, x2, y2 in segs:
                if abs(y1 - y2) < 0.35 and abs(x2 - x1) >= 2.0:
                    lines.setdefault(round(0.5 * (y1 + y2), 1),
                                     []).append((min(x1, x2),
                                                  max(x1, x2)))
            full_span = False
            for ivs in lines.values():
                ivs.sort()
                covered = 0.0
                cur_lo, cur_hi = ivs[0]
                for lo, hi in ivs[1:]:
                    if lo <= cur_hi + 1.5:
                        cur_hi = max(cur_hi, hi)
                    else:
                        covered += cur_hi - cur_lo
                        cur_lo, cur_hi = lo, hi
                covered += cur_hi - cur_lo
                if covered >= 0.8 * view["w"]:
                    full_span = True
                    break
            if not full_span:
                return True
    if view.get("circles") or not (3 <= len(segs) <= 12):
        return False
    if view["w"] < 40.0 or view["h"] < 14.0:
        return False
    for x1, y1, x2, y2 in segs:
        if abs(x1 - x2) >= 0.35 and abs(y1 - y2) >= 0.35:
            return False  # diagonal geometry: not a ruled frame
        on_h = abs(y1 - y2) < 0.35 and min(abs(y1 - bb[1]),
                                           abs(y1 - bb[3])) <= 1.5
        on_v = abs(x1 - x2) < 0.35 and min(abs(x1 - bb[0]),
                                           abs(x1 - bb[2])) <= 1.5
        # Full-span divider (banner split into title/product cells).
        divider = (abs(x1 - x2) < 0.35
                   and abs(y2 - y1) >= 0.9 * view["h"]) or \
            (abs(y1 - y2) < 0.35
             and abs(x2 - x1) >= 0.9 * view["w"])
        if not (on_h or on_v or divider):
            return False  # interior geometry stroke
    interior_words = sum(1 for w in words if _word_center_inside(w))
    if interior_words >= 3:
        return True
    interior = [
        (x1, y1, x2, y2) for x1, y1, x2, y2 in thin_segs
        if bb[0] + 3.0 < 0.5 * (x1 + x2) < bb[2] - 3.0
        and bb[1] + 3.0 < 0.5 * (y1 + y2) < bb[3] - 3.0]
    if len(interior) < 24:
        return False
    # A hatched section is also a perimeter outline full of thin
    # strokes -- but they are one parallel diagonal family. A panel
    # pictorial mixes H/V/diagonal directions. Never exile hatching.
    angs: Dict[int, int] = {}
    diag = 0
    for x1, y1, x2, y2 in interior:
        if abs(x1 - x2) >= 2.0 and abs(y1 - y2) >= 2.0 \
                and math.hypot(x2 - x1, y2 - y1) >= 4.0:
            diag += 1
            k = int(round(math.degrees(
                math.atan2(y2 - y1, x2 - x1)) % 180.0 / 3.0))
            angs[k] = angs.get(k, 0) + 1
    if diag >= 0.7 * len(interior) and angs \
            and max(angs.values()) >= 0.7 * diag:
        return False
    return True


def _raster_ink_components(ink: Any, zoom: float,
                           ox: float, oy: float) -> List[Dict[str, Any]]:
    """Connected ink components of a raster line drawing, in page pt.

    Downsampled to <=220 px on the long side first (annotation glyphs
    stay separate, geometry strokes stay connected); 8-connectivity.
    Each entry: bbox (page pt), w/h (pt), area (downsampled px).
    """
    h_px, w_px = ink.shape
    ds = max(1, int(math.ceil(max(h_px, w_px) / 220.0)))
    if ds > 1:
        hh = (h_px // ds) * ds
        ww = (w_px // ds) * ds
        small = ink[:hh, :ww].reshape(
            hh // ds, ds, ww // ds, ds).any(axis=(1, 3))
    else:
        small = ink
    sh, sw = small.shape
    seen = np.zeros_like(small, dtype=bool)
    comps: List[Dict[str, Any]] = []
    ys, xs = np.where(small)
    ink_set = set(zip(ys.tolist(), xs.tolist()))
    scale = ds / zoom  # pt per downsampled px
    for y0, x0 in ink_set:
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        minx = maxx = x0
        miny = maxy = y0
        area = 0
        while stack:
            y, x = stack.pop()
            area += 1
            minx = min(minx, x)
            maxx = max(maxx, x)
            miny = min(miny, y)
            maxy = max(maxy, y)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nb = (y + dy, x + dx)
                    if nb in ink_set and not seen[nb]:
                        seen[nb] = True
                        stack.append(nb)
        bbox = [round(ox + minx * scale, 2), round(oy + miny * scale, 2),
                round(ox + (maxx + 1) * scale, 2),
                round(oy + (maxy + 1) * scale, 2)]
        comps.append({"bbox": bbox, "w": round(bbox[2] - bbox[0], 2),
                      "h": round(bbox[3] - bbox[1], 2), "area": area})
    comps.sort(key=lambda c: -c["area"])
    return comps


def _raster_ortho_subviews(comps: List[Dict[str, Any]], rw: float,
                           rh: float) -> List[Dict[str, Any]]:
    """Split one raster ortho image into front + side geometry groups.

    Catalog raster drawings pack two orthographic views plus letter
    dimension annotations into a single embedded image. The part
    geometry is the large ink components (height a substantial
    fraction of the image); glyphs/leaders are small components and
    never join a group. Groups are large components whose bboxes are
    horizontally close with strong vertical overlap (the two halves
    of a split collar are one front view). Only the unambiguous
    projection-aligned pair -- one near-square face view and one
    narrow companion sharing its height -- is classified front/side;
    anything else returns [] and the image stays a single detail
    view (no guessed view roles).
    """
    large = [c for c in comps
             if c["h"] >= 0.32 * rh and c["w"] >= 5.0 and c["area"] >= 25]
    if len(large) < 2:
        return []
    groups: List[List[Dict[str, Any]]] = []
    for c in sorted(large, key=lambda c: c["bbox"][0]):
        placed = False
        for g in groups:
            gx0 = min(x["bbox"][0] for x in g)
            gx1 = max(x["bbox"][2] for x in g)
            gy0 = min(x["bbox"][1] for x in g)
            gy1 = max(x["bbox"][3] for x in g)
            x_gap = max(c["bbox"][0] - gx1, gx0 - c["bbox"][2], 0.0)
            y_ov = min(c["bbox"][3], gy1) - max(c["bbox"][1], gy0)
            if x_gap <= 0.12 * rw and y_ov >= 0.5 * min(
                    c["h"], gy1 - gy0):
                g.append(c)
                placed = True
                break
        if not placed:
            groups.append([c])
    boxes = []
    for g in groups:
        bb = [min(x["bbox"][0] for x in g), min(x["bbox"][1] for x in g),
              max(x["bbox"][2] for x in g), max(x["bbox"][3] for x in g)]
        if bb[2] - bb[0] >= 10.0 and bb[3] - bb[1] >= 16.0:
            boxes.append({"bbox": [round(v, 2) for v in bb],
                          "w": round(bb[2] - bb[0], 2),
                          "h": round(bb[3] - bb[1], 2),
                          "components": len(g)})
    if len(boxes) != 2:
        return []
    boxes.sort(key=lambda b: b["bbox"][0])
    a, b = boxes
    y_ov = min(a["bbox"][3], b["bbox"][3]) - max(a["bbox"][1],
                                                 b["bbox"][1])
    if y_ov < 0.7 * min(a["h"], b["h"]):
        return []
    if abs(a["h"] - b["h"]) > 0.25 * max(a["h"], b["h"]):
        return []  # not projection-aligned companions
    front, side = (a, b) if a["w"] >= b["w"] else (b, a)
    if not (0.65 <= front["w"] / max(front["h"], 1.0) <= 1.5):
        return []
    if side["w"] > 0.55 * front["w"]:
        return []  # two face views: roles ambiguous, do not guess
    out = []
    for box, vt in ((front, "front"), (side, "side")):
        bb = box["bbox"]
        out.append({
            "bbox": bb, "ink_bbox": list(bb),
            "w": box["w"], "h": box["h"],
            "cx": round(0.5 * (bb[0] + bb[2]), 2),
            "cy": round(0.5 * (bb[1] + bb[3]), 2),
            "segs": [], "circles": [],
            "view_type": vt,
            "classification_source": "raster_ink_subview",
            "source": "raster_image",
            "ink_component_count": box["components"],
            "isometric_suspect": False,
            "is_elevation": vt == "side",
            "circular_face": None,
            "end_view_likely": vt == "front",
            "has_hatching": False,
            "diag_length_frac": 0.0,
            "iso_axis_diag_frac": 0.0,
            "best_pair_score": round(
                y_ov / max(min(a["h"], b["h"]), 1.0), 3),
            "plan_profile_likely": vt == "front",
        })
    return out


def _raster_stacked_subviews(comps: List[Dict[str, Any]], rw: float,
                             rh: float) -> List[Dict[str, Any]]:
    """Phase 42: stacked top+front projection pair in one raster image.

    Symmetric companion to _raster_ortho_subviews (side-by-side
    front+side sharing height): catalog raster drawings also stack a
    near-square plan view over/under a shallow front elevation sharing
    its width. Only the unambiguous pair -- exactly two geometry
    groups, strong horizontal overlap, widths within 25%, one
    near-square face and one shallow companion -- is classified
    top/front; anything else returns [] (no guessed view roles)."""
    large = [c for c in comps
             if c["w"] >= 0.32 * rw and c["h"] >= 5.0 and c["area"] >= 25]
    if len(large) < 2:
        return []
    groups: List[List[Dict[str, Any]]] = []
    for c in sorted(large, key=lambda c: c["bbox"][1]):
        placed = False
        for g in groups:
            gx0 = min(x["bbox"][0] for x in g)
            gx1 = max(x["bbox"][2] for x in g)
            gy0 = min(x["bbox"][1] for x in g)
            gy1 = max(x["bbox"][3] for x in g)
            y_gap = max(c["bbox"][1] - gy1, gy0 - c["bbox"][3], 0.0)
            x_ov = min(c["bbox"][2], gx1) - max(c["bbox"][0], gx0)
            # Merge only near-touching components (halves of one
            # view); a stacked companion sits across a dimension
            # gap, so a loose merge would fuse the pair into one.
            if y_gap <= max(6.0, 0.03 * rh) and x_ov >= 0.5 * min(
                    c["w"], gx1 - gx0):
                g.append(c)
                placed = True
                break
        if not placed:
            groups.append([c])
    boxes = []
    for g in groups:
        bb = [min(x["bbox"][0] for x in g), min(x["bbox"][1] for x in g),
              max(x["bbox"][2] for x in g), max(x["bbox"][3] for x in g)]
        if bb[2] - bb[0] >= 16.0 and bb[3] - bb[1] >= 10.0:
            boxes.append({"bbox": [round(v, 2) for v in bb],
                          "w": round(bb[2] - bb[0], 2),
                          "h": round(bb[3] - bb[1], 2),
                          "components": len(g)})
    if len(boxes) != 2:
        return []
    boxes.sort(key=lambda b: b["bbox"][1])
    a, b = boxes
    x_ov = min(a["bbox"][2], b["bbox"][2]) - max(a["bbox"][0],
                                                 b["bbox"][0])
    if x_ov < 0.7 * min(a["w"], b["w"]):
        return []
    if abs(a["w"] - b["w"]) > 0.25 * max(a["w"], b["w"]):
        return []  # not projection-aligned companions
    face, elev = (a, b) if a["h"] >= b["h"] else (b, a)
    if not (0.65 <= face["h"] / max(face["w"], 1.0) <= 1.5):
        return []
    if elev["h"] > 0.55 * face["h"]:
        return []  # two face views: roles ambiguous, do not guess
    out = []
    for box, vt in ((face, "top"), (elev, "front")):
        bb = box["bbox"]
        out.append({
            "bbox": bb, "ink_bbox": list(bb),
            "w": box["w"], "h": box["h"],
            "cx": round(0.5 * (bb[0] + bb[2]), 2),
            "cy": round(0.5 * (bb[1] + bb[3]), 2),
            "segs": [], "circles": [],
            "view_type": vt,
            "classification_source": "raster_ink_subview",
            "source": "raster_image",
            "ink_component_count": box["components"],
            "isometric_suspect": False,
            "is_elevation": vt == "front",
            "circular_face": None,
            "end_view_likely": vt == "top",
            "has_hatching": False,
            "diag_length_frac": 0.0,
            "iso_axis_diag_frac": 0.0,
            "best_pair_score": round(
                x_ov / max(min(a["w"], b["w"]), 1.0), 3),
            "plan_profile_likely": vt == "top",
        })
    return out


def _raster_line_art_views(page: Any, pw: float,
                           ph: float) -> List[Dict[str, Any]]:
    """Embedded raster line drawings (catalog sheets whose views are
    a scanned/rendered image, not vector strokes).

    A line-art image is sparse dark ink on a white ground with only
    anti-aliasing greys; photographs carry broad mid-grey shading
    and are rejected. Each accepted image becomes view evidence in
    page points with ink-orientation statistics: isometric pictorials
    cluster edge angles at 30/150 degrees, orthographic views are
    H/V- and circle-dominated. No dimensions are invented here --
    the view only tells downstream builders where the drawing is
    and that its dimension terminators live in raster ink.
    """
    out: List[Dict[str, Any]] = []
    try:
        images = page.get_images(full=True) or []
    except Exception:
        return out
    for img in images[:24]:
        xref = img[0]
        try:
            rects = page.get_image_rects(xref) or []
        except Exception:
            continue
        for r in rects[:2]:
            rw, rh = float(r.width), float(r.height)
            if rw < 40.0 or rh < 35.0 or rw > 0.92 * pw \
                    or rh > 0.92 * ph:
                continue
            if float(r.x0) < -2.0 or float(r.y0) < -2.0 \
                    or float(r.x1) > pw + 2.0 or float(r.y1) > ph + 2.0:
                continue
            try:
                import fitz as _fitz
                zoom = min(3.0, 420.0 / max(rw, rh))
                clip = page.get_pixmap(
                    matrix=_fitz.Matrix(zoom, zoom), clip=r)
                arr = np.frombuffer(clip.samples, dtype=np.uint8)
                arr = arr.reshape(clip.h, clip.w, clip.n).astype(float)
            except Exception:
                continue
            if clip.n >= 3:
                gray = arr[:, :, :3].mean(axis=2)
                spread = float((arr[:, :, :3].max(axis=2)
                                - arr[:, :, :3].min(axis=2)).mean())
            else:
                gray = arr[:, :, 0]
                spread = 0.0
            dark = float((gray < 80).mean())
            white = float((gray > 240).mean())
            mid = float(((gray >= 80) & (gray <= 240)).mean())
            if not (white >= 0.75 and 0.004 <= dark <= 0.12
                    and mid <= 0.14 and spread <= 14.0):
                continue  # photograph / shaded render / logo block
            gy, gx = np.gradient(gray)
            mag = np.hypot(gx, gy)
            sel = mag > 30.0
            iso_frac = hv_frac = 0.0
            if int(sel.sum()) > 50:
                ang = (np.degrees(np.arctan2(gy[sel], gx[sel]))
                       + 90.0) % 180.0
                wgt = mag[sel]

                def _frac(targets: Tuple[float, ...]) -> float:
                    dmin = np.min(
                        [np.abs((ang - t + 90.0) % 180.0 - 90.0)
                         for t in targets], axis=0)
                    return float(wgt[dmin <= 8.0].sum()
                                 / max(wgt.sum(), 1.0))

                iso_frac = _frac((30.0, 150.0))
                hv_frac = _frac((0.0, 90.0))
            # Tight ink bbox inside the image rect (page points).
            ink = gray < 128.0
            rows = np.where(ink.any(axis=1))[0]
            cols = np.where(ink.any(axis=0))[0]
            if len(rows) < 8 or len(cols) < 8:
                continue
            ix0 = float(r.x0) + float(cols[0]) / zoom
            ix1 = float(r.x0) + float(cols[-1] + 1) / zoom
            iy0 = float(r.y0) + float(rows[0]) / zoom
            iy1 = float(r.y0) + float(rows[-1] + 1) / zoom
            isometric = iso_frac >= 0.18 and iso_frac >= 0.8 * hv_frac
            # Ink-component evidence (Phase 15 round 5): an ortho
            # raster image often packs front+side views and letter
            # dims into one placement; split the geometry groups so
            # downstream view hints / dimension spans name the real
            # views instead of the whole annotated image. An
            # isometric raster instead exposes small closed ink
            # components inside the main body outline (hole
            # ellipses) as pattern evidence -- count/bboxes only,
            # no diameters are inferred from ink.
            # JPEG line art: thin strokes anti-alias into mid-grey,
            # so component connectivity uses a looser ink threshold
            # than the tight ink bbox above.
            _comps = _raster_ink_components(
                gray < 170.0, zoom, float(r.x0), float(r.y0))
            _subviews = [] if isometric else (
                _raster_ortho_subviews(_comps, rw, rh)
                or _raster_stacked_subviews(_comps, rw, rh))
            _hole_ink: List[Dict[str, Any]] = []
            if isometric and _comps:
                _main = max(_comps, key=lambda c: c["w"] * c["h"])
                _mb = _main["bbox"]
                for _c in _comps:
                    if _c is _main:
                        continue
                    _cb = _c["bbox"]
                    if (3.0 <= _c["w"] <= 10.0
                            and 3.0 <= _c["h"] <= 10.0
                            and _mb[0] - 2.0 <= _cb[0]
                            and _cb[2] <= _mb[2] + 2.0
                            and _mb[1] - 2.0 <= _cb[1]
                            and _cb[3] <= _mb[3] + 2.0):
                        _hole_ink.append({"bbox": _cb, "w": _c["w"],
                                          "h": _c["h"]})
            out.append({
                "bbox": [round(float(r.x0), 2), round(float(r.y0), 2),
                         round(float(r.x1), 2), round(float(r.y1), 2)],
                "ink_bbox": [round(ix0, 2), round(iy0, 2),
                             round(ix1, 2), round(iy1, 2)],
                "w": round(rw, 2), "h": round(rh, 2),
                "cx": round(0.5 * (float(r.x0) + float(r.x1)), 2),
                "cy": round(0.5 * (float(r.y0) + float(r.y1)), 2),
                "segs": [], "circles": [],
                "view_type": "isometric" if isometric else "detail",
                "classification_source": "raster_line_art",
                "source": "raster_image",
                "image_xref": int(xref),
                "ink_dark_frac": round(dark, 4),
                "ink_white_frac": round(white, 4),
                "iso_axis_ink_frac": round(iso_frac, 3),
                "hv_ink_frac": round(hv_frac, 3),
                "isometric_suspect": bool(isometric),
                "is_elevation": False,
                "circular_face": None,
                "end_view_likely": False,
                "has_hatching": False,
                "diag_length_frac": round(iso_frac, 3),
                "iso_axis_diag_frac": round(iso_frac, 3),
                "best_pair_score": 0.0,
                "plan_profile_likely": not isometric,
                "raster_subviews": _subviews,
                "raster_hole_ink_candidates": _hole_ink,
            })
    # Largest first; drop near-duplicate placements of one image.
    out.sort(key=lambda v: v["w"] * v["h"], reverse=True)
    deduped: List[Dict[str, Any]] = []
    for v in out:
        if any(abs(v["cx"] - o["cx"]) < 4.0
               and abs(v["cy"] - o["cy"]) < 4.0 for o in deduped):
            continue
        deduped.append(v)
    return deduped[:4]


def _dash_kind(dashes: Any) -> str:
    """Classify a PDF dash pattern: 'solid', 'hidden', or 'center'.

    Center/phantom lines use a long dash alternating with short
    dash(es) (e.g. ``[17 .85 .85 .85]``, ``[8.1 1.62 1.62 1.62]``);
    hidden lines use a uniform short dash/gap pair (``[3.6 1.8]``).
    A two-element pattern with both elements very long is a phantom/
    break line, not a hidden edge. Center lines are annotation, never
    part geometry, whatever stroke weight they are drawn at.
    """
    if not dashes:
        return "solid"
    nums = [float(t) for t in re.findall(r"[\d.]+", str(dashes).split("]")[0])]
    nums = [n for n in nums if n > 0]
    if not nums:
        return "solid"
    if len(nums) >= 3 and max(nums) >= 4.0 * min(nums):
        return "center"
    if len(nums) == 2 and min(nums) >= 8.0:
        return "center"
    return "hidden"


_DUAL_SLASH_RE = re.compile(
    r"(\d+(?:\.\d+)?|\.\d+)\s*(?:\"|in\.?)?\s*/\s*\(?\s*"
    r"(\d+(?:\.\d+)?|\.\d+)\s*(\")?")
_NUM_WORD_RE = re.compile(
    r"^\(?\s*[ϕøØ]?\s*(\d+(?:\.\d+)?|\.\d+)\s*(?:±\s*[\d.]+)?\s*(\")?\s*\)?$")


def _dual_unit_dims(
    words: List[Tuple[float, float, float, float, str]],
) -> List[Dict[str, Any]]:
    """Pair dual-unit dimension values (mm primary, inch secondary).

    Catalog crops stack the two values (mm above/left, inch below/
    right, often parenthesised or blue) or join them with a slash
    (``47/1.85"``, ``2.4"/61``). A pair is accepted only when the
    values really are the same length in both units
    (|mm - 25.4*inch| within rounding), so unrelated neighbouring
    numbers never pair. Additive evidence for scale calibration:
    each entry carries the mm value, inch value, which was listed
    first, and the union bbox/centre of the two words.
    """
    out: List[Dict[str, Any]] = []
    used = set()

    def _consistent(mm: float, inch: float) -> bool:
        return inch > 0 and abs(mm - 25.4 * inch) <= max(0.35, 0.02 * mm)

    # Slash-joined single tokens first.
    for i, (x0, y0, x1, y1, txt) in enumerate(words):
        m = _DUAL_SLASH_RE.search(str(txt))
        if not m:
            continue
        a, b = float(m.group(1)), float(m.group(2))
        if _consistent(a, b):
            mm, inch, first = a, b, "mm"
        elif _consistent(b, a):
            mm, inch, first = b, a, "in"
        else:
            continue
        used.add(i)
        out.append({"mm": mm, "inch": inch, "primary": first,
                    "form": "slash", "raw": str(txt),
                    "bbox": [round(x0, 2), round(y0, 2),
                             round(x1, 2), round(y1, 2)],
                    "cx": round(0.5 * (x0 + x1), 2),
                    "cy": round(0.5 * (y0 + y1), 2)})

    # Stacked / side-by-side word pairs.
    nums: List[Tuple[int, float, Optional[str],
                     Tuple[float, float, float, float]]] = []
    _suffix_re = re.compile(
        r"^\[?\(?\s*(\d+(?:\.\d+)?|\.\d+)\s*(mm|in\.?|\")\s*\]?\)?$",
        re.IGNORECASE)
    for i, (x0, y0, x1, y1, txt) in enumerate(words):
        if i in used:
            continue
        m_suf = _suffix_re.match(str(txt).strip())
        if m_suf:
            # Explicit unit suffix ('12.5mm' over '0.49in'): the
            # strongest dual evidence; primary is listed first.
            unit = "mm" if m_suf.group(2).lower().startswith("mm") \
                else "in"
            nums.append((i, float(m_suf.group(1)), unit,
                         (x0, y0, x1, y1)))
            continue
        m = _NUM_WORD_RE.match(str(txt).strip())
        if m:
            # Explicit inch evidence: a " mark or parentheses around
            # the secondary value. Plain neighbouring numbers whose
            # ratio happens to be ~25.4 are not dual dims.
            marked = bool(m.group(2)) or str(txt).strip().startswith("(")
            nums.append((i, float(m.group(1)),
                         "in" if marked else None,
                         (x0, y0, x1, y1)))
    paired = set()
    for ai in range(len(nums)):
        i, va, a_unit, ab = nums[ai]
        if i in paired:
            continue
        best = None
        for bi in range(len(nums)):
            if bi == ai:
                continue
            j, vb, b_unit, bb = nums[bi]
            if j in paired:
                continue
            # One side must read as mm, the other as inch. An explicit
            # unit suffix/mark settles it; two plain numbers never
            # pair on ratio alone.
            if a_unit == "in" and b_unit != "in":
                mm, inch, mm_box, in_box, first = vb, va, bb, ab, None
            elif b_unit == "in" and a_unit != "in":
                mm, inch, mm_box, in_box, first = va, vb, ab, bb, None
            elif a_unit == "mm" and b_unit is None:
                mm, inch, mm_box, in_box, first = va, vb, ab, bb, None
            elif b_unit == "mm" and a_unit is None:
                mm, inch, mm_box, in_box, first = vb, va, bb, ab, None
            else:
                continue
            if not _consistent(mm, inch) or mm < 1.0:
                continue
            # Neighbourhood: stacked (x-overlap, small y gap) or
            # side-by-side (y-overlap, small x gap), scaled to text size.
            th = max(ab[3] - ab[1], bb[3] - bb[1], 4.0)
            x_ov = min(ab[2], bb[2]) - max(ab[0], bb[0])
            y_ov = min(ab[3], bb[3]) - max(ab[1], bb[1])
            y_gap = max(ab[1] - bb[3], bb[1] - ab[3])
            x_gap = max(ab[0] - bb[2], bb[0] - ab[2])
            stacked = x_ov > 0.25 * min(ab[2] - ab[0], bb[2] - bb[0]) \
                and -0.5 * th <= y_gap <= 1.6 * th
            beside = y_ov > 0.4 * th and -0.5 * th <= x_gap <= 2.2 * th
            if not (stacked or beside):
                continue
            dist = math.hypot(0.5 * (ab[0] + ab[2]) - 0.5 * (bb[0] + bb[2]),
                              0.5 * (ab[1] + ab[3]) - 0.5 * (bb[1] + bb[3]))
            if first is None:
                # Listed first = above when stacked, left when beside.
                if stacked:
                    first = "mm" if mm_box[1] <= in_box[1] + 0.3 * th \
                        else "in"
                else:
                    first = "mm" if mm_box[0] <= in_box[0] else "in"
            if best is None or dist < best[0]:
                best = (dist, j, mm, inch, first, mm_box, in_box,
                        "stacked" if stacked else "beside")
        if best is not None:
            _, j, mm, inch, first, mm_box, in_box, form = best
            paired.add(i)
            paired.add(j)
            bx0 = min(mm_box[0], in_box[0]); by0 = min(mm_box[1], in_box[1])
            bx1 = max(mm_box[2], in_box[2]); by1 = max(mm_box[3], in_box[3])
            out.append({"mm": mm, "inch": inch, "primary": first,
                        "form": form,
                        "raw": f"{mm:g}/{inch:g}\"",
                        "bbox": [round(bx0, 2), round(by0, 2),
                                 round(bx1, 2), round(by1, 2)],
                        "cx": round(0.5 * (bx0 + bx1), 2),
                        "cy": round(0.5 * (by0 + by1), 2)})
    return out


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
                          txt, re.IGNORECASE) or \
                re.search(r"(?<![A-Za-z])t\s*=\s*" + num + unit_opt,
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
    # Catalog crops carry neighbouring parts' geometry/text outside the
    # page rect; anything not intersecting the page is not this sheet.
    def _on_page(x0: float, y0: float, x1: float, y1: float) -> bool:
        return x1 >= -2.0 and y1 >= -2.0 and x0 <= pw + 2.0 and y0 <= ph + 2.0

    # NFKC: fullwidth catalog text ('１２ Dia h６', '８．５') reads as
    # the ASCII dimension it prints; geometry/bboxes unchanged.
    blocks = [(float(b[0]), float(b[1]), float(b[2]), float(b[3]),
               unicodedata.normalize("NFKC", str(b[4])))
              for b in page.get_text("blocks")
              if _on_page(float(b[0]), float(b[1]), float(b[2]), float(b[3]))]
    words = [(float(w[0]), float(w[1]), float(w[2]), float(w[3]),
              unicodedata.normalize("NFKC", str(w[4])))
             for w in page.get_text("words")
             if _on_page(float(w[0]), float(w[1]), float(w[2]), float(w[3]))]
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
            if unit_context.get("unit") and (
                    unit_context.get("explicit") or not units_explicit):
                # An explicit title-block declaration ("...IN ENGLISH")
                # beats weak suffix evidence (a lone "6 MM DIA" note on
                # an inch sheet); an explicit dual declaration resolved
                # by unit_context still wins over the naive regex.
                units = unit_context["unit"]
                units_explicit = bool(unit_context.get("explicit")) and \
                    float(unit_context.get("confidence") or 0) >= 0.9 \
                    or units_explicit and not unit_context.get("explicit")
        except Exception as exc:
            logger.warning("Phase 11 unit context failed: %s", exc)
    is_assembly = bool(_ASSEMBLY_RE.search(full_text)) and (
        bool(re.search(r"\b(parts\s+list|item\s+no\.?|exploded)\b", full_text, re.IGNORECASE))
    )

    drawings = page.get_drawings() or []
    rects: List[Tuple[float, float, float, float]] = []
    all_line_items: List[Tuple[float, float, float, float, float, str]] = []  # (x1,y1,x2,y2,width,dash_kind)
    item_widths: List[Tuple[float, float, float, str]] = []  # (width, mx, my, dash_kind) one vote per item

    # Phase 10: geometric arrowhead/terminator detection (filled+stroked
    # triangles, merged-path subpath triangles, dots; glyph outlines rejected).
    from app.services.arrowhead_detector import detect_arrowheads, detect_tick_terminators
    arrowheads: List[Dict[str, Any]] = detect_arrowheads(drawings)
    _arrow_tips = [(a["tip"][0], a["tip"][1]) for a in arrowheads]
    # Grid over arrow tips for the per-drawing rect query below
    # (Phase 15 round 7 performance: the linear any() scan over all
    # tips for every small dark path was O(drawings x tips) --
    # 3.4M iterations on a dense tessellated sheet.  Same boolean,
    # candidates restricted to grid cells the rect overlaps.)
    _tip_cell = 16.0
    _tip_grid: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
    for _tx, _ty in _arrow_tips:
        _tip_grid.setdefault((int(math.floor(_tx / _tip_cell)),
                              int(math.floor(_ty / _tip_cell))),
                             []).append((_tx, _ty))

    def _tip_in_rect(rx0: float, ry0: float,
                     rx1: float, ry1: float) -> bool:
        for _gx in range(int(math.floor(rx0 / _tip_cell)),
                         int(math.floor(rx1 / _tip_cell)) + 1):
            for _gy in range(int(math.floor(ry0 / _tip_cell)),
                             int(math.floor(ry1 / _tip_cell)) + 1):
                for _tx, _ty in _tip_grid.get((_gx, _gy), []):
                    if rx0 <= _tx <= rx1 and ry0 <= _ty <= ry1:
                        return True
        return False

    curve_circles: List[Dict[str, float]] = []

    for dr in drawings:
        sw = float(dr.get("width") or 0.0)
        dk = _dash_kind(dr.get("dashes"))
        fill = dr.get("fill")
        stroke = dr.get("color")
        items = dr.get("items") or []
        drect = dr.get("rect")

        # Small dark-filled paths that produced an arrowhead/dot are
        # annotation terminators, not part geometry.
        if _is_dark_color(fill) and drect is not None and len(items) <= 8 \
                and max(float(drect.width), float(drect.height)) <= 34.0:
            if _tip_in_rect(float(drect.x0) - 1, float(drect.y0) - 1,
                            float(drect.x1) + 1, float(drect.y1) + 1):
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
            # One stroke-width vote per original item (bezier sampling
            # below expands one curve into 8 segments and must not
            # outweigh real line items in the width statistics).
            if sw > 0.05:
                _p = it[1]
                if hasattr(_p, "x0"):
                    item_widths.append((sw, 0.5 * (float(_p.x0) + float(_p.x1)),
                                        0.5 * (float(_p.y0) + float(_p.y1)), dk))
                elif hasattr(_p, "x"):
                    item_widths.append((sw, float(_p.x), float(_p.y), dk))
            if it[0] == "re":
                r = it[1]
                rx0, ry0, rx1, ry1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
                rects.append((rx0, ry0, rx1, ry1))
                all_line_items.append((rx0, ry0, rx1, ry0, sw, dk))
                all_line_items.append((rx1, ry0, rx1, ry1, sw, dk))
                all_line_items.append((rx1, ry1, rx0, ry1, sw, dk))
                all_line_items.append((rx0, ry1, rx0, ry0, sw, dk))
            elif it[0] == "qu":
                q = it[1]
                qpts = [(float(p.x), float(p.y)) for p in (q.ul, q.ur, q.lr, q.ll)]
                for qa, qb in zip(qpts, qpts[1:] + qpts[:1]):
                    all_line_items.append((qa[0], qa[1], qb[0], qb[1], sw, dk))
            elif it[0] == "l":
                all_line_items.append((float(it[1].x), float(it[1].y), float(it[2].x), float(it[2].y), sw, dk))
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
                    all_line_items.append((prev[0], prev[1], x, y, sw, dk))
                    prev = (x, y)

    # Raster line-art views must be read while the document is open;
    # they are only promoted into `views` below when vector strokes
    # yield no substantive orthographic view (see end of function).
    raster_image_views = _raster_line_art_views(page, pw, ph)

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
    # Thresholds hoisted (Phase 15 round 7 performance; identical
    # float values, computed once instead of per line).
    _border_long = max(pw, ph) * 0.45
    _ph07, _ph93 = ph * 0.07, ph * 0.93
    _pw07, _pw93 = pw * 0.07, pw * 0.93
    _pw04, _pw96 = pw * 0.04, pw * 0.96
    _ph04, _ph96 = ph * 0.04, ph * 0.96

    def _is_border_line(x1: float, y1: float, x2: float, y2: float) -> bool:
        if frame_rects and _is_frame_rect_edge(x1, y1, x2, y2):
            return True
        ln = math.hypot(x2 - x1, y2 - y1)
        if ln > _border_long:
            if abs(y1 - y2) < 1.5 and (y1 < _ph07 or y1 > _ph93):
                return True
            if abs(x1 - x2) < 1.5 and (x1 < _pw07 or x1 > _pw93):
                return True
        # Short margin tick marks (zone dividers)
        if ln < 24.0 and (max(x1, x2) < _pw04 or min(x1, x2) > _pw96 or max(y1, y2) < _ph04 or min(y1, y2) > _ph96):
            return True
        return False

    _candidate_lines = [
        ln for ln in all_line_items
        if not _is_border_line(ln[0], ln[1], ln[2], ln[3])
        # Catalog-crop neighbour geometry lives off-page; a segment
        # whose midpoint is outside the page rect is not this sheet.
        and _on_page(0.5 * (ln[0] + ln[2]), 0.5 * (ln[1] + ln[3]),
                     0.5 * (ln[0] + ln[2]), 0.5 * (ln[1] + ln[3]))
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

    # Automatic thick vs thin stroke-width threshold. Width statistics
    # use one vote per original PDF item: bezier sampling expands one
    # curve into 8 segments, and segment-weighted percentiles let
    # annotation curves outvote the (few, long) geometry strokes on
    # catalog crops, collapsing the threshold onto the annotation
    # class so every dimension line clusters as "geometry".
    _item_ws = [w for w, mx, my, dk in item_widths
                if dk != "center" and _on_page(mx, my, mx, my)
                and not _point_in_any(mx, my, excluded_boxes)]
    if len(_item_ws) < 8:
        _item_ws = [ln[4] for ln in work_lines if ln[4] > 0.05]
    sw_vals = sorted(set(round(ln[4], 2) for ln in work_lines if ln[4] > 0.05))
    if len(sw_vals) >= 2 and _item_ws:
        thick_thresh = max(sw_vals[0] * 1.25,
                           float(np.percentile(_item_ws, 55)))
        # Only an (almost) empty thick class justifies lowering the
        # threshold; a small-but-real geometry class on a catalog crop
        # (few thick outlines, hundreds of thin dims) must stay thick.
        # The stroke-class fallback below handles the case where the
        # thick class forms no substantive view.
        thick_try = [ln for ln in work_lines
                     if ln[4] >= thick_thresh - 0.01 and ln[5] != "center"]
        if len(thick_try) < 8:
            thick_thresh = float(np.percentile(_item_ws, 35))
        # Pollution guard: a substantial class at >=1.8x the threshold
        # means the threshold sits inside the annotation classes
        # (e.g. widths 0.15/0.25/0.5 with geometry at 0.5). Split the
        # width classes by Otsu on log-width instead. A tiny heavy
        # class (title symbol) does not trigger this.
        _counts: Dict[float, int] = {}
        for w in _item_ws:
            _counts[round(w, 3)] = _counts.get(round(w, 3), 0) + 1
        _heavy = sum(n for w, n in _counts.items()
                     if w >= 1.8 * thick_thresh)
        if _heavy >= max(12, 0.15 * len(_item_ws)):
            _ws = sorted(_counts)
            _best = None
            for _i in range(len(_ws) - 1):
                if _ws[_i + 1] / _ws[_i] < 1.25:
                    continue
                _lo, _hi = _ws[:_i + 1], _ws[_i + 1:]
                _nlo = sum(_counts[w] for w in _lo)
                _nhi = len(_item_ws) - _nlo
                if _nhi < 8 or _nhi < 0.02 * len(_item_ws):
                    continue
                _mlo = sum(math.log(w) * _counts[w] for w in _lo) / _nlo
                _mhi = sum(math.log(w) * _counts[w] for w in _hi) / _nhi
                _score = _nlo * _nhi * (_mhi - _mlo) ** 2
                if _best is None or _score > _best[0]:
                    _best = (_score, _ws[_i + 1])
            if _best is not None and _best[1] > thick_thresh:
                thick_thresh = _best[1]
    elif len(sw_vals) == 1:
        thick_thresh = sw_vals[0]
    else:
        thick_thresh = 0.0

    # Center/phantom-dashed strokes are annotation at any weight: they
    # also go to thin_segs (dimension evidence). They stay in the
    # clustering set (a long center line can be the only stroke tying
    # a bent-sheet section strip together) but are stripped from each
    # final view's segment list below when the view survives without
    # them, so they never cross a profile or inflate its bbox.
    # Hidden-dashed strokes stay geometry throughout.
    thick_segs = [(ln[0], ln[1], ln[2], ln[3]) for ln in work_lines
                  if ln[4] >= thick_thresh - 0.01]
    thin_segs = [(ln[0], ln[1], ln[2], ln[3]) for ln in work_lines
                 if ln[4] < thick_thresh - 0.01 or ln[5] == "center"]
    _center_segs = {(round(ln[0], 3), round(ln[1], 3),
                     round(ln[2], 3), round(ln[3], 3))
                    for ln in work_lines if ln[5] == "center"}

    # Filter arrowheads inside excluded zones and off-page neighbour
    # arrowheads on catalog crops (same clipping as words/lines).
    work_arrows = [a for a in arrowheads
                   if _on_page(a["tip"][0], a["tip"][1],
                               a["tip"][0], a["tip"][1])
                   and not _point_in_any(a["tip"][0], a["tip"][1],
                                         excluded_boxes)]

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
        # Scale-aware: on a small catalog crop (page ~145 pt) a real
        # view is ~40 pt; an absolute 60 pt bar would declare the
        # thick geometry class empty and fall back to annotation.
        big = min(60.0, 0.25 * min(pw, ph))
        small = min(12.0, 0.08 * min(pw, ph))
        return any(max(v["w"], v["h"]) >= big
                   and min(v["w"], v["h"]) >= small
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
        # Ruled catalog panel/banner/table frame enclosing prose or a
        # thin-stroke pictorial: furniture, not a view. Without this
        # the panel claims 'front' and the real small elevation is
        # exiled as isometric by position alone.
        # Orthographic alignment guard: a cluster whose x-edges
        # align with another substantive cluster above/below it
        # (or y-edges with one beside it) is a companion elevation
        # of that view, not a ruled panel -- an enclosure front
        # elevation (interior floor/wall lines, view-label words
        # inside the bbox) otherwise matches the table-grid rule.
        _aligned_companion = any(
            o is not v
            and (o.get("circles")
                 or len(o.get("segs") or []) >= 24)
            and ((abs(o["bbox"][0] - bb[0]) <= 3.0
                  and abs(o["bbox"][2] - bb[2]) <= 3.0
                  and (o["bbox"][3] <= bb[1] + 3.0
                       or bb[3] <= o["bbox"][1] + 3.0))
                 or (abs(o["bbox"][1] - bb[1]) <= 3.0
                     and abs(o["bbox"][3] - bb[3]) <= 3.0
                     and (o["bbox"][2] <= bb[0] + 3.0
                          or bb[2] <= o["bbox"][0] + 3.0)))
            for o in raw_views)
        if not _aligned_companion \
                and _is_panel_frame_cluster(v, words, thin_segs):
            excluded_boxes.append({"kind": "panel_frame",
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
                elif not same_x and not same_y and other["cx"] > pw * 0.45 and other["cy"] < ph * 0.65 and not other["circles"] \
                        and _diag_length_frac(other.get("segs") or []) >= 0.35:
                    # Position alone never exiles a view: an H/V
                    # rectangular elevation (turned part side view,
                    # half-section) in the upper right is orthographic
                    # geometry, not an isometric pictorial. Isometric
                    # exclusion requires diagonal-stroke evidence.
                    other["view_type"] = "isometric"
                    excluded_boxes.append({"kind": "isometric_view", "bbox": other["bbox"]})
                elif not same_x and not same_y and aligned_candidates and not other["circles"] and other["w"] * other["h"] > primary["w"] * primary["h"] * 0.6 \
                        and _diag_length_frac(other.get("segs") or []) >= 0.35:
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
                # Two distinct projection-aligned views (front + side
                # of a bent bracket) also have equal height/width and
                # sit side by side — but each is a closed profile.
                # True section halves are open toward the bore gap:
                # dangling leaf endpoints on their facing edges, or
                # section hatching inside. Never merge closed views.
                def _facing_leaves(v: Dict[str, Any], side: int) -> int:
                    deg: Dict[Tuple[float, float], int] = {}
                    for x1, y1, x2, y2 in v.get("segs") or []:
                        for p in ((round(x1, 1), round(y1, 1)),
                                  (round(x2, 1), round(y2, 1))):
                            deg[p] = deg.get(p, 0) + 1
                    edge_x = v["bbox"][2] if side > 0 else v["bbox"][0]
                    return sum(1 for (px, _py), d in deg.items()
                               if d == 1
                               and abs(px - edge_x) <= max(3.0, 0.2 * v["w"]))

                def _hatched(v: Dict[str, Any]) -> bool:
                    bb = v["bbox"]
                    angs: Dict[int, int] = {}
                    for x1, y1, x2, y2 in thin_segs:
                        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                        if not (bb[0] <= mx <= bb[2]
                                and bb[1] <= my <= bb[3]):
                            continue
                        if abs(x1 - x2) < 2.0 or abs(y1 - y2) < 2.0:
                            continue
                        if math.hypot(x2 - x1, y2 - y1) < 4.0:
                            continue
                        k = int(round(math.degrees(
                            math.atan2(y2 - y1, x2 - x1)) % 180.0 / 3.0))
                        angs[k] = angs.get(k, 0) + 1
                    return bool(angs) and max(angs.values()) >= 8

                left, right = (a, b) if a["cx"] <= b["cx"] else (b, a)
                if not ((_facing_leaves(left, +1) >= 2
                         and _facing_leaves(right, -1) >= 2)
                        or (_hatched(left) and _hatched(right))):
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
                       if _on_page(t["tip"][0], t["tip"][1],
                                   t["tip"][0], t["tip"][1])
                       and not _point_in_any(t["tip"][0], t["tip"][1],
                                             excluded_boxes)]

    # ---- Phase 14: profile repair + view evidence -------------------
    # 1) Strip center/phantom strokes from each view's segments when
    #    the view survives without them (bbox recomputed from real
    #    geometry); a strip held together only by center lines keeps
    #    its segments and is tagged instead of destroyed.
    # 2) Bridge dash-scale gaps / merge collinear items so segmented
    #    outlines close (never inventing a corner).
    # 3) Rescue thin strokes that connect two geometry endpoints
    #    inside the view (outline edges drawn at annotation weight);
    #    dimension lines are rejected by arrowhead proximity and by
    #    requiring both ends to land on existing geometry endpoints.
    try:
        from app.services.profile_extractor import bridge_profile_gaps
    except Exception:  # pragma: no cover - cv2-less environment
        bridge_profile_gaps = None  # type: ignore
    _arrow_tips_all = [(a["tip"][0], a["tip"][1]) for a in work_arrows]
    # Grid over arrow tips for thin-stroke rescue proximity checks
    # (Phase 15 round 7 performance; same <=3.0 hypot boolean).
    _tip3_cell = 3.0 * 1.000000001
    _tip3_grid: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
    for _tx, _ty in _arrow_tips_all:
        _tip3_grid.setdefault((int(math.floor(_tx / _tip3_cell)),
                               int(math.floor(_ty / _tip3_cell))),
                              []).append((_tx, _ty))

    def _near_tip(px: float, py: float) -> bool:
        _gx = int(math.floor(px / _tip3_cell))
        _gy = int(math.floor(py / _tip3_cell))
        for _dgx in (-1, 0, 1):
            for _dgy in (-1, 0, 1):
                for _tx, _ty in _tip3_grid.get((_gx + _dgx,
                                                _gy + _dgy), []):
                    if math.hypot(px - _tx, py - _ty) <= 3.0:
                        return True
        return False
    for v in views:
        segs = list(v.get("segs") or [])
        if _center_segs:
            kept = [s for s in segs
                    if (round(s[0], 3), round(s[1], 3),
                        round(s[2], 3), round(s[3], 3)) not in _center_segs]
            if 3 <= len(kept) < len(segs):
                xs = [s[0] for s in kept] + [s[2] for s in kept]
                ys = [s[1] for s in kept] + [s[3] for s in kept]
                nw, nh = max(xs) - min(xs), max(ys) - min(ys)
                if nw >= 0.6 * v["w"] and nh >= 0.6 * v["h"]:
                    v["center_segs_removed"] = len(segs) - len(kept)
                    segs = kept
                    v["bbox"] = [round(min(xs), 2), round(min(ys), 2),
                                 round(max(xs), 2), round(max(ys), 2)]
                    v["w"] = round(nw, 2)
                    v["h"] = round(nh, 2)
                    v["cx"] = round(0.5 * (min(xs) + max(xs)), 2)
                    v["cy"] = round(0.5 * (min(ys) + max(ys)), 2)
            elif len(kept) < len(segs):
                v["centerline_held_strip"] = True
        # Thin-stroke rescue (before bridging so rescued edges merge).
        bb = v["bbox"]
        endpoints = [(s[0], s[1]) for s in segs] + [(s[2], s[3]) for s in segs]
        rescued: List[Tuple[float, float, float, float]] = []
        if endpoints and max(v["w"], v["h"]) >= 25.0:
            # Grid over view endpoints (Phase 15 round 7
            # performance: linear any() over all endpoints per
            # thin segment was O(thin x endpoints) -- 4.2M hypot
            # calls on a dense tessellated view.  Same <=1.5
            # hypot boolean, grid candidates only.)
            _ep_cell = 1.5 * 1.000000001
            _ep_grid: Dict[Tuple[int, int],
                           List[Tuple[float, float]]] = {}
            for _ex, _ey in endpoints:
                _ep_grid.setdefault(
                    (int(math.floor(_ex / _ep_cell)),
                     int(math.floor(_ey / _ep_cell))),
                    []).append((_ex, _ey))

            def _near_endpoint(px: float, py: float) -> bool:
                _gx = int(math.floor(px / _ep_cell))
                _gy = int(math.floor(py / _ep_cell))
                for _dgx in (-1, 0, 1):
                    for _dgy in (-1, 0, 1):
                        for _ex, _ey in _ep_grid.get(
                                (_gx + _dgx, _gy + _dgy), []):
                            if math.hypot(px - _ex, py - _ey) <= 1.5:
                                return True
                return False
            for x1, y1, x2, y2 in thin_segs:
                if math.hypot(x2 - x1, y2 - y1) < 3.0:
                    continue
                if not (bb[0] - 1.0 <= x1 <= bb[2] + 1.0
                        and bb[0] - 1.0 <= x2 <= bb[2] + 1.0
                        and bb[1] - 1.0 <= y1 <= bb[3] + 1.0
                        and bb[1] - 1.0 <= y2 <= bb[3] + 1.0):
                    continue
                if _near_tip(x1, y1) or _near_tip(x2, y2):
                    continue
                if _near_endpoint(x1, y1) and _near_endpoint(x2, y2):
                    rescued.append((x1, y1, x2, y2))
            # A family of parallel diagonals is hatching, not outline.
            if len(rescued) >= 8:
                angs: Dict[int, int] = {}
                for x1, y1, x2, y2 in rescued:
                    if abs(x1 - x2) >= 2.0 and abs(y1 - y2) >= 2.0:
                        k = int(round(math.degrees(
                            math.atan2(y2 - y1, x2 - x1)) % 180.0 / 3.0))
                        angs[k] = angs.get(k, 0) + 1
                if angs and max(angs.values()) >= 8:
                    rescued = []
            rescued = rescued[:24]
        if rescued:
            v["rescued_thin_segs"] = len(rescued)
            segs = segs + rescued
        if bridge_profile_gaps is not None and segs:
            segs, repairs = bridge_profile_gaps(segs, v["w"], v["h"])
            if any(repairs.values()):
                v["profile_repairs"] = repairs
        v["segs"] = segs

    # Hatch / isometric-vs-plan evidence per view. A diagonal-edged
    # plan profile (torque arm, gusset) has circles and/or a
    # projection-aligned companion and its diagonal angles are the
    # part's own; an isometric pictorial clusters edge angles at the
    # iso axes (30/90/150 deg), has no true circles, and aligns with
    # nothing. Evidence is additive; exclusion above already requires
    # no circles + no alignment.
    def _extent_match(a: float, b: float) -> float:
        return max(0.0, 1.0 - abs(a - b) / (0.30 * max(a, b, 1.0)))

    def _pair_score(a: Dict[str, Any], b: Dict[str, Any]) -> float:
        """Projection-consistency of two views (0..1)."""
        scores = []
        # Stacked pair: shared width + centre-x alignment.
        scores.append(0.6 * _extent_match(a["w"], b["w"]) + 0.4 * max(
            0.0, 1.0 - abs(a["cx"] - b["cx"]) / (0.30 * max(a["w"], b["w"], 1.0))))
        # Side-by-side pair: shared height + centre-y alignment.
        scores.append(0.6 * _extent_match(a["h"], b["h"]) + 0.4 * max(
            0.0, 1.0 - abs(a["cy"] - b["cy"]) / (0.30 * max(a["h"], b["h"], 1.0))))
        # Cross pair (top height vs side width).
        scores.append(_extent_match(a["h"], b["w"]))
        scores.append(_extent_match(a["w"], b["h"]))
        return max(scores)

    for v in views:
        bb = v["bbox"]
        angs: Dict[int, int] = {}
        for x1, y1, x2, y2 in thin_segs:
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if bb[0] <= mx <= bb[2] and bb[1] <= my <= bb[3] \
                    and abs(x1 - x2) >= 2.0 and abs(y1 - y2) >= 2.0 \
                    and math.hypot(x2 - x1, y2 - y1) >= 4.0:
                k = int(round(math.degrees(
                    math.atan2(y2 - y1, x2 - x1)) % 180.0 / 3.0))
                angs[k] = angs.get(k, 0) + 1
        v["has_hatching"] = bool(angs) and max(angs.values()) >= 8
        # Iso-axis angle clustering over long diagonal geometry.
        diag_len = iso_len = 0.0
        for x1, y1, x2, y2 in v.get("segs") or []:
            ln = math.hypot(x2 - x1, y2 - y1)
            if ln < 8.0 or abs(x1 - x2) < 0.35 or abs(y1 - y2) < 0.35:
                continue
            diag_len += ln
            ang = math.degrees(math.atan2(abs(y2 - y1), abs(x2 - x1)))
            if min(abs(ang - 30.0), abs(ang - 60.0)) <= 4.0:
                iso_len += ln
        v["iso_axis_diag_frac"] = round(iso_len / diag_len, 3) \
            if diag_len > 0 else 0.0
        v["diag_length_frac"] = round(
            _diag_length_frac(v.get("segs") or []), 3)
        best_pair = max((_pair_score(v, o) for o in views if o is not v),
                        default=0.0)
        v["best_pair_score"] = round(best_pair, 3)
        v["plan_profile_likely"] = bool(
            v.get("circles") or best_pair >= 0.75
            or v["iso_axis_diag_frac"] < 0.6)
        v["isometric_suspect"] = bool(
            not v.get("circles") and best_pair < 0.5
            and v["diag_length_frac"] >= 0.5
            and v["iso_axis_diag_frac"] >= 0.6)
        # Elevation companion: front/side/section sharing an extent
        # with another standard view (section views included — a
        # hatched section aligned with the face view IS the elevation
        # evidence for thickness/steps).
        v["is_elevation"] = bool(
            v.get("view_type") in ("front", "side", "section")
            and best_pair >= 0.75)
        # Circular face: a centred circle spanning (nearly) the whole
        # view is the closed outer profile of a turned part's end
        # view — profile extractors that drop circle tessellation see
        # only bore/slit lines and report "not closed", so expose the
        # circle as the closure evidence. An end view pairs with an
        # elevation companion sharing its diameter extent; the
        # elevation (not this view) carries length/steps.
        _circ = None
        for c in v.get("circles") or []:
            d = float(c.get("diameter") or 2.0 * float(c.get("radius") or 0.0))
            if d >= 0.8 * min(v["w"], v["h"]) \
                    and abs(float(c["cx"]) - v["cx"]) <= 0.12 * v["w"] \
                    and abs(float(c["cy"]) - v["cy"]) <= 0.12 * v["h"]:
                if _circ is None or d > _circ["diameter_pt"]:
                    _circ = {"diameter_pt": round(d, 2),
                             "cx": round(float(c["cx"]), 2),
                             "cy": round(float(c["cy"]), 2)}
        v["circular_face"] = _circ
        v["end_view_likely"] = bool(_circ and best_pair >= 0.75
                                    and not v["is_elevation"])

    # Unlabeled hatched view aligned with a standard view is a section
    # (catalog crops carry no view labels; hatching is the tell).
    for v in views:
        if v.get("view_type") in (None, "detail") \
                and v.get("classification_source") != "explicit_label" \
                and v.get("has_hatching") \
                and v.get("best_pair_score", 0.0) >= 0.75 \
                and max(v["w"], v["h"]) >= 25.0:
            v["view_type"] = "section"
            v["classification_source"] = "hatching_alignment"
            v["is_elevation"] = True

    # A detail that projection-matches both companions (width =
    # front width, height = side width) is the missing top view on an
    # unlabeled catalog crop, not a detail.
    if not any(v.get("view_type") == "top" for v in views):
        _front = next((v for v in views if v.get("view_type") == "front"),
                      None)
        _side = next((v for v in views if v.get("view_type") == "side"),
                     None)
        for v in views:
            if v.get("view_type") in (None, "detail") \
                    and v.get("classification_source") != "explicit_label" \
                    and max(v["w"], v["h"]) >= 20.0 \
                    and v.get("best_pair_score", 0.0) >= 0.9 \
                    and ((_front is not None
                          and abs(v["w"] - _front["w"])
                          <= 0.08 * max(v["w"], _front["w"])
                          and abs(v["cx"] - _front["cx"])
                          <= 0.15 * max(v["w"], _front["w"]))
                         or (_side is not None
                             and abs(v["h"] - _side["w"])
                             <= 0.08 * max(v["h"], _side["w"]))):
                v["view_type"] = "top"
                v["classification_source"] = "projection_pairing"
                break

    # Pairing consistency is exposed per view (best_pair_score /
    # is_elevation) rather than relabeling here: top/front scores are
    # near-symmetric, so permutation relabeling swaps correct labels
    # as often as it fixes wrong ones. Mismatched pairings are
    # prevented upstream (closed views never merge as section halves;
    # annotation-weight strokes never cluster as geometry).

    # Raster line-art promotion: when vector strokes yield no
    # substantive orthographic view (only a logo/lettering strip or
    # nothing), the embedded line drawing IS the view evidence.
    # Promote it so builders/reporting name the real drawing instead
    # of a logo, and demote shallow lettering strips holding a
    # standard view type. Sheets with real vector views keep raster
    # images as additive evidence only (photos/pictorials must not
    # compete with segmented geometry).
    def _substantive_vector_view(v: Dict[str, Any]) -> bool:
        return bool(v.get("segs")) and v["w"] >= 35.0 \
            and v["h"] >= 25.0 \
            and v.get("view_type") in ("top", "front", "side",
                                       "section", "detail")

    if raster_image_views and not any(
            _substantive_vector_view(v) for v in views):
        for v in views:
            if v.get("view_type") in ("top", "front", "side") \
                    and (v["h"] < 25.0 or v["w"] < 35.0):
                v["view_type"] = "detail"
                v["classification_source"] = "lettering_strip_demoted"
        # A raster image split into projection-aligned front/side
        # ink groups promotes as those two views (tight geometry
        # bboxes), not as one annotation-inflated detail view.
        for _rv in raster_image_views:
            _subs = _rv.get("raster_subviews") or []
            if len(_subs) >= 2:
                for _sv in _subs:
                    _sv = dict(_sv)
                    _sv["image_xref"] = _rv.get("image_xref")
                    _sv["parent_image_bbox"] = _rv.get("bbox")
                    views.append(_sv)
            else:
                views.append(_rv)

    # Dual-unit dimension evidence + primary-unit resolution. When
    # stacked/slash pairs consistently list mm first, the sheet is
    # mm-primary even if inch marks dominate the text evidence.
    dual_unit_dims = _dual_unit_dims(words)
    if len(dual_unit_dims) >= 3:
        _mm_first = sum(1 for d in dual_unit_dims if d["primary"] == "mm")
        _in_first = len(dual_unit_dims) - _mm_first
        if _mm_first >= 3 and _mm_first >= 0.7 * len(dual_unit_dims) \
                and not units_explicit:
            # Consistent mm-first dual listing also proves the unit
            # when it already resolved to mm non-explicitly.
            units, units_explicit = "mm", True
        elif _in_first >= 3 and _in_first >= 0.7 * len(dual_unit_dims) \
                and not units_explicit:
            units, units_explicit = "in", True

    scale_annotations = _attach_scale_annotations(views, words)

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
        # Phase 14 additive evidence: dual-unit pairs (mm primary)
        # with word bboxes for scale-span binding downstream.
        "dual_unit_dims": dual_unit_dims,
        # Phase 15 additive evidence: sheet/detail/section scale
        # annotations; detail views also carry scale_factor.
        "scale_annotations": scale_annotations,
        # Embedded raster line drawings (promoted into views only
        # when no substantive vector view exists; see above).
        "raster_image_views": raster_image_views,
    }
