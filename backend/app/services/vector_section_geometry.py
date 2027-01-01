"""Phase 20 — vector section geometry for extractable-text (cad_pdf) sheets.

Diagnosis (Phase 19): routed diameter evidence fires the ring candidate
on extractable-text sheets, but ``analyze_drawing_blind`` hands the
section datum binding an empty geometry dict for cad_pdf sheets
(no lines/circles/texts), so binding can never measure the section and
routed candidates end at the ordering fallback's precise question.
Dad's outline-text sheet binds because the raster path supplies
measured lines in preview px.

This module extracts the same evidence class from vector PDF paths:
profile edges (thick strokes), hidden edges (uniform dash), centre /
axis lines (long-short dash), hatch regions (thin diagonal families),
dimension/extension/leader strokes (thin, excluded downstream), and
bezier circles, converted from PDF points to preview px at the same
zoom the view-bounds map uses.  Stroke classification reuses the
segmenter's thick-stroke threshold and dash classifier, so geometry
and annotation split exactly as view segmentation split them.
Scale is not asserted here: section binding calibrates px-per-mm
from the bound outer diameter and rejects axial callouts whose
implied scale disagrees by >4% (existing gate, unchanged).
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

MAX_LINES = 30000


def _dash_kind(dashes: Any) -> str:
    """Same classification as sheet_segmenter._dash_kind."""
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


def _is_dark(color: Any) -> bool:
    if color is None:
        return False
    try:
        return min(float(c) for c in color) < 0.85
    except (TypeError, ValueError):
        return False


def extract_vector_geometry(pdf_path, page_index: int = 0,
                            sheet: Optional[Dict[str, Any]] = None,
                            zoom: float = 2.0) -> Dict[str, Any]:
    """Return geometry dict in preview px: lines/circles/texts/counts.

    ``sheet`` is the segmenter result for the same page (thick-stroke
    threshold, excluded furniture boxes, words, curve circles); when
    omitted it is segmented here.  Line ``line_type`` values match
    section_datum_binding's vocabulary: "" profile, "hidden",
    "center", "hatch", "dim" (dimension/extension/leader annotation).
    """
    import fitz

    if sheet is None:
        from app.services.sheet_segmenter import segment_pdf_sheet
        sheet = segment_pdf_sheet(Path(pdf_path), page_index=page_index)
    thresh = float(sheet.get("thick_stroke_thresh_pt") or 0.0)
    excluded = [b.get("bbox") for b in (sheet.get("excluded_boxes") or [])
                if isinstance(b, dict) and b.get("bbox")]

    def _excluded(mx: float, my: float) -> bool:
        return any(bb[0] <= mx <= bb[2] and bb[1] <= my <= bb[3]
                   for bb in excluded if len(bb) >= 4)

    doc = fitz.open(str(pdf_path))
    try:
        page = doc[max(0, min(int(page_index), len(doc) - 1))]
        drawings = page.get_drawings() or []
        pw, ph = float(page.rect.width), float(page.rect.height)
    finally:
        doc.close()

    lines: List[Dict[str, Any]] = []
    counts = {"profile": 0, "hidden": 0, "center": 0, "hatch": 0,
              "dim": 0, "circles": 0}

    def _add(x1, y1, x2, y2, line_type, width):
        if len(lines) >= MAX_LINES:
            return
        if math.hypot(x2 - x1, y2 - y1) < 0.75:
            return
        if _excluded(0.5 * (x1 + x2), 0.5 * (y1 + y2)):
            return
        lines.append({
            "x1": round(x1 * zoom, 2), "y1": round(y1 * zoom, 2),
            "x2": round(x2 * zoom, 2), "y2": round(y2 * zoom, 2),
            "length": round(math.hypot(x2 - x1, y2 - y1) * zoom, 2),
            "line_type": line_type,
            "width_pt": round(float(width or 0.0), 3),
            "source": "vector_pdf_paths",
        })
        counts[line_type or "profile"] = \
            counts.get(line_type or "profile", 0) + 1

    for dr in drawings:
        stroke = dr.get("color")
        if not _is_dark(stroke):
            continue  # filled glyphs/solids/white backgrounds: not lines
        width = float(dr.get("width") or 0.0)
        dash = _dash_kind(dr.get("dashes"))
        thick = width >= thresh - 0.01 if thresh > 0 else True
        for it in dr.get("items") or []:
            kind = it[0]
            segs = []
            if kind == "l" and len(it) >= 3:
                segs = [(it[1].x, it[1].y, it[2].x, it[2].y)]
            elif kind == "re" and len(it) >= 2:
                r = it[1]
                segs = [(r.x0, r.y0, r.x1, r.y0), (r.x1, r.y0, r.x1, r.y1),
                        (r.x1, r.y1, r.x0, r.y1), (r.x0, r.y1, r.x0, r.y0)]
            elif kind == "c" and len(it) >= 5:
                # Sample the cubic; square closed curve sets are also
                # reported as exact circles below, and their sampled
                # chords are diagonal/short so they cannot pose as
                # profile walls in section measurement.
                pts = [it[1], it[2], it[3], it[4]]
                prev = pts[0]
                for i in range(1, 9):
                    t = i / 8.0
                    mt = 1.0 - t
                    x = (mt**3 * pts[0].x + 3 * mt * mt * t * pts[1].x
                         + 3 * mt * t * t * pts[2].x + t**3 * pts[3].x)
                    y = (mt**3 * pts[0].y + 3 * mt * mt * t * pts[1].y
                         + 3 * mt * t * t * pts[2].y + t**3 * pts[3].y)
                    segs.append((prev.x, prev.y, x, y))
                    prev = type(pts[0])(x, y)
            for x1, y1, x2, y2 in segs:
                if dash == "center":
                    lt = "center"
                elif dash == "hidden":
                    lt = "hidden"  # real edge at any weight
                elif thick:
                    lt = ""
                elif abs(x2 - x1) >= 2.0 and abs(y2 - y1) >= 2.0:
                    ang = math.degrees(math.atan2(abs(y2 - y1),
                                                  abs(x2 - x1)))
                    lt = "hatch" if 15.0 <= ang <= 75.0 else "dim"
                else:
                    lt = "dim"
                _add(float(x1), float(y1), float(x2), float(y2), lt, width)

    circles = []
    for c in sheet.get("curve_circles") or []:
        circles.append({
            "cx": round(float(c["cx"]) * zoom, 2),
            "cy": round(float(c["cy"]) * zoom, 2),
            "radius": round(float(c["radius"]) * zoom, 2),
            "source": "vector_bezier_circle",
        })
    for v in sheet.get("views") or []:
        for c in v.get("circles") or []:
            if isinstance(c, dict) and c.get("cx") is not None:
                circles.append({
                    "cx": round(float(c["cx"]) * zoom, 2),
                    "cy": round(float(c["cy"]) * zoom, 2),
                    "radius": round(float(c.get("radius")
                                          or c.get("r") or 0.0) * zoom, 2),
                    "source": "vector_view_circle",
                })
    # Dedupe concentric duplicates from both sources.
    uniq = []
    for c in circles:
        if c["radius"] <= 0:
            continue
        if any(math.hypot(c["cx"] - u["cx"], c["cy"] - u["cy"]) <= 3.0
               and abs(c["radius"] - u["radius"]) <= 3.0 for u in uniq):
            continue
        uniq.append(c)
    counts["circles"] = len(uniq)

    texts = [{"text": str(w[4]),
              "x": round(0.5 * (float(w[0]) + float(w[2])) * zoom, 1),
              "y": round(0.5 * (float(w[1]) + float(w[3])) * zoom, 1)}
             for w in (sheet.get("words") or []) if len(w) >= 5]

    # Segmented view bounds in preview px for every view type (the
    # pipeline vb map only carries front/top/side; section/detail
    # strips need their own bounds for datum binding).
    view_bounds_px: Dict[str, Any] = {}
    for v in sheet.get("views") or []:
        vt = v.get("view_type")
        bb = v.get("bbox")
        if not vt or not bb or len(bb) < 4 or vt in view_bounds_px:
            continue
        view_bounds_px[vt] = {
            "x": round(float(bb[0]) * zoom, 1),
            "y": round(float(bb[1]) * zoom, 1),
            "w": round((float(bb[2]) - float(bb[0])) * zoom, 1),
            "h": round((float(bb[3]) - float(bb[1])) * zoom, 1),
        }
    return {
        "source_type": "pdf",
        "view_bounds_px": view_bounds_px,
        "lines": lines,
        "circles": uniq,
        "texts": texts,
        "counts": counts,
        "thick_stroke_thresh_pt": thresh,
        "page_width_pt": pw, "page_height_pt": ph,
        "zoom_px_per_pt": zoom,
        "hatch_present": counts.get("hatch", 0) >= 8,
        "centerline_count": counts.get("center", 0),
    }
