"""Genuine, General-Purpose, Zero-Hardcode Blind 2D-to-3D CAD Reconstructor.

Accepts ONLY a drawing file path (.dxf, .svg, .png, .jpg, .jpeg, .pdf) — NEVER receives
ground-truth CAD specifications, component names, or benchmark dimensions!

Pipeline:
1. Parse vector geometry (DXF/SVG) or raster CV + OCR (PNG/JPG/PDF).
2. Cluster entities into orthographic/sectional views (FRONT, TOP, SIDE, SECTION).
3. Detect true mechanical features (outer envelopes, stepped revolved profiles, concentric bores,
   through/blind holes, bolt circles, obround slots, rectangular pockets, L/stepped profiles,
   mounting bases, ribs, fillets, chamfers).
4. Build an explicit Feature-to-Dimension Association Graph (feature_dim_graph).
5. Flag missing critical dimensions / ambiguities honestly (returns NEEDS CLARIFICATION).
6. Build genuine editable OpenCASCADE B-Rep solid via build123d (extrude, revolve, boolean cuts,
   fillet, chamfer, circular patterns) + run discrepancy-driven correction loop.
"""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.schemas import ParametricModelSpec
from app.services.feature_dim_graph import build_feature_dim_graph

logger = logging.getLogger(__name__)


def _to_mm(v: float, unit: str = "mm") -> float:
    return float(v) * 25.4 if str(unit).lower() == "in" else float(v)


# Phase 12: vector-vs-raster sheet routing. A CAD-exported sheet often embeds
# a shaded isometric render (or a full-page background image) alongside real
# vector views + extractable dimension text. Raster part-isolation on the
# rendered preview then mistakes the iso view for a second part and blocks
# reconstruction. When extractable vector evidence is strong, the vector
# sheet is authoritative and raster isolation must never run; genuine scans
# (near-zero vector primitives, no extractable dim labels) keep it.
_DIM_LABEL_RE = re.compile(r'^[⌀ØøRr]?-?\d+(?:[.,]\d+)?(?:mm|in|"|°)?$')


def _sheet_routing_evidence(
    prep: Dict[str, Any], drawing_path: Path, page_index: int = 0
) -> Dict[str, Any]:
    """Generic routing evidence for a PDF sheet (no vendor/filename cues).

    vector_primitives: extracted vector path items (lines+rects+circles).
    dim_labels: extractable text tokens that parse as dimension values.
    image_coverage_ratio: embedded-image area / page area (iso renders and
    background images inflate this, so it only gates the moderate tier).
    """
    primitives = (
        len(prep.get("pdf_vector_lines") or [])
        + len(prep.get("pdf_vector_rects") or [])
        + len(prep.get("pdf_vector_circles") or [])
    )
    dim_labels = sum(
        1
        for t in prep.get("texts") or []
        if _DIM_LABEL_RE.match(str(t.get("text", "")).strip().strip("()[]"))
    )
    coverage: Optional[float] = None
    try:
        import fitz

        doc = fitz.open(str(drawing_path))
        try:
            page = doc[min(max(page_index, 0), len(doc) - 1)]
            page_area = float(page.rect.width * page.rect.height)
            if page_area > 0:
                img_area = sum(
                    max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
                    for b in (info.get("bbox") or (0, 0, 0, 0) for info in page.get_image_info())
                )
                coverage = round(min(img_area / page_area, 1.0), 4)
        finally:
            doc.close()
    except Exception:
        coverage = None
    # Strong tier: dense vector geometry + real dim text — authoritative no
    # matter how much of the page an embedded render/background covers.
    # Moderate tier: sparser vector sheet, trusted only when images do not
    # dominate the page (a scan with a vector border/title block stays raster).
    strong = primitives >= 100 and dim_labels >= 5
    moderate = (
        primitives >= 25
        and dim_labels >= 5
        and coverage is not None
        and coverage < 0.5
    )
    return {
        "vector_primitives": primitives,
        "dim_labels": dim_labels,
        "image_coverage_ratio": coverage,
        "vector_authoritative": bool(strong or moderate),
        "tier": "strong" if strong else ("moderate" if moderate else "raster"),
    }


# ---------------------------------------------------------------------------
# Phase 12 round 2: wire bound dimension spans into multiview envelope
# tagging. The bound-span tier in multiview_engine needs extracted_dims
# carrying span_px/axis/view_type, but the multiview path historically
# received only unbound text dims: CAD vector PDFs with >=2 detected
# arrowheads take the vector_pdf_reconstructor path, and sheets whose
# terminators are not detected (thin stroked triangles, ordinate dims)
# fell through to multiview with no spans at all. The helpers below bind
# dimension labels to their dimension lines generically from vector
# geometry already in the pipeline (sheet_segmenter words/views/excluded
# boxes, dim_line_parser linear_dims, prep vector lines), plus ordinate
# (datum-coordinate) dimensions, and merge them into extracted_dims
# deduped against the text dims. Gates are untouched: multiview still
# cross-checks bound scales at +-0.5% and leaves ambiguous roles untagged.
# ---------------------------------------------------------------------------

_BOUND_WORD_RE = re.compile(
    r"^\(?\[?(\d+(?:\.\d+)?|\.\d+|\d+/\d+)\s*(mm|in|\")?\]?\)?$", re.IGNORECASE)
_BARE_NUM_RE = re.compile(r"^(\d+(?:\.\d+)?|\.\d+)$")


def _point_in_boxes(x: float, y: float, boxes: List[Dict[str, Any]]) -> bool:
    for b in boxes or []:
        bb = b.get("bbox") or []
        if len(bb) == 4 and bb[0] <= x <= bb[2] and bb[1] <= y <= bb[3]:
            return True
    return False


def _merge_bound_dims(dims: List[Dict[str, Any]],
                      bound: List[Dict[str, Any]]) -> int:
    """Merge bound-span entries into dims, deduped vs existing text dims.

    A bound entry matching an existing dim (same raw_text, value agreeing
    in mm within 0.6%) attaches its span/axis/view_type to that dim
    instead of duplicating it; unmatched entries are appended. Returns
    the number of bound entries merged.
    """
    merged = 0
    for entry in bound:
        entry_mm = _to_mm(float(entry["value"]), entry.get("unit", "mm"))
        target = None
        for d in dims:
            if d.get("span_px") or d.get("measured_span_pt"):
                continue
            if str(d.get("raw_text") or "").strip() != str(entry.get("raw_text") or "").strip():
                continue
            try:
                d_mm = _to_mm(float(d["value"]), d.get("unit", "mm"))
            except (TypeError, ValueError, KeyError):
                continue
            if abs(d_mm - entry_mm) <= max(0.05, 0.006 * entry_mm):
                target = d
                break
        if target is None:
            # Same bound line already present (e.g. dual-unit partner or a
            # second parse of the same label): do not duplicate.
            dup = any(
                d.get("span_px") and d.get("axis") == entry.get("axis")
                and abs(float(d.get("span_px") or 0) - float(entry.get("span_px") or 0)) <= 1.0
                and abs(_to_mm(float(d.get("value", 0)), d.get("unit", "mm")) - entry_mm)
                <= max(0.05, 0.006 * entry_mm)
                for d in dims)
            if dup:
                continue
            target = {
                "id": f"bound_{len(dims) + 1}",
                "label": entry.get("raw_text") or "bound dimension",
                "kind": entry.get("kind") or "unknown",
                "value": float(entry["value"]),
                "unit": entry.get("unit", "mm"),
                "raw_text": entry.get("raw_text") or "",
                "source": entry.get("source") or "bound_dim_line",
                "confidence": float(entry.get("confidence") or 0.85),
                "verified": False,
                "notes": entry.get("notes") or "Bound to dimension line span.",
            }
            dims.append(target)
        for key in ("span_px", "measured_span_pt", "axis", "view_type",
                    "tip1", "tip2", "line_bbox"):
            if entry.get(key) is not None:
                target[key] = entry[key]
        target["bound_source"] = entry.get("source") or "bound_dim_line"
        merged += 1
    return merged


def _guard_title_seed_dims(dims: List[Dict[str, Any]],
                           texts: List[Dict[str, Any]],
                           excluded_boxes: List[Dict[str, Any]]) -> List[str]:
    """Stop title/notes numbers seeding the envelope (the 303 mm seed).

    A bare number (no unit suffix), parenthesized reference, year, or
    hyphenated part-number range whose every text occurrence sits inside
    a sheet excluded zone (title block / general notes / footer / table /
    isometric) is not a drawing dimension: it stays in the dim list for
    audit but at sub-candidate confidence so envelope tagging never seeds
    length/width/height from it. Explicit-unit dims and bound-span dims
    are never guarded (notes do carry real specs like a thickness callout,
    and a bound span is geometric proof). A hyphenated pair with a large
    ratio and no unit is a part number, not a tolerance range, wherever
    it sits.
    """
    guarded: List[str] = []
    positions: Dict[str, List[Tuple[float, float]]] = {}
    for t in texts or []:
        try:
            positions.setdefault(str(t.get("text", "")).strip(), []).append(
                (float(t["x"]), float(t["y"])))
        except (TypeError, ValueError, KeyError):
            continue
    for d in dims:
        if d.get("span_px") or d.get("measured_span_pt"):
            continue
        raw = str(d.get("raw_text") or "").strip()
        if not raw or d.get("kind") not in (None, "unknown", "linear"):
            continue
        reason = None
        m_range = re.fullmatch(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)", raw)
        if m_range and float(m_range.group(1)) > 0:
            lo, hi = sorted((float(m_range.group(1)), float(m_range.group(2))))
            if hi / lo > 3.0:
                reason = "hyphenated part-number-like token, not a dimension range"
        if reason is None and not re.search(r"(mm|in|\"|°)\s*[\]\)]?$", raw, re.IGNORECASE):
            occ = positions.get(raw) or []
            if occ and excluded_boxes and all(
                    _point_in_boxes(x, y, excluded_boxes) for x, y in occ):
                if re.fullmatch(r"\(.*\)", raw):
                    reason = "parenthesized reference number in title/notes zone"
                elif re.fullmatch(r"(19|20)\d\d", raw):
                    reason = "title-block year/date number"
                elif _BARE_NUM_RE.match(raw.strip("()[]")):
                    reason = "bare number in title/notes zone, no dimension line"
        if reason:
            d["confidence"] = min(float(d.get("confidence", 0.88)), 0.40)
            d["notes"] = (str(d.get("notes") or "") + f" Guarded: {reason}; "
                          "not used for envelope seeding.").strip()
            guarded.append(raw)
    return guarded



_TABLE_CELL_RE = re.compile(
    r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)"
    r"|\d+(?:\.\d+)?\s*[~\-–]\s*\d+(?:\.\d+)?"
    r"|M\d+(?:\.\d+)?(?:\s*[xX×]\s*\d+(?:\.\d+)?)?"
    r"|[A-Z]{2,6}\d{0,4}(?:[-/][A-Z0-9]+)*"
    r"|[—–\-∗*·•]+)$", re.IGNORECASE)


def _guard_table_cell_dims(dims: List[Dict[str, Any]],
                           texts: List[Dict[str, Any]]) -> List[str]:
    """Phase 25: catalog size-table cells are not drawing dimensions.

    A dense aligned grid of short tokens (>=4 rows, >=16 cells, >=3
    columns, majority data cells) is a size/spec table. Bare-number
    and thread dims whose every occurrence sits inside such a grid
    and which carry no dimension-line span are variant-table values:
    they stay in the dim list for audit at sub-candidate confidence
    (never envelope seeds, never unconsumed callouts). The parametric
    variant question / bound callouts still block VERIFIED until a
    variant is selected and modeled. Explicit-unit, diameter, radius
    and span-bound dims are never guarded.
    """
    words = []
    for t in texts or []:
        txt = str(t.get("text", "")).strip()
        if not txt or len(txt) > 16 or " " in txt:
            continue
        try:
            x, y = float(t["x"]), float(t["y"])
        except (TypeError, ValueError, KeyError):
            continue
        words.append({"text": txt, "x": x, "y": y,
                      "data": bool(_TABLE_CELL_RE.match(txt))
                      or bool(re.search(r"\d", txt)
                              and re.search(r"[#?%$!&]", txt))})
    if len(words) < 16:
        return []
    # Row clustering (y tolerance in text-coordinate units).
    rows: List[List[Dict[str, Any]]] = []
    for w in sorted(words, key=lambda w: (w["y"], w["x"])):
        if rows and abs(w["y"] - rows[-1][0]["y"]) <= 4.0:
            rows[-1].append(w)
        else:
            rows.append([w])
    dense = [r for r in rows if len(r) >= 4
             and sum(1 for w in r if w["data"]) >= 0.6 * len(r)]
    if len(dense) < 4:
        return []
    # Cluster dense rows into tables by y-gap + x-range overlap.
    clusters: List[List[List[Dict[str, Any]]]] = []
    for r in dense:
        rx0 = min(w["x"] for w in r)
        rx1 = max(w["x"] for w in r)
        placed = False
        for cl in clusters:
            cy = max(w["y"] for row in cl for w in row)
            cx0 = min(w["x"] for row in cl for w in row)
            cx1 = max(w["x"] for row in cl for w in row)
            overlap = min(cx1, rx1) - max(cx0, rx0)
            if 0 <= r[0]["y"] - cy <= 48.0 and \
                    overlap > 0.35 * max(rx1 - rx0, 1.0):
                cl.append(r)
                placed = True
                break
        if not placed:
            clusters.append([r])
    boxes = []
    for cl in clusters:
        cells = [w for row in cl for w in row]
        if len(cl) < 4 or len(cells) < 16:
            continue
        if sum(1 for w in cells if w["data"]) < 0.6 * len(cells):
            continue
        cols = []
        for x in sorted(w["x"] for w in cells):
            if not cols or x - cols[-1] > 14.0:
                cols.append(x)
        if len(cols) < 3:
            continue
        boxes.append((min(w["x"] for w in cells) - 8.0,
                      min(w["y"] for w in cells) - 8.0,
                      max(w["x"] for w in cells) + 24.0,
                      max(w["y"] for w in cells) + 16.0))
    if not boxes:
        return []
    positions: Dict[str, List[Tuple[float, float]]] = {}
    for t in texts or []:
        try:
            positions.setdefault(
                str(t.get("text", "")).strip(), []).append(
                (float(t["x"]), float(t["y"])))
        except (TypeError, ValueError, KeyError):
            continue

    def _in_box(x, y):
        return any(b[0] <= x <= b[2] and b[1] <= y <= b[3]
                   for b in boxes)

    guarded: List[str] = []
    for d in dims:
        if d.get("span_px") or d.get("measured_span_pt"):
            continue
        if d.get("kind") not in (None, "unknown", "linear", "thread"):
            continue
        raw = str(d.get("raw_text") or "").strip()
        if not raw or re.search(r"(mm|inch|°)\s*$", raw,
                                re.IGNORECASE):
            continue
        occ = positions.get(raw) or []
        # Dim x/y (when present) is its own occurrence proof.
        if d.get("x") is not None and d.get("y") is not None:
            occ = [(float(d["x"]), float(d["y"]))]
        if occ and all(_in_box(x, y) for x, y in occ):
            d["confidence"] = min(
                float(d.get("confidence", 0.88)), 0.40)
            d["table_cell"] = True
            d["notes"] = (str(d.get("notes") or "")
                          + " Guarded: dense catalog size-table cell, "
                            "not a drawing dimension; bound via "
                            "variant selection.").strip()
            guarded.append(raw)
    return guarded

def _guard_catalog_number_dims(dims: List[Dict[str, Any]],
                               texts: List[Dict[str, Any]]) -> List[str]:
    """Phase 25: zone-grid, address, year and model numbers are not dims.

    - Sheet zone grid: bare integers 1-9 repeated on the sheet while
      single zone letters A-H also repeat -> margin references.
    - Bare integer >=1000 (or a year) sharing its text row with >=2
      alphabetic words (address/title/model line) -> catalog number.
    - Phase 36: isolated bare integer in the outer top/bottom band
      of the sheet text extent, with no other text near its row
      (page/folio number below the notes block) -> not a dimension.
      A dimension label sits beside its dimension line and other
      labels; a lone folio number sits alone in the margin.
    Guarded dims stay for audit at sub-candidate confidence; span-
    bound and explicit-unit dims are never guarded.
    """
    words = []
    for t in texts or []:
        txt = str(t.get("text", "")).strip()
        if not txt:
            continue
        try:
            words.append((txt, float(t["x"]), float(t["y"])))
        except (TypeError, ValueError, KeyError):
            continue
    if not words:
        return []
    from collections import Counter
    counts = Counter(w[0] for w in words)
    zone_letters = {w[0] for w in words
                    if re.fullmatch(r"[A-H]", w[0])
                    and counts[w[0]] >= 2}
    zone_grid = len(zone_letters) >= 3
    guarded: List[str] = []
    for d in dims:
        if d.get("span_px") or d.get("measured_span_pt"):
            continue
        if d.get("kind") not in (None, "unknown", "linear"):
            continue
        raw = str(d.get("raw_text") or "").strip()
        if not re.fullmatch(r"\d+", raw):
            continue
        val = int(raw)
        reason = None
        if zone_grid and 1 <= val <= 9 and counts.get(raw, 0) >= 2:
            reason = "sheet zone-grid margin number"
        elif val >= 1000:
            occ = [(x, y) for txt, x, y in words if txt == raw]
            if d.get("x") is not None and d.get("y") is not None:
                occ = [(float(d["x"]), float(d["y"]))]
            for _x, y in occ:
                row_alpha = [txt for txt, _wx, wy in words
                             if abs(wy - y) <= 4.0
                             and re.search(r"[A-Za-z]{2,}", txt)]
                if len(row_alpha) >= 2:
                    reason = ("catalog/address/model number on a "
                              "text line, no dimension line")
                    break
        if reason is None and len(words) >= 20:
            occ = [(x, y) for txt, x, y in words if txt == raw]
            if d.get("x") is not None and d.get("y") is not None:
                occ = [(float(d["x"]), float(d["y"]))]
            ys = [w[2] for w in words]
            y_lo, y_hi = min(ys), max(ys)
            y_span = max(y_hi - y_lo, 1.0)
            if occ and all(
                    (y >= y_hi - 0.04 * y_span
                     or y <= y_lo + 0.04 * y_span)
                    and not any(txt != raw
                                and abs(wy - y) <= 0.05 * y_span
                                for txt, _wx, wy in words)
                    for _x, y in occ):
                reason = ("isolated page/folio number in sheet "
                          "margin band, no dimension line")
        if reason:
            d["confidence"] = min(
                float(d.get("confidence", 0.88)), 0.40)
            d["notes"] = (str(d.get("notes") or "")
                          + f" Guarded: {reason}; not a drawing "
                            "dimension.").strip()
            guarded.append(raw)
    return guarded


def _hv_segments_pt(prep: Dict[str, Any], sheet: Dict[str, Any],
                    zoom: float) -> List[Tuple[str, float, float, float]]:
    """H/V vector segments in PDF points: (axis, line_coord, lo, hi)."""
    pw = float(sheet.get("page_width_pt") or 0) or 1e9
    ph = float(sheet.get("page_height_pt") or 0) or 1e9
    excluded = sheet.get("excluded_boxes") or []
    segs: List[Tuple[str, float, float, float]] = []
    raw: List[Tuple[float, float, float, float]] = []
    for ln in prep.get("pdf_vector_lines") or []:
        try:
            raw.append((float(ln["x1"]) / zoom, float(ln["y1"]) / zoom,
                        float(ln["x2"]) / zoom, float(ln["y2"]) / zoom))
        except (TypeError, ValueError, KeyError):
            continue
    for r in prep.get("pdf_vector_rects") or []:
        try:
            x, y = float(r["x"]) / zoom, float(r["y"]) / zoom
            w, h = float(r["w"]) / zoom, float(r["h"]) / zoom
        except (TypeError, ValueError, KeyError):
            continue
        raw += [(x, y, x + w, y), (x + w, y, x + w, y + h),
                (x + w, y + h, x, y + h), (x, y + h, x, y)]
    for s in sheet.get("thin_segs") or []:
        try:
            raw.append((float(s[0]), float(s[1]), float(s[2]), float(s[3])))
        except (TypeError, ValueError, IndexError):
            continue
    seen = set()
    for x1, y1, x2, y2 in raw:
        if abs(y1 - y2) <= 0.6 and abs(x2 - x1) >= 8.0:
            axis, coord, lo, hi = "H", 0.5 * (y1 + y2), min(x1, x2), max(x1, x2)
            if hi - lo > 0.45 * pw and (coord < 0.06 * ph or coord > 0.94 * ph):
                continue  # sheet border frame
        elif abs(x1 - x2) <= 0.6 and abs(y2 - y1) >= 8.0:
            axis, coord, lo, hi = "V", 0.5 * (x1 + x2), min(y1, y2), max(y1, y2)
            if hi - lo > 0.45 * ph and (coord < 0.04 * pw or coord > 0.96 * pw):
                continue
        else:
            continue
        mid = (0.5 * (lo + hi), coord) if axis == "H" else (coord, 0.5 * (lo + hi))
        if _point_in_boxes(mid[0], mid[1], excluded):
            continue
        key = (axis, round(coord, 1), round(lo, 1), round(hi, 1))
        if key in seen:
            continue
        seen.add(key)
        segs.append((axis, coord, lo, hi))
    return segs


def _bind_label_to_dim_line(word: Tuple[float, float, float, float, str],
                            segs: List[Tuple[str, float, float, float]],
                            ) -> Optional[Dict[str, Any]]:
    """Bind one dimension label to its dimension line, if geometry proves it.

    Standard CAD dimension lines are split by a text gap into two collinear
    segments flanking the label (inside arrows: tips are the outer
    endpoints; outside arrows on short features: tips are the inner gap
    endpoints, tails overshoot). Perpendicular extension lines at the tip
    coordinates decide which pair is the true span; without them the gap
    width vs label extent decides. A single unbroken segment through the
    label binds only with extension lines at both ends.
    """
    x0, y0, x1, y1 = word[0], word[1], word[2], word[3]
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    best: Optional[Tuple[float, Dict[str, Any]]] = None
    for axis in ("H", "V"):
        center = cx if axis == "H" else cy
        perp_lo = (y0 - 6.0) if axis == "H" else (x0 - 6.0)
        perp_hi = (y1 + 6.0) if axis == "H" else (x1 + 6.0)
        label_along = (x1 - x0) if axis == "H" else (y1 - y0)
        perp_center = cy if axis == "H" else cx
        # Group collinear segments by line coordinate near the label.
        lines: Dict[float, List[Tuple[float, float]]] = {}
        for s_axis, coord, lo, hi in segs:
            if s_axis != axis or not (perp_lo <= coord <= perp_hi):
                continue
            key = next((k for k in lines if abs(k - coord) <= 1.2), coord)
            lines.setdefault(key, []).append((lo, hi))
        for coord, intervals in lines.items():
            intervals = sorted(set(intervals))
            left = [iv for iv in intervals if iv[1] <= center + 2.0]
            right = [iv for iv in intervals if iv[0] >= center - 2.0]
            covering = [iv for iv in intervals if iv[0] < center - 2.0 and iv[1] > center + 2.0]

            def _ext_at(c: float) -> bool:
                for s_axis, s_coord, lo, hi in segs:
                    if s_axis == axis or abs(s_coord - c) > 1.5:
                        continue
                    if lo - 3.0 <= coord <= hi + 3.0 and hi - lo >= 8.0:
                        return True
                return False

            cand: Optional[Dict[str, Any]] = None
            if left and right:
                l_iv, r_iv = max(left, key=lambda iv: iv[1]), min(right, key=lambda iv: iv[0])
                gap = r_iv[0] - l_iv[1]
                gap_center = 0.5 * (l_iv[1] + r_iv[0])
                if gap < -4.0 or gap > label_along + 40.0:
                    continue
                if abs(gap_center - center) > label_along * 0.5 + 20.0:
                    continue
                outer, inner = (l_iv[0], r_iv[1]), (l_iv[1], r_iv[0])
                ext_outer = int(_ext_at(outer[0])) + int(_ext_at(outer[1]))
                ext_inner = int(_ext_at(inner[0])) + int(_ext_at(inner[1]))
                if ext_inner == 2 and ext_outer < 2:
                    tips, conf = inner, 0.92
                elif ext_outer == 2:
                    tips, conf = outer, 0.92
                elif gap > label_along + 16.0:
                    tips, conf = inner, 0.80  # outside-arrow short feature
                else:
                    tips, conf = outer, 0.80
                cand = {"axis": axis, "coord": coord, "tips": tips,
                        "confidence": conf, "flanking": True}
            elif covering:
                iv = max(covering, key=lambda t: t[1] - t[0])
                if _ext_at(iv[0]) and _ext_at(iv[1]):
                    cand = {"axis": axis, "coord": coord, "tips": iv,
                            "confidence": 0.85, "flanking": False}
            if cand is None or cand["tips"][1] - cand["tips"][0] < 6.0:
                continue
            score = (2.0 if cand["flanking"] else 0.0) + cand["confidence"] \
                - 0.03 * abs(coord - perp_center)
            if best is None or score > best[0]:
                best = (score, cand)
    return best[1] if best else None


def _ordinate_bound_dims(sheet: Dict[str, Any], zoom: float,
                         default_unit: str) -> List[Dict[str, Any]]:
    """Ordinate (datum-coordinate) dimensions as bound spans.

    A column/row of bare numeric labels including a 0 datum, monotonic,
    aligned to a view edge, with value/offset ratios agreeing, is an
    ordinate dimension set: each label's span is its offset from datum.
    Table columns fail the datum-at-view-edge and ratio gates.
    """
    words = sheet.get("words") or []
    excluded = sheet.get("excluded_boxes") or []
    views = [v for v in sheet.get("views") or []
             if v.get("view_type") in ("top", "front", "side", "section")
             and max(float(v.get("w") or 0), float(v.get("h") or 0)) >= 40.0]
    if not views:
        return []
    unit = sheet.get("units") or default_unit
    labels = []
    for w in words:
        text = str(w[4]).strip()
        if not _BARE_NUM_RE.match(text):
            continue
        cx, cy = 0.5 * (w[0] + w[2]), 0.5 * (w[1] + w[3])
        if _point_in_boxes(cx, cy, excluded):
            continue
        labels.append({"text": text, "value": float(text),
                       "x0": w[0], "y0": w[1], "x1": w[2], "y1": w[3],
                       "cx": cx, "cy": cy})
    out: List[Dict[str, Any]] = []
    # V ordinate: right-aligned column (constant x1), datum near view
    # top/bottom edge, column beside the view. H ordinate: row (constant
    # y0), datum near view left/right edge, row beside the view.
    for axis in ("V", "H"):
        groups: Dict[int, List[Dict[str, Any]]] = {}
        for lab in labels:
            key = round((lab["x1"] if axis == "V" else lab["y0"]) / 3.0)
            groups.setdefault(key, []).append(lab)
        for group in groups.values():
            if len(group) < 5:
                continue
            datum = next((g for g in group if g["value"] == 0.0), None)
            if datum is None:
                continue
            coord = "cy" if axis == "V" else "cx"
            ordered = sorted(group, key=lambda g: g[coord])
            values = [g["value"] for g in ordered]
            if not (all(b >= a for a, b in zip(values, values[1:]))
                    or all(b <= a for a, b in zip(values, values[1:]))):
                continue
            ratios = sorted(g["value"] / abs(g[coord] - datum[coord])
                            for g in group
                            if g["value"] > 0 and abs(g[coord] - datum[coord]) > 4.0)
            if len(ratios) < 4:
                continue
            med = ratios[len(ratios) // 2]
            kept = [g for g in group if g["value"] > 0
                    and abs(g[coord] - datum[coord]) > 4.0
                    and abs(g["value"] / abs(g[coord] - datum[coord]) - med) <= 0.03 * med]
            if len(kept) < 4:
                continue
            # Datum must sit at a view edge, labels beside that view, and
            # the farthest kept label near the opposite edge.
            far = max(kept, key=lambda g: abs(g[coord] - datum[coord]))
            view_type = None
            for v in views:
                bx0, by0, bx1, by1 = [float(c) for c in v["bbox"]]
                if axis == "V":
                    edge_ok = min(abs(datum["cy"] - by0), abs(datum["cy"] - by1)) <= 8.0
                    beside = bx0 - 130.0 <= datum["cx"] <= bx1 + 130.0
                    far_ok = min(abs(far["cy"] - by0), abs(far["cy"] - by1)) <= 14.0
                else:
                    edge_ok = min(abs(datum["cx"] - bx0), abs(datum["cx"] - bx1)) <= 8.0
                    beside = by0 - 130.0 <= datum["cy"] <= by1 + 130.0
                    far_ok = min(abs(far["cx"] - bx0), abs(far["cx"] - bx1)) <= 14.0
                if edge_ok and beside and far_ok:
                    view_type = v["view_type"]
                    break
            if view_type is None:
                continue
            for g in kept:
                span_pt = abs(g[coord] - datum[coord])
                out.append({
                    "value": g["value"], "unit": unit, "raw_text": g["text"],
                    "kind": "unknown", "axis": axis, "view_type": view_type,
                    "span_px": round(span_pt * zoom, 2),
                    "measured_span_pt": round(span_pt, 3),
                    "source": "vector_ordinate_dim", "confidence": 0.90,
                    "notes": "Ordinate dimension: span is offset from datum label.",
                })
    return out


def _vector_bound_dims(prep: Dict[str, Any], sheet: Dict[str, Any],
                       parsed: Optional[Dict[str, Any]], zoom: float,
                       default_unit: str,
                       fallback_views_px: List[Dict[str, Any]],
                       ) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    """All bound-span dims available for a vector PDF sheet + view hints.

    Sources: dim_line_parser linear_dims (arrowhead-bound), dimension-line
    label binding over vector segments, ordinate datum sets. View hints
    come from sheet segmentation when it found substantive ortho
    views (tight vector bounds beat annotation-inflated raster bounds).
    """
    excluded = sheet.get("excluded_boxes") or []
    ortho_views = []
    seen_types = set()
    _all_views = sheet.get("views") or []
    for v in sorted(_all_views,
                    key=lambda v: -float(v.get("w") or 0) * float(v.get("h") or 0)):
        vt = v.get("view_type")
        if vt not in ("top", "front", "side", "section") or vt in seen_types:
            continue
        vw, vh = float(v.get("w") or 0), float(v.get("h") or 0)
        if vw < 20.0 or vh < 20.0:
            # Catalog-crop views can be <20 pt on the minor axis
            # (thin side/top elevations). Keep a small view only when
            # it projection-aligns with another segmented view (shared
            # extent within 8%) -- a label strip aligns with nothing.
            aligned = any(
                o is not v and o.get("view_type") in (
                    "top", "front", "side", "section")
                and (abs(float(o.get("w") or 0) - vw) <= 0.08 * max(vw, 1.0)
                     or abs(float(o.get("h") or 0) - vh)
                     <= 0.08 * max(vh, 1.0)
                     or abs(float(o.get("w") or 0) - vh)
                     <= 0.08 * max(vh, 1.0)
                     or abs(float(o.get("h") or 0) - vw)
                     <= 0.08 * max(vw, 1.0))
                for o in _all_views)
            if not (max(vw, vh) >= 20.0 and min(vw, vh) >= 8.0 and aligned):
                continue
        seen_types.add(vt)
        ortho_views.append(v)
    hints = None
    if ortho_views:
        hints = [{
            "view_type": v["view_type"],
            "detection_source": "sheet_segmenter",
            "bounds": {"x": round(float(v["bbox"][0]) * zoom, 1),
                       "y": round(float(v["bbox"][1]) * zoom, 1),
                       "w": round(float(v["w"]) * zoom, 1),
                       "h": round(float(v["h"]) * zoom, 1)},
            "confidence": 0.90,
        } for v in ortho_views]

    def _nearest_view_type(px: float, py: float) -> Optional[str]:
        # px/py in PDF points; sheet views first, raster hints as fallback.
        best, best_d = None, None
        for v in ortho_views:
            bx0, by0, bx1, by1 = [float(c) for c in v["bbox"]]
            d = math.hypot(max(bx0 - px, 0.0, px - bx1),
                           max(by0 - py, 0.0, py - by1))
            if best_d is None or d < best_d:
                best, best_d = v["view_type"], d
        if best is not None and best_d <= 160.0:
            return best
        for h in fallback_views_px or []:
            b = h.get("bounds") or {}
            if not b or not h.get("view_type"):
                continue
            bx0, by0 = float(b["x"]) / zoom, float(b["y"]) / zoom
            bx1, by1 = bx0 + float(b["w"]) / zoom, by0 + float(b["h"]) / zoom
            d = math.hypot(max(bx0 - px, 0.0, px - bx1),
                           max(by0 - py, 0.0, py - by1))
            if best_d is None or d < best_d:
                best, best_d = h["view_type"], d
        return best if best_d is not None and best_d <= 160.0 else None

    bound: List[Dict[str, Any]] = []
    # 1. Arrowhead-bound linear dims from dim_line_parser.
    for ld in (parsed or {}).get("linear_dims") or []:
        try:
            span_pt = float(ld.get("measured_span_pt") or 0.0)
            value_mm = float(ld["value_mm"])
        except (TypeError, ValueError, KeyError):
            continue
        if span_pt <= 0 or value_mm <= 0:
            continue
        bound.append({
            "value": value_mm, "unit": "mm",
            "raw_text": str(ld.get("raw_text") or ""),
            "kind": "unknown", "axis": ld.get("axis"),
            "view_type": ld.get("view_type"),
            "span_px": round(span_pt * zoom, 2),
            "measured_span_pt": round(span_pt, 3),
            "tip1": [round(float(ld["tip1"][0]) * zoom, 1),
                     round(float(ld["tip1"][1]) * zoom, 1)] if ld.get("tip1") else None,
            "tip2": [round(float(ld["tip2"][0]) * zoom, 1),
                     round(float(ld["tip2"][1]) * zoom, 1)] if ld.get("tip2") else None,
            "source": "vector_dim_line", "confidence": 0.98,
            "notes": "Bound to arrowhead dimension line (dim_line_parser).",
        })
    # 2. Label-to-dimension-line binding over vector segments.
    segs = _hv_segments_pt(prep, sheet, zoom)
    if segs:
        for w in sheet.get("words") or []:
            text = str(w[4]).strip()
            m = _BOUND_WORD_RE.match(text)
            if not m:
                continue
            cx, cy = 0.5 * (w[0] + w[2]), 0.5 * (w[1] + w[3])
            if _point_in_boxes(cx, cy, excluded):
                continue
            num, unit_s = m.group(1), (m.group(2) or "").lower()
            if "/" in num:
                a, b = num.split("/")
                value = float(a) / float(b) if float(b) else 0.0
                unit = "in" if unit_s in ("in", '"') else default_unit
            else:
                value = float(num)
                unit = "in" if unit_s in ("in", '"') else (
                    "mm" if unit_s == "mm" else default_unit)
            if value <= 0:
                continue
            # Bare numbers bind only via ordinate sets (below); a bare
            # label next to a line is too often a note/table entry.
            if not unit_s:
                continue
            hit = _bind_label_to_dim_line(
                (float(w[0]), float(w[1]), float(w[2]), float(w[3]), text), segs)
            if hit is None:
                continue
            tips, coord, axis = hit["tips"], hit["coord"], hit["axis"]
            span_pt = tips[1] - tips[0]
            mid = (0.5 * (tips[0] + tips[1]), coord) if axis == "H" \
                else (coord, 0.5 * (tips[0] + tips[1]))
            bound.append({
                "value": value, "unit": unit, "raw_text": text,
                "kind": "unknown", "axis": axis,
                "view_type": _nearest_view_type(mid[0], mid[1]),
                "span_px": round(span_pt * zoom, 2),
                "measured_span_pt": round(span_pt, 3),
                "tip1": [round(tips[0] * zoom, 1), round(coord * zoom, 1)]
                        if axis == "H" else [round(coord * zoom, 1), round(tips[0] * zoom, 1)],
                "tip2": [round(tips[1] * zoom, 1), round(coord * zoom, 1)]
                        if axis == "H" else [round(coord * zoom, 1), round(tips[1] * zoom, 1)],
                "source": "vector_dim_line", "confidence": hit["confidence"],
                "notes": "Bound to dimension line segments flanking the label.",
            })
    # 3. Ordinate datum-coordinate dimensions.
    bound.extend(_ordinate_bound_dims(sheet, zoom, default_unit))
    return bound, hints


# ---------------------------------------------------------------------------
# Phase 13: multi-page ingestion. The CAD vector path selects ONE dimension
# page (catalog PDFs: cover/overview first, dimension views later) and that
# selection is preserved. But a genuine multi-sheet drawing (sheet 1 of 2 +
# sheet 2 of 2, same drawing number, section views on the continuation
# sheet) must not silently lose the continuation sheet's dims/callouts/
# views. A page is merged only when ALL evidence agrees:
#   * sheet identity "N of M" on both pages, same M, distinct N;
#   * substantive segmented views + >=3 bound dims on the other page
#     (catalog spec/terms pages numbered "1 of 5" fail here);
#   * calibrated scale agreeing with the dimension page within 2%;
#   * not a duplicate sheet (same view geometry + same dim values, e.g.
#     a mm sheet followed by its inch twin);
#   * shared drawing-number token or section labels on the other page.
# Anything else keeps dimension-page selection exactly as before, with the
# per-page decision recorded. Merged entries carry page provenance; merged
# view bounds stay in PDF points per page and never enter the selected
# page's preview-pixel view_bounds_map (CHECK_A/B/C crops).
# ---------------------------------------------------------------------------

_SHEET_OF_RE = re.compile(r"\b(\d{1,2})\s*of\s*(\d{1,2})\b", re.IGNORECASE)
_DRAWING_TOKEN_RE = re.compile(
    r"\b[A-Z][A-Z0-9]{1,}[-_][A-Z0-9][A-Z0-9\-_]*\b|\b\d{6,}\b")
_SECTION_LABEL_RE = re.compile(r"\bSECTION\s+([A-Z])\s*-\s*([A-Z])\b", re.IGNORECASE)


def _sheet_identity(text: str) -> Optional[Tuple[int, int]]:
    """(sheet_n, sheet_total) from 'N of M' title-block numbering, if any."""
    for m in _SHEET_OF_RE.finditer(text or ""):
        n, total = int(m.group(1)), int(m.group(2))
        if 2 <= total <= 20 and 1 <= n <= total:
            return (n, total)
    return None


def _drawing_tokens(text: str) -> set:
    return {t for t in _DRAWING_TOKEN_RE.findall(text or "")
            if not t.upper().startswith("SECTION")}


def _canonical_page_dims(parsed: Dict[str, Any], page_index: int,
                         unit_used: str) -> List[Dict[str, Any]]:
    """Linear + leader dims of one parsed page in canonical dim-dict form."""
    out: List[Dict[str, Any]] = []
    for i, ld in enumerate(parsed.get("linear_dims") or [], 1):
        try:
            value_mm = float(ld["value_mm"])
        except (TypeError, ValueError, KeyError):
            continue
        out.append({
            "id": f"p{page_index + 1}_ld_{i}",
            "label": f"{ld.get('raw_text')} ({ld.get('axis')} "
                     f"{ld.get('view_type') or 'sheet'}, sheet page {page_index + 1})",
            "kind": "length" if ld.get("axis") == "H" else "height",
            "value": round(value_mm, 4), "unit": "mm",
            "original_value": ld.get("value_raw"), "original_unit": unit_used,
            "raw_text": str(ld.get("raw_text") or ""),
            "source": "vector_dim_line", "axis": ld.get("axis"),
            "view_type": ld.get("view_type"), "confidence": 0.98,
            "bbox": ld.get("bbox"), "verified": False,
            "page_index": page_index, "source_page": page_index + 1,
            "provenance": f"continuation sheet page {page_index + 1}",
        })
    for i, lc in enumerate(parsed.get("leader_callouts") or [], 1):
        try:
            value_mm = float(lc["value_mm"])
        except (TypeError, ValueError, KeyError):
            continue
        out.append({
            "id": f"p{page_index + 1}_lc_{i}",
            "label": str(lc.get("raw_text") or lc.get("kind")),
            "kind": lc.get("kind"), "value": round(value_mm, 4),
            "unit": "deg" if lc.get("kind") == "angle" else "mm",
            "original_value": lc.get("value_raw"), "original_unit": unit_used,
            "quantity": int(lc.get("quantity", 1) or 1),
            "thru": lc.get("thru"), "depth_mm": lc.get("depth_mm"),
            "raw_text": str(lc.get("raw_text") or ""),
            "source": "vector_leader", "view_type": lc.get("view_type"),
            "confidence": 0.97, "bbox": lc.get("bbox"), "verified": False,
            "page_index": page_index, "source_page": page_index + 1,
            "provenance": f"continuation sheet page {page_index + 1}",
        })
    return out


def _ingest_continuation_pages(
    pdf_path: Path, selected_page: int, base_dims: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Merge continuation-sheet dims/callouts/views with provenance.

    Returns decisions per page plus added_dims / bound_callouts /
    unclassified_callouts / non_geometric_callouts / views (all carrying
    page_index). Base dims corroborated on a merged page gain
    also_on_pages. Never raises: failures become recorded decisions.
    """
    result: Dict[str, Any] = {
        "page_count": 1, "dimension_page": selected_page, "pages": [],
        "added_dims": [], "bound_callouts": [], "unclassified_callouts": [],
        "non_geometric_callouts": [], "views": [], "merged_pages": [],
    }
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        try:
            texts = [doc[i].get_text() or "" for i in range(len(doc))]
        finally:
            doc.close()
    except Exception as exc:
        result["pages"].append({"page": selected_page, "decision": "error",
                                "reason": f"page text read failed: {exc}"})
        return result
    result["page_count"] = len(texts)
    if len(texts) <= 1 or not (0 <= selected_page < len(texts)):
        return result
    sel_identity = _sheet_identity(texts[selected_page])
    sel_tokens = _drawing_tokens(texts[selected_page])
    candidates = []
    for pi, text in enumerate(texts):
        if pi == selected_page:
            result["pages"].append({
                "page": pi, "decision": "dimension_page",
                "sheet": list(sel_identity) if sel_identity else None,
                "reason": "selected dimension page; selection preserved"})
            continue
        identity = _sheet_identity(text)
        if (sel_identity is None or identity is None
                or identity[1] != sel_identity[1]
                or identity[0] == sel_identity[0]):
            result["pages"].append({
                "page": pi, "decision": "not_merged",
                "sheet": list(identity) if identity else None,
                "reason": "no matching sheet N-of-M identity with the "
                          "dimension page (catalog/other-part page); "
                          "dimension-page selection preserved"})
            continue
        candidates.append((pi, identity))
    if not candidates:
        return result

    from app.services.callout_classifier import classify_remaining_callouts
    from app.services.dim_line_parser import parse_vector_pdf_dimensions
    from app.services.vector_pdf_reconstructor import (
                        _segment_pdf_sheet_cached as segment_pdf_sheet)

    def _parse_page(pi: int):
        sheet = segment_pdf_sheet(pdf_path, page_index=pi)
        parsed = parse_vector_pdf_dimensions(sheet, pdf_path=pdf_path,
                                             page_index=pi)
        return sheet, parsed

    try:
        sel_sheet, sel_parsed = _parse_page(selected_page)
    except Exception as exc:
        for pi, identity in candidates:
            result["pages"].append({"page": pi, "decision": "error",
                                    "sheet": list(identity),
                                    "reason": f"dimension page re-parse failed: {exc}"})
        return result
    sel_scale = sel_parsed.get("mm_per_pt")
    sel_values = [float(d["value_mm"])
                  for d in (sel_parsed.get("linear_dims") or [])
                  + (sel_parsed.get("leader_callouts") or [])
                  if isinstance(d.get("value_mm"), (int, float))]
    sel_view_boxes = [tuple(float(c) for c in v["bbox"])
                      for v in sel_sheet.get("views") or []]
    base_keys = {}
    for d in base_dims:
        try:
            key = (str(d.get("raw_text") or "").strip().upper(),
                   round(_to_mm(float(d["value"]), d.get("unit", "mm")), 3))
        except (TypeError, ValueError, KeyError):
            continue
        base_keys.setdefault(key, d)

    for pi, identity in candidates:
        entry: Dict[str, Any] = {"page": pi, "sheet": list(identity)}
        try:
            sheet, parsed = _parse_page(pi)
        except Exception as exc:
            entry.update(decision="error", reason=f"page parse failed: {exc}")
            result["pages"].append(entry)
            continue
        views = [v for v in sheet.get("views") or []
                 if max(float(v.get("w") or 0), float(v.get("h") or 0)) >= 40.0]
        page_dims = _canonical_page_dims(
            parsed, pi, str(parsed.get("unit_used") or "mm"))
        entry.update(views=len(views), dims=len(page_dims),
                     mm_per_pt=parsed.get("mm_per_pt"))
        reason = None
        if not views or len(page_dims) < 3:
            reason = ("no substantive views/bound dims (spec, terms or "
                      "catalog page, not a drawing continuation sheet)")
        elif not parsed.get("scale_calibrated") or not parsed.get("mm_per_pt"):
            reason = "page scale not calibrated; dims not merged"
        elif sel_scale and abs(float(parsed["mm_per_pt"]) - float(sel_scale)) \
                > 0.02 * float(sel_scale):
            reason = (f"page scale {float(parsed['mm_per_pt']):.4f} mm/pt "
                      f"disagrees with dimension page "
                      f"{float(sel_scale):.4f} mm/pt by >2%")
        else:
            # Duplicate sheet (e.g. mm sheet + inch twin): same view
            # geometry and (nearly) every dim value already dimensioned.
            lin_values = [float(d["value_mm"])
                          for d in (parsed.get("linear_dims") or [])
                          + (parsed.get("leader_callouts") or [])
                          if isinstance(d.get("value_mm"), (int, float))]
            # Unit twins round converted values (8 mm -> 0.31 in), so
            # duplicate matching tolerates rounding, unlike dim binding.
            matched = sum(1 for v in lin_values
                          if any(abs(v - sv) <= max(0.15, 0.025 * sv)
                                 for sv in sel_values))
            # Twin sheets may shift layout; view sizes are the invariant.
            sizes = sorted((round(float(v["w"]), 1), round(float(v["h"]), 1))
                           for v in sheet.get("views") or [])
            sel_sizes = sorted(
                (round(b[2] - b[0], 1), round(b[3] - b[1], 1))
                for b in sel_view_boxes)
            same_geometry = (
                len(sizes) == len(sel_sizes) and bool(sizes) and all(
                    abs(a[0] - b[0]) <= 6.0 and abs(a[1] - b[1]) <= 6.0
                    for a, b in zip(sizes, sel_sizes)))
            unit_twin = same_geometry and parsed.get("unit_used") \
                and sel_parsed.get("unit_used") \
                and parsed.get("unit_used") != sel_parsed.get("unit_used")
            if same_geometry and (unit_twin or (
                    lin_values and matched >= 0.8 * len(lin_values))):
                reason = ("duplicate sheet: same view geometry and dim "
                          "values as the dimension page (unit twin); "
                          "not merged")
            elif not (_drawing_tokens(texts[pi]) & sel_tokens) \
                    and not _SECTION_LABEL_RE.search(texts[pi]):
                reason = ("no shared drawing-number token and no section "
                          "labels; cannot prove same part")
        if reason:
            entry.update(decision="not_merged", reason=reason)
            result["pages"].append(entry)
            continue

        # Merge: dims deduped against the dimension page (corroboration
        # recorded), callouts classified exactly as on the selected page.
        added = corroborated = 0
        for d in page_dims:
            key = (d["raw_text"].strip().upper(), round(float(d["value"]), 3))
            base = base_keys.get(key)
            if base is not None:
                pages = base.setdefault("also_on_pages", [])
                if pi + 1 not in pages:
                    pages.append(pi + 1)
                corroborated += 1
            else:
                base_keys[key] = d
                result["added_dims"].append(d)
                added += 1
        classified = classify_remaining_callouts(
            parsed.get("remaining_callouts") or [],
            sheet.get("excluded_boxes") or [])
        for kind_key in ("bound_callouts", "unclassified_callouts",
                         "non_geometric_callouts"):
            seen_texts: Dict[str, Dict[str, Any]] = {}
            for c in classified.get(kind_key) or []:
                item = dict(c)
                item["page_index"] = pi
                item["source_page"] = pi + 1
                item["provenance"] = f"continuation sheet page {pi + 1}"
                text_key = str(item.get("text") or item.get("texts") or "")
                if kind_key == "unclassified_callouts" \
                        and text_key in seen_texts:
                    seen_texts[text_key]["occurrences"] = \
                        int(seen_texts[text_key].get("occurrences", 1)) + 1
                    continue
                seen_texts[text_key] = item
                result[kind_key].append(item)
        # Views with section labels assigned by label proximity; a labelled
        # section view is a section whatever positional type segmentation
        # guessed. Bounds stay in page PDF points with provenance.
        labels = []
        for c in classified.get("non_geometric_callouts") or []:
            if _SECTION_LABEL_RE.search(str(c.get("text") or "")) and c.get("bbox"):
                bb = c["bbox"]
                labels.append((str(c["text"]).strip(),
                               0.5 * (float(bb[0]) + float(bb[2])),
                               0.5 * (float(bb[1]) + float(bb[3]))))
        for v in views:
            bx0, by0, bx1, by1 = [float(c) for c in v["bbox"]]
            label = None
            best_d = None
            for text, lx, ly in labels:
                dist = math.hypot(max(bx0 - lx, 0.0, lx - bx1),
                                  max(by0 - ly, 0.0, ly - by1))
                if best_d is None or dist < best_d:
                    label, best_d = text, dist
            if best_d is not None and best_d > 160.0:
                label = None
            result["views"].append({
                "view_type": "section" if label else v.get("view_type"),
                "segmented_view_type": v.get("view_type"),
                "label": label, "page_index": pi, "source_page": pi + 1,
                "bounds_pt": {"x": round(bx0, 1), "y": round(by0, 1),
                              "w": round(bx1 - bx0, 1), "h": round(by1 - by0, 1)},
                "detection_source": "continuation_sheet_segmenter",
                "confidence": 0.90,
                "provenance": f"continuation sheet page {pi + 1}",
            })
        entry.update(
            decision="merged", dims_added=added,
            dims_corroborated=corroborated,
            unit_used=parsed.get("unit_used"),
            unit_assumed=bool(parsed.get("unit_assumed")),
            reason="sheet identity, shared drawing token/section labels, "
                   "substantive views and agreeing calibrated scale")
        result["pages"].append(entry)
        result["merged_pages"].append(pi)
    result["pages"].sort(key=lambda e: e["page"])
    return result


_UNCLASSIFIED_ITEM_RE = re.compile(
    r"^(?P<n>\d+) unclassified annotation\(s\) require engineer review: "
    r"(?P<items>.*)\.$")
_STOCK_DESCRIPTOR_RE = re.compile(
    r"^(?:[A-Za-z0-9\- ]*?\s)?t\s*=\s*(\d+(?:\.\d+)?)\s*(mm|in\.?|\")?"
    r"(?:\s+\d+(?:\.\d+)?\s*(?:mm|in\.?|\"))?$", re.IGNORECASE)


def _consume_stock_descriptor_annotations(
    missing_info: List[str], default_unit: str = "mm"
) -> Tuple[List[str], Optional[float]]:
    """Classify pure stock-thickness descriptors out of unclassified lists.

    't = 2.0' (optionally with material prefix / dual-unit partner) is a
    thickness dimension with provenance, not an unclassified annotation:
    it leaves the unclassified aggregate (count decremented, item dropped
    when empty) and its value is returned for the spec/meta. Conflicting
    distinct stock values are NOT consumed -- they stay for review.
    """
    values: List[float] = []
    parsed_items: List[Tuple[int, List[str]]] = []
    for i, m in enumerate(missing_info):
        hit = _UNCLASSIFIED_ITEM_RE.match(str(m))
        if not hit:
            continue
        entries = re.findall(r"'([^']*)'", hit.group("items"))
        if not entries:
            continue
        parsed_items.append((i, entries))
        for e in entries:
            sm = _STOCK_DESCRIPTOR_RE.match(e.strip())
            if sm:
                unit = "in" if (sm.group(2) or "").lower().startswith(
                    ("in", '"')) else (
                    "mm" if (sm.group(2) or "").lower() == "mm"
                    else default_unit)
                values.append(round(_to_mm(float(sm.group(1)), unit), 3))
    if not values:
        return missing_info, None
    if max(values) - min(values) > max(0.1, 0.01 * max(values)):
        return missing_info, None  # conflicting stock: engineer review
    stock_mm = values[0]
    out: List[str] = []
    consumed_idx = {i for i, _ in parsed_items}
    for i, m in enumerate(missing_info):
        if i not in consumed_idx:
            out.append(m)
            continue
        entries = next(e for j, e in parsed_items if j == i)
        kept = [e for e in entries
                if not _STOCK_DESCRIPTOR_RE.match(e.strip())]
        if kept:
            out.append(
                f"{len(kept)} unclassified annotation(s) require engineer "
                f"review: " + ", ".join(f"'{e}'" for e in kept) + ".")
    return out, stock_mm


# ---------------------------------------------------------------------------
# Phase 14 round 2: context binding for the CAD-PDF path.
#
# Three evidence classes the classifier/parser cannot see alone:
#  1. Bare numeric label + opposing arrowhead pair whose span x
#     calibrated scale equals the label within +-0.1 mm (the parser
#     paired the arrows with a nearer label or none): the label binds
#     as a linear dimension with span provenance. The arrow pair must
#     not already serve a parsed dimension.
#  2. Short uppercase qualifier token stacked directly under/over a
#     parsed numeric dimension label with left edges aligned (e.g. a
#     two-letter qualifier under its dimension value): binds as a
#     qualifier fragment of that dimension, never expanded/guessed.
#  3. Dual-unit scale calibration (multiview_engine.
#     calibrate_dual_unit_scale) when dimension-line calibration
#     failed: scale + envelope are bound from dual-unit consensus and
#     the generic "scale could not be calibrated" blocker becomes a
#     precise envelope/feature question. No solid is fabricated; the
#     builder hook is dim_line_parser consuming dual_unit_dims.
# ---------------------------------------------------------------------------

# Phase 15 round 3 (worker L): spec-table value consumption and
# precise bound/angle/thread blockers.  A data-table row
# "Label: value" is evidence a bound numeric token is a catalog
# specification, not a drawn feature dimension.  Virtual values
# (pitch diameter, belt pitch) are consumed only with the
# arithmetic cross-check pi*pitch_diameter/groove_count = pitch
# when the table carries all three; a physical outside diameter
# is consumed only when the modeled envelope matches it.
_SPEC_VIRTUAL_LABELS = {
    "belt pitch", "pitch diameter", "pitch dia", "number of grooves",
    "number of teeth", "tooth type", "groove profile",
}
_SPEC_PHYSICAL_LABELS = {"outside diameter", "outside dia", "blank dia",
                         "blank diameter"}


def _spec_table_rows(drawing_path: Path, page_index: int):
    """Label:value rows from PDF word geometry (same text line)."""
    try:
        import fitz
        doc = fitz.open(str(drawing_path))
        words = doc[page_index].get_text("words") or []
        doc.close()
    except Exception:
        return []
    lines: Dict[int, list] = {}
    for w in words:
        lines.setdefault(round(0.5 * (w[1] + w[3]) / 6.0), []).append(w)
    rows = []
    for ws in lines.values():
        ws = sorted(ws, key=lambda w: w[0])
        text = " ".join(str(w[4]) for w in ws)
        m = re.match(r"^(.{3,40}?):\s*(\S.*)$", text)
        if not m:
            continue
        label = re.sub(r"\s+", " ", m.group(1)).strip().lower()
        # Table cell = first token after the colon; later tokens on
        # the text line belong to neighbouring table columns.
        value = m.group(2).strip().split()[0]
        if label and value:
            rows.append({"label": label, "value_text": value,
                         "bbox": [ws[0][0], ws[0][1],
                                  ws[-1][2], ws[-1][3]]})
    return rows


def _consume_spec_table_bound(out: Dict[str, Any], drawing_path: Path,
                              page_index: int,
                              spec_info: Optional[Dict[str, Any]]):
    rows = _spec_table_rows(drawing_path, page_index)
    if not rows:
        return
    by_value: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        by_value.setdefault(r["value_text"].strip().lower(), r)
    # Arithmetic cross-check data from the table itself.
    def _row_num(label):
        for r in rows:
            if r["label"] == label:
                m = re.search(r"\d+(?:\.\d+)?", r["value_text"])
                return float(m.group(0)) if m else None
        return None
    grooves = _row_num("number of grooves") or _row_num("number of teeth")
    envelope = [float(v) for v in (spec_info or {}).get("envelope_mm")
                or () if isinstance(v, (int, float))]
    consumed_texts = []
    # Pitch-diameter / belt-pitch pair values in mm from bound records.
    bound_by_text = {str(b.get("text") or "").strip().lower(): b
                     for b in out["bound_callouts"]}
    pitch_dia_mm = belt_pitch_mm = None
    for r in rows:
        b = bound_by_text.get(r["value_text"].strip().lower())
        if b and isinstance(b.get("value_mm"), (int, float)):
            if r["label"] in ("pitch diameter", "pitch dia"):
                pitch_dia_mm = float(b["value_mm"])
            if r["label"] == "belt pitch":
                belt_pitch_mm = float(b["value_mm"])
    pitch_proof = bool(
        grooves and pitch_dia_mm and belt_pitch_mm
        and abs(math.pi * pitch_dia_mm / grooves - belt_pitch_mm)
        <= 0.05)
    for b in out["bound_callouts"]:
        if b.get("consumed"):
            continue
        row = by_value.get(str(b.get("text") or "").strip().lower())
        if row is None:
            continue
        label = row["label"]
        value_mm = b.get("value_mm")
        reason = None
        if label in _SPEC_VIRTUAL_LABELS:
            if label in ("pitch diameter", "pitch dia", "belt pitch") \
                    and not pitch_proof:
                continue  # virtual value without arithmetic proof
            reason = (
                f"Spec-table row '{label}: {row['value_text']}' — "
                "catalog specification, not a drawn surface"
                + (f"; cross-check pi x pitch diameter "
                   f"{pitch_dia_mm:g} mm / {grooves:g} grooves = "
                   f"{math.pi * pitch_dia_mm / grooves:.3f} mm = belt "
                   f"pitch {belt_pitch_mm:g} mm" if pitch_proof
                   else ""))
        elif label in _SPEC_PHYSICAL_LABELS \
                and isinstance(value_mm, (int, float)) and envelope \
                and any(abs(float(value_mm) - e) <= 0.15
                        for e in envelope):
            reason = (
                f"Spec-table row '{label}: {row['value_text']}' = "
                f"{float(value_mm):g} mm matches modeled envelope "
                f"{envelope} mm within 0.15 mm")
        if reason:
            b["consumed"] = True
            b["matched_to"] = f"spec_table:{label}"
            b["reason"] = reason
            consumed_texts.append(str(b.get("text")))
            out["meta"].setdefault("spec_table_values", []).append(
                {"label": label, "value_text": row["value_text"],
                 "value_mm": value_mm, "evidence": reason})
    if consumed_texts:
        out["missing_info"] = [
            m for m in out["missing_info"]
            if not any(f"Bound dimension '{t}'" in m
                       for t in consumed_texts)]


# Phase 15 round 5 (worker O): non-geometric bound consumption with
# spatial proof.  Two bound kinds are manufacturing specifications,
# not geometry to model within +-0.1 mm, once their attachment is
# proven on the sheet:
#  * tolerance-deviation fragments ('+0.10 +0.05', '-0.15') printed
#    immediately beside a nominal dimension token whose nominal is
#    a modeled dimension value: the deviations qualify that nominal
#    (limit deviations), the nominal itself is modeled.  A fragment
#    with no adjacent modeled nominal stays blocking.
#  * surface-finish values whose classification already carries
#    surface-texture-symbol evidence ('0.8' beside JIS 'G', Ra
#    series): roughness is not a dimension span.  A surface_finish
#    record without symbol evidence stays blocking.
_NOMINAL_WORD_RE = re.compile(
    r"^[Ø⌀∅ϕΦφR]?\s*(\d+(?:\.\d+)?)(?:[A-Za-z]\d{1,2})?$")


def _consume_non_geometric_bound(out: Dict[str, Any],
                                 drawing_path: Path, page_index: int,
                                 spec_info: Optional[Dict[str, Any]]):
    dim_values = [float(v) for v in
                  (spec_info or {}).get("dim_values_mm") or ()
                  if isinstance(v, (int, float))]
    dim_values += [float(v) for v in
                   (spec_info or {}).get("envelope_mm") or ()
                   if isinstance(v, (int, float))]
    words = []
    try:
        import fitz
        doc = fitz.open(str(drawing_path))
        words = doc[page_index].get_text("words") or []
        doc.close()
    except Exception:
        words = []
    consumed_texts: List[str] = []
    for b in out["bound_callouts"]:
        if b.get("consumed"):
            continue
        kind = b.get("kind")
        reason = str(b.get("reason") or "")
        if kind == "surface_finish" and (
                "texture symbol" in reason or "Ra series" in reason
                or "Ra-series" in reason):
            b["consumed"] = True
            b["matched_to"] = "surface_finish_spec"
            b["reason"] = reason + (
                " Consumed as a surface-roughness specification "
                "(non-geometric; no dimension span to model).")
            consumed_texts.append(str(b.get("text")))
            out["meta"].setdefault("surface_finish_specs", []).append(
                {"text": b.get("text"), "evidence": b["reason"]})
            continue
        if kind != "tolerance_callout" or not b.get("deviations") \
                or not b.get("bbox") or not dim_values:
            continue
        devs = [float(d) for d in b["deviations"]
                if isinstance(d, (int, float))]
        if not devs or any(abs(d) > 1.0 for d in devs):
            continue
        bb = [float(v) for v in b["bbox"]]
        best = None
        for w in words:
            txt = str(w[4]).translate(
                {0xFF0D: "-", 0x2212: "-", 0xFF0B: "+"}).strip()
            m = _NOMINAL_WORD_RE.match(txt)
            if not m:
                continue
            nominal = float(m.group(1))
            if nominal <= max(abs(d) for d in devs):
                continue
            if not any(abs(nominal - dv) <= 0.1 for dv in dim_values):
                continue  # nominal not modeled: stays blocking
            wb = [float(w[0]), float(w[1]), float(w[2]), float(w[3])]
            dx = max(wb[0] - bb[2], bb[0] - wb[2], 0.0)
            dy = max(wb[1] - bb[3], bb[1] - wb[3], 0.0)
            # Attachment geometry: side-by-side (y-overlap) or
            # stacked (x-overlap / left-edge aligned), within 18pt.
            side = dy == 0.0 and dx <= 18.0
            stacked = dx == 0.0 and dy <= 18.0
            if not (side or stacked):
                continue
            dist = dx + dy
            if best is None or dist < best[0]:
                best = (dist, txt, nominal)
        if best is None:
            continue
        _dist, nominal_text, nominal = best
        b["consumed"] = True
        b["matched_to"] = f"tolerance_on_nominal:{nominal_text}"
        b["nominal"] = nominal
        b["reason"] = (
            f"Tolerance deviation(s) "
            + " / ".join(f"{d:+g}" for d in devs)
            + f" qualify the adjacent nominal dimension "
              f"'{nominal_text}' ({nominal:g} mm, modeled within "
              f"±0.1 mm; deviation fragment printed {_dist:.1f}pt "
              f"from its nominal). Limit deviations are a "
              f"manufacturing tolerance, not geometry to model.")
        consumed_texts.append(str(b.get("text")))
        out["meta"].setdefault("tolerance_deviations", []).append(
            {"text": b.get("text"), "deviations": devs,
             "nominal_text": nominal_text, "nominal_mm": nominal,
             "evidence": b["reason"]})
    if consumed_texts:
        out["missing_info"] = [
            m for m in out["missing_info"]
            if not any(f"Bound dimension '{t}'" in m
                       for t in consumed_texts)]


def _precise_bound_blockers(out: Dict[str, Any],
                            spec_info: Optional[Dict[str, Any]]):
    """Replace generic bound/angle/fragment blockers with evidence.

    Uses cad_verifier helpers against modeled revolve segments and
    governing dimension values.  Nothing is consumed here except a
    taper angle that matches a modeled taper within 1 degree and a
    reference range with governing+modeled-span proof.
    """
    if not spec_info:
        return
    from app.services.cad_verifier import (
        match_taper_angle, reference_range_evidence)
    segments = spec_info.get("revolve_segments") or []
    dim_values = [float(v) for v in spec_info.get("dim_values_mm") or ()
                  if isinstance(v, (int, float))]
    boundaries = sorted({float(s[k]) for s in segments
                         if isinstance(s, dict)
                         for k in ("x0", "x1")
                         if isinstance(s.get(k), (int, float))})
    spans = []
    if boundaries:
        lo_b, hi_b = boundaries[0], boundaries[-1]
        spans = [b - lo_b for b in boundaries] + \
            [hi_b - b for b in boundaries] + \
            [float(s["x1"]) - float(s["x0"]) for s in segments
             if isinstance(s, dict)
             and isinstance(s.get("x0"), (int, float))
             and isinstance(s.get("x1"), (int, float))]
    new_missing = []
    for m in out["missing_info"]:
        am = re.search(r"Angle callout '([\d.]+)°'", m)
        if am and segments:
            ang = float(am.group(1))
            res = match_taper_angle(segments, ang)
            if res["matched"]:
                hit = res["matched"][0]
                out["meta"].setdefault("taper_angle_matches", []).append(
                    {"angle_deg": ang, **hit})
                continue  # modeled taper explains the callout
            near = res["nearest"]
            if near:
                m = (f"Angle callout '{ang:g}°' does not match a "
                     f"modeled taper: nearest modeled taper is "
                     f"{near['kind']} at axial {near['x0']:g}–"
                     f"{near['x1']:g} mm, half-angle "
                     f"{near['half_angle_deg']:g}° / included "
                     f"{near['included_angle_deg']:g}° (half, included "
                     "and per-side conventions checked) — the angled "
                     "feature is not modeled as drawn; confirm taper "
                     "geometry before VERIFIED.")
        rm = re.search(r"Bound dimension '\((\d+(?:\.\d+)?)-"
                       r"(\d+(?:\.\d+)?)\)'", m)
        if rm:
            ev = reference_range_evidence(
                float(rm.group(1)), float(rm.group(2)),
                dim_values, spans)
            if ev["consumed"]:
                out["meta"].setdefault(
                    "reference_range_consumed", []).append(ev)
                for b in out["bound_callouts"]:
                    if str(b.get("text")) == \
                            f"({rm.group(1)}-{rm.group(2)})":
                        b["consumed"] = True
                        b["reason"] = ev["evidence"]
                continue
            m = (f"Reference dimension '({rm.group(1)}-{rm.group(2)})' "
                 f"not consumed: {ev['evidence']} — confirm the "
                 "reference span datum faces before VERIFIED.")
        fm = re.search(r"Bound dimension '([\d.]+)' "
                       r"\(dimension_fragment, ([\d.]+) mm\)", m)
        if fm and segments:
            val = float(fm.group(2))
            bands = [(float(s["x1"]) - float(s["x0"]),
                      2.0 * float(s.get("r_in") or 0.0))
                     for s in segments if isinstance(s, dict)
                     and float(s.get("r_in") or 0.0) > 0
                     and isinstance(s.get("x0"), (int, float))
                     and isinstance(s.get("x1"), (int, float))]
            if bands:
                length, dia = min(bands, key=lambda bd: abs(bd[0] - val))
                if abs(length - val) <= 1.0:
                    m = (f"Bound dimension '{fm.group(1)}' "
                         f"({val:g} mm) is not modeled within "
                         f"±0.1 mm: nearest modeled bore band is "
                         f"Ø{dia:g} mm x {length:g} mm axial "
                         f"(Δ{abs(length - val):.2f} mm) — confirm "
                         "this is that band's depth and the section "
                         "scale before VERIFIED.")
        new_missing.append(m)
    out["missing_info"] = new_missing


def _bind_cad_context(
    drawing_path: Path,
    page_index: int,
    unclassified: List[Dict[str, Any]],
    bound_callouts: List[Dict[str, Any]],
    missing_info: List[str],
    scale_calibrated: bool,
    spec_present: bool,
    dual_scale_hint: bool = False,
    spec_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Returns {unclassified, bound_callouts, missing_info, dims,
    meta} with context-bound entries moved out of unclassified."""
    out: Dict[str, Any] = {
        "unclassified": list(unclassified or []),
        "bound_callouts": list(bound_callouts or []),
        "missing_info": list(missing_info or []),
        "dims": [], "meta": {},
    }
    needs_context = any(
        re.fullmatch(r"\d+(?:\.\d+)?", str(u.get("text") or "").strip())
        or re.fullmatch(r"[A-Z]{2,4}", str(u.get("text") or "").strip())
        for u in out["unclassified"])
    _unconsumed_bound = any(not b.get("consumed")
                            for b in out["bound_callouts"])
    if not needs_context and scale_calibrated and spec_present \
            and not dual_scale_hint and not _unconsumed_bound:
        return out
    # Spec-table consumption + precise blockers need no re-parse.
    try:
        _consume_spec_table_bound(out, drawing_path, page_index,
                                  spec_info)
        _consume_non_geometric_bound(out, drawing_path, page_index,
                                     spec_info)
        _precise_bound_blockers(out, spec_info)
    except Exception as exc:
        logger.warning("Phase 15 spec-table binding failed: %s", exc)
    try:
        from app.services.dim_line_parser import parse_vector_pdf_dimensions
        from app.services.multiview_engine import calibrate_dual_unit_scale
        from app.services.vector_pdf_reconstructor import (
                        _segment_pdf_sheet_cached as segment_pdf_sheet)
        sheet = segment_pdf_sheet(drawing_path, page_index=page_index)
        parsed = parse_vector_pdf_dimensions(
            sheet, pdf_path=drawing_path, page_index=page_index)
    except Exception as exc:
        logger.warning("Phase 14 context binding failed: %s", exc)
        return out

    mm_per_pt = parsed.get("mm_per_pt")
    dual_cal = None
    if sheet.get("dual_unit_dims"):
        dual_cal = calibrate_dual_unit_scale(
            sheet.get("views") or [], sheet["dual_unit_dims"],
            sheet.get("arrowheads"), sheet.get("thin_segs"))
        if dual_cal.get("calibrated"):
            out["meta"]["dual_unit_calibration"] = dual_cal
            if not mm_per_pt:
                mm_per_pt = dual_cal["mm_per_unit"]
    scale_ok = bool(parsed.get("scale_calibrated") and mm_per_pt) or bool(
        dual_cal and dual_cal.get("calibrated"))

    linear = parsed.get("linear_dims") or []
    used_tips = []
    for d in linear:
        if d.get("source") == "dual_unit_span":
            continue  # synthesized envelope/dim-line endpoints, not arrows
        for key in ("tip1", "tip2"):
            if d.get(key):
                used_tips.append((float(d[key][0]), float(d[key][1])))

    def _tip_used(tip) -> bool:
        return any(abs(tip[0] - u[0]) <= 1.5 and abs(tip[1] - u[1]) <= 1.5
                   for u in used_tips)

    arrows = [a for a in (sheet.get("arrowheads") or [])
              if isinstance(a, dict) and a.get("tip") and a.get("dir")]
    unit = parsed.get("unit_used") or sheet.get("units") or "mm"
    kept: List[Dict[str, Any]] = []
    for u in out["unclassified"]:
        txt = str(u.get("text") or "").strip()
        bbox = u.get("bbox")
        bound = None
        # 1. Bare numeric + unused opposing arrow pair span proof.
        if scale_ok and mm_per_pt and re.fullmatch(r"\d+(?:\.\d+)?", txt):
            value_mm = float(txt) * (25.4 if unit == "in" else 1.0)
            hits = []
            for i, a in enumerate(arrows):
                if _tip_used(a["tip"]):
                    continue
                for b in arrows[i + 1:]:
                    if _tip_used(b["tip"]):
                        continue
                    dot = (float(a["dir"][0]) * float(b["dir"][0])
                           + float(a["dir"][1]) * float(b["dir"][1]))
                    dx = float(b["tip"][0]) - float(a["tip"][0])
                    dy = float(b["tip"][1]) - float(a["tip"][1])
                    span = math.hypot(dx, dy)
                    cross = abs(dx * float(a["dir"][1])
                                - dy * float(a["dir"][0]))
                    if dot <= -0.9 and span > 3.0 and cross <= 2.5 and \
                            abs(span * mm_per_pt - value_mm) <= 0.1:
                        hits.append((span, a, b))
            if len(hits) == 1:
                span, a, b = hits[0]
                bound = {
                    "text": txt, "bbox": bbox,
                    "kind": "bound_dimension",
                    "reason": (
                        f"Linear dimension bound by arrowhead span: "
                        f"opposing arrow pair span {span:.2f} pt x "
                        f"{mm_per_pt:.5f} mm/pt = {span * mm_per_pt:.3f} "
                        f"mm matches label {txt} {unit} within "
                        f"+-0.1 mm; pair served no parsed dimension."),
                    "value_mm": round(value_mm, 4),
                    "nominal": float(txt), "unit": unit,
                    "span_pt": round(span, 3),
                    "tip1": list(a["tip"]), "tip2": list(b["tip"]),
                    "consumed": False, "matched_to": None,
                }
                out["dims"].append({
                    "id": f"ctx_dim_{len(out['dims']) + 1}",
                    "label": txt, "kind": "linear",
                    "value": float(txt), "unit": unit, "raw_text": txt,
                    "source": "arrowhead_span_context",
                    "confidence": 0.95, "tolerance": None,
                    "verified": False,
                    "notes": bound["reason"], "bbox": bbox,
                })
        # 2. Stacked qualifier under/over a parsed dimension label.
        if bound is None and bbox and re.fullmatch(r"[A-Z]{2,4}", txt):
            for d in linear:
                db = d.get("bbox")
                if not db:
                    continue
                if abs(float(bbox[0]) - float(db[0])) > 2.5:
                    continue
                gap = max(float(bbox[1]) - float(db[3]),
                          float(db[1]) - float(bbox[3]))
                height = max(float(db[3]) - float(db[1]), 1.0)
                if -0.35 * height <= gap <= 0.6 * height:
                    bound = {
                        "text": txt, "bbox": bbox,
                        "kind": "qualifier_callout",
                        "reason": (
                            f"Qualifier '{txt}' stacked directly "
                            f"adjacent to dimension label "
                            f"'{d.get('raw_text')}' with aligned left "
                            f"edges; bound as that dimension's "
                            f"qualifier fragment (meaning not guessed)."),
                        "value_mm": None, "nominal": None, "unit": unit,
                        "descriptor": txt,
                        "qualified_dimension": d.get("raw_text"),
                        "qualified_value_mm": d.get("value_mm"),
                        "consumed": True, "matched_to": d.get("raw_text"),
                    }
                    break
        if bound is not None:
            out["bound_callouts"].append(bound)
        else:
            kept.append(u)
    if len(kept) != len(out["unclassified"]):
        out["unclassified"] = kept
        rebuilt: List[str] = []
        for m in out["missing_info"]:
            if "unclassified annotation" in m:
                if kept:
                    sample = ", ".join(f"'{u['text']}'" for u in kept[:5])
                    rebuilt.append(
                        f"{len(kept)} unclassified annotation(s) require "
                        f"engineer review: {sample}.")
                continue
            rebuilt.append(m)
        out["missing_info"] = rebuilt

    # 3. Dual-unit scale/envelope binding when line calibration failed
    #    or no builder consumed the bound dims. Generic builder/view
    #    blockers are replaced by ONE precise question naming the
    #    bound envelope, spacing dims, hole leaders and stock
    #    evidence, and exactly what remains undetermined.
    if dual_cal and dual_cal.get("calibrated") and not spec_present:
        env = dual_cal.get("envelope") or []
        env_txt = ", ".join(
            f"{e['view_type']} {e['axis']} = {e['value_mm']:g} mm"
            for e in env) or "no single view extent"
        _lin = [d for d in (parsed.get("linear_dims") or [])
                if d.get("source") == "dual_unit_span"]
        _lin_txt = (f"{len(_lin)} bound linear/spacing dimension(s) "
                    f"at this scale" if _lin else "")
        _holes = [lc for lc in (parsed.get("leader_callouts") or [])
                  if (lc.get("kind") == "diameter"
                      or "ø" in str(lc.get("raw_text") or "").lower())
                  and float(lc.get("value_mm") or 0) >= 1.0]
        _hole_txt = ", ".join(
            f"{int(lc.get('quantity') or 1)}x Ø"
            f"{float(lc['value_mm']):g} mm" for lc in _holes)
        _stock = [t for t in (parsed.get("thickness_evidence") or [])
                  if t.get("value_mm")]
        _stock_txt = ", ".join(
            f"t={float(t['value_mm']):g} mm ({t.get('raw_text')})"
            for t in _stock)
        _views = sheet.get("views") or []
        _level_notes = [m for m in out["missing_info"]
                        if "levels — stepped/bent profile" in m]
        if len(_views) <= 1 and _stock:
            # Thickness evidence exists (stock callout / edge-on strip
            # dimension): never report thickness as undetermined.  What
            # remains is whether overall height equals stock (flat
            # plate) or a step/boss rises above it.
            _undetermined = (
                f"thickness evidence is bound ({_stock_txt}) but no "
                "companion elevation confirms the overall height. "
                "Question: is the overall height equal to the stock "
                "thickness (flat plate), or does a step/boss rise "
                "above it"
                + (f", and confirm the {_hole_txt} hole positions "
                   f"against the bound spacing dims" if _hole_txt
                   else "")
                + "?")
        elif len(_views) <= 1:
            _undetermined = (
                "plate thickness is genuinely undetermined — a single "
                f"{_views[0].get('view_type') if _views else 'front'} "
                "view bounds the face envelope but no elevation or "
                "thickness/stock dimension determines the third "
                "dimension. Question: what is the plate thickness"
                + (f", and confirm the {_hole_txt} hole positions "
                   f"against the bound spacing dims" if _hole_txt
                   else "")
                + "?")
        else:
            _undetermined = (
                "the stepped/bent profile geometry is not determined "
                "by the bound dimensions"
                + (f" ({'; '.join(_level_notes)})" if _level_notes
                   else "")
                + ". Question: confirm the bend/step locations and "
                  "leg/step extents"
                + (f" and which faces the {_hole_txt} hole pattern "
                   f"sits on, with its spacing from the bound dims"
                   if _hole_txt else "")
                + " before VERIFIED.")
        precise = (
            f"Scale calibrated from dual-unit dimension consensus: "
            f"{dual_cal['mm_per_unit']:.5f} mm/pt, residual "
            f"{dual_cal['residual_rel'] * 100:.3f}% over "
            f"{dual_cal['n_values']} dual-unit values; envelope bound "
            f"({env_txt})"
            + (f"; {_lin_txt}" if _lin_txt else "")
            + (f"; hole leaders: {_hole_txt}" if _hole_txt else "")
            + (f"; stock evidence: {_stock_txt}" if _stock_txt else "")
            + f". No solid built: {_undetermined} No solid has been "
              f"fabricated from the envelope alone.")
        _generic = (
            "scale could not be calibrated", "dimension-line scale",
            "no feature builder matched", "only one segmented view",
            "no top/side/detail companion view",
            "companion elevation minor extent exceeds",
            "levels — stepped/bent profile",
            "plate thickness not determined")
        out["missing_info"] = [
            m for m in out["missing_info"]
            if not any(g in m.lower() for g in _generic)]
        if precise not in out["missing_info"]:
            out["missing_info"].append(precise)
        out["meta"]["scale_calibrated"] = True
        out["meta"]["scale_residual_rel"] = dual_cal["residual_rel"]
        out["meta"]["mm_per_pt"] = dual_cal["mm_per_unit"]
        out["meta"]["envelope"] = env
    elif dual_cal and dual_cal.get("calibrated") and spec_present \
            and parsed.get("scale_basis") == "dual_unit_dims_consensus" \
            and out["missing_info"]:
        # Solid built at the dual-consensus scale with other blockers
        # standing: disclose the scale basis alongside them (a clean
        # build carries it in meta only, never as a blocker).
        env = dual_cal.get("envelope") or []
        env_txt = ", ".join(
            f"{e['view_type']} {e['axis']} = {e['value_mm']:g} mm"
            for e in env) or "no single view extent"
        disclosure = (
            f"Scale calibrated from dual-unit dimension consensus: "
            f"{dual_cal['mm_per_unit']:.5f} mm/pt, residual "
            f"{dual_cal['residual_rel'] * 100:.3f}% over "
            f"{dual_cal['n_values']} dual-unit values; envelope bound "
            f"({env_txt}); solid built at this scale, remaining "
            f"blockers above must clear before VERIFIED.")
        out["missing_info"] = [
            m for m in out["missing_info"]
            if "scale could not be calibrated" not in m.lower()
            and "dimension-line scale" not in m.lower()]
        if disclosure not in out["missing_info"]:
            out["missing_info"].append(disclosure)
        out["meta"]["scale_calibrated"] = True
        out["meta"]["scale_residual_rel"] = dual_cal["residual_rel"]
        out["meta"]["mm_per_pt"] = dual_cal["mm_per_unit"]
        out["meta"]["envelope"] = env
    return out


def _drop_bogus_top_strip(
    vb_map: Dict[str, Any],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Drop a 'top' view whose extents cannot be the part's plan view.

    On one sheet at one scale a true top view shares one extent with the
    front width and the other with the side width. An ordinate-dimension
    label strip above the front view segments as a wide shallow 'top'
    whose minor extent matches neither; feeding it to CHECK_C compares
    the model plan against a dimension strip. Only a gross mismatch
    (>40% on the better orientation) drops the view, with disclosure.
    """
    if not all(k in vb_map for k in ("front", "side", "top")):
        return vb_map, None
    try:
        fw = float(vb_map["front"]["w"])
        sw = float(vb_map["side"]["w"])
        tw, th = float(vb_map["top"]["w"]), float(vb_map["top"]["h"])
    except (TypeError, ValueError, KeyError):
        return vb_map, None
    if min(fw, sw, tw, th) <= 0:
        return vb_map, None
    err = min(
        max(abs(tw - fw) / fw, abs(th - sw) / sw),
        max(abs(tw - sw) / sw, abs(th - fw) / fw),
    )
    if err <= 0.40:
        return vb_map, None
    dropped = {"view_type": "top", "bounds": dict(vb_map["top"]),
               "extent_mismatch_rel": round(err, 3),
               "reason": "top extents match neither front width nor side "
                         "width at sheet scale (dimension-label strip, "
                         "not a plan view); excluded from CHECK_C"}
    return {k: v for k, v in vb_map.items() if k != "top"}, dropped


def _drop_invalid_silhouette_crops(
    vb_map: Dict[str, Any], preview_path: Optional[Path],
) -> Tuple[Dict[str, Any], List[str]]:
    """Drop view crops whose silhouette ink cannot be the outline.

    Embedded raster views on datasheets often draw the outer
    boundary in light gray with solid-black interior features
    (screws).  Otsu thresholding then keeps only the interior ink:
    the extracted contour union spans the crop width but barely
    half its height.  Comparing that union to the model projection
    FAILs CHECK_A on ink contrast, not geometry.  A crop is
    silhouette-valid only if the thresholded contour union spans
    >=70% of the crop in both axes (segmentation bounds come from
    the same ink); otherwise the crop is dropped so the check
    reports WARN (unverified), never a false PASS or FAIL.
    """
    if not vb_map or preview_path is None \
            or not Path(preview_path).is_file():
        return vb_map, []
    try:
        import cv2
        import numpy as _np
        img = cv2.imread(str(preview_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return vb_map, []
    except Exception:
        return vb_map, []
    kept: Dict[str, Any] = {}
    dropped: List[str] = []
    # A "section" crop that contains two or more other view crops
    # is a hatch/region blob over the whole drawing area, not a
    # section view; as a front fallback it compares the model to
    # the whole sheet region.
    _sec = vb_map.get("section")
    if isinstance(_sec, dict):
        _contained = 0
        for _vt, _b in vb_map.items():
            if _vt == "section" or not isinstance(_b, dict):
                continue
            try:
                if _b["x"] >= _sec["x"] and _b["y"] >= _sec["y"] \
                        and _b["x"] + _b["w"] <= _sec["x"] + _sec["w"] \
                        and _b["y"] + _b["h"] <= _sec["y"] + _sec["h"]:
                    _contained += 1
            except (TypeError, ValueError, KeyError):
                pass
        if _contained >= 2:
            dropped.append("section")
            vb_map = {k: v for k, v in vb_map.items()
                      if k != "section"}
    for vt, b in vb_map.items():
        if vt not in ("front", "side", "top", "section") \
                or not isinstance(b, dict):
            kept[vt] = b
            continue
        try:
            x0, y0 = max(0, int(b["x"])), max(0, int(b["y"]))
            x1 = min(img.shape[1], int(b["x"] + b["w"]))
            y1 = min(img.shape[0], int(b["y"] + b["h"]))
        except (TypeError, ValueError, KeyError):
            kept[vt] = b
            continue
        roi = img[y0:y1, x0:x1]
        if roi.size == 0 or min(roi.shape[:2]) < 8:
            kept[vt] = b
            continue
        if float(_np.mean(roi)) < 110:
            roi = cv2.bitwise_not(roi)
        _, th = cv2.threshold(
            cv2.GaussianBlur(roi, (3, 3), 0), 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        closed = cv2.morphologyEx(
            th, cv2.MORPH_CLOSE, _np.ones((5, 5), _np.uint8),
            iterations=2)
        cnts, hier = cv2.findContours(
            closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            kept[vt] = b
            continue
        tops = [i for i in range(len(cnts)) if int(hier[0][i][3]) == -1]
        if not tops:
            kept[vt] = b
            continue
        outer = max(tops, key=lambda i: cv2.contourArea(cnts[i]))
        outer_area = max(float(cv2.contourArea(cnts[outer])), 1.0)
        rects = [cv2.boundingRect(cnts[i]) for i in tops
                 if float(cv2.contourArea(cnts[i])) >= 0.08 * outer_area]
        if not rects:
            kept[vt] = b
            continue
        uw = max(r[0] + r[2] for r in rects) - min(r[0] for r in rects)
        uh = max(r[1] + r[3] for r in rects) - min(r[1] for r in rects)
        if uw >= 0.70 * roi.shape[1] and uh >= 0.70 * roi.shape[0]:
            kept[vt] = b
        else:
            dropped.append(vt)
    return kept, dropped


def _collar_precise_questions(
    suggested_params: Dict[str, Any],
) -> Optional[List[str]]:
    """Precise split/mounting questions for an end-view collar.

    Replaces the generic spec-table issues when the builder parsed
    screw-location / clamp-screw / mounting-thread evidence and
    modeled the holes at the thread major diameter: what remains
    undetermined is named exactly (gap value/unit, clearance vs
    tapped side, tapped depth), nothing else.
    """
    fg = suggested_params.get("feature_graph") or {}
    if fg.get("source") != "end_view_collar_flats":
        return None
    collar = fg.get("collar") or {}
    ev = collar.get("spec_evidence") or {}
    if not ev:
        return None
    out: List[str] = []
    r = ev.get("screw_location_r_mm")
    clamp = ev.get("clamp_screw") or {}
    if ev.get("two_piece") and r and clamp.get("major_mm"):
        gap = ""
        if ev.get("gap_text"):
            gap = (f" The stated recommended gap "
                   f"'{ev['gap_text']}'"
                   + (f" (= {ev['gap_mm']:g} mm, larger than the "
                      "collar OD allows) is unit-inconsistent — "
                      "confirm the gap value/unit."
                      if ev.get("gap_mm", 0) > collar.get("axial_mm", 0)
                      else " — confirm it is the split gap."))
        out.append(
            f"Two-piece split plane is parallel to the flats "
            f"through the centre; {ev.get('screw_count', 2)} clamp "
            f"screw(s) M{clamp['major_mm']:g}×"
            f"{clamp.get('length_mm', 0):g} at ±{r:g} mm from the "
            "centreline are modeled at the thread major diameter "
            "— confirm clearance-hole diameter/side, tapped "
            "depth, and split gap before modeling as two solids "
            "or VERIFIED." + gap)
    mount = ev.get("mounting_thread_major_mm")
    if mount and ev.get("tapped_holes_plural"):
        wall = (collar.get("flats_mm", 0)
                - collar.get("bore_mm", 0)) / 2.0
        out.append(
            f"Threaded mounting holes M{mount:g}: one centred on "
            "each flat (plural tapped holes, two flats) modeled "
            f"through the {wall:g} mm flat-to-bore wall — "
            "confirm count, axial position and tapped depth "
            "before VERIFIED.")
    return out or None


def _catalog_view_pairing(sheet_views, depiction_views, hole_count,
                          zoom, vb_map):
    """Pair catalog-sheet depictions to CHECK projections (Phase 35).

    Catalog sheets repeat the same plan depiction in a row (one per
    product variant) with a narrow elevation strip beside each plan.
    Segmentation labels the duplicates side/top/detail by position,
    so CHECK_B compared the side projection against a second plan
    and CHECK_A had no front crop at all.  Pairing by depiction
    evidence instead: the plan view is the depiction carrying the
    concentric group + the bound hole pattern; duplicate plans are
    not orthogonal projections and are dropped from the bounds map;
    the front crop is the row-aligned elevation strip beside a plan
    (same height as the plan, narrower, no hole pattern).  Returns
    (vb_map, info) or (None, {}) when no plan depiction qualifies;
    thresholds/gates unchanged, wrong solids still fail CHECK.
    """
    if not sheet_views or not depiction_views or zoom <= 0:
        return None, {}
    plans = []
    for i, dv in enumerate(depiction_views):
        holes = dv.get("holes") or {}
        conc = dv.get("concentric") or []
        if len(conc) >= 2 and holes.get("count") and \
                (not hole_count or holes["count"] == hole_count):
            plans.append(i)
    if not plans:
        return None, {}
    plan_i = max(plans, key=lambda i: len(
        depiction_views[i].get("concentric") or []))
    if plan_i >= len(sheet_views):
        return None, {}
    plan = sheet_views[plan_i]
    pb = [float(c) for c in plan["bbox"]]
    pw, ph = pb[2] - pb[0], pb[3] - pb[1]
    if pw <= 0 or ph <= 0:
        return None, {}

    def _px(bb):
        pad = 1.5 * zoom
        return {"x": round(bb[0] * zoom - pad, 1),
                "y": round(bb[1] * zoom - pad, 1),
                "w": round((bb[2] - bb[0]) * zoom + 2 * pad, 1),
                "h": round((bb[3] - bb[1]) * zoom + 2 * pad, 1)}

    def _is_plan_dup(v):
        bb = [float(c) for c in v["bbox"]]
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        return (abs(w - pw) <= 0.06 * pw and abs(h - ph) <= 0.06 * ph
                and len(v.get("circles") or []) >= 2)

    # Elevation strip: row-aligned with a plan, comparable height,
    # narrower, no hole pattern of its own.
    elev = None
    for v in sheet_views:
        if v is plan or _is_plan_dup(v):
            continue
        if v.get("classification_source") == "explicit_label" \
                and v.get("view_type") not in ("front", "section"):
            continue
        bb = [float(c) for c in v["bbox"]]
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        if not (0.55 * ph <= h <= 1.30 * ph and w <= 0.90 * pw
                and w >= 12.0):
            continue
        y_ov = min(bb[3], pb[3]) - max(bb[1], pb[1])
        if y_ov < 0.7 * min(h, ph):
            continue
        gap = max(bb[0] - pb[2], pb[0] - bb[2])
        if gap > 1.2 * pw:
            continue
        if elev is None or gap < elev[0]:
            elev = (gap, v)
    out = dict(vb_map or {})
    dropped = []
    for vt in ("side", "front"):
        b = out.get(vt)
        if not isinstance(b, dict):
            continue
        # A side/front crop the size of the plan depiction is a
        # duplicate plan, not an orthogonal projection.
        if (abs(float(b.get("w") or 0) / zoom - pw) <= 0.08 * pw
                and abs(float(b.get("h") or 0) / zoom - ph)
                <= 0.08 * ph):
            dropped.append(vt)
            out.pop(vt, None)
    # An existing front crop larger than the plan in BOTH extents
    # cannot be this part's elevation (one extent is the plan
    # extent, the other the much smaller height): it is a merged
    # multi-depiction region.  The elevation strip replaces it.
    _front_b = out.get("front")
    if elev is not None and isinstance(_front_b, dict) and \
            float(_front_b.get("w") or 0) / zoom > 1.25 * pw and \
            float(_front_b.get("h") or 0) / zoom > 1.25 * ph:
        dropped.append("front_merged_region")
        out.pop("front", None)
    out["top"] = _px(pb)
    info = {"plan_view_index": plan_i, "dropped_duplicate_plans":
            dropped, "front_source": None}
    if elev is not None and "front" not in out:
        out["front"] = _px([float(c) for c in elev[1]["bbox"]])
        info["front_source"] = "catalog_elevation_strip"
    elif "front" in out:
        info["front_source"] = "segmented_front"
    # A side crop that is the elevation strip itself (labelled
    # side, depicting length x height) is the front projection.
    if "front" not in out and isinstance(out.get("side"), dict):
        out["front"] = out.pop("side")
        info["front_source"] = "side_crop_is_elevation"
    # Side crop identical to the front elevation strip is the same
    # depiction labelled twice, not a second projection.
    if isinstance(out.get("side"), dict) and \
            isinstance(out.get("front"), dict) and all(
                abs(float(out["side"].get(k) or 0)
                    - float(out["front"].get(k) or 0)) <= 4.0
                for k in ("x", "y", "w", "h")):
        out.pop("side", None)
        dropped.append("side_same_as_front")
    return out, info



def _detail_elevation_front_bounds(
    sheet_views: List[Dict[str, Any]],
    vb_map: Dict[str, Any],
    zoom: float,
) -> Optional[Dict[str, Any]]:
    """Front-projection crop from a detail-labelled elevation companion.

    Some sheets draw the front elevation as an unlabeled companion
    stacked with the top view (edge-on plate strip + post/boss
    silhouette) and segmentation labels it "detail" because its
    width does not exactly match the top view (dimension furniture
    inflates both bboxes differently).  The builder may key on the
    detail role, but CHECK_A still needs the front crop: without it
    a correct solid caps at PARTIALLY on check_a_pass alone.  This
    returns preview-px bounds only for a unique detail view that is
    projection-stacked with the top view (x-overlap, comparable
    width, elevation aspect, substantive H/V geometry, no explicit
    detail label); anything ambiguous returns None and CHECK_A
    stays honestly unavailable.  Thresholds/gates unchanged.
    """
    if "front" in vb_map or "top" not in vb_map or zoom <= 0:
        return None
    top = next((v for v in sheet_views
                if v.get("view_type") == "top"), None)
    if top is None:
        return None
    cands = []
    for v in sheet_views:
        if v.get("view_type") != "detail" \
                or v.get("classification_source") == "explicit_label":
            continue
        w, h = float(v.get("w") or 0), float(v.get("h") or 0)
        segs = v.get("segs") or []
        if w < 40.0 or not (0.12 <= h / w <= 0.85) or len(segs) < 20:
            continue
        if not (0.55 * top["w"] <= w <= 1.25 * top["w"]):
            continue
        bb, tb = v["bbox"], top["bbox"]
        overlap = min(bb[2], tb[2]) - max(bb[0], tb[0])
        if overlap < 0.5 * min(w, top["w"]):
            continue
        stacked = bb[1] >= tb[3] - 0.10 * top["h"] \
            or bb[3] <= tb[1] + 0.10 * top["h"]
        if not stacked:
            continue
        tot = diag = 0.0
        for x1, y1, x2, y2 in segs:
            ln = math.hypot(x2 - x1, y2 - y1)
            tot += ln
            if abs(x1 - x2) >= 0.35 and abs(y1 - y2) >= 0.35:
                diag += ln
        if tot <= 0 or diag / tot >= 0.50:
            continue
        cands.append(v)
    if len(cands) != 1:
        return None
    v = cands[0]
    x0, y0, x1, y1 = (float(c) for c in v["bbox"])
    pad = 1.5 * zoom
    return {
        "x": round(x0 * zoom - pad, 1),
        "y": round(y0 * zoom - pad, 1),
        "w": round((x1 - x0) * zoom + 2 * pad, 1),
        "h": round((y1 - y0) * zoom + 2 * pad, 1),
    }


# ---------------------------------------------------------------------------
# Phase 13: sheet-metal housing continuation-section reconciliation.
# Section views on a merged continuation sheet are assigned to housing
# faces by extent (panel W x H, end wall W x D) and, for end walls, by
# the cutting-plane label position on the dimension page (label above
# the front view = top wall, below = bottom wall). Features are modeled
# ONLY when loop geometry in the section view identifies them and every
# position/size snaps to an ingested dimension (identification tolerance
# for the profile-coordinate datum offset; modeled values are the
# dimension values). Anything not fully determined (insert install-hole
# diameter, grille/recess ambiguity, undimensioned bend radius) stays a
# precise named blocker. No gate is loosened.
# ---------------------------------------------------------------------------

_INSERT_RE = re.compile(
    r"(?:(\d+)\s*[xX]\s*)?([A-Za-z0-9][A-Za-z0-9\-]*?-M(\d+(?:\.\d+)?)"
    r"[A-Za-z0-9\-]*)\s+Inserts?\b", re.IGNORECASE)
_BARE_NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")


def _snap_to_dims(measured, candidates, max_offset=3.5, tol=0.30):
    """Snap measured coords to dimension values with one datum offset.

    Returns (offset, [dim values]) when every measured coordinate snaps
    within tol under a single offset (|offset| <= max_offset), else None.
    """
    if not measured or not candidates:
        return None
    best = None
    for m in measured:
        for c in candidates:
            off = c - m
            if abs(off) > max_offset:
                continue
            snapped, err = [], 0.0
            for mm in measured:
                near = min(candidates, key=lambda c2: abs(c2 - (mm + off)))
                if abs(near - (mm + off)) > tol:
                    snapped = None
                    break
                snapped.append(near)
                err += abs(near - (mm + off))
            if snapped is not None and (best is None or err < best[0]):
                best = (err, off, snapped)
    return (best[1], best[2]) if best else None


def _loop_box(loop):
    pts = loop.get("polygon") or []
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys), len(pts))


def _face_plane_dict(origin, normal):
    return {"kind": "face", "plane": "XY", "offset": 0.0,
            "origin": [round(float(v), 3) for v in origin],
            "normal": [float(v) for v in normal],
            "x_dir": [1.0, 0.0, 0.0]}


def _reconcile_housing_sections(pdf_path, sel_page, ingest, spec, fdg,
                                missing_info, extra_meta):
    """Reconcile continuation section dims against the housing solid.

    Mutates spec operations / fdg features / missing_info / extra_meta
    in place; returns a report dict, or None when the evidence does not
    support reconciliation (original blockers then stand untouched).
    """
    fg = spec.get("feature_graph") or {}
    if fg.get("source") != "vector_pdf_sheet_metal_housing":
        return None
    W = float(spec.get("length") or 0.0)
    D = float(spec.get("width") or 0.0)
    H = float(fg.get("total_height_mm") or 0.0)
    wall_depth = float(fg.get("wall_depth_mm") or 0.0)
    t = float(fg.get("stock_thickness_mm") or spec.get("height") or 0.0)
    if min(W, D, H, wall_depth, t) <= 0:
        return None
    ops = spec.setdefault("operations", [])
    feats = (fdg or {}).setdefault("features", []) if isinstance(fdg, dict) else []

    from app.services.dim_line_parser import parse_vector_pdf_dimensions
    from app.services.vector_pdf_reconstructor import (
                        _segment_pdf_sheet_cached as segment_pdf_sheet)
    from app.services.vector_pdf_reconstructor import _extract_view_profile

    # Cutting-plane label side on the dimension page (above front view
    # = top end wall, below = bottom end wall).
    label_side = {}
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        try:
            all_text = "\n".join(doc[i].get_text() or "" for i in range(len(doc)))
            sel_words = doc[sel_page].get_text("words")
        finally:
            doc.close()
        sel_sheet = segment_pdf_sheet(pdf_path, page_index=sel_page)
        front = next((v for v in sel_sheet.get("views") or []
                      if v.get("view_type") == "front"), None)
        if front is not None:
            fx0, fy0, fx1, fy1 = [float(c) for c in front["bbox"]]
            for w in sel_words:
                if len(w[4]) == 1 and w[4].isalpha() and fx0 - 40 <= w[0] <= fx1 + 40:
                    if w[3] < fy0:
                        label_side.setdefault(w[4].upper(), "top")
                    elif w[1] > fy1:
                        label_side.setdefault(w[4].upper(), "bottom")
    except Exception:
        all_text = ""

    modeled, blockers, classified = [], [], []
    views_info = []
    for pi in ingest.get("merged_pages") or []:
        sheet = segment_pdf_sheet(pdf_path, page_index=pi)
        parsed = parse_vector_pdf_dimensions(sheet, pdf_path=pdf_path,
                                             page_index=pi)
        mm = float(parsed.get("mm_per_pt") or 0.0)
        if mm <= 0:
            continue
        labels = {}
        for v in ingest.get("views") or []:
            if v.get("page_index") == pi and v.get("label"):
                b = v["bounds_pt"]
                labels[(round(b["x"], 1), round(b["y"], 1))] = v["label"]
        for vi, view in enumerate(sheet.get("views") or []):
            vw, vh = view["w"] * mm, view["h"] * mm
            if abs(vw - W) <= 1.0 and abs(vh - H) <= 1.0:
                face = "panel"
            elif abs(vw - W) <= 1.0 and abs(vh - D) <= 1.0:
                face = "endwall"
            else:
                continue
            bx = view["bbox"]
            label = labels.get((round(float(bx[0]), 1), round(float(bx[1]), 1)))
            letter = None
            m = _SECTION_LABEL_RE.search(label or "")
            if m:
                letter = m.group(1).upper()
            if face == "endwall":
                face = label_side.get(letter or "")
                if face not in ("top", "bottom"):
                    blockers.append(
                        f"Continuation section {label or 'view'} is an end-wall "
                        f"face ({W:g}×{D:g} mm) but its cutting-plane label "
                        "position does not unambiguously assign it to the top "
                        "or bottom wall — its features are not modeled.")
                    continue
            dims = [d for d in parsed.get("linear_dims") or []
                    if d.get("view_index") == vi]
            # Leaders / remaining callouts assigned to nearest view bbox.
            def _near(item_bbox):
                if not item_bbox:
                    return False
                cx = 0.5 * (item_bbox[0] + item_bbox[2])
                cy = 0.5 * (item_bbox[1] + item_bbox[3])
                dists = []
                for v2 in sheet.get("views") or []:
                    b2 = v2["bbox"]
                    dists.append(math.hypot(max(b2[0] - cx, 0.0, cx - b2[2]),
                                            max(b2[1] - cy, 0.0, cy - b2[3])))
                mine = math.hypot(max(bx[0] - cx, 0.0, cx - bx[2]),
                                  max(bx[1] - cy, 0.0, cy - bx[3]))
                return mine <= min(dists) + 1e-6
            leaders = [lc for lc in parsed.get("leader_callouts") or []
                       if _near(lc.get("bbox"))]
            remaining = [r for r in parsed.get("remaining_callouts") or []
                         if _near(r.get("bbox"))]
            profile = _extract_view_profile(view, mm) or {}
            loops = [b for b in (_loop_box(l) for l in profile.get("loops") or [])
                     if b]
            views_info.append({
                "face": face, "label": label, "page": pi + 1, "dims": dims,
                "leaders": leaders, "remaining": remaining, "loops": loops,
                "page_remaining": parsed.get("remaining_callouts") or [],
                "outer": profile.get("polygon") or [],
            })
    if not views_info:
        return None

    def h_candidates(info, span):
        vals = [float(d["value_mm"]) for d in info["dims"]
                if d.get("axis") == "H" and isinstance(d.get("value_mm"), (int, float))]
        return sorted(set(vals + [span - v for v in vals]))

    def v_candidates(info, span):
        vals = [float(d["value_mm"]) for d in info["dims"]
                if d.get("axis") == "V" and isinstance(d.get("value_mm"), (int, float))]
        return sorted(set(vals + [span - v for v in vals]))

    def csk_spec(info):
        """(thru_dia, qty, csk_dia) from leader + bare countersink value."""
        thru = [(float(lc["value_mm"]), int(lc.get("quantity") or 1))
                for lc in info["leaders"] if lc.get("kind") == "diameter"
                and isinstance(lc.get("value_mm"), (int, float))]
        # Bare countersink value may sit between views and assign to a
        # neighbour; page-level values are admitted only when the loop
        # pairs in this view prove the diameter (checked by caller).
        bare = [float(r["text"]) for r in info.get("page_remaining") or []
                if _BARE_NUM_RE.match(str(r.get("text") or "").strip())]
        for dia, qty in thru:
            csk = [b for b in bare if dia + 0.5 < b < dia + 6.0]
            if qty >= 2 and csk:
                return dia, qty, csk[0]
        return None

    def circle_pairs(info, dia_a, dia_b):
        """Concentric loop pairs with diameters near dia_a / dia_b."""
        circ = []
        for (x0, y0, x1, y1, n) in info["loops"]:
            w, h = x1 - x0, y1 - y0
            if abs(w - h) <= 0.35 and 1.5 <= w <= 12.0:
                circ.append((0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (w + h)))
        pairs = []
        for cx, cy, d in circ:
            if abs(d - dia_b) <= 0.45 and any(
                    abs(d2 - dia_a) <= 0.45 and math.hypot(cx - cx2, cy - cy2) <= 0.4
                    for cx2, cy2, d2 in circ):
                if not any(math.hypot(cx - px, cy - py) <= 0.4 for px, py in pairs):
                    pairs.append((cx, cy))
        return pairs

    def add_hole_csk(op_id, name, origin, normal, thru_d, csk_d):
        ops.append({
            "id": op_id, "name": name, "op_type": "hole",
            "sketch_plane": _face_plane_dict(origin, normal),
            "entities": [], "constraints": [],
            "params": {"diameter": thru_d, "hole_type": "countersink",
                       "cs_diameter": csk_d, "depth": round(t + 0.5, 3),
                       "x": 0.0, "y": 0.0}})

    def add_wall_cut(op_id, name, face, entity):
        z = H / 2.0 + 1.0 if face == "top" else -H / 2.0 - 1.0
        ops.append({
            "id": op_id, "name": name, "op_type": "extrude_cut",
            "sketch_plane": _face_plane_dict([0, 0, z], [0, 0, 1]),
            "entities": [entity], "constraints": [],
            "params": {"depth": round(t + 2.0, 3),
                       "direction": "-" if face == "top" else "+",
                       "both": False}})

    insert_notes = []
    for info in views_info:
        face, label = info["face"], info["label"] or info["face"]
        # Threaded-insert callouts: classify generically; positions may
        # be determined but install-hole diameter is not dimensioned.
        for r in info["remaining"]:
            m = _INSERT_RE.search(str(r.get("text") or ""))
            if m:
                qty = int(m.group(1) or 1)
                classified.append({
                    "text": r["text"], "kind": "threaded_insert",
                    "quantity": qty, "thread": f"M{m.group(3)}",
                    "code": m.group(2), "face": face, "section": label,
                    "page_index": info["page"] - 1,
                    "source_page": info["page"],
                    "provenance": f"continuation sheet page {info['page']}",
                    "reason": "Threaded insert callout (quantity + insert "
                              "code with metric thread); install-hole "
                              "diameter not dimensioned."})
                insert_notes.append((face, label, qty, m.group(2),
                                     f"M{m.group(3)}"))
        cs = csk_spec(info)
        if cs:
            thru_d, qty, csk_d = cs
            pairs = circle_pairs(info, thru_d, csk_d)
            if len(pairs) == qty:
                classified.append({
                    "text": f"{csk_d:g}", "kind": "countersink_diameter",
                    "value_mm": csk_d, "quantity": qty, "face": face,
                    "section": label, "page_index": info["page"] - 1,
                    "source_page": info["page"],
                    "provenance": f"continuation sheet page {info['page']}",
                    "reason": f"Countersink diameter paired with "
                              f"{qty}X Ø{thru_d:g} THRU leader and "
                              f"{qty} concentric Ø{csk_d:g}/Ø{thru_d:g} "
                              "loop pairs in the section view."})
                if face == "panel":
                    # Match section hole centres (mirrored view) to the
                    # modeled panel holes; csk on the viewed (inner) face.
                    panel_ops = [o for o in ops
                                 if str(o.get("id", "")).startswith("panel_hole_")]
                    matched = []
                    for o in panel_ops:
                        org = o["sketch_plane"]["origin"]
                        dx, dy = W / 2.0 - org[0], org[2] + H / 2.0
                        near = [(math.hypot(cx - dx, cy - dy), cx, cy)
                                for cx, cy in pairs]
                        dist, cx, cy = min(near)
                        if dist <= 3.5:
                            matched.append((o, dist, cx - dx, cy - dy))
                    offs = [(a, b) for _o, _d, a, b in matched]
                    consistent = matched and all(
                        abs(a - offs[0][0]) <= 0.5 and abs(b - offs[0][1]) <= 0.5
                        for a, b in offs)
                    if len(matched) == qty and consistent:
                        for o, _d, _a, _b in matched:
                            org = o["sketch_plane"]["origin"]
                            for e in o.get("entities") or []:
                                if e.get("kind") == "circle":
                                    e["r"] = round(thru_d / 2.0, 3)
                            add_hole_csk(
                                f"{o['id']}_csk",
                                f"Panel countersink Ø{csk_d:g} (Ø{thru_d:g} thru)",
                                [org[0], 0.0, org[2]], [0, 1, 0], thru_d, csk_d)
                            feats.append({
                                "id": f"{o['id']}_csk", "feature_type": "countersink",
                                "source_view": "section",
                                "explicit_or_inferred": "explicit",
                                "position_mm": [org[0], 0.0, org[2]],
                                "orientation": [0.0, 1.0, 0.0],
                                "params": {"diameter_mm": thru_d,
                                           "countersink_diameter_mm": csk_d,
                                           "depth_mm": t}})
                        modeled.append(
                            f"{label}: {qty} panel holes corrected to "
                            f"Ø{thru_d:g} thru with Ø{csk_d:g} countersink "
                            "on the inner panel face")
                        info["csk_done"] = True
                else:
                    xs = _snap_to_dims([p[0] for p in pairs],
                                       h_candidates(info, W))
                    depth_meas = [(D - p[1]) if face == "top" else p[1]
                                  for p in pairs]
                    ds = _snap_to_dims(depth_meas, v_candidates(info, D))
                    if xs and ds and len(set(ds[1])) == 1:
                        depth = ds[1][0]
                        z = H / 2.0 if face == "top" else -H / 2.0
                        normal = [0, 0, 1] if face == "top" else [0, 0, -1]
                        for i, x_left in enumerate(sorted(xs[1]), 1):
                            add_hole_csk(
                                f"{face}_tab_hole_{i}",
                                f"{face} flange-tab hole Ø{thru_d:g} "
                                f"countersink Ø{csk_d:g}",
                                [x_left - W / 2.0, depth - t, z], normal,
                                thru_d, csk_d)
                            feats.append({
                                "id": f"{face}_tab_hole_{i}",
                                "feature_type": "countersink",
                                "source_view": "section",
                                "explicit_or_inferred": "explicit",
                                "position_mm": [round(x_left - W / 2.0, 3),
                                                round(depth - t, 3), z],
                                "orientation": [float(normal[0]),
                                                float(normal[1]),
                                                float(normal[2])],
                                "params": {"diameter_mm": thru_d,
                                           "countersink_diameter_mm": csk_d,
                                           "depth_mm": t,
                                           "x_from_left_mm": x_left,
                                           "depth_from_back_mm": depth}})
                        modeled.append(
                            f"{label}: {qty} {face} flange-tab holes "
                            f"Ø{thru_d:g} thru / Ø{csk_d:g} countersink at "
                            f"x={sorted(xs[1])} mm, depth {depth:g} mm")
                        info["csk_done"] = True
                        info["x_offset"], info["d_offset"] = xs[0], ds[0]
            if not info.get("csk_done"):
                blockers.append(
                    f"{label}: {qty}X Ø{thru_d:g} THRU / Ø{csk_d:g} "
                    f"countersink holes on the {face} face could not be "
                    "position-matched to dimensioned centres — not modeled.")
        if face == "panel":
            continue
        # End-wall vent slots: quantity callouts (ends + width) + loops.
        # Slot loops may fragment where a centre line crosses them;
        # cluster fragments sharing a centre-x into one slot.
        _raw_slots = sorted(
            [(x0, y0, x1, y1) for (x0, y0, x1, y1, n) in info["loops"]
             if 2.5 <= (x1 - x0) <= 6.0 and (y1 - y0) >= 10.0],
            key=lambda b: 0.5 * (b[0] + b[2]))
        slot_loops = []
        for b in _raw_slots:
            if slot_loops and abs(0.5 * (b[0] + b[2])
                                  - 0.5 * (slot_loops[-1][0]
                                           + slot_loops[-1][2])) <= 1.0:
                a = slot_loops[-1]
                slot_loops[-1] = (min(a[0], b[0]), min(a[1], b[1]),
                                  max(a[2], b[2]), max(a[3], b[3]))
            else:
                slot_loops.append(b)
        qty_dims = []
        for r in info.get("page_remaining") or []:
            m = re.match(r"(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)$",
                         str(r.get("text") or "").strip())
            if m:
                qty_dims.append((int(m.group(1)), float(m.group(2))))
        slot_qty = [q for q, _v in qty_dims if q == len(slot_loops) and q >= 4]
        if slot_loops and slot_qty:
            vals = sorted(v for q, v in qty_dims if q == slot_qty[0])
            xs = _snap_to_dims([0.5 * (a + c) for a, _b, c, _d in slot_loops],
                               h_candidates(info, W))
            if len(vals) >= 3 and xs:
                width, end_a, end_b = vals[0], vals[1], vals[-1]
                length = (end_b - end_a) + width
                depth_c = 0.5 * (end_a + end_b)
                meas_w = sorted(c - a for a, _b, c, _d in slot_loops)
                if abs(meas_w[len(meas_w) // 2] - width) <= 0.6:
                    for i, x_left in enumerate(sorted(xs[1]), 1):
                        add_wall_cut(
                            f"{face}_vent_slot_{i}",
                            f"{face} wall vent slot {width:g}×{length:g} mm",
                            face,
                            {"id": f"{face}_vent_slot_{i}_e", "kind": "slot",
                             "cx": round(x_left - W / 2.0, 3),
                             "cy": round(depth_c - t, 3),
                             "length": round(length, 3), "width": width,
                             "angle_deg": 90.0})
                        feats.append({
                            "id": f"{face}_vent_slot_{i}",
                            "feature_type": "slot", "source_view": "section",
                            "explicit_or_inferred": "explicit",
                            "position_mm": [round(x_left - W / 2.0, 3),
                                            round(depth_c - t, 3),
                                            H / 2.0 if face == "top" else -H / 2.0],
                            "orientation": [0.0, 0.0, 1.0],
                            "params": {"width_mm": width,
                                       "length_mm": round(length, 3),
                                       "depth_mm": t,
                                       "x_from_left_mm": x_left,
                                       "depth_from_back_mm": depth_c}})
                    modeled.append(
                        f"{label}: {len(xs[1])} {face}-wall vent slots "
                        f"{width:g}×{length:g} mm at x={sorted(xs[1])} mm, "
                        f"depth {end_a:g}–{end_b:g} mm")
                    info.setdefault("x_offset", xs[0])
        # Rectangular loops: empty = through cutout; containing slot
        # loops = grille/recess ambiguity (blocker, never guessed).
        rect_loops = [(x0, y0, x1, y1) for (x0, y0, x1, y1, n) in info["loops"]
                      if (x1 - x0) >= 10.0 and (y1 - y0) >= 10.0
                      and (x1 - x0) < W - 20.0 and (y1 - y0) < D - 5.0]
        for ri, (x0, y0, x1, y1) in enumerate(rect_loops, 1):
            xoff = info.get("x_offset", 0.0)
            doff = info.get("d_offset", 0.0)
            def snap1(meas, cands, off):
                near = min(cands, key=lambda c: abs(c - (meas + off))) if cands else None
                return near if near is not None and abs(near - (meas + off)) <= 0.35 else None
            xa = snap1(x0, h_candidates(info, W), xoff)
            xb = snap1(x1, h_candidates(info, W), xoff)
            da_meas = (D - y1) if face == "top" else y0
            db_meas = (D - y0) if face == "top" else y1
            da = snap1(da_meas, v_candidates(info, D), doff if face != "top" else 0.0)
            db = snap1(db_meas, v_candidates(info, D), doff if face != "top" else 0.0)
            if None in (xa, xb, da, db):
                blockers.append(
                    f"{label}: rectangular feature on the {face} wall "
                    f"(measured {x1 - x0:.1f}×{y1 - y0:.1f} mm) has edges "
                    "that do not all snap to ingested dimensions — not modeled.")
                continue
            inner_slots = [s for s in slot_loops
                           if s[0] >= x0 - 0.5 and s[2] <= x1 + 0.5
                           and s[1] >= y0 - 0.5 and s[3] <= y1 + 0.5]
            if inner_slots:
                blockers.append(
                    f"{label}: {face}-wall rectangular feature "
                    f"x={xa:g}–{xb:g} mm, depth {da:g}–{db:g} mm contains "
                    f"{len(inner_slots)} slot loop(s) with no callout "
                    "determining whether the rectangle is a through "
                    "cutout, recess or grille frame — not modeled; "
                    "confirm its construction.")
                continue
            add_wall_cut(
                f"{face}_rect_cutout_{ri}",
                f"{face} wall rectangular cutout {xb - xa:g}×{db - da:g} mm",
                face,
                {"id": f"{face}_rect_cutout_{ri}_e", "kind": "rect",
                 "cx": round(0.5 * (xa + xb) - W / 2.0, 3),
                 "cy": round(0.5 * (da + db) - t, 3),
                 "w": round(xb - xa, 3), "h": round(db - da, 3),
                 "angle_deg": 0.0})
            feats.append({
                "id": f"{face}_rect_cutout_{ri}", "feature_type": "cutout",
                "source_view": "section", "explicit_or_inferred": "explicit",
                "position_mm": [round(0.5 * (xa + xb) - W / 2.0, 3),
                                round(0.5 * (da + db) - t, 3),
                                H / 2.0 if face == "top" else -H / 2.0],
                "orientation": [0.0, 0.0, 1.0],
                "params": {"length_mm": round(xb - xa, 3),
                           "width_mm": round(db - da, 3), "depth_mm": t,
                           "x_from_left_mm": xa, "depth_from_back_mm": da}})
            modeled.append(
                f"{label}: {face}-wall rectangular cutout "
                f"x={xa:g}–{xb:g} mm, depth {da:g}–{db:g} mm")
        # Single through hole (leader diameter, qty 1, loop-identified).
        for lc in info["leaders"]:
            if lc.get("kind") != "diameter" or int(lc.get("quantity") or 1) != 1:
                continue
            dia = float(lc["value_mm"])
            loops_d = []
            for (x0, y0, x1, y1, n) in info["loops"]:
                if abs((x1 - x0) - dia) > 0.5 or abs((y1 - y0) - dia) > 0.5:
                    continue
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                # Exclude countersink outer circles (concentric partner).
                if any(abs((a2 - a) - dia) > 1.0
                       and math.hypot(0.5 * (a + a2) - cx,
                                      0.5 * (b + b2) - cy) <= 0.4
                       for (a, b, a2, b2, _n) in info["loops"]
                       if abs((a2 - a) - (b2 - b)) <= 0.35):
                    continue
                loops_d.append((cx, cy))
            if len(loops_d) != 1:
                continue
            # Single centre: snap with the view datum offsets proven by
            # the countersink pattern (free offset would be ambiguous).
            def _snap_prior(meas, cands, off):
                if off is None or not cands:
                    return None
                near = min(cands, key=lambda c: abs(c - (meas + off)))
                return near if abs(near - (meas + off)) <= 0.35 else None
            x_left = _snap_prior(loops_d[0][0], h_candidates(info, W),
                                 info.get("x_offset"))
            d_meas = (D - loops_d[0][1]) if face == "top" else loops_d[0][1]
            depth = _snap_prior(d_meas, v_candidates(info, D),
                                info.get("d_offset", 0.0) if face != "top"
                                else 0.0)
            if x_left is not None and depth is not None:
                add_wall_cut(
                    f"{face}_hole_d{dia:g}",
                    f"{face} wall hole Ø{dia:g} thru", face,
                    {"id": f"{face}_hole_e", "kind": "circle",
                     "cx": round(x_left - W / 2.0, 3),
                     "cy": round(depth - t, 3), "r": round(dia / 2.0, 3)})
                feats.append({
                    "id": f"{face}_hole_d{dia:g}",
                    "feature_type": "through_hole", "source_view": "section",
                    "explicit_or_inferred": "explicit",
                    "position_mm": [round(x_left - W / 2.0, 3),
                                    round(depth - t, 3),
                                    H / 2.0 if face == "top" else -H / 2.0],
                    "orientation": [0.0, 0.0, 1.0],
                    "params": {"diameter_mm": dia, "depth_mm": t,
                               "x_from_left_mm": x_left,
                               "depth_from_back_mm": depth}})
                modeled.append(
                    f"{label}: {face}-wall Ø{dia:g} thru hole at "
                    f"x={x_left:g} mm, depth {depth:g} mm")

    # Flange-tab extent + corner radius: builder measured the straight
    # edge between corner arcs; section dims give inset/step + R leader.
    tab_ops = [o for o in ops if str(o.get("id", "")).startswith("tab_")]
    r_leaders = [(float(lc["value_mm"]), int(lc.get("quantity") or 1))
                 for info in views_info for lc in info["leaders"]
                 if lc.get("kind") == "fillet_radius"]
    bare_vals = [float(r["text"]) for info in views_info
                 for r in info["remaining"]
                 if _BARE_NUM_RE.match(str(r.get("text") or "").strip())]
    if len(tab_ops) == 2 and r_leaders:
        radius, r_qty = r_leaders[0]
        ent = (tab_ops[0].get("entities") or [{}])[0]
        straight_l = float(ent.get("cx") or 0.0) - float(ent.get("w") or 0.0) / 2.0 + W / 2.0
        straight_r = float(ent.get("cx") or 0.0) + float(ent.get("w") or 0.0) / 2.0 + W / 2.0
        inset = next((v for v in bare_vals
                      if abs((v + radius) - straight_l) <= 0.35), None)
        step_vals = [float(d["value_mm"]) for info in views_info
                     for d in info["dims"] if d.get("axis") == "H"
                     and isinstance(d.get("value_mm"), (int, float))]
        step = next((v for v in step_vals
                     if abs((v - radius) - straight_r) <= 0.35), None)
        if inset is not None and step is not None and r_qty == 2 * len(tab_ops):
            tab_w = step - inset
            for o in tab_ops:
                e = (o.get("entities") or [{}])[0]
                e["cx"] = round(0.5 * (inset + step) - W / 2.0, 3)
                e["w"] = round(tab_w, 3)
                face = "top" if o["id"].endswith("top") else "bottom"
                y_front = D - t
                for side, x_edge in (("left", inset), ("right", step)):
                    sgn = 1.0 if side == "left" else -1.0
                    x_in = x_edge + sgn * radius
                    arc_mid_x = x_in - sgn * radius / math.sqrt(2.0)
                    arc_mid_y = (y_front - radius) + radius / math.sqrt(2.0)
                    pts = [(x_edge - W / 2.0, y_front - radius),
                           (x_edge - W / 2.0, y_front),
                           (x_in - W / 2.0, y_front)]
                    ents = [
                        {"id": f"{o['id']}_corner_{side}_l1", "kind": "line",
                         "x1": round(pts[0][0], 3), "y1": round(pts[0][1], 3),
                         "x2": round(pts[1][0], 3), "y2": round(pts[1][1], 3)},
                        {"id": f"{o['id']}_corner_{side}_l2", "kind": "line",
                         "x1": round(pts[1][0], 3), "y1": round(pts[1][1], 3),
                         "x2": round(pts[2][0], 3), "y2": round(pts[2][1], 3)},
                        {"id": f"{o['id']}_corner_{side}_arc", "kind": "arc",
                         "x1": round(pts[2][0], 3), "y1": round(pts[2][1], 3),
                         "xm": round(arc_mid_x - W / 2.0, 3),
                         "ym": round(arc_mid_y, 3),
                         "x2": round(x_in - W / 2.0, 3),
                         "y2": round(y_front - radius, 3)},
                        {"id": f"{o['id']}_corner_{side}_l3", "kind": "line",
                         "x1": round(x_in - W / 2.0, 3),
                         "y1": round(y_front - radius, 3),
                         "x2": round(pts[0][0], 3), "y2": round(pts[0][1], 3)},
                    ]
                    z = H / 2.0 + 1.0 if face == "top" else -H / 2.0 - 1.0
                    ops.append({
                        "id": f"{o['id']}_corner_{side}_r{radius:g}",
                        "name": f"{face} flange-tab corner R{radius:g}",
                        "op_type": "extrude_cut",
                        "sketch_plane": _face_plane_dict([0, 0, z], [0, 0, 1]),
                        "entities": ents, "constraints": [],
                        "params": {"depth": round(t + 2.0, 3),
                                   "direction": "-" if face == "top" else "+",
                                   "both": False}})
            for f in feats:
                if f.get("id") in ("tab_top", "tab_bottom"):
                    f.setdefault("params", {})["length_mm"] = round(tab_w, 3)
                if f.get("id") == "outer_envelope":
                    f.setdefault("params", {})["tab_width_mm"] = round(tab_w, 3)
            classified.append({
                "text": f"{inset:g}", "kind": "ordinate_dimension",
                "value_mm": inset, "face": "top/bottom flange tabs",
                "provenance": "continuation sheet",
                "reason": f"Flange-tab inset ordinate: straight tab edge "
                          f"starts at inset+R{radius:g} as modeled; tab "
                          f"extent {inset:g}–{step:g} mm."})
            modeled.append(
                f"flange tabs corrected to x={inset:g}–{step:g} mm "
                f"(width {tab_w:g} mm) with R{radius:g} front corners "
                f"({r_qty}X)")

    if insert_notes:
        desc = "; ".join(f"{q}X {code} ({thread}) on the {face} face "
                         f"({label})" for face, label, q, code, thread
                         in insert_notes)
        blockers.append(
            f"Threaded inserts not modeled: {desc} — insert positions are "
            "dimensioned in the section views but the install-hole "
            "diameter / insert geometry is not dimensioned anywhere on "
            "the drawing; confirm install-hole diameter before VERIFIED.")

    # Bend radius: exhaustive text search across all sheets.
    bend_dim = re.search(r"bend[^\n]{0,40}?(?:R\s?\d|radius\s*\d)",
                         all_text, re.IGNORECASE)
    if not bend_dim:
        blockers.append(
            f"Sheet-metal bend inside radius is not dimensioned anywhere "
            f"on the drawing (notes and section views searched; stock "
            f"{t:g} mm) — bends modeled sharp; what is the bend inside "
            "radius (and seam-weld corner construction) before VERIFIED?")

    if not modeled:
        return None
    # Replace the generic housing/continuation blockers with the precise
    # remaining ones; modeled features are disclosed in the report.
    keep = [m for m in missing_info
            if "Sheet-metal housing wall features" not in m
            and "Sheet-metal housing bend inside radius" not in m
            and not m.startswith("Continuation sheet page")]
    missing_info[:] = keep + blockers
    # Move reconciled unclassified callouts to bound with classification.
    if extra_meta is not None:
        done_texts = {c["text"] for c in classified}
        done_nums = {float(c["text"]) for c in classified
                     if _BARE_NUM_RE.match(str(c["text"]))}
        def _done(c):
            txt = str(c.get("text"))
            return txt in done_texts or (
                _BARE_NUM_RE.match(txt) and float(txt) in done_nums)
        extra_meta["unclassified_callouts"] = [
            c for c in extra_meta.get("unclassified_callouts") or []
            if not _done(c)]
        bound = list(extra_meta.get("bound_callouts") or [])
        for c in classified:
            if not any(str(b.get("text")) == c["text"]
                       and b.get("kind") == c["kind"] for b in bound):
                bound.append(c)
        extra_meta["bound_callouts"] = bound
        extra_meta.setdefault("multi_page", {})["housing_reconciliation"] = {
            "modeled": modeled, "remaining_blockers": blockers,
            "classified_callouts": classified,
        }
    return {"modeled": modeled, "blockers": blockers,
            "classified": classified}


def _poly_bbox(pts: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _poly_area(pts: List[Tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    a = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        a += x1 * y2 - x2 * y1
    return abs(a) * 0.5


def _is_axis_aligned_rect(pts: List[Tuple[float, float]], tol: float = 0.4) -> bool:
    if len(pts) < 4:
        return False
    clean = list(pts)
    if len(clean) >= 2 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) < tol:
        clean = clean[:-1]
    if len(clean) != 4:
        return False
    x0, y0, x1, y1 = _poly_bbox(clean)
    area_box = (x1 - x0) * (y1 - y0)
    if area_box <= 1.0:
        return False
    return abs(_poly_area(clean) - area_box) / area_box < 0.04


def _cluster_dxf_views(parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Cluster DXF entities into separated orthographic/sectional views using connected bounding boxes."""
    raw_items: List[Dict[str, Any]] = []
    for ln in parsed.get("lines", []):
        if ln.get("line_type") in ("dimension",):
            continue
        b = (min(ln["x1"], ln["x2"]), min(ln["y1"], ln["y2"]), max(ln["x1"], ln["x2"]), max(ln["y1"], ln["y2"]))
        raw_items.append({"kind": "line", "bbox": b, "obj": ln})
    for c in parsed.get("circles", []):
        cx, cy, r = c["cx"], c["cy"], c["radius"]
        raw_items.append({"kind": "circle", "bbox": (cx - r, cy - r, cx + r, cy + r), "obj": c})
    for a in parsed.get("arcs", []):
        cx, cy, r = a["cx"], a["cy"], a["radius"]
        raw_items.append({"kind": "arc", "bbox": (cx - r, cy - r, cx + r, cy + r), "obj": a})
    for pl in parsed.get("polylines", []):
        if not pl.get("points"):
            continue
        raw_items.append({"kind": "polyline", "bbox": _poly_bbox(pl["points"]), "obj": pl})

    if not raw_items:
        return []

    global_x0 = min(it["bbox"][0] for it in raw_items)
    global_x1 = max(it["bbox"][2] for it in raw_items)
    global_y0 = min(it["bbox"][1] for it in raw_items)
    global_y1 = max(it["bbox"][3] for it in raw_items)
    # Gap margin for grouping entities belonging to the same view (strictly smaller than inter-view gap!)
    span = max(global_x1 - global_x0, global_y1 - global_y0, 50.0)
    margin = max(6.0, min(22.0, span * 0.035))

    parent = list(range(len(raw_items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    def overlaps(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
        return not (a[2] + margin < b[0] or b[2] + margin < a[0] or a[3] + margin < b[1] or b[3] + margin < a[1])

    for i in range(len(raw_items)):
        for j in range(i + 1, len(raw_items)):
            if overlaps(raw_items[i]["bbox"], raw_items[j]["bbox"]):
                union(i, j)

    groups: Dict[int, List[Dict[str, Any]]] = {}
    for i, it in enumerate(raw_items):
        groups.setdefault(find(i), []).append(it)

    views: List[Dict[str, Any]] = []
    for grp in groups.values():
        x0 = min(it["bbox"][0] for it in grp)
        y0 = min(it["bbox"][1] for it in grp)
        x1 = max(it["bbox"][2] for it in grp)
        y1 = max(it["bbox"][3] for it in grp)
        if (x1 - x0) < 4.0 and (y1 - y0) < 4.0:
            continue
        views.append({
            "bbox": (x0, y0, x1, y1),
            "width": round(x1 - x0, 3),
            "height": round(y1 - y0, 3),
            "cx": 0.5 * (x0 + x1),
            "cy": 0.5 * (y0 + y1),
            "lines": [it["obj"] for it in grp if it["kind"] == "line"],
            "circles": [it["obj"] for it in grp if it["kind"] == "circle"],
            "arcs": [it["obj"] for it in grp if it["kind"] == "arc"],
            "polylines": [it["obj"] for it in grp if it["kind"] == "polyline"],
            "texts": [],
            "view_type": "unknown",
        })

    # Attach nearby texts strictly to the view whose bbox boundary is CLOSEST (exact distance, no 0-clamp tie!)
    def _dist_to_bbox(px: float, py: float, b: Tuple[float, float, float, float]) -> float:
        bx0, by0, bx1, by1 = b
        dx = max(bx0 - px, 0.0, px - bx1)
        dy = max(by0 - py, 0.0, py - by1)
        return math.hypot(dx, dy)

    for t in parsed.get("texts", []):
        tx, ty = float(t.get("x", 0.0)), float(t.get("y", 0.0))
        if not views:
            break
        best_v = min(views, key=lambda v: _dist_to_bbox(tx, ty, v["bbox"]))
        best_v["texts"].append(t)

    # Classify view types strictly by explicit view labels first, then standard orthographic layout
    label_re = {
        "section": re.compile(r"\b(?:section|sec\.?)\s*[a-z]\s*-\s*[a-z]\b|\bsection\b", re.IGNORECASE),
        "top": re.compile(r"\btop\s*view\b|\bplan\s*view\b|\btop\b", re.IGNORECASE),
        "side": re.compile(r"\bside\s*view\b|\bright\s*view\b|\bleft\s*view\b|\bend\s*view\b|\bside\b", re.IGNORECASE),
        "front": re.compile(r"\bfront\s*view\b|\belevation\b|\bfront\b", re.IGNORECASE),
    }
    used_types: set[str] = set()
    for v in views:
        joined = " ".join(str(t.get("text", "")) for t in v["texts"])
        for vt, pat in label_re.items():
            if pat.search(joined) and vt not in used_types:
                v["view_type"] = vt
                used_types.add(vt)
                break

    # Layout fallback if views unlabeled
    unlabeled = [v for v in views if v["view_type"] == "unknown"]
    if len(views) == 1 and unlabeled:
        unlabeled[0]["view_type"] = "top" if any(re.search(r"top|plan", str(t.get("text", "")), re.I) for t in parsed.get("texts", [])) else "front"
    elif unlabeled:
        unlabeled.sort(key=lambda v: (round(v["cy"] / 30.0), v["cx"]))
        for name in ("front", "side", "top", "section"):
            if name not in used_types and unlabeled:
                # Pick rightmost for side, highest for top
                if name == "side":
                    cand = max(unlabeled, key=lambda v: v["cx"])
                elif name == "top":
                    cand = max(unlabeled, key=lambda v: v["cy"])
                else:
                    cand = unlabeled[0]
                cand["view_type"] = name
                used_types.add(name)
                unlabeled.remove(cand)

    return views


def _extract_stepped_profile_from_view(view: Dict[str, Any]) -> Optional[List[Dict[str, float]]]:
    """Recover true stepped revolved (x0, x1, r_in, r_out) segments from a Side or Section DXF view."""
    x0, y0, x1, y1 = view["bbox"]
    cy_mid = 0.5 * (y0 + y1)
    # Collect visible horizontal/outer closed rectangles or polygons forming stacked cylindrical steps
    vis_rects = []
    for pl in view["polylines"]:
        if pl.get("line_type") in ("hidden", "center", "dimension"):
            continue
        pts = pl.get("points", [])
        if _is_axis_aligned_rect(pts):
            rx0, ry0, rx1, ry1 = _poly_bbox(pts)
            rcy = 0.5 * (ry0 + ry1)
            if abs(rcy - cy_mid) <= max(4.0, (y1 - y0) * 0.12):
                vis_rects.append((rx0, rx1, (ry1 - ry0) / 2.0))

    # Case A: Symmetric rectangles placed end-to-end along X (classic stepped shaft / flanged collar side view!)
    if len(vis_rects) >= 1:
        vis_rects.sort(key=lambda r: (r[0], -r[2]))
        # Check for inner cavity via hidden horizontal lines symmetric around cy_mid
        hid_ys = []
        for ln in view["lines"]:
            if ln.get("line_type") == "hidden" and abs(ln["y1"] - ln["y2"]) < 0.4 and abs(ln["x2"] - ln["x1"]) > 3.0:
                hid_ys.append((min(ln["x1"], ln["x2"]), max(ln["x1"], ln["x2"]), abs(ln["y1"] - cy_mid)))
        # Merge overlapping X bands keeping widest OD AND preserving hidden internal bore step vertices!
        hid_xs = [hx for hx0, hx1, _ in hid_ys for hx in (hx0, hx1)]
        xs = sorted({round(r[0], 2) for r in vis_rects} | {round(r[1], 2) for r in vis_rects} | {round(hx, 2) for hx in hid_xs})
        segs = []
        for a, b in zip(xs, xs[1:]):
            if b - a < 0.5:
                continue
            mid = 0.5 * (a + b)
            covering = [r[2] for r in vis_rects if r[0] <= mid <= r[1]]
            if not covering:
                continue
            ro = max(covering)
            ri_cands = [hr for hx0, hx1, hr in hid_ys if hx0 <= mid <= hx1 and hr < ro - 1.0]
            ri = min(ri_cands) if ri_cands else 0.0
            segs.append({"x0": round(a - x0, 2), "x1": round(b - x0, 2), "r_in": round(ri, 2), "r_out": round(ro, 2)})
        if segs:
            return segs

    # Case B: Single closed symmetric polygon (e.g., revolved cross-section drawn as upper+lower halves or stepped contour!)
    for pl in view["polylines"]:
        if pl.get("line_type") in ("hidden", "center", "dimension"):
            continue
        pts = pl.get("points", [])
        if pl.get("closed") and len(pts) >= 6:
            px0, py0, px1, py1 = _poly_bbox(pts)
            pcy = 0.5 * (py0 + py1)
            # Build axial spans by slicing at distinct X vertices
            if abs(pcy - cy_mid) <= max(4.0, (y1 - y0) * 0.25):
                # Check if section is drawn as a half-profile above centerline (all y >= cy_mid - 1)
                uniq_x = sorted({round(p[0], 2) for p in pts})
                if len(uniq_x) >= 3:
                    segs = []
                    for a, b in zip(uniq_x, uniq_x[1:]):
                        if b - a < 0.5:
                            continue
                        xm = 0.5 * (a + b)
                        # Intersect vertical line x=xm with polygon edges
                        ys_hit = []
                        for i in range(len(pts)):
                            p1, p2 = pts[i], pts[(i + 1) % len(pts)]
                            if (p1[0] <= xm < p2[0]) or (p2[0] <= xm < p1[0]):
                                t = (xm - p1[0]) / (p2[0] - p1[0])
                                ys_hit.append(p1[1] + t * (p2[1] - p1[1]))
                        if len(ys_hit) >= 2:
                            rs = sorted(abs(y - cy_mid) for y in ys_hit)
                            ro = rs[-1]
                            ri = rs[0] if len(ys_hit) >= 4 else 0.0
                            if ri >= ro - 1.0:
                                ri = 0.0
                            if ro >= 1.5:
                                segs.append({"x0": round(a - px0, 2), "x1": round(b - px0, 2), "r_in": round(ri, 2), "r_out": round(ro, 2)})
                    if segs:
                        return segs
    return None


def _detect_obround_slots(view: Dict[str, Any], cx_ref: float, cy_ref: float) -> List[Dict[str, Any]]:
    """Detect closed obround slots (rounded rectangle polylines or paired parallel arcs/lines)."""
    slots: List[Dict[str, Any]] = []
    # Check closed polylines with > 4 vertices inside outer envelope (aspect >= 1.4, rounded end bulge)
    outer_area = max((_poly_area(pl["points"]) for pl in view["polylines"] if pl.get("closed")), default=0.0)
    for idx, pl in enumerate(view["polylines"]):
        pts = pl.get("points", [])
        if not pl.get("closed") or len(pts) < 8:
            continue
        area = _poly_area(pts)
        if area <= 4.0 or (outer_area > 0 and area >= outer_area * 0.90):
            continue
        sx0, sy0, sx1, sy1 = _poly_bbox(pts)
        sw, sh = sx1 - sx0, sy1 - sy0
        long_d, short_d = max(sw, sh), min(sw, sh)
        if short_d >= 2.0 and long_d >= short_d * 1.35:
            rect_area = sw * sh
            obround_area = (long_d - short_d) * short_d + math.pi * (short_d / 2.0) ** 2
            if abs(area - obround_area) / max(obround_area, 1.0) < 0.22 and abs(area - rect_area) / max(rect_area, 1.0) > 0.04:
                slots.append({
                    "id": f"slot_{idx + 1}",
                    "x": round(0.5 * (sx0 + sx1) - cx_ref, 3),
                    "y": round(0.5 * (sy0 + sy1) - cy_ref, 3),
                    "length": round(long_d, 3),
                    "width": round(short_d, 3),
                    "horizontal": sw >= sh,
                })
    return slots


def _build_dxf_view_bounds_map(
    parsed: Dict[str, Any],
    front_v: Optional[Dict[str, Any]],
    top_v: Optional[Dict[str, Any]],
    side_v: Optional[Dict[str, Any]],
    pad_px: int = 12,
) -> Dict[str, Dict[str, int]]:
    """Map DXF world-space view cluster bboxes into exact preview PNG pixel coordinates."""
    tx = parsed.get("dxf_render_transform") or {}
    scale = float(tx.get("scale") or 0.0)
    if scale <= 0.0:
        return {}
    min_x = float(tx["min_x"])
    min_y = float(tx["min_y"])
    ox = float(tx["ox"])
    oy = float(tx["oy"])
    img_w = int(tx["width"])
    img_h = int(tx["height"])

    def _to_px_rect(view: Dict[str, Any]) -> Dict[str, int]:
        bx0, by0, bx1, by1 = view["bbox"]
        px0 = ox + (bx0 - min_x) * scale
        px1 = ox + (bx1 - min_x) * scale
        py_top = img_h - (oy + (by1 - min_y) * scale)
        py_bot = img_h - (oy + (by0 - min_y) * scale)
        x0 = max(0, int(math.floor(min(px0, px1))) - pad_px)
        y0 = max(0, int(math.floor(min(py_top, py_bot))) - pad_px)
        x1 = min(img_w, int(math.ceil(max(px0, px1))) + pad_px)
        y1 = min(img_h, int(math.ceil(max(py_top, py_bot))) + pad_px)
        return {"x": x0, "y": y0, "w": max(1, x1 - x0), "h": max(1, y1 - y0)}

    vb: Dict[str, Dict[str, int]] = {}
    if front_v is not None:
        vb["front"] = _to_px_rect(front_v)
    if top_v is not None:
        vb["top"] = _to_px_rect(top_v)
    if side_v is not None:
        vb["side"] = _to_px_rect(side_v)
    return vb


def _reconstruct_from_vector_dxf(
    parsed: Dict[str, Any],
    extracted_dims: List[Dict[str, Any]],
    unit: str,
    projection: str,
) -> Dict[str, Any]:
    """100% blind geometric reconstruction from multi-view vector DXF entities (NO hardcoded parts!)."""
    views = _cluster_dxf_views(parsed)
    all_text = " ".join(str(t.get("text", "")) for t in parsed.get("texts", []))
    views_present = [v["view_type"] for v in views]
    by_type = {v["view_type"]: v for v in views}

    # Parse explicit scalar role values from texts strictly for dimension association
    def _find_explicit_val(patterns: List[str]) -> Optional[float]:
        for t in parsed.get("texts", []):
            raw = str(t.get("text", ""))
            for pat in patterns:
                m = re.search(pat, raw, re.IGNORECASE)
                if m:
                    return _to_mm(float(m.group(1)), unit)
        return None

    exp_thk = _find_explicit_val([r"(\d+(?:\.\d+)?)\s*(?:mm|in)?\s*(?:thickness|thk|plate\s*thick)"])
    exp_pocket_dp = _find_explicit_val([r"pocket[^\d]{0,12}(\d+(?:\.\d+)?)", r"(\d+(?:\.\d+)?)\s*(?:mm)?\s*(?:pocket\s*depth|dp\b|deep)"])
    exp_wall = _find_explicit_val([r"wall[^\d]{0,10}(\d+(?:\.\d+)?)", r"(\d+(?:\.\d+)?)\s*(?:mm)?\s*wall"])
    exp_fillet = _find_explicit_val([r"\bR\s*(\d+(?:\.\d+)?)\b"])
    exp_chamfer = _find_explicit_val([r"\bC\s*(\d+(?:\.\d+)?)\b", r"chamfer\s*(\d+(?:\.\d+)?)"])
    exp_blind_dp = _find_explicit_val([r"blind[^\d]{0,10}(\d+(?:\.\d+)?)", r"hole\s*depth[^\d]{0,8}(\d+(?:\.\d+)?)"])

    # Identify primary profile view and orthogonal companion views
    front_v = by_type.get("front")
    top_v = by_type.get("top")
    side_v = by_type.get("side")
    sec_v = by_type.get("section")
    main_v = front_v or top_v or (views[0] if views else None)

    missing_info: List[str] = []
    ambiguities: List[str] = []
    features_meta: List[Dict[str, Any]] = []

    if main_v is None:
        return {
            "spec": ParametricModelSpec(part_type="block", part_name="Empty DXF", length=10, width=10, height=10),
            "feature_dim_graph": build_feature_dim_graph([], extracted_dims, unit, views_present),
            "missing_info": ["Drawing contains no parseable geometry."],
            "views_present": views_present,
            "view_bounds_map": {},
        }

    # Check Case 1: Revolved stepped part (shaft / flange / stepped collar / hollow bearing housing)
    # Triggered when a view contains concentric circles AND a companion view (side/section) has a stepped profile!
    circ_view = None
    for cand in (front_v, top_v, main_v):
        if cand and len(cand["circles"]) >= 1:
            # Find biggest circle cluster at same center
            cx0, cy0 = cand["cx"], cand["cy"]
            con = [c for c in cand["circles"] if math.hypot(c["cx"] - cx0, c["cy"] - cy0) <= max(5.0, cand["width"] * 0.12)]
            if len(con) >= 1 and max(c["diameter"] for c in con) >= max(cand["width"], cand["height"]) * 0.60:
                circ_view = cand
                break

    profile_view = sec_v or side_v
    stepped_segs = _extract_stepped_profile_from_view(profile_view) if profile_view else None

    if circ_view is not None and stepped_segs:
        # Also detect internal bore from concentric inner circle if profile_view had solid rects without hidden lines
        cx0, cy0 = circ_view["cx"], circ_view["cy"]
        con_circles = sorted(
            [c for c in circ_view["circles"] if math.hypot(c["cx"] - cx0, c["cy"] - cy0) <= max(4.0, circ_view["width"] * 0.12)],
            key=lambda c: c["diameter"],
            reverse=True,
        )
        max_od = max(s["r_out"] * 2.0 for s in stepped_segs)
        total_len = stepped_segs[-1]["x1"] - stepped_segs[0]["x0"]

        # Bolt-circle holes orbiting circ_view center
        outer_r = con_circles[0]["radius"] if con_circles else max_od / 2.0
        non_con = [c for c in circ_view["circles"] if math.hypot(c["cx"] - cx0, c["cy"] - cy0) > max(6.0, outer_r * 0.28)]
        bolt_patterns = []
        if len(non_con) >= 3:
            mean_r = float(np.mean([math.hypot(c["cx"] - cx0, c["cy"] - cy0) for c in non_con]))
            mean_d = float(np.mean([c["diameter"] for c in non_con]))
            bolt_patterns.append({
                "count": len(non_con),
                "pcd_mm": round(2.0 * mean_r, 3),
                "hole_diameter_mm": round(mean_d, 3),
                "verified": True,
            })

        # Ensure inner bore visible in concentric circle view is carved ONLY if truly an internal cavity
        # (NOT an outer step diameter already represented in stepped_segs!)
        outer_step_diams = {round(s["r_out"] * 2.0, 1) for s in stepped_segs}
        inner_bore_d = 0.0
        if len(con_circles) >= 2:
            vis_inner = [
                c for c in con_circles[1:]
                if c.get("line_type") != "center"
                and c["diameter"] < max_od - 2.0
                and not any(abs(c["diameter"] - od_s) <= 0.8 for od_s in outer_step_diams)
            ]
            if vis_inner:
                inner_bore_d = min(c["diameter"] for c in vis_inner)

        # Confirm cavity strictly via section view, hidden axial lines, or explicit bore annotation!
        has_seg_bore = any(s["r_in"] > 0.5 for s in stepped_segs)
        has_hidden_bore = bool(profile_view and any(l.get("line_type") == "hidden" for l in profile_view["lines"]))
        has_bore_text = bool(re.search(r"\b(bore|id|i\.d\.|thru|through)\b", all_text, re.IGNORECASE))
        if not has_seg_bore and inner_bore_d >= 2.0 and (has_hidden_bore or has_bore_text):
            for s in stepped_segs:
                if inner_bore_d / 2.0 < s["r_out"] - 1.0:
                    s["r_in"] = round(inner_bore_d / 2.0, 3)

        # Optional mounting base / feet when circ_view contains an outer rectangular base wider or lower than circle OD
        base_cfg = None
        for pl in circ_view["polylines"]:
            if pl.get("closed") and _is_axis_aligned_rect(pl["points"]):
                bx0, by0, bx1, by1 = _poly_bbox(pl["points"])
                bw, bh = bx1 - bx0, by1 - by0
                if bw >= max_od * 0.92 and by0 < cy0 - outer_r * 0.65 and bh < max_od * 0.45:
                    base_cfg = {
                        "enabled": True,
                        "width_x": round(bw, 3),
                        "depth_y": round(total_len, 3),
                        "thickness_z": round(bh, 3),
                        "center_to_bottom_z": round(cy0 - by0, 3),
                        "barrel_overlap": 4.0,
                        "bolt_count": 0,
                    }
                    break

        fg: Dict[str, Any] = {
            "source": "blind_dxf_multiview_revolve",
            "revolve_segments": stepped_segs,
            "revolve_axis": "Y",
            "bolt_patterns": bolt_patterns,
        }
        if base_cfg:
            fg["base_plate"] = base_cfg

        # Populate structured feature-to-dimension nodes
        features_meta.append({
            "id": "revolved_body",
            "feature_type": "revolved_body",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 1.0, 0.0],
            "source_view": profile_view["view_type"] if profile_view else "side",
            "explicit_or_inferred": "explicit",
            "params": {"outer_diameter_mm": round(max_od, 3), "length_mm": round(total_len, 3)},
        })
        for si, s in enumerate(stepped_segs):
            features_meta.append({
                "id": f"step_{si + 1}",
                "feature_type": "stepped_segment",
                "position_mm": [0.0, round(0.5 * (s["x0"] + s["x1"]) - total_len / 2.0, 3), 0.0],
                "orientation": [0.0, 1.0, 0.0],
                "source_view": profile_view["view_type"] if profile_view else "side",
                "explicit_or_inferred": "explicit",
                "params": {"outer_diameter_mm": round(s["r_out"] * 2.0, 3), "inner_diameter_mm": round(s["r_in"] * 2.0, 3)},
            })
        if inner_bore_d >= 2.0 or any(s["r_in"] > 0.5 for s in stepped_segs):
            bd_mm = inner_bore_d if inner_bore_d >= 2.0 else min(s["r_in"] * 2.0 for s in stepped_segs if s["r_in"] > 0.5)
            features_meta.append({
                "id": "central_bore",
                "feature_type": "central_bore",
                "position_mm": [0.0, 0.0, 0.0],
                "orientation": [0.0, 1.0, 0.0],
                "relationships": ["coaxial_with:revolved_body"],
                "source_view": circ_view["view_type"],
                "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": round(bd_mm, 3)},
            })
        for bi, bp in enumerate(bolt_patterns):
            features_meta.append({
                "id": f"bolt_circle_{bi + 1}",
                "feature_type": "bolt_circle",
                "position_mm": [0.0, 0.0, 0.0],
                "orientation": [0.0, 1.0, 0.0],
                "source_view": circ_view["view_type"],
                "explicit_or_inferred": "explicit",
                "params": bp,
            })

        fdg = build_feature_dim_graph(features_meta, extracted_dims, unit, views_present, ambiguities)
        fg["feature_dim_graph"] = fdg

        env_w = base_cfg["width_x"] if base_cfg else max_od
        env_h = (base_cfg["center_to_bottom_z"] + max_od / 2.0) if base_cfg else max_od
        spec = ParametricModelSpec(
            part_type="multiview_feature_graph",
            part_name=f"Blind Revolved ({len(stepped_segs)} steps)",
            units=unit,
            projection=projection,
            length=round(env_w, 3),
            width=round(total_len, 3),
            height=round(env_h, 3),
            outer_diameter=round(max_od, 3),
            inner_diameter=round(inner_bore_d, 3),
            feature_graph=fg,
            hole_pattern_type="none",
            hole_pattern_count=0,
        )
        return _attach_dxf_drawing_ir({
            "spec": spec,
            "feature_dim_graph": fdg,
            "missing_info": missing_info,
            "views_present": views_present,
            "view_bounds_map": {},
        }, extracted_dims, unit, projection)

    # Check Case 2: Non-rectangular closed profile in Front/Side view (L-Bracket or Stepped Block!)
    for prof_v in (front_v, side_v):
        if not prof_v:
            continue
        non_rect_polys = [
            pl for pl in prof_v["polylines"]
            if pl.get("closed") and pl.get("line_type") not in ("hidden", "center")
            and len(pl.get("points", [])) >= 6
            and not _is_axis_aligned_rect(pl["points"])
            and _poly_area(pl["points"]) >= prof_v["width"] * prof_v["height"] * 0.25
        ]
        if non_rect_polys and (top_v or side_v or exp_thk):
            best_pl = max(non_rect_polys, key=lambda p: _poly_area(p["points"]))
            px0, py0, px1, py1 = _poly_bbox(best_pl["points"])
            pw, ph = px1 - px0, py1 - py0
            # Extrusion depth comes from companion orthographic view OR explicit thickness/width annotation
            depth = None
            if prof_v is front_v and top_v:
                depth = float(top_v["height"])
            elif prof_v is front_v and side_v:
                depth = float(side_v["width"])
            elif prof_v is side_v and top_v:
                depth = float(top_v["width"])
            elif exp_thk:
                depth = exp_thk
            if depth and depth >= 1.0:
                norm_pts = [[round(px - 0.5 * (px0 + px1), 3), round(py - 0.5 * (py0 + py1), 3)] for px, py in best_pl["points"]]
                features_meta.append({
                    "id": "outer_envelope",
                    "feature_type": "outer_envelope",
                    "position_mm": [0.0, 0.0, 0.0],
                    "orientation": [0.0, 0.0, 1.0],
                    "source_view": prof_v["view_type"],
                    "explicit_or_inferred": "explicit",
                    "params": {"length_mm": round(pw, 3), "width_mm": round(depth, 3), "height_mm": round(ph, 3)},
                })
                fdg = build_feature_dim_graph(features_meta, extracted_dims, unit, views_present, ambiguities)
                # Also capture any circular through-holes visible inside the profile polygon (e.g. side mounting hole)
                prof_holes_norm = []
                for hc in prof_v["circles"]:
                    if hc.get("line_type") == "center":
                        continue
                    hr = float(hc["radius"])
                    hcx = float(hc["cx"]) - 0.5 * (px0 + px1)
                    hcy = float(hc["cy"]) - 0.5 * (py0 + py1)
                    pts_c = [[round(hcx + hr * math.cos(2 * math.pi * k / 24), 3), round(hcy + hr * math.sin(2 * math.pi * k / 24), 3)] for k in range(24)]
                    prof_holes_norm.append(pts_c)
                # Note: cad_engine.py custom_profile extrudes spec.height along Y and maps profile width to spec.length!
                spec = ParametricModelSpec(
                    part_type="custom_profile",
                    part_name="Blind Profile Extrude",
                    units=unit,
                    projection=projection,
                    length=round(pw, 3),
                    width=round(ph, 3),
                    height=round(depth, 3),
                    profile_polygon=norm_pts,
                    profile_holes=prof_holes_norm,
                    hole_pattern_type="none",
                    hole_pattern_count=0,
                    feature_graph={"feature_dim_graph": fdg},
                )
                return _attach_dxf_drawing_ir({
                    "spec": spec,
                    "feature_dim_graph": fdg,
                    "missing_info": missing_info,
                    "views_present": views_present,
                    "view_bounds_map": {},
                }, extracted_dims, unit, projection)

    # Case 3: Prismatic Multi-Feature Part (Mounting Plate / Cavity Housing / Holes / Blind Holes / Slots / Pockets)
    plan_v = top_v or front_v or main_v
    ox0, oy0, ox1, oy1 = plan_v["bbox"]
    # Prefer outer closed polyline bbox over loose construction lines
    outer_rects = [
        pl for pl in plan_v["polylines"]
        if pl.get("closed") and pl.get("line_type") not in ("hidden", "center") and _is_axis_aligned_rect(pl["points"])
    ]
    if outer_rects:
        outer_pl = max(outer_rects, key=lambda p: _poly_area(p["points"]))
        ox0, oy0, ox1, oy1 = _poly_bbox(outer_pl["points"])
        outer_area = _poly_area(outer_pl["points"])
    else:
        outer_area = (ox1 - ox0) * (oy1 - oy0)

    length_mm = round(ox1 - ox0, 3)
    width_mm = round(oy1 - oy0, 3)
    cx_ref, cy_ref = 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)

    # Thickness / height strictly from Side/Front companion view OR explicit thickness annotation!
    height_mm = None
    height_explicit = True
    if plan_v is top_v and front_v:
        height_mm = float(front_v["height"])
    elif plan_v is top_v and side_v:
        height_mm = float(side_v["height"]) if abs(side_v["width"] - width_mm) < abs(side_v["height"] - width_mm) else float(side_v["width"])
    elif plan_v is front_v and side_v:
        height_mm = float(side_v["width"])
    elif exp_thk is not None:
        height_mm = float(exp_thk)
    else:
        # Check standalone THICKNESS / HEIGHT text in extracted_dims
        for d in extracted_dims:
            if d.get("kind") in ("height", "thickness", "wall_thickness") and float(d.get("value", 0)) > 0.5:
                height_mm = _to_mm(float(d["value"]), d.get("unit", unit))
                break
    if height_mm is None or height_mm <= 0.5:
        height_mm = 10.0  # placeholder strictly flagged as missing!
        height_explicit = False
        missing_info.append("Part thickness / height is missing (no side view or explicit thickness callout).")

    # Detect explicit through-holes & blind holes inside plan_v
    holes_out = []
    for idx, c in enumerate(plan_v["circles"]):
        if c.get("line_type") == "center":
            continue
        hd = round(float(c["diameter"]), 3)
        if hd < 0.5 or hd >= max(length_mm, width_mm) * 0.92:
            continue
        hx = round(float(c["cx"]) - cx_ref, 3)
        hy = round(float(c["cy"]) - cy_ref, 3)
        is_blind = bool(c.get("line_type") == "hidden" or (exp_blind_dp is not None and exp_blind_dp < height_mm - 0.5))
        depth_v = round(exp_blind_dp, 3) if (is_blind and exp_blind_dp) else None
        hid = f"hole_{idx + 1}"
        holes_out.append({
            "id": hid,
            "label": f"Hole {idx + 1} Ø{hd:g}",
            "x": hx,
            "y": hy,
            "diameter": hd,
            "depth": depth_v,
            "count": 1,
        })
        features_meta.append({
            "id": hid,
            "feature_type": "blind_hole" if is_blind else "through_hole",
            "position_mm": [hx, hy, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "view_xy": [c["cx"], c["cy"]],
            "source_view": plan_v["view_type"],
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": hd, "depth_mm": depth_v},
        })

    # Detect obround slots
    slots_raw = _detect_obround_slots(plan_v, cx_ref, cy_ref)
    slots_out = []
    for sl in slots_raw:
        slots_out.append({
            "id": sl["id"],
            "label": f"Slot {sl['length']:g}×{sl['width']:g}",
            "x": sl["x"],
            "y": sl["y"],
            "length": sl["length"],
            "width": sl["width"],
            "depth": None,
        })
        features_meta.append({
            "id": sl["id"],
            "feature_type": "slot",
            "position_mm": [sl["x"], sl["y"], 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": plan_v["view_type"],
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": sl["length"], "width_mm": sl["width"]},
        })

    # Detect inner rectangular pockets / shell cavities (nested rectangles smaller than outer contour)
    pockets_ops = []
    for pidx, pl in enumerate(plan_v["polylines"]):
        if not pl.get("closed") or not _is_axis_aligned_rect(pl["points"]):
            continue
        pa = _poly_area(pl["points"])
        if pa <= 25.0 or pa >= outer_area * 0.90:
            continue
        px0, py0, px1, py1 = _poly_bbox(pl["points"])
        pw, ph = px1 - px0, py1 - py0
        pcx, pcy = 0.5 * (px0 + px1) - cx_ref, 0.5 * (py0 + py1) - cy_ref
        p_depth = exp_pocket_dp if (exp_pocket_dp and exp_pocket_dp < height_mm) else max(2.0, height_mm - (exp_wall or min(4.0, height_mm * 0.25)))
        if not exp_pocket_dp and not exp_wall:
            missing_info.append(f"Pocket '{pidx + 1}' depth is unannotated (assumed {p_depth:.1f} mm).")
        pid = f"pocket_{pidx + 1}"
        pockets_ops.append({
            "id": pid,
            "name": f"Pocket {pw:.0f}×{ph:.0f}×{p_depth:.1f} mm",
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": 0.0, "auto_face_side": "+Z", "origin": [0, 0, 0], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "entities": [{"id": f"pr_{pidx}", "kind": "rect", "cx": round(pcx, 3), "cy": round(pcy, 3), "w": round(pw, 3), "h": round(ph, 3)}],
            "constraints": [],
            "params": {"depth": round(p_depth, 3), "direction": "-", "both": False},
        })
        features_meta.append({
            "id": pid,
            "feature_type": "pocket",
            "position_mm": [round(pcx, 3), round(pcy, 3), round(height_mm / 2.0 - p_depth / 2.0, 3)],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": plan_v["view_type"],
            "explicit_or_inferred": "explicit" if exp_pocket_dp else "inferred",
            "params": {"width_mm": round(pw, 3), "height_mm": round(ph, 3), "depth_mm": round(p_depth, 3)},
        })

    # Envelope feature node
    features_meta.insert(0, {
        "id": "outer_envelope",
        "feature_type": "outer_envelope",
        "position_mm": [0.0, 0.0, 0.0],
        "orientation": [0.0, 0.0, 1.0],
        "source_view": plan_v["view_type"],
        "explicit_or_inferred": "explicit" if height_explicit else "ambiguous",
        "params": {"length_mm": length_mm, "width_mm": width_mm, "height_mm": round(height_mm, 3)},
    })
    if exp_fillet and exp_fillet > 0.2 and exp_fillet < min(length_mm, width_mm) * 0.25:
        features_meta.append({"id": "fillet_edges", "feature_type": "fillet", "params": {"radius_mm": exp_fillet}})
    if exp_chamfer and exp_chamfer > 0.2 and exp_chamfer < min(height_mm, width_mm) * 0.35:
        features_meta.append({"id": "chamfer_edges", "feature_type": "chamfer", "params": {"size_mm": exp_chamfer}})

    fdg = build_feature_dim_graph(features_meta, extracted_dims, unit, views_present, ambiguities)

    # Guard fillet/chamfer sizes so they never crash OpenCASCADE on thin plates
    safe_fillet = exp_fillet if (exp_fillet and 0.2 <= exp_fillet <= min(length_mm, width_mm) * 0.20) else 0.0
    safe_chamfer = exp_chamfer if (exp_chamfer and 0.2 <= exp_chamfer <= min(height_mm, width_mm) * 0.20 and safe_fillet == 0.0) else 0.0

    spec = ParametricModelSpec(
        part_type="plate_with_holes",
        part_name=f"Blind Reconstructed ({length_mm:g}×{width_mm:g}×{height_mm:g} mm)",
        units=unit,
        projection=projection,
        length=length_mm,
        width=width_mm,
        height=round(height_mm, 3),
        fillet_radius=safe_fillet,
        chamfer_size=safe_chamfer,
        hole_pattern_type="none",
        hole_pattern_count=0,
        holes=holes_out,
        slots=slots_out,
        operations=pockets_ops,
        feature_graph={"feature_dim_graph": fdg},
    )
    built_res = {
        "spec": spec,
        "feature_dim_graph": fdg,
        "missing_info": missing_info,
        "views_present": views_present,
        "view_bounds_map": _build_dxf_view_bounds_map(parsed, front_v, top_v, side_v),
    }
    return _attach_dxf_drawing_ir(built_res, extracted_dims, unit, projection)


def _attach_dxf_drawing_ir(
    built: Dict[str, Any],
    dims: List[Dict[str, Any]],
    unit: str,
    projection: str,
) -> Dict[str, Any]:
    """Attach canonical DrawingIR directly onto every _reconstruct_from_vector_dxf() return value."""
    from app.services.drawing_ir import build_drawing_ir, decide_reconstruction_strategy, evaluate_revolve_evidence

    spec = built["spec"]
    fdg = built["feature_dim_graph"]
    views_present = built["views_present"]
    missing_info = built["missing_info"]
    is_rev = bool(spec.part_type == "multiview_feature_graph" and (spec.feature_graph or {}).get("revolve_segments"))
    ev = evaluate_revolve_evidence(
        has_circular_view=is_rev,
        has_companion_view=(len(views_present) >= 2),
        has_true_periodic_hatch=bool("section" in views_present and is_rev),
        symmetry_score=1.0 if is_rev else 0.5,
    )
    strat = decide_reconstruction_strategy(
        evidence=ev,
        has_non_rect_profile=(spec.part_type == "custom_profile"),
        has_depth_constraint=not any("thickness" in m.lower() for m in missing_info),
        has_prismatic_envelope=not is_rev,
        missing_info=missing_info,
    )
    built["drawing_ir"] = build_drawing_ir(
        source_type="vector_dxf",
        projection=projection,
        units=unit,
        views=[{"view_type": vt, "detection_source": "vector_dxf_cluster"} for vt in views_present],
        dimensions=dims,
        features=fdg.get("features", []),
        evidence=ev,
        strategy_info=strat,
        consistency={"inconsistencies": [], "ambiguities": fdg.get("ambiguities", [])},
        missing_info=missing_info,
        ambiguities=fdg.get("ambiguities", []),
        scale_mm_per_px=1.0,
        scale_verified=not bool(missing_info),
    )
    return built


def _revolved_ring_candidate(dims, views_present, geometry=None,
                             view_bounds_map=None):
    """Phase 17/18: stepped ring/hub candidate from bound callouts.

    Phase 18 first tries section-geometry datum binding
    (section_datum_binding): roles/datums assigned by measured section
    edges, ambiguous geometry returns one precise question.  Fallback
    is the Phase 17 ordering candidate (>=3 confident diameters +
    section; roles by ordering, datum=None so the builder asks instead
    of guessing).  Returns builder result dict or None.
    """
    if "section" not in (views_present or []):
        return None
    if geometry is not None and view_bounds_map:
        try:
            from app.services.section_datum_binding import \
                bind_section_datums
            bound = bind_section_datums(dims, geometry, view_bounds_map)
        except Exception as exc:
            logger.warning("Section datum binding failed: %s", exc)
            bound = None
        if bound is not None:
            if bound.get("status") == "bound" and bound.get("payload"):
                from app.services.revolved_ring_engine import \
                    build_revolved_ring
                result = build_revolved_ring(bound["payload"])
                result["section_binding"] = {
                    "evidence": bound.get("evidence"),
                    "derived": bound.get("derived") or [],
                    "unconsumed": bound.get("unconsumed") or [],
                }
                return result
            if bound.get("status") == "ambiguous":
                return {
                    "status": "needs_clarification",
                    "reason_code": "section_binding_ambiguous",
                    "question": bound.get("question") or (
                        "The section geometry does not unambiguously "
                        "bind the diameter/axial callouts to ring "
                        "features; which diameter is the groove/"
                        "counterbore and from which face are the "
                        "depths measured?"),
                    "offending": bound.get("unconsumed") or [],
                    "unconsumed": bound.get("unconsumed") or [],
                    "section_binding": {
                        "evidence": bound.get("evidence"),
                        "derived": bound.get("derived") or [],
                        "unconsumed": bound.get("unconsumed") or [],
                    },
                }
    dias = []
    seen = set()
    for d in dims or []:
        if d.get("kind") != "diameter":
            continue
        if int(d.get("count") or 1) > 1:
            continue  # hole-pattern diameter, not a revolved step
        try:
            v = float(d.get("value") or 0.0)
            c = float(d.get("confidence") or 0.0)
        except (TypeError, ValueError):
            continue
        if v <= 0 or c < 0.80 or round(v, 3) in seen:
            continue
        seen.add(round(v, 3))
        dias.append({"value_mm": v, "confidence": c,
                     "raw_text": str(d.get("raw_text") or v),
                     "datum": None})
    if len(dias) < 3:
        return None
    dias.sort(key=lambda x: -x["value_mm"])
    outer = dias[0]["value_mm"]
    roles = ["outer", "counterbore", "bore", "opening", "groove"]
    if len(dias) == 3:
        roles = ["outer", "bore", "opening"]
    diameters = []
    for role, d in zip(roles, dias):
        diameters.append({"role": role, **d})
    # Extra diameters beyond known roles stay unconsumed via builder:
    for d in dias[len(roles):]:
        diameters.append({"role": "groove", **d})
    axials = []
    cands = []
    for d in dims or []:
        if d.get("kind") not in ("linear", "unknown", "height",
                                  "thickness"):
            continue
        try:
            v = float(d.get("value") or 0.0)
            c = float(d.get("confidence") or 0.0)
        except (TypeError, ValueError):
            continue
        raw = str(d.get("raw_text") or "")
        if c < 0.80 or v <= 2.0 or v >= outer:
            continue  # qty/title integers and envelope-scale values out
        if raw.strip() in ("01", "1", "2"):
            continue
        cands.append({"value_mm": v, "confidence": c, "raw_text": raw,
                      "datum": None,
                      "fit": bool(d.get("fit") or "H" in raw.upper())})
    # Dedupe by value, largest first.
    uniq = {}
    for a in cands:
        uniq.setdefault(round(a["value_mm"], 3), a)
    cands = sorted(uniq.values(), key=lambda x: -x["value_mm"])
    groove_width = next((a for a in cands
                         if a["fit"] and a["value_mm"] < 6.0), None)
    plain = [a for a in cands if a is not groove_width]
    axial_roles = ["height", "bore_depth", "groove_position"]
    for role, a in zip(axial_roles, plain):
        axials.append({"role": role, "value_mm": a["value_mm"],
                       "confidence": a["confidence"],
                       "raw_text": a["raw_text"], "datum": None})
    if groove_width is not None:
        axials.append({"role": "groove_width",
                       "value_mm": groove_width["value_mm"],
                       "confidence": groove_width["confidence"],
                       "raw_text": groove_width["raw_text"],
                       "datum": None})
    from app.services.revolved_ring_engine import build_revolved_ring
    return build_revolved_ring({
        "diameters": diameters, "axials": axials,
        "evidence": {"concentric_circles": None, "section_view": True},
    })


def _ring_feature_dim_graph(ring_candidate, dims, views_present):
    """Phase 18: feature-linked FDG for a buildable revolved ring.

    Every bound explicit dimension becomes an associated dimension on
    its feature (verified against OCC faces by
    verify_feature_dim_graph, axial spans included).  A derived
    groove_position keeps its explicit groove-to-shoulder callout as
    the associated dimension, verified against bore/groove spans.
    Unconsumed callouts from section binding stay unassigned — they
    block VERIFIED, never silently dropped.
    """
    bound = ring_candidate.get("bound_dimensions") or []
    binding = ring_candidate.get("section_binding") or {}
    derived = binding.get("derived") or []
    by_role = {(b.get("kind"), b.get("role")): b for b in bound}

    def _assoc(kind, role, fdg_role=None):
        b = by_role.get((kind, role))
        if not b:
            return None
        return {"role": fdg_role or role, "value_mm": b["value_mm"],
                "explicit": True, "raw_text": b.get("raw_text") or "",
                "datum": b.get("datum"),
                "confidence": b.get("confidence")}

    def _feat(fid, ftype, assoc, params=None):
        return {"id": fid, "feature_type": ftype,
                "position_mm": [0.0, 0.0, 0.0],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": "section", "params": params or {},
                "associated_dimensions": [a for a in assoc if a],
                "relationships": [], "confidence": 0.9,
                "explicit_or_inferred": "explicit"}

    features = [_feat("ring_body", "revolved_body", [
        _assoc("diameter", "outer", "outer_diameter"),
        _assoc("axial", "height", "length")])]
    if ("diameter", "bore") in by_role:
        features.append(_feat("ring_bore", "central_bore", [
            _assoc("diameter", "bore", "bore_diameter"),
            _assoc("axial", "bore_depth")]))
    if ("diameter", "counterbore") in by_role:
        features.append(_feat("ring_counterbore", "counterbore", [
            _assoc("diameter", "counterbore", "counterbore_diameter"),
            _assoc("axial", "counterbore_depth")]))
    if ("diameter", "groove") in by_role:
        groove_assoc = [_assoc("diameter", "groove", "groove_diameter"),
                        _assoc("axial", "groove_width")]
        # Derived groove_position: associate the explicit
        # groove-to-shoulder callout it was derived from.
        shoulder = None
        for d in derived:
            if d.get("role") == "groove_position" \
                    and d.get("explicit_raw_text"):
                gp = by_role.get(("axial", "groove_position")) or {}
                bd = by_role.get(("axial", "bore_depth")) or {}
                gw = by_role.get(("axial", "groove_width")) or {}
                if bd and gw and gp:
                    shoulder = {
                        "role": "groove_to_shoulder",
                        "value_mm": round(
                            bd["value_mm"] - gw["value_mm"]
                            - gp["value_mm"], 3),
                        "explicit": True,
                        "raw_text": d["explicit_raw_text"],
                        "datum": gp.get("datum"),
                        "confidence": gp.get("confidence")}
                break
        if shoulder is not None:
            groove_assoc.append(shoulder)
        else:
            groove_assoc.append(_assoc("axial", "groove_position"))
        bore_d = (by_role.get(("diameter", "bore")) or {}).get("value_mm")
        features.append(_feat(
            "ring_groove", "groove", groove_assoc,
            {"reference_diameter_mm": bore_d} if bore_d else None))
    if ("diameter", "opening") in by_role:
        features.append(_feat("ring_opening", "opening", [
            _assoc("diameter", "opening", "opening_diameter"),
            _assoc("axial", "opening_depth")]))

    unconsumed_raw = set(binding.get("unconsumed") or [])
    unassigned = []
    for d in dims or []:
        raw = str(d.get("raw_text") or "")
        if raw and raw in unconsumed_raw:
            unassigned.append({
                "dim_id": d.get("id"), "role": d.get("kind"),
                "value_mm": d.get("value"), "raw_text": raw,
                "explicit": True, "confidence": d.get("confidence"),
                "note": "Not consumed by section datum binding."})
    return {
        "features": features,
        "unassigned_dimensions": unassigned,
        "ambiguities": [],
        "match_score_threshold": 0.25,
        "ambiguity_margin": 0.05,
        "views_present": list(views_present or []),
        "summary": {
            "feature_count": len(features),
            "explicit_associated_dim_count": sum(
                len(f["associated_dimensions"]) for f in features),
            "inferred_feature_count": 0,
            "unassigned_dim_count": len(unassigned),
        },
    }


def _turned_shaft_candidate(dims, views_present, geometry=None,
                            view_bounds_map=None,
                            bound_callouts=None):
    """Phase 20: stepped-OD shaft candidate from bound callouts +
    measured elevation/section geometry (turned_shaft_engine).
    Buildable only through geometry binding + pure builder checks;
    ambiguous geometry returns one precise question; None when the
    class does not apply."""
    if not any(v in (views_present or [])
               for v in ("section", "front", "side")):
        return None
    if geometry is None or not view_bounds_map:
        return None
    try:
        from app.services.turned_shaft_engine import (
            bind_shaft_datums, build_turned_shaft)
        # Bound keyway/groove/chamfer/thread callouts are features
        # the shaft class must model or name; they live in bound
        # callouts, not dims, so forward them as pseudo-dims.
        _dims = list(dims or [])
        _raws = {str(d.get("raw_text") or "") for d in _dims
                 if isinstance(d, dict)}
        for _b in bound_callouts or []:
            _kind = str(_b.get("kind") or "")
            _text = str(_b.get("text") or "")
            if _kind in ("keyway_callout", "groove_callout",
                         "chamfer_callout", "thread_callout") \
                    and _text and _text not in _raws:
                _dims.append({
                    "kind": _kind.replace("_callout", ""),
                    "raw_text": _text,
                    "value": _b.get("value_mm"),
                    "confidence": 0.95})
        # Groove width often rides in a leader note the dimension
        # parser reduces to the groove diameter alone; recover the
        # full note line from geometry texts (word grouping by
        # baseline) so width is callout evidence, not pixels.
        _texts = (geometry or {}).get("texts") or []
        if _texts:
            import re as _re_groove
            _rows = {}
            for _t in _texts:
                try:
                    _rows.setdefault(round(float(_t["y"]) / 8.0),
                                     []).append(_t)
                except (TypeError, ValueError, KeyError):
                    continue
            for _row in _rows.values():
                _line = " ".join(
                    str(_t.get("text") or "")
                    for _t in sorted(_row, key=lambda t: t["x"]))
                if "groove" in _line.lower() and _line not in _raws:
                    _dims.append({"kind": "groove",
                                  "raw_text": _line,
                                  "value": None, "confidence": 0.95})
                    _raws.add(_line)
        bound = bind_shaft_datums(_dims, geometry, view_bounds_map)
    except Exception as exc:
        logger.warning("Shaft datum binding failed: %s", exc)
        return None
    if bound is None:
        return None
    if bound.get("status") == "bound" and bound.get("payload"):
        result = build_turned_shaft(bound["payload"])
        result["shaft_binding"] = {
            "evidence": bound.get("evidence"),
            "unconsumed": bound.get("unconsumed") or [],
        }
        return result
    return {
        "status": "needs_clarification",
        "reason_code": "shaft_binding_ambiguous",
        "question": bound.get("question") or (
            "The elevation geometry does not unambiguously bind the "
            "diameter/axial callouts to shaft steps; which diameter "
            "and length belong to each step?"),
        "offending": bound.get("unconsumed") or [],
        "unconsumed": bound.get("unconsumed") or [],
        "shaft_binding": {"evidence": bound.get("evidence"),
                          "unconsumed": bound.get("unconsumed") or []},
    }


def _shaft_feature_dim_graph(shaft_candidate, views_present):
    """Phase 20: feature-linked FDG for a buildable stepped shaft."""
    bound = shaft_candidate.get("bound_dimensions") or []
    by_role = {b.get("role"): b for b in bound}
    features = []
    total = by_role.get("total_length")
    max_dia = (shaft_candidate.get("envelope") or {}).get(
        "outer_diameter_mm")
    body_assoc = []
    if max_dia:
        body_assoc.append({"role": "outer_diameter",
                           "value_mm": max_dia, "explicit": True,
                           "raw_text": "", "datum": None,
                           "confidence": 0.9})
    if total:
        body_assoc.append({"role": "length",
                           "value_mm": total["value_mm"],
                           "explicit": True,
                           "raw_text": total.get("raw_text") or "",
                           "datum": None,
                           "confidence": total.get("confidence")})
    features.append({
        "id": "shaft_body", "feature_type": "revolved_body",
        "position_mm": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 1.0],
        "source_view": "section", "params": {},
        "associated_dimensions": body_assoc, "relationships": [],
        "confidence": 0.9, "explicit_or_inferred": "explicit"})
    i = 1
    while f"step_{i}_diameter" in by_role \
            or f"groove_{i}_diameter" in by_role:
        d = by_role.get(f"step_{i}_diameter") \
            or by_role[f"groove_{i}_diameter"]
        length = by_role.get(f"step_{i}_length") or {}
        assoc = [{"role": "outer_diameter", "value_mm": d["value_mm"],
                  "explicit": True, "raw_text": d.get("raw_text") or "",
                  "datum": None, "confidence": d.get("confidence")}]
        if length:
            assoc.append({"role": "length",
                          "value_mm": length["value_mm"],
                          "explicit": True,
                          "raw_text": length.get("raw_text") or "",
                          "datum": None,
                          "confidence": length.get("confidence")})
        features.append({
            "id": f"shaft_step_{i}", "feature_type": "stepped_segment",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0], "source_view": "section",
            "params": {"outer_diameter_mm": d["value_mm"],
                       "length_mm": length.get("value_mm")},
            "associated_dimensions": assoc, "relationships": [],
            "confidence": 0.9, "explicit_or_inferred": "explicit"})
        i += 1
    # Phase 23: bound keyways are FDG features with their width/
    # length/depth dimensions feature-linked.
    for ki, kc in enumerate(
            shaft_candidate.get("keyway_cuts") or [], start=1):
        assoc = []
        for role in ("width", "length", "depth"):
            b = by_role.get(f"keyway_{ki}_{role}") or {}
            assoc.append({"role": role,
                          "value_mm": kc[f"{role}_mm"],
                          "explicit": True,
                          "raw_text": b.get("raw_text")
                          or kc.get("raw_text") or "",
                          "datum": None, "confidence": 0.95})
        features.append({
            "id": f"shaft_keyway_{ki}", "feature_type": "keyway",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "section",
            "params": {"width_mm": kc["width_mm"],
                       "length_mm": kc["length_mm"],
                       "depth_mm": kc["depth_mm"],
                       "end_type": kc["end_type"],
                       "host_diameter_mm": kc["host_diameter_mm"]},
            "associated_dimensions": assoc, "relationships": [],
            "confidence": 0.9, "explicit_or_inferred": "explicit"})
    return {
        "features": features, "unassigned_dimensions": [],
        "ambiguities": [], "match_score_threshold": 0.25,
        "ambiguity_margin": 0.05,
        "views_present": list(views_present or []),
        "summary": {"feature_count": len(features),
                    "explicit_associated_dim_count": sum(
                        len(f["associated_dimensions"])
                        for f in features),
                    "inferred_feature_count": 0,
                    "unassigned_dim_count": 0},
    }


class _SkipContextBinding(Exception):
    pass


def analyze_drawing_blind(
    drawing_path: Path,
    file_extension: str,
    conversion_id: str,
    units: str = "mm",
    projection: str = "third_angle",
    page_index: int = 0,
    rotate_deg: int = 0,
    fast_ocr: bool = False,
    symbol_values: Optional[Dict[str, float]] = None,
    selected_variant: Optional[str] = None,
    confirmed_candidates: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """CANONICAL SINGLE ANALYSIS PIPELINE shared byte-for-byte by production & benchmarks.

    ZERO ground-truth parameters, ZERO magic-number templates (`strict_blind=True`),
    and explicit `fallback_flags` whenever any parser/OCR/propagation step fails.
    """
    from app.config import PREVIEW_DIR
    from app.services.dimension_propagation import (
        apply_propagated_dimensions_to_spec,
        build_dimension_overlay_payload,
        propagate_dimensions_and_check_consistency,
    )
    from app.services.drawing_ir import build_drawing_ir, decide_reconstruction_strategy, evaluate_revolve_evidence
    from app.services.file_processor import prepare_drawing
    from app.services.multiview_engine import (
        analyze_multiview,
        consolidate_bound_dimension_clarifications,
        consolidate_depth_clarifications,
        consolidate_groove_clarifications,
        consolidate_section_thread_reference_clarifications,
        consolidate_thread_chamfer_clarifications,
        consolidate_variant_table_clarifications,
    )
    from app.services.ocr_engine import (
        detect_unrecognised_annotations,
        extract_dimensions_from_texts,
        run_ocr_on_image,
    )
    from app.services.vision_engine import analyze_raster_drawing

    ext = file_extension.lower()
    prep = prepare_drawing(drawing_path, ext, conversion_id, page_index=page_index, rotate_deg=rotate_deg)
    source_type = prep.get("source_type", "raster")
    preview_path = PREVIEW_DIR / prep["preview_filename"]
    fallback_flags: List[str] = []
    warnings_out: List[str] = []
    inconsistencies_out: List[str] = []
    fdg: Optional[Dict[str, Any]] = None
    drawing_ir: Optional[Dict[str, Any]] = None
    vb_map: Dict[str, Any] = {}
    views_present: List[str] = []
    missing_info: List[str] = []
    detected_views: List[Dict[str, Any]] = []
    suggested_params: Dict[str, Any] = {}
    projection_label = "Third-Angle Projection (ISO/ASME)" if projection == "third_angle" else "First-Angle Projection (ISO)"
    conf_score = 0.35

    if source_type in ("vector_dxf", "vector_svg"):
        geometry = prep
        texts = prep.get("texts", [])
        dims = extract_dimensions_from_texts(texts, default_unit=units, source="explicit_vector")
        for d in prep.get("dxf_dimensions", []):
            if d.get("measurement") is not None:
                dims.append({
                    "id": f"dx_{len(dims) + 1}",
                    "label": d.get("text") or "DXF Dimension",
                    "kind": "unknown",
                    "value": float(d["measurement"]),
                    "unit": prep.get("detected_unit", units),
                    "raw_text": d.get("text") or str(d["measurement"]),
                    "source": "explicit_vector",
                    "confidence": 0.98,
                    "tolerance": None,
                    "verified": False,
                    "notes": "Extracted from native DXF DIMENSION entity.",
                })
        det_unit = prep.get("detected_unit", units)
        if source_type == "vector_dxf":
            built = _reconstruct_from_vector_dxf(prep, dims, det_unit, projection)
            spec = built["spec"]
            suggested_params = spec.model_dump()
            fdg = built["feature_dim_graph"]
            missing_info = list(built["missing_info"])
            views_present = list(built["views_present"])
            vb_map = dict(built.get("view_bounds_map") or {})
            drawing_ir = built.get("drawing_ir")
            detected_views = [
                {"view_type": vt, "detection_source": "vector_dxf_cluster", "confidence": 0.92}
                for vt in views_present
            ]
            conf_score = 0.85 if not missing_info else 0.50
            if drawing_ir is None:
                is_rev = bool(spec.part_type == "multiview_feature_graph" and (spec.feature_graph or {}).get("revolve_segments"))
                ev = evaluate_revolve_evidence(
                    has_circular_view=is_rev,
                    has_companion_view=(len(views_present) >= 2),
                    has_true_periodic_hatch=bool("section" in views_present and is_rev),
                    symmetry_score=1.0 if is_rev else 0.5,
                )
                strat = decide_reconstruction_strategy(
                    evidence=ev,
                    has_non_rect_profile=(spec.part_type == "custom_profile"),
                    has_depth_constraint=not any("thickness" in m.lower() for m in missing_info),
                    has_prismatic_envelope=not is_rev,
                    missing_info=missing_info,
                )
                drawing_ir = build_drawing_ir(
                    source_type=source_type,
                    projection=projection,
                    units=det_unit,
                    views=detected_views,
                    dimensions=dims,
                    features=fdg.get("features", []),
                    evidence=ev,
                    strategy_info=strat,
                    consistency={"inconsistencies": [], "ambiguities": fdg.get("ambiguities", [])},
                    missing_info=missing_info,
                    ambiguities=fdg.get("ambiguities", []),
                    scale_mm_per_px=1.0,
                    scale_verified=not bool(missing_info),
                )
        else:
            mv = analyze_multiview(
                geometry=geometry,
                extracted_dims=dims,
                projection=projection,
                default_unit=units,
                image_path=None,
                strict_blind=True,
            )
            suggested_params = dict(mv["suggested_parameters"])
            detected_views = list(mv.get("detected_views", []))
            views_present = [v["view_type"] for v in detected_views if v.get("view_type")]
            vb_map = {v["view_type"]: v["bounds"] for v in detected_views if v.get("view_type") and v.get("bounds")}
            missing_info = list(mv.get("missing_info", []))
            warnings_out = list(mv.get("warnings", []))
            inconsistencies_out = list(mv.get("inconsistencies", []))
            drawing_ir = mv.get("drawing_ir")
            conf_score = float(mv["confidence_score"])
            projection_label = mv["projection_label"]
    else:
        # Phase 4 Steps 1–4: CAD-exported vector PDFs with arrowheads / title blocks / assembly markers
        # bypass the raster OCR silhouette path and run geometric sheet segmentation + dim-line parsing!
        cad_pdf_res = None
        if source_type == "pdf" and prep.get("is_vector_pdf"):
            try:
                from app.services.vector_pdf_reconstructor import reconstruct_cad_vector_pdf
                cad_pdf_res = reconstruct_cad_vector_pdf(
                    pdf_path=drawing_path,
                    prep=prep,
                    page_index=page_index,
                    projection=projection,
                    symbol_values=symbol_values,
                    selected_variant=selected_variant,
                )
            except Exception as exc:
                logger.warning("CAD vector PDF path fallback on %s: %s", conversion_id, exc)
                cad_pdf_res = None

        if cad_pdf_res is not None:
            dims = list(cad_pdf_res["dims"])
            views_present = list(cad_pdf_res["views_present"])
            vb_map = dict(cad_pdf_res["view_bounds_map"])
            missing_info = list(cad_pdf_res["missing_info"])
            detected_views = [
                {
                    "view_type": vt,
                    "detection_source": "cad_pdf_segmenter",
                    "bounds": vb_map.get(vt) or (vb_map.get("front") if vt == "section" else None),
                    "confidence": 0.96,
                }
                for vt in views_present
            ]
            geometry = {
                "source_type": "pdf",
                "layers": ["cad_pdf_vector"],
                "bbox": None,
                "counts": {"views": len(views_present), "dims": len(dims)},
                "circles": [],
                "texts": [],
            }
            if cad_pdf_res["spec"] is not None:
                suggested_params = cad_pdf_res["spec"].model_dump()
                fdg = cad_pdf_res["fdg"]
                conf_score = 0.88 if not missing_info else 0.55
            else:
                # Assembly or complex sheet needing clarification — do NOT fabricate a silent solid!
                suggested_params = {
                    "part_type": "plate_with_holes",
                    "part_name": "Assembly / Unresolved CAD Sheet" if cad_pdf_res["is_assembly"] else "Unresolved CAD Drawing",
                    "units": "mm",
                    "projection": projection,
                    "length": 100.0,
                    "width": 60.0,
                    "height": 12.0,
                    "hole_pattern_type": "none",
                    "hole_pattern_count": 0,
                    "_assumed_defaults_used": ["length", "width", "height"],
                }
                conf_score = 0.25
            extra_pdf_meta = {
                "non_geometric_callouts": cad_pdf_res["non_geometric_callouts"],
                "unclassified_callouts": cad_pdf_res["unclassified_callouts"],
                "units_converted_from": cad_pdf_res["units_converted_from"],
                "is_assembly": cad_pdf_res["is_assembly"],
                "sheet_summary": cad_pdf_res["sheet_summary"],
                "scale_calibrated": cad_pdf_res["scale_calibrated"],
                "scale_residual_rel": cad_pdf_res["scale_residual_rel"],
                "parametric": cad_pdf_res.get("parametric"),
                "multipart": cad_pdf_res.get("multipart"),
                "bound_callouts": cad_pdf_res.get("bound_callouts"),
                "selected_variant": selected_variant,
                "bom_rows": cad_pdf_res.get("bom_rows"),
                "assembly_evidence": cad_pdf_res.get("assembly_evidence"),
            }
            # Phase 14 round 2: context binding (arrow-span bare
            # numeric, stacked qualifier, dual-unit scale/envelope).
            # Phase 21: early-routed assembly sheets skip it -- the
            # re-parse is exactly the dense-sheet cost routing avoids.
            try:
                if cad_pdf_res.get("is_assembly") and (
                        cad_pdf_res.get("sheet_summary") or {}).get(
                        "early_assembly_routing"):
                    raise _SkipContextBinding
                _ctx = _bind_cad_context(
                    drawing_path,
                    int((cad_pdf_res.get("sheet_summary") or {}).get(
                        "page_selected", page_index)),
                    list(extra_pdf_meta.get("unclassified_callouts") or []),
                    list(extra_pdf_meta.get("bound_callouts") or []),
                    missing_info,
                    bool(cad_pdf_res.get("scale_calibrated")),
                    cad_pdf_res.get("spec") is not None,
                    spec_info={
                        "envelope_mm": [
                            cad_pdf_res["spec"].length,
                            cad_pdf_res["spec"].width,
                            cad_pdf_res["spec"].height]
                        if cad_pdf_res.get("spec") is not None else [],
                        "revolve_segments": (
                            (cad_pdf_res["spec"].feature_graph or {})
                            .get("revolve_segments") or [])
                        if cad_pdf_res.get("spec") is not None else [],
                        "dim_values_mm": [
                            d.get("value") for d in dims
                            if isinstance(d.get("value"),
                                          (int, float))],
                    },
                    dual_scale_hint=bool(
                        cad_pdf_res.get("scale_basis")
                        == "dual_unit_dims_consensus"
                        or any("/" in str(d.get("raw_text") or "")
                               and '"' in str(d.get("raw_text") or "")
                               for d in dims)))
                missing_info = _ctx["missing_info"]
                extra_pdf_meta["unclassified_callouts"] = _ctx["unclassified"]
                extra_pdf_meta["bound_callouts"] = _ctx["bound_callouts"]
                if _ctx["dims"]:
                    dims.extend(_ctx["dims"])
                for _k, _v in (_ctx.get("meta") or {}).items():
                    extra_pdf_meta[_k] = _v
            except _SkipContextBinding:
                pass
            except Exception as exc:
                logger.warning("Phase 14 context binding failed: %s", exc)
                fallback_flags.append(f"CONTEXT_BINDING_FAILED: {exc}")
            # Phase 13: bogus plan strip (ordinate labels segmenting as a
            # 'top' view) must not feed CHECK_C; continuation sheets of a
            # multi-sheet drawing merge with provenance while catalog
            # dimension-page selection is preserved (see helpers above).
            vb_map, _dropped_top = _drop_bogus_top_strip(vb_map)
            if _dropped_top:
                views_present = [vt for vt in views_present if vt != "top"]
                detected_views = [v for v in detected_views
                                  if v.get("view_type") != "top"]
                extra_pdf_meta["sheet_summary"] = {
                    **(extra_pdf_meta.get("sheet_summary") or {}),
                    "dropped_views": [_dropped_top]}
            _sel_page = int((cad_pdf_res.get("sheet_summary") or {})
                            .get("page_selected", page_index))
            # Phase 15 round 6: a detail-labelled elevation companion
            # stacked with the top view is the front projection for
            # CHECK_A even when the builder keyed on its detail role;
            # without the crop a correct solid caps at PARTIALLY on
            # check_a_pass alone.  Unique-candidate gate in helper.
            if cad_pdf_res.get("spec") is not None \
                    and "front" not in vb_map and "top" in vb_map \
                    and not prep.get("auto_rotated"):
                try:
                    from app.services.vector_pdf_reconstructor import (
                        _segment_pdf_sheet_cached as _seg_sheet)
                    _sheet2 = _seg_sheet(drawing_path,
                                         page_index=_sel_page)
                    _zoom2 = (float(prep.get("preview_width_px") or 0)
                              / float(_sheet2.get("page_width_pt")
                                      or 1))
                    _front_b = _detail_elevation_front_bounds(
                        _sheet2.get("views") or [], vb_map, _zoom2)
                    if _front_b is not None:
                        vb_map = {**vb_map, "front": _front_b}
                        if "front" not in views_present:
                            views_present.append("front")
                        detected_views.append({
                            "view_type": "front",
                            "detection_source":
                                "detail_elevation_companion",
                            "bounds": _front_b,
                            "confidence": 0.85,
                        })
                        extra_pdf_meta["front_bounds_source"] = \
                            "detail_elevation_companion"
                except Exception as exc:
                    logger.warning(
                        "Detail-elevation front bounds failed: %s", exc)
            for _d in dims:
                _d.setdefault("page_index", _sel_page)
                _d.setdefault("source_page", _sel_page + 1)
            if int(prep.get("page_count") or 1) > 1 and not (
                    cad_pdf_res.get("is_assembly") and (
                        cad_pdf_res.get("sheet_summary") or {}).get(
                        "early_assembly_routing")):
                try:
                    _mp_ingest = _ingest_continuation_pages(
                        drawing_path, _sel_page, dims)
                except Exception as exc:
                    logger.warning("Continuation-sheet ingestion failed: %s", exc)
                    fallback_flags.append(f"MULTIPAGE_INGESTION_FAILED: {exc}")
                    _mp_ingest = None
                if _mp_ingest is not None:
                    extra_pdf_meta["multi_page"] = {
                        k: _mp_ingest[k] for k in
                        ("page_count", "dimension_page", "pages",
                         "merged_pages", "views")}
                    extra_pdf_meta["sheet_summary"] = {
                        **(extra_pdf_meta.get("sheet_summary") or {}),
                        "multi_page_merged_pages": _mp_ingest["merged_pages"]}
                    if _mp_ingest["merged_pages"]:
                        dims.extend(_mp_ingest["added_dims"])
                        for _key in ("bound_callouts", "unclassified_callouts",
                                     "non_geometric_callouts"):
                            _existing = list(extra_pdf_meta.get(_key) or [])
                            _seen = {str(c.get("text") or c.get("texts") or "")
                                     for c in _existing}
                            for _c in _mp_ingest[_key]:
                                if str(_c.get("text")
                                       or _c.get("texts") or "") not in _seen:
                                    _existing.append(_c)
                            extra_pdf_meta[_key] = _existing
                        detected_views.extend(_mp_ingest["views"])
                        for _v in _mp_ingest["views"]:
                            if _v["view_type"] not in views_present:
                                views_present.append(_v["view_type"])
                        geometry["counts"] = {
                            "views": len(views_present), "dims": len(dims)}
                        _new_unclass = [str(c.get("text"))
                                        for c in _mp_ingest["unclassified_callouts"]]
                        _sheet_nos = ", ".join(
                            str(p + 1) for p in _mp_ingest["merged_pages"])
                        _labels = ", ".join(sorted({
                            str(v["label"]) for v in _mp_ingest["views"]
                            if v.get("label")}))
                        missing_info.append(
                            f"Continuation sheet page(s) {_sheet_nos} ingested "
                            f"with provenance ({len(_mp_ingest['added_dims'])} "
                            f"new dimension(s), {len(_mp_ingest['views'])} "
                            f"view(s)"
                            + (f" incl. {_labels}" if _labels else "")
                            + "); features dimensioned only there"
                            + (f" (unclassified: {', '.join(_new_unclass[:6])})"
                               if _new_unclass else "")
                            + " have not been reconciled against the modeled "
                              "solid — confirm/model them before VERIFIED.")
                    # Phase 13: reconcile continuation section features
                    # against the sheet-metal housing solid (fully
                    # dimensioned features modeled; the rest stay as
                    # precise named blockers). Fail-safe: on any error
                    # the original blockers stand.
                    if _mp_ingest is not None and _mp_ingest["merged_pages"]:
                        try:
                            _recon = _reconcile_housing_sections(
                                drawing_path, _sel_page, _mp_ingest,
                                suggested_params, fdg, missing_info,
                                extra_pdf_meta)
                            if _recon:
                                conf_score = 0.55 if missing_info else 0.88
                        except Exception as exc:
                            logger.warning(
                                "Housing section reconciliation failed: %s", exc)
                            fallback_flags.append(
                                f"HOUSING_RECONCILIATION_FAILED: {exc}")
        else:
            extra_pdf_meta = None
            if source_type == "pdf":
                try:
                    from app.services.multipart_sheet import detect_multipart_sheet as _dmp
                    from app.services.parametric_table import (
                        detect_parametric_for_pdf as _dpf,
                    )
                    _param, _els = _dpf(str(drawing_path),
                                        page_index=page_index)
                    _mp2 = _dmp(_els)
                    extra_pdf_meta = {}
                    if _param:
                        extra_pdf_meta["parametric"] = _param
                        if not selected_variant:
                            missing_info.append(
                                "Parametric drawing: dimensions are symbols "
                                f"({', '.join(_param.get('symbols', []))}) keyed to a size table. "
                                "Select a variant row to bind dimensions: "
                                + ", ".join(v["id"] for v in _param.get("variants", [])[:12]) + "."
                            )
                    if _mp2 and (_mp2.get("confidence", 0) >= 0.8 or any(
                        pt.get("source") in ("numbered_label", "parts_list")
                        for pt in _mp2.get("parts", [])
                    )):
                        extra_pdf_meta["multipart"] = _mp2
                    if not extra_pdf_meta:
                        extra_pdf_meta = None
                except Exception as exc:
                    logger.warning("Fallback sheet-type detection failed: %s", exc)
            # Phase 12 routing: extractable vector views/dims are authoritative
            # even when an isometric render image sits on the sheet — such
            # sheets skip OCR and raster multi-part isolation entirely.
            routing = (
                _sheet_routing_evidence(prep, drawing_path, page_index)
                if source_type == "pdf"
                else None
            )
            vector_authoritative = bool(routing and routing["vector_authoritative"])
            if routing is not None:
                extra_pdf_meta = {**(extra_pdf_meta or {}), "sheet_routing": routing}
            try:
                geometry = analyze_raster_drawing(preview_path)
                warnings_out.extend(geometry.get("parser_warnings", []))
            except Exception as exc:
                logger.warning("Vision parser fallback on %s: %s", conversion_id, exc)
                fallback_flags.append(f"VISION_PARSER_FAILED: {exc}")
                geometry = {
                    "image_width_px": prep.get("preview_width_px", 800),
                    "image_height_px": prep.get("preview_height_px", 600),
                    "lines": [], "circles": [], "arcs": [], "polylines": [],
                    "rectangles": [], "polygons": [], "view_regions": [],
                    "detected_views_hint": [], "bbox": None, "counts": {},
                }
                warnings_out.append(f"Vision parser failed ({exc}); manual dimension verification required.")
            geometry["source_type"] = source_type
            texts = list(prep.get("texts", []))
            try:
                # Vector-authoritative: extractable text only; OCR would just
                # re-read the iso render/title block as duplicate tokens.
                ocr_texts = [] if vector_authoritative else run_ocr_on_image(preview_path, fast_mode=fast_ocr)
            except Exception as exc:
                logger.warning("OCR fallback on %s: %s", conversion_id, exc)
                fallback_flags.append(f"OCR_FAILED: {exc}")
                ocr_texts = []
                warnings_out.append(f"OCR could not read text from this scan ({exc}); verify all dimensions manually.")
            all_texts = texts + ocr_texts
            geometry["texts"] = all_texts
            src = "explicit_vector" if texts else "explicit_ocr"
            dims = extract_dimensions_from_texts(all_texts, default_unit=units, source=src)
            _table_guarded = _guard_table_cell_dims(dims, texts)
            _table_guarded += _guard_catalog_number_dims(dims, texts)
            if _table_guarded:
                extra_pdf_meta = {**(extra_pdf_meta or {}),
                                  "table_cell_dims_guarded":
                                      _table_guarded}
            # Phase 12 round 2: bound dimension spans must reach multiview
            # envelope tagging, so bind them BEFORE analyze_multiview (the
            # raster parser previously appended its bound dims afterwards,
            # and vector sheets whose terminators went undetected never
            # produced spans at all). Deduped against the text dims above.
            _raster_pre = None
            _spec_table_issues: List[str] = []
            if source_type == "pdf" and vector_authoritative \
                    and not prep.get("auto_rotated") and rotate_deg % 360 == 0:
                try:
                    from app.services.dim_line_parser import parse_vector_pdf_dimensions
                    from app.services.vector_pdf_reconstructor import (
                        _segment_pdf_sheet_cached as segment_pdf_sheet)
                    _sheet = segment_pdf_sheet(drawing_path, page_index=page_index)
                    # Phase 14 round 2: dual-unit dims reach multiview
                    # envelope tagging / scale calibration (values in
                    # mm; view extents in preview px).
                    if _sheet.get("dual_unit_dims"):
                        geometry["dual_unit_dims"] = _sheet["dual_unit_dims"]
                    _zoom = (float(prep.get("preview_width_px") or 0)
                             / float(_sheet.get("page_width_pt") or 1)) or 2.0
                    # Dimension-line / arrowhead spans in preview px
                    # for dual-unit scale consensus (single-view
                    # sheets have only two envelope extents).
                    if _sheet.get("thin_segs"):
                        geometry["thin_segs"] = [
                            [float(c) * _zoom for c in s[:4]]
                            for s in _sheet["thin_segs"]]
                    if _sheet.get("arrowheads"):
                        geometry["arrowheads"] = [{
                            "tip": [float(a["tip"][0]) * _zoom,
                                    float(a["tip"][1]) * _zoom],
                            "dir": list(a["dir"]),
                        } for a in _sheet["arrowheads"]
                            if isinstance(a, dict) and a.get("tip")
                            and a.get("dir")]
                    _parsed = parse_vector_pdf_dimensions(
                        _sheet, symbol_values=symbol_values,
                        pdf_path=drawing_path, page_index=page_index)
                    # Spec-table sheets: the parser's undimensioned-
                    # feature issues (threaded mounting hole count/
                    # position/depth, two-piece split geometry) are
                    # precise blockers the multiview path otherwise
                    # drops -- only bound linear dims were merged.
                    if _parsed.get("raster_spec_table"):
                        _spec_table_issues = [
                            str(_i) for _i in (_parsed.get("issues")
                                               or [])
                            if "not dimensioned" in str(_i)
                            or "not determined" in str(_i)]
                    _bound, _hints = _vector_bound_dims(
                        prep, _sheet, _parsed, _zoom, units,
                        geometry.get("detected_views_hint") or [])
                    _n_bound = _merge_bound_dims(dims, _bound)
                    _guarded = _guard_title_seed_dims(
                        dims, texts, _sheet.get("excluded_boxes") or [])
                    if _hints:
                        # Tight sheet bounds win per view type; raster
                        # hints for view types the sheet missed stay.
                        _sheet_types = {h["view_type"] for h in _hints}
                        geometry["detected_views_hint"] = _hints + [
                            h for h in geometry.get("detected_views_hint") or []
                            if h.get("view_type") not in _sheet_types]
                    extra_pdf_meta = {**(extra_pdf_meta or {}),
                                      "bound_span_wiring": {
                                          "bound_dims_merged": _n_bound,
                                          "sheet_view_hints": bool(_hints),
                                          "guarded_title_numbers": _guarded,
                                      }}
                except Exception as exc:
                    logger.warning("Bound-span wiring failed: %s", exc)
                    fallback_flags.append(f"BOUND_SPAN_WIRING_FAILED: {exc}")
            elif not vector_authoritative:
                try:
                    from app.services.raster_dim_parser import parse_raster_dimensions
                    _raster_pre = parse_raster_dimensions(str(preview_path), all_texts)
                    _hints_px = geometry.get("detected_views_hint") or []
                    _bound = []
                    for _d in _raster_pre.get("dimensions") or []:
                        if _d.get("low_confidence") or _d.get("confidence", 0) < 0.6:
                            continue
                        _lb = _d.get("line_bbox") or [0, 0, 0, 0]
                        _mx, _my = 0.5 * (_lb[0] + _lb[2]), 0.5 * (_lb[1] + _lb[3])
                        _vt = None
                        for _h in _hints_px:
                            _b = _h.get("bounds") or {}
                            if _b and _b["x"] - 60 <= _mx <= _b["x"] + _b["w"] + 60 \
                                    and _b["y"] - 60 <= _my <= _b["y"] + _b["h"] + 60:
                                _vt = _h.get("view_type")
                                break
                        _bound.append({
                            "value": float(_d["value_mm_or_raw"]), "unit": "mm",
                            "raw_text": _d.get("text") or "",
                            "kind": _d.get("kind") or "linear",
                            "axis": "H" if _d.get("orientation") == "horizontal" else "V",
                            "view_type": _vt,
                            "span_px": _d.get("span_px"),
                            "line_bbox": _lb,
                            "source": "raster_dim_line",
                            "confidence": float(_d.get("confidence") or 0.6),
                            "notes": "Bound to detected raster dimension line/arrowheads.",
                        })
                    _merge_bound_dims(dims, _bound)
                except Exception as exc:
                    logger.warning("Raster bound-span wiring failed: %s", exc)
                    _raster_pre = None
            # Phase 13: continuation-sheet dims merge (same evidence gates
            # as the CAD path) before multiview tagging; catalog pages
            # keep dimension-page selection.
            _mp_ingest = None
            if source_type == "pdf" and int(prep.get("page_count") or 1) > 1:
                try:
                    _mp_ingest = _ingest_continuation_pages(
                        drawing_path, page_index, dims)
                    extra_pdf_meta = {**(extra_pdf_meta or {}), "multi_page": {
                        k: _mp_ingest[k] for k in
                        ("page_count", "dimension_page", "pages",
                         "merged_pages", "views")}}
                    if _mp_ingest["merged_pages"]:
                        dims.extend(_mp_ingest["added_dims"])
                        for _key in ("bound_callouts", "unclassified_callouts",
                                     "non_geometric_callouts"):
                            extra_pdf_meta[_key] = list(
                                extra_pdf_meta.get(_key) or []) + _mp_ingest[_key]
                except Exception as exc:
                    logger.warning("Continuation-sheet ingestion failed: %s", exc)
                    fallback_flags.append(f"MULTIPAGE_INGESTION_FAILED: {exc}")
                    _mp_ingest = None
            mv = analyze_multiview(
                geometry=geometry,
                extracted_dims=dims,
                projection=projection,
                default_unit=units,
                image_path=preview_path,
                strict_blind=True,
            )
            suggested_params = dict(mv["suggested_parameters"])
            detected_views = list(mv.get("detected_views", []))
            views_present = [v["view_type"] for v in detected_views if v.get("view_type")]
            vb_map = {v["view_type"]: v["bounds"] for v in detected_views if v.get("view_type") and v.get("bounds")}
            missing_info = list(mv.get("missing_info", []))
            _collar_qs = _collar_precise_questions(suggested_params)
            if _collar_qs:
                # Builder modeled the split/clamp/mounting evidence;
                # generic spec-table issues are superseded by the
                # precise remaining questions.
                missing_info = [
                    m for m in missing_info
                    if "Threaded mounting hole" not in m
                    and "Two-piece/clamp" not in m]
                for _q in _collar_qs:
                    if _q not in missing_info:
                        missing_info.append(_q)
            else:
                for _iss in _spec_table_issues:
                    if _iss not in missing_info:
                        missing_info.append(_iss)
            vb_map, _dropped_crops = _drop_invalid_silhouette_crops(
                vb_map, preview_path)
            if _dropped_crops:
                # The reconstruct router rebuilds its view-bounds
                # map from analysis detected_views (with a section
                # fallback for front), so invalid crops must be
                # marked there too, not only in vb_map.
                for _v in detected_views:
                    if _v.get("view_type") in _dropped_crops:
                        _v["bounds"] = None
                        _v["silhouette_invalid"] = True
                _msg = (
                    "Raster view silhouette(s) "
                    + ", ".join(_dropped_crops)
                    + " are not projection-verifiable (low-contrast "
                    "outer lines; thresholded ink is interior "
                    "features only) — projection check reports WARN, "
                    "not PASS/FAIL, on this evidence.")
                if _msg not in missing_info:
                    missing_info.append(_msg)
            if _mp_ingest is not None and _mp_ingest["merged_pages"]:
                detected_views.extend(_mp_ingest["views"])
                for _v in _mp_ingest["views"]:
                    if _v["view_type"] not in views_present:
                        views_present.append(_v["view_type"])
                _sheet_nos = ", ".join(
                    str(p + 1) for p in _mp_ingest["merged_pages"])
                missing_info.append(
                    f"Continuation sheet page(s) {_sheet_nos} ingested with "
                    f"provenance ({len(_mp_ingest['added_dims'])} new "
                    f"dimension(s), {len(_mp_ingest['views'])} view(s)); "
                    "features dimensioned only there have not been "
                    "reconciled against the modeled solid — confirm/model "
                    "them before VERIFIED.")
            warnings_out.extend(mv.get("warnings", []))
            inconsistencies_out.extend(mv.get("inconsistencies", []))
            # Phase 14 round 2: envelope/scale evidence is part of the
            # analysis payload (dual-unit consensus calibration and
            # repaired projection pairing included).
            _env = mv.get("envelope_tagging") or {}
            if _env:
                extra_pdf_meta = {**(extra_pdf_meta or {}),
                                  "envelope_tagging": _env}
                _scale = _env.get("scale") or {}
                if _scale.get("calibrated"):
                    extra_pdf_meta["scale_calibrated"] = True
                    extra_pdf_meta["scale_residual_rel"] = _scale.get(
                        "residual_rel")
                    if _scale.get("basis") == "dual_unit_dims_consensus":
                        _tags = _env.get("tags") or {}
                        _env_txt = ", ".join(
                            f"{r}={_tags[r]['value_mm']:g} mm"
                            for r in ("length", "width", "height")
                            if _tags.get(r))
                        _msg = (
                            f"Scale calibrated from dual-unit dimension "
                            f"consensus (residual "
                            f"{(_scale.get('residual_rel') or 0) * 100:.3f}%); "
                            f"envelope bound ({_env_txt}). Feature "
                            f"geometry (holes/bends/steps) still requires "
                            f"confirmation before VERIFIED.")
                        if _msg not in missing_info:
                            missing_info.append(_msg)
            drawing_ir = mv.get("drawing_ir")
            conf_score = float(mv["confidence_score"])
            projection_label = mv["projection_label"]

            # Phase 9 Steps 4-5: multi-part detection + raster dimension lines.
            try:
                from app.services.multipart_sheet import detect_multipart_sheet
                _mp = detect_multipart_sheet(all_texts)
                if _mp and (_mp.get("confidence", 0) >= 0.8 or any(
                    pt.get("source") in ("numbered_label", "parts_list") for pt in _mp.get("parts", [])
                )):
                    extra_pdf_meta = {**(extra_pdf_meta or {}), "multipart": _mp}
                    _labels = [pt["label"] for pt in _mp.get("parts", [])][:12]
                    missing_info.append(
                        "Multi-part detail sheet detected"
                        + (" (part isolation confidence low)" if _mp.get("low_confidence") else "")
                        + f". Select which part to reconstruct: {', '.join(_labels)}."
                    )
            except Exception as exc:
                logger.warning("Multipart detection failed: %s", exc)
            # Raster isolation/dim-binding is for genuine raster sheets only;
            # a vector-authoritative sheet (iso render included) never enters it.
            if not vector_authoritative:
                try:
                    from app.services.raster_dim_parser import (
                        calibrate_scale, parse_raster_dimensions, raster_verdict_input,
                    )
                    # Reuse the pre-multiview parse (its bound dims already
                    # merged into dims); parse here only as a fallback.
                    _rd = _raster_pre or parse_raster_dimensions(str(preview_path), all_texts)
                    _cal = calibrate_scale(_rd.get("dimensions") or [])
                    # Phase 11: raster view pairing / per-view scale / part
                    # isolation wired into the verdict path. Multi-part sheets
                    # block reconstruction until one part is isolated; single-
                    # part sheets keep the existing dim-append behaviour.
                    _verdict = raster_verdict_input(_rd)
                    if extra_pdf_meta is None:
                        extra_pdf_meta = {}
                    extra_pdf_meta["raster_dimensions"] = {
                        "dimensions": _rd.get("dimensions") or [],
                        "lines_detected": _rd.get("lines_detected"),
                        "arrowheads_detected": _rd.get("arrowheads_detected"),
                        "unbound_tokens": _rd.get("unbound_tokens") or [],
                        "scale_calibration": _cal,
                        "evidence": _rd.get("evidence"),
                        "verdict_input": _verdict,
                    }
                    if (_verdict.get("sheet") or {}).get("multi_part_suspected"):
                        for _reason in _verdict.get("clarification_reasons") or []:
                            _msg = f"Raster multi-part sheet: {_reason}."
                            if _msg not in missing_info:
                                missing_info.append(_msg)
                    if _raster_pre is None:
                        # Fallback path only: pre-multiview wiring already
                        # merged these bound dims (with spans) into dims.
                        for _d in _rd.get("dimensions") or []:
                            if not _d.get("low_confidence") and _d.get("confidence", 0) >= 0.6:
                                dims.append({
                                    "id": f"raster_dim_{len(dims) + 1}",
                                    "label": _d.get("text") or "raster dimension",
                                    "kind": _d.get("kind") or "linear",
                                    "value": float(_d["value_mm_or_raw"]),
                                    "unit": "mm",
                                    "raw_text": _d.get("text") or "",
                                    "source": "raster_dim_line",
                                    "confidence": float(_d.get("confidence") or 0.6),
                                    "verified": False,
                                    "notes": "Bound to detected raster dimension line/arrowheads.",
                                })
                except Exception as exc:
                    logger.warning("Raster dimension parsing failed: %s", exc)

            # Phase 3: Measure exact hole center coordinates & tight Top/Front view bounds from vector PDF
            # or sub-pixel raster contour calibration (ZERO `hole_margin` proportion placement!).
            assumed_defaults = set(suggested_params.get("_assumed_defaults_used") or [])
            # An end-view axial envelope (round part seen end-on:
            # front = circular face, height = axial width) has no
            # top plate face -- plate hole calibration against a
            # "top-view envelope rectangle" is inapplicable and its
            # failure is not a blocker.  The undimensioned hole/split
            # questions above are the precise blockers there.
            _end_view_envelope = str(
                (suggested_params.get("_envelope_tags") or {}).get(
                    "height") or "").startswith("end_view_")
            if (
                suggested_params.get("part_type") == "plate_with_holes"
                and not _end_view_envelope
                and "length" not in assumed_defaults
                and "width" not in assumed_defaults
                and "height" not in assumed_defaults
            ):
                from app.services.hole_position_extractor import extract_plate_holes_and_views

                exp_hd = float(suggested_params.get("hole_pattern_diameter") or 0.0) or None
                exp_hc = int(suggested_params.get("hole_pattern_count") or 0) or None
                hole_res = extract_plate_holes_and_views(
                    image_path=preview_path,
                    length_mm=float(suggested_params["length"]),
                    width_mm=float(suggested_params["width"]),
                    height_mm=float(suggested_params["height"]),
                    expected_hole_diameter_mm=exp_hd,
                    expected_hole_count=exp_hc,
                    pdf_vector_rects=prep.get("pdf_vector_rects") if prep.get("is_vector_pdf") else None,
                    pdf_vector_circles=prep.get("pdf_vector_circles") if prep.get("is_vector_pdf") else None,
                )
                if hole_res["view_bounds_map"] and (
                        hole_res.get("calibrated") or not vb_map):
                    # Phase 35: an uncalibrated extractor rectangle
                    # (table column picked as plan) must not replace
                    # segmented view bounds feeding CHECK A/B/C;
                    # its calibration issue is still reported below.
                    vb_map = dict(hole_res["view_bounds_map"])
                    detected_views = [
                        {
                            "view_type": vt,
                            "detection_source": "pdf_vector_rect" if prep.get("is_vector_pdf") else "raster_ortho_rect",
                            "bounds": b,
                            "confidence": 0.96 if prep.get("is_vector_pdf") else 0.90,
                        }
                        for vt, b in vb_map.items()
                    ]
                    views_present = list(vb_map.keys())
                    if "top" in vb_map and "front" in vb_map:
                        # Drop stale single-view complaints once BOTH clean orthographic views are paired!
                        missing_info = [
                            m for m in missing_info
                            if "Single orthographic view" not in m
                            and "Height / thickness (3rd dimension)" not in m
                            and "Missing Top and Side orthographic projections" not in m
                            and "No hatched sectional view detected" not in m
                            and "differ by" not in m
                        ]
                        inconsistencies_out = [
                            inc for inc in inconsistencies_out
                            if "differ by" not in inc
                        ]
                if hole_res["calibrated"] and not hole_res["issues"] and hole_res["holes"]:
                    suggested_params["holes"] = hole_res["holes"]
                    suggested_params["hole_pattern_type"] = "none"
                    suggested_params["hole_pattern_count"] = 0
                    suggested_params["_hole_calibration"] = {
                        "calibrated": True,
                        "scale_residual_rel": hole_res["scale_residual_rel"],
                        "scale_x_mm_per_px": hole_res["scale_x_mm_per_px"],
                        "scale_y_mm_per_px": hole_res["scale_y_mm_per_px"],
                        "source": hole_res["holes"][0]["position_source"],
                    }
                else:
                    # Never fall back to `hole_margin` proportion guessing when calibration/count fails!
                    suggested_params["holes"] = []
                    suggested_params["hole_pattern_type"] = "none"
                    suggested_params["hole_pattern_count"] = 0
                    for iss in hole_res["issues"]:
                        # Dual-unit consensus already calibrated the
                        # sheet scale and bound the envelope; a stale
                        # plate-pairing sx/sy residual is not a scale
                        # failure -- the open item is hole centers.
                        if "Scale calibration residual" in iss and (
                                extra_pdf_meta or {}).get(
                                "scale_calibrated"):
                            iss = (
                                "Hole center positions are not calibrated "
                                "against the dual-unit envelope scale "
                                "(plate top-view pairing does not match "
                                "the bound envelope) — confirm hole "
                                "pattern positions before VERIFIED; "
                                "sheet scale itself is calibrated.")
                        if iss not in missing_info:
                            missing_info.append(iss)
                    if exp_hc and not hole_res["issues"]:
                        missing_info.append(
                            f"Could not measure {exp_hc}× hole center positions from the drawing — confirm positions manually."
                        )

    # Phase 9 Step 1: sanity-bound every extracted dimension/param.
    # Implausible values -> NEEDS CLARIFICATION naming the suspect, never
    # HTTP 422 / exception / silent clamp.
    suspect_dimensions: List[Dict[str, Any]] = []
    try:
        from app.services.dimension_sanity import sanitize_dims, sanitize_suggested_params
        suggested_params, _sus_p, _sus_msgs = sanitize_suggested_params(suggested_params)
        dims, _sus_d = sanitize_dims(dims)
        suspect_dimensions = list(_sus_p) + list(_sus_d)
        for _m in _sus_msgs:
            if _m not in missing_info:
                missing_info.append(_m)
        for _sd in _sus_d:
            _m = (f"Suspect dimension value {_sd.get('value')} ({_sd.get('reason')}) "
                  "requires engineer confirmation — not used.")
            if _m not in missing_info:
                missing_info.append(_m)
    except Exception as exc:
        logger.warning("Dimension sanity failed: %s", exc)
        fallback_flags.append(f"SANITY_CHECK_FAILED: {exc}")

    if fdg is None:
        seed_feats: List[Dict[str, Any]] = [{
            "id": "outer_envelope",
            "feature_type": "outer_envelope",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "front",
            "params": {
                "length_mm": float(suggested_params.get("length", 0.0) or 0.0),
                "width_mm": float(suggested_params.get("width", 0.0) or 0.0),
                "height_mm": float(suggested_params.get("height", 0.0) or 0.0),
            },
        }]
        seed_holes = list(suggested_params.get("holes") or [])
        for idx_h, h in enumerate(seed_holes):
            seed_feats.append({
                "id": str(h.get("id") or f"hole_{idx_h + 1}"),
                "feature_type": "blind_hole" if h.get("depth") else "through_hole",
                "position_mm": [float(h.get("x", 0.0)), float(h.get("y", 0.0)), 0.0],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": "top",
                "position_source": h.get("position_source") or ("vector" if source_type in ("vector_dxf", "vector_svg") else "engineer-confirmed"),
                "params": {"diameter_mm": float(h.get("diameter", 0.0) or 0.0), "depth_mm": h.get("depth")},
            })
        for idx_s, s in enumerate(suggested_params.get("slots") or []):
            seed_feats.append({
                "id": str(s.get("id") or f"slot_{idx_s + 1}"),
                "feature_type": "slot",
                "position_mm": [float(s.get("x", 0.0)), float(s.get("y", 0.0)), 0.0],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": "top",
                "params": {
                    "length_mm": float(s.get("length", 0.0) or 0.0),
                    "width_mm": float(s.get("width", 0.0) or 0.0),
                    "depth_mm": s.get("depth"),
                },
            })
        fdg = build_feature_dim_graph(seed_feats, dims, default_unit=units, views_present=views_present, ambiguities=inconsistencies_out)

    # Surface any feature-dim-graph ambiguities directly as missing_info (NEEDS CLARIFICATION)
    for amb in fdg.get("ambiguities") or []:
        if amb not in missing_info:
            missing_info.append(amb)

    prop_res = None
    unrec_list: List[Dict[str, Any]] = []
    overlay_payload: Optional[Dict[str, Any]] = None
    try:
        prop_res = propagate_dimensions_and_check_consistency(fdg.get("features", []))
        fdg["features"] = prop_res["features"]
        suggested_params = apply_propagated_dimensions_to_spec(suggested_params, prop_res)
        unrec_list = detect_unrecognised_annotations(geometry.get("texts", []), dims) if source_type in ("raster", "pdf") else []
        overlay_payload = build_dimension_overlay_payload(
            dims=dims,
            fdg=fdg,
            prop_result=prop_res,
            unrecognised=unrec_list,
            image_width_px=prep.get("preview_width_px"),
            image_height_px=prep.get("preview_height_px"),
        )
        for cf in prop_res.get("conflicts", []):
            inconsistencies_out.append(cf["message"])
    except Exception as exc:
        logger.warning("Dimension propagation/overlay failed on %s: %s", conversion_id, exc)
        fallback_flags.append(f"PROPAGATION_FAILED: {exc}")

    # Guarantee fallback flags never pass silently
    if fallback_flags:
        suggested_params["_fallback_flags"] = list(fallback_flags)

    # Phase 13: if undimensioned feature depth is the sole blocker class,
    # ask ONE precise question naming feature + missing depth (bound-callout
    # echoes of the same feature fold into it; units stays separate; any
    # distinct blocker leaves the list untouched).
    missing_info = consolidate_depth_clarifications(missing_info)
    # Phase 14: pure stock descriptors (t=) are tagged thickness
    # evidence, not unclassified annotations; thread-depth/chamfer-size
    # echoes fold into one precise question. Gates unchanged.
    missing_info, _stock_mm = _consume_stock_descriptor_annotations(
        missing_info, default_unit=units)
    if _stock_mm is not None:
        suggested_params["_stock_thickness_mm"] = _stock_mm
    missing_info = consolidate_thread_chamfer_clarifications(missing_info)
    # Phase 15: spec-table/limit/explicit-unit bound echoes fold into
    # one precise question (duplicates deduped); nothing dropped.
    missing_info = consolidate_bound_dimension_clarifications(missing_info)
    # Phase 15 round 5: same-spacing groove pair across companion
    # elevations, and half-section/thread-depth/reference confirms
    # on one turned elevation, each fold into one precise question.
    missing_info = consolidate_groove_clarifications(missing_info)
    missing_info = \
        consolidate_section_thread_reference_clarifications(missing_info)
    # Phase 15 round 6: a raster variant-table item already asks the
    # variant-selection + undimensioned-hole question; parametric /
    # multi-part / scale-calibration / variant-entry echoes of the
    # same table fold away (distinct blockers stay).
    missing_info = consolidate_variant_table_clarifications(missing_info)
    # Phase 26: raster routing replaces missing_info and can drop
    # the parametric variant-selection question even though the
    # size table was detected (square-flange catalog sheets then
    # ask plate questions instead of variant + hole-pattern
    # binding). Restore it whenever a parametric table exists, no
    # variant is selected, and no variant question survives.
    _epm26 = locals().get("extra_pdf_meta")
    _param26 = _epm26.get("parametric") \
        if isinstance(_epm26, dict) else None
    if _param26 and not selected_variant \
            and _param26.get("kind") != "raster_variant_table" \
            and not any("Select a variant" in m
                        or "variant row" in m for m in missing_info):
        _vids26 = [str(v.get("id")) for v in
                   _param26.get("variants", [])][:12]
        if _vids26:
            missing_info.append(
                "Parametric drawing: dimensions are symbols "
                f"({', '.join(_param26.get('symbols', []))}) keyed "
                "to a size table. Select a variant row to bind "
                "dimensions: " + ", ".join(_vids26)
                + ". (Envelope, hole-pattern spacing/diameter and "
                "thickness bind from the selected row.)")

    # Phase 17: revolved ring/hub candidate from diameter callouts +
    # section view.  Buildable only through the pure builder's checks;
    # otherwise its one precise question replaces generic guessing.
    ring_candidate = None
    shaft_candidate = None
    _vector_geometry_counts = None
    _diameter_routing: List[Dict[str, Any]] = []
    _section_labeling: List[Dict[str, Any]] = []
    try:
        # Phase 19: bound fit/diameter callouts (extractable-text
        # sheets) route into ring evidence under the same gates;
        # section labeling dedupes detail explosion and labels
        # half-section / SECTION-marker elevations.  Original dims,
        # views and blockers are untouched unless the section
        # binding actually consumes the callouts.
        from app.services.diameter_evidence import (
            route_diameter_evidence, section_view_evidence)
        _extra_meta = locals().get("extra_pdf_meta") or {}
        # Phase 20: cad_pdf sheets handed datum binding an empty
        # geometry dict (no lines/circles/texts), so routed evidence
        # could never build.  Extract vector section geometry
        # (profile/hidden/centre/hatch strokes + circles + words in
        # preview px) for the ring/shaft candidates only; the raster
        # path (outline-text sheets) keeps its measured geometry.
        _cand_geometry = geometry
        _segmented_bounds = None
        if source_type == "pdf" and _extra_meta.get("sheet_summary") \
                and not prep.get("auto_rotated"):
            try:
                from app.services.vector_pdf_reconstructor import (
                    _segment_pdf_sheet_cached as _seg_cached)
                from app.services.vector_section_geometry import (
                    extract_vector_geometry)
                _sel = int((_extra_meta.get("sheet_summary") or {})
                           .get("page_selected", page_index))
                _sheet = _seg_cached(drawing_path, page_index=_sel)
                _vgeo = extract_vector_geometry(
                    drawing_path, _sel, sheet=_sheet)
                if _vgeo.get("lines"):
                    _cand_geometry = _vgeo
                    _segmented_bounds = _vgeo.get("view_bounds_px")
                    _vector_geometry_counts = _vgeo.get("counts")
            except Exception as exc:
                logger.warning("Vector section geometry failed on %s: %s",
                               conversion_id, exc)
        _ring_views, _ring_vb, _section_labeling = \
            section_view_evidence(
                views_present, vb_map, missing_info,
                _cand_geometry.get("texts", []),
                segmented_bounds=_segmented_bounds)
        _evidence_dims, _diameter_routing = route_diameter_evidence(
            dims, _extra_meta.get("bound_callouts"),
            _extra_meta.get("unclassified_callouts"),
            has_section_view="section" in _ring_views)
        # Original dims first: routed evidence is a fallback for
        # starved sheets and must never override a buildable or
        # geometry-ambiguous binding from the original evidence
        # (a fit-marked groove width routed as a diameter would
        # otherwise block a correct section binding).
        ring_candidate = _revolved_ring_candidate(
            dims, _ring_views, geometry=_cand_geometry,
            view_bounds_map=_ring_vb)
        if _diameter_routing and (
                ring_candidate is None
                or ring_candidate.get("status") != "buildable"):
            _routed = _revolved_ring_candidate(
                _evidence_dims, _ring_views, geometry=_cand_geometry,
                view_bounds_map=_ring_vb)
            if _routed is not None and (
                    ring_candidate is None
                    or _routed.get("status") == "buildable"):
                ring_candidate = _routed
        if ring_candidate is not None and _diameter_routing:
            ring_candidate["diameter_evidence_routing"] = \
                _diameter_routing
        if ring_candidate is not None and _section_labeling:
            ring_candidate["section_labeling"] = _section_labeling
        # Phase 20: stepped-OD shaft candidate, same fallback-only
        # discipline: original dims first, routed evidence only when
        # absent or buildable; never overrides a buildable ring.
        if not (ring_candidate
                and ring_candidate.get("status") == "buildable"):
            shaft_candidate = _turned_shaft_candidate(
                dims, _ring_views, geometry=_cand_geometry,
                view_bounds_map=_ring_vb,
                bound_callouts=_extra_meta.get("bound_callouts"))
            if _diameter_routing and (
                    shaft_candidate is None
                    or shaft_candidate.get("status") != "buildable"):
                _routed_shaft = _turned_shaft_candidate(
                    _evidence_dims, _ring_views,
                    geometry=_cand_geometry, view_bounds_map=_ring_vb,
                    bound_callouts=_extra_meta.get("bound_callouts"))
                if _routed_shaft is not None and (
                        shaft_candidate is None
                        or _routed_shaft.get("status") == "buildable"):
                    shaft_candidate = _routed_shaft
    except Exception as exc:
        logger.warning("Revolved ring candidate failed on %s: %s",
                       conversion_id, exc)
        ring_candidate = None
    if ring_candidate is not None:
        if ring_candidate.get("status") == "buildable" and missing_info:
            _hint = dict(ring_candidate.get("spec_hint") or {})
            suggested_params.update(_hint)
            suggested_params["feature_graph"] = {
                **ring_candidate["feature_graph"],
                "bound_dimension_raws": sorted({
                    str(b.get("raw_text") or "")
                    for b in ring_candidate.get(
                        "bound_dimensions") or []})}
            suggested_params["classification_note"] = (
                "Stepped revolved ring/hub from section view + bound "
                "diameter callouts; every bound dimension modeled "
                "within 0.1 mm (builder checks pass).")
            suggested_params["_ring_bound_dimensions"] = \
                ring_candidate.get("bound_dimensions")
            # Phase 18: section-geometry binding that consumed every
            # explicit callout resolves the generic blockers it
            # actually answers — seeded envelope guesses and false
            # multi-part/scale-calibration echoes.  Anything else
            # stays a blocker; unconsumed callouts keep all blockers.
            _binding = ring_candidate.get("section_binding") or {}
            if _binding and not _binding.get("unconsumed"):
                _consumed_raws = {
                    str(b.get("raw_text") or "")
                    for b in ring_candidate.get("bound_dimensions")
                    or []}
                def _resolved_by_ring(msg: str) -> bool:
                    m = str(msg).lower()
                    if "bound dimension(s)" in m:
                        # Phase 19: a bound-callout clarification is
                        # resolved only when every callout it names
                        # was consumed by the section binding.
                        import re as _re2
                        _named = _re2.findall(r"'([^']+)'", str(msg))
                        return bool(_named) and all(
                            n in _consumed_raws for n in _named)
                    return (
                        ("seeded" in m and "display only" in m)
                        or "candidate part regions" in m
                        or "part region" in m and "isolation" in m
                        or "no view has >=2 usable bound dimensions" in m
                        or "counterbore depth is not" in m
                        or "groove" in m and "datum" in m)
                missing_info = [m for m in missing_info
                                if not _resolved_by_ring(m)]
                # Feature-linked FDG + tight orthogonal view bounds:
                # section elevation (side) + circular end view (top)
                # are the two projections of an axisymmetric part;
                # a stale "front" region (title furniture) must not
                # fail CHECK_A for a part it does not depict.
                fdg = _ring_feature_dim_graph(
                    ring_candidate, dims, views_present)
                _ev = _binding.get("evidence") or {}
                _env_px = _ev.get("part_envelope_px")
                _circ_px = _ev.get("circular_view_bounds_px")
                if _env_px and _circ_px:
                    # Pad tight bounds: a crop whose boundary stroke
                    # touches the crop edge breaks contour hierarchy
                    # (void rings merge with the border).
                    def _padded(b):
                        px = max(16.0, 0.04 * float(b["w"]))
                        py = max(16.0, 0.04 * float(b["h"]))
                        return {"x": float(b["x"]) - px,
                                "y": float(b["y"]) - py,
                                "w": float(b["w"]) + 2 * px,
                                "h": float(b["h"]) + 2 * py}
                    vb_map = {k: v for k, v in vb_map.items()
                              if k not in ("front", "side", "top")}
                    vb_map["side"] = _padded(_env_px)
                    vb_map["top"] = _padded(_circ_px)
                    views_present = [v for v in views_present
                                     if v not in ("front", "side", "top")]
                    views_present += ["side", "top"]
                    fdg["views_present"] = list(views_present)
        elif missing_info:
            # Refusal only surfaces when the sheet is already blocked:
            # a ring-shaped candidate must not downgrade a spec the
            # existing builders already modeled cleanly (flange /
            # column-base families with section + diameters).
            _q = str(ring_candidate.get("question") or "")
            if _q and _q not in missing_info:
                missing_info.append(_q)
            suggested_params["classification_note"] = (
                "UNVERIFIED PLACEHOLDER classification — stepped "
                "revolved ring/hub candidate, but bound evidence is "
                "incomplete (see clarification question). "
                + str(suggested_params.get("classification_note")
                      or "")).strip()
            conf_score = min(conf_score, 0.35)

    # Phase 20: stepped shaft buildable -> spec/FDG from bound
    # callouts; refusal surfaces only when already blocked (never
    # downgrade a cleanly modeled spec), same guard as ring.
    if shaft_candidate is not None and not (
            ring_candidate
            and ring_candidate.get("status") == "buildable"):
        if shaft_candidate.get("status") == "buildable" and missing_info:
            suggested_params.update(
                dict(shaft_candidate.get("spec_hint") or {}))
            suggested_params["feature_graph"] = {
                **shaft_candidate["feature_graph"],
                "bound_dimension_raws": sorted({
                    str(b.get("raw_text") or "")
                    for b in shaft_candidate.get(
                        "bound_dimensions") or []})}
            suggested_params["classification_note"] = (
                "Stepped turned shaft from elevation/section geometry "
                "+ bound diameter/axial callouts; every bound "
                "dimension modeled within 0.1 mm (builder checks "
                "pass).")
            suggested_params["_shaft_bound_dimensions"] = \
                shaft_candidate.get("bound_dimensions")
            _sbinding = shaft_candidate.get("shaft_binding") or {}
            if _sbinding and not _sbinding.get("unconsumed"):
                _consumed_raws = {
                    str(b.get("raw_text") or "")
                    for b in shaft_candidate.get("bound_dimensions")
                    or []}
                def _resolved_by_shaft(msg: str) -> bool:
                    m = str(msg).lower()
                    if "bound dimension(s)" in m \
                            or "unclassified annotation" in m:
                        # Phase 23: an unclassified token naming a
                        # dimension the shaft binding consumed
                        # (e.g. section-view keyway floor height
                        # duplicating the radial ordinate) is
                        # resolved only when every named text was
                        # consumed as a bound dimension.
                        import re as _re3
                        _named = _re3.findall(r"'([^']+)'", str(msg))
                        return bool(_named) and all(
                            n in _consumed_raws for n in _named)
                    return (("seeded" in m and "display only" in m)
                            or "candidate part regions" in m
                            or "thickness / height not explicitly"
                            in m)
                missing_info = [m for m in missing_info
                                if not _resolved_by_shaft(m)]
                fdg = _shaft_feature_dim_graph(
                    shaft_candidate, views_present)
                _sev = _sbinding.get("evidence") or {}
                _senv = _sev.get("part_envelope_px")
                if _senv:
                    def _spadded(b):
                        px = max(16.0, 0.04 * float(b["w"]))
                        py = max(16.0, 0.04 * float(b["h"]))
                        return {"x": float(b["x"]) - px,
                                "y": float(b["y"]) - py,
                                "w": float(b["w"]) + 2 * px,
                                "h": float(b["h"]) + 2 * py}
                    # Shaft elevation is the side projection; a
                    # circular end view, when present, stays top.
                    # Phase 23 view-collapse dedupe: a segmented
                    # view whose bounds substantially coincide
                    # with the elevation envelope is the SAME
                    # projection segmented twice (labelled top),
                    # not an orthogonal view -- comparing the
                    # model's top projection against the elevation
                    # crop is a category error.  Distinct views
                    # (low overlap) are kept and still checked.
                    def _iou(a, b):
                        try:
                            ax0, ay0 = float(a["x"]), float(a["y"])
                            ax1 = ax0 + float(a["w"])
                            ay1 = ay0 + float(a["h"])
                            bx0, by0 = float(b["x"]), float(b["y"])
                            bx1 = bx0 + float(b["w"])
                            by1 = by0 + float(b["h"])
                        except (TypeError, ValueError, KeyError):
                            return 0.0
                        iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
                        ih = max(0.0, min(ay1, by1) - max(ay0, by0))
                        inter = iw * ih
                        union = ((ax1 - ax0) * (ay1 - ay0)
                                 + (bx1 - bx0) * (by1 - by0) - inter)
                        return inter / union if union > 0 else 0.0

                    _collapsed = [
                        k for k, v in vb_map.items()
                        if k not in ("front", "side")
                        and isinstance(v, dict)
                        and _iou(v, _senv) >= 0.6]
                    # A second elevation in a distinct region is
                    # the front projection; keep it for CHECK_A
                    # instead of discarding it with the labels.
                    _front_b = vb_map.get("front")
                    if not (isinstance(_front_b, dict)
                            and _iou(_front_b, _senv) < 0.6):
                        _front_b = None
                    vb_map = {k: v for k, v in vb_map.items()
                              if k not in ("front", "side")
                              and k not in _collapsed}
                    vb_map["side"] = _spadded(_senv)
                    if _front_b is not None:
                        vb_map["front"] = _front_b
                    views_present = [v for v in views_present
                                     if v not in ("front", "side")
                                     and v not in _collapsed]
                    views_present.append("side")
                    if _front_b is not None:
                        views_present.append("front")
                    fdg["views_present"] = list(views_present)
        elif missing_info:
            _q = str(shaft_candidate.get("question") or "")
            # Only surface shaft questions with positive shaft
            # evidence (measured steps), not generic starvation.
            _sev = (shaft_candidate.get("shaft_binding") or {}).get(
                "evidence") or {}
            _spans = _sev.get("radial_spans_mm") or []
            _dia_vals = [float(d.get("value") or 0)
                         for d in dims
                         if d.get("kind") == "diameter"
                         and int(d.get("count") or 1) <= 1]
            _matches = sum(
                1 for v in _dia_vals
                if any(abs(v - sp) <= 1.6 for sp in _spans))
            if _q and _matches >= 2 and _q not in missing_info:
                missing_info.append(_q)

    # Phase 20: plate envelope/hole evidence.  Seeded width/height
    # are never buildable; generic seeded/thickness messages fold
    # into one precise plate question naming the unbound items.
    plate_evidence = None
    if suggested_params.get("part_type") == "plate_with_holes":
        try:
            from app.services.plate_evidence import (
                assess_plate_evidence, consolidate_plate_questions)
            plate_evidence = assess_plate_evidence(
                dims, suggested_params, missing_info)
            missing_info = consolidate_plate_questions(
                missing_info, plate_evidence)
        except Exception as exc:
            logger.warning("Plate evidence failed on %s: %s",
                           conversion_id, exc)
            plate_evidence = None

    # Phase 31: catalog-class builder from the bound variant row.
    # Only when the engineer selected a variant (symbol_values) and
    # the sheet is already blocked -- a cleanly modeled spec is
    # never downgraded, auto runs are untouched. Envelope/hole/bore
    # roles bind from the row + depiction span/quantity evidence;
    # remaining symbols stay one precise blocking question.
    catalog_binding = None
    if selected_variant and symbol_values and missing_info:
        try:
            from app.services.catalog_builder import (
                build_catalog_candidate)
            _cat_texts = [str(t.get("text", "") if isinstance(t, dict)
                              else t)
                          for t in geometry.get("texts", [])]
            if not _cat_texts and source_type == "pdf":
                from app.services.parametric_table import (
                    extract_text_elements as _ete31)
                _sel31 = int(((locals().get("extra_pdf_meta") or {})
                              .get("sheet_summary") or {}).get(
                                  "page_selected", page_index))
                _cat_texts = [e["text"] for e in
                              _ete31(str(drawing_path), _sel31)]
            # Phase 33: depiction evidence (companion circles,
            # leader tips/segments/labels) for boss/seat diameter
            # assignment.  Vector PDF: cached segmented sheet views
            # (exact bezier circles, pt).  Raster: detected circles
            # in preview px with view hints as view extents.
            _dep33 = None
            try:
                if source_type == "pdf":
                    from app.services.vector_pdf_reconstructor import (
                        _segment_pdf_sheet_cached as _seg33)
                    _sheet33 = _seg33(drawing_path,
                                      page_index=page_index)
                    _leaders33 = []
                    # Phase 38: leader labels in quantity/diameter/
                    # fit/prime/confusable forms resolve to the
                    # bound row symbol; the leader-target geometry
                    # (tip on circumference + segment chain to the
                    # label) still decides assignment, so a bare
                    # symbol word elsewhere on the sheet (table
                    # header) cannot bind a circle by name alone.
                    from app.services.symbol_span_binding import (
                        parse_symbol_label as _psl38)
                    for _w33 in _sheet33.get("words") or []:
                        _t33 = str(_w33[4]).strip()
                        _parsed38 = _psl38(_t33, symbol_values)
                        if _parsed38:
                            _sym33 = _parsed38["symbol"]
                            _leaders33.append({
                                "symbol": _sym33,
                                "quantity": _parsed38.get("quantity"),
                                "value_mm": float(
                                    symbol_values[_sym33]),
                                "bbox": [float(_w33[0]), float(_w33[1]),
                                         float(_w33[2]),
                                         float(_w33[3])],
                                "raw_text": _t33})
                    for _d33 in dims or []:
                        if _d33.get("kind") == "diameter" and \
                                _d33.get("bbox"):
                            _leaders33.append({
                                "value_mm": float(_d33["value"]),
                                "bbox": [float(c) for c in
                                         _d33["bbox"][:4]],
                                "raw_text": str(
                                    _d33.get("raw_text") or "")})
                    _dep33 = {
                        "views": [{
                            "view_type": _v33.get("view_type"),
                            "bbox": _v33.get("bbox"),
                            "w": _v33.get("w"), "h": _v33.get("h"),
                            "circles": _v33.get("circles") or [],
                        } for _v33 in _sheet33.get("views") or []],
                        "leaders": _leaders33,
                        "arrow_tips": [
                            (float(_a33["tip"][0]),
                             float(_a33["tip"][1]))
                            for _a33 in _sheet33.get("arrowheads") or []
                            if isinstance(_a33, dict)
                            and _a33.get("tip")],
                        "thin_segs": [tuple(float(c) for c in _s33[:4])
                                      for _s33 in
                                      _sheet33.get("thin_segs") or []],
                    }
                elif geometry.get("circles"):
                    _dep33 = {
                        "views": [{
                            "view_type": _h33.get("view_type"),
                            "bbox": [(_h33.get("bounds") or {}).get("x"),
                                     (_h33.get("bounds") or {}).get("y"),
                                     ((_h33.get("bounds") or {}).get("x", 0)
                                      + (_h33.get("bounds") or {}).get("w", 0)),
                                     ((_h33.get("bounds") or {}).get("y", 0)
                                      + (_h33.get("bounds") or {}).get("h", 0))],
                            "w": (_h33.get("bounds") or {}).get("w"),
                            "h": (_h33.get("bounds") or {}).get("h"),
                            "circles": [c for c in
                                        geometry.get("circles") or []
                                        if (_h33.get("bounds") or {}).get("x", 0)
                                        <= c.get("cx", -1)
                                        <= (_h33.get("bounds") or {}).get("x", 0)
                                        + (_h33.get("bounds") or {}).get("w", 0)
                                        and (_h33.get("bounds") or {}).get("y", 0)
                                        <= c.get("cy", -1)
                                        <= (_h33.get("bounds") or {}).get("y", 0)
                                        + (_h33.get("bounds") or {}).get("h", 0)],
                        } for _h33 in
                            geometry.get("detected_views_hint") or []],
                        "leaders": [], "arrow_tips": [],
                        "thin_segs": [],
                    }
            except Exception as _exc33:
                logger.warning("Depiction evidence failed on %s: %s",
                               conversion_id, _exc33)
                _dep33 = None
            _cat = build_catalog_candidate(
                symbol_values, dims=dims, texts=_cat_texts,
                variant=selected_variant, depiction=_dep33,
                confirmed_candidates=confirmed_candidates)
            if _cat is not None:
                catalog_binding = {k: _cat[k] for k in (
                    "class", "roles", "consumed_symbols",
                    "remaining_symbols", "hole_count", "taxonomy",
                    "depiction", "confirmable_candidates",
                    "confirmed_candidates_applied")}
                # Phase 34: engineer-confirmed candidate dimensions
                # enter dims as explicit confirmed callouts so the
                # FDG binds them feature-linked (boss/seat/hole
                # feature diameter) and verification consumes them;
                # an applied candidate whose value matches no
                # modeled feature stays unconsumed and blocks.
                for _ap34 in _cat.get(
                        "confirmed_candidates_applied") or []:
                    if _ap34.get("applied") and _ap34.get("value_mm"):
                        dims.append({
                            "id": f"eng_dep_{len(dims) + 1}",
                            "label": f"{_ap34['role']} (engineer "
                                     "confirmed depiction candidate)",
                            "kind": "diameter",
                            "value": float(_ap34["value_mm"]),
                            "unit": "mm",
                            "raw_text": (
                                f"Ø{_ap34['value_mm']:g} "
                                f"{_ap34['role']} "
                                f"[{_ap34['candidate_id']} "
                                "engineer_confirmed]"),
                            "source": "engineer_confirmed",
                            "confidence": 1.0,
                            "verified": True,
                            "notes": (
                                "Depiction candidate confirmed by "
                                f"engineer; measured "
                                f"Ø{_ap34.get('measured_mm')} mm, "
                                f"residual "
                                f"{_ap34.get('residual_mm')} mm, "
                                f"margin {_ap34.get('margin_mm')} mm"),
                        })
                suggested_params = dict(suggested_params)
                suggested_params.update(_cat["spec"])
                suggested_params.pop("_assumed_defaults_used", None)
                # Phase 35: pair catalog depictions to CHECK
                # projections (plan=top, duplicate plans dropped,
                # elevation strip=front) and remember the segmented
                # view count for the evidence guard.
                _cat_view_count = 0
                try:
                    _dep_views35 = ((_cat.get("depiction") or {})
                                    .get("views") or [])
                    if source_type == "pdf" and _dep33:
                        _sheet_views35 = _sheet33.get("views") or []
                        _zoom35 = (float(prep.get(
                            "preview_width_px") or 0) / float(
                            _sheet33.get("page_width_pt") or 1))
                    elif _dep33:
                        _sheet_views35 = _dep33.get("views") or []
                        _zoom35 = 1.0
                    else:
                        _sheet_views35, _zoom35 = [], 0.0
                    _cat_view_count = len(_sheet_views35)
                    _paired35, _pair_info35 = _catalog_view_pairing(
                        _sheet_views35, _dep_views35,
                        _cat.get("hole_count"), _zoom35, vb_map)
                    if _paired35:
                        vb_map = _paired35
                        views_present = [vt for vt in
                                         ("front", "side", "top",
                                          "section")
                                         if vt in vb_map]
                        detected_views = [{
                            "view_type": vt,
                            "detection_source":
                                "catalog_depiction_pairing",
                            "bounds": b, "confidence": 0.90}
                            for vt, b in vb_map.items()]
                        if isinstance(extra_pdf_meta, dict):
                            extra_pdf_meta[
                                "catalog_view_pairing"] = _pair_info35
                except Exception as _exc35:
                    logger.warning(
                        "Catalog view pairing failed on %s: %s",
                        conversion_id, _exc35)
                _fold31 = (
                    "bound dimension(s) not modeled (no solid built)",
                    "Plate evidence incomplete",
                    "Classification evidence is too weak",
                    "Detected 0 hole",
                    "Generic plate:",
                    "No feature builder matched",
                    "Companion elevation minor extent",
                    "Primary 'width' dimension",
                    "Primary 'height' dimension",
                    "Part thickness / height not explicitly tagged",
                    "Primary length or outer diameter",
                    "hole center positions are not calibrated",
                    "Hole center positions are not calibrated",
                    # Phase 35: catalog envelope/hole centers bind
                    # from the selected row + depiction pairing
                    # above, not from plate-rectangle measurement;
                    # CHECK A/B/C still verify the projections.
                    "Scale calibration residual",
                    "differ by",
                    "Front-view measured height",
                )
                missing_info = [
                    m for m in missing_info
                    if not any(m.startswith(f) or f in m
                               for f in _fold31)]
                if _cat["question"] and \
                        _cat["question"] not in missing_info:
                    missing_info.append(_cat["question"])
                # Bound-symbol depiction labels are not unclassified:
                # consumed symbols are modeled, remaining symbols are
                # named in the catalog question above.
                _epm31 = locals().get("extra_pdf_meta")
                if isinstance(_epm31, dict) and \
                        _epm31.get("unclassified_callouts"):
                    # Phase 38: label clusters whose every token
                    # resolves to a bound symbol (``J L``, ``2xN``,
                    # ``Ød1``, confusable forms) are accounted by
                    # the catalog question, not unclassified.
                    from app.services.symbol_span_binding import (
                        accounted_label_symbols as _als38)
                    _kept31 = [
                        u for u in _epm31["unclassified_callouts"]
                        if str(u.get("text") or "").strip()
                        not in symbol_values
                        and not _als38(
                            str(u.get("text") or "").strip(),
                            symbol_values)]
                    if len(_kept31) != len(
                            _epm31["unclassified_callouts"]):
                        _epm31["unclassified_callouts"] = _kept31
                        missing_info = [
                            m for m in missing_info
                            if "unclassified annotation(s) require"
                            not in m]
                        if _kept31:
                            _sample31 = ", ".join(
                                f"'{u.get('text')}'"
                                for u in _kept31[:5])
                            missing_info.append(
                                f"{len(_kept31)} unclassified "
                                "annotation(s) require engineer "
                                f"review: {_sample31}.")
                # Feature-linked FDG for the catalog solid.
                _seed31 = [{
                    "id": "outer_envelope",
                    "explicit_or_inferred": "explicit",
                    "feature_type": "outer_envelope",
                    "position_mm": [0.0, 0.0, 0.0],
                    "orientation": [0.0, 0.0, 1.0],
                    "source_view": "front",
                    "params": {
                        "length_mm": float(_cat["spec"]["length"]),
                        "width_mm": float(_cat["spec"]["width"]),
                        "height_mm": float(_cat["spec"]["height"]),
                    }}]
                for _i31, _h31 in enumerate(_cat["spec"].get("holes")
                                            or []):
                    _seed31.append({
                        "id": f"hole_{_i31 + 1}",
                        "explicit_or_inferred": "explicit",
                        "feature_type": "through_hole",
                        "position_mm": [float(_h31["x"]),
                                        float(_h31["y"]), 0.0],
                        "orientation": [0.0, 0.0, 1.0],
                        "source_view": "top",
                        "position_source": "engineer-confirmed",
                        "params": {
                            "diameter_mm": float(_h31["diameter"]),
                            "depth_mm": None}})
                # Phase 32: FDG features for modeled boss ops and
                # accounted assembly/datum symbols, so explicit
                # dimensions link to a named feature (assembly
                # features are linked, not silently dropped, and
                # are not housing solid geometry).
                for _op32 in _cat["spec"].get("operations") or []:
                    _ent32 = (_op32.get("entities") or [{}])[0]
                    _seed31.append({
                        "explicit_or_inferred": "explicit",
                        "id": str(_op32.get("id") or "catalog_boss"),
                        "feature_type": ("seat_recess" if
                                         _op32.get("op_type")
                                         == "extrude_cut" else "boss"),
                        "position_mm": [0.0, 0.0, 0.0],
                        "orientation": [0.0, 0.0, 1.0],
                        "source_view": "front",
                        "position_source": "engineer-confirmed",
                        "params": {
                            "diameter_mm": float(
                                _ent32.get("r") or 0.0) * 2.0,
                            "height_mm": float(
                                (_op32.get("params") or {}).get(
                                    "depth") or 0.0)}})
                for _sym32, _tax32 in sorted(
                        (_cat.get("taxonomy") or {}).items()):
                    if _tax32.get("disposition") == "blocking":
                        continue
                    _seed31.append({
                        "explicit_or_inferred": "explicit",
                        "id": f"catalog_{_sym32}",
                        "feature_type": _tax32["category"],
                        "position_mm": [0.0, 0.0, 0.0],
                        "orientation": [0.0, 0.0, 1.0],
                        "source_view": "front",
                        "position_source": "engineer-confirmed",
                        "params": {"value_mm": float(
                            (_cat["roles"].get(
                                _tax32["category"]) or {}).get(
                                "value_mm") or 0.0)}})
                fdg = build_feature_dim_graph(
                    _seed31, dims, default_unit=units,
                    views_present=views_present, ambiguities=[])
                # Phase 34: an applied engineer-confirmed candidate
                # modeled its feature at exactly the confirmed
                # value, so the confirmed dimension binds to that
                # feature by construction (provenance, not scored
                # inference; MATCH_SCORE_THRESHOLD unchanged for
                # every inferred link).
                _feat34 = {"boss_diameter": "catalog_boss",
                           "seat_diameter": "catalog_seat",
                           "hole_pattern": "catalog_hole_1"}
                for _ap34 in _cat.get(
                        "confirmed_candidates_applied") or []:
                    if not _ap34.get("applied"):
                        continue
                    _fid34 = _feat34.get(_ap34.get("role"))
                    _dim34 = next(
                        (d for d in dims
                         if d.get("source") == "engineer_confirmed"
                         and _ap34["candidate_id"]
                         in str(d.get("raw_text") or "")), None)
                    _node34 = next(
                        (f for f in fdg.get("features") or []
                         if f.get("id") == _fid34), None)
                    if not _dim34 or not _node34:
                        continue
                    if not any(a.get("dim_id") == _dim34["id"]
                               for a in _node34.get(
                                   "associated_dimensions") or []):
                        _node34.setdefault(
                            "associated_dimensions", []).append({
                                "dim_id": _dim34["id"],
                                "role": _ap34["role"],
                                "value_mm": float(
                                    _ap34["value_mm"]),
                                "raw_text": _dim34["raw_text"],
                                "source": "engineer_confirmed",
                                "explicit": True,
                                "confidence": 1.0,
                                "note": "Engineer-confirmed "
                                        "depiction candidate; "
                                        "feature modeled at this "
                                        "value."})
                    _node34["explicit_or_inferred"] = "explicit"
                    fdg["unassigned_dimensions"] = [
                        u for u in fdg.get(
                            "unassigned_dimensions") or []
                        if u.get("dim_id") != _dim34["id"]]
                conf_score = max(conf_score, 0.55)
            else:
                # Variant bound but no envelope role binds (e.g.
                # round flange whose OD/bolt-circle are non-symbol
                # table columns): one precise question naming the
                # bound symbols and the missing envelope, instead
                # of generic plate questions. Placeholder stands.
                _bound31 = ", ".join(
                    f"{k}={float(v):g}" for k, v in
                    sorted(symbol_values.items()))
                _q31 = (
                    f"Catalog variant {selected_variant} bound "
                    f"({_bound31} mm) but no envelope role binds "
                    "from the row — overall length/width/height "
                    "(or outside diameter + bolt-circle/hole "
                    "pattern) are not row symbols or do not satisfy "
                    "the class value relations. Confirm the "
                    "envelope and hole pattern before VERIFIED; "
                    "the preview remains an UNVERIFIED PLACEHOLDER.")
                missing_info = [
                    m for m in missing_info
                    if not m.startswith("Plate evidence incomplete")
                    and not m.startswith("No feature builder matched")
                    and not m.startswith(
                        "Companion elevation minor extent")]
                if _q31 not in missing_info:
                    missing_info.append(_q31)
        except Exception as exc:
            logger.warning("Catalog builder failed on %s: %s",
                           conversion_id, exc)
            catalog_binding = None

    # Phase 16: classification-evidence guard.  Weak evidence (diameter
    # callouts unmodeled, envelope inconsistent with the largest
    # explicit dimension, dense sheet collapsed to one view, many
    # circles none modeled) must surface as one precise question and
    # an explicit placeholder label — never a confident seeded spec.
    # Phase 26: confirmed-variant square-flange binding. When the
    # engineer selected a parametric variant row and the sheet
    # carries a quantity hole callout (4x<symbol>), bind envelope /
    # hole-pattern spacing / hole diameter / flange thickness from
    # the row: envelope is the row maximum, spacing the next
    # largest (pattern inside envelope), hole diameter the symbol
    # named by the quantity callout, thickness symbol A1 when
    # present. Remaining row symbols (bearing seat / hub height)
    # stay as one precise blocking question; nothing is guessed
    # beyond those evidenced roles, and auto (unselected) runs are
    # untouched.
    _epm26b = locals().get("extra_pdf_meta")
    _param26b = _epm26b.get("parametric") \
        if isinstance(_epm26b, dict) else None
    if _param26b and selected_variant and not catalog_binding:
        _row26 = next((v for v in _param26b.get("variants", [])
                       if str(v.get("id")) == str(selected_variant)),
                      None)
        _vals26 = {str(k): float(v) for k, v in
                   ((_row26 or {}).get("values") or {}).items()
                   if isinstance(v, (int, float)) and float(v) > 0}
        _texts26 = " ".join(
            str(t.get("text", "") if isinstance(t, dict) else t)
            for t in geometry.get("texts", []))
        _qm26 = re.search(r"\b(4)\s*[x×]\s*([A-Za-z][A-Za-z0-9]*)",
                          _texts26)
        if _row26 and len(_vals26) >= 5 and _qm26 \
                and _qm26.group(2) in _vals26:
            _sorted26 = sorted(_vals26.items(),
                               key=lambda kv: -kv[1])
            _env_sym, _env_v = _sorted26[0]
            _sp_sym, _sp_v = _sorted26[1]
            _hole_sym = _qm26.group(2)
            _hole_v = _vals26[_hole_sym]
            _th_sym = "A1" if "A1" in _vals26 else None
            _th_v = _vals26.get(_th_sym) if _th_sym else None
            if _sp_v < _env_v and _hole_v < _sp_v / 3.0 \
                    and _th_v and 0 < _th_v < _env_v / 3.0:
                suggested_params = dict(suggested_params)
                suggested_params.update({
                    "part_type": "plate_with_holes",
                    "part_name": (
                        f"Square flange variant {selected_variant} "
                        f"({_env_v:g}x{_env_v:g}x{_th_v:g} mm, "
                        f"4x dia{_hole_v:g} on {_sp_v:g} spacing)"),
                    "length": _env_v, "width": _env_v,
                    "height": _th_v,
                    "hole_pattern_type": "none",
                    "hole_pattern_count": 0,
                    "holes": [
                        {"x": sx * _sp_v / 2.0,
                         "y": sy * _sp_v / 2.0,
                         "diameter": _hole_v, "depth": None}
                        for sx in (-1, 1) for sy in (-1, 1)],
                    "classification_note": (
                        "Variant-row flange binding: envelope "
                        f"{_env_sym}={_env_v:g}, spacing "
                        f"{_sp_sym}={_sp_v:g}, holes "
                        f"4x{_hole_sym}=dia{_hole_v:g}, thickness "
                        f"{_th_sym}={_th_v:g} mm from selected row "
                        f"{selected_variant}; remaining symbols "
                        "unmodeled (see question)."),
                })
                _bound_syms = {_env_sym, _sp_sym, _hole_sym, _th_sym}
                _rest26 = [f"{k}={_vals26[k]:g}" for k in _vals26
                           if k not in _bound_syms]
                missing_info = [
                    m for m in missing_info
                    if not m.startswith("Plate evidence incomplete")
                    and "Scale calibration residual" not in m
                    and "differ by" not in m
                    and "Detected 0 hole" not in m
                    and "Classification evidence is too weak" not in m]
                missing_info.append(
                    f"Variant {selected_variant} flange bound "
                    f"({_env_sym} envelope, {_sp_sym} hole spacing, "
                    f"4x{_hole_sym} holes, {_th_sym} thickness); "
                    "remaining row symbol(s) "
                    + (", ".join(_rest26) if _rest26 else "none")
                    + " (bearing seat / hub height / set-screw "
                    "geometry) are not modeled — the bearing seat "
                    "diameter itself is not a row symbol, so "
                    "confirm seat Ø, hub outside diameter/height "
                    "and set-screw position before VERIFIED; "
                    "remaining symbols bind only on unique "
                    "depiction diameter/axial matches, never by "
                    "symbol name alone.")
    from app.services.evidence_guard import assess_classification_evidence
    _extra = locals().get("extra_pdf_meta") or {}
    evidence_guard = assess_classification_evidence(
        {
            "counts": geometry.get("counts", {}),
            "circle_count": len(geometry.get("circles", [])),
            # Phase 35: a catalog sheet's segmented depiction views
            # are real views; the stale single-view count made the
            # guard claim views had collapsed on a 6-view sheet.
            "view_count": max(len(views_present),
                              int(locals().get(
                                  "_cat_view_count") or 0)),
            "multiview": {"view_count": max(
                len(views_present),
                int(locals().get("_cat_view_count") or 0))},
            "multipart": _extra.get("multipart"),
            "is_assembly": _extra.get("is_assembly"),
            "sheet_summary": _extra.get("sheet_summary"),
            "raw_texts": [t.get("text", "") if isinstance(t, dict)
                          else str(t)
                          for t in geometry.get("texts", [])],
        },
        dims,
        suggested_params,
    )
    if evidence_guard["weak"]:
        if evidence_guard["question"] not in missing_info:
            missing_info.append(evidence_guard["question"])
        _note = str(suggested_params.get("classification_note") or "")
        if not evidence_guard["metrics"]["modeled_circular_features"]:
            # A stale "preserved explicit hole pattern" claim must not
            # survive when the pattern was later cleared unmodeled.
            import re as _re
            _note = _re.sub(
                r"preserved explicit [^.]*hole pattern\.",
                "no hole pattern could be modeled from the evidence.",
                _note)
        suggested_params["classification_note"] = (
            "UNVERIFIED PLACEHOLDER classification — evidence too "
            "weak for the seeded spec (see clarification question). "
            + _note).strip()
        conf_score = min(conf_score, 0.35)
        # Phase 25: hub/bushing routing without a section view. A
        # plate placeholder on a sheet whose text names a bushing/
        # hub with bore + keyway/taper is the wrong question: ask
        # for the hub parameters instead of plate width/thickness.
        _raw_join = " ".join(
            str(t.get("text", "") if isinstance(t, dict) else t)
            for t in geometry.get("texts", [])).lower()
        if suggested_params.get("part_type") == "plate_with_holes" \
                and re.search(r"\b(bushing|hub|collar|coupling)\b",
                              _raw_join) \
                and re.search(r"\b(bore|keyway|taper)\b", _raw_join):
            missing_info = [
                m for m in missing_info
                if not m.startswith("Plate evidence incomplete")]
            # Phase 27: name every undetermined bushing parameter
            # precisely (split slot, screw holes, keyway angle,
            # taper direction/large end) instead of a generic hub
            # question; values already on the sheet are not asked
            # for again.
            _missing27 = ["bore diameter", "outside (large-end) "
                          "diameter", "hub length"]
            if "keyway" in _raw_join:
                _missing27 += ["keyway width/depth and angular "
                               "position"]
            if "taper" in _raw_join:
                _missing27 += ["taper rate and direction (which "
                               "end is the large end)"]
            if re.search(r"\b(split|slit)\b", _raw_join) \
                    or "taper" in _raw_join:
                _missing27 += ["split slot width and angular "
                               "position"]
            if re.search(r"\b(cap screw|screw|bolt)\b", _raw_join):
                _missing27 += ["screw-hole diameter (clearance vs "
                               "threaded), count and positions"]
            _hub_q = (
                "Hub/bushing sheet routed to a plate placeholder: "
                "the drawing names a hub/bushing with bore"
                + (", keyway" if "keyway" in _raw_join else "")
                + (", taper" if "taper" in _raw_join else "")
                + " but no section view was segmented to bind "
                + ", ".join(_missing27)
                + " to modeled features. Confirm those parameters "
                  "(or upload a section view) before VERIFIED; "
                  "plate width/thickness is not the missing "
                  "geometry, and no split/screw/keyway position "
                  "has been guessed.")
            if _hub_q not in missing_info:
                missing_info.append(_hub_q)

    analysis_payload: Dict[str, Any] = {
        "source_type": source_type,
        "rotate_deg": rotate_deg,
        "layers": geometry.get("layers", []),
        "bbox": geometry.get("bbox"),
        "counts": geometry.get("counts", {}),
        "circle_count": len(geometry.get("circles", [])),
        "circles_preview": geometry.get("circles", [])[:24],
        "text_count": len(geometry.get("texts", [])),
        "raw_texts": [t.get("text", "") for t in geometry.get("texts", [])[:120]],
        "view_count": len(views_present),
        "missing_info": missing_info,
        "warnings": warnings_out,
        "inconsistencies": inconsistencies_out,
        "confidence_score": conf_score,
        "fallback_flags": fallback_flags,
        "suspect_dimensions": suspect_dimensions,
        "multiview": {
            "projection": projection,
            "projection_label": projection_label,
            "detected_views": detected_views,
            "view_count": len(views_present),
            "warnings": warnings_out,
            "inconsistencies": inconsistencies_out,
            "missing_info": missing_info,
        },
        "feature_dim_graph": fdg,
        "evidence_guard": evidence_guard,
        "revolved_ring_candidate": ring_candidate,
        "turned_shaft_candidate": shaft_candidate,
        "plate_evidence": plate_evidence,
        "catalog_binding": catalog_binding,
        # Persist the analysis view-bounds map so the HTTP
        # reconstruct path verifies against the same crops the
        # blind path uses, instead of rebuilding (and losing
        # corrections) from raw detected_views.
        "view_bounds_map": vb_map,
        "vector_geometry_counts": _vector_geometry_counts,
    }
    if drawing_ir:
        analysis_payload["drawing_ir"] = drawing_ir
    if locals().get("extra_pdf_meta"):
        analysis_payload.update(extra_pdf_meta)
    if prop_res is not None:
        analysis_payload["unrecognised_annotations"] = unrec_list
        analysis_payload["propagation_result"] = {
            "groups": prop_res["groups"],
            "propagated_count": prop_res["propagated_count"],
            "conflicts": prop_res["conflicts"],
            "missing_dimensions": prop_res["missing_dimensions"],
            "needs_confirmation": prop_res["needs_confirmation"],
        }
    if overlay_payload is not None:
        analysis_payload["dimension_overlay"] = overlay_payload

    return {
        "prep": prep,
        "preview_path": preview_path,
        "source_type": source_type,
        "geometry": geometry,
        "dims": dims,
        "suggested_params": suggested_params,
        "fdg": fdg,
        "drawing_ir": drawing_ir,
        "views_present": views_present,
        "view_bounds_map": vb_map,
        "missing_info": missing_info,
        "confidence_score": conf_score,
        "fallback_flags": fallback_flags,
        "analysis_payload": analysis_payload,
    }


def reconstruct_blind_from_drawing(
    drawing_path: Path,
    units: str = "mm",
    projection: str = "third_angle",
    out_verification_path: Optional[Path] = None,
    max_iterations: int = 5,
) -> Dict[str, Any]:
    """TRUE blind end-to-end reconstruction: ONLY the drawing file enters this function!

    Calls the exact same `analyze_drawing_blind()` + `reconstruct_and_revalidate_multiview()`
    used by production uploads (byte-for-byte unified pipeline).
    """
    from app.config import PREVIEW_DIR
    from app.services.validation_engine import reconstruct_and_revalidate_multiview

    cid = f"blind_{drawing_path.stem}"
    ana = analyze_drawing_blind(
        drawing_path=drawing_path,
        file_extension=drawing_path.suffix.lower(),
        conversion_id=cid,
        units=units,
        projection=projection,
        page_index=0,
        fast_ocr=False,
    )
    spec = ParametricModelSpec(**ana["suggested_params"])
    preview_path: Path = ana["preview_path"]
    verif_png = out_verification_path or (PREVIEW_DIR / f"{cid}_verify.png")
    part, cad_result, report, updated_spec, history = reconstruct_and_revalidate_multiview(
        spec_dict=spec.model_dump(),
        filename=drawing_path.name,
        analysis=ana["analysis_payload"],
        dimensions=ana["dims"],
        original_image_path=preview_path if preview_path.is_file() else None,
        view_bounds_map=ana["view_bounds_map"],
        out_verification_path=verif_png,
        max_iterations=max_iterations,
    )
    return {
        "filename": drawing_path.name,
        "source_type": ana["source_type"],
        "views_present": ana["views_present"],
        "part": part,
        "cad_result": cad_result,
        "spec": updated_spec,
        "feature_dim_graph": ana["fdg"],
        "drawing_ir": ana["drawing_ir"],
        "report": report,
        "iteration_history": history,
        "verification_status": report.get("verification_status", "PARTIALLY VERIFIED"),
        "missing_info": ana["missing_info"],
        "fallback_flags": ana["fallback_flags"],
    }
