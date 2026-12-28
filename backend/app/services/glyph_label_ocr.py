"""Phase 11: OCR of glyph/image dimension labels bound to arrowhead spans.

Catalog sheets (e.g. Elesa handwheels) draw dimension labels as glyph
outlines / images: there is no extractable text near the dimension line,
so the vector parser sees arrowheads but no label.  This module renders
the label band around a caller-supplied span (arrowhead pair or
dimension-line bbox) at high DPI, OCRs it with the offline RapidOCR
engine already used by ``ocr_engine`` (Tesseract binary is not assumed),
and binds the reading to that span -- or refuses.

Never-guess contract (Dimen3D "never silently wrong"):
  - a label is ``bound`` only if it parses as a numeric/symbol dimension
    label, OCR confidence >= ``min_confidence``, and it beats every other
    distinct parseable candidate by ``min_margin`` in combined
    confidence+proximity score;
  - anything else (no candidate, low confidence, ambiguity, unparseable
    text, no OCR engine) yields a clarification payload naming the span
    and region, with the raw candidates attached for the engineer.
    ``value``/``symbol`` stay ``None`` in that case.

Generic only: no vendor, filename, or symbol-table knowledge.  A symbol
label such as ``d1``/``h2``/``D`` is reported as a symbol (to be bound to
a parametric table by the coordinator), never converted to a number.
``R1``-style labels are symbols with a noted radius alternative, since
both readings are plausible on a glyph sheet.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

DEFAULT_DPI = 400
DEFAULT_MIN_CONFIDENCE = 0.80
DEFAULT_MIN_MARGIN = 0.07
PERP_HALF_BAND_PT = 17.0      # label sits on / just beside the dim line
MAX_ALONG_HALF_PT = 45.0      # long spans: label is near the midpoint
SHORT_SPAN_PAD_PT = 12.0      # short spans: label may sit past an arrow
MAX_PERP_CENTER_PT = 19.0     # candidate centre farther than this = neighbour

Pt = Tuple[float, float]

# ---------------------------------------------------------------------------
# Label parsing
# ---------------------------------------------------------------------------

_SYMBOL_RE = re.compile(r"^[A-Za-z]{1,3}\d{0,2}$")
_FIT_SYMBOL_RE = re.compile(r"^([A-Za-z]{1,2})([Hh]\d)$")          # dH7
_NUM_RE = re.compile(r"^(\d+(?:[.,]\d+)?|\.\d+)(?:±(\d+(?:[.,]\d+)?))?$")
_DIA_RE = re.compile(r"^(?:(\d+)\s*[x×X-]\s*)?[Ø∅øΦφ⌀]\s*(\d+(?:[.,]\d+)?)$")
_RADIUS_RE = re.compile(r"^[Rr](\d+(?:[.,]\d+)?)$")
_THREAD_RE = re.compile(r"^M(\d+(?:[.,]\d+)?)(?:[x×X](\d+(?:[.,]\d+)?))?$")
_ANGLE_RE = re.compile(r"^(\d+(?:[.,]\d+)?)°$")
_COUNT_RE = re.compile(r"^(\d+)\s*[x×X]\s*(\d+(?:[.,]\d+)?)$")
# OCR look-alikes that must not be silently resolved: I1 / 11 could be l1.
_AMBIGUOUS_RE = re.compile(r"^[I1]\d$|^[O0]$")  # I1/11 may be l1


def _f(s: str) -> float:
    return float(s.replace(",", "."))


def parse_glyph_label(text: str) -> Optional[Dict[str, Any]]:
    """Parse one OCR token as a dimension label, or return None.

    Returns {kind, symbol, value, unit, count, tolerance, ambiguous,
    alt_interpretation}.  ``value`` is set only for genuinely numeric
    labels; symbol labels carry ``symbol`` and ``value=None``.
    """
    raw = (text or "").strip()
    t = re.sub(r"\s+", "", raw).strip("()[]")
    if not t or len(t) > 14 or re.search(r"[^\x00-\x7FØ∅øΦφ⌀°±×]", t):
        return None
    base: Dict[str, Any] = {"kind": None, "symbol": None, "value": None,
                            "unit": None, "count": None, "tolerance": None,
                            "ambiguous": bool(_AMBIGUOUS_RE.match(t)),
                            "alt_interpretation": None, "raw_text": raw}
    m = _DIA_RE.match(t)
    if m:
        return {**base, "kind": "diameter", "value": _f(m.group(2)),
                "unit": "mm", "count": int(m.group(1)) if m.group(1) else None}
    m = _THREAD_RE.match(t)
    if m and "." not in m.group(1) or (m and m.group(2)):
        return {**base, "kind": "thread", "value": _f(m.group(1)), "unit": "mm",
                "alt_interpretation": f"symbol {t}"}
    m = _ANGLE_RE.match(t)
    if m:
        return {**base, "kind": "angle", "value": _f(m.group(1)), "unit": "deg"}
    m = _COUNT_RE.match(t)
    if m:
        return {**base, "kind": "count", "count": int(m.group(1)),
                "value": _f(m.group(2)), "unit": "mm"}
    m = _NUM_RE.match(t)
    if m:
        return {**base, "kind": "linear", "value": _f(m.group(1)), "unit": "mm",
                "tolerance": _f(m.group(2)) if m.group(2) else None}
    m = _FIT_SYMBOL_RE.match(t)
    if m:
        return {**base, "kind": "symbol", "symbol": t}
    if _SYMBOL_RE.match(t):
        out = {**base, "kind": "symbol", "symbol": t}
        rm = _RADIUS_RE.match(t)
        if rm:  # R1: parametric symbol or radius 1 -- do not pick silently
            out["alt_interpretation"] = f"radius {_f(rm.group(1)):g} mm"
        return out
    return None


# ---------------------------------------------------------------------------
# Span geometry
# ---------------------------------------------------------------------------

def _span_endpoints(span: Dict[str, Any]) -> Tuple[Pt, Pt]:
    if span.get("tip1") is not None and span.get("tip2") is not None:
        a, b = span["tip1"], span["tip2"]
    elif span.get("p1") is not None and span.get("p2") is not None:
        a, b = span["p1"], span["p2"]
    elif span.get("bbox") is not None:
        x0, y0, x1, y1 = (float(v) for v in span["bbox"])
        # Longer bbox side is the dimension-line direction.
        if (x1 - x0) >= (y1 - y0):
            a, b = (x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2)
        else:
            a, b = ((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1)
    else:
        raise ValueError("span needs tip1/tip2, p1/p2, or bbox")
    return (float(a[0]), float(a[1])), (float(b[0]), float(b[1]))


def label_region_for_span(span: Dict[str, Any],
                          perp_half_band_pt: float = PERP_HALF_BAND_PT,
                          ) -> Dict[str, Any]:
    """Label search band around a span, in page points.

    Along-axis: the span itself, capped to midpoint ±45 pt on long spans
    (labels sit near the middle) and padded ±12 pt on short spans (label
    may sit past an arrowhead).  Perpendicular: ±17 pt (label on the line
    or just above/beside it, either side).
    """
    (ax, ay), (bx, by) = _span_endpoints(span)
    dx, dy = bx - ax, by - ay
    span_pt = math.hypot(dx, dy)
    if span_pt < 1e-6:
        raise ValueError("degenerate span (zero length)")
    ux, uy = dx / span_pt, dy / span_pt
    mx, my = (ax + bx) / 2, (ay + by) / 2
    half_along = min(span_pt / 2 + (SHORT_SPAN_PAD_PT if span_pt < 30 else 4.0),
                     MAX_ALONG_HALF_PT)
    corners = []
    for sa in (-half_along, half_along):
        for sp in (-perp_half_band_pt, perp_half_band_pt):
            corners.append((mx + ux * sa - uy * sp, my + uy * sa + ux * sp))
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    axis = "H" if abs(uy) < 0.35 else ("V" if abs(ux) < 0.35 else "D")
    return {"bbox_pt": [round(min(xs), 2), round(min(ys), 2),
                        round(max(xs), 2), round(max(ys), 2)],
            "axis": axis, "angle_deg": round(math.degrees(math.atan2(dy, dx)), 2),
            "midpoint_pt": [round(mx, 2), round(my, 2)],
            "measured_span_pt": round(span_pt, 3),
            "tip1": [ax, ay], "tip2": [bx, by]}


def pair_arrowhead_spans(arrowheads: Sequence[Dict[str, Any]],
                         min_span_pt: float = 5.0,
                         max_perp_pt: float = 2.5,
                         max_span_pt: float = 120.0) -> List[Dict[str, Any]]:
    """Pair opposing collinear arrowheads into dimension spans.

    Greedy shortest-first; each arrowhead used once.  Single/leader
    arrowheads are left unpaired (caller may pass them as explicit spans).
    ``max_span_pt`` guards against pairing arrowheads from neighbouring
    views on multi-view catalog sheets; raise it for large-format sheets.
    """
    cands = []
    for i in range(len(arrowheads)):
        for j in range(i + 1, len(arrowheads)):
            a, b = arrowheads[i], arrowheads[j]
            da, db = a.get("dir") or (0, 0), b.get("dir") or (0, 0)
            if da[0] * db[0] + da[1] * db[1] > -0.85:
                continue  # not opposing
            tx, ty = b["tip"][0] - a["tip"][0], b["tip"][1] - a["tip"][1]
            span = math.hypot(tx, ty)
            if span < min_span_pt or span > max_span_pt:
                continue
            ux, uy = tx / span, ty / span
            if abs(ux * da[0] + uy * da[1]) < 0.9:
                continue  # arrow direction not along the joining line
            perp = abs(-uy * tx + ux * ty)  # 0 by construction; kept explicit
            # Collinearity: both tips on the line through a along da.
            perp_b = abs(-da[1] * tx + da[0] * ty)
            if perp_b > max_perp_pt:
                continue
            cands.append((span, i, j))
    cands.sort()
    used: set = set()
    spans = []
    for span, i, j in cands:
        if i in used or j in used:
            continue
        used.update((i, j))
        spans.append({"id": f"span_{len(spans) + 1}",
                      "tip1": list(arrowheads[i]["tip"]),
                      "tip2": list(arrowheads[j]["tip"]),
                      "measured_span_pt": round(span, 3)})
    return spans


# ---------------------------------------------------------------------------
# OCR plumbing
# ---------------------------------------------------------------------------

def _get_engine():
    """Reuse ocr_engine's cached RapidOCR; None if unavailable."""
    try:
        from app.services.ocr_engine import _get_rapid_ocr
        return _get_rapid_ocr()
    except Exception as exc:  # pragma: no cover - import environment
        logger.warning("glyph OCR engine unavailable: %s", exc)
        return None


def _render_region(page: Any, bbox_pt: Sequence[float], dpi: int):
    """Render page clip to a BGR numpy image (white background)."""
    import fitz
    import numpy as np
    import cv2

    clip = fitz.Rect(*bbox_pt) & page.rect
    pix = page.get_pixmap(dpi=dpi, clip=clip)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif pix.n == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img, [clip.x0, clip.y0, clip.x1, clip.y1]


def _strip_lines(img):
    """Erase long H/V rules (dimension/extension lines) from a crop.

    Kernel is half the crop size, so glyph strokes (much shorter) survive
    while rules crossing the whole band are removed.  This rescues labels
    struck through by their own dimension line (e.g. 'L' 0.54 -> 0.99).
    """
    import cv2
    import numpy as np

    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(g, 180, 255, cv2.THRESH_BINARY_INV)
    out = bw.copy()
    h, w = img.shape[:2]
    for ksize in ((max(30, w // 2), 1), (1, max(30, h // 2))):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, ksize)
        lines = cv2.dilate(cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel),
                           np.ones((3, 3), np.uint8))
        out = cv2.subtract(out, lines)
    return cv2.cvtColor(255 - out, cv2.COLOR_GRAY2BGR)


_PAD = 30


def _variants(img, axis: str, angle_deg: float):
    """Yield (name, image, inverse_point_fn) OCR variants for a crop.

    inverse_point_fn maps a point in variant pixels back to crop pixels.
    Rotations: H labels upright; V labels read bottom-to-top first
    (rotate CW to read), then top-to-bottom; diagonal labels rotated to
    horizontal both ways.
    """
    import cv2

    def pad(im):
        return cv2.copyMakeBorder(im, _PAD, _PAD, _PAD, _PAD,
                                  cv2.BORDER_CONSTANT, value=(255, 255, 255))

    def make(name, base, rot):
        im = pad(base)
        h, w = im.shape[:2]  # padded size, pre-rotation
        if rot == 0:
            return name, im, lambda x, y: (x - _PAD, y - _PAD)
        if rot == 90:  # CW: (x,y) -> (h-1-y, x)
            return name, cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE), \
                lambda x, y, h=h: (y - _PAD, (h - 1 - x) - _PAD)
        if rot == -90:  # CCW: (x,y) -> (y, w-1-x)
            return name, cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE), \
                lambda x, y, w=w: ((w - 1 - y) - _PAD, x - _PAD)
        # Diagonal: rotate about centre by -angle (and +180 variant).
        import numpy as np
        centre = (w / 2.0, h / 2.0)
        M = cv2.getRotationMatrix2D(centre, rot, 1.0)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
        M[0, 2] += nw / 2.0 - centre[0]
        M[1, 2] += nh / 2.0 - centre[1]
        Minv = cv2.invertAffineTransform(M)
        return name, cv2.warpAffine(im, M, (nw, nh),
                                    borderValue=(255, 255, 255)), \
            lambda x, y, Minv=Minv: (Minv[0, 0] * x + Minv[0, 1] * y + Minv[0, 2] - _PAD,
                                     Minv[1, 0] * x + Minv[1, 1] * y + Minv[1, 2] - _PAD)

    if axis == "H":
        rots = [0]
    elif axis == "V":
        rots = [90, -90]
    else:
        rots = [angle_deg, angle_deg - 180.0]
    stripped = None
    for rot in rots:
        yield make(f"raw_{rot:g}", img, rot)
        if stripped is None:
            stripped = _strip_lines(img)
        yield make(f"strip_{rot:g}", stripped, rot)


def _run_engine(engine: Callable, img) -> List[Tuple[Any, str, float]]:
    """Normalise RapidOCR-style output to [(box, text, confidence)]."""
    try:
        res = engine(img, use_cls=False)
    except TypeError:
        res = engine(img)
    if isinstance(res, tuple):  # RapidOCR returns (result, elapse)
        res = res[0]
    out = []
    for item in res or []:
        try:
            out.append((item[0], str(item[1]).strip(), float(item[2])))
        except (TypeError, IndexError, ValueError):
            continue
    return out


def _candidates_for_region(page, region, dpi, engine):
    """OCR one label band; return aggregated, proximity-scored candidates."""
    (ax, ay), (bx, by) = region["tip1"], region["tip2"]
    span = region["measured_span_pt"]
    ux, uy = (bx - ax) / span, (by - ay) / span
    mx, my = region["midpoint_pt"]
    along_limit = min(span / 2 + 6.0, 40.0)
    by_text: Dict[str, Dict[str, Any]] = {}

    # Long spans: OCR a tight centre sub-crop first (labels sit near the
    # midpoint; a tight crop reads far better than the whole band), then
    # the full band only if the sub-crop did not settle it.
    sources = []
    if span > 50:
        corners = [(mx + ux * sa - uy * sp, my + uy * sa + ux * sp)
                   for sa in (-22.0, 22.0) for sp in (-PERP_HALF_BAND_PT,
                                                      PERP_HALF_BAND_PT)]
        xs = [c[0] for c in corners]; ys = [c[1] for c in corners]
        sources.append([min(xs), min(ys), max(xs), max(ys)])
    sources.append(region["bbox_pt"])

    for src_bbox in sources:
        img, clip = _render_region(page, src_bbox, dpi)
        scale = dpi / 72.0
        for name, variant, inv in _variants(img, region["axis"],
                                            region["angle_deg"]):
            # Early exit: a confident, parseable, on-line reading needs no
            # further variants (saves the second rotation on most V labels).
            best = max(by_text.values(), key=lambda c: c["score"], default=None)
            if best and best["confidence"] >= 0.92 and best["parsed"] \
                    and not best["parsed"]["ambiguous"] and best["perp_pt"] <= 14:
                return _dedupe_overlapping(by_text)
            for box, text, conf in _run_engine(engine, variant):
                if not text or conf < 0.30:
                    continue
                pts_pt = []
                for px, py in box:
                    cx, cy = inv(float(px), float(py))
                    pts_pt.append((clip[0] + cx / scale, clip[1] + cy / scale))
                cx_pt = sum(p[0] for p in pts_pt) / len(pts_pt)
                cy_pt = sum(p[1] for p in pts_pt) / len(pts_pt)
                along = (cx_pt - mx) * ux + (cy_pt - my) * uy
                perp = abs(-(cx_pt - mx) * uy + (cy_pt - my) * ux)
                if perp > MAX_PERP_CENTER_PT or abs(along) > along_limit:
                    continue  # neighbouring label / geometry, not this span's
                bw = max(p[0] for p in pts_pt) - min(p[0] for p in pts_pt)
                bh = max(p[1] for p in pts_pt) - min(p[1] for p in pts_pt)
                # Text height across the reading direction.  Tiny boxes are
                # geometry fragments / subscripts, not whole labels: a lone
                # subscript digit must never bind as a numeric dimension.
                text_h = bh if region["axis"] == "H" else bw
                if text_h < 5.5:
                    continue
                prox = max(0.0, 1.0 - perp / 22.0) * 0.6 + \
                    max(0.0, 1.0 - abs(along) / (along_limit + 6)) * 0.4
                parsed = parse_glyph_label(text)
                if parsed and region["axis"] == "V" \
                        and parsed["kind"] == "symbol" \
                        and parsed["symbol"] in "dpbqnumWM":
                    # Single letter read from a rotated crop: d/p, b/q,
                    # n/u, m/W are rotation pairs -- orientation alone
                    # cannot be trusted, so never bind these silently.
                    parsed = {**parsed, "ambiguous": True}
                if parsed and text_h < 6.5 and (
                        (parsed["kind"] == "linear"
                         and len(re.sub(r"\D", "", text)) == 1)
                        or (parsed["kind"] == "symbol"
                            and len(parsed["symbol"]) == 1)):
                    parsed = {**parsed, "ambiguous": True}
                score = 0.72 * conf + 0.28 * prox + (0.04 if parsed else 0.0)
                key = re.sub(r"\s+", "", text)
                prev = by_text.get(key)
                rec = {"text": text, "confidence": round(conf, 3),
                       "score": round(score, 3), "parsed": parsed,
                       "perp_pt": round(perp, 1), "along_pt": round(along, 1),
                       "center_pt": [round(cx_pt, 1), round(cy_pt, 1)],
                       "bbox_pt": [round(min(p[0] for p in pts_pt), 1),
                                   round(min(p[1] for p in pts_pt), 1),
                                   round(max(p[0] for p in pts_pt), 1),
                                   round(max(p[1] for p in pts_pt), 1)],
                       "variant": name, "agreements": 1}
                if prev is None:
                    by_text[key] = rec
                else:
                    prev["agreements"] += 1
                    if rec["score"] > prev["score"]:
                        rec["agreements"] = prev["agreements"]
                        by_text[key] = rec
    return _dedupe_overlapping(by_text)


def _dedupe_overlapping(by_text: Dict[str, Dict[str, Any]]):
    """Drop lower-scored readings of the *same* glyph (centre < 3 pt).

    OCR often returns two boxes for one label (e.g. 'd3' and 'd1' at the
    identical centre); those are alternatives for one glyph, not rival
    labels, so the margin gate must not treat them as ambiguity.
    """
    ordered = sorted(by_text.values(), key=lambda c: -c["score"])
    kept: List[Dict[str, Any]] = []
    for cand in ordered:
        if any(math.hypot(cand["center_pt"][0] - k["center_pt"][0],
                          cand["center_pt"][1] - k["center_pt"][1]) < 3.0
               for k in kept):
            continue
        kept.append(cand)
    return kept


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ocr_glyph_labels(page: Any, spans: Sequence[Dict[str, Any]],
                     dpi: int = DEFAULT_DPI,
                     min_confidence: float = DEFAULT_MIN_CONFIDENCE,
                     min_margin: float = DEFAULT_MIN_MARGIN,
                     engine: Optional[Callable] = None,
                     ) -> Dict[str, Any]:
    """OCR glyph labels for spans on one PDF page (PyMuPDF page object).

    Each span: {id?, tip1, tip2} | {id?, p1, p2} | {id?, bbox}.
    Returns {labels, clarifications, engine, dpi} where every span yields
    exactly one label entry; unbound spans also yield a clarification.
    """
    if engine is None:
        engine = _get_engine()
    labels: List[Dict[str, Any]] = []
    clarifications: List[Dict[str, Any]] = []

    for idx, span in enumerate(spans):
        span_id = str(span.get("id") or f"span_{idx + 1}")
        region = label_region_for_span(span)
        entry: Dict[str, Any] = {
            "span_id": span_id, "status": "needs_clarification",
            "source": "glyph_ocr", "raw_text": None, "kind": None,
            "symbol": None, "value": None, "unit": None, "count": None,
            "confidence": None, "axis": region["axis"],
            "measured_span_pt": region["measured_span_pt"],
            "tip1": region["tip1"], "tip2": region["tip2"],
            "region_bbox_pt": region["bbox_pt"], "label_bbox_pt": None,
            "candidates": [],
        }
        reason = None
        if engine is None:
            reason = "ocr_engine_unavailable"
            cands: List[Dict[str, Any]] = []
        else:
            try:
                cands = _candidates_for_region(page, region, dpi, engine)
            except Exception as exc:
                logger.warning("glyph OCR failed for %s: %s", span_id, exc)
                cands, reason = [], f"ocr_error: {exc}"
        entry["candidates"] = [
            {"text": c["text"], "confidence": c["confidence"],
             "score": c["score"], "bbox_pt": c["bbox_pt"],
             "variant": c["variant"]} for c in cands[:5]]

        parseable = [c for c in cands if c["parsed"]]
        if reason is None:
            if not cands:
                reason = "no_label_found_in_region"
            elif not parseable:
                reason = "label_unparseable"
            else:
                top = parseable[0]
                rival = next((c for c in parseable[1:]
                              if re.sub(r"\s+", "", c["text"])
                              != re.sub(r"\s+", "", top["text"])), None)
                if top["parsed"]["ambiguous"]:
                    reason = "ambiguous_glyph_lookalike"
                elif top["confidence"] < min_confidence:
                    reason = "low_ocr_confidence"
                elif rival is not None and \
                        top["score"] - rival["score"] < min_margin:
                    reason = "ambiguous_candidates"
                else:
                    p = top["parsed"]
                    entry.update({
                        "status": "bound", "raw_text": top["text"],
                        "kind": p["kind"], "symbol": p["symbol"],
                        "value": p["value"], "unit": p["unit"],
                        "count": p["count"], "tolerance": p["tolerance"],
                        "alt_interpretation": p["alt_interpretation"],
                        "confidence": top["confidence"],
                        "label_bbox_pt": top["bbox_pt"],
                    })
        if entry["status"] != "bound":
            cand_txt = ", ".join(
                f"{c['text']!r} ({c['confidence']:.2f})"
                for c in entry["candidates"][:3]) or "none"
            clarifications.append({
                "id": f"glyph_{span_id}",
                "span_id": span_id,
                "kind": "glyph_label",
                "reason": reason,
                "region_bbox_pt": region["bbox_pt"],
                "measured_span_pt": region["measured_span_pt"],
                "axis": region["axis"],
                "candidates": entry["candidates"],
                "question": (
                    f"What is the dimension label for the "
                    f"{region['measured_span_pt']:g} pt {region['axis']} span "
                    f"at region {region['bbox_pt']} (page points)? "
                    f"OCR candidates: {cand_txt}."),
            })
            entry["clarification_reason"] = reason
        labels.append(entry)

    return {"labels": labels, "clarifications": clarifications,
            "engine": "rapidocr" if engine is not None else None,
            "dpi": dpi}
