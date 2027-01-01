"""Phase 11: OCR of glyph/image dimension labels bound to arrowhead spans.

Some catalog sheets draw dimension labels as glyph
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
# Short spans: the label cannot fit between the arrows, so drafting
# convention places it outside the span on the dimension-line extension
# (often a stacked dual-unit pair well past the nearer arrowhead).
SHORT_SPAN_PAD_PT = 70.0
MAX_PERP_CENTER_PT = 19.0     # candidate centre farther than this = neighbour
# An OCR candidate centred outside the span itself is held to a stricter
# confidence bar than an in-span label (neighbour-label theft guard);
# extractable-text candidates are exempt -- they are read, not guessed,
# and dual-unit pairs among them self-validate at the 25.4 ratio.
OUTSIDE_SPAN_MIN_CONFIDENCE = 0.92

Pt = Tuple[float, float]

# ---------------------------------------------------------------------------
# Label parsing
# ---------------------------------------------------------------------------

_SYMBOL_RE = re.compile(r"^[A-Za-z]{1,3}\d{0,2}$")
_FIT_SYMBOL_RE = re.compile(r"^([A-Za-z]{1,2})([Hh]\d)$")          # dH7
_NUM_RE = re.compile(r"^(\d+(?:[.,]\d+)?|\.\d+)(?:±(\d+(?:[.,]\d+)?))?$")
# ISO fit class: 1-2 letters + IT grade (H7, h6, js6, H12, H13).
_FIT_CLASS = r"[A-Za-z]{1,2}\d{1,2}"
# Signed tolerance suffix: -0.1 / +0.1 / +0.1/-0.05 (decimal required for
# a single sign, so identifiers/ranges like 1234-1 never parse as tol).
_TOL_SUFFIX = (r"(?:([+-])(\d+[.,]\d+|\.\d+)"
               r"(?:/([+-])(\d+[.,]\d+|\.\d+))?|±(\d+(?:[.,]\d+)?))")
_DIA_RE = re.compile(
    r"^(?:(\d+)[x×X-])?[Ø∅øΦφ⌀](\d+(?:[.,]\d+)?|\.\d+)"
    r"(?:(" + _FIT_CLASS + r"))?(?:" + _TOL_SUFFIX + r")?"
    r"(?:[↧↓](\d+(?:[.,]\d+)?))?$")  # Ø63H7 / Ø70-0.1 / Ø10↧15
_FIT_DIM_RE = re.compile(
    r"^(?:(\d+)[x×X])?(\d+(?:[.,]\d+)?|\.\d+)(" + _FIT_CLASS + r")$")
_TOL_DIM_RE = re.compile(
    r"^(?:(\d+)[x×X])?(\d+(?:[.,]\d+)?|\.\d+)" + _TOL_SUFFIX + r"$")
_UNIT_SUFFIX_RE = re.compile(r"^(.+?)(mm|inch(?:es)?|in\.?|\")$", re.IGNORECASE)
_RADIUS_RE = re.compile(r"^(?:(\d+)[x×X])?[Rr](\d+(?:[.,]\d+)?)$")
_DEPTH_RE = re.compile(r"^[↧↓](\d+(?:[.,]\d+)?)$")
_THREAD_RE = re.compile(r"^(?:(\d+)[x×X-])?M(\d+(?:[.,]\d+)?)"
                        r"(?:[x×X](\d+(?:[.,]\d+)?))?"
                        r"(?:-(\d[A-Za-z]))?(?:[↧↓](\d+(?:[.,]\d+)?))?$")
_ANGLE_RE = re.compile(r"^(\d+(?:[.,]\d+)?)°$")
_COUNT_RE = re.compile(r"^(\d+)\s*[x×X]\s*(\d+(?:[.,]\d+)?)$")
# OCR look-alikes that must not be silently resolved: I1 / 11 could be l1.
_AMBIGUOUS_RE = re.compile(r"^[I1]\d$|^[O0]$")  # I1/11 may be l1


def _f(s: str) -> float:
    return float(s.replace(",", "."))


def _fit_grade_ok(fit: Optional[str]) -> bool:
    """ISO fit class: letters exclude I/L/O/Q/W/X (X is the qty
    separator, so 4x6 is a count, never fit x6), IT grade 1..18.
    Rejects OCR fusions like H99 / letter-digit junk."""
    if not fit:
        return False
    m = re.match(r"^([A-Za-z]{1,2})(\d{1,2})$", fit)
    if not m or any(c in "ILOQWXiloqwx" for c in m.group(1)):
        return False
    return 1 <= int(m.group(2)) <= 18


def _tol_fields(groups: Sequence[Optional[str]]) -> Dict[str, Any]:
    """Tolerance fields from _TOL_SUFFIX groups (sign,mag,sign,mag,pm).

    ``tolerance`` keeps the legacy scalar: magnitude for ±, signed value
    for a unilateral tolerance, None for asymmetric (plus/minus carry
    the truth; a fabricated symmetric scalar would be silently wrong).
    """
    sign1, mag1, sign2, mag2, pm = groups
    if pm:
        mag = _f(pm)
        return {"tolerance": mag, "tolerance_plus": mag,
                "tolerance_minus": -mag}
    if not sign1:
        return {"tolerance": None, "tolerance_plus": None,
                "tolerance_minus": None}
    v1 = _f(mag1) if sign1 == "+" else -_f(mag1)
    if not sign2:
        return {"tolerance": v1,
                "tolerance_plus": v1 if v1 > 0 else None,
                "tolerance_minus": v1 if v1 < 0 else None}
    v2 = _f(mag2) if sign2 == "+" else -_f(mag2)
    plus = max(v1, v2) if max(v1, v2) > 0 else None
    minus = min(v1, v2) if min(v1, v2) < 0 else None
    return {"tolerance": None, "tolerance_plus": plus,
            "tolerance_minus": minus}


def _tol_plausible(value: float, tol: Dict[str, Any]) -> bool:
    """A tolerance larger than ~20% of nominal (or >5 units) is far more
    likely an identifier/range/OCR fusion than a machining tolerance."""
    mags = [abs(v) for v in (tol["tolerance_plus"], tol["tolerance_minus"])
            if v is not None]
    return bool(mags) and max(mags) <= max(1.0, 0.2 * abs(value)) \
        and max(mags) <= 5.0


def parse_glyph_label(text: str) -> Optional[Dict[str, Any]]:
    """Parse one OCR token as a dimension label, or return None.

    Returns legacy keys {kind, symbol, value, unit, count, tolerance,
    ambiguous, alt_interpretation, raw_text} plus structured fields
    {fit, is_diameter, diameter_candidate, tolerance_plus,
    tolerance_minus, depth, ambiguity_reason}.  ``value`` is set only
    for genuinely numeric labels; symbol labels carry ``symbol``.

    Phase 17 (outline-text sheets, where OCR drops the Ø glyph):
    ``55H12``/``52H7`` parse as kind=fit_dimension and ``70-0.1`` as a
    toleranced linear, both with diameter_candidate=True and
    ambiguous=True -- the nominal value is read, but diameter-vs-linear
    is NOT claimed; only caller context (span geometry, a detected Ø
    prefix glyph, a leader) may bind that.  An explicit Ø
    (``Ø52H7``, ``Ø70-0.1``) sets is_diameter=True, ambiguous=False.
    """
    raw = (text or "").strip()
    t = re.sub(r"\s+", "", raw).strip("()[]")
    if not t or len(t) > 18 or re.search(r"[^\x00-\x7FØ∅øΦφ⌀°±×↧↓]", t):
        return None
    base: Dict[str, Any] = {
        "kind": None, "symbol": None, "value": None, "unit": None,
        "count": None, "tolerance": None, "fit": None,
        "is_diameter": False, "diameter_candidate": False,
        "tolerance_plus": None, "tolerance_minus": None, "depth": None,
        "ambiguous": bool(_AMBIGUOUS_RE.match(t)),
        "ambiguity_reason": ("lookalike glyph (I/l/1 or O/0)"
                             if _AMBIGUOUS_RE.match(t) else None),
        "alt_interpretation": None, "raw_text": raw}
    # Explicit unit suffix ("8.0mm", "0.31in", '[12.70]mm'): the label
    # carries its own unit; never let the sheet factor override it.
    suffix_unit = None
    sm = _UNIT_SUFFIX_RE.match(t)
    if sm and re.search(r"\d$", sm.group(1)):
        suffix_unit = "mm" if sm.group(2).lower() == "mm" else "in"
        t = sm.group(1)
        base["ambiguous"] = bool(_AMBIGUOUS_RE.match(t))
        if not base["ambiguous"]:
            base["ambiguity_reason"] = None
    m = _DIA_RE.match(t)
    if m and (m.group(3) is None or _fit_grade_ok(m.group(3))):
        tol = _tol_fields(m.groups()[3:8])
        if any(v is not None for v in tol.values()) \
                and not _tol_plausible(_f(m.group(2)), tol):
            return None
        return {**base, "kind": "diameter", "value": _f(m.group(2)),
                "unit": suffix_unit, "is_diameter": True,
                "count": int(m.group(1)) if m.group(1) else None,
                "fit": m.group(3), **tol,
                "depth": _f(m.group(9)) if m.group(9) else None,
                "alt_interpretation": (f"fit {m.group(3)}"
                                       if m.group(3) else None)}
    m = _DEPTH_RE.match(t)
    if m:
        return {**base, "kind": "depth", "value": _f(m.group(1)),
                "unit": suffix_unit, "depth": _f(m.group(1))}
    m = _THREAD_RE.match(t)
    # Legacy guard: M<decimal> alone may be a symbol (M8.5 table entry);
    # a pitch / count / fit / depth suffix makes it a thread callout.
    if m and ("." not in m.group(2) or m.group(3) or m.group(1)
              or m.group(4) or m.group(5)):
        return {**base, "kind": "thread", "value": _f(m.group(2)),
                "unit": "mm",
                "count": int(m.group(1)) if m.group(1) else None,
                "fit": m.group(4),
                "depth": _f(m.group(5)) if m.group(5) else None,
                "alt_interpretation": f"symbol {t}"}
    m = _RADIUS_RE.match(t)
    if m and (m.group(1) or "." in m.group(2) or "," in m.group(2)):
        # Qty prefix (2xR5) or decimal radius (R2.5) is not a parametric
        # symbol; bare R<integer> stays a symbol below (R1 ambiguity).
        return {**base, "kind": "radius", "value": _f(m.group(2)),
                "unit": suffix_unit,
                "count": int(m.group(1)) if m.group(1) else None}
    m = _FIT_DIM_RE.match(t)
    if m and _fit_grade_ok(m.group(3)):
        value = _f(m.group(2))
        return {**base, "kind": "fit_dimension", "value": value,
                "unit": suffix_unit, "fit": m.group(3),
                "count": int(m.group(1)) if m.group(1) else None,
                "diameter_candidate": True, "ambiguous": True,
                "ambiguity_reason": (
                    "fit suffix without Ø: diameter (Ø dropped by OCR) "
                    "or linear fit dimension; context must bind"),
                "alt_interpretation": f"diameter Ø{value:g} fit {m.group(3)}"}
    m = _TOL_DIM_RE.match(t)
    if m:
        value = _f(m.group(2))
        tol = _tol_fields(m.groups()[2:7])
        if not _tol_plausible(value, tol):
            return None
        symmetric = tol["tolerance_plus"] is not None \
            and tol["tolerance_minus"] is not None \
            and abs(tol["tolerance_plus"] + tol["tolerance_minus"]) < 1e-9
        # ± keeps legacy behaviour (binds as linear); a single sign is
        # new surface (could be a range/identifier fragment), so it
        # stays ambiguous until context binds diameter-vs-linear.
        return {**base, "kind": "linear", "value": value,
                "unit": suffix_unit, **tol,
                "count": int(m.group(1)) if m.group(1) else None,
                "diameter_candidate": True,
                "ambiguous": not symmetric,
                "ambiguity_reason": (None if symmetric else
                                     "signed tolerance without Ø: "
                                     "diameter candidate; context must bind"),
                "alt_interpretation": f"diameter Ø{value:g} (Ø may be dropped)"}
    m = _ANGLE_RE.match(t)
    if m:
        return {**base, "kind": "angle", "value": _f(m.group(1)), "unit": "deg"}
    m = _COUNT_RE.match(t)
    if m:
        return {**base, "kind": "count", "count": int(m.group(1)),
                "value": _f(m.group(2)), "unit": suffix_unit}
    m = _NUM_RE.match(t)
    if m:
        tol = _tol_fields((None, None, None, None, m.group(2)))
        return {**base, "kind": "linear", "value": _f(m.group(1)),
                "unit": suffix_unit,  # None = sheet unit, caller converts
                **tol,
                "diameter_candidate": bool(m.group(2)),
                "alt_interpretation": (
                    f"diameter Ø{_f(m.group(1)):g} (Ø may be dropped)"
                    if m.group(2) else None)}
    m = _FIT_SYMBOL_RE.match(t)
    if m:
        return {**base, "kind": "symbol", "symbol": t}
    if _SYMBOL_RE.match(t):
        out = {**base, "kind": "symbol", "symbol": t}
        rm = _RADIUS_RE.match(t)
        if rm and not rm.group(1):  # R1: symbol or radius -- do not pick
            out["alt_interpretation"] = f"radius {_f(rm.group(2)):g} mm"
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
    (labels sit near the middle); on short spans the label sits outside
    the arrows on the extension line, so the band extends
    ``SHORT_SPAN_PAD_PT`` past each arrowhead.  Perpendicular: ±17 pt
    (label on the line or just above/beside it, either side).
    """
    (ax, ay), (bx, by) = _span_endpoints(span)
    dx, dy = bx - ax, by - ay
    span_pt = math.hypot(dx, dy)
    if span_pt < 1e-6:
        raise ValueError("degenerate span (zero length)")
    ux, uy = dx / span_pt, dy / span_pt
    mx, my = (ax + bx) / 2, (ay + by) / 2
    half_along = (span_pt / 2 + SHORT_SPAN_PAD_PT if span_pt < 30
                  else min(span_pt / 2 + 4.0, MAX_ALONG_HALF_PT))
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

    Pair validity is ``arrowhead_detector.classify_arrow_pair``: both
    shafts must align with the joining line (near-exact on diagonals)
    and long inward pairs are rejected as leader-arrow pairs (diameter
    / pitch-circle leaders collinear through a centre), so they never
    become glyph spans demanding a label that is not on the sheet.
    """
    from app.services.arrowhead_detector import classify_arrow_pair

    cands = []
    for i in range(len(arrowheads)):
        for j in range(i + 1, len(arrowheads)):
            cls = classify_arrow_pair(arrowheads[i], arrowheads[j],
                                      min_span_pt=min_span_pt,
                                      max_span_pt=max_span_pt,
                                      max_perp_pt=max_perp_pt)
            if cls is not None:
                cands.append((cls["measured_span_pt"], i, j, cls))
    cands.sort(key=lambda t: t[0])
    used: set = set()
    spans = []
    for span, i, j, cls in cands:
        if i in used or j in used:
            continue
        used.update((i, j))
        spans.append({"id": f"span_{len(spans) + 1}",
                      "tip1": list(arrowheads[i]["tip"]),
                      "tip2": list(arrowheads[j]["tip"]),
                      "measured_span_pt": round(span, 3),
                      "pair_kind": cls["kind"], "pair_axis": cls["axis"]})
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


_OCR_CACHE_VERSION = "glyph-ocr-v1"


def _run_engine(engine: Callable, img) -> List[Tuple[Any, str, float]]:
    """Normalise RapidOCR-style output to [(box, text, confidence)].

    Phase 31 exact cache: identical crop bytes (same sheet, same
    span, same variant) return the identical OCR result from disk
    instead of re-running the engine -- benchmark reruns of catalog
    sheets were dominated by repeated glyph OCR. Key includes crop
    shape + bytes hash + cache version; any crop change misses.
    """
    cache_path = None
    # Only the real RapidOCR engine is cacheable: stub engines in
    # tests return different readings for identical crops.
    if "RapidOCR" not in type(engine).__name__:
        cache_path = None
        try:
            res = engine(img, use_cls=False)
        except TypeError:
            res = engine(img)
        if isinstance(res, tuple):
            res = res[0]
        out = []
        for item in res or []:
            try:
                out.append((item[0], str(item[1]).strip(),
                            float(item[2])))
            except (TypeError, IndexError, ValueError):
                continue
        return out
    try:
        import hashlib
        import json
        import os
        import tempfile
        raw = img.tobytes() if hasattr(img, "tobytes") else b""
        if raw:
            key = hashlib.sha256(
                _OCR_CACHE_VERSION.encode()
                + str(getattr(img, "shape", "")).encode() + raw
            ).hexdigest()
            cache_dir = os.path.join(tempfile.gettempdir(),
                                     "dimen3d_glyph_cache")
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = os.path.join(cache_dir, key + ".json")
            if os.path.exists(cache_path):
                with open(cache_path) as fh:
                    return [(item[0], item[1], float(item[2]))
                            for item in json.load(fh)]
    except Exception:
        cache_path = None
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
    if cache_path:
        try:
            import json
            with open(cache_path, "w") as fh:
                json.dump([[[[float(x), float(y)] for x, y in box],
                            text, conf]
                           for box, text, conf in out], fh)
        except Exception:
            pass
    return out


def _candidates_for_region(page, region, dpi, engine):
    """OCR one label band; return aggregated, proximity-scored candidates."""
    (ax, ay), (bx, by) = region["tip1"], region["tip2"]
    span = region["measured_span_pt"]
    ux, uy = (bx - ax) / span, (by - ay) / span
    mx, my = region["midpoint_pt"]
    # Short-span labels sit outside the arrows (see SHORT_SPAN_PAD_PT);
    # long-span labels stay near the midpoint.
    along_limit = (span / 2 + SHORT_SPAN_PAD_PT if span < 30
                   else min(span / 2 + 6.0, 40.0))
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
# Extractable-text-first binding (Phase 15)
#
# Many "glyph" sheets are only partly glyph-drawn: brackets / Ø symbols
# are vector outlines while the numbers themselves are extractable text,
# stacked as a dual-unit pair ([6.35] over .250) outside a short span.
# OCR-ing that band reads the extension line ('I') and blocks a sheet
# whose label was readable all along.  So before OCR, search the page
# text layer in the label band (including the outside-span extension
# zone for short spans): a stacked pair validating at the 25.4 ratio
# binds as one dual-unit dimension (value in mm, provenance recorded);
# a lone numeric/diameter token binds only as the unique proximity
# winner.  Ambiguous text falls through to OCR/clarification unchanged.
# ---------------------------------------------------------------------------

def _page_text_spans(page: Any) -> List[Dict[str, Any]]:
    try:
        data = page.get_text("dict")
    except Exception:
        return []
    out = []
    for block in data.get("blocks") or []:
        if block.get("type") != 0:
            continue
        for line in block.get("lines") or []:
            for span in line.get("spans") or []:
                text = str(span.get("text") or "").strip()
                bbox = span.get("bbox")
                if text and bbox and len(bbox) == 4:
                    out.append({"text": text,
                                "bbox": [float(v) for v in bbox]})
    return out


def _dual_pair_value_mm(a_text: str, b_text: str) -> Optional[float]:
    """mm value if two bare tokens are one dual-unit pair, else None.

    Uses unit_context's validator (printed-rounding tolerance) when
    importable; falls back to the same ratio check locally.
    """
    try:
        from app.services.unit_context import validate_dual_pair
        bound = validate_dual_pair(a_text, b_text)
        return float(bound["value_mm"]) if bound else None
    except Exception:
        pass
    vals = []
    for t in (a_text, b_text):
        p = parse_glyph_label(t)
        if not p or p["value"] is None or p["kind"] not in ("linear",):
            return None
        vals.append(float(p["value"]))
    hi, lo = max(vals), min(vals)
    if lo <= 0 or abs(hi - lo * 25.4) > max(0.15, 0.005 * hi):
        return None
    return hi


def bind_extractable_text_label(
        page: Any, span: Dict[str, Any],
        text_spans: Optional[Sequence[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Bind a span's label from the PDF text layer, or return None.

    Returns a bound-label dict shaped like ``ocr_glyph_labels`` entries
    (status/value/unit/raw_text/label_bbox_pt/confidence) with
    ``source='extractable_text'``.  Never guesses: dual pairs must
    validate at 25.4; single tokens must be the unique proximity winner
    by a clear margin; symbol-only text never binds here.
    """
    region = label_region_for_span(span)
    (ax, ay), (bx, by) = region["tip1"], region["tip2"]
    span_pt = region["measured_span_pt"]
    ux, uy = (bx - ax) / span_pt, (by - ay) / span_pt
    mx, my = region["midpoint_pt"]
    along_limit = (span_pt / 2 + SHORT_SPAN_PAD_PT if span_pt < 30
                   else span_pt / 2 + 30.0)
    if text_spans is None:
        text_spans = _page_text_spans(page)
    cands: List[Dict[str, Any]] = []
    for ts in text_spans:
        bb = ts["bbox"]
        cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
        along = (cx - mx) * ux + (cy - my) * uy
        sperp = -(cx - mx) * uy + (cy - my) * ux
        perp = abs(sperp)
        if perp > MAX_PERP_CENTER_PT + 1.0 or abs(along) > along_limit:
            continue
        parsed = parse_glyph_label(ts["text"])
        if not parsed or parsed["value"] is None or parsed["ambiguous"]:
            continue
        if parsed["kind"] not in ("linear", "diameter", "thread",
                                  "angle", "count", "radius", "depth"):
            continue
        outside = max(0.0, abs(along) - span_pt / 2)
        dist = perp + 0.35 * outside
        cands.append({"text": ts["text"], "bbox": bb, "parsed": parsed,
                      "along": along, "perp": perp, "sperp": sperp, "dist": dist})
    if not cands:
        return None
    # Stacked dual-unit pair first: two linear tokens at (nearly) the
    # same along position, offset perpendicular by one text line,
    # validating at 25.4 -- corroborated by construction.
    pairs = []
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            a, b = cands[i], cands[j]
            if a["parsed"]["kind"] != "linear" \
                    or b["parsed"]["kind"] != "linear":
                continue
            if abs(a["along"] - b["along"]) > 14.0:
                continue
            if not (4.0 <= abs(a["sperp"] - b["sperp"]) <= 24.0):
                continue  # not one text line apart: not a stacked pair
            # Stacked lines share x-centre (H span) / y-centre (V span):
            # centres must align across the reading direction.
            acx = 0.5 * (a["bbox"][0] + a["bbox"][2])
            bcx = 0.5 * (b["bbox"][0] + b["bbox"][2])
            acy = 0.5 * (a["bbox"][1] + a["bbox"][3])
            bcy = 0.5 * (b["bbox"][1] + b["bbox"][3])
            if region["axis"] == "H" and abs(acx - bcx) > 14.0:
                continue
            if region["axis"] == "V" and abs(acy - bcy) > 14.0:
                continue
            mm = _dual_pair_value_mm(a["text"], b["text"])
            if mm is None:
                continue
            pairs.append((min(a["dist"], b["dist"]), a, b, mm))
    if pairs:
        pairs.sort(key=lambda t: t[0])
        # A second, distinct-valued pair at similar proximity is
        # ambiguity, not corroboration.
        rivals = [p for p in pairs[1:]
                  if abs(p[3] - pairs[0][3]) > 0.1
                  and p[0] <= pairs[0][0] + 6.0]
        if rivals:
            return None
        _, a, b, mm = pairs[0]
        # mm side first in the raw text (bracketed side on dual sheets).
        hi, lo = (a, b) if float(a["parsed"]["value"]) >= float(
            b["parsed"]["value"]) else (b, a)
        bbox = [round(min(a["bbox"][0], b["bbox"][0]), 1),
                round(min(a["bbox"][1], b["bbox"][1]), 1),
                round(max(a["bbox"][2], b["bbox"][2]), 1),
                round(max(a["bbox"][3], b["bbox"][3]), 1)]
        return {"status": "bound", "source": "extractable_text",
                "raw_text": f"{hi['text']}/{lo['text']}",
                "kind": "linear", "symbol": None, "value": round(mm, 4),
                "unit": "mm", "count": None, "tolerance": None,
                "fit": None, "is_diameter": False,
                "diameter_candidate": False, "tolerance_plus": None,
                "tolerance_minus": None, "depth": None,
                "alt_interpretation": None, "confidence": 0.99,
                "label_bbox_pt": bbox,
                "dual_pair": {"mm_text": hi["text"],
                              "inch_text": lo["text"],
                              "value_mm": round(mm, 4)}}
    # Single token: unique proximity winner by a clear margin.
    cands.sort(key=lambda c: c["dist"])
    best = cands[0]
    # An in-span label is not rivalled by a token centred outside the
    # span (that token labels a neighbouring dimension line).
    _best_in = abs(best["along"]) <= span_pt / 2 + 6.0
    rival = next((c for c in cands[1:]
                  if (abs(float(c["parsed"]["value"])
                          - float(best["parsed"]["value"])) > 1e-9
                      or c["parsed"]["kind"] != best["parsed"]["kind"])
                  and not (_best_in
                           and abs(c["along"]) > span_pt / 2 + 6.0)), None)
    if rival is not None and rival["dist"] < best["dist"] + 6.0:
        return None  # ambiguous text: OCR/clarification path decides
    p = best["parsed"]
    return {"status": "bound", "source": "extractable_text",
            "raw_text": best["text"], "kind": p["kind"], "symbol": None,
            "value": p["value"], "unit": p["unit"],
            "count": p["count"], "tolerance": p["tolerance"],
            "fit": p["fit"], "is_diameter": p["is_diameter"],
            "diameter_candidate": p["diameter_candidate"],
            "tolerance_plus": p["tolerance_plus"],
            "tolerance_minus": p["tolerance_minus"], "depth": p["depth"],
            "alt_interpretation": p["alt_interpretation"],
            "confidence": 0.99,
            "label_bbox_pt": [round(v, 1) for v in best["bbox"]]}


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
    # Phase 15: extractable text in the label band binds before OCR
    # (bracket/Ø glyphs may be drawn while the numbers are real text).
    # Two passes: tokens bound unambiguously to one span are excluded
    # as rivals for other spans (stacked labels for neighbouring
    # dimension lines sit in each other's bands).
    text_spans = _page_text_spans(page)
    text_bounds = [bind_extractable_text_label(page, sp,
                                               text_spans=text_spans)
                   for sp in spans]
    _claimed = [tb["label_bbox_pt"] for tb in text_bounds if tb]
    if _claimed:
        def _is_claimed(ts):
            bb = ts["bbox"]
            cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
            return any(c[0] - 1 <= cx <= c[2] + 1
                       and c[1] - 1 <= cy <= c[3] + 1 for c in _claimed)
        _free = [ts for ts in text_spans if not _is_claimed(ts)]
        for i, sp in enumerate(spans):
            if text_bounds[i] is None:
                text_bounds[i] = bind_extractable_text_label(
                    page, sp, text_spans=_free)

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
        text_bound = text_bounds[idx]
        if text_bound is not None:
            entry.update(text_bound)
            entry["candidates"] = [{
                "text": text_bound["raw_text"],
                "confidence": text_bound["confidence"], "score": 1.0,
                "bbox_pt": text_bound["label_bbox_pt"],
                "variant": "extractable_text"}]
            labels.append(entry)
            continue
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
             "variant": c["variant"], "parsed": c["parsed"]}
            for c in cands[:5]]

        parseable = [c for c in cands if c["parsed"]]
        # Outside-span candidates (short-span extension zone) only count
        # when no confident in-span label exists -- otherwise the
        # expanded band would let a neighbouring dimension's label
        # rival (or steal) this span's own label.
        _half = region["measured_span_pt"] / 2 + 12.0
        _in_span = [c for c in parseable
                    if abs(c.get("along_pt") or 0) <= _half
                    and not c["parsed"]["ambiguous"]
                    and c["confidence"] >= min_confidence]
        if _in_span:
            parseable = [c for c in parseable
                         if abs(c.get("along_pt") or 0) <= _half]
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
                elif (abs(top.get("along_pt") or 0)
                        > region["measured_span_pt"] / 2 + 12.0
                        and top["confidence"]
                        < OUTSIDE_SPAN_MIN_CONFIDENCE):
                    # Label centre well past an arrowhead: only a very
                    # confident reading may bind (neighbour-label guard).
                    reason = "low_ocr_confidence_outside_span"
                elif rival is not None and \
                        top["score"] - rival["score"] < min_margin and not (
                            # Phase 38: decisive OCR confidence margin
                            # identifies the label even when proximity
                            # scoring ties (label offset from span
                            # midpoint).  Lookalike-ambiguous tops
                            # already refused above; a rival reading
                            # within 0.25 confidence keeps ambiguity.
                            top["confidence"] >= 0.95
                            and rival["confidence"]
                            <= top["confidence"] - 0.25):
                    reason = "ambiguous_candidates"
                else:
                    p = top["parsed"]
                    entry.update({
                        "status": "bound", "raw_text": top["text"],
                        "kind": p["kind"], "symbol": p["symbol"],
                        "value": p["value"], "unit": p["unit"],
                        "count": p["count"], "tolerance": p["tolerance"],
                        "fit": p["fit"], "is_diameter": p["is_diameter"],
                        "diameter_candidate": p["diameter_candidate"],
                        "tolerance_plus": p["tolerance_plus"],
                        "tolerance_minus": p["tolerance_minus"],
                        "depth": p["depth"],
                        "alt_interpretation": p["alt_interpretation"],
                        "confidence": top["confidence"],
                        "label_bbox_pt": top["bbox_pt"],
                    })
        if entry["status"] != "bound":
            cand_txt = ", ".join(
                f"{c['text']!r} ({c['confidence']:.2f})"
                for c in entry["candidates"][:3]) or "none"
            # Phase 31: a descriptor label (BOLT CIRCLE DIA. /
            # MAX O.D.) is readable -- the span's value lives in a
            # non-symbol table column. Ask for that value precisely
            # instead of calling the label unreadable.
            _desc = next((c for c in entry["candidates"]
                          if c["confidence"] >= 0.85 and re.search(
                              r"bolt\s*circle|max\s*o\.?d\.?|outside\s*dia",
                              c["text"], re.IGNORECASE)), None)
            _question = (
                f"Span is labeled '{_desc['text'].strip()}' but that "
                "value is not a bound variant symbol — confirm the "
                "bolt-circle / outside-diameter value for the "
                "selected variant before VERIFIED."
                if _desc else
                f"What is the dimension label for the "
                f"{region['measured_span_pt']:g} pt {region['axis']} span "
                f"at region {region['bbox_pt']} (page points)? "
                f"OCR candidates: {cand_txt}.")
            clarifications.append({
                "id": f"glyph_{span_id}",
                "span_id": span_id,
                "kind": "glyph_label",
                "reason": reason,
                "region_bbox_pt": region["bbox_pt"],
                "measured_span_pt": region["measured_span_pt"],
                "axis": region["axis"],
                "candidates": entry["candidates"],
                "question": _question,
            })
            entry["clarification_reason"] = reason
        labels.append(entry)

    return {"labels": labels, "clarifications": clarifications,
            "engine": "rapidocr" if engine is not None else None,
            "dpi": dpi}
