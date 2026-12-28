"""Phase 9 Step 5 — raster dimension-line parsing.

Raster sheets (scanned detail pages) have OCR text but no vector geometry.
This module recovers dimension geometry from pixels:

  binarize (Otsu; cv2 adaptive as a sanity fallback)
  -> long thin line segments (cv2.HoughLinesP when cv2 is available,
     otherwise a numpy run-length detector for horizontal/vertical lines)
  -> arrowheads (cv2 contour triangles when available, plus a taper-profile
     check at segment ends that works with or without cv2)
  -> bind numeric OCR tokens to the nearest plausible dimension line by
     perpendicular distance + projection alignment + arrowhead evidence.

Honesty rules: values come only from OCR tokens (never invented), bindings
below the confidence bar are marked ``low_confidence``, numeric tokens that
cannot be bound are reported under ``unbound_tokens`` instead of being
silently dropped or force-bound, and implausible values (>10000, matching
the Step-1 sanity bound) are flagged, not clamped.  Units are NOT assumed:
``value_mm_or_raw`` is the raw OCR number unless the token itself carries a
unit suffix, in which case ``unit`` records it and no conversion is applied
here (unit confirmation stays with the pipeline, as on the vector path).

Heavy imports (cv2 / numpy / PIL) are lazy so importing this module never
fails in a bare environment; ``parse_raster_dimensions`` reports an honest
empty result with the reason in ``evidence`` if no imaging stack is present.

Phase 10 adds raster view segmentation (``segment_raster_views``), pairing of
bound dimensions to their nearest view (``pair_dimensions_to_views``), and a
per-view scale estimate with the same ±0.5% residual gate
(``per_view_scale``).  ``parse_raster_dimensions`` returns these additively
under ``views`` / ``view_pairing`` / ``per_view_scale``; existing keys and
dimension fields are unchanged (each dimension gains a ``view_index``).

Phase 11 (verdict-wiring prep): OCR tokens are ingested in the pipeline's own
shape (``bbox_px`` dicts / ``x``-``y`` centres / OCR ``confidence`` — before
this, every pipeline OCR token was unbound for lack of a ``bbox`` list);
angle / chamfer / thread / holes-callout / fit-suffix tokens parse to their
own kinds; ambiguous readings (Ø misread as a leading 0 or G, near-tie
segment bindings, two values claiming one line) are flagged
``low_confidence`` instead of being silently trusted; a single mega-view
covering much of the sheet is flagged ``possibly_multi_part_merged`` (with a
small-gap re-segmentation attempt) rather than reported as one confident
view; and ``isolate_part_regions`` / ``raster_verdict_input`` package
per-view bound dimensions, scales, part regions and honest
``usable_for_verdict`` / ``clarification_reasons`` for the verdict path.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:  # optional; numpy run-length fallback covers its absence
    import cv2  # type: ignore
except Exception:  # pragma: no cover - environment dependent
    cv2 = None  # type: ignore

MAX_PLAUSIBLE_VALUE = 10000.0
LOW_CONFIDENCE_BAR = 0.55
SCALE_RESIDUAL_MAX = 0.005  # ±0.5%, same gate as the vector path

_NUM = r"(\d+(?:[.,]\d+)?|\.\d+)"
_TOKEN_RE = re.compile(
    r"^\s*(?:(\d+)\s*[-x×X]\s*)?"               # quantity, e.g. 4x / 2-
    r"(Ø|ø|∅|⌀|Φ|φ|DIA\.?|R|□)?\s*"             # diameter / radius / square
    + _NUM +                                       # the number itself
    r"\s*(mm|cm|in|inch|\")?\s*$", re.IGNORECASE)
_ANGLE_RE = re.compile(
    r"^\s*(?:(\d+(?:[.,]\d+)?)\s*[x×X]\s*)?" + _NUM +
    r"\s*(?:°|deg\.?|degrees?)\s*(?:±\s*" + _NUM + r"\s*°?)?\s*$",
    re.IGNORECASE)
_THREAD_RE = re.compile(
    r"^\s*(?:(\d+)\s*[-x×X]\s*)?M\s*" + _NUM +
    r"(?:\s*[x×X]\s*" + _NUM + r")?\s*$", re.IGNORECASE)
_CHAMFER_RE = re.compile(
    r"^\s*(?:CHAMFER\s*|C\s*)" + _NUM + r"\s*(mm)?\s*$", re.IGNORECASE)
_HOLES_RE = re.compile(
    r"^\s*(\d+)\s*(?:[-x×X]\s*)?HOLES?\s*(?:Ø|ø|∅|⌀|Φ|φ|0|G)?\s*"
    + _NUM + r"\s*(mm|in|\")?\s*$", re.IGNORECASE)
_FIT_RE = re.compile(
    r"^\s*" + _NUM + r"\s*([A-Za-z]{1,2}\d{1,2})\s*$")
_TOL_RE = re.compile(
    r"^(.*?)\s*(?:±|\+/-)\s*" + _NUM + r"\s*$")
# Ø misread by OCR as a leading 0 ("040") or G ("G10"): plausible diameter,
# never a trustworthy plain linear value.
_LEADING_ZERO_RE = re.compile(r"^\s*0(\d+(?:[.,]\d+)?)\s*(mm)?\s*$")
_G_DIAM_RE = re.compile(r"^\s*G\s*" + _NUM + r"\s*(mm)?\s*$", re.IGNORECASE)


# --------------------------------------------------------------------------
# image loading / binarization
# --------------------------------------------------------------------------
def _load_gray(image: Any):
    """Return (gray uint8 ndarray, evidence list) or (None, evidence)."""
    import numpy as np

    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.exists():
            return None, [f"image not found: {path}"]
        if cv2 is not None:
            arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if arr is not None:
                return arr, [f"loaded {path.name} via cv2"]
        try:
            from PIL import Image
            with Image.open(path) as im:
                return np.asarray(im.convert("L")), [f"loaded {path.name} via PIL"]
        except Exception as exc:
            return None, [f"could not load image {path}: {exc}"]
    if hasattr(image, "convert"):  # PIL Image
        return np.asarray(image.convert("L")), ["PIL image input"]
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=2)
    if arr.ndim != 2 or arr.size == 0:
        return None, [f"unsupported image array shape {arr.shape}"]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr, ["array input"]


def _otsu_threshold(gray) -> int:
    import numpy as np
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    sum_all = float(np.dot(hist, np.arange(256)))
    sum_b = w_b = 0.0
    best_var, best_t = -1.0, 127
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b, m_f = sum_b / w_b, (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_var:
            best_var, best_t = var, t
    return best_t


def _binarize(gray) -> Tuple[Any, List[str]]:
    """Return boolean ink mask (True = dark stroke) + evidence."""
    import numpy as np
    evidence: List[str] = []
    if cv2 is not None:
        _, bw = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ink = bw < 128
        evidence.append("binarized: cv2 Otsu")
        frac = float(ink.mean())
        if frac > 0.5 or frac < 0.0001:
            bw = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 51, 15)
            ink2 = bw < 128
            if 0.0001 <= float(ink2.mean()) <= 0.5:
                ink = ink2
                evidence.append("Otsu ink fraction implausible; "
                                "used cv2 adaptive Gaussian instead")
    else:
        t = _otsu_threshold(gray)
        ink = gray <= t
        evidence.append(f"binarized: numpy Otsu (threshold {t}); "
                        "cv2 unavailable")
    if float(ink.mean()) > 0.5:  # inverted scan: strokes are the minority
        ink = ~ink
        evidence.append("ink covered >50% of page; inverted mask")
    return ink, evidence


# --------------------------------------------------------------------------
# line segments
# --------------------------------------------------------------------------
def _seg(x1, y1, x2, y2) -> Dict[str, Any]:
    length = math.hypot(x2 - x1, y2 - y1)
    angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 180.0
    if angle <= 7.5 or angle >= 172.5:
        orient = "horizontal"
    elif abs(angle - 90.0) <= 7.5:
        orient = "vertical"
    else:
        orient = "diagonal"
    return {"x1": float(x1), "y1": float(y1), "x2": float(x2),
            "y2": float(y2), "length_px": round(length, 2),
            "orientation": orient,
            "bbox": [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]}


def _merge_collinear(segs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge overlapping / near-touching collinear fragments (Hough output
    and run-length rows both fragment one drawn line into several)."""
    merged: List[Dict[str, Any]] = []
    for s in sorted(segs, key=lambda s: -s["length_px"]):
        placed = False
        for m in merged:
            if s["orientation"] != m["orientation"]:
                continue
            if s["orientation"] == "horizontal" and abs(s["y1"] - m["y1"]) <= 3:
                gap = max(m["bbox"][0] - s["bbox"][2],
                          s["bbox"][0] - m["bbox"][2])
                if gap <= 12:
                    y = (m["y1"] * m["length_px"] + s["y1"] * s["length_px"]) \
                        / (m["length_px"] + s["length_px"])
                    m.update(_seg(min(m["bbox"][0], s["bbox"][0]), y,
                                  max(m["bbox"][2], s["bbox"][2]), y))
                    placed = True
                    break
            elif s["orientation"] == "vertical" and abs(s["x1"] - m["x1"]) <= 3:
                gap = max(m["bbox"][1] - s["bbox"][3],
                          s["bbox"][1] - m["bbox"][3])
                if gap <= 12:
                    x = (m["x1"] * m["length_px"] + s["x1"] * s["length_px"]) \
                        / (m["length_px"] + s["length_px"])
                    m.update(_seg(x, min(m["bbox"][1], s["bbox"][1]),
                                  x, max(m["bbox"][3], s["bbox"][3])))
                    placed = True
                    break
            elif s["orientation"] == "diagonal":
                # Same line if both endpoints sit within 3px of m's line and
                # the projections overlap / nearly touch.
                ux, uy = m["x2"] - m["x1"], m["y2"] - m["y1"]
                norm = math.hypot(ux, uy) or 1.0
                ux, uy = ux / norm, uy / norm

                def proj(px, py):
                    return (px - m["x1"]) * ux + (py - m["y1"]) * uy

                def perp(px, py):
                    return abs((px - m["x1"]) * uy - (py - m["y1"]) * ux)

                if perp(s["x1"], s["y1"]) <= 3 and perp(s["x2"], s["y2"]) <= 3:
                    lo = min(0.0, proj(s["x1"], s["y1"]), proj(s["x2"], s["y2"]))
                    hi = max(m["length_px"], proj(s["x1"], s["y1"]),
                             proj(s["x2"], s["y2"]))
                    span = sorted([0.0, m["length_px"],
                                   proj(s["x1"], s["y1"]),
                                   proj(s["x2"], s["y2"])])
                    if span[2] - span[1] <= 12 or hi - lo <= m["length_px"] + s["length_px"]:
                        m.update(_seg(m["x1"] + ux * lo, m["y1"] + uy * lo,
                                      m["x1"] + ux * hi, m["y1"] + uy * hi))
                        placed = True
                        break
        if not placed:
            merged.append(dict(s))
    return sorted(merged, key=lambda s: -s["length_px"])


def _lines_cv2(ink, min_len: int) -> List[Dict[str, Any]]:
    import numpy as np
    img = (ink.astype(np.uint8)) * 255
    raw = cv2.HoughLinesP(img, 1, math.pi / 180.0,
                          threshold=max(20, min_len // 2),
                          minLineLength=min_len, maxLineGap=10)
    if raw is None:
        return []
    return [_seg(*[float(v) for v in np.asarray(line).reshape(-1)[:4]]) for line in raw]


def _runs(mask_1d, min_len: int):
    """Contiguous True runs of length >= min_len as (start, end) inclusive."""
    out, start = [], None
    for i, v in enumerate(mask_1d):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i - 1))
            start = None
    if start is not None and len(mask_1d) - start >= min_len:
        out.append((start, len(mask_1d) - 1))
    return out


def _lines_runlength(ink, min_len: int) -> List[Dict[str, Any]]:
    """Horizontal/vertical long-run detector (no cv2).  Diagonal dimension
    lines are not detected on this path — reported in evidence upstream."""
    segs: List[Dict[str, Any]] = []
    h, w = ink.shape
    for y in range(h):
        for x0, x1 in _runs(ink[y], min_len):
            segs.append(_seg(x0, y, x1, y))
    for x in range(w):
        for y0, y1 in _runs(ink[:, x], min_len):
            segs.append(_seg(x, y0, x, y1))
    return segs


# --------------------------------------------------------------------------
# arrowheads
# --------------------------------------------------------------------------
def _arrowheads_cv2(ink, page_area: int) -> List[Dict[str, Any]]:
    import numpy as np
    img = (ink.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    heads = []
    max_area = max(400.0, page_area * 0.002)
    for c in contours:
        area = cv2.contourArea(c)
        if area < 15 or area > max_area:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.04 * peri, True)
        if len(approx) != 3:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(c)) or 1.0
        if area / hull_area < 0.8:  # filled triangle, not an outline
            continue
        pts = approx.reshape(-1, 2).astype(float)
        cx, cy = pts.mean(axis=0)
        heads.append({"x": float(cx), "y": float(cy),
                      "bbox": [float(pts[:, 0].min()), float(pts[:, 1].min()),
                               float(pts[:, 0].max()), float(pts[:, 1].max())],
                      "source": "cv2_contour_triangle"})
    return heads


def _end_taper_arrowheads(ink, segs) -> List[Dict[str, Any]]:
    """Arrowhead = ink widens then tapers at a segment end.

    For each H/V segment end, measure perpendicular ink extent in a ±20px
    band at columns stepping inward from the tip.  A filled arrowhead shows
    small extent at the tip growing to >=6px within ~20px; a plain line end
    stays thin; a crossing line (rectangle corner) fills the whole band and
    is rejected.
    """
    h, w = ink.shape
    heads: List[Dict[str, Any]] = []

    def extent_h(x: int, y: float) -> Optional[int]:
        if not (0 <= x < w):
            return None
        lo, hi = max(0, int(y) - 20), min(h, int(y) + 21)
        col = ink[lo:hi, x]
        idx = [i for i, v in enumerate(col) if v]
        if not idx:
            return 0
        if idx[0] == 0 or idx[-1] == len(col) - 1:
            return None  # ink reaches band edge: crossing line, not a head
        return idx[-1] - idx[0] + 1

    def extent_v(y: int, x: float) -> Optional[int]:
        if not (0 <= y < h):
            return None
        lo, hi = max(0, int(x) - 20), min(w, int(x) + 21)
        row = ink[y, lo:hi]
        idx = [i for i, v in enumerate(row) if v]
        if not idx:
            return 0
        if idx[0] == 0 or idx[-1] == len(row) - 1:
            return None
        return idx[-1] - idx[0] + 1

    for s in segs:
        if s["length_px"] < 50:
            continue
        ends = []
        if s["orientation"] == "horizontal":
            y = s["y1"]
            for tip_x, inward in ((s["bbox"][0], 1), (s["bbox"][2], -1)):
                prof = [extent_h(int(tip_x + inward * d), y)
                        for d in (1, 4, 8, 12, 18)]
                ends.append((tip_x, y, prof))
        elif s["orientation"] == "vertical":
            x = s["x1"]
            for tip_y, inward in ((s["bbox"][1], 1), (s["bbox"][3], -1)):
                prof = [extent_v(int(tip_y + inward * d), x)
                        for d in (1, 4, 8, 12, 18)]
                ends.append((x, tip_y, prof))
        for ex, ey, prof in ends:
            if any(p is None for p in prof):
                continue
            peak = max(prof[1:]) if len(prof) > 1 else 0
            if peak >= 7 and prof[0] <= peak - 3:
                heads.append({"x": float(ex), "y": float(ey),
                              "bbox": [ex - 10, ey - 10, ex + 10, ey + 10],
                              "source": "end_taper_profile"})
    return heads


def _dedupe_heads(heads: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for hd in heads:
        if any(math.hypot(hd["x"] - o["x"], hd["y"] - o["y"]) <= 18
               for o in out):
            continue
        out.append(hd)
    return out


def _heads_at_ends(seg, heads) -> int:
    n = 0
    for ex, ey in ((seg["x1"], seg["y1"]), (seg["x2"], seg["y2"])):
        if any(math.hypot(hd["x"] - ex, hd["y"] - ey) <= 22 for hd in heads):
            n += 1
    return n


# --------------------------------------------------------------------------
# token binding
# --------------------------------------------------------------------------
def _token_bbox(tok: Dict[str, Any]) -> Tuple[Optional[List[float]], str]:
    """Token geometry in every shape the pipeline actually emits.

    ``bbox`` [x0,y0,x1,y1] (tests / vector path), ``bbox_px``
    {x,y,w,h} (RapidOCR + Tesseract via ocr_engine), a ``bbox`` dict of the
    same shape, or bare ``x``/``y`` centre (vector PDF words, angled OCR
    passes).  Centre-only geometry gets a nominal box and is reported as
    such so binding confidence can be discounted — it is not invented
    precision.
    """
    for key in ("bbox", "bbox_px"):
        raw = tok.get(key)
        if isinstance(raw, dict):
            try:
                x, y = float(raw["x"]), float(raw["y"])
                w = float(raw.get("w", raw.get("width", 0)) or 0)
                h = float(raw.get("h", raw.get("height", 0)) or 0)
            except (KeyError, TypeError, ValueError):
                continue
            if w > 0 and h > 0:
                return [x, y, x + w, y + h], key
        elif raw is not None:
            try:
                box = [float(v) for v in raw]
            except (TypeError, ValueError):
                box = []
            if len(box) == 4 and box[2] > box[0] and box[3] > box[1]:
                return box, key
    try:
        cx, cy = float(tok["x"]), float(tok["y"])
    except (KeyError, TypeError, ValueError):
        return None, "none"
    w = float(tok.get("w") or tok.get("width") or 44)
    h = float(tok.get("h") or tok.get("height") or 18)
    return [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], "center_only"


def _token_ocr_confidence(tok: Dict[str, Any]) -> Optional[float]:
    raw = tok.get("confidence", tok.get("ocr_confidence"))
    try:
        conf = float(raw)
    except (TypeError, ValueError):
        return None
    if conf > 1.0:  # Tesseract-style 0-100
        conf /= 100.0
    return max(0.0, min(1.0, conf)) if conf >= 0 else None


def _parse_token(tok: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Parse one OCR/vector token into a dimension candidate or None.

    Kinds: linear, diameter, radius, angle, chamfer, thread.  Ambiguous
    readings (Ø misread as leading 0 / G) keep their most plausible kind
    but carry ``ambiguous=True`` + ``ambiguity_reason`` so every downstream
    consumer must treat them as low-confidence.
    """
    text = str(tok.get("text") or "").strip()
    if not text:
        return None
    bbox, bbox_source = _token_bbox(tok)
    base: Dict[str, Any] = {
        "text": text, "bbox": bbox, "bbox_source": bbox_source,
        "ocr_confidence": _token_ocr_confidence(tok),
        "ambiguous": False, "ambiguity_reason": None,
        "quantity": 1, "unit": None, "fit": None, "tolerance": None,
        "pitch": None, "square": False,
    }

    def num(raw: str) -> float:
        return float(str(raw).replace(",", "."))

    work = text
    tol = _TOL_RE.match(work)
    if tol and tol.group(1).strip():
        work = tol.group(1).strip()
        base["tolerance"] = num(tol.group(2))

    m = _ANGLE_RE.match(work)
    if m:
        qty, value, _tol = m.groups()
        # "2 x 45°" is a chamfer callout; a bare angle stays an angle.
        kind = "chamfer" if qty else "angle"
        return {**base, "value": num(value), "kind": kind, "unit": "deg",
                "quantity": num(qty) if qty else 1}
    m = _HOLES_RE.match(work.replace(" ", " ").strip()) or \
        _HOLES_RE.match(re.sub(r"\s+", "", work))
    if m:
        qty, value, unit = m.groups()
        return {**base, "value": num(value), "kind": "diameter",
                "quantity": int(qty),
                "unit": unit.lower() if unit else None}
    m = _THREAD_RE.match(work)
    if m:
        qty, value, pitch = m.groups()
        return {**base, "value": num(value), "kind": "thread",
                "quantity": int(qty) if qty else 1,
                "pitch": num(pitch) if pitch else None}
    m = _CHAMFER_RE.match(work)
    if m and re.search(r"[Cc]|CHAMFER", work):
        value, unit = m.groups()
        return {**base, "value": num(value), "kind": "chamfer",
                "unit": unit.lower() if unit else None}
    m = _LEADING_ZERO_RE.match(work)
    if m:
        value, unit = m.groups()
        return {**base, "value": num(value), "kind": "diameter",
                "unit": unit.lower() if unit else None,
                "ambiguous": True,
                "ambiguity_reason": "leading 0 may be a misread Ø; "
                                    "diameter value is not certain"}
    m = _G_DIAM_RE.match(work)
    if m:
        value, unit = m.groups()
        return {**base, "value": num(value), "kind": "diameter",
                "unit": unit.lower() if unit else None,
                "ambiguous": True,
                "ambiguity_reason": "leading G may be a misread Ø; "
                                    "diameter value is not certain"}
    m = _TOKEN_RE.match(work)
    if m:
        qty, prefix, number, unit = m.groups()
        kind = "linear"
        if prefix:
            if prefix.upper() == "R":
                kind = "radius"
            elif prefix == "□":
                base["square"] = True
            else:
                kind = "diameter"
        quantity = int(qty) if qty else 1
        if quantity > 12:
            # "700-9" / "59x1" are OCR fusions, not 700-off quantities.
            base["ambiguous"] = True
            base["ambiguity_reason"] = (
                f"quantity prefix {quantity} is implausible; token is "
                "likely an OCR fusion/misread")
        elif qty and kind == "linear" and num(number) in (30.0, 45.0, 60.0):
            # "2x45" with the degree sign lost is a chamfer callout, not
            # two 45mm lengths.
            base["ambiguous"] = True
            base["ambiguity_reason"] = (
                f"'{text}' may be a chamfer angle callout with the "
                "degree sign lost in OCR")
        return {**base, "value": num(number), "kind": kind,
                "quantity": quantity,
                "unit": unit.lower() if unit else None}
    m = _FIT_RE.match(work)
    if m:
        value, fit = m.groups()
        # A fit suffix (36h7, 25H7) is a linear size with a tolerance
        # class; require the class shape so prose like "3D" stays out.
        if re.fullmatch(r"[A-Za-z]{1,2}\d{1,2}", fit) and \
                fit.lower() not in ("d", "x"):
            return {**base, "value": num(value), "kind": "linear",
                    "fit": fit}
    return None


def _bind(token, segs, heads):
    """Best (segment, confidence, perp_distance, runner_up_score) or None.

    The runner-up score lets the caller flag near-tie bindings (two
    plausible dimension lines) as low-confidence instead of silently
    picking one.  OCR confidence, when present, discounts the geometric
    score; centre-only token geometry is discounted further.
    """
    if token["bbox"] is None:
        return None
    x0, y0, x1, y1 = token["bbox"]
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    tok_h = max(8.0, y1 - y0)
    max_dist = max(70.0, 4.0 * tok_h)
    best = None
    runner_up = 0.0
    for s in segs:
        ux, uy = s["x2"] - s["x1"], s["y2"] - s["y1"]
        norm = math.hypot(ux, uy) or 1.0
        ux, uy = ux / norm, uy / norm
        t = (cx - s["x1"]) * ux + (cy - s["y1"]) * uy
        perp = abs((cx - s["x1"]) * uy - (cy - s["y1"]) * ux)
        if perp > max_dist:
            continue
        overflow = max(0.0, -t, t - norm)
        if overflow > 0.35 * norm + 30:
            continue
        align = 1.0 if overflow == 0 else max(0.2, 1.0 - overflow / (0.35 * norm + 30))
        score = math.exp(-perp / 45.0) * align
        score += 0.12 * _heads_at_ends(s, heads)  # arrowheads = dimension line
        # Wide tokens usually label horizontal dims, tall tokens vertical.
        if (x1 - x0) >= (y1 - y0) and s["orientation"] == "horizontal":
            score += 0.05
        elif (y1 - y0) > (x1 - x0) and s["orientation"] == "vertical":
            score += 0.05
        score = min(0.98, score)
        if best is None or score > best[1]:
            if best is not None:
                runner_up = max(runner_up, best[1])
            best = (s, score, perp)
        else:
            runner_up = max(runner_up, score)
    if best is None:
        return None
    seg, conf, perp = best
    ocr_conf = token.get("ocr_confidence")
    if ocr_conf is not None:
        conf *= 0.70 + 0.30 * float(ocr_conf)
    if token.get("bbox_source") == "center_only":
        conf *= 0.85
    return seg, conf, perp, runner_up


# --------------------------------------------------------------------------
# Phase 10: raster view segmentation + dimension pairing + per-view scale
# --------------------------------------------------------------------------
def _as_ink(image_or_ink) -> Tuple[Any, List[str]]:
    """Coerce path / PIL image / gray array / ink mask to a boolean ink mask.

    A boolean array, or a 2-D 0/1 array, is taken as an ink mask directly
    (True/1 = stroke).  Anything else is treated as an image (dark = ink)
    and binarized exactly as in ``parse_raster_dimensions``.
    """
    import numpy as np
    if isinstance(image_or_ink, np.ndarray) and image_or_ink.ndim == 2:
        if image_or_ink.dtype == bool:
            return image_or_ink, ["boolean ink mask input"]
        if image_or_ink.size and float(np.max(image_or_ink)) <= 1.0:
            return image_or_ink.astype(bool), ["0/1 ink mask input"]
    gray, ev = _load_gray(image_or_ink)
    if gray is None:
        return None, ev
    ink, bin_ev = _binarize(gray)
    return ink, ev + bin_ev


def _label_components(mask) -> Tuple[Any, int]:
    """8-connected component labels for a boolean mask -> (labels, n)."""
    import numpy as np
    if cv2 is not None:
        n, labels = cv2.connectedComponents(mask.astype(np.uint8),
                                             connectivity=8)
        return labels, max(0, n - 1)
    # Fallback: BFS over ink coordinates only (sparse), no scipy needed.
    labels = np.zeros(mask.shape, dtype=np.int32)
    remaining = set(map(tuple, np.argwhere(mask)))
    label = 0
    while remaining:
        label += 1
        stack = [remaining.pop()]
        while stack:
            y, x = stack.pop()
            labels[y, x] = label
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nb = (y + dy, x + dx)
                    if nb in remaining:
                        remaining.discard(nb)
                        stack.append(nb)
    return labels, label


def _component_ink_stats(labels, n_labels: int, ink) -> Dict[int, Dict[str, Any]]:
    """Per-label {bbox, ink_px} measured on the original ink pixels.

    ``labels`` may come from a dilated mask; ink pixels inherit the label of
    the dilated component they belong to, so bboxes stay tight to real ink.
    """
    import numpy as np
    ys, xs = np.nonzero(ink)
    if len(xs) == 0 or n_labels == 0:
        return {}
    lab = labels[ys, xs]
    keep = lab > 0
    ys, xs, lab = ys[keep], xs[keep], lab[keep]
    counts = np.bincount(lab, minlength=n_labels + 1)
    big = np.iinfo(np.int32).max
    x0 = np.full(n_labels + 1, big, dtype=np.int64)
    y0 = np.full(n_labels + 1, big, dtype=np.int64)
    x1 = np.full(n_labels + 1, -1, dtype=np.int64)
    y1 = np.full(n_labels + 1, -1, dtype=np.int64)
    np.minimum.at(x0, lab, xs)
    np.minimum.at(y0, lab, ys)
    np.maximum.at(x1, lab, xs)
    np.maximum.at(y1, lab, ys)
    return {int(i): {"bbox": [int(x0[i]), int(y0[i]), int(x1[i]), int(y1[i])],
                     "ink_px": int(counts[i])}
            for i in range(1, n_labels + 1) if counts[i] > 0}


def _dilate_box(mask, radius: int):
    """Square dilation via integral image (any radius, O(page))."""
    import numpy as np
    if radius <= 0:
        return mask.copy()
    h, w = mask.shape
    integ = np.zeros((h + 1, w + 1), dtype=np.int64)
    integ[1:, 1:] = np.cumsum(np.cumsum(mask.astype(np.int64), axis=0), axis=1)
    ys, xs = np.arange(h), np.arange(w)
    y0, y1 = np.clip(ys - radius, 0, h), np.clip(ys + radius + 1, 0, h)
    x0, x1 = np.clip(xs - radius, 0, w), np.clip(xs + radius + 1, 0, w)
    total = (integ[np.ix_(y1, x1)] - integ[np.ix_(y0, x1)]
             - integ[np.ix_(y1, x0)] + integ[np.ix_(y0, x0)])
    return total > 0


def _strip_border_frame(ink):
    """Clear sheet-frame rules: near-full-width/height lines in the outer
    margin band.  Without this the frame is one component touching every
    view/title block that meets it and segmentation collapses to one blob."""
    out = ink.copy()
    h, w = ink.shape
    my, mx = max(2, int(0.05 * h)), max(2, int(0.05 * w))
    for y in list(range(my)) + list(range(h - my, h)):
        if float(out[y].mean()) > 0.55:
            out[y, :] = False
    for x in list(range(mx)) + list(range(w - mx, w)):
        if float(out[:, x].mean()) > 0.55:
            out[:, x] = False
    return out


def _long_line_fraction(crop) -> float:
    """Fraction of ink lying in long straight H/V runs (>=20% of crop size).

    View outlines / table rules score high; text glyphs score ~0 because no
    single glyph run is long, even though a whole text line has much ink.
    Diagonal geometry (hatching, isometric edges) also scores low, so this
    is only ever used together with small-component evidence, never alone.
    """
    import numpy as np
    total = int(crop.sum())
    if total == 0:
        return 0.0
    h, w = crop.shape
    long_mask = np.zeros_like(crop)
    min_h = max(24.0, 0.20 * w)
    min_v = max(24.0, 0.20 * h)

    def mark(line, out_line, min_len):
        padded = np.concatenate(([0], line.view(np.int8), [0]))
        edges = np.flatnonzero(np.diff(padded))
        for start, end in zip(edges[0::2], edges[1::2]):
            if end - start >= min_len:
                out_line[start:end] = True

    for y in np.flatnonzero(crop.any(axis=1)):
        mark(crop[y], long_mask[y], min_h)
    for x in np.flatnonzero(crop.any(axis=0)):
        mark(crop[:, x], long_mask[:, x], min_v)
    return float((long_mask & crop).sum()) / total


def _segment_raster_views_once(image_or_ink: Any,
                         merge_gap_px: Optional[float] = None) -> List[Dict[str, Any]]:
    """Segment a raster sheet into candidate view regions.

    Method: strip the sheet frame, dilate ink by ~half the merge gap and
    take connected components (strokes/features of one view cluster together
    across small whitespace gaps; separate views/parts stay apart), then
    merge clusters whose bboxes overlap or nearly touch (nested features,
    e.g. a hole circle inside a plate outline).  Clusters that look like
    the frame, a lone dimension line, a text/notes block, or a title block
    are excluded heuristically (size, ink density, long-line fraction, and
    the share of ink in glyph-sized components + position for title blocks).

    Returns a list, in reading order, of {view_index, bbox [x0,y0,x1,y1],
    cx, cy, width_px, height_px, ink_density, ink_px, confidence,
    low_confidence, long_line_fraction, n_small_components, evidence}.
    An empty list means no plausible view was found — never a guessed box.
    """
    try:
        import numpy as np
    except Exception:
        return []
    try:
        ink, _ev = _as_ink(image_or_ink)
    except Exception:
        return []
    if ink is None or ink.ndim != 2 or not bool(ink.any()):
        return []
    ink = _strip_border_frame(ink)
    if not bool(ink.any()):
        return []
    page_h, page_w = ink.shape
    page_area = float(page_w * page_h)
    min_page_dim = float(min(page_w, page_h))
    gap = float(merge_gap_px) if merge_gap_px else min(
        64.0, max(14.0, 0.02 * min_page_dim))

    labels, n_labels = _label_components(_dilate_box(ink, int(round(gap / 2.0))))
    clusters = _component_ink_stats(labels, n_labels, ink)
    if not clusters:
        return []

    # Glyph-sized components of the undilated ink, attributed to clusters.
    small_w = max(26.0, 0.025 * page_w)
    small_h = max(26.0, 0.025 * page_h)
    comp_labels, n_comps = _label_components(ink)
    for comp in _component_ink_stats(comp_labels, n_comps, ink).values():
        bx0, by0, bx1, by1 = comp["bbox"]
        if (bx1 - bx0 + 1) <= small_w and (by1 - by0 + 1) <= small_h:
            cy = min(page_h - 1, (by0 + by1) // 2)
            cx = min(page_w - 1, (bx0 + bx1) // 2)
            owner = int(labels[cy, cx])
            if owner in clusters:
                clusters[owner]["n_small"] = clusters[owner].get("n_small", 0) + 1
                clusters[owner]["small_ink"] = (clusters[owner].get("small_ink", 0)
                                                + comp["ink_px"])

    min_view_dim = max(20.0, 0.018 * min_page_dim)
    candidates: List[Dict[str, Any]] = []
    for cl in clusters.values():
        x0, y0, x1, y1 = cl["bbox"]
        width, height = x1 - x0 + 1, y1 - y0 + 1
        area = float(width * height)
        density = cl["ink_px"] / area
        small_frac = cl.get("small_ink", 0) / max(1, cl["ink_px"])
        n_small = cl.get("n_small", 0)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        aspect = max(width, height) / max(1.0, min(width, height))
        # --- exclusions (generic sheet furniture, no per-part rules) ---
        if width > 0.92 * page_w and height > 0.92 * page_h:
            continue  # sheet frame remnant
        if min(width, height) < min_view_dim or area < 0.0008 * page_area:
            continue  # glyphs, arrowheads, lone dimension/extension lines
        if density > 0.45:
            continue  # solid blob / filled title cell / photo, not line art
        long_frac = _long_line_fraction(ink[y0:y1 + 1, x0:x1 + 1])
        if n_small >= 12 and small_frac >= 0.55 and long_frac < 0.25:
            continue  # text / notes block: glyph ink, no long geometry
        in_title_zone = cy > 0.75 * page_h or (cx > 0.62 * page_w
                                               and cy > 0.62 * page_h)
        if in_title_zone and n_small >= 8 and small_frac >= 0.35 \
                and aspect >= 1.6:
            continue  # title / revision block: table + dense glyph ink
        candidates.append({
            "bbox": [x0, y0, x1, y1], "ink_px": cl["ink_px"],
            "n_small": n_small, "small_frac": small_frac,
            "long_line_fraction": long_frac,
        })

    # Merge overlapping / near-touching candidates (nested or split features
    # of one view).  Excluded furniture above cannot drag views together.
    merged: List[Dict[str, Any]] = []
    for cand in candidates:
        placed = False
        for m in merged:
            gap_x = max(m["bbox"][0] - cand["bbox"][2],
                        cand["bbox"][0] - m["bbox"][2])
            gap_y = max(m["bbox"][1] - cand["bbox"][3],
                        cand["bbox"][1] - m["bbox"][3])
            if gap_x <= gap and gap_y <= gap:
                ink_total = m["ink_px"] + cand["ink_px"]
                m["long_line_fraction"] = (
                    m["long_line_fraction"] * m["ink_px"]
                    + cand["long_line_fraction"] * cand["ink_px"]) / ink_total
                m["small_frac"] = (m["small_frac"] * m["ink_px"]
                                   + cand["small_frac"] * cand["ink_px"]) / ink_total
                m["bbox"] = [min(m["bbox"][0], cand["bbox"][0]),
                             min(m["bbox"][1], cand["bbox"][1]),
                             max(m["bbox"][2], cand["bbox"][2]),
                             max(m["bbox"][3], cand["bbox"][3])]
                m["ink_px"] = ink_total
                m["n_small"] += cand["n_small"]
                placed = True
                break
        if not placed:
            merged.append(dict(cand))
    # One merge pass can leave chains unmerged if order was unlucky; repeat
    # until stable (candidate counts are small).
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                a, b = merged[i], merged[j]
                gap_x = max(a["bbox"][0] - b["bbox"][2],
                            b["bbox"][0] - a["bbox"][2])
                gap_y = max(a["bbox"][1] - b["bbox"][3],
                            b["bbox"][1] - a["bbox"][3])
                if gap_x <= gap and gap_y <= gap:
                    ink_total = a["ink_px"] + b["ink_px"]
                    a["long_line_fraction"] = (
                        a["long_line_fraction"] * a["ink_px"]
                        + b["long_line_fraction"] * b["ink_px"]) / ink_total
                    a["small_frac"] = (a["small_frac"] * a["ink_px"]
                                       + b["small_frac"] * b["ink_px"]) / ink_total
                    a["bbox"] = [min(a["bbox"][0], b["bbox"][0]),
                                 min(a["bbox"][1], b["bbox"][1]),
                                 max(a["bbox"][2], b["bbox"][2]),
                                 max(a["bbox"][3], b["bbox"][3])]
                    a["ink_px"] = ink_total
                    a["n_small"] += b["n_small"]
                    del merged[j]
                    changed = True
                    break
            if changed:
                break

    views: List[Dict[str, Any]] = []
    for m in merged:
        x0, y0, x1, y1 = m["bbox"]
        width, height = x1 - x0 + 1, y1 - y0 + 1
        area_frac = (width * height) / page_area
        density = m["ink_px"] / float(width * height)
        confidence = 0.50
        confidence += 0.20 * min(1.0, math.sqrt(area_frac) / 0.35)
        confidence += 0.15 * m["long_line_fraction"]
        if 0.005 < density < 0.30:
            confidence += 0.10
        if m["small_frac"] > 0.35:
            confidence -= 0.15
        confidence = max(0.05, min(0.97, confidence))
        # A region covering a large share of the sheet is, on a detail
        # sheet, almost certainly several parts/views merged through
        # dimension/centre lines.  Never report it as one confident view.
        possibly_merged = bool(
            area_frac > 0.28
            or (width > 0.65 * page_w and height > 0.25 * page_h)
            or (height > 0.65 * page_h and width > 0.25 * page_w))
        if possibly_merged:
            confidence = min(confidence, 0.50)
        views.append({
            "view_index": -1,  # assigned after reading-order sort
            "bbox": [int(x0), int(y0), int(x1), int(y1)],
            "cx": round((x0 + x1) / 2.0, 1),
            "cy": round((y0 + y1) / 2.0, 1),
            "width_px": int(width), "height_px": int(height),
            "ink_density": round(density, 4),
            "ink_px": int(m["ink_px"]),
            "confidence": round(confidence, 3),
            "low_confidence": bool(confidence < LOW_CONFIDENCE_BAR),
            "long_line_fraction": round(m["long_line_fraction"], 3),
            "n_small_components": int(m["n_small"]),
            "area_fraction": round(area_frac, 4),
            "possibly_multi_part_merged": possibly_merged,
            "segmentation_method": "ink_cluster",
            "evidence": [
                f"ink cluster {width}x{height}px, density {density:.3f}, "
                f"long-line fraction {m['long_line_fraction']:.2f}, "
                f"{m['n_small']} glyph-sized components"]
            + (["region covers "
                f"{area_frac * 100:.0f}% of the sheet; multiple parts/views "
                "may be merged through dimension/centre lines — part "
                "isolation is NOT established"] if possibly_merged else []),
        })
    row_band = max(1.0, 0.20 * page_h)
    views.sort(key=lambda v: (int(v["cy"] // row_band), v["cx"]))
    for i, view in enumerate(views):
        view["view_index"] = i
    return views


def segment_raster_views(image_or_ink: Any,
                         merge_gap_px: Optional[float] = None
                         ) -> List[Dict[str, Any]]:
    """Segment a raster sheet into candidate view regions.

    Default-gap clustering first (see ``_segment_raster_views_once``).  If
    that collapses the sheet into a single possibly-multi-part mega-view,
    one retry at a much smaller merge gap is attempted; it is accepted
    only when it yields at least two substantial regions, and those
    regions are marked ``segmentation_method="small_gap_retry"`` with
    capped confidence.  If the retry also fails, the mega-view is returned
    flagged ``possibly_multi_part_merged`` / ``low_confidence`` — honest
    non-isolation, never a confident single part.
    """
    views = _segment_raster_views_once(image_or_ink, merge_gap_px)
    if merge_gap_px is not None or len(views) != 1 \
            or not views[0].get("possibly_multi_part_merged"):
        return views
    try:
        ink, _ev = _as_ink(image_or_ink)
    except Exception:
        return views
    if ink is None or ink.ndim != 2:
        return views
    small_gap = max(6.0, 0.008 * float(min(ink.shape)))
    retry = _segment_raster_views_once(ink, merge_gap_px=small_gap)
    min_page_dim = float(min(ink.shape))
    substantial = [
        v for v in retry
        if v.get("area_fraction", 0) >= 0.008
        and min(v["width_px"], v["height_px"]) >= 0.06 * min_page_dim
        and not (max(v["width_px"], v["height_px"])
                 / max(1, min(v["width_px"], v["height_px"])) > 4.0
                 and v.get("long_line_fraction", 0) > 0.7)]
    if len(retry) >= 2 and len(substantial) >= 2:
        for view in retry:
            view["segmentation_method"] = "small_gap_retry"
            view["confidence"] = round(min(view["confidence"], 0.65), 3)
            view["low_confidence"] = bool(
                view["confidence"] < LOW_CONFIDENCE_BAR
                or view.get("possibly_multi_part_merged"))
            view["evidence"] = list(view.get("evidence") or []) + [
                "default-gap segmentation merged the sheet into one "
                f"mega-view; small-gap ({small_gap:.0f}px) retry split it "
                f"into {len(retry)} regions — boundaries are provisional"]
        return retry
    views[0]["evidence"] = list(views[0].get("evidence") or []) + [
        f"small-gap ({small_gap:.0f}px) re-segmentation did not isolate "
        "parts either; treat sheet as multi-part-unresolved"]
    return views


def _dim_anchor(dim: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    """Anchor point for pairing: dimension-line midpoint, else token centre."""
    for key in ("line_bbox", "bbox"):
        box = dim.get(key)
        if box and len(box) == 4:
            try:
                x0, y0, x1, y1 = (float(v) for v in box)
            except (TypeError, ValueError):
                continue
            return (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return None


def _point_bbox_distance(px: float, py: float, bbox: Sequence[float]) -> float:
    dx = max(bbox[0] - px, 0.0, px - bbox[2])
    dy = max(bbox[1] - py, 0.0, py - bbox[3])
    return math.hypot(dx, dy)


def pair_dimensions_to_views(dimensions: Sequence[Dict[str, Any]],
                             views: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Pair each bound dimension to its nearest view region.

    Distance is from the dimension-line midpoint to the view bbox (0 when
    inside).  The nearest view is always reported when one exists, but the
    pairing is marked ``low_confidence`` when the dimension is far from
    every view or nearly equidistant between two views — it is never
    silently presented as certain.  With no views (or no anchor geometry)
    ``view_index`` is None.
    """
    pairing: List[Dict[str, Any]] = []
    for idx, dim in enumerate(dimensions or []):
        entry: Dict[str, Any] = {
            "dimension_index": idx,
            "text": dim.get("text"),
            "value_mm_or_raw": dim.get("value_mm_or_raw",
                                       dim.get("value_mm", dim.get("value"))),
            "view_index": None, "distance_px": None, "inside_view": False,
            "second_view_index": None, "second_distance_px": None,
            "margin_px": None,
            "confidence": 0.0, "low_confidence": True, "reason": "",
        }
        anchor = _dim_anchor(dim)
        if not views:
            entry["reason"] = "no view regions segmented"
        elif anchor is None:
            entry["reason"] = "dimension has no line/token bbox to anchor on"
        else:
            ranked = sorted(
                ((_point_bbox_distance(anchor[0], anchor[1], v["bbox"]), i)
                 for i, v in enumerate(views)),
                key=lambda t: t[0])
            dist, best = ranked[0]
            view = views[best]
            diag = math.hypot(view["bbox"][2] - view["bbox"][0],
                              view["bbox"][3] - view["bbox"][1]) or 1.0
            confidence = 0.95 if dist == 0 else max(
                0.05, min(0.95, math.exp(-dist / (0.5 * diag))))
            reasons = []
            if len(ranked) > 1 and dist > 0:
                second = ranked[1][0]
                if second - dist <= max(12.0, 0.15 * second):
                    confidence = min(confidence, 0.45)
                    reasons.append(
                        f"nearly equidistant to views {best} and "
                        f"{ranked[1][1]} ({dist:.0f}px vs {second:.0f}px)")
            far_limit = max(120.0, float(max(
                view["bbox"][2] - view["bbox"][0],
                view["bbox"][3] - view["bbox"][1])))
            if dist > far_limit:
                confidence = min(confidence, 0.45)
                reasons.append(f"nearest view is {dist:.0f}px away "
                               f"(> {far_limit:.0f}px plausibility limit)")
            if len(ranked) > 1:
                entry["second_view_index"] = int(
                    views[ranked[1][1]].get("view_index", ranked[1][1]))
                entry["second_distance_px"] = round(ranked[1][0], 1)
                entry["margin_px"] = round(ranked[1][0] - dist, 1)
            entry.update({
                "view_index": int(view.get("view_index", best)),
                "distance_px": round(dist, 1),
                "inside_view": bool(dist == 0),
                "confidence": round(confidence, 3),
                "low_confidence": bool(confidence < LOW_CONFIDENCE_BAR),
                "reason": "; ".join(reasons) if reasons else
                          ("dimension line inside view bbox" if dist == 0
                           else f"nearest view at {dist:.0f}px"),
            })
        pairing.append(entry)
    return pairing


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1]
                                                        + ordered[mid])


def per_view_scale(dimensions: Sequence[Dict[str, Any]],
                   views: Sequence[Dict[str, Any]],
                   pairing: Optional[Sequence[Dict[str, Any]]] = None
                   ) -> List[Dict[str, Any]]:
    """Per-view mm-per-pixel scale from paired bound dimensions.

    One entry per view (aligned with ``views``): {view_index, bbox,
    mm_per_px, residual, residual_pct, residual_all_pct, n, n_used,
    n_rejected_outliers, candidates, rejected_candidates, consistent,
    low_confidence, evidence}.  ``mm_per_px`` is the median of
    value/span_px over usable dimensions (diameter/radius leaders,
    low-confidence bindings, and low-confidence pairings are excluded and
    counted in evidence).  Gross outliers (>5% from the median, only when
    at least 4 candidates and fewer than half would be rejected) are
    rejected once and reported — disagreement among the rest still trips
    the ±0.5% residual gate.  ``low_confidence`` is True when fewer than 2
    dimensions were used, the residual exceeds 0.5%, or any outlier had to
    be rejected.  ``mm_per_px`` is None when nothing usable exists; values
    are taken as mm exactly as ``calibrate_scale`` does (unit confirmation
    stays with the pipeline).
    """
    if pairing is None:
        pairing = pair_dimensions_to_views(dimensions, views)
    by_view: Dict[int, List[Dict[str, Any]]] = {}
    for entry in pairing:
        if entry.get("view_index") is not None:
            by_view.setdefault(int(entry["view_index"]), []).append(entry)

    results: List[Dict[str, Any]] = []
    for i, view in enumerate(views or []):
        view_index = int(view.get("view_index", i))
        evidence: List[str] = []
        candidates: List[float] = []
        candidate_indices: List[int] = []
        excluded_indices: List[int] = []
        n_excluded = 0
        for entry in by_view.get(view_index, []):
            dim = dimensions[entry["dimension_index"]]
            if dim.get("kind") in ("diameter", "radius", "angle",
                                   "chamfer", "thread") \
                    or dim.get("ambiguous") \
                    or dim.get("low_confidence") or entry.get("low_confidence"):
                n_excluded += 1
                excluded_indices.append(int(entry["dimension_index"]))
                continue
            value = dim.get("value_mm_or_raw",
                            dim.get("value_mm", dim.get("value")))
            span = dim.get("span_px") or dim.get("length_px")
            if span is None and dim.get("line_bbox"):
                lb = dim["line_bbox"]
                span = math.hypot(lb[2] - lb[0], lb[3] - lb[1])
            try:
                value, span = float(value), float(span)
            except (TypeError, ValueError):
                n_excluded += 1
                excluded_indices.append(int(entry["dimension_index"]))
                continue
            if value > 0 and span > 0:
                candidates.append(value / span)
                candidate_indices.append(int(entry["dimension_index"]))
            else:
                n_excluded += 1
                excluded_indices.append(int(entry["dimension_index"]))
        if n_excluded:
            evidence.append(f"excluded {n_excluded} paired dimension(s) from "
                            "scale (diameter/radius leader, low-confidence "
                            "binding/pairing, or unusable span)")

        base = {"view_index": view_index, "bbox": view.get("bbox"),
                "n": len(candidates),
                "candidates": [round(c, 6) for c in candidates],
                "dimension_indices": candidate_indices,
                "excluded_dimension_indices": excluded_indices}
        if not candidates:
            results.append({**base, "mm_per_px": None, "residual": None,
                            "residual_pct": None, "residual_all_pct": None,
                            "n_used": 0, "used_dimension_indices": [],
                            "n_rejected_outliers": 0,
                            "rejected_candidates": [], "consistent": False,
                            "low_confidence": True,
                            "evidence": evidence + [
                                "no usable paired dimensions; per-view "
                                "scale not guessed"]})
            continue

        used, rejected = list(candidates), []
        if len(candidates) >= 4:
            med0 = _median(candidates)
            gross = [c for c in candidates
                     if abs(c - med0) / med0 > 0.05]
            if gross and len(gross) * 2 < len(candidates):
                rejected = gross
                used = [c for c in candidates if c not in gross]
                evidence.append(
                    f"rejected {len(gross)} gross outlier candidate(s) "
                    f"{[round(c, 6) for c in gross]} (>5% from median "
                    f"{med0:.6f}); scale rests on the remaining "
                    f"{len(used)}")
            elif gross:
                evidence.append(
                    "candidates disagree too broadly to call any of them "
                    "outliers; none rejected")
        median = _median(used)
        residual = max(abs(c - median) / median for c in used)
        residual_all = max(abs(c - median) / median for c in candidates)
        if len(used) == 1:
            evidence.append("single-dimension per-view scale: residual is 0 "
                            "by construction and proves nothing")
        if residual > SCALE_RESIDUAL_MAX:
            evidence.append(f"per-view scale residual "
                            f"{residual * 100:.2f}% exceeds ±0.5% gate; "
                            "paired dimensions disagree on scale")
        low = bool(len(used) < 2 or residual > SCALE_RESIDUAL_MAX
                   or rejected)
        used_indices = [idx for idx, c in zip(candidate_indices, candidates)
                        if c in used]
        results.append({**base, "used_dimension_indices": used_indices,
                        "mm_per_px": median,
                        "residual": residual,
                        "residual_pct": round(residual * 100, 4),
                        "residual_all_pct": round(residual_all * 100, 4),
                        "n_used": len(used),
                        "n_rejected_outliers": len(rejected),
                        "rejected_candidates": [round(c, 6) for c in rejected],
                        "consistent": bool(not low),
                        "low_confidence": low,
                        "evidence": evidence})
    return results


# --------------------------------------------------------------------------
# Phase 11: multi-part isolation + verdict-ready packaging
# --------------------------------------------------------------------------
def _bbox_gap(a: Sequence[float], b: Sequence[float]) -> float:
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return math.hypot(dx, dy)


def isolate_part_regions(views: Sequence[Dict[str, Any]]
                         ) -> List[Dict[str, Any]]:
    """Group view regions into candidate part regions.

    Views of one part sit close together (orthographic neighbours);
    separate detail parts are separated by larger whitespace.  Views are
    unioned when their bbox gap is at most ``max(48px, 0.30 * the smaller
    view's larger side)``.  This is a heuristic grouping for the verdict
    path, not proof of part identity: a region containing a
    ``possibly_multi_part_merged`` mega-view, or formed by provisional
    small-gap segmentation, is ``low_confidence`` with the reason named.
    Returns [{part_index, view_indices, bbox, confidence,
    low_confidence, reasons}] in reading order of first view.
    """
    views = list(views or [])
    if not views:
        return []
    parent = list(range(len(views)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            a, b = views[i]["bbox"], views[j]["bbox"]
            smaller = min(max(a[2] - a[0], a[3] - a[1]),
                          max(b[2] - b[0], b[3] - b[1]))
            if _bbox_gap(a, b) <= max(48.0, 0.30 * smaller):
                parent[find(j)] = find(i)
    groups: Dict[int, List[int]] = {}
    for i in range(len(views)):
        groups.setdefault(find(i), []).append(i)

    regions: List[Dict[str, Any]] = []
    for members in sorted(groups.values(), key=lambda ms: ms[0]):
        boxes = [views[i]["bbox"] for i in members]
        bbox = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes)]
        reasons: List[str] = []
        low = False
        if any(views[i].get("possibly_multi_part_merged") for i in members):
            low = True
            reasons.append("contains a possibly-multi-part merged "
                           "mega-view; parts inside it are not isolated")
        if any(views[i].get("segmentation_method") == "small_gap_retry"
               for i in members):
            low = True
            reasons.append("view boundaries from provisional small-gap "
                           "re-segmentation")
        if any(views[i].get("low_confidence") for i in members):
            low = True
            reasons.append("contains a low-confidence view region")
        confidence = min(float(views[i].get("confidence", 0.5))
                         for i in members)
        if low:
            confidence = min(confidence, 0.50)
        regions.append({
            "part_index": len(regions),
            "view_indices": [int(views[i].get("view_index", i))
                             for i in members],
            "bbox": [int(v) for v in bbox],
            "confidence": round(confidence, 3),
            "low_confidence": bool(low),
            "reasons": reasons,
        })
    return regions


def raster_verdict_input(parse_result: Dict[str, Any]) -> Dict[str, Any]:
    """Package a ``parse_raster_dimensions`` result for the verdict path.

    Per view: its bound dimensions (each with binding + pairing confidence
    and a strict ``usable_for_verdict`` flag), its per-view scale, its part
    region, and named reasons when the view is not verdict-usable.  A
    dimension is usable only when binding and pairing are both confident,
    the reading is unambiguous, and its kind carries a length/diameter/
    radius.  A view is usable only when the view itself is confident, it
    has >=2 usable dimensions, and its scale is consistent (n>=2 within
    the ±0.5% residual gate, no rejected outliers).  ``verdict_ready`` is
    the strict sheet-level flag: exactly one isolated part region, not
    low-confidence, with at least one usable view.  Anything else yields
    ``clarification_reasons`` naming exactly what blocks a verdict — the
    coordinator should surface those as NEEDS CLARIFICATION rather than
    reconstructing from un-isolated multi-part geometry.
    """
    result = parse_result or {}
    dimensions = list(result.get("dimensions") or [])
    views = list(result.get("views") or [])
    pairing = list(result.get("view_pairing") or [])
    scales = list(result.get("per_view_scale") or [])
    if views and not pairing:
        pairing = pair_dimensions_to_views(dimensions, views)
    if views and not scales:
        scales = per_view_scale(dimensions, views, pairing)
    part_regions = isolate_part_regions(views)
    part_of_view: Dict[int, int] = {}
    for region in part_regions:
        for vi in region["view_indices"]:
            part_of_view[vi] = region["part_index"]
    scale_of_view = {int(s.get("view_index", i)): s
                     for i, s in enumerate(scales)}
    pair_of_dim = {int(e.get("dimension_index", i)): e
                   for i, e in enumerate(pairing)}

    view_entries: List[Dict[str, Any]] = []
    n_usable_dims = 0
    for i, view in enumerate(views):
        view_index = int(view.get("view_index", i))
        dim_entries: List[Dict[str, Any]] = []
        for idx, dim in enumerate(dimensions):
            entry = pair_of_dim.get(idx, {})
            if entry.get("view_index") != view_index:
                continue
            reasons = []
            if dim.get("low_confidence"):
                reasons.append("low-confidence dimension binding")
            if entry.get("low_confidence"):
                reasons.append("low-confidence view pairing: "
                               + str(entry.get("reason") or ""))
            if dim.get("ambiguous"):
                reasons.append("ambiguous reading: "
                               + str(dim.get("ambiguity_reason") or ""))
            if dim.get("kind") not in ("linear", "diameter", "radius"):
                reasons.append(f"kind {dim.get('kind')!r} is not a "
                               "verdict length/diameter")
            scale0 = scale_of_view.get(view_index) or {}
            if dim.get("kind") == "linear" and scale0.get("mm_per_px") \
                    and scale0.get("n", 0) >= 3 and dim.get("span_px"):
                implied = float(dim["value_mm_or_raw"]) / float(
                    dim["span_px"])
                deviation = abs(implied - scale0["mm_per_px"]) \
                    / scale0["mm_per_px"]
                if deviation > 0.05:
                    reasons.append(
                        f"implied scale deviates {deviation * 100:.0f}% "
                        "from per-view median (possible OCR misread, "
                        "e.g. Ø read as a digit)")
            usable = not reasons
            n_usable_dims += int(usable)
            dim_entries.append({
                "dimension_index": idx,
                "text": dim.get("text"),
                "value_mm_or_raw": dim.get("value_mm_or_raw"),
                "kind": dim.get("kind"),
                "quantity": dim.get("quantity", 1),
                "unit": dim.get("unit"),
                "span_px": dim.get("span_px"),
                "binding_confidence": dim.get("confidence"),
                "pairing_confidence": entry.get("confidence"),
                "usable_for_verdict": usable,
                "reasons": reasons,
            })
        scale = scale_of_view.get(view_index)
        view_reasons: List[str] = []
        if view.get("low_confidence"):
            view_reasons.append("low-confidence view region")
        if view.get("possibly_multi_part_merged"):
            view_reasons.append("possibly multi-part merged mega-view; "
                                "part isolation not established")
        n_usable = sum(1 for d in dim_entries if d["usable_for_verdict"])
        if n_usable < 2:
            view_reasons.append(f"only {n_usable} usable bound "
                                "dimension(s); >=2 required")
        if not scale or not scale.get("consistent"):
            detail = "; ".join((scale or {}).get("evidence") or []) \
                or "no per-view scale"
            view_reasons.append("per-view scale not consistent: " + detail)
        view_entries.append({
            "view_index": view_index,
            "part_index": part_of_view.get(view_index),
            "bbox": view.get("bbox"),
            "confidence": view.get("confidence"),
            "low_confidence": bool(view.get("low_confidence")),
            "possibly_multi_part_merged": bool(
                view.get("possibly_multi_part_merged")),
            "scale": scale,
            "dimensions": dim_entries,
            "n_dimensions": len(dim_entries),
            "n_usable_dimensions": n_usable,
            "usable_for_verdict": not view_reasons,
            "reasons": view_reasons,
        })

    clarification: List[str] = []
    if not views:
        clarification.append("no raster view regions segmented")
    if len(part_regions) > 1:
        clarification.append(
            f"{len(part_regions)} candidate part regions on one sheet; "
            "select/isolate one part before reconstruction")
    for region in part_regions:
        if region["low_confidence"]:
            clarification.append(
                f"part region {region['part_index']} isolation "
                "low-confidence: " + "; ".join(region["reasons"]))
    if views and not any(v["usable_for_verdict"] for v in view_entries):
        clarification.append("no view has >=2 usable bound dimensions "
                             "with a consistent per-view scale")
    unbound = list(result.get("unbound_tokens") or [])
    if unbound:
        clarification.append(f"{len(unbound)} numeric OCR token(s) could "
                             "not be bound to a dimension line")
    verdict_ready = bool(
        len(part_regions) == 1 and not part_regions[0]["low_confidence"]
        and any(v["usable_for_verdict"] for v in view_entries))
    return {
        "views": view_entries,
        "part_regions": part_regions,
        "unbound_tokens": unbound,
        "sheet": {
            "n_views": len(views),
            "n_part_regions": len(part_regions),
            "n_dimensions": len(dimensions),
            "n_usable_dimensions": n_usable_dims,
            "n_unbound_tokens": len(unbound),
            "multi_part_suspected": bool(
                len(part_regions) > 1
                or any(v.get("possibly_multi_part_merged") for v in views)),
            "isolation_low_confidence": bool(
                any(r["low_confidence"] for r in part_regions)),
        },
        "verdict_ready": verdict_ready,
        "clarification_reasons": clarification,
    }


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def parse_raster_dimensions(
    image_path_or_array: Any,
    ocr_tokens: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Parse dimension lines/arrowheads and bind numeric OCR tokens.

    Returns {dimensions, lines_detected, arrowheads_detected, lines,
    arrowheads, unbound_tokens, evidence, views, view_pairing,
    per_view_scale, part_regions, verdict_input}.  Each dimension:
    {value_mm_or_raw, text, bbox, line_bbox, orientation, confidence,
     low_confidence, low_confidence_reasons, kind, quantity, unit, span_px,
     arrowheads_at_ends, view_index, part_index, pairing_confidence,
     ocr_confidence, ambiguous}.  Tokens may carry ``bbox`` [x0,y0,x1,y1],
    ``bbox_px`` {x,y,w,h} (ocr_engine shape), or ``x``/``y`` centre.
    ``part_regions`` / ``verdict_input`` are the Phase 11 additive keys
    (see ``isolate_part_regions`` / ``raster_verdict_input``).
    """
    evidence: List[str] = []
    empty = {"dimensions": [], "lines_detected": 0, "arrowheads_detected": 0,
             "lines": [], "arrowheads": [], "unbound_tokens": [],
             "evidence": evidence, "views": [], "view_pairing": [],
             "per_view_scale": [], "part_regions": [],
             "verdict_input": None}
    try:
        gray, load_ev = _load_gray(image_path_or_array)
    except Exception as exc:  # numpy/PIL missing etc. — honest empty
        evidence.append(f"imaging stack unavailable: {exc}")
        return empty
    evidence.extend(load_ev)
    if gray is None:
        return empty

    h, w = gray.shape
    ink, bin_ev = _binarize(gray)
    evidence.extend(bin_ev)
    evidence.append(f"image {w}x{h}, ink {float(ink.mean()) * 100:.2f}%")

    min_len = max(40, int(0.04 * max(w, h)))
    if cv2 is not None:
        raw_segs = _lines_cv2(ink, min_len)
        evidence.append(f"lines: cv2 HoughLinesP (min_len {min_len}px)")
    else:
        raw_segs = _lines_runlength(ink, min_len)
        evidence.append(f"lines: numpy run-length H/V detector "
                        f"(min_len {min_len}px); diagonal dimension lines "
                        "not detected without cv2")
    segs = [s for s in _merge_collinear(raw_segs)
            if s["length_px"] >= min_len]

    heads: List[Dict[str, Any]] = []
    if cv2 is not None:
        heads.extend(_arrowheads_cv2(ink, w * h))
    heads.extend(_end_taper_arrowheads(ink, segs))
    heads = _dedupe_heads(heads)
    evidence.append(f"{len(segs)} line segments, {len(heads)} arrowheads")

    dimensions: List[Dict[str, Any]] = []
    unbound: List[Dict[str, Any]] = []
    n_non_numeric = 0
    parsed_tokens: List[Dict[str, Any]] = []
    for tok in ocr_tokens or []:
        if not isinstance(tok, dict):
            n_non_numeric += 1
            continue
        parsed = _parse_token(tok)
        if parsed is None:
            n_non_numeric += 1
            continue
        parsed_tokens.append(parsed)
    # Multi-pass OCR + vector text can report the same token twice at the
    # same place; keep the highest-OCR-confidence copy, count the rest.
    deduped: List[Dict[str, Any]] = []
    n_dupes = 0
    for parsed in parsed_tokens:
        dupe_at = None
        if parsed["bbox"]:
            cx = (parsed["bbox"][0] + parsed["bbox"][2]) / 2.0
            cy = (parsed["bbox"][1] + parsed["bbox"][3]) / 2.0
            for i, kept in enumerate(deduped):
                if kept["kind"] != parsed["kind"] \
                        or kept["value"] != parsed["value"] \
                        or not kept["bbox"]:
                    continue
                kx = (kept["bbox"][0] + kept["bbox"][2]) / 2.0
                ky = (kept["bbox"][1] + kept["bbox"][3]) / 2.0
                if math.hypot(cx - kx, cy - ky) <= 14.0:
                    dupe_at = i
                    break
        if dupe_at is None:
            deduped.append(parsed)
        else:
            n_dupes += 1
            if (parsed.get("ocr_confidence") or 0) > \
                    (deduped[dupe_at].get("ocr_confidence") or 0):
                deduped[dupe_at] = parsed
    if n_dupes:
        evidence.append(f"dropped {n_dupes} duplicate numeric token(s) "
                        "at the same location (kept highest OCR "
                        "confidence)")
    for parsed in deduped:
        if not (0 < parsed["value"] <= MAX_PLAUSIBLE_VALUE):
            unbound.append({**parsed, "reason":
                            f"implausible value {parsed['value']} "
                            f"(> {MAX_PLAUSIBLE_VALUE:g} sanity bound); "
                            "needs clarification, not clamped"})
            continue
        bound = _bind(parsed, segs, heads)
        if bound is None:
            unbound.append({**parsed, "reason":
                            "no dimension line within binding distance"
                            if parsed["bbox"] else "token has no bbox"})
            continue
        seg, conf, perp, runner_up = bound
        reasons: List[str] = []
        if conf < LOW_CONFIDENCE_BAR:
            reasons.append(f"binding confidence {conf:.2f} below "
                           f"{LOW_CONFIDENCE_BAR} bar")
        if perp > 40:
            reasons.append(f"token {perp:.0f}px from dimension line")
        if runner_up >= conf - 0.08 and runner_up >= LOW_CONFIDENCE_BAR:
            reasons.append("near-tie between two plausible dimension "
                           f"lines (scores {conf:.2f} vs {runner_up:.2f})")
            conf = min(conf, 0.50)
        if parsed.get("ambiguous"):
            reasons.append(str(parsed.get("ambiguity_reason")))
        ocr_conf = parsed.get("ocr_confidence")
        if ocr_conf is not None and ocr_conf < 0.60:
            reasons.append(f"OCR confidence {ocr_conf:.2f} is low")
        if parsed.get("bbox_source") == "center_only":
            reasons.append("token geometry is centre-only (no bbox)")
        dimensions.append({
            "value_mm_or_raw": parsed["value"],
            "text": parsed["text"],
            "bbox": parsed["bbox"],
            "line_bbox": [round(v, 1) for v in seg["bbox"]],
            "orientation": seg["orientation"],
            "confidence": round(conf, 3),
            "low_confidence": bool(reasons),
            "low_confidence_reasons": reasons,
            "kind": parsed["kind"],
            "quantity": parsed["quantity"],
            "unit": parsed["unit"],
            "fit": parsed.get("fit"),
            "tolerance": parsed.get("tolerance"),
            "pitch": parsed.get("pitch"),
            "square": bool(parsed.get("square")),
            "ambiguous": bool(parsed.get("ambiguous")),
            "ambiguity_reason": parsed.get("ambiguity_reason"),
            "ocr_confidence": ocr_conf,
            "bbox_source": parsed.get("bbox_source"),
            "span_px": seg["length_px"],
            "arrowheads_at_ends": _heads_at_ends(seg, heads),
            "token_line_distance_px": round(perp, 1),
            "runner_up_binding_score": round(runner_up, 3),
        })
    # Two different values claiming the same dimension line: neither is
    # trustworthy until a human/coordinator resolves the conflict.
    by_line: Dict[Tuple[float, ...], List[Dict[str, Any]]] = {}
    for dim in dimensions:
        by_line.setdefault(tuple(dim["line_bbox"]), []).append(dim)
    for line_dims in by_line.values():
        values = {round(d["value_mm_or_raw"], 3) for d in line_dims}
        if len(line_dims) > 1 and len(values) > 1:
            for dim in line_dims:
                dim["low_confidence"] = True
                dim["low_confidence_reasons"].append(
                    "conflicting values "
                    f"{sorted(values)} bound to the same dimension line")
            evidence.append("conflicting dimension values on one line: "
                            f"{sorted(values)} (all flagged)")
    if n_non_numeric:
        evidence.append(f"ignored {n_non_numeric} non-numeric OCR tokens")
    if unbound:
        evidence.append(f"{len(unbound)} numeric tokens unbound "
                        "(reported, not force-bound)")
    low = sum(1 for d in dimensions if d["low_confidence"])
    if low:
        evidence.append(f"{low} bindings marked low_confidence")

    # Phase 10 (additive): view segmentation + pairing + per-view scale.
    # Failure here must never break the Phase 9 result above.
    views: List[Dict[str, Any]] = []
    view_pairing: List[Dict[str, Any]] = []
    view_scales: List[Dict[str, Any]] = []
    part_regions: List[Dict[str, Any]] = []
    try:
        views = segment_raster_views(ink)
        view_pairing = pair_dimensions_to_views(dimensions, views)
        view_scales = per_view_scale(dimensions, views, view_pairing)
        part_regions = isolate_part_regions(views)
        part_of_view = {vi: region["part_index"]
                        for region in part_regions
                        for vi in region["view_indices"]}
        for dim, entry in zip(dimensions, view_pairing):
            dim["view_index"] = entry["view_index"]
            dim["part_index"] = part_of_view.get(entry["view_index"])
            dim["pairing_confidence"] = entry["confidence"]
            dim["pairing_low_confidence"] = entry["low_confidence"]
        evidence.append(f"{len(views)} raster view region(s) segmented; "
                        f"{sum(1 for s in view_scales if s['low_confidence'])}"
                        f"/{len(view_scales)} per-view scale(s) "
                        "low_confidence")
    except Exception as exc:
        evidence.append(f"view segmentation/pairing failed: {exc}")
        for dim in dimensions:
            dim.setdefault("view_index", None)
            dim.setdefault("part_index", None)
            dim.setdefault("pairing_confidence", None)
            dim.setdefault("pairing_low_confidence", True)

    result = {"dimensions": dimensions,
            "lines_detected": len(segs),
            "arrowheads_detected": len(heads),
            "lines": segs, "arrowheads": heads,
            "unbound_tokens": unbound, "evidence": evidence,
            "views": views, "view_pairing": view_pairing,
            "per_view_scale": view_scales,
            "part_regions": part_regions}
    try:
        result["verdict_input"] = raster_verdict_input(result)
    except Exception as exc:
        evidence.append(f"verdict-input packaging failed: {exc}")
        result["verdict_input"] = None
    return result


def calibrate_scale(
    dimensions: Sequence[Dict[str, Any]],
    envelope_px: Any = None,
) -> Dict[str, Any]:
    """mm-per-pixel from bound dimensions, with a ±0.5% residual gate.

    Candidates are value/span_px per dimension (diameter/radius excluded —
    their line span is a leader, not the measured span).  ``envelope_px``
    may be a float (envelope width px), (w, h), a bbox, or
    {"width_px":..,"width_mm":..} / {"px":..,"mm":..}; a mm-bearing envelope
    contributes one more candidate, a px-only envelope is reported as an
    estimated envelope size in mm for the caller's CHECK_A.
    Returns {mm_per_px, residual, residual_pct, flagged, consistent, n,
    candidates, envelope_mm_estimate, evidence}.  mm_per_px is None when no
    usable dimension exists — never guessed.
    """
    evidence: List[str] = []
    candidates: List[float] = []
    for d in dimensions or []:
        if d.get("kind") in ("diameter", "radius", "angle", "chamfer",
                             "thread") or d.get("ambiguous"):
            continue
        value = d.get("value_mm_or_raw", d.get("value_mm", d.get("value")))
        span = d.get("span_px") or d.get("length_px")
        if span is None and d.get("line_bbox"):
            lb = d["line_bbox"]
            span = math.hypot(lb[2] - lb[0], lb[3] - lb[1])
        try:
            value, span = float(value), float(span)
        except (TypeError, ValueError):
            continue
        if value > 0 and span > 0:
            candidates.append(value / span)

    envelope_w_px: Optional[float] = None
    if isinstance(envelope_px, dict):
        px = envelope_px.get("width_px", envelope_px.get("px"))
        mm = envelope_px.get("width_mm", envelope_px.get("mm"))
        if px:
            envelope_w_px = float(px)
            if mm:
                candidates.append(float(mm) / float(px))
                evidence.append("envelope contributed a scale candidate")
    elif isinstance(envelope_px, (list, tuple)):
        vals = [float(v) for v in envelope_px]
        envelope_w_px = (vals[2] - vals[0]) if len(vals) == 4 else vals[0]
    elif envelope_px:
        envelope_w_px = float(envelope_px)

    if not candidates:
        return {"mm_per_px": None, "residual": None, "residual_pct": None,
                "flagged": True, "consistent": False, "n": 0,
                "candidates": [], "envelope_mm_estimate": None,
                "evidence": evidence + ["no usable linear dimensions; "
                                        "scale not guessed"]}
    ordered = sorted(candidates)
    mid = len(ordered) // 2
    median = (ordered[mid] if len(ordered) % 2
              else 0.5 * (ordered[mid - 1] + ordered[mid]))
    residual = max(abs(c - median) / median for c in candidates)
    flagged = residual > SCALE_RESIDUAL_MAX
    if len(candidates) == 1:
        evidence.append("single-dimension calibration: residual is 0 by "
                        "construction and proves nothing; treat as "
                        "unverified until a second dimension agrees")
    if flagged:
        evidence.append(f"scale residual {residual * 100:.2f}% exceeds "
                        "±0.5% gate; dimensions disagree on scale")
    return {
        "mm_per_px": median,
        "residual": residual,
        "residual_pct": round(residual * 100, 4),
        "flagged": bool(flagged),
        "consistent": bool(not flagged and len(candidates) >= 2),
        "n": len(candidates),
        "candidates": [round(c, 6) for c in candidates],
        "envelope_mm_estimate": (round(envelope_w_px * median, 3)
                                 if envelope_w_px else None),
        "evidence": evidence,
    }
