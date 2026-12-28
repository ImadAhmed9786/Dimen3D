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

_TOKEN_RE = re.compile(
    r"^\s*(?:(\d+)\s*[x×X]\s*)?"                # quantity, e.g. 4x
    r"(Ø|ø|∅|⌀|DIA\.?|R)?\s*"                  # diameter / radius prefix
    r"(\d+(?:[.,]\d+)?|\.\d+)"                  # the number itself
    r"\s*(mm|cm|in|inch|\")?\s*$", re.IGNORECASE)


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
def _parse_token(tok: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    text = str(tok.get("text") or "").strip()
    m = _TOKEN_RE.match(text)
    if not m:
        return None
    qty, prefix, number, unit = m.groups()
    value = float(number.replace(",", "."))
    kind = "linear"
    if prefix:
        kind = "radius" if prefix.upper() == "R" else "diameter"
    bbox = tok.get("bbox")
    try:
        bbox = [float(v) for v in bbox] if bbox is not None else None
        if bbox is not None and len(bbox) != 4:
            bbox = None
    except (TypeError, ValueError):
        bbox = None
    return {"text": text, "value": value, "kind": kind,
            "quantity": int(qty) if qty else 1,
            "unit": unit.lower() if unit else None, "bbox": bbox}


def _bind(token, segs, heads) -> Optional[Tuple[Dict[str, Any], float, float]]:
    """Best (segment, confidence, perp_distance) for a token, or None."""
    if token["bbox"] is None:
        return None
    x0, y0, x1, y1 = token["bbox"]
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    tok_h = max(8.0, y1 - y0)
    max_dist = max(70.0, 4.0 * tok_h)
    best = None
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
        if best is None or score > best[1]:
            best = (s, min(0.98, score), perp)
    return best


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def parse_raster_dimensions(
    image_path_or_array: Any,
    ocr_tokens: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Parse dimension lines/arrowheads and bind numeric OCR tokens.

    Returns {dimensions, lines_detected, arrowheads_detected, lines,
    arrowheads, unbound_tokens, evidence}.  Each dimension:
    {value_mm_or_raw, text, bbox, line_bbox, orientation, confidence,
     low_confidence, kind, quantity, unit, span_px, arrowheads_at_ends}.
    """
    evidence: List[str] = []
    empty = {"dimensions": [], "lines_detected": 0, "arrowheads_detected": 0,
             "lines": [], "arrowheads": [], "unbound_tokens": [],
             "evidence": evidence}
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
    for tok in ocr_tokens or []:
        if not isinstance(tok, dict):
            n_non_numeric += 1
            continue
        parsed = _parse_token(tok)
        if parsed is None:
            n_non_numeric += 1
            continue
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
        seg, conf, perp = bound
        dimensions.append({
            "value_mm_or_raw": parsed["value"],
            "text": parsed["text"],
            "bbox": parsed["bbox"],
            "line_bbox": [round(v, 1) for v in seg["bbox"]],
            "orientation": seg["orientation"],
            "confidence": round(conf, 3),
            "low_confidence": bool(conf < LOW_CONFIDENCE_BAR or perp > 40),
            "kind": parsed["kind"],
            "quantity": parsed["quantity"],
            "unit": parsed["unit"],
            "span_px": seg["length_px"],
            "arrowheads_at_ends": _heads_at_ends(seg, heads),
            "token_line_distance_px": round(perp, 1),
        })
    if n_non_numeric:
        evidence.append(f"ignored {n_non_numeric} non-numeric OCR tokens")
    if unbound:
        evidence.append(f"{len(unbound)} numeric tokens unbound "
                        "(reported, not force-bound)")
    low = sum(1 for d in dimensions if d["low_confidence"])
    if low:
        evidence.append(f"{low} bindings marked low_confidence")

    return {"dimensions": dimensions,
            "lines_detected": len(segs),
            "arrowheads_detected": len(heads),
            "lines": segs, "arrowheads": heads,
            "unbound_tokens": unbound, "evidence": evidence}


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
        if d.get("kind") in ("diameter", "radius"):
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
