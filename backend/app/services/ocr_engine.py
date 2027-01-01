"""Offline multi-angle OCR (RapidOCR + optional Tesseract) & engineering dimension parser."""
from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from app.config import _find_tesseract

logger = logging.getLogger(__name__)

_RAPID_OCR_INSTANCE = None


class _MemoizedRapidOCR:
    """Content-hash memoization of RapidOCR engine calls (Phase 18).

    The pipeline OCRs byte-identical crops more than once per analyze
    (duplicate vector-dim parse) and repeats title-block/label crops
    across pages of a pack.  Identical input image + kwargs returns a
    deep copy of the identical engine output — downstream candidates,
    confidences and verdicts cannot change (exact-output equality
    proven in Phase 18 scratch prototype on a dev sheet + synthetic).
    Bounded LRU; images themselves are never stored, only hashes and
    the small text-box result lists.
    """

    _MAX_ENTRIES = 512

    def __init__(self, engine):
        self._engine = engine
        self._cache: Dict[Any, Any] = {}
        self._order: List[Any] = []
        import threading
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def __call__(self, image, **kwargs):
        import copy
        import hashlib
        try:
            arr = np.asarray(image)
            key = (arr.shape, str(arr.dtype),
                   hashlib.sha256(arr.tobytes()).hexdigest(),
                   tuple(sorted(kwargs.items())))
        except Exception:
            return self._engine(image, **kwargs)
        with self._lock:
            if key in self._cache:
                self.hits += 1
                self._order.remove(key)
                self._order.append(key)
                return copy.deepcopy(self._cache[key])
        result = self._engine(image, **kwargs)
        with self._lock:
            self.misses += 1
            self._cache[key] = copy.deepcopy(result)
            self._order.append(key)
            while len(self._order) > self._MAX_ENTRIES:
                self._cache.pop(self._order.pop(0), None)
        return result


def _get_rapid_ocr():
    global _RAPID_OCR_INSTANCE
    if _RAPID_OCR_INSTANCE is False:
        return None
    if _RAPID_OCR_INSTANCE is not None:
        return _RAPID_OCR_INSTANCE
    try:
        from rapidocr_onnxruntime import RapidOCR
        _RAPID_OCR_INSTANCE = _MemoizedRapidOCR(RapidOCR())
        logger.info("RapidOCR offline engine initialized.")
        return _RAPID_OCR_INSTANCE
    except Exception as exc:
        logger.warning("RapidOCR unavailable: %s", exc)
        _RAPID_OCR_INSTANCE = False
        return None


# Compiled patterns for mechanical engineering callouts
_PATTERNS = [
    # Diameter: "2-Ø10", "4×Ø10", "2-010", "Ø18", "DIA 12", "∅16 ±0.1"
    (
        "diameter",
        re.compile(
            r"(?:(\d+)\s*[-x×X]\s*)?(?:[Ø∅ø]|DIA\.?|DIAMETER)\s*(\d+(?:\.\d+)?)\s*(mm|in|\"|inch|inches)?\s*([±+\-]\s*\d+(?:\.\d+)?)?",
            re.IGNORECASE,
        ),
    ),
    # Radius / Fillet: "2-R15", "R5", "R25", "R34", "R15", "RAD 6"
    (
        "radius",
        re.compile(
            r"(?:(\d+)\s*[-x×X]\s*)?(?:R|RAD\.?|RADIUS)\s*(\d+(?:\.\d+)?)\s*(mm|in|\")?\s*([±+\-]\s*\d+(?:\.\d+)?)?",
            re.IGNORECASE,
        ),
    ),
    # Chamfer: "C2", "2×45°", "CHAMFER 1.5"
    (
        "chamfer",
        re.compile(
            r"(?:C\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*[x×X]\s*45\s*°|CHAMFER\s*(\d+(?:\.\d+)?))",
            re.IGNORECASE,
        ),
    ),
    # Thread callout: "M8", "M10x1.5"
    (
        "thread",
        re.compile(r"\bM(\d+(?:\.\d+)?)(?:\s*[x×X]\s*(\d+(?:\.\d+)?))?\b"),
    ),
    # Angle: "45°", "60 deg"
    (
        "angle",
        re.compile(r"(\d+(?:\.\d+)?)\s*(?:°|deg\.?|degrees?)", re.IGNORECASE),
    ),
    # Explicit linear with units: "120 mm", "4.5 in"
    (
        "linear_unit",
        re.compile(r"(\d+(?:\.\d+)?)\s*(mm|in|\"|inch|inches)\s*([±+\-]\s*\d+(?:\.\d+)?)?", re.IGNORECASE),
    ),
    # Standalone numeric dimension: "108", "52", "76", "34", "22"
    (
        "number",
        re.compile(r"^(\d+(?:\.\d+)?)\s*([±+\-]\s*\d+(?:\.\d+)?)?$"),
    ),
]


def _normalize_unit(raw: Optional[str], default_unit: str = "mm") -> str:
    if not raw:
        return default_unit
    u = raw.strip().lower()
    if u in ("in", '"', "inch", "inches"):
        return "in"
    if u == "mm":
        return "mm"
    return default_unit


def _rotate_image_bound(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image without cropping corners, filling background with white."""
    import cv2

    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    nw = int(h * sin + w * cos)
    nh = int(h * cos + w * sin)
    M[0, 2] += (nw / 2.0) - center[0]
    M[1, 2] += (nh / 2.0) - center[1]
    return cv2.warpAffine(img, M, (nw, nh), borderValue=(255, 255, 255))


# ---------------------------------------------------------------------------
# Phase 17: multi-scale merge + Ø-prefix glyph recovery
#
# Outline-text sheets (dimension text drawn as vector outlines, no text
# layer) OCR badly at the downscaled working size: the Ø glyph is
# dropped or fused (Ø70-0.1 -> "700.1", Ø55H12 -> "2IHSS").  A second
# pass at ~2x the working long side (real source pixels when available,
# cubic upscale otherwise) recovers the structured reading; the merge
# below then prefers a structured parse (fit / tolerance / Ø) over a
# plain or mangled reading of the *same* glyph box.  Runtime is
# bounded: at most two extra passes (0 deg + 90 deg), each capped at
# 2x the working long side (<=3600 px normal, <=2800 px fast mode),
# and only for large images (long side >= 1000 px; smaller images are
# already upscaled into the working image).
# ---------------------------------------------------------------------------

HIRES_MIN_LONG_SIDE = 1000
HIRES_FACTOR = 2.0
# A structured reading may only displace another reading of the same
# box at/above the project bind gate; below it both are kept so the
# ambiguity surfaces as NEEDS CLARIFICATION instead of a silent pick.
MERGE_STRUCTURED_MIN_CONFIDENCE = 0.80
MERGE_RIVAL_MIN_MARGIN = 0.10


def _structured_score(text: str) -> int:
    """3 = structured dimension (Ø/fit/tolerance/radius/thread/depth),
    2 = angle, 1 = plain number/symbol, 0 = digit-bearing but
    unparseable (mangled), -1 = prose (never merged away)."""
    t = (text or "").strip()
    if not any(c.isdigit() for c in t):
        return -1
    try:
        from app.services.glyph_label_ocr import parse_glyph_label
        parsed = parse_glyph_label(t)
    except Exception:  # pragma: no cover - import environment
        parsed = None
    if parsed is None:
        return 0
    if parsed.get("fit") or parsed.get("tolerance") is not None \
            or parsed.get("tolerance_plus") is not None \
            or parsed.get("depth") is not None \
            or parsed.get("kind") in ("diameter", "fit_dimension",
                                      "radius", "thread", "depth"):
        return 3
    if parsed.get("kind") == "angle":
        return 2
    return 1


def _det_rect(det: Dict[str, Any]):
    bb = det.get("bbox_px") or {}
    try:
        x, y = float(bb["x"]), float(bb["y"])
        return x, y, x + float(bb["w"]), y + float(bb["h"])
    except (KeyError, TypeError, ValueError):
        return None


def _rects_overlap(a, b) -> bool:
    """Same-glyph test: IoU >= 0.20, or one box mostly inside the
    other with comparable area (area ratio <= 5 keeps a small token
    inside a long prose line from counting as the same glyph)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return False
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    iou = inter / (area_a + area_b - inter)
    return iou >= 0.20 or (inter >= 0.55 * min(area_a, area_b)
                           and max(area_a, area_b) / min(area_a, area_b) <= 5.0)


def merge_ocr_detections(detections: List[Dict[str, Any]]
                         ) -> List[Dict[str, Any]]:
    """Dedupe overlapping OCR readings of the same glyph box.

    Rules (false positive worse than a miss):
      - identical text, overlapping: keep the higher confidence;
      - structured (score 3/2) vs plain/mangled at the same box: the
        structured reading wins only at confidence >= 0.80
        (``700.1`` vs ``70-0.1`` -> ``70-0.1``); below the gate both
        survive so downstream sees the ambiguity;
      - equal structure, distinct text: higher confidence wins only
        with a >= 0.10 margin at >= 0.80, else both survive;
      - prose tokens and non-overlapping tokens (including repeated
        identical dimensions at different locations) always survive.
    Input order is preserved for survivors.  Detections without
    a bbox are never merged.
    """
    # Priority order: structured/high-confidence readings claim their
    # glyph box first, so a mangled reading added by an earlier pass
    # cannot survive merely because it was seen first.  Survivors are
    # restored to input order at the end.
    order = sorted(range(len(detections)),
                   key=lambda i: (-_structured_score(
                       str(detections[i].get("text", ""))),
                       -float(detections[i].get("confidence") or 0.0), i))
    kept_idx: List[int] = []
    for idx in order:
        det = detections[idx]
        rect = _det_rect(det)
        if rect is None:
            kept_idx.append(idx)
            continue
        norm = re.sub(r"\s+", "", str(det.get("text", ""))).upper()
        score = _structured_score(str(det.get("text", "")))
        conf = float(det.get("confidence") or 0.0)
        placed = False
        for kidx in kept_idx:
            other = detections[kidx]
            orect = _det_rect(other)
            if orect is None or not _rects_overlap(rect, orect):
                continue
            onorm = re.sub(r"\s+", "", str(other.get("text", ""))).upper()
            oconf = float(other.get("confidence") or 0.0)
            if norm == onorm:
                placed = True  # higher/equal confidence already kept
                break
            oscore = _structured_score(str(other.get("text", "")))
            if score < 0 or oscore < 0:
                # Prose never displaces a dimension, but near-identical
                # prose readings of one box (multi-scale duplicates)
                # keep only the higher-confidence one.
                if score < 0 and oscore < 0:
                    import difflib
                    a = re.sub(r"[^A-Z0-9]", "", norm)
                    b = re.sub(r"[^A-Z0-9]", "", onorm)
                    if a and b and difflib.SequenceMatcher(
                            None, a, b).ratio() >= 0.75:
                        placed = True
                        break
                continue
            if score != oscore:
                winner_conf = conf if score > oscore else oconf
                if winner_conf >= MERGE_STRUCTURED_MIN_CONFIDENCE:
                    placed = True
                    break
                continue  # low-confidence structure: keep both
            # Same nominal/fit/tolerance, one Ø-claimed and one merely
            # a diameter candidate: the evidence-backed Ø reading is
            # strictly more specific, not a rival value.
            try:
                from app.services.glyph_label_ocr import parse_glyph_label
                pa = parse_glyph_label(str(det.get("text", "")))
                pb = parse_glyph_label(str(other.get("text", "")))
            except Exception:
                pa = pb = None
            if pa and pb and pa.get("value") is not None \
                    and pa.get("value") == pb.get("value") \
                    and pa.get("fit") == pb.get("fit") \
                    and pa.get("tolerance_plus") == pb.get("tolerance_plus") \
                    and pa.get("tolerance_minus") == pb.get("tolerance_minus") \
                    and bool(pa.get("is_diameter")) != bool(pb.get("is_diameter")):
                dia_conf = conf if pa.get("is_diameter") else oconf
                if dia_conf >= MERGE_STRUCTURED_MIN_CONFIDENCE:
                    # Priority order keeps the higher-confidence first;
                    # if the candidate was kept first, swap it out.
                    if pb.get("is_diameter"):
                        placed = True
                    else:
                        kept_idx.remove(kidx)
                        kept_idx.append(idx)
                        placed = True
                    break
            # Equal structure, rival readings of one glyph.
            if abs(conf - oconf) >= MERGE_RIVAL_MIN_MARGIN \
                    and max(conf, oconf) >= MERGE_STRUCTURED_MIN_CONFIDENCE:
                placed = True
                break
        if not placed:
            kept_idx.append(idx)
    return [detections[i] for i in sorted(kept_idx)]

def detect_diameter_prefix(image: np.ndarray, box: Any) -> Optional[Dict[str, Any]]:
    """Geometric Ø-prefix evidence immediately left of / inside the
    left edge of a horizontal OCR box, or None.

    The Ø glyph is often inside the detector box but dropped by the
    recognizer, or just outside it.  A candidate component must be
    ring-shaped (ink at all four edge midpoints -- rejects ``7``/``1``),
    carry a steep diagonal slash through its centre (rejects ``0``/``O``
    /``8``), be text-height sized, vertically centred on the token, and
    separated from the first digit component by a clear gap (rejects
    a leading digit of the number itself).  Every guard must pass;
    a miss simply leaves the token a diameter *candidate*.
    """
    import cv2

    try:
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
    except (TypeError, IndexError, ValueError):
        return None
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    th, tw = y1 - y0, x1 - x0
    if th < 14 or tw < 0.8 * th:
        return None  # too small, or vertical token in this pass image
    img_h, img_w = image.shape[:2]
    sx0 = max(0, int(x0 - 1.6 * th))
    sx1 = min(img_w, int(x1))
    sy0 = max(0, int(y0 - 0.4 * th))
    sy1 = min(img_h, int(y1 + 0.4 * th))
    if sx1 - sx0 < 10 or sy1 - sy0 < 10:
        return None
    crop = image[sy0:sy1, sx0:sx1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, bw = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    n, labels, stats, _cent = cv2.connectedComponentsWithStats(bw, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area >= 8 and h >= 0.45 * th:
            comps.append((x, y, w, h, area, i))
    comps.sort(key=lambda c: c[0])
    # Detector boxes pad text height variably (fit labels especially),
    # so normalise glyph size by the token's own digit-component
    # height when available, floored at 0.7x box height.
    digit_h = [c[3] for c in comps
               if x0 <= sx0 + c[0] + c[2] / 2.0 <= x1
               and 0.4 * th <= c[3] <= 1.2 * th]
    ref_h = float(np.median(digit_h)) if digit_h else th
    ref_h = min(th, max(0.7 * th, ref_h))
    cy_text = (y0 + y1) / 2.0 - sy0
    for pos, (x, y, w, h, area, label) in enumerate(comps):
        # Prefix zone: component centre left of / at the box left edge
        # (inside-box Ø) or wholly left of the box.
        if sx0 + x + w / 2.0 > x0 + 0.55 * th:
            continue
        if not (0.28 * ref_h <= w <= 1.0 * ref_h
                and 0.60 * ref_h <= h <= 1.60 * ref_h):
            continue
        if abs((y + h / 2.0) - cy_text) > 0.40 * ref_h:
            continue
        if not (0.15 <= area / float(w * h) <= 0.65):
            continue
        # Clear gap to the next glyph component (the first digit).
        nxt = next((c for c in comps[pos + 1:] if c[0] >= x + w), None)
        if nxt is None or (nxt[0] - (x + w)) < 0.22 * ref_h:
            continue
        mask = (labels[y:y + h, x:x + w] == label)
        # Ring evidence: ink at left/right edge mid-height and at
        # top/bottom edge mid-width.
        mid_y = mask[int(0.3 * h):int(0.7 * h) + 1, :]
        mid_x = mask[:, int(0.3 * w):int(0.7 * w) + 1]
        if not (mid_y[:, :max(1, int(0.25 * w))].any()
                and mid_y[:, -max(1, int(0.25 * w)):].any()
                and mid_x[:max(1, int(0.25 * h)), :].any()
                and mid_x[-max(1, int(0.25 * h)):, :].any()):
            continue
        # Slash evidence: steep Hough segment through the centre, at
        # least 70% of glyph height (Hough fragments the thin slash;
        # ring+gap guards carry the rest).
        mask_u8 = np.where(labels == label, 255, 0).astype(np.uint8)
        lines = cv2.HoughLinesP(mask_u8, 1, np.pi / 180,
                                threshold=max(6, int(0.35 * h)),
                                minLineLength=int(0.5 * h), maxLineGap=3)
        slash = None
        if lines is not None:
            cx, cy = x + w / 2.0, y + h / 2.0
            for lx0, ly0, lx1, ly1 in lines[:, 0]:
                dx, dy = float(lx1 - lx0), float(ly1 - ly0)
                length = (dx * dx + dy * dy) ** 0.5
                if length < 0.70 * h:
                    continue
                angle = abs(np.degrees(np.arctan2(dy, dx)))
                if not (45.0 <= angle <= 85.0):
                    continue
                dist = abs(dy * cx - dx * cy + lx1 * ly0 - ly1 * lx0) / length
                if dist <= 0.22 * w:
                    slash = {"slash_len_ratio": round(length / h, 2),
                             "slash_angle_deg": round(float(angle), 1)}
                    break
        if slash is None:
            continue
        return {"evidence": "diameter_glyph_geometry",
                "glyph_w_ratio": round(w / ref_h, 2),
                "glyph_h_ratio": round(h / ref_h, 2),
                "gap_ratio": round((nxt[0] - (x + w)) / ref_h, 2), **slash}
    return None


def _maybe_prefix_diameter(image: np.ndarray, box: Any, text: str,
                           confidence: float):
    """Prepend Ø when glyph geometry proves it; else return text as-is.

    Only for confident (>= 0.80) numeric/fit/tolerance tokens that do
    not already claim a kind (diameter/thread/radius/angle/depth).
    """
    t = (text or "").strip()
    if confidence < MERGE_STRUCTURED_MIN_CONFIDENCE or not t \
            or t[0] in "Ø∅øΦφ⌀":
        return text, None
    try:
        from app.services.glyph_label_ocr import parse_glyph_label
        parsed = parse_glyph_label(t)
    except Exception:  # pragma: no cover - import environment
        return text, None
    if not parsed or parsed.get("value") is None \
            or parsed.get("kind") not in ("linear", "fit_dimension"):
        return text, None
    evidence = detect_diameter_prefix(image, box)
    if evidence is None:
        return text, None
    return "Ø" + re.sub(r"\s+", "", t), evidence


def _ocr_with_rapidocr(image_path: Path, fast_mode: bool = False) -> List[Dict[str, Any]]:
    """Run offline RapidOCR across orientations.

    fast_mode=True (used for multi-page PDF batch breakdown): downscales to max 1400 px and runs
    0° + 90° passes only (skips heavy ±38° diagonal warps) for ~4x–6x faster throughput on CPU.
    """
    engine = _get_rapid_ocr()
    if engine is None:
        return []

    import cv2

    img = cv2.imread(str(image_path))
    if img is None:
        return []

    results: List[Dict[str, Any]] = []
    seen_tokens: set[str] = set()
    orig_h, orig_w = img.shape[:2]
    max_ocr_dim = 1400.0 if fast_mode else 1800.0
    if max(orig_h, orig_w) < 600:
        scale = min(3.0, 900.0 / float(max(orig_h, orig_w, 1)))
        work = cv2.resize(img, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_CUBIC)
    elif max(orig_h, orig_w) > max_ocr_dim:
        scale = max_ocr_dim / float(max(orig_h, orig_w))
        work = cv2.resize(img, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        work = img
    inv_scale = 1.0 / scale
    h, w = work.shape[:2]
    # Prepare an optional HSV-darkened copy (blackens saturated green/red/blue CAD annotations) for a
    # supplementary pass ONLY — keeping `work` untouched avoids merging digits into green extension lines!
    color_boost_work = None
    try:
        hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        colored_ink = (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 75)
        if int(np.count_nonzero(colored_ink)) >= 120:
            color_boost_work = work.copy()
            color_boost_work[colored_ink] = (0, 0, 0)
        g_chk = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        if float(np.std(g_chk)) < 32.0:
            clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
            g_enh = clahe.apply(g_chk)
            work = cv2.cvtColor(g_enh, cv2.COLOR_GRAY2BGR)
    except Exception:
        pass

    def _add(
        txt: str,
        x: float,
        y: float,
        score: float,
        layer: str,
        check_bounds: bool = True,
        bbox_px: Optional[Dict[str, int]] = None,
        diameter_prefix: Optional[Dict[str, Any]] = None,
    ) -> None:
        norm = txt.replace(" ", "").upper()
        if not norm:
            return
        if check_bounds and (y < h * 0.06 or y > h * 0.90):
            return
        # Phase 17: bbox detections dedupe spatially in
        # merge_ocr_detections (repeated identical dims at distinct
        # locations are real); only bbox-less diagonal readings keep
        # the legacy global text guard.
        if bbox_px is None and norm in seen_tokens:
            return
        seen_tokens.add(norm)
        rec: Dict[str, Any] = {
            "text": txt,
            "x": int(round(x * inv_scale)),
            "y": int(round(y * inv_scale)),
            "confidence": round(score, 2),
            "layer": layer,
        }
        if diameter_prefix:
            rec["diameter_prefix"] = diameter_prefix
        if bbox_px:
            rec["bbox_px"] = {
                "x": int(round(bbox_px["x"] * inv_scale)),
                "y": int(round(bbox_px["y"] * inv_scale)),
                "w": max(8, int(round(bbox_px["w"] * inv_scale))),
                "h": max(8, int(round(bbox_px["h"] * inv_scale))),
            }
        results.append(rec)

    def _box_to_rect(box: Any, div_scale: float = 1.0) -> Dict[str, int]:
        xs = [float(p[0]) / div_scale for p in box]
        ys = [float(p[1]) / div_scale for p in box]
        x0, y0 = min(xs), min(ys)
        return {"x": int(round(x0)), "y": int(round(y0)), "w": max(8, int(round(max(xs) - x0))), "h": max(8, int(round(max(ys) - y0)))}

    # Pass 1: 0° upright (use_cls=False skips redundant direction-classifier model — ~2x faster!)
    try:
        res0, _ = engine(work, use_cls=False)
        if res0:
            for item in res0:
                box, txt, score = item[0], str(item[1]).strip(), float(item[2])
                min_s = 0.35 if re.search(r"\d", txt) else 0.45
                if txt and score >= min_s:
                    txt, evidence = _maybe_prefix_diameter(work, box, txt, score)
                    cx = sum(p[0] for p in box) / 4.0
                    cy = sum(p[1] for p in box) / 4.0
                    _add(txt, cx, cy, score, "rapidocr_0", check_bounds=True, bbox_px=_box_to_rect(box), diameter_prefix=evidence)
    except Exception as exc:
        logger.warning("RapidOCR pass 0 failed: %s", exc)

    # Supplementary pass on HSV-darkened colored CAD annotations (never loses original upright readings!)
    if color_boost_work is not None and not fast_mode:
        try:
            res_cb, _ = engine(color_boost_work, use_cls=False)
            if res_cb:
                for item in res_cb:
                    box, txt, score = item[0], str(item[1]).strip(), float(item[2])
                    if txt and score >= 0.40 and re.search(r"\d", txt):
                        cx = sum(p[0] for p in box) / 4.0
                        cy = sum(p[1] for p in box) / 4.0
                        _add(txt, cx, cy, score, "rapidocr_color", check_bounds=True, bbox_px=_box_to_rect(box))
        except Exception as exc:
            logger.warning("RapidOCR color-boost pass failed: %s", exc)

    # Phase 17 hi-res passes (large images only, bounded: two passes,
    # long side capped at HIRES_FACTOR x working long side).  Prefer
    # real source pixels over interpolating the downscaled work image;
    # fall back to a cubic 2x upscale of work when the source itself
    # is not much larger than work.  Coordinates are mapped back into
    # work space, so _add's inv_scale yields original-image coords.
    if max(orig_h, orig_w) >= HIRES_MIN_LONG_SIDE:
        try:
            hi_cap = HIRES_FACTOR * max_ocr_dim
            if max(orig_h, orig_w) >= 1.4 * max(h, w):
                if max(orig_h, orig_w) > hi_cap:
                    hs = hi_cap / float(max(orig_h, orig_w))
                    hi = cv2.resize(img, (int(orig_w * hs), int(orig_h * hs)),
                                    interpolation=cv2.INTER_AREA)
                else:
                    hi = img
            else:
                hi = cv2.resize(work, (int(w * HIRES_FACTOR),
                                       int(h * HIRES_FACTOR)),
                                interpolation=cv2.INTER_CUBIC)
            hi_h, hi_w = hi.shape[:2]
            hi_sx, hi_sy = hi_w / float(w), hi_h / float(h)
            # Hi-res 0 deg.
            res_hi, _ = engine(hi, use_cls=False)
            for item in res_hi or []:
                box, txt, score = item[0], str(item[1]).strip(), float(item[2])
                min_s = 0.35 if re.search(r"\d", txt) else 0.45
                if not txt or score < min_s:
                    continue
                txt, evidence = _maybe_prefix_diameter(hi, box, txt, score)
                wbox = [(float(p[0]) / hi_sx, float(p[1]) / hi_sy)
                        for p in box]
                _add(txt, sum(p[0] for p in wbox) / 4.0,
                     sum(p[1] for p in wbox) / 4.0, score,
                     "rapidocr_hi0", check_bounds=True,
                     bbox_px=_box_to_rect(wbox), diameter_prefix=evidence)
            # Hi-res 90 deg CW (vertical dimension labels read upright).
            hi_rot = cv2.rotate(hi, cv2.ROTATE_90_CLOCKWISE)
            res_hi90, _ = engine(hi_rot, use_cls=False)
            for item in res_hi90 or []:
                box, txt, score = item[0], str(item[1]).strip(), float(item[2])
                if not txt or score < 0.55 or not re.search(r"\d", txt) \
                        or _structured_score(txt) < 1:
                    continue
                txt, evidence = _maybe_prefix_diameter(hi_rot, box, txt, score)
                # Inverse ROTATE_90_CW in hi coords, then to work coords.
                wbox = [(float(p[1]) / hi_sx,
                         (float(hi_h) - float(p[0])) / hi_sy) for p in box]
                _add(txt, sum(p[0] for p in wbox) / 4.0,
                     sum(p[1] for p in wbox) / 4.0, score,
                     "rapidocr_hi90", check_bounds=True,
                     bbox_px=_box_to_rect(wbox), diameter_prefix=evidence)
        except Exception as exc:
            logger.warning("RapidOCR hi-res passes failed: %s", exc)

    # Retry pass on 2× upscaled image when thin anti-aliased CAD fonts yielded < 2 numeric callouts
    if sum(1 for r in results if re.search(r"\d", r.get("text", ""))) < 2 and max(h, w) <= 1600:
        try:
            up = cv2.resize(work, (int(w * 1.8), int(h * 1.8)), interpolation=cv2.INTER_CUBIC)
            res_up, _ = engine(up, use_cls=False)
            if res_up:
                for item in res_up:
                    box, txt, score = item[0], str(item[1]).strip(), float(item[2])
                    if txt and score >= 0.38 and re.search(r"\d", txt):
                        cx = (sum(p[0] for p in box) / 4.0) / 1.8
                        cy = (sum(p[1] for p in box) / 4.0) / 1.8
                        _add(txt, cx, cy, score, "rapidocr_up", check_bounds=False, bbox_px=_box_to_rect(box, 1.8))
        except Exception as exc:
            logger.warning("RapidOCR upscale retry failed: %s", exc)

    # Pass 2: 90° clockwise (catches vertical dims; map rotated box back into upright image coords!)
    try:
        rot = cv2.rotate(work, cv2.ROTATE_90_CLOCKWISE)
        res90, _ = engine(rot, use_cls=False)
        if res90:
            for item in res90:
                box, txt, score = item[0], str(item[1]).strip(), float(item[2])
                if txt and score >= 0.55 and re.search(r"\d", txt) and _structured_score(txt) >= 1:
                    txt, evidence = _maybe_prefix_diameter(rot, box, txt, score)
                    # Inverse of ROTATE_90_CLOCKWISE: (rx, ry) -> (ry, h - rx)
                    orig_pts = [(float(p[1]), float(h) - float(p[0])) for p in box]
                    rcx = sum(p[0] for p in orig_pts) / 4.0
                    rcy = sum(p[1] for p in orig_pts) / 4.0
                    xs_o = [p[0] for p in orig_pts]
                    ys_o = [p[1] for p in orig_pts]
                    b90 = {"x": int(round(min(xs_o))), "y": int(round(min(ys_o))), "w": max(8, int(round(max(xs_o) - min(xs_o)))), "h": max(8, int(round(max(ys_o) - min(ys_o))))}
                    _add(txt, rcx, rcy, score, "rapidocr_90", check_bounds=True, bbox_px=b90, diameter_prefix=evidence)
    except Exception as exc:
        logger.warning("RapidOCR pass 90 failed: %s", exc)

    if fast_mode:
        return merge_ocr_detections(results)

    # Passes 3 & 4: ±38° downscaled (catches angled leader text like Ø18, R25, R34, R15)
    ang_scale = min(1.0, 1400.0 / float(max(h, w)))
    ang_src = cv2.resize(work, (int(w * ang_scale), int(h * ang_scale)), interpolation=cv2.INTER_AREA) if ang_scale < 1.0 else work
    dim_callout_re = re.compile(r"^(?:\d+\s*[-x×X]\s*)?(?:[Ø∅øΦφ0RrCc]\s*\d+(?:\.\d+)?)$", re.IGNORECASE)
    for ang in (38.0, -38.0):
        try:
            rot = _rotate_image_bound(ang_src, ang)
            res_a, _ = engine(rot, use_cls=False)
            if res_a:
                for item in res_a:
                    box, txt, score = item[0], str(item[1]).strip(), float(item[2])
                    t_clean = txt.replace(" ", "")
                    if txt and score >= 0.60 and dim_callout_re.match(t_clean):
                        if re.search(r"[Ø∅øΦφRr]", t_clean) or re.match(r"^0\d{2}$", t_clean):
                            cx = sum(p[0] for p in box) / 4.0
                            cy = sum(p[1] for p in box) / 4.0
                            _add(txt, cx / ang_scale, cy / ang_scale, score, f"rapidocr_{int(ang)}", check_bounds=False)
        except Exception as exc:
            logger.warning("RapidOCR pass %s failed: %s", ang, exc)

    return merge_ocr_detections(results)


def run_ocr_on_image(image_path: Path, fast_mode: bool = False) -> List[Dict[str, Any]]:
    """Run Tesseract if installed, or offline RapidOCR automatically."""
    tess_path = _find_tesseract()
    if tess_path:
        try:
            import pytesseract
            from PIL import Image

            pytesseract.pytesseract.tesseract_cmd = tess_path
            img = Image.open(image_path)
            data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, config="--psm 11")
            results: List[Dict[str, Any]] = []
            for i in range(len(data["text"])):
                txt = (data["text"][i] or "").strip()
                try:
                    conf = float(data["conf"][i])
                except Exception:
                    conf = 0.0
                if txt and conf >= 35:
                    results.append({
                        "text": txt,
                        "x": int(data["left"][i]) + int(data["width"][i]) // 2,
                        "y": int(data["top"][i]) + int(data["height"][i]) // 2,
                        "bbox_px": {
                            "x": int(data["left"][i]),
                            "y": int(data["top"][i]),
                            "w": max(8, int(data["width"][i])),
                            "h": max(8, int(data["height"][i])),
                        },
                        "confidence": round(conf / 100.0, 2),
                        "layer": "tesseract",
                    })
            if results:
                return results
        except Exception as exc:
            logger.warning("Tesseract OCR failed, falling back to RapidOCR: %s", exc)

    return _ocr_with_rapidocr(image_path, fast_mode=fast_mode)


def extract_dimensions_from_texts(
    texts: List[Dict[str, Any]],
    default_unit: str = "mm",
    source: str = "explicit_vector",
) -> List[Dict[str, Any]]:
    """Parse engineering dimensions and flag implausible merged OCR outliers."""
    dims: List[Dict[str, Any]] = []
    seen_keys: set[tuple] = set()

    for item in texts:
        prev_len = len(dims)
        raw = str(item.get("text", "")).strip()
        if not raw or len(raw) > 80:
            continue
        conf_base = float(item.get("confidence", 0.92 if source == "explicit_vector" else 0.78))
        matched = False

        # Detect parenthesized reference dimensions e.g. "(111)", "(Ø150)", "(214,5)"
        is_reference = bool(re.match(r"^\(.*\)$", raw))
        # Strip outer parens
        unwrapped = re.sub(r"^\((.*)\)$", r"\1", raw).strip()
        # European thousands separator ONLY with explicit metric unit
        # ("1.298mm" -> "1298mm"). A bare "2.250" / "0.626" / "1.000"
        # is a decimal (inch dimension / dual-unit secondary), never
        # 2250 / 626 / 1000 mm (Phase 25: catalog sheets poisoned by
        # fabricated metre-scale envelope seeds).
        unwrapped = re.sub(
            r"(?<!\d)(\d)\.(\d{3})(?=\s*(?:mm|cm)\b)",
            r"\1\2", unwrapped, flags=re.IGNORECASE)
        # Convert European comma decimals (e.g. "214,5" -> "214.5")
        unwrapped = re.sub(r"(\d),(\d)", r"\1.\2", unwrapped)

        # Normalize OCR misreads: Φ -> Ø, "018" -> "Ø18", "2-010" -> "2-Ø10", "2-020" -> "2-Ø20"
        cleaned_raw = unwrapped.replace("Φ", "Ø").replace("φ", "Ø").replace("⌀", "Ø")
        # ONLY fix literally glued "940" when it's a known tolerance-glue artifact — NEVER truncate 540, 600, 750, 1000!
        if cleaned_raw == "940" and source == "explicit_ocr":
            cleaned_raw = "94"
        cleaned_raw = re.sub(r"^(\d+\s*[-x×X]\s*)0(\d{2})$", r"\1Ø\2", cleaned_raw)
        if re.match(r"^0(\d{2})$", cleaned_raw) and source == "explicit_ocr":
            cleaned_raw = f"Ø{cleaned_raw[1:]}"
        # Skip pure GD&T / surface-roughness / DIN standard codes
        if re.search(r"^(din|iso|0\.0\d|2768|1\.6|3\.2|12\.5)$", cleaned_raw, re.IGNORECASE):
            continue
        # Drawing/part numbers ("4339-11", "4339-1-5") are identifiers,
        # not dimension ranges — the range midpoint of 4339-11 is a
        # fabricated 2175 mm dimension.  A genuine range has values of
        # comparable magnitude; an identifier pairs a long prefix with
        # a short suffix and carries no unit.
        if re.match(r"^\d{3,}\s*[-–]\s*\d{1,2}(\s*[-–]\s*\d+)?$",
                    cleaned_raw):
            continue
        # Phase 26: hyphenated part-number tokens (letter segments
        # joined by hyphens, embedded size code) are catalog
        # identifiers; the embedded size
        # code is not a dimension. A genuine dimension never carries
        # letter segments joined by hyphens (thread "3/8-16" starts
        # with a single digit segment and is unaffected).
        if re.fullmatch(r"[A-Za-z0-9]{2,}(?:[-/][A-Za-z0-9]+)+",
                        cleaned_raw) \
                and any(c.isalpha() for c in cleaned_raw) \
                and any(c.isdigit() for c in cleaned_raw):
            continue
        # Skip hyphenated angle/dimension ranges like "9.6-10.1°" -> take midpoint cleanly instead of mangling to "1.0°"
        range_match = re.match(r"^(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*(mm|in|°)?$", cleaned_raw, re.IGNORECASE)
        if range_match:
            v1, v2 = float(range_match.group(1)), float(range_match.group(2))
            if not range_match.group(3) and max(v1, v2) > 4.0 * max(min(v1, v2), 1e-9):
                continue  # identifier-like, not a dimension range
            u_raw = range_match.group(3)
            mid_v = round((v1 + v2) / 2.0, 2)
            unit_r = "deg" if u_raw == "°" else _normalize_unit(u_raw, default_unit)
            dims.append({
                "id": uuid.uuid4().hex[:8],
                "label": f"Range {v1:g}–{v2:g} {unit_r}",
                "kind": "angle" if unit_r == "deg" else "unknown",
                "value": mid_v,
                "unit": unit_r,
                "raw_text": raw,
                "source": source,
                "confidence": round(min(conf_base, 0.90), 2),
                "tolerance": f"{v1:g}–{v2:g}",
                "verified": False,
                "notes": "Range dimension (using midpoint until specified).",
            })
            continue

        # Phase 25: inch fraction dimensions. "1/2\"" is 0.5 in, never
        # the denominator 2; "1 1/2\"" is 1.5 in; "3/8 X 3/16" is a
        # width x depth pair (keyway-style), emitted as two dims.
        _frac_matched = False
        _frac_pair = re.fullmatch(
            r"(?:(\d+)\s+)?(\d+)\s*/\s*(2|4|8|16|32|64)\s*"
            r"(?:\"|in|inch)?\s*[xX×]\s*"
            r"(?:(\d+)\s+)?(\d+)\s*/\s*(2|4|8|16|32|64)\s*"
            r"(?:\"|in|inch)?", cleaned_raw, re.IGNORECASE)
        _frac_single = None if _frac_pair else re.fullmatch(
            r"(?:(\d+)\s+)?(\d+)\s*/\s*(2|4|8|16|32|64)\s*"
            r"(\"|in|inch)", cleaned_raw, re.IGNORECASE)
        if _frac_pair or _frac_single:
            _vals = []
            if _frac_pair:
                _vals = [
                    (int(_frac_pair.group(1) or 0)
                     + int(_frac_pair.group(2))
                     / int(_frac_pair.group(3))),
                    (int(_frac_pair.group(4) or 0)
                     + int(_frac_pair.group(5))
                     / int(_frac_pair.group(6)))]
            else:
                _vals = [(int(_frac_single.group(1) or 0)
                          + int(_frac_single.group(2))
                          / int(_frac_single.group(3)))]
            for _v in _vals:
                if 0 < _v <= 500:
                    dims.append({
                        "id": uuid.uuid4().hex[:8],
                        "label": f"Fraction Dimension {_v:g} in",
                        "kind": "unknown",
                        "value": round(_v, 4),
                        "unit": "in",
                        "raw_text": raw,
                        "source": source,
                        "confidence": round(min(conf_base, 0.92), 2),
                        "tolerance": None,
                        "verified": False,
                        "notes": "Inch fraction dimension.",
                    })
            matched = True
            _frac_matched = True

        # Diameter(s) — use finditer so compound labels like "Ø132 OD  Ø52 BORE" extract ALL diameters!
        for m in (_PATTERNS[0][1].finditer(cleaned_raw)
                  if not _frac_matched else []):
            count = m.group(1)
            val = float(m.group(2))
            unit = _normalize_unit(m.group(3), default_unit)
            tol = m.group(4).replace(" ", "") if m.group(4) else None
            if 0.1 <= val <= 5000:
                key = ("diameter", round(val, 3), unit)
                if key not in seen_keys:
                    seen_keys.add(key)
                    label = f"{count}× Hole Ø{val:g}" if count else f"Diameter Ø{val:g}"
                    dims.append({
                        "id": uuid.uuid4().hex[:8],
                        "label": label,
                        "kind": "diameter",
                        "value": val,
                        "unit": unit,
                        "raw_text": raw,
                        "source": source,
                        "confidence": round(min(conf_base, 0.96), 2),
                        "tolerance": tol,
                        "verified": False,
                        "notes": f"Count: {count}" if count else None,
                    })
                matched = True

        # Radius / Fillet
        if not matched or re.search(r"\bR\s*\d", cleaned_raw, re.IGNORECASE):
            for m in _PATTERNS[1][1].finditer(cleaned_raw):
                # Avoid matching 'R' inside words like 'BORE' or 'DRILL'
                st = m.start()
                if st > 0 and cleaned_raw[st - 1].isalpha():
                    continue
                count = m.group(1)
                val = float(m.group(2))
                unit = _normalize_unit(m.group(3), default_unit)
                tol = m.group(4).replace(" ", "") if m.group(4) else None
                if 0.1 <= val <= 2000:
                    key = ("radius", round(val, 3), unit)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        prefix = f"{count}× " if count else ""
                        dims.append({
                            "id": uuid.uuid4().hex[:8],
                            "label": f"{prefix}Radius R{val:g}",
                            "kind": "fillet_radius" if val <= 15 else "radius",
                            "value": val,
                            "unit": unit,
                            "raw_text": raw,
                            "source": source,
                            "confidence": round(min(conf_base, 0.94), 2),
                            "tolerance": tol,
                            "verified": False,
                            "notes": f"Count: {count}" if count else None,
                        })
                    matched = True

        # Chamfer
        if not matched or re.search(r"\b(?:C\s*\d|CHAMFER)", cleaned_raw, re.IGNORECASE):
            m = _PATTERNS[2][1].search(cleaned_raw)
            if m:
                val = float(m.group(1) or m.group(2) or m.group(3))
                if 0.1 <= val <= 200:
                    key = ("chamfer", round(val, 3), default_unit)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        dims.append({
                            "id": uuid.uuid4().hex[:8],
                            "label": f"Chamfer C{val:g}",
                            "kind": "chamfer",
                            "value": val,
                            "unit": default_unit,
                            "raw_text": raw,
                            "source": source,
                            "confidence": round(min(conf_base, 0.92), 2),
                            "tolerance": None,
                            "verified": False,
                            "notes": None,
                        })
                    matched = True

        # Thread
        if not matched or re.search(r"\bM\d", cleaned_raw):
            m = _PATTERNS[3][1].search(cleaned_raw)
            if m:
                val = float(m.group(1))
                pitch = m.group(2)
                if 1.0 <= val <= 120:
                    dims.append({
                        "id": uuid.uuid4().hex[:8],
                        "label": f"Thread M{int(val) if val.is_integer() else val}",
                        "kind": "thread",
                        "value": val,
                        "unit": "mm",
                        "raw_text": raw,
                        "source": source,
                        "confidence": round(min(conf_base, 0.95), 2),
                        "tolerance": None,
                        "verified": False,
                        "notes": f"Pitch: {pitch} mm" if pitch else None,
                    })
                    matched = True

        # Angle
        if not matched or "°" in cleaned_raw or "deg" in cleaned_raw.lower():
            m = _PATTERNS[4][1].search(cleaned_raw)
            if m:
                val = float(m.group(1))
                if 0.5 <= val <= 360:
                    dims.append({
                        "id": uuid.uuid4().hex[:8],
                        "label": f"Angle {val:g}°",
                        "kind": "angle",
                        "value": val,
                        "unit": "deg",
                        "raw_text": raw,
                        "source": source,
                        "confidence": round(min(conf_base, 0.92), 2),
                        "tolerance": None,
                        "verified": False,
                        "notes": None,
                    })
                    matched = True

        # Linear with explicit unit — inspect role word IMMEDIATELY FOLLOWING the number first
        # (never reach backwards across another dimension like "90 mm LENGTH  50 mm WIDTH"!)
        for m in (_PATTERNS[5][1].finditer(cleaned_raw)
                  if not _frac_matched else []):
            val = float(m.group(1))
            unit = _normalize_unit(m.group(2), default_unit)
            tol = m.group(3).replace(" ", "") if m.group(3) else None
            if 0.1 <= val <= 10000:
                after_raw = cleaned_raw[m.end():m.end() + 16]
                # Truncate trailing context before the next numeric dimension token
                after_ctx = re.split(r"\d", after_raw, maxsplit=1)[0].lower()
                before_raw = cleaned_raw[max(0, m.start() - 14):m.start()]
                before_ctx = re.split(r"\d", before_raw)[-1].lower()
                ctx = after_ctx.strip() or before_ctx.strip()
                kind = "unknown"
                label = "Linear Dimension"
                if "len" in ctx:
                    kind, label = "length", "Length"
                elif "wid" in ctx:
                    kind, label = "width", "Width"
                elif "pocket" in ctx or "recess" in ctx:
                    kind, label = "pocket_depth", "Pocket Depth"
                elif "wall" in ctx:
                    kind, label = "wall_thickness", "Wall Thickness"
                elif "thk" in ctx or "thick" in ctx:
                    kind, label = "thickness", "Thickness"
                elif "hei" in ctx:
                    kind, label = "height", "Height"
                elif "dep" in ctx:
                    kind, label = "hole_depth", "Depth"
                key = ("linear", kind, round(val, 3), unit)
                if key not in seen_keys:
                    seen_keys.add(key)
                    dims.append({
                        "id": uuid.uuid4().hex[:8],
                        "label": label,
                        "kind": kind,
                        "value": val,
                        "unit": unit,
                        "raw_text": raw,
                        "source": source,
                        "confidence": round(min(conf_base, 0.95), 2),
                        "tolerance": tol,
                        "verified": False,
                        "notes": None,
                    })
                matched = True

        # Standalone number (common inside DXF/PDF/raster dimension callouts)
        if not matched:
            m = _PATTERNS[6][1].match(cleaned_raw)
            if m:
                val = float(m.group(1))
                tol = m.group(2).replace(" ", "") if m.group(2) else None
                if 1.0 <= val <= 10000:
                    key = ("number", round(val, 3), default_unit)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        dims.append({
                            "id": uuid.uuid4().hex[:8],
                            "label": f"Dimension {val:g}{' (ref)' if is_reference else ''}",
                            "kind": "unknown",
                            "value": val,
                            "unit": default_unit,
                            "raw_text": raw,
                            "source": source,
                            "confidence": round(min(conf_base, 0.88), 2),
                            "tolerance": tol,
                            "verified": False,
                            "is_reference": is_reference,
                            "notes": (
                                "Reference dimension in parentheses (DIN/ISO non-toleranced)."
                                if is_reference
                                else "Assign role (Length/Width/Height/etc.) during verification."
                            ),
                        })

        # Attach original pixel coordinates & bounding box onto every dimension extracted from this token!
        for d in dims[prev_len:]:
            if item.get("x") is not None and d.get("x") is None:
                d["x"] = item["x"]
            if item.get("y") is not None and d.get("y") is None:
                d["y"] = item["y"]
            if item.get("bbox_px") and not d.get("bbox_px"):
                d["bbox_px"] = item["bbox_px"]
            if item.get("view") and not d.get("view"):
                d["view"] = item["view"]

    # Outlier guard for OCR: flag glued numbers like "1025" (from stacked "10" + "25")
    if source == "explicit_ocr" and len(dims) >= 4:
        vals = sorted(float(d["value"]) for d in dims if d["unit"] != "deg")
        median = vals[len(vals) // 2]
        for d in dims:
            if d["unit"] != "deg" and d["kind"] == "unknown" and float(d["value"]) > max(400.0, median * 8.0):
                d["confidence"] = 0.25
                d["notes"] = (
                    f"Likely merged OCR outlier (median drawing dim is {median:g} mm). "
                    "Verify or delete before reconstruction."
                )

    # RC-6: Drop duplicate standalone bare-number 'unknown' tokens (e.g. '120') when a labeled
    # dimension with the exact same value & unit (e.g. '120 mm LENGTH') was already extracted.
    labeled_vals = {
        (round(float(d["value"]), 2), d.get("unit", default_unit))
        for d in dims
        if d.get("kind") != "unknown"
    }
    if labeled_vals:
        dims = [
            d for d in dims
            if not (
                d.get("kind") == "unknown"
                and re.fullmatch(r"\d+(?:\.\d+)?", str(d.get("raw_text") or "").strip())
                and (round(float(d["value"]), 2), d.get("unit", default_unit)) in labeled_vals
            )
        ]

    return dims


def detect_unrecognised_annotations(
    texts: List[Dict[str, Any]],
    extracted_dims: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Identify unreadable or ambiguous dimension callout tokens to highlight as NEEDS INPUT."""
    parsed_raws = {str(d.get("raw_text", "")).strip().upper() for d in extracted_dims}
    ignore_words = re.compile(
        r"^(front|top|side|left|right|section|sec\.?|view|scale|title|date|sheet|notes?|material|qty|rev|a-a|b-b|c-c|proj|iso|din|mm|in)$",
        re.IGNORECASE,
    )
    ambig_re = re.compile(r"[Ø∅øΦφ±°\?#\*]|^[RrMmCc]\s*[^\d\w]*$|^\d+[^\d\.]+$|^\?\?+$")
    unrec: List[Dict[str, Any]] = []
    seen_xy: set[tuple] = set()

    for idx, t in enumerate(texts):
        raw = str(t.get("text", "")).strip()
        if not raw or len(raw) > 24 or raw.upper() in parsed_raws or ignore_words.match(raw):
            continue
        if not ambig_re.search(raw):
            continue
        # Skip plain readable English words containing no dimension symbols
        if re.fullmatch(r"[A-Za-z\s\-:]+", raw) and len(raw) > 2:
            continue
        xy_k = (round(float(t.get("x", 0)) / 10.0), round(float(t.get("y", 0)) / 10.0))
        if xy_k in seen_xy:
            continue
        seen_xy.add(xy_k)
        unrec.append({
            "id": f"unrec_{idx + 1}",
            "text": raw,
            "x": t.get("x"),
            "y": t.get("y"),
            "bbox_px": t.get("bbox_px"),
            "confidence": round(min(float(t.get("confidence", 0.3)), 0.40), 2),
            "view": t.get("view") or "front",
        })
    return unrec
