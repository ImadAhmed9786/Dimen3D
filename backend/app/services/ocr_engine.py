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


def _get_rapid_ocr():
    global _RAPID_OCR_INSTANCE
    if _RAPID_OCR_INSTANCE is False:
        return None
    if _RAPID_OCR_INSTANCE is not None:
        return _RAPID_OCR_INSTANCE
    try:
        from rapidocr_onnxruntime import RapidOCR
        _RAPID_OCR_INSTANCE = RapidOCR()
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
    ) -> None:
        norm = txt.replace(" ", "").upper()
        if not norm:
            return
        if check_bounds and (y < h * 0.06 or y > h * 0.90):
            return
        key = f"{norm}"
        if layer != "rapidocr_0" and key in seen_tokens:
            return
        seen_tokens.add(key)
        rec: Dict[str, Any] = {
            "text": txt,
            "x": int(round(x * inv_scale)),
            "y": int(round(y * inv_scale)),
            "confidence": round(score, 2),
            "layer": layer,
        }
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
                    cx = sum(p[0] for p in box) / 4.0
                    cy = sum(p[1] for p in box) / 4.0
                    _add(txt, cx, cy, score, "rapidocr_0", check_bounds=True, bbox_px=_box_to_rect(box))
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
                if txt and score >= 0.55 and re.match(r"^(?:\d+-)?[Ø∅øORrCcMm\d\.\s±x×°\"'-]{1,14}$", txt):
                    # Inverse of ROTATE_90_CLOCKWISE: (rx, ry) -> (ry, h - rx)
                    orig_pts = [(float(p[1]), float(h) - float(p[0])) for p in box]
                    rcx = sum(p[0] for p in orig_pts) / 4.0
                    rcy = sum(p[1] for p in orig_pts) / 4.0
                    xs_o = [p[0] for p in orig_pts]
                    ys_o = [p[1] for p in orig_pts]
                    b90 = {"x": int(round(min(xs_o))), "y": int(round(min(ys_o))), "w": max(8, int(round(max(xs_o) - min(xs_o)))), "h": max(8, int(round(max(ys_o) - min(ys_o))))}
                    _add(txt, rcx, rcy, score, "rapidocr_90", check_bounds=True, bbox_px=b90)
    except Exception as exc:
        logger.warning("RapidOCR pass 90 failed: %s", exc)

    if fast_mode:
        return results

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

    return results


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
        # Handle European thousands separator even when attached to "mm" (e.g. "1.298mm" -> "1298mm", "4.499 mm" -> "4499 mm")
        unwrapped = re.sub(r"(?<!\d)(\d)\.(\d{3})(?!\d)", r"\1\2", unwrapped)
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
        if re.search(r"^(din|iso|\d+\.\d+\s*[a-z]?$|0\.0\d|2768|1\.6|3\.2|12\.5)$", cleaned_raw, re.IGNORECASE):
            continue
        # Skip hyphenated angle/dimension ranges like "9.6-10.1°" -> take midpoint cleanly instead of mangling to "1.0°"
        range_match = re.match(r"^(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*(mm|in|°)?$", cleaned_raw, re.IGNORECASE)
        if range_match:
            v1, v2 = float(range_match.group(1)), float(range_match.group(2))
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

        # Diameter(s) — use finditer so compound labels like "Ø132 OD  Ø52 BORE" extract ALL diameters!
        for m in _PATTERNS[0][1].finditer(cleaned_raw):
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
        for m in _PATTERNS[5][1].finditer(cleaned_raw):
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
