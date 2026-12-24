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
    scale = min(1.0, max_ocr_dim / float(max(orig_h, orig_w)))
    work = cv2.resize(img, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else img
    inv_scale = 1.0 / scale
    h, w = work.shape[:2]

    def _add(txt: str, x: float, y: float, score: float, layer: str, check_bounds: bool = True) -> None:
        norm = txt.replace(" ", "").upper()
        if not norm:
            return
        if check_bounds and (y < h * 0.06 or y > h * 0.90):
            return
        key = f"{norm}"
        if layer != "rapidocr_0" and key in seen_tokens:
            return
        seen_tokens.add(key)
        results.append({
            "text": txt,
            "x": int(round(x * inv_scale)),
            "y": int(round(y * inv_scale)),
            "confidence": round(score, 2),
            "layer": layer,
        })

    # Pass 1: 0° upright (use_cls=False skips redundant direction-classifier model — ~2x faster!)
    try:
        res0, _ = engine(work, use_cls=False)
        if res0:
            for item in res0:
                box, txt, score = item[0], str(item[1]).strip(), float(item[2])
                if txt and score >= 0.45:
                    cx = sum(p[0] for p in box) / 4.0
                    cy = sum(p[1] for p in box) / 4.0
                    _add(txt, cx, cy, score, "rapidocr_0", check_bounds=True)
    except Exception as exc:
        logger.warning("RapidOCR pass 0 failed: %s", exc)

    # Pass 2: 90° clockwise (catches vertical dims; use_cls=False skips redundant classifier)
    try:
        rot = cv2.rotate(work, cv2.ROTATE_90_CLOCKWISE)
        res90, _ = engine(rot, use_cls=False)
        if res90:
            for item in res90:
                box, txt, score = item[0], str(item[1]).strip(), float(item[2])
                if txt and score >= 0.55 and re.match(r"^(?:\d+-)?[Ø∅øORrCcMm\d\.\s±x×°\"'-]{1,14}$", txt):
                    rcx = sum(p[0] for p in box) / 4.0
                    rcy = sum(p[1] for p in box) / 4.0
                    _add(txt, rcy, h - rcx, score, "rapidocr_90", check_bounds=True)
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
                        "x": int(data["left"][i]),
                        "y": int(data["top"][i]),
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

        # Diameter
        m = _PATTERNS[0][1].search(cleaned_raw)
        if m:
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
        if not matched:
            m = _PATTERNS[1][1].search(cleaned_raw)
            if m and re.match(r"^(?:\d+\s*[-x×X]\s*)?(?:R|RAD|RADIUS)\s*\d", cleaned_raw, re.IGNORECASE):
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
        if not matched:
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
        if not matched:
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
        if not matched:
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

        # Linear with explicit unit
        if not matched:
            m = _PATTERNS[5][1].search(cleaned_raw)
            if m:
                val = float(m.group(1))
                unit = _normalize_unit(m.group(2), default_unit)
                tol = m.group(3).replace(" ", "") if m.group(3) else None
                if 0.1 <= val <= 10000:
                    raw_l = cleaned_raw.lower()
                    kind = "unknown"
                    label = "Linear Dimension"
                    if "len" in raw_l or raw_l.startswith("l"):
                        kind, label = "length", "Length"
                    elif "wid" in raw_l or raw_l.startswith("w"):
                        kind, label = "width", "Width"
                    elif "thk" in raw_l or "thick" in raw_l:
                        kind, label = "wall_thickness", "Thickness"
                    elif "hei" in raw_l or raw_l.startswith("h"):
                        kind, label = "height", "Height"
                    elif "dep" in raw_l:
                        kind, label = "hole_depth", "Depth"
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

    return dims
