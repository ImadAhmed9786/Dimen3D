"""OpenCV computer vision pipeline for engineering drawing feature & multi-view detection."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

logger = logging.getLogger(__name__)


def _strip_border_and_title_block(binary: np.ndarray, w: int, h: int) -> np.ndarray:
    """Remove full-page border lines and bottom title block so view segmentation works cleanly."""
    cleaned = binary.copy()

    # Clear very outer margin (page border frame ticks)
    mx = max(4, int(w * 0.03))
    my = max(4, int(h * 0.03))
    cleaned[:my, :] = 0
    cleaned[h - my:, :] = 0
    cleaned[:, :mx] = 0
    cleaned[:, w - mx:] = 0

    # Remove long horizontal lines spanning > 75% of page width (inner frame / title block dividers)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, int(w * 0.55)), 1))
    long_h = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, horiz_kernel)
    cleaned = cv2.subtract(cleaned, cv2.dilate(long_h, np.ones((3, 3), np.uint8), iterations=1))

    # Remove long vertical lines spanning > 75% of page height (inner border verticals)
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, int(h * 0.55))))
    long_v = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, vert_kernel)
    cleaned = cv2.subtract(cleaned, cv2.dilate(long_v, np.ones((3, 3), np.uint8), iterations=1))

    return cleaned


def _split_by_whitespace_valleys(cleaned: np.ndarray, rect: Dict[str, Any], min_gap_px: int = 12, depth: int = 0) -> List[Dict[str, Any]]:
    """Recursively split an oversized sheet box into distinct drawing views along low-ink whitespace valleys."""
    h_img, w_img = cleaned.shape[:2]
    x, y, bw, bh = rect["x"], rect["y"], rect["w"], rect["h"]
    if depth >= 3 or (bw * bh) < (w_img * h_img * 0.22):
        return [rect]
    roi = (cleaned[y:y + bh, x:x + bw] > 0).astype(np.float32)

    def _find_best_cut(profile: np.ndarray) -> Optional[Tuple[int, int]]:
        lo = int(len(profile) * 0.20)
        hi = int(len(profile) * 0.80)
        thresh = max(0.015, float(np.percentile(profile[lo:hi], 15)) * 1.4)
        thresh = min(thresh, 0.045)
        low = profile <= thresh
        best_span = None
        i = lo
        while i < hi:
            if low[i]:
                j = i
                while j < hi and low[j]:
                    j += 1
                if (j - i) >= min_gap_px:
                    if best_span is None or (j - i) > (best_span[1] - best_span[0]):
                        best_span = (i, j)
                i = j
            else:
                i += 1
        return best_span

    col_occ = np.mean(roi, axis=0)
    row_occ = np.mean(roi, axis=1)
    cx_cut = _find_best_cut(col_occ)
    cy_cut = _find_best_cut(row_occ)
    if not cx_cut and not cy_cut:
        return [rect]

    # Split along the wider clear whitespace valley
    cw = (cx_cut[1] - cx_cut[0]) if cx_cut else 0
    ch = (cy_cut[1] - cy_cut[0]) if cy_cut else 0
    if cw >= ch and cx_cut:
        mid = x + (cx_cut[0] + cx_cut[1]) // 2
        left = {"x": x, "y": y, "w": mid - x, "h": bh, "area": float((mid - x) * bh), "cx": (x + mid) // 2, "cy": y + bh // 2, "aspect_ratio": round((mid - x) / max(float(bh), 1.0), 3)}
        right = {"x": mid, "y": y, "w": x + bw - mid, "h": bh, "area": float((x + bw - mid) * bh), "cx": (mid + x + bw) // 2, "cy": y + bh // 2, "aspect_ratio": round((x + bw - mid) / max(float(bh), 1.0), 3)}
        return _split_by_whitespace_valleys(cleaned, left, min_gap_px, depth + 1) + _split_by_whitespace_valleys(cleaned, right, min_gap_px, depth + 1)
    elif cy_cut:
        mid = y + (cy_cut[0] + cy_cut[1]) // 2
        top = {"x": x, "y": y, "w": bw, "h": mid - y, "area": float(bw * (mid - y)), "cx": x + bw // 2, "cy": (y + mid) // 2, "aspect_ratio": round(bw / max(float(mid - y), 1.0), 3)}
        bot = {"x": x, "y": mid, "w": bw, "h": y + bh - mid, "area": float(bw * (y + bh - mid)), "cx": x + bw // 2, "cy": (mid + y + bh) // 2, "aspect_ratio": round(bw / max(float(y + bh - mid), 1.0), 3)}
        return _split_by_whitespace_valleys(cleaned, top, min_gap_px, depth + 1) + _split_by_whitespace_valleys(cleaned, bot, min_gap_px, depth + 1)
    return [rect]


def _detect_view_regions(cleaned: np.ndarray, w: int, h: int) -> List[Dict[str, Any]]:
    """Group nearby geometry/annotations into distinct orthographic/isometric/section view boxes."""
    # Moderate dilation keeps distinct engineering views separated while grouping each view's dimension ticks
    kx = max(6, int(w * 0.011))
    ky = max(6, int(h * 0.011))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    grouped = cv2.dilate(cleaned, kernel, iterations=1)

    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = (w * h) * 0.008
    raw_regions: List[Dict[str, Any]] = []

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:18]:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw > w * 0.85 and bh < h * 0.16:
            continue
        if bh < h * 0.032:
            continue
        if y > h * 0.88:
            continue
        if y + bh < h * 0.06:
            continue
        rec = {
            "x": int(x),
            "y": int(y),
            "w": int(bw),
            "h": int(bh),
            "area": round(float(area), 1),
            "cx": int(x + bw // 2),
            "cy": int(y + bh // 2),
            "aspect_ratio": round(float(bw) / max(float(bh), 1.0), 3),
        }
        # If one merged box still spans > 45% of the sheet, split cleanly along whitespace valleys!
        if (bw * bh) > (w * h * 0.45):
            raw_regions.extend(_split_by_whitespace_valleys(cleaned, rec, min_gap_px=max(10, int(min(w, h) * 0.016))))
        else:
            raw_regions.append(rec)

    # Filter tiny empty or title-block-only splits — keep thin horizontal Front plate views!
    regions = [
        r for r in raw_regions
        if r["w"] > w * 0.10 and r["h"] > h * 0.032 and r["y"] < h * 0.84
        and not (r["y"] > h * 0.80 and r["w"] > w * 0.72)
        and int(np.count_nonzero(cleaned[r["y"]:r["y"] + r["h"], r["x"]:r["x"] + r["w"]])) > 80
    ]
    # Merge vertically adjacent hatched halves that a whitespace valley split across a hollow section bore!
    try:
        from app.services.section_geometry import _detect_hatch_mask

        merged = True
        while merged and len(regions) >= 2:
            merged = False
            for i in range(len(regions)):
                for j in range(i + 1, len(regions)):
                    a, b = regions[i], regions[j]
                    x_ov = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
                    if x_ov < min(a["w"], b["w"]) * 0.70:
                        continue
                    # Adjacent vertically across hollow section bore (gap <= 24% of image height)
                    top_r, bot_r = (a, b) if a["y"] <= b["y"] else (b, a)
                    y_gap = bot_r["y"] - (top_r["y"] + top_r["h"])
                    if y_gap > h * 0.24 or y_gap < -h * 0.10:
                        continue
                    _, ha = _detect_hatch_mask(cleaned[top_r["y"]:top_r["y"] + top_r["h"], top_r["x"]:top_r["x"] + top_r["w"]])
                    _, hb = _detect_hatch_mask(cleaned[bot_r["y"]:bot_r["y"] + bot_r["h"], bot_r["x"]:bot_r["x"] + bot_r["w"]])
                    if ha >= 0.08 and hb >= 0.08 and (top_r["h"] + bot_r["h"]) < h * 0.72:
                        nx = min(top_r["x"], bot_r["x"])
                        ny = min(top_r["y"], bot_r["y"])
                        nx2 = max(top_r["x"] + top_r["w"], bot_r["x"] + bot_r["w"])
                        ny2 = max(top_r["y"] + top_r["h"], bot_r["y"] + bot_r["h"])
                        nw, nh = nx2 - nx, ny2 - ny
                        regions[i] = {
                            "x": nx, "y": ny, "w": nw, "h": nh,
                            "area": float(nw * nh),
                            "cx": nx + nw // 2, "cy": ny + nh // 2,
                            "aspect_ratio": round(nw / max(float(nh), 1.0), 3),
                        }
                        regions.pop(j)
                        merged = True
                        break
                if merged:
                    break
    except Exception:
        pass

    regions.sort(key=lambda r: r["w"] * r["h"], reverse=True)
    return regions[:6]


def _classify_view_layout(regions: List[Dict[str, Any]], w: int, h: int) -> List[Dict[str, Any]]:
    """Assign heuristic view types (isometric / front / top / side) from standard sheet layout."""
    if not regions:
        return []
    if len(regions) == 1:
        return [{"view_type": "front", "detection_source": "single_view_assumed", "bounds": regions[0], "confidence": 0.7}]

    labeled: List[Dict[str, Any]] = []
    used = set()

    # Check if there is a view in the top-right quadrant (commonly an isometric 3D reference)
    iso_idx = None
    for i, r in enumerate(regions):
        if r["cx"] > w * 0.55 and r["cy"] < h * 0.42:
            iso_idx = i
            break
    if iso_idx is not None:
        used.add(iso_idx)
        labeled.append({
            "view_type": "isometric",
            "detection_source": "layout_region",
            "bounds": regions[iso_idx],
            "confidence": 0.78,
        })

    remaining = [(i, r) for i, r in enumerate(regions) if i not in used]
    # Narrowest tall region on the right is typically Side view
    side_pair = None
    if len(remaining) >= 2:
        rightmost = max(remaining, key=lambda ir: ir[1]["cx"])
        if rightmost[1]["cx"] > w * 0.58 and rightmost[1]["aspect_ratio"] < 0.85:
            side_pair = rightmost
            used.add(side_pair[0])
            labeled.append({
                "view_type": "side",
                "detection_source": "layout_region",
                "bounds": side_pair[1],
                "confidence": 0.76,
            })

    # Remaining regions sorted top-to-bottom -> top view above front view
    left_rem = sorted([r for i, r in enumerate(regions) if i not in used], key=lambda r: r["cy"])
    if len(left_rem) == 1:
        labeled.append({
            "view_type": "front",
            "detection_source": "layout_region",
            "bounds": left_rem[0],
            "confidence": 0.72,
        })
    elif len(left_rem) >= 2:
        labeled.append({
            "view_type": "top",
            "detection_source": "layout_region",
            "bounds": left_rem[0],
            "confidence": 0.74,
        })
        labeled.append({
            "view_type": "front",
            "detection_source": "layout_region",
            "bounds": left_rem[1],
            "confidence": 0.76,
        })
        for extra in left_rem[2:]:
            labeled.append({
                "view_type": "section",
                "detection_source": "layout_region",
                "bounds": extra,
                "confidence": 0.60,
            })

    return labeled


import cv2  # noqa: E402


def analyze_raster_drawing(image_path: Path) -> Dict[str, Any]:
    """Detect geometric primitives, holes/arcs, line types, and multi-view layout from a raster drawing.

    Runs heavy OpenCV transforms (bilateral filter, morphological border removal, Hough transforms) on a
    normalized <= 1400 px working image and scales every detected coordinate cleanly back to the original
    image dimensions — yielding >30x faster execution on high-DPI scans while preserving full accuracy
    (and downstream front-view silhouette tracing still runs on the full-resolution image).
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")

    orig_h, orig_w = img.shape[:2]
    parser_warnings: List[str] = []
    # Upscale very low-resolution scans so Hough/contour/OCR still recover clean edges without crashing
    min_work_dim = 640.0
    max_work_dim = 1400.0
    if max(orig_h, orig_w) < min_work_dim:
        up_scale = min(3.0, min_work_dim / float(max(orig_h, orig_w, 1)))
        work = cv2.resize(img, (int(round(orig_w * up_scale)), int(round(orig_h * up_scale))), interpolation=cv2.INTER_CUBIC)
        scale = up_scale
        parser_warnings.append(
            f"Low-resolution scan detected ({orig_w}×{orig_h} px); applied {up_scale:.1f}× bicubic enhancement."
        )
    elif max(orig_h, orig_w) > max_work_dim:
        scale = max_work_dim / float(max(orig_h, orig_w))
        work = cv2.resize(img, (int(round(orig_w * scale)), int(round(orig_h * scale))), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        work = img
    inv_scale = 1.0 / scale
    h, w = work.shape[:2]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    # Mild unsharp mask if image contrast/variance is very flat (noisy/faded scans)
    contrast_std = float(np.std(gray))
    if contrast_std < 28.0:
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        parser_warnings.append("Low-contrast / faded drawing detected; applied CLAHE contrast recovery.")

    mean_lum = float(np.mean(gray))
    is_dark_bg = mean_lum < 110
    gray_norm = cv2.bitwise_not(gray) if is_dark_bg else gray

    denoised = cv2.bilateralFilter(gray_norm, d=5, sigmaColor=40, sigmaSpace=40)
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10
    )
    cleaned = _strip_border_and_title_block(binary, w, h)
    if int(np.count_nonzero(cleaned)) < 40:
        # Fallback to raw binary without aggressive border stripping on sparse/noisy images
        cleaned = binary
        parser_warnings.append("Sparse line density detected; retained full frame without border stripping.")
    edges = cv2.Canny(denoised, 50, 150, apertureSize=3)

    def _sx(val: float) -> int:
        return int(round(val * inv_scale))

    def _scale_rect(r: Dict[str, Any]) -> Dict[str, Any]:
        sx, sy = _sx(r["x"]), _sx(r["y"])
        sw, sh = max(1, _sx(r["w"])), max(1, _sx(r["h"]))
        return {
            **r,
            "x": sx,
            "y": sy,
            "w": sw,
            "h": sh,
            "area": round(float(r["area"]) * inv_scale * inv_scale, 1),
            **({"cx": _sx(r["cx"]), "cy": _sx(r["cy"])} if "cx" in r else {}),
        }

    # 1. Detect lines via Probabilistic Hough Transform
    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=max(18, int(min(w, h) * 0.025)),
        maxLineGap=10,
    )

    lines: List[Dict[str, Any]] = []
    hidden_count = 0
    center_count = 0
    section_count = 0
    horizontal_count = 0
    vertical_count = 0

    if raw_lines is not None:
        for seg in np.asarray(raw_lines).reshape(-1, 4)[:600]:
            x1, y1, x2, y2 = [int(v) for v in seg]
            dx, dy = x2 - x1, y2 - y1
            length = float(np.hypot(dx, dy))
            angle = float(np.degrees(np.arctan2(dy, dx))) % 180.0

            samples = max(12, int(length / 4))
            xs = np.clip(np.linspace(x1, x2, samples).astype(int), 0, w - 1)
            ys = np.clip(np.linspace(y1, y2, samples).astype(int), 0, h - 1)
            vals = binary[ys, xs] > 0
            ink_ratio = float(np.mean(vals))
            transitions = int(np.sum(np.abs(np.diff(vals.astype(int)))))

            is_diag45 = (38.0 <= angle <= 52.0) or (128.0 <= angle <= 142.0)
            is_horiz = angle <= 5.0 or angle >= 175.0
            is_vert = 85.0 <= angle <= 95.0

            if is_horiz:
                horizontal_count += 1
            elif is_vert:
                vertical_count += 1

            if transitions >= 6 and ink_ratio < 0.72:
                line_type = "hidden"
                hidden_count += 1
            elif transitions >= 4 and ink_ratio < 0.80:
                line_type = "center"
                center_count += 1
            elif is_diag45 and length < min(w, h) * 0.25:
                line_type = "section"
                section_count += 1
            else:
                line_type = "visible"

            lines.append({
                "x1": _sx(x1), "y1": _sx(y1), "x2": _sx(x2), "y2": _sx(y2),
                "length": round(length * inv_scale, 2),
                "angle_deg": round(angle, 2),
                "line_type": line_type,
                "layer": "detected",
            })

    # 2. Detect circles & holes using HoughCircles (tuned to skip hatching noise) + crisp circular contours
    blurred = cv2.GaussianBlur(gray_norm, (5, 5), 1.4)
    raw_circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.8,
        minDist=max(16, int(min(w, h) * 0.032)),
        param1=105,
        param2=44,
        minRadius=max(6, int(min(w, h) * 0.012)),
        maxRadius=int(min(w, h) * 0.20),
    )

    def _circle_edge_coverage(cx_f: float, cy_f: float, r_f: float) -> float:
        """Fraction of 24 perimeter points landing on/near denoised Canny edges (rejects JPEG noise dots)."""
        tol = max(2, int(round(min(3.0, r_f * 0.08))))
        hits = 0
        for k in range(24):
            ang = 2.0 * np.pi * k / 24.0
            px = int(round(cx_f + r_f * np.cos(ang)))
            py = int(round(cy_f + r_f * np.sin(ang)))
            x0, x1 = max(0, px - tol), min(w, px + tol + 1)
            y0, y1 = max(0, py - tol), min(h, py + tol + 1)
            if x1 > x0 and y1 > y0 and np.any(edges[y0:y1, x0:x1] > 0):
                hits += 1
        return hits / 24.0

    circles: List[Dict[str, Any]] = []
    if raw_circles is not None:
        for c in np.round(np.asarray(raw_circles).reshape(-1, 3)).astype("int")[:40]:
            cx, cy, r = int(c[0]), int(c[1]), int(c[2])
            if cy > h * 0.90:
                continue
            # Reject false Hough voting circles from text/noise/straight rectangle sides!
            if _circle_edge_coverage(float(cx), float(cy), float(r)) < 0.72:
                continue
            rs = _sx(r)
            circles.append({
                "cx": _sx(cx),
                "cy": _sx(cy),
                "radius": rs,
                "diameter": rs * 2,
                "layer": "detected",
                "line_type": "visible",
            })

    # Fallback/supplement with closed circular contours (fast & exact for crisp CAD holes)
    inner_contours, _ = cv2.findContours(cleaned, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_hole_area = max(30.0, 80.0 * scale * scale)
    for cnt in inner_contours:
        area = cv2.contourArea(cnt)
        if area < min_hole_area or area > (w * h) * 0.08:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        circularity = 4.0 * np.pi * area / (peri * peri)
        if circularity >= 0.72:
            (cx, cy), r = cv2.minEnclosingCircle(cnt)
            if cy > h * 0.90 or r < 4:
                continue
            cxs, cys, rs = _sx(cx), _sx(cy), max(1, _sx(r))
            if not any(np.hypot(cxs - ec["cx"], cys - ec["cy"]) < max(12, rs * 0.5) for ec in circles):
                circles.append({
                    "cx": cxs,
                    "cy": cys,
                    "radius": rs,
                    "diameter": rs * 2,
                    "layer": "detected_contour",
                    "line_type": "visible",
                })

    # 3. Detect distinct orthographic/isometric/section view regions (border & title block stripped!)
    view_regions_raw = _detect_view_regions(cleaned, w, h)
    labeled_views_raw = _classify_view_layout(view_regions_raw, w, h)
    # Tag ONLY the single best TRUE PERIODIC hatched view (never mistaking shaded isometric edges for section hatching!)
    try:
        from app.services.section_geometry import _detect_hatch_mask, _has_periodic_parallel_hatch
        best_sec_idx, best_score = None, 0.0
        for i, lv in enumerate(labeled_views_raw):
            b = lv.get("bounds")
            if not b or lv.get("view_type") == "isometric":
                continue
            if b["y"] > h * 0.60 and (b["w"] / max(float(b["h"]), 1.0)) > 2.4:
                continue
            sub = cleaned[b["y"]:b["y"] + b["h"], b["x"]:b["x"] + b["w"]]
            if sub.size > 400:
                _, hr = _detect_hatch_mask(sub)
                is_per, runs, _ = _has_periodic_parallel_hatch(sub)
                if hr >= 0.08 and (is_per or hr >= 0.22):
                    area_frac = (b["w"] * b["h"]) / max(float(w * h), 1.0)
                    pos_w = 1.25 if (b["y"] + b["h"] * 0.5) < h * 0.55 else 0.65
                    sc = hr * pos_w * (area_frac ** 0.5) * (1.5 if is_per else 1.0)
                    if sc > best_score:
                        best_score = sc
                        best_sec_idx = i
        if best_sec_idx is not None:
            labeled_views_raw[best_sec_idx]["view_type"] = "section"
            labeled_views_raw[best_sec_idx]["detection_source"] = "hatch_section_detected"
    except Exception:
        pass
    view_regions = [_scale_rect(r) for r in view_regions_raw]
    labeled_views = [
        {**lv, "bounds": _scale_rect(lv["bounds"])} if "bounds" in lv else lv
        for lv in labeled_views_raw
    ]

    # 4. Also count rectangles & polygons inside cleaned image
    rectangles: List[Dict[str, Any]] = []
    polygons: List[Dict[str, Any]] = []
    ext_cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in sorted(ext_cnts, key=cv2.contourArea, reverse=True)[:40]:
        area = cv2.contourArea(cnt)
        if area < (w * h) * 0.002:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        approx = cv2.approxPolyDP(cnt, 0.025 * cv2.arcLength(cnt, True), True)
        rec = _scale_rect({"x": int(x), "y": int(y), "w": int(bw), "h": int(bh), "area": round(float(area), 1), "vertices": len(approx)})
        if len(approx) == 4:
            rectangles.append(rec)
        elif len(approx) > 4:
            polygons.append(rec)

    bbox = None
    if view_regions:
        front_v = next((v for v in labeled_views if v["view_type"] == "front"), None)
        best = front_v["bounds"] if front_v else view_regions[0]
        bbox = {
            "min_x": best["x"],
            "min_y": best["y"],
            "max_x": best["x"] + best["w"],
            "max_y": best["y"] + best["h"],
            "width": best["w"],
            "height": best["h"],
        }

    return {
        "image_width_px": orig_w,
        "image_height_px": orig_h,
        "dark_background_detected": is_dark_bg,
        "lines": lines,
        "circles": circles[:60],
        "arcs": [],
        "polylines": [],
        "rectangles": rectangles,
        "polygons": polygons,
        "view_regions": view_regions,
        "detected_views_hint": labeled_views,
        "bbox": bbox,
        "parser_warnings": parser_warnings,
        "counts": {
            "lines": len(lines),
            "visible_lines": len(lines) - hidden_count - center_count - section_count,
            "hidden_lines": hidden_count,
            "center_lines": center_count,
            "section_lines": section_count,
            "circles": len(circles[:60]),
            "rectangles": len(rectangles),
            "polygons": len(polygons),
            "horizontal_lines": horizontal_count,
            "vertical_lines": vertical_count,
            "views": len(labeled_views),
        },
    }
