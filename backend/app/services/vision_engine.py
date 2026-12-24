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


def _detect_view_regions(cleaned: np.ndarray, w: int, h: int) -> List[Dict[str, Any]]:
    """Group nearby geometry/annotations into distinct orthographic/isometric view bounding boxes."""
    # Dilate moderately so edges + dimension lines inside a single view merge,
    # while separate views stay distinct.
    kx = max(11, int(w * 0.022))
    ky = max(11, int(h * 0.018))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    grouped = cv2.dilate(cleaned, kernel, iterations=2)

    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = (w * h) * 0.012
    regions: List[Dict[str, Any]] = []

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:16]:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        # Skip thin corner header/footer strips or title blocks
        if bw > w * 0.85 and bh < h * 0.16:
            continue
        if bh < h * 0.06:
            continue
        # Exclude bottom title-block band (typically bottom 10% right-aligned)
        if y > h * 0.88:
            continue
        # Exclude top-left/top-right tiny header boxes
        if y + bh < h * 0.08:
            continue
        regions.append({
            "x": int(x),
            "y": int(y),
            "w": int(bw),
            "h": int(bh),
            "area": round(float(area), 1),
            "cx": int(x + bw // 2),
            "cy": int(y + bh // 2),
            "aspect_ratio": round(float(bw) / max(float(bh), 1.0), 3),
        })

    # Keep up to 6 largest genuine drawing views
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
    """Detect geometric primitives, holes/arcs, line types, and multi-view layout from a raster drawing."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    mean_lum = float(np.mean(gray))
    is_dark_bg = mean_lum < 110
    gray_norm = cv2.bitwise_not(gray) if is_dark_bg else gray

    denoised = cv2.bilateralFilter(gray_norm, d=5, sigmaColor=40, sigmaSpace=40)
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10
    )
    cleaned = _strip_border_and_title_block(binary, w, h)
    edges = cv2.Canny(denoised, 50, 150, apertureSize=3)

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
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "length": round(length, 2),
                "angle_deg": round(angle, 2),
                "line_type": line_type,
                "layer": "detected",
            })

    # 2. Detect circles & holes using both HoughCircles (tuned for technical drawings) and circular contours
    blurred = cv2.GaussianBlur(gray_norm, (5, 5), 1.4)
    raw_circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(16, int(min(w, h) * 0.03)),
        param1=90,
        param2=28,
        minRadius=max(6, int(min(w, h) * 0.01)),
        maxRadius=int(min(w, h) * 0.20),
    )

    circles: List[Dict[str, Any]] = []
    if raw_circles is not None:
        for c in np.round(np.asarray(raw_circles).reshape(-1, 3)).astype("int")[:40]:
            cx, cy, r = int(c[0]), int(c[1]), int(c[2])
            # Exclude circles in title block area (bottom 10%)
            if cy > h * 0.90:
                continue
            circles.append({
                "cx": cx,
                "cy": cy,
                "radius": r,
                "diameter": r * 2,
                "layer": "detected",
                "line_type": "visible",
            })

    # Fallback/supplement with closed circular contours (great for crisp CAD holes)
    inner_contours, _ = cv2.findContours(cleaned, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in inner_contours:
        area = cv2.contourArea(cnt)
        if area < 80 or area > (w * h) * 0.08:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        circularity = 4.0 * np.pi * area / (peri * peri)
        if circularity >= 0.72:
            (cx, cy), r = cv2.minEnclosingCircle(cnt)
            if cy > h * 0.90 or r < 6:
                continue
            # Deduplicate near existing circles
            if not any(np.hypot(cx - ec["cx"], cy - ec["cy"]) < max(12, r * 0.5) for ec in circles):
                circles.append({
                    "cx": int(round(cx)),
                    "cy": int(round(cy)),
                    "radius": int(round(r)),
                    "diameter": int(round(r * 2)),
                    "layer": "detected_contour",
                    "line_type": "visible",
                })

    # 3. Detect distinct orthographic/isometric view regions (border & title block stripped!)
    view_regions = _detect_view_regions(cleaned, w, h)
    labeled_views = _classify_view_layout(view_regions, w, h)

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
        rec = {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh), "area": round(float(area), 1), "vertices": len(approx)}
        if len(approx) == 4:
            rectangles.append(rec)
        elif len(approx) > 4:
            polygons.append(rec)

    bbox = None
    if view_regions:
        # Prefer the front view if identified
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
        "image_width_px": w,
        "image_height_px": h,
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
