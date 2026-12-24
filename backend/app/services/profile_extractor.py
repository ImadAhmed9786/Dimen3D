"""Extract real outer silhouette & inner hole polygons from a drawing's front view for B-Rep extrusion."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def extract_front_view_profile(
    image_path: Path,
    view_bounds: Optional[Dict[str, Any]],
    target_width_mm: float = 100.0,
) -> Optional[Dict[str, Any]]:
    """Extract outer contour polygon and inner hole polygons from the drawing's front view.

    Returns coordinates in mm centered at (0, 0) with +Y pointing UP, ready for build123d Polygon extrusion.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        return None

    h_img, w_img = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if float(np.mean(gray)) < 110:
        gray = cv2.bitwise_not(gray)

    # Crop to detected front view bounds (with slight padding) or center of drawing
    if view_bounds and view_bounds.get("w", 0) > 40 and view_bounds.get("h", 0) > 40:
        pad = 12
        x0 = max(0, int(view_bounds["x"]) - pad)
        y0 = max(0, int(view_bounds["y"]) - pad)
        x1 = min(w_img, int(view_bounds["x"] + view_bounds["w"]) + pad)
        y1 = min(h_img, int(view_bounds["y"] + view_bounds["h"]) + pad)
    else:
        x0, y0 = int(w_img * 0.05), int(h_img * 0.08)
        x1, y1 = int(w_img * 0.95), int(h_img * 0.88)

    roi = gray[y0:y1, x0:x1]
    if roi.size == 0 or roi.shape[0] < 30 or roi.shape[1] < 30:
        return None

    # Keep only strong dark solid part outlines (suppress thin gray centerlines, hatching, and dimension ticks)
    blurred = cv2.GaussianBlur(roi, (3, 3), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Close tiny gaps in dashed/anti-aliased part borders so the outer silhouette is watertight
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k_close, iterations=2)

    # Find hierarchy so we can recover inner hole contours inside the main solid body
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return None

    roi_area = float(roi.shape[0] * roi.shape[1])
    # Pick the largest external contour that isn't the entire cropped frame border
    best_idx = -1
    best_area = 0.0
    for i, cnt in enumerate(contours):
        if hierarchy[0][i][3] != -1:
            continue  # skip holes for outer selection
        area = cv2.contourArea(cnt)
        if area < roi_area * 0.04 or area > roi_area * 0.94:
            continue
        if area > best_area:
            best_area = area
            best_idx = i

    if best_idx < 0:
        # Fallback: take largest contour by area even if smaller
        areas = [(i, cv2.contourArea(c)) for i, c in enumerate(contours) if hierarchy[0][i][3] == -1]
        if not areas:
            return None
        best_idx, best_area = max(areas, key=lambda ia: ia[1])
        if best_area < 200:
            return None

    outer_cnt = contours[best_idx]
    bx, by, bw, bh = cv2.boundingRect(outer_cnt)
    if bw < 10 or bh < 10:
        return None

    # Simplify outer contour cleanly while preserving curves & corners
    peri = cv2.arcLength(outer_cnt, True)
    eps = max(1.2, 0.008 * peri)
    approx_outer = cv2.approxPolyDP(outer_cnt, eps, True).reshape(-1, 2)
    if len(approx_outer) < 3:
        return None

    # Scale to mm using target_width_mm across the outer contour width
    scale = float(target_width_mm) / float(bw)
    cx = bx + bw / 2.0
    cy = by + bh / 2.0

    def to_mm_pts(pts_px: np.ndarray) -> List[List[float]]:
        return [
            [round(float((px - cx) * scale), 3), round(float((cy - py) * scale), 3)]
            for px, py in pts_px
        ]

    outer_mm = to_mm_pts(approx_outer)

    # Extract meaningful inner hole contours (children of best_idx)
    holes_mm: List[List[List[float]]] = []
    child = int(hierarchy[0][best_idx][2])
    while child != -1:
        c_cnt = contours[child]
        c_area = cv2.contourArea(c_cnt)
        if best_area * 0.012 <= c_area <= best_area * 0.70:
            c_peri = cv2.arcLength(c_cnt, True)
            c_approx = cv2.approxPolyDP(c_cnt, max(1.0, 0.012 * c_peri), True).reshape(-1, 2)
            if len(c_approx) >= 4:
                holes_mm.append(to_mm_pts(c_approx))
        child = int(hierarchy[0][child][0])

    # Sort holes by area descending and cap to keep B-Rep fast and clean
    holes_mm = holes_mm[:8]

    return {
        "outer_polygon": outer_mm,
        "hole_polygons": holes_mm,
        "width_mm": round(float(bw * scale), 2),
        "height_mm": round(float(bh * scale), 2),
        "aspect_h_over_w": round(float(bh) / float(bw), 4),
        "outer_px_w": int(bw),
        "outer_px_h": int(bh),
        "hole_count": len(holes_mm),
    }
