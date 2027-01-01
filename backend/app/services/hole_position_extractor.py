"""General-purpose Hole Center Position Extraction & Scale Calibration Engine.

Phase 3 rules (ZERO `hole_margin` proportion guessing!):
  - Vector PDF: exact circle centers from PyMuPDF `get_drawings()` cubic Bézier chains (`source="vector"`).
  - Raster PDF / PNG / JPG: sub-pixel contour-moment circle centers inside the detected Top-view
    envelope rectangle (`source="raster-measured"`), supplemented by Canny-verified Hough circles.
  - Scale calibration checks independent X and Y scales against explicit envelope `L × W`:
    if `|sx - sy| / max(sx, sy) > 0.005` (±0.5%), returns `calibrated=False` -> NEEDS CLARIFICATION.
  - Cross-checks measured centers against any explicit position callouts: disagreement `> 0.1 mm`
    -> NEEDS CLARIFICATION naming the hole and both values (never silently averaged).
  - Pattern inference (`source="pattern-inferred"`) is recorded ONLY when explicit quantity prefix,
    equal diameters, and symmetric detected centers all agree within tolerance.
  - Phase 12 counting only: concentric/duplicate circles at one center count as ONE hole
    feature (all diameters recorded); envelope/mostly-outside circles are excluded; the
    quantity cross-check compares distinct centers and still reports any genuine mismatch.
    The ±0.5% scale gate and ±0.1 mm position cross-check are unchanged.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SCALE_RESIDUAL_MAX_REL = 0.005  # ±0.5% independent X/Y scale agreement
POSITION_CALLOUT_TOL_MM = 0.1   # ±0.1 mm callout cross-check tolerance
SYMMETRY_TOL_MM = 0.75          # tolerance for labeling equal symmetric measured holes as pattern-inferred
# Phase 12 (counting/clustering correctness ONLY; the ±0.5% scale gate and the
# ±0.1 mm position cross-check above are untouched): concentric circles
# (counterbore / spotface / thread / pitch circle) and exact duplicate circles
# at one center are ONE hole feature, not one hole per drawn circle.
CONCENTRIC_CENTER_TOL_PX = 3.0  # centers closer than this (or 15% of the smaller diameter) are one feature


def _dedup_circles(circles: List[Dict[str, Any]], min_dist_px: float = 6.0) -> List[Dict[str, Any]]:
    """Collapse inner/outer stroke-border duplicate contours of the same physical circle.

    Phase 12: only near-equal diameters collapse here. A concentric circle of a
    clearly different diameter (counterbore/spotface/thread) is kept separate
    so `_cluster_hole_circles` can record it as one feature with multiple
    diameters instead of averaging it into a fictitious diameter.
    """
    kept: List[Dict[str, Any]] = []
    # Group nearby centers and average their stroke radii so ink thickness cancels out cleanly!
    groups: List[List[Dict[str, Any]]] = []
    for c in circles:
        placed = False
        for g in groups:
            cx0 = sum(x["cx"] for x in g) / len(g)
            cy0 = sum(x["cy"] for x in g) / len(g)
            d0 = sum(x["diameter"] for x in g) / len(g)
            same_diameter = abs(c["diameter"] - d0) <= max(5.0, 0.25 * min(c["diameter"], d0))
            if same_diameter and math.hypot(c["cx"] - cx0, c["cy"] - cy0) < max(min_dist_px, g[0]["radius"] * 0.45):
                g.append(c)
                placed = True
                break
        if not placed:
            groups.append([c])
    for g in groups:
        kept.append({
            "cx": sum(x["cx"] for x in g) / len(g),
            "cy": sum(x["cy"] for x in g) / len(g),
            "radius": sum(x["radius"] for x in g) / len(g),
            "diameter": sum(x["diameter"] for x in g) / len(g),
            "source": g[0].get("source", "raster-measured"),
        })
    return kept


def _cluster_hole_circles(
    circles: List[Dict[str, Any]],
    expected_diameter_px: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Cluster detected circles into distinct hole features by center (Phase 12).

    Circles sharing a center — exact duplicates, counterbore/spotface/thread
    concentric circles, pitch circles — are ONE hole feature carrying every
    distinct diameter found at that center. The representative diameter is the
    one matching the explicit callout diameter when known, otherwise the
    smallest (the through hole). Centers farther apart than the tolerance stay
    separate features, so a genuine count mismatch is never suppressed: the
    tolerance is capped well below one diameter, and two distinct
    non-overlapping holes cannot have centers that close.
    """
    clusters: List[List[Dict[str, Any]]] = []
    for c in circles:
        d_c = float(c.get("diameter") or 2.0 * float(c.get("radius") or 0.0))
        placed = False
        for cl in clusters:
            cx0 = sum(float(x["cx"]) for x in cl) / len(cl)
            cy0 = sum(float(x["cy"]) for x in cl) / len(cl)
            d_min = min(float(x.get("diameter") or 2.0 * float(x.get("radius") or 0.0)) for x in cl)
            tol = max(CONCENTRIC_CENTER_TOL_PX, 0.15 * min(d_c, d_min))
            if math.hypot(float(c["cx"]) - cx0, float(c["cy"]) - cy0) <= tol:
                cl.append(c)
                placed = True
                break
        if not placed:
            clusters.append([c])

    features: List[Dict[str, Any]] = []
    for cl in clusters:
        # Band near-equal diameters (exact duplicates / stroke borders) into one
        # averaged diameter; clearly different diameters stay distinct bands.
        bands: List[List[float]] = []
        for d in sorted(float(x.get("diameter") or 2.0 * float(x.get("radius") or 0.0)) for x in cl):
            if bands and d - (sum(bands[-1]) / len(bands[-1])) <= max(4.0, 0.20 * (sum(bands[-1]) / len(bands[-1]))):
                bands[-1].append(d)
            else:
                bands.append([d])
        diameters = [sum(b) / len(b) for b in bands]
        if expected_diameter_px and expected_diameter_px > 0:
            rep_d = min(diameters, key=lambda d: abs(d - expected_diameter_px))
        else:
            rep_d = diameters[0]
        features.append({
            "cx": sum(float(x["cx"]) for x in cl) / len(cl),
            "cy": sum(float(x["cy"]) for x in cl) / len(cl),
            "radius": rep_d / 2.0,
            "diameter": rep_d,
            "concentric_diameters_px": diameters,
            "circle_count": len(cl),
            "source": cl[0].get("source", "raster-measured"),
        })
    return features


def _circle_inside_view(c: Dict[str, Any], top_r: Dict[str, float]) -> bool:
    """True when a circle can be a hole in this view (Phase 12 counting only).

    Excludes the view envelope itself (a circle spanning the whole view is the
    outer boundary, not a hole) and circles mostly outside the view rectangle
    (geometry belonging to an adjacent/iso view). A real hole lies inside the
    material, so only a generous overflow beyond the envelope is excluded.
    """
    d = float(c.get("diameter") or 2.0 * float(c.get("radius") or 0.0))
    if d >= 0.97 * min(top_r["w"], top_r["h"]):
        return False
    r = d / 2.0
    overflow = max(
        top_r["x"] - (float(c["cx"]) - r),
        (float(c["cx"]) + r) - (top_r["x"] + top_r["w"]),
        top_r["y"] - (float(c["cy"]) - r),
        (float(c["cy"]) + r) - (top_r["y"] + top_r["h"]),
    )
    return overflow <= max(4.0, 0.35 * r)


def _aspect_residual(rect: Dict[str, float], length_mm: float,
                     width_mm: float) -> Tuple[float, bool]:
    """Relative aspect mismatch vs envelope, best orientation.

    Returns (residual, rotated): rotated means the rectangle's long
    axis carries the envelope width (plan drawn turned 90 degrees).
    """
    if rect["w"] <= 0 or rect["h"] <= 0 or length_mm <= 0 or width_mm <= 0:
        return 1.0, False
    draw = rect["w"] / rect["h"]
    normal = abs(draw - length_mm / width_mm) / max(draw, length_mm / width_mm)
    turned = abs(draw - width_mm / length_mm) / max(draw, width_mm / length_mm)
    return (normal, False) if normal <= turned else (turned, True)


def _select_plan_rect(rects: List[Dict[str, float]], length_mm: float,
                      width_mm: float) -> Tuple[Dict[str, float], bool]:
    """Pick the plan-view rectangle by envelope-aspect evidence.

    Phase 35: the largest rectangle on a catalog sheet is often a
    table/title column, not the plan view; picking it produced a
    92% scale residual and a CHECK_C crop over the table.  A true
    plan rectangle's aspect matches the explicit envelope aspect
    (either orientation).  Among aspect-consistent candidates
    (<=20% residual, generous for dimension-furniture inflation)
    the largest wins; with none, the largest rectangle stands and
    the +-0.5% calibration gate reports the failure as before.
    """
    scored = [(r, *_aspect_residual(r, length_mm, width_mm))
              for r in rects]
    consistent = [(r, res, rot) for r, res, rot in scored
                  if res <= 0.20]
    if consistent:
        r, _res, rot = max(
            consistent,
            key=lambda t: (t[0]["w"] * t[0]["h"]) / (1.0 + 4.0 * t[1]))
        return r, rot
    return max(rects, key=lambda r: r["w"] * r["h"]), False


def _find_clean_ortho_rects(image_path: Path, length_mm: float = 0.0,
                            width_mm: float = 0.0) -> Tuple[Optional[Dict[str, float]], Optional[Dict[str, float]], Tuple[int, int]]:
    """Detect pure Top-view and Front-view geometry rectangles (ignoring nearby dimension text)."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None, (0, 0)
    h, w = img.shape[:2]
    if float(np.mean(img)) < 110:
        img = cv2.bitwise_not(img)
    _, th = cv2.threshold(cv2.GaussianBlur(img, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Extract closed external + inner cavity rectangles to compute true stroke-centerline edges!
    # A stroked rectangle (thickness t px) has outer boundary (x, y, w, h) and inner white cavity
    # (x+t, y+t, w-2t, h-2t); averaging them mathematically cancels stroke thickness without bias!
    cnts, hier = cv2.findContours(th, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    rects: List[Dict[str, float]] = []
    if hier is None:
        return None, None, (w, h)
    h_arr = hier[0]
    for idx, cnt in enumerate(cnts):
        # Only top-level external contours (parent == -1)
        if int(h_arr[idx][3]) != -1:
            continue
        area = cv2.contourArea(cnt)
        if area < (w * h) * 0.0025 or area > (w * h) * 0.65:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw > w * 0.90 and bh > h * 0.85:
            continue
        fill = area / max(float(bw * bh), 1.0)
        if fill < 0.85:
            continue
        # Outer edge medians
        pts = cnt.reshape(-1, 2).astype(np.float64)
        ox_lo = float(np.median(pts[pts[:, 0] <= x + 2, 0])) if np.any(pts[:, 0] <= x + 2) else float(x)
        ox_hi = float(np.median(pts[pts[:, 0] >= x + bw - 3, 0])) if np.any(pts[:, 0] >= x + bw - 3) else float(x + bw - 1)
        oy_lo = float(np.median(pts[pts[:, 1] <= y + 2, 1])) if np.any(pts[:, 1] <= y + 2) else float(y)
        oy_hi = float(np.median(pts[pts[:, 1] >= y + bh - 3, 1])) if np.any(pts[:, 1] >= y + bh - 3) else float(y + bh - 1)

        # Find largest inner white cavity child contour (represents inner edge of the stroked rectangle)
        x_lo, x_hi, y_lo, y_hi = ox_lo, ox_hi, oy_lo, oy_hi
        child_idx = int(h_arr[idx][2])
        best_child = None
        best_c_area = 0.0
        while child_idx != -1:
            ca = cv2.contourArea(cnts[child_idx])
            if ca > best_c_area:
                best_c_area = ca
                best_child = cnts[child_idx]
            child_idx = int(h_arr[child_idx][0])
        if best_child is not None and best_c_area >= area * 0.60:
            ix, iy, ibw, ibh = cv2.boundingRect(best_child)
            ipts = best_child.reshape(-1, 2).astype(np.float64)
            ix_lo = float(np.median(ipts[ipts[:, 0] <= ix + 2, 0])) if np.any(ipts[:, 0] <= ix + 2) else float(ix)
            ix_hi = float(np.median(ipts[ipts[:, 0] >= ix + ibw - 3, 0])) if np.any(ipts[:, 0] >= ix + ibw - 3) else float(ix + ibw - 1)
            iy_lo = float(np.median(ipts[ipts[:, 1] <= iy + 2, 1])) if np.any(ipts[:, 1] <= iy + 2) else float(iy)
            iy_hi = float(np.median(ipts[ipts[:, 1] >= iy + ibh - 3, 1])) if np.any(ipts[:, 1] >= iy + ibh - 3) else float(iy + ibh - 1)
            x_lo = 0.5 * (ox_lo + ix_lo)
            x_hi = 0.5 * (ox_hi + ix_hi)
            y_lo = 0.5 * (oy_lo + iy_lo)
            y_hi = 0.5 * (oy_hi + iy_hi)

        rects.append({
            "x": x_lo,
            "y": y_lo,
            "w": max(1.0, x_hi - x_lo),
            "h": max(1.0, y_hi - y_lo),
            "cx": 0.5 * (x_lo + x_hi),
            "cy": 0.5 * (y_lo + y_hi),
            "area": float(area),
        })

    if not rects:
        return None, None, (w, h)

    # Plan candidate by envelope-aspect evidence (Phase 35), then
    # find the width-aligned Front view below/above it.
    if length_mm > 0 and width_mm > 0:
        top_r, _rot = _select_plan_rect(rects, length_mm, width_mm)
        top_r = dict(top_r, _rotated=_rot)
    else:
        rects.sort(key=lambda r: r["area"], reverse=True)
        top_r = rects[0]
    front_r: Optional[Dict[str, float]] = None
    best_score = 1e9
    for cand in rects:
        if cand is top_r or (cand["x"] == top_r["x"]
                             and cand["y"] == top_r["y"]
                             and cand["w"] == top_r["w"]
                             and cand["h"] == top_r["h"]):
            continue
        w_diff = abs(cand["w"] - top_r["w"]) / max(top_r["w"], 1.0)
        cx_diff = abs(cand["cx"] - top_r["cx"]) / max(top_r["w"], 1.0)
        if w_diff <= 0.05 and cx_diff <= 0.08:
            score = w_diff + cx_diff
            if score < best_score:
                best_score = score
                front_r = cand
    # Order vertically: wider-height (plan/top) vs thinner (front
    # thickness view) -- only when no envelope aspect evidence
    # already identified the plan rectangle.
    if (front_r is not None and front_r["h"] > top_r["h"] * 1.15
            and not (length_mm > 0 and width_mm > 0)):
        top_r, front_r = front_r, top_r
    return top_r, front_r, (w, h)


def _detect_subpixel_holes_in_rect(
    image_path: Path,
    top_r: Dict[str, float],
    expected_d_px: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Detect closed circular hole contours strictly inside `top_r` with sub-pixel centroid accuracy."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return []
    if float(np.mean(img)) < 110:
        img = cv2.bitwise_not(img)
    h, w = img.shape[:2]
    pad = 2
    x0 = max(0, int(math.floor(top_r["x"])) + pad)
    y0 = max(0, int(math.floor(top_r["y"])) + pad)
    x1 = min(w, int(math.ceil(top_r["x"] + top_r["w"])) - pad)
    y1 = min(h, int(math.ceil(top_r["y"] + top_r["h"])) - pad)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return []
    roi = img[y0:y1, x0:x1]
    _, th = cv2.threshold(cv2.GaussianBlur(roi, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Use RETR_LIST on dark hole rings strictly inside Top view (ignore outer plate perimeter)
    cnts, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    raw: List[Dict[str, Any]] = []
    roi_area = float(roi.shape[0] * roi.shape[1])
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < 18.0 or area > roi_area * 0.70:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri <= 0.0:
            continue
        circ = 4.0 * math.pi * area / (peri * peri)
        if circ < 0.78:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if abs(bw - bh) > max(3.0, max(bw, bh) * 0.14):
            continue
        # Sub-pixel centroid from image moments (cancels quantization bias!)
        m = cv2.moments(cnt)
        if abs(m["m00"]) < 1e-6:
            continue
        cx = x0 + m["m10"] / m["m00"]
        cy = y0 + m["m01"] / m["m00"]
        r_eq = math.sqrt(area / math.pi)
        # Filter diameter if expected_d_px is tightly known (avoid picking tiny JPEG speckles)
        if expected_d_px is not None and expected_d_px > 4.0:
            if abs(r_eq * 2.0 - expected_d_px) > max(4.5, expected_d_px * 0.35):
                continue
        raw.append({
            "cx": float(cx),
            "cy": float(cy),
            "radius": float(r_eq),
            "diameter": float(r_eq * 2.0),
            "source": "raster-measured",
        })
    return _dedup_circles(raw, min_dist_px=max(5.0, (expected_d_px or 12.0) * 0.45))


def _check_symmetric_pattern(holes: List[Dict[str, Any]], expected_qty: Optional[int]) -> bool:
    """True only when explicit qty >= 2, equal diameters, and centers are symmetric about origin."""
    if expected_qty is None or expected_qty < 2 or len(holes) != expected_qty:
        return False
    ds = [float(h["diameter"]) for h in holes]
    if (max(ds) - min(ds)) > 0.25:
        return False
    # Check reflection symmetry across X or Y axis (every (x, y) has a mirror counterpart)
    xs = [float(h["cx_mm"]) for h in holes]
    ys = [float(h["cy_mm"]) for h in holes]
    if len(holes) == 2:
        return abs(xs[0] + xs[1]) <= SYMMETRY_TOL_MM and abs(ys[0] + ys[1]) <= SYMMETRY_TOL_MM
    if len(holes) == 4:
        ax = sorted(round(abs(x), 1) for x in xs)
        ay = sorted(round(abs(y), 1) for y in ys)
        return (ax[-1] - ax[0]) <= SYMMETRY_TOL_MM and (ay[-1] - ay[0]) <= SYMMETRY_TOL_MM
    return False


def extract_plate_holes_and_views(
    image_path: Path,
    length_mm: float,
    width_mm: float,
    height_mm: float,
    expected_hole_diameter_mm: Optional[float],
    expected_hole_count: Optional[int],
    pdf_vector_rects: Optional[List[Dict[str, float]]] = None,
    pdf_vector_circles: Optional[List[Dict[str, Any]]] = None,
    callout_positions: Optional[List[Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Extract calibrated hole centers + tight Top/Front view bounds from vector PDF or raster image.

    Returns dict:
      calibrated: bool
      scale_residual_rel: float | None
      scale_x_mm_per_px: float | None
      scale_y_mm_per_px: float | None
      view_bounds_map: {"top": {x,y,w,h}, "front": {x,y,w,h}}
      holes: [{id, label, x, y, diameter, depth, source, callout_delta_mm?}]
      issues: [str]   # any calibration/count/position failure -> NEEDS CLARIFICATION!
    """
    issues: List[str] = []
    vb: Dict[str, Dict[str, int]] = {}
    holes_out: List[Dict[str, Any]] = []
    is_vec_pdf = bool(pdf_vector_rects and len(pdf_vector_rects) >= 1)

    top_r: Optional[Dict[str, float]] = None
    front_r: Optional[Dict[str, float]] = None
    pad_px = 6

    rotated = False
    if is_vec_pdf:
        rects_sorted = sorted(pdf_vector_rects or [], key=lambda r: r["w"] * r["h"], reverse=True)
        top_r, rotated = _select_plan_rect(
            rects_sorted, length_mm, width_mm)
        for cand in rects_sorted:
            if cand is top_r:
                continue
            if abs(cand["w"] - top_r["w"]) / max(top_r["w"], 1.0) <= 0.05:
                front_r = cand
                break
        img_tmp = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        img_h, img_w = img_tmp.shape[:2] if img_tmp is not None else (2000, 2000)
    else:
        top_r, front_r, (img_w, img_h) = _find_clean_ortho_rects(
            image_path, length_mm, width_mm)
        rotated = bool(top_r and top_r.get("_rotated"))

    if top_r is None or top_r["w"] < 15.0 or top_r["h"] < 15.0:
        return {
            "calibrated": False,
            "scale_residual_rel": None,
            "scale_x_mm_per_px": None,
            "scale_y_mm_per_px": None,
            "view_bounds_map": {},
            "holes": [],
            "issues": ["Could not detect a clean Top-view envelope rectangle for pixel→mm hole calibration."],
            "raw_circle_count": 0,
            "excluded_circle_count": 0,
            "distinct_hole_centers": 0,
        }

    # Build tight geometry-only view bounds map (prevents nearby OCR text from polluting CHECK_A!)
    def _rect_to_vb(r: Dict[str, float]) -> Dict[str, int]:
        x0 = max(0, int(math.floor(r["x"])) - pad_px)
        y0 = max(0, int(math.floor(r["y"])) - pad_px)
        x1 = min(img_w, int(math.ceil(r["x"] + r["w"])) + pad_px)
        y1 = min(img_h, int(math.ceil(r["y"] + r["h"])) + pad_px)
        return {"x": x0, "y": y0, "w": max(1, x1 - x0), "h": max(1, y1 - y0)}

    vb["top"] = _rect_to_vb(top_r)
    if front_r is not None:
        vb["front"] = _rect_to_vb(front_r)

    # Independent X/Y scale calibration (handle 90° rotation cleanly)
    sx_0 = (width_mm if rotated else length_mm) / top_r["w"]
    sy_0 = (length_mm if rotated else width_mm) / top_r["h"]
    res_0 = abs(sx_0 - sy_0) / max(sx_0, sy_0, 1e-9)
    sx, sy, residual = sx_0, sy_0, res_0
    if not is_vec_pdf and residual > SCALE_RESIDUAL_MAX_REL:
        # Check if Top view stroke thickness (+/-1 px) accounts for tiny skew on low-res scans
        _lx = width_mm if rotated else length_mm
        _ly = length_mm if rotated else width_mm
        if abs((_lx / max(top_r["w"] - 1.0, 1.0)) - (_ly / max(top_r["h"] - 1.0, 1.0))) / max(sx_0, sy_0) < res_0:
            sx = _lx / max(top_r["w"] - 1.0, 1.0)
            sy = _ly / max(top_r["h"] - 1.0, 1.0)
            residual = abs(sx - sy) / max(sx, sy, 1e-9)

    calibrated = residual <= SCALE_RESIDUAL_MAX_REL
    if not calibrated:
        issues.append(
            f"Scale calibration residual {residual * 100.0:.2f}% exceeds ±0.5% tolerance "
            f"(sx={sx:.5f}, sy={sy:.5f} mm/px) — confirm envelope/scale before trusting measured hole centers."
        )

    # Verify Front view height matches explicit thickness callout when Front view exists
    if front_r is not None and height_mm > 0.5 and calibrated:
        h_meas = front_r["h"] * 0.5 * (sx + sy)
        h_tol = max(0.35 if is_vec_pdf else 1.0, height_mm * 0.04)
        if abs(h_meas - height_mm) > h_tol:
            issues.append(
                f"Front-view measured height ({h_meas:.2f} mm) disagrees with thickness callout ({height_mm:.2f} mm)."
            )

    # Extract hole circles inside Top view
    if is_vec_pdf:
        raw_circs = [
            c for c in (pdf_vector_circles or [])
            if top_r["x"] <= c["cx"] <= top_r["x"] + top_r["w"]
            and top_r["y"] <= c["cy"] <= top_r["y"] + top_r["h"]
        ]
        src_label = "vector"
    else:
        exp_d_px = (expected_hole_diameter_mm / (0.5 * (sx + sy))) if (expected_hole_diameter_mm and sx > 0) else None
        raw_circs = _detect_subpixel_holes_in_rect(image_path, top_r, expected_d_px=exp_d_px)
        src_label = "raster-measured"

    # Phase 12 counting reconciliation: drop circles that cannot be holes in
    # this view (envelope / mostly-outside adjacent-view geometry), then
    # cluster concentric + duplicate circles into distinct hole features.
    # The count cross-check below compares DISTINCT CENTERS to the callout.
    raw_circle_count = len(raw_circs)
    in_view_circs = [c for c in raw_circs if _circle_inside_view(c, top_r)]
    excluded_circle_count = raw_circle_count - len(in_view_circs)
    scale_avg = 0.5 * (sx + sy)
    exp_d_px_all = (expected_hole_diameter_mm / scale_avg) if (expected_hole_diameter_mm and scale_avg > 0) else None
    feature_circs = _cluster_hole_circles(in_view_circs, expected_diameter_px=exp_d_px_all)

    # Sort deterministically (top-to-bottom, left-to-right in part XY coords)
    cx_mid = top_r["cx"]
    cy_mid = top_r["cy"]
    measured: List[Dict[str, Any]] = []
    for c in feature_circs:
        hx = (float(c["cx"]) - cx_mid) * sx
        hy = (cy_mid - float(c["cy"])) * sy
        if rotated:
            hx, hy = hy, hx
        d_meas = float(c["diameter"]) * scale_avg
        # Round vector PDF coords tightly; raster to 0.05 mm precision
        d_use = round(expected_hole_diameter_mm, 3) if (expected_hole_diameter_mm and abs(d_meas - expected_hole_diameter_mm) <= max(0.15 if is_vec_pdf else 0.75, expected_hole_diameter_mm * 0.08)) else round(d_meas, 3)
        measured.append({
            "cx_mm": round(hx, 3),
            "cy_mm": round(hy, 3),
            "diameter": d_use,
            "measured_diameter_mm": round(d_meas, 3),
            "concentric_diameters_mm": [round(d * scale_avg, 3) for d in c.get("concentric_diameters_px", [float(c["diameter"])])],
            "circle_count": int(c.get("circle_count", 1)),
            "source": src_label,
        })
    measured.sort(key=lambda m: (round(m["cy_mm"], 1), round(m["cx_mm"], 1)))

    # Cross-check DISTINCT hole centers against explicit quantity prefix.
    # Concentric/duplicate circles already counted once above; a remaining
    # mismatch is genuine and is always reported, never suppressed.
    if expected_hole_count is not None and expected_hole_count > 0:
        # Phase 31 hole-count reconciliation: a quantity callout
        # counts holes of its diameter; bore/boss/seat circles at
        # other diameters are distinct features, not extra holes.
        # Count only centers carrying a concentric circle matching
        # the callout diameter (when known).
        _counted = measured
        if expected_hole_diameter_mm:
            _tol = max(0.35, expected_hole_diameter_mm * 0.08)
            _matching = [
                m for m in measured
                if any(abs(d - expected_hole_diameter_mm) <= _tol
                       for d in m.get("concentric_diameters_mm") or [])]
            # Diameter-filtered count only reconciles an excess
            # (bore/boss centers beyond the callout quantity).
            # When total centers already equal the quantity, a
            # raster diameter estimate must not invent a mismatch.
            if _matching and len(measured) != expected_hole_count:
                _counted = _matching
        if len(_counted) != expected_hole_count:
            detail = ""
            if raw_circle_count != len(measured):
                detail = (
                    f" ({raw_circle_count} circle(s) clustered into {len(measured)} distinct center(s);"
                    " concentric/duplicate circles counted once.)"
                )
            issues.append(
                f"Detected {len(_counted)} hole(s) inside Top view, but callout specifies {expected_hole_count}×.{detail}"
            )

    # Check if detected equal-diameter holes are symmetric when qty >= 2 (transparency label only)
    is_sym = _check_symmetric_pattern(measured, expected_hole_count)

    for idx, m in enumerate(measured, start=1):
        callout_delta: Optional[float] = None
        if callout_positions and idx - 1 < len(callout_positions):
            cp = callout_positions[idx - 1]
            callout_delta = round(math.hypot(m["cx_mm"] - float(cp["x"]), m["cy_mm"] - float(cp["y"])), 3)
            if callout_delta > POSITION_CALLOUT_TOL_MM:
                issues.append(
                    f"Hole 'hole_{idx}' measured center ({m['cx_mm']:.2f}, {m['cy_mm']:.2f}) mm disagrees with "
                    f"position callout ({float(cp['x']):.2f}, {float(cp['y']):.2f}) mm (Δ={callout_delta:.2f} mm > 0.1 mm)."
                )
        holes_out.append({
            "id": f"hole_{idx}",
            "label": f"Hole {idx} Ø{m['diameter']:g}",
            "x": m["cx_mm"],
            "y": m["cy_mm"],
            "diameter": m["diameter"],
            "depth": None,
            "count": 1,
            "position_source": m["source"],
            "pattern_symmetric": is_sym,
            "callout_delta_mm": callout_delta,
            # Phase 12 transparency: every diameter drawn at this center
            # (e.g. through + counterbore) and how many circles formed it.
            "concentric_diameters_mm": m["concentric_diameters_mm"],
            "circle_count": m["circle_count"],
        })

    return {
        "calibrated": calibrated,
        "scale_residual_rel": round(residual, 6),
        "scale_x_mm_per_px": round(sx, 6),
        "scale_y_mm_per_px": round(sy, 6),
        "view_bounds_map": vb,
        "holes": holes_out,
        "issues": issues,
        # Phase 12 counting transparency (additive keys).
        "raw_circle_count": raw_circle_count,
        "excluded_circle_count": excluded_circle_count,
        "distinct_hole_centers": len(holes_out),
    }
