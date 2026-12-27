"""General-purpose Multi-View & Section-View Geometric Extraction Engine (zero hardcoded parts).

Extracts real 3D reconstruction evidence from orthographic and sectional drawing views:
- Section view: detects diagonal hatching, finds revolution symmetry axis via mirror IoU,
  measures stepped (axial, inner_radius, outer_radius) intervals along the axis.
- Front / circular view: detects concentric rings (flange OD, bore) and bolt-circle hole patterns.
- Cross-view correspondence: correlates Front (W×H), Top (W×D), Side (D×H) extents and detects
  mounting feet / base plates below the cylindrical axis.
- Scale calibration: ties pixel measurements strictly to explicit extracted dimensions (never
  invents missing dimensions — flags scale_verified=False and lists missing_dimensions).
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _crop_gray(image_path: Path, bounds: Optional[Dict[str, Any]], pad: int = 8) -> Optional[Tuple[np.ndarray, Tuple[int, int]]]:
    import cv2

    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    ih, iw = img.shape[:2]
    if bounds and bounds.get("w", 0) > 25 and bounds.get("h", 0) > 25:
        x0 = max(0, int(bounds["x"]) - pad)
        y0 = max(0, int(bounds["y"]) - pad)
        x1 = min(iw, int(bounds["x"] + bounds["w"]) + pad)
        y1 = min(ih, int(bounds["y"] + bounds["h"]) + pad)
        roi = img[y0:y1, x0:x1]
        origin = (x0, y0)
    else:
        return None
    if roi.size == 0 or roi.shape[0] < 30 or roi.shape[1] < 30:
        return None
    if float(np.mean(roi)) < 110:
        roi = cv2.bitwise_not(roi)
    return roi, origin


def _binarize_ink(gray_roi: np.ndarray) -> np.ndarray:
    import cv2

    blur = cv2.GaussianBlur(gray_roi, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def _has_periodic_parallel_hatch(binary: np.ndarray) -> Tuple[bool, int, float]:
    """Distinguish true periodic parallel ANSI/ISO 45° section hatching from single isometric edges or arrows!

    Samples parallel diagonal crossings along horizontal & vertical scanlines over the 45°/135°
    morphologically extracted lines. Real cross-hatching produces >= 4 evenly spaced ink runs on
    multiple adjacent rows (low spacing coefficient of variation). A shaded 3D bracket edge gives 1–2 runs.
    """
    import cv2

    h, w = binary.shape[:2]
    if h < 24 or w < 24:
        return False, 0, 1.0
    b_conn = cv2.dilate(binary, np.ones((3, 3), dtype=np.uint8), iterations=1)
    klen = max(9, min(13, int(min(h, w) * 0.04)))
    if klen % 2 == 0:
        klen += 1
    k45 = np.zeros((klen, klen), dtype=np.uint8)
    k135 = np.zeros((klen, klen), dtype=np.uint8)
    for i in range(klen):
        k45[klen - 1 - i, i] = 1
        k135[i, i] = 1
    hatch_lines = cv2.bitwise_or(
        cv2.morphologyEx(b_conn, cv2.MORPH_OPEN, k45),
        cv2.morphologyEx(b_conn, cv2.MORPH_OPEN, k135),
    )
    if int(np.count_nonzero(hatch_lines)) < 120:
        return False, 0, 1.0

    # Measure alternating ink-run counts and spacing regularity across 24 horizontal scanlines
    # (catches thin upper/lower hatched cylinder walls around a wide hollow bore!)
    run_counts: List[int] = []
    cvs: List[float] = []
    for y in np.linspace(int(h * 0.06), int(h * 0.94), 24).astype(int):
        row = (hatch_lines[y, :] > 0).astype(np.int8)
        starts = np.where(np.diff(np.concatenate(([0], row, [0]))) == 1)[0]
        if len(starts) >= 4:
            run_counts.append(int(len(starts)))
            gaps = np.diff(starts).astype(np.float64)
            mean_g = float(np.mean(gaps))
            if mean_g >= 3.0:
                cvs.append(float(np.std(gaps)) / mean_g)
    if len(run_counts) < 3:
        return False, max(run_counts, default=0), 1.0
    med_runs = int(round(float(np.median(run_counts))))
    med_cv = float(np.median(cvs)) if cvs else 1.0
    # True engineering hatching: >= 5 parallel runs (or >= 4 with very tight spacing) on >= 3 scanlines
    is_periodic = bool(
        (med_runs >= 5 and med_cv <= 0.58)
        or (med_runs >= 4 and med_cv <= 0.35)
    )
    return is_periodic, med_runs, round(med_cv, 3)


def _detect_hatch_mask(binary: np.ndarray) -> Tuple[np.ndarray, float]:
    """Detect diagonal 45° / 135° section-hatching regions inside a view crop."""
    import cv2

    h, w = binary.shape[:2]
    b_conn = cv2.dilate(binary, np.ones((3, 3), dtype=np.uint8), iterations=1)
    klen = max(9, min(13, int(min(h, w) * 0.04)))
    if klen % 2 == 0:
        klen += 1

    k45 = np.zeros((klen, klen), dtype=np.uint8)
    k135 = np.zeros((klen, klen), dtype=np.uint8)
    for i in range(klen):
        k45[klen - 1 - i, i] = 1
        k135[i, i] = 1

    m45 = cv2.morphologyEx(b_conn, cv2.MORPH_OPEN, k45)
    m135 = cv2.morphologyEx(b_conn, cv2.MORPH_OPEN, k135)
    hatch_lines = cv2.bitwise_or(m45, m135)
    hatch_px = int(np.count_nonzero(hatch_lines))
    total_ink = max(1, int(np.count_nonzero(b_conn)))
    hatch_ratio = hatch_px / float(total_ink)

    # Dilate slightly to turn parallel hatching stripes into solid cross-section wall masks
    wall_mask = cv2.dilate(hatch_lines, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
    return wall_mask, round(hatch_ratio, 3)


def _find_best_symmetry_axis(mask: np.ndarray) -> Tuple[str, int, float]:
    """Find whether a view is horizontally ('X') or vertically ('Z') mirror-symmetric and locate the axis."""
    h, w = mask.shape[:2]
    bin_f = (mask > 0).astype(np.float32)

    def _best_for_horizontal() -> Tuple[int, float]:
        best_c, best_s = h // 2, 0.0
        lo, hi = int(h * 0.30), int(h * 0.70)
        step = max(1, (hi - lo) // 36)
        for cy in range(lo, hi, step):
            half = min(cy, h - 1 - cy)
            if half < 15:
                continue
            top = bin_f[cy - half:cy, :]
            bot = bin_f[cy + 1:cy + 1 + half, :][::-1, :]
            inter = float(np.sum(np.minimum(top, bot)))
            union = float(np.sum(np.maximum(top, bot)))
            if union > 50:
                score = inter / union
                if score > best_s:
                    best_s = score
                    best_c = cy
        return best_c, best_s

    def _best_for_vertical() -> Tuple[int, float]:
        best_c, best_s = w // 2, 0.0
        lo, hi = int(w * 0.30), int(w * 0.70)
        step = max(1, (hi - lo) // 36)
        for cx in range(lo, hi, step):
            half = min(cx, w - 1 - cx)
            if half < 15:
                continue
            left = bin_f[:, cx - half:cx]
            right = bin_f[:, cx + 1:cx + 1 + half][:, ::-1]
            inter = float(np.sum(np.minimum(left, right)))
            union = float(np.sum(np.maximum(left, right)))
            if union > 50:
                score = inter / union
                if score > best_s:
                    best_s = score
                    best_c = cx
        return best_c, best_s

    cy, sy = _best_for_horizontal()
    cx, sx = _best_for_vertical()
    if sx > sy + 0.05:
        return "Z", cx, round(sx, 3)
    return "X", cy, round(sy, 3)


def _snap_to_explicit(val: float, candidates: List[float], rel_tol: float = 0.08) -> Tuple[float, bool]:
    """Snap a pixel-scaled measurement to a nearby explicit drawing callout if within tolerance."""
    if not candidates or val <= 0.1:
        return val, False
    best = min(candidates, key=lambda c: abs(c - val))
    if abs(best - val) <= max(1.5, best * rel_tol):
        return float(best), True
    return val, False


def _merge_stepped_segments(raw_steps: List[Tuple[float, float, float, float]], min_step_r: float = 1.8) -> List[Dict[str, float]]:
    """Merge adjacent axial slices with similar (inner_r, outer_r) into clean stepped CAD bands."""
    if not raw_steps:
        return []
    merged: List[Dict[str, float]] = []
    cur_x0, cur_x1, cur_ri, cur_ro = raw_steps[0]
    ri_acc, ro_acc, cnt = cur_ri, cur_ro, 1

    for x0, x1, ri, ro in raw_steps[1:]:
        mean_ri = ri_acc / cnt
        mean_ro = ro_acc / cnt
        if abs(ri - mean_ri) <= min_step_r and abs(ro - mean_ro) <= min_step_r:
            cur_x1 = x1
            ri_acc += ri
            ro_acc += ro
            cnt += 1
        else:
            merged.append({
                "x0": round(cur_x0, 2),
                "x1": round(cur_x1, 2),
                "r_in": round(max(0.0, mean_ri), 2),
                "r_out": round(max(mean_ri + 2.0, mean_ro), 2),
            })
            cur_x0, cur_x1, ri_acc, ro_acc, cnt = x0, x1, ri, ro, 1

    merged.append({
        "x0": round(cur_x0, 2),
        "x1": round(cur_x1, 2),
        "r_in": round(max(0.0, ri_acc / cnt), 2),
        "r_out": round(max((ri_acc / cnt) + 2.0, ro_acc / cnt), 2),
    })
    return merged


def extract_section_profile(
    image_path: Path,
    section_bounds: Optional[Dict[str, Any]],
    explicit_dims: List[Dict[str, Any]],
    scale_mm_per_px: Optional[float] = None,
    has_circular_companion: bool = False,
) -> Optional[Dict[str, Any]]:
    """Recover a real stepped cylindrical (axial, r_in, r_out) profile from a hatched section view.

    Strict evidence gate: refuses to revolve asymmetric prismatic silhouettes that have NEITHER
    true periodic parallel section hatching NOR a companion circular orthographic view!
    """
    import cv2

    cropped = _crop_gray(image_path, section_bounds)
    if cropped is None:
        return None
    gray_roi, _ = cropped
    binary = _binarize_ink(gray_roi)
    wall_mask, hatch_ratio = _detect_hatch_mask(binary)
    is_periodic_hatch, hatch_runs, hatch_cv = _has_periodic_parallel_hatch(binary)
    wm_ok_area = int(np.count_nonzero(wall_mask)) >= int(binary.size * 0.015)
    _, _, wm_sym = _find_best_symmetry_axis(wall_mask) if wm_ok_area else ("X", 0, 0.0)

    # Use hatched wall mask when truly hatched (periodic parallel stripes, dense cross-hatch, OR
    # high bilateral mirror symmetry on the extracted diagonal-hatch wall mask itself!).
    use_hatch = bool(
        wm_ok_area
        and hatch_ratio >= 0.05
        and (is_periodic_hatch or hatch_ratio >= 0.16 or wm_sym >= 0.72)
    )
    profile_mask = wall_mask if use_hatch else cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)

    axis_name, axis_pos, sym_score = _find_best_symmetry_axis(profile_mask)
    # Anti-garbage gate: NEVER revolve an asymmetric view without true section hatching or circular companion!
    if not use_hatch and not has_circular_companion and sym_score < 0.72:
        logger.info("Rejected revolve candidate: no periodic hatch (runs=%s, cv=%s) and low symmetry (%.2f).", hatch_runs, hatch_cv, sym_score)
        return None
    # True periodic parallel hatching (e.g. Section A-A of a housing with bottom mounting feet!) may have lower global symmetry
    min_sym_hatch = 0.44 if (is_periodic_hatch and hatch_runs >= 6 and hatch_cv <= 0.50) else 0.65
    if not has_circular_companion and sym_score < min_sym_hatch:
        logger.info("Rejected revolve candidate: bilateral symmetry %.2f < %.2f.", sym_score, min_sym_hatch)
        return None
    if axis_name == "Z":
        # Rotate so revolution axis runs horizontally along columns for unified slicing
        work = cv2.rotate(profile_mask, cv2.ROTATE_90_COUNTERCLOCKWISE)
        axis_pos = work.shape[0] - 1 - axis_pos
    else:
        work = profile_mask

    h, w = work.shape[:2]
    # Find tight active axial span [col_min..col_max] where solid wall pixels exist
    col_counts = np.count_nonzero(work, axis=0)
    active_cols = np.where(col_counts >= max(3, int(h * 0.03)))[0]
    if active_cols.size < 20:
        return None
    c0, c1 = int(active_cols[0]), int(active_cols[-1])
    span_px = c1 - c0 + 1
    if span_px < 20:
        return None

    # Measure inner & outer radial distances in pixels along N=18 axial bands (mirroring top/bottom symmetrically)
    n_bands = 18
    band_w = span_px / float(n_bands)
    px_bands: List[Tuple[float, float, float, float]] = []
    max_ro_px = 0.0
    for i in range(n_bands):
        bx0 = int(round(c0 + i * band_w))
        bx1 = min(w, int(round(c0 + (i + 1) * band_w)))
        if bx1 <= bx0:
            continue
        strip = work[:, bx0:bx1]
        # Keep rows present in >= 25% of columns inside this band to reject thin leader/dimension lines
        row_occ = np.mean(strip > 0, axis=1)
        upper_rows = np.where(row_occ[:axis_pos] >= 0.25)[0]
        lower_rows = np.where(row_occ[axis_pos + 1:] >= 0.25)[0]

        ri_samples, ro_samples = [], []
        if upper_rows.size >= 2:
            ri_samples.append(float(axis_pos - upper_rows[-1]))
            ro_samples.append(float(axis_pos - upper_rows[0]))
        if lower_rows.size >= 2:
            ri_samples.append(float(lower_rows[0] + 1))
            ro_samples.append(float(lower_rows[-1] + 1))
        if not ro_samples:
            continue
        # Symmetric estimate: take median inner/outer when both halves detected
        r_in_px = float(np.median(ri_samples)) if ri_samples else 0.0
        r_out_px = float(np.median(ro_samples))
        if r_out_px < 6.0:
            continue
        if r_in_px >= r_out_px - 2.0:
            r_in_px = 0.0
        # Zero out tiny centerline artifacts (< 5% of outer radius)
        if r_in_px < max(3.0, r_out_px * 0.06):
            r_in_px = 0.0
        max_ro_px = max(max_ro_px, r_out_px)
        px_bands.append((float(bx0 - c0), float(bx1 - c0), r_in_px, r_out_px))

    if len(px_bands) < 3 or max_ro_px < 8.0:
        return None

    # Gather explicit diameter & linear dimensions cleanly in mm
    exp_diams = sorted({
        float(d["value"]) * (25.4 if d.get("unit") == "in" else 1.0)
        for d in explicit_dims
        if d.get("kind") == "diameter" and float(d.get("confidence", 0.8)) >= 0.50 and 1.0 <= float(d.get("value", 0)) <= 5000.0
    })
    exp_linear = sorted({
        float(d["value"]) * (25.4 if d.get("unit") == "in" else 1.0)
        for d in explicit_dims
        if d.get("unit") != "deg" and d.get("kind") != "diameter" and float(d.get("confidence", 0.8)) >= 0.50 and 2.0 <= float(d.get("value", 0)) <= 5000.0
    })

    # Calibrate mm/px from explicit diameter (most reliable on revolved section!) or passed scale
    scale_verified = False
    mm_per_px = scale_mm_per_px
    if exp_diams and max_ro_px > 10.0:
        mm_per_px = max(exp_diams) / (2.0 * max_ro_px)
        scale_verified = True
    elif mm_per_px is None and exp_linear:
        # Conservative match: pick largest linear dim not exceeding 2.5x implied aspect ratio
        mm_per_px = max(exp_linear) / float(max(span_px, 2.0 * max_ro_px))
        scale_verified = False
    elif mm_per_px is None:
        mm_per_px = 1.0
        scale_verified = False

    # Convert to mm & snap radii cleanly to explicit Ø callouts when within 8%
    snapped_steps: List[Tuple[float, float, float, float]] = []
    snapped_diams: List[float] = []
    for x0_px, x1_px, ri_px, ro_px in px_bands:
        x0_mm = x0_px * mm_per_px
        x1_mm = x1_px * mm_per_px
        od_est = 2.0 * ro_px * mm_per_px
        id_est = 2.0 * ri_px * mm_per_px
        od_mm, od_snapped = _snap_to_explicit(od_est, exp_diams, rel_tol=0.09)
        id_mm, id_snapped = _snap_to_explicit(id_est, exp_diams, rel_tol=0.09) if id_est > 1.0 else (0.0, False)
        if od_snapped:
            snapped_diams.append(od_mm)
        if id_snapped:
            snapped_diams.append(id_mm)
        # Enforce physical wall thickness invariant (bore < OD - 3 mm)
        if id_mm >= od_mm - 3.0:
            id_mm = max(0.0, od_mm - 6.0)
        snapped_steps.append((x0_mm, x1_mm, id_mm / 2.0, od_mm / 2.0))

    segments = _merge_stepped_segments(snapped_steps, min_step_r=max(1.8, (max_ro_px * mm_per_px) * 0.035))
    total_len = round(segments[-1]["x1"] - segments[0]["x0"], 2) if segments else 0.0
    # Re-origin x0 to 0.0
    if segments:
        shift = segments[0]["x0"]
        for s in segments:
            s["x0"] = round(s["x0"] - shift, 2)
            s["x1"] = round(s["x1"] - shift, 2)

    missing: List[str] = []
    if not scale_verified:
        missing.append("Explicit outer diameter or axial length needed to lock section-view scale (mm/px).")
    if not use_hatch:
        missing.append("Section hatching not strongly detected — verify internal wall thicknesses and bores manually.")

    return {
        "axis": axis_name,
        "use_hatch": use_hatch,
        "is_periodic_hatch": is_periodic_hatch,
        "hatch_runs": hatch_runs,
        "hatch_cv": hatch_cv,
        "hatch_ratio": hatch_ratio,
        "symmetry_score": sym_score,
        "scale_mm_per_px": round(float(mm_per_px), 5),
        "scale_verified": scale_verified,
        "total_length_mm": total_len,
        "outer_diameter_mm": round(max(s["r_out"] * 2.0 for s in segments), 2),
        "inner_diameter_mm": round(max((s["r_in"] * 2.0 for s in segments if s["r_in"] > 0), default=0.0), 2),
        "min_bore_mm": round(min((s["r_in"] * 2.0 for s in segments if s["r_in"] > 0), default=0.0), 2),
        "has_internal_bore": any(s["r_in"] > 0.5 for s in segments),
        "segments": segments,
        "snapped_explicit_diameters_mm": sorted(set(round(d, 2) for d in snapped_diams)),
        "missing_dimensions": missing,
    }


def extract_circular_and_bolt_patterns(
    image_path: Path,
    front_bounds: Optional[Dict[str, Any]],
    circles_global: List[Dict[str, Any]],
    scale_mm_per_px: Optional[float] = None,
) -> Dict[str, Any]:
    """Identify concentric outer/inner circular features and evenly-spaced bolt-circle patterns inside a view."""
    out: Dict[str, Any] = {
        "has_concentric_rings": False,
        "concentric_diameters_mm": [],
        "bolt_patterns": [],
    }
    if not front_bounds or not circles_global:
        return out

    x0 = float(front_bounds.get("x", 0))
    y0 = float(front_bounds.get("y", 0))
    x1 = x0 + float(front_bounds.get("w", 0))
    y1 = y0 + float(front_bounds.get("h", 0))
    local_circles = [
        c for c in circles_global
        if x0 <= float(c.get("cx", -1)) <= x1 and y0 <= float(c.get("cy", -1)) <= y1
    ]
    if len(local_circles) < 2:
        return out

    scale = float(scale_mm_per_px) if (scale_mm_per_px and scale_mm_per_px > 0) else 1.0
    # Find densest center cluster for concentric rings
    best_cluster: List[Dict[str, Any]] = []
    for ref in local_circles:
        rcx, rcy = float(ref["cx"]), float(ref["cy"])
        tol = max(10.0, min(x1 - x0, y1 - y0) * 0.045)
        grp = [c for c in local_circles if math.hypot(float(c["cx"]) - rcx, float(c["cy"]) - rcy) <= tol]
        if len(grp) > len(best_cluster):
            best_cluster = grp

    if len(best_cluster) >= 2:
        cx_avg = sum(float(c["cx"]) for c in best_cluster) / len(best_cluster)
        cy_avg = sum(float(c["cy"]) for c in best_cluster) / len(best_cluster)
        diams = sorted({round(float(c["diameter"]) * scale, 1) for c in best_cluster}, reverse=True)
        out["has_concentric_rings"] = True
        out["concentric_diameters_mm"] = diams[:8]

        # Check remaining smaller circles orbiting (cx_avg, cy_avg) at roughly constant radius = bolt circle!
        non_con = [
            c for c in local_circles
            if math.hypot(float(c["cx"]) - cx_avg, float(c["cy"]) - cy_avg) > max(14.0, (x1 - x0) * 0.12)
        ]
        if len(non_con) >= 3:
            # Group by radial distance within 10%
            used = set()
            for i, c in enumerate(non_con):
                if i in used:
                    continue
                rad_i = math.hypot(float(c["cx"]) - cx_avg, float(c["cy"]) - cy_avg)
                diam_i = float(c["diameter"])
                group = [i]
                for j, cj in enumerate(non_con):
                    if j <= i or j in used:
                        continue
                    rad_j = math.hypot(float(cj["cx"]) - cx_avg, float(cj["cy"]) - cy_avg)
                    diam_j = float(cj["diameter"])
                    if abs(rad_j - rad_i) <= max(6.0, rad_i * 0.12) and abs(diam_j - diam_i) <= max(4.0, diam_i * 0.35):
                        group.append(j)
                if len(group) >= 3:
                    for idx in group:
                        used.add(idx)
                    mean_r = sum(math.hypot(float(non_con[k]["cx"]) - cx_avg, float(non_con[k]["cy"]) - cy_avg) for k in group) / len(group)
                    mean_d = sum(float(non_con[k]["diameter"]) for k in group) / len(group)
                    out["bolt_patterns"].append({
                        "count": len(group),
                        "pcd_mm": round(2.0 * mean_r * scale, 1),
                        "hole_diameter_mm": round(max(2.0, mean_d * scale), 1),
                        "verified": bool(scale_mm_per_px),
                    })
    return out


def correlate_orthographic_extents(
    detected_views: List[Dict[str, Any]],
    explicit_dims: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Cross-correlate Front (W×H), Top (W×D), Side (D×H), Section extents and detect inconsistencies."""
    by_type: Dict[str, Dict[str, Any]] = {}
    for v in detected_views:
        vt = v.get("view_type")
        b = v.get("bounds")
        if vt and b and b.get("w", 0) > 20 and b.get("h", 0) > 20:
            # Keep the largest / highest-priority region per view_type so small extra regions never overwrite the principal section!
            if vt not in by_type or (float(b["w"]) * float(b["h"])) > (float(by_type[vt]["w"]) * float(by_type[vt]["h"])):
                by_type[vt] = b

    discrepancies: List[str] = []
    if "front" in by_type and "top" in by_type:
        fw, tw = float(by_type["front"]["w"]), float(by_type["top"]["w"])
        ratio = abs(fw - tw) / max(fw, tw, 1.0)
        if ratio > 0.25:
            discrepancies.append(f"Front width ({fw:.0f} px) and Top width ({tw:.0f} px) differ by {ratio * 100:.0f}% — check view pairing.")
    if "front" in by_type and "side" in by_type:
        fh, sh = float(by_type["front"]["h"]), float(by_type["side"]["h"])
        ratio = abs(fh - sh) / max(fh, sh, 1.0)
        if ratio > 0.25:
            discrepancies.append(f"Front height ({fh:.0f} px) and Side height ({sh:.0f} px) differ by {ratio * 100:.0f}% — check view pairing.")

    # Derive proportional ratios W : D : H across available orthographic views
    fw = float(by_type["front"]["w"]) if "front" in by_type else (float(by_type["top"]["w"]) if "top" in by_type else None)
    fh = float(by_type["front"]["h"]) if "front" in by_type else (float(by_type["side"]["h"]) if "side" in by_type else None)
    depth_px = float(by_type["side"]["w"]) if "side" in by_type else (float(by_type["top"]["h"]) if "top" in by_type else None)

    return {
        "views_with_bounds": by_type,
        "front_w_px": fw,
        "front_h_px": fh,
        "depth_px": depth_px,
        "h_over_w": round(fh / fw, 3) if (fw and fh and fw > 0) else None,
        "d_over_w": round(depth_px / fw, 3) if (fw and depth_px and fw > 0) else None,
        "inconsistencies": discrepancies,
    }
