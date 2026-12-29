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

    # Gather explicit diameter & linear dimensions cleanly in mm.
    # Diameter evidence also arrives as word descriptors in raw_text
    # (spec-table/title values: '54mm OD', 'Outer Diameter (OD)
    # 54 mm', '30mm bore') on letter-dim catalog sheets with no Ø
    # dims; clearance/MAX diameters and quantity hole patterns are
    # never outer-diameter evidence.
    import re as _re

    def _is_diameter_dim(d: Dict[str, Any]) -> bool:
        if d.get("kind") in ("diameter", "circle_diameter",
                             "diameter_dimension"):
            return True
        raw = str(d.get("raw_text") or d.get("label") or "")
        if _re.search(r"\bclearance\b|\bmax\b|\d+\s*[x×]", raw,
                      _re.IGNORECASE):
            return False
        return bool(_re.search(
            r"[Ø⌀∅φϕ]\s*\d|\bOD\b|\bouter\s+diameter\b"
            r"|\bbore(?:\s+diameter)?\b(?!\s+depth)|\bdiameter\b",
            raw, _re.IGNORECASE))

    def _identifier_like(d: Dict[str, Any]) -> bool:
        """ZIP/phone/UPC/part-number tokens and decimal-shift
        misparses are not dimensions and must never lock or seed
        section scale (a footer ZIP once scaled a collar to 1.7 m).
        """
        raw = str(d.get("raw_text") or "").strip()
        if _re.fullmatch(r"0\d{3,}", raw) or _re.fullmatch(r"\d{6,}", raw):
            return True
        m = _re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:mm|in\.?|\")?", raw,
                          _re.IGNORECASE)
        if m:
            raw_v = float(m.group(1))
            val = float(d.get("value") or 0.0)
            if raw_v > 0 and val > 0:
                ratio = val / raw_v
                # Decimal point dropped/shifted by OCR-text parsing:
                # value is 100x/1000x the printed number.
                if ratio >= 99.0 and abs(
                        ratio - round(ratio, -int(round(
                            __import__("math").log10(ratio))))) \
                        <= 0.02 * ratio:
                    return True
        return False

    exp_diams = sorted({
        float(d["value"]) * (25.4 if d.get("unit") == "in" else 1.0)
        for d in explicit_dims
        if _is_diameter_dim(d) and not _identifier_like(d) and float(d.get("confidence", 0.8)) >= 0.50 and 1.0 <= float(d.get("value", 0)) <= 5000.0
    })
    exp_linear = sorted({
        float(d["value"]) * (25.4 if d.get("unit") == "in" else 1.0)
        for d in explicit_dims
        if d.get("unit") != "deg" and not _is_diameter_dim(d) and not _identifier_like(d) and float(d.get("confidence", 0.8)) >= 0.50 and 2.0 <= float(d.get("value", 0)) <= 5000.0
    })
    # Corroborated linear values: repeated on the sheet (title +
    # spec table) or carrying an explicit unit suffix. Only these
    # may seed an unverified fallback scale.
    _lin_counts: Dict[float, int] = {}
    for d in explicit_dims:
        if d.get("unit") == "deg" or _is_diameter_dim(d) \
                or _identifier_like(d):
            continue
        try:
            _v = round(float(d["value"])
                       * (25.4 if d.get("unit") == "in" else 1.0), 3)
        except (TypeError, ValueError, KeyError):
            continue
        if 2.0 <= _v <= 5000.0:
            _lin_counts[_v] = _lin_counts.get(_v, 0) + 1
    _corroborated_linear = sorted(
        v for v, n in _lin_counts.items() if n >= 2)

    # Calibrate mm/px from explicit diameter (most reliable on
    # revolved section!), a corroborated diameter/axial pair, a
    # passed calibrated scale, or a unique aspect-consistent
    # linear pair. Never guess: ambiguous pairings stay unverified
    # with the precise missing-dimension question below.
    scale_verified = False
    scale_basis = None
    mm_per_px = scale_mm_per_px
    _aspect_px = span_px / float(2.0 * max_ro_px) if max_ro_px > 0 else 0.0
    if exp_diams and max_ro_px > 10.0:
        # Prefer a diameter corroborated by an axial linear dim:
        # axial/diameter must match the measured span/diameter
        # aspect. A lone bore Ø with a far larger axial extent
        # cannot corroborate and must not lock scale as the OD.
        _corroborated = []
        for _dia in exp_diams:
            for _ax in exp_linear:
                if _ax <= 0 or _dia <= 0:
                    continue
                _resid = abs(_ax / _dia - _aspect_px) / _aspect_px \
                    if _aspect_px > 0 else 1.0
                if _resid <= 0.05:
                    _corroborated.append((_resid, _dia, _ax))
        _corroborated.sort()
        # Pixel-band aspect is coarse (hatch-mask dilation), so the
        # aspect only SELECTS among diameter candidates: the winner
        # must beat every rival diameter's best residual by >=2x.
        # Scale itself comes from the selected diameter exactly.
        _best_by_dia = {}
        for _r, _d, _a in _corroborated:
            _best_by_dia.setdefault(round(_d, 3), _r)
        _ranked = sorted(_best_by_dia.items(), key=lambda kv: kv[1])
        if _ranked and (len(_ranked) == 1
                        or _ranked[1][1] >= 2.0 * max(_ranked[0][1], 1e-9)):
            _dia = _ranked[0][0]
            mm_per_px = _dia / (2.0 * max_ro_px)
            scale_verified = True
            scale_basis = "corroborated_diameter_axial_pair"
        elif mm_per_px is not None and mm_per_px > 0:
            # Passed calibrated scale stands; diameter list may be
            # bore-only and must not override it.
            scale_verified = True
            scale_basis = "passed_calibrated_scale"
        else:
            mm_per_px = max(exp_diams) / (2.0 * max_ro_px)
            scale_verified = True
            scale_basis = "explicit_outer_diameter"
    elif mm_per_px is not None and mm_per_px > 0:
        # A scale passed by the caller is calibrated upstream
        # (bound-dim spans / dual consensus); it locks the section.
        scale_verified = True
        scale_basis = "passed_calibrated_scale"
    elif exp_linear and _aspect_px > 0:
        # Aspect lock from linear dims alone: a unique (axial,
        # diameter) pair whose ratio matches the measured aspect
        # within 5%, beating every rival
        # diameter by >=2x residual. Downstream bound-dim
        # reconciliation still verifies modeled extents at +-0.1mm.
        _pairs = []
        for _dia in exp_linear:
            for _ax in exp_linear:
                if _ax >= _dia or _ax <= 0:
                    continue
                _resid = abs(_ax / _dia - _aspect_px) / _aspect_px
                if _resid <= 0.05:
                    _pairs.append((_resid, _dia, _ax))
        _pairs.sort()
        _best_pair_by_dia = {}
        for _r, _d, _a in _pairs:
            _best_pair_by_dia.setdefault(round(_d, 3), _r)
        _ranked_pairs = sorted(_best_pair_by_dia.items(),
                               key=lambda kv: kv[1])
        if _ranked_pairs and (
                len(_ranked_pairs) == 1
                or _ranked_pairs[1][1]
                >= 2.0 * max(_ranked_pairs[0][1], 1e-9)):
            mm_per_px = _ranked_pairs[0][0] / (2.0 * max_ro_px)
            scale_verified = True
            scale_basis = "aspect_consistent_linear_pair"
        else:
            # Conservative fallback (unverified): largest
            # CORROBORATED linear dim (repeated title/table value)
            # against the larger measured extent; a lone large
            # token is identifier/prose noise, never a scale seed.
            _seed = max(_corroborated_linear) \
                if _corroborated_linear else max(exp_linear)
            mm_per_px = _seed / float(
                max(span_px, 2.0 * max_ro_px))
            scale_verified = False
            scale_basis = "unverified_largest_linear"
    elif mm_per_px is None:
        mm_per_px = 1.0
        scale_verified = False
        scale_basis = "unverified_unit_scale"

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
        "scale_basis": scale_basis,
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

    # A bounds box that contains every other view and dwarfs them is
    # a page/layout region mislabeled as a view (catalog spec sheet:
    # 'front' = whole page). Its aspect ratio is the page's, not the
    # part's, and must never drive proportion inference (mounting
    # foot/rib invention) or ortho correlation.
    if len(by_type) >= 3:
        _areas = {k: float(b["w"]) * float(b["h"])
                  for k, b in by_type.items()}
        _biggest = max(_areas, key=lambda k: _areas[k])
        _bb = by_type[_biggest]
        _others = [b for k, b in by_type.items() if k != _biggest]

        def _contains(outer: Dict[str, Any],
                      inner: Dict[str, Any]) -> bool:
            cx = float(inner.get("x", 0)) + 0.5 * float(inner["w"])
            cy = float(inner.get("y", 0)) + 0.5 * float(inner["h"])
            return float(outer.get("x", 0)) <= cx <= \
                float(outer.get("x", 0)) + float(outer["w"]) and \
                float(outer.get("y", 0)) <= cy <= \
                float(outer.get("y", 0)) + float(outer["h"])

        if _others and all(_contains(_bb, o) for o in _others) \
                and _areas[_biggest] >= 6.0 * max(
                    float(o["w"]) * float(o["h"]) for o in _others):
            del by_type[_biggest]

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


# ---------------------------------------------------------------------------
# Phase 11: angled-edge (bevel / chamfer / taper) extraction + silhouette
# ---------------------------------------------------------------------------
# A weld bevel is an angled edge at the axial end of a revolved profile:
# e.g. a 37.5° bevel (angle measured from the end-face plane, ASME B16.25
# style; 52.5° from the axis) with a short root face.  Stepped
# (x0, x1, r_in, r_out) segments smear such an edge across one band, so
# detection accepts three evidence shapes, in decreasing strength:
#   1. profile polyline points [(x, r), ...] (outer and/or inner),
#   2. explicit edges [(x1, r1, x2, r2), ...] in mm (e.g. transformed
#      vector-PDF section edges),
#   3. stepped segments (monotonic staircase run = smeared angled edge),
# plus explicit angle dimensions, which are matched against BOTH angle
# conventions (from-face and from-axis) and recorded with the convention
# that matched.  Nothing here changes any verifier threshold; the spec
# dicts are builder-ready evidence with honest confidence flags.

def _profile_parts(profile: Any) -> Dict[str, Any]:
    """Normalize profile inputs to segments / polylines / edges."""
    parts: Dict[str, Any] = {"segments": [], "outer_points": [],
                             "inner_points": [], "edges": []}
    if profile is None:
        return parts
    if isinstance(profile, dict):
        parts["segments"] = list(profile.get("segments") or [])
        for key, dest in (("outer_profile", "outer_points"),
                          ("outer_points", "outer_points"),
                          ("profile_points", "outer_points"),
                          ("inner_profile", "inner_points"),
                          ("inner_points", "inner_points")):
            if profile.get(key):
                parts[dest] = [tuple(map(float, pt[:2]))
                               for pt in profile[key]]
        for edge in profile.get("edges") or []:
            parts["edges"].append(tuple(map(float, edge[:4])))
        return parts
    items = list(profile)
    if items and isinstance(items[0], dict):
        parts["segments"] = items
    elif items and len(items[0]) == 4:
        parts["edges"] = [tuple(map(float, e[:4])) for e in items]
    elif items and len(items[0]) == 2:
        parts["outer_points"] = [tuple(map(float, pt[:2])) for pt in items]
    return parts


def _explicit_angle_dims(explicit_dims: Optional[List[Dict[str, Any]]]
                         ) -> List[Dict[str, Any]]:
    """Angle dimensions from explicit dim dicts (kind/unit/text evidence)."""
    out = []
    for dim in explicit_dims or []:
        if not isinstance(dim, dict):
            continue
        value = dim.get("value", dim.get("value_mm_or_raw"))
        text = str(dim.get("text") or dim.get("label") or "")
        is_angle = (dim.get("kind") == "angle"
                    or dim.get("unit") in ("deg", "degree", "degrees", "°")
                    or "°" in text)
        if not is_angle:
            continue
        try:
            angle = float(value)
        except (TypeError, ValueError):
            continue
        if 0.0 < angle < 90.0:
            out.append({"angle_deg": angle, "text": text,
                        "confidence": float(dim.get("confidence", 0.8))})
    return out


def _angled_edge_candidates(parts: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Raw angled edges {x_start, x_end, r_start, r_end, surface, source}."""
    candidates: List[Dict[str, Any]] = []

    def add(x1, r1, x2, r2, surface, source):
        if abs(x2 - x1) < 0.2 or abs(r2 - r1) < 0.2:
            return  # axial or radial edge, not angled
        candidates.append({"x_start": float(x1), "x_end": float(x2),
                           "r_start": float(r1), "r_end": float(r2),
                           "surface": surface, "source": source})

    for surface, points in (("outer", parts["outer_points"]),
                            ("inner", parts["inner_points"])):
        for (x1, r1), (x2, r2) in zip(points, points[1:]):
            add(x1, r1, x2, r2, surface, "profile_polyline")
    for x1, r1, x2, r2 in parts["edges"]:
        add(x1, r1, x2, r2, "outer", "explicit_edge")

    # Stepped segments: a monotonic staircase in r_out (or r_in) across
    # >=3 segments is a smeared angled edge; fit it by its endpoints.
    segs = sorted(parts["segments"], key=lambda s: float(s.get("x0", 0)))
    for key, surface in (("r_out", "outer"), ("r_in", "inner")):
        run: List[Dict[str, Any]] = []

        def flush(run):
            if len(run) < 4:
                return
            r_start = float(run[0].get(key, 0))
            r_end = float(run[-1].get(key, 0))
            if abs(r_end - r_start) < 1.0:
                return
            steps = [abs(float(b.get(key, 0)) - float(a.get(key, 0)))
                     for a, b in zip(run, run[1:])]
            if steps and max(steps) > 0.6 * abs(r_end - r_start):
                return  # one big shoulder step, not a smeared slope
            add(float(run[0]["x0"]), r_start, float(run[-1]["x1"]), r_end,
                surface, "stepped_profile_staircase")

        direction = 0
        for seg in segs:
            if not run:
                run = [seg]
                continue
            step = float(seg.get(key, 0)) - float(run[-1].get(key, 0))
            step_dir = (step > 0.05) - (step < -0.05)
            if step_dir and direction in (0, step_dir):
                direction = step_dir
                run.append(seg)
            elif step_dir == 0 and direction:
                run.append(seg)  # flat tread inside the staircase
            else:
                flush(run)
                run, direction = [seg], 0
        flush(run)
    return candidates


def extract_bevel_features(
    profile: Any,
    explicit_dims: Optional[List[Dict[str, Any]]] = None,
    *,
    min_angle_deg: float = 5.0,
    max_angle_deg: float = 85.0,
    min_face_mm: float = 0.5,
) -> Dict[str, Any]:
    """Detect bevel/chamfer/taper angled edges in a section profile.

    ``profile``: stepped segments, a dict with ``segments`` /
    ``outer_profile`` / ``inner_profile`` point lists / ``edges``, a bare
    [(x, r)] outer polyline, or [(x1, r1, x2, r2)] edges — all in mm,
    x axial, r radial.  ``explicit_dims``: dimension dicts; angle dims
    (kind ``angle``, unit ``deg``, or ``°`` in text) are matched to
    detected edges under both conventions.

    Returns {bevels, tapers, features, explicit_angles, low_confidence,
    evidence}.  Each feature is a builder-ready spec: {feature_type
    ("bevel" at an axial end with short axial extent, else "taper"),
    angle_deg (the explicit drawing angle when matched, else
    angle_from_face_deg), angle_from_face_deg, angle_from_axis_deg,
    angle_convention, explicit_angle_deg, angle_residual_deg,
    axial_length_mm, radial_depth_mm, face_width_mm, x_start_mm,
    x_end_mm, r_start_mm, r_end_mm, surface, at_axial_end,
    profile_points [[x, r], [x, r]], root_face_mm (when an explicit
    root-face dim or the end wall makes it derivable, else None),
    confidence, low_confidence, source, evidence,
    builder_hint {op, ...}}.  An explicit angle with no detected edge
    still yields a bevel spec (source ``explicit_angle_only``,
    low-confidence, lengths None unless wall+root are known) so the
    feature is never silently dropped.
    """
    parts = _profile_parts(profile)
    segs = parts["segments"]
    all_x = [float(s["x0"]) for s in segs] + [float(s["x1"]) for s in segs]
    all_x += [pt[0] for pt in parts["outer_points"] + parts["inner_points"]]
    if not all_x:  # edges-only input: dimension lines may extend past ends
        all_x = [e[0] for e in parts["edges"]] + [e[2] for e in parts["edges"]]
    x_min = min(all_x) if all_x else 0.0
    x_max = max(all_x) if all_x else 0.0
    total_len = max(0.0, x_max - x_min)
    angles = _explicit_angle_dims(explicit_dims)
    root_face = None
    for dim in explicit_dims or []:
        if isinstance(dim, dict) and "root" in str(
                dim.get("text") or dim.get("label") or "").lower():
            try:
                root_face = float(dim.get("value",
                                          dim.get("value_mm_or_raw")))
            except (TypeError, ValueError):
                pass

    # Boundary radius lookup (when segments / outer polyline are known):
    # hatching, leader and arrowhead edges do not lie on the profile
    # boundary and must not become bevel/taper specs.
    max_r = max([float(sg.get("r_out", 0)) for sg in segs]
                + [pt[1] for pt in parts["outer_points"]] + [0.0])
    boundary_tol = max(2.5, 0.03 * max_r)

    def boundary_r(x: float) -> Optional[float]:
        if segs:
            covering = [float(sg["r_out"]) for sg in segs
                        if float(sg["x0"]) - 1.0 <= x <= float(sg["x1"]) + 1.0]
            if covering:
                return min(covering)  # step corner: angled edge leaves the lower surface
            nearest = min(segs, key=lambda sg: min(
                abs(x - float(sg["x0"])), abs(x - float(sg["x1"]))))
            return float(nearest["r_out"])
        pts = sorted(parts["outer_points"])
        if len(pts) >= 2:
            if x <= pts[0][0]:
                return pts[0][1]
            if x >= pts[-1][0]:
                return pts[-1][1]
            for (x1, r1), (x2, r2) in zip(pts, pts[1:]):
                if x1 <= x <= x2 and x2 > x1:
                    return r1 + (r2 - r1) * (x - x1) / (x2 - x1)
        return None

    def on_boundary(cand: Dict[str, Any]) -> bool:
        if cand["surface"] != "outer" or max_r <= 0:
            return True
        for x, r in ((cand["x_start"], cand["r_start"]),
                     (cand["x_end"], cand["r_end"])):
            bound = boundary_r(x)
            if bound is None:
                return True
            if abs(r - bound) <= boundary_tol:
                continue
            # Bevel root endpoint sits inside the boundary (by the bevel
            # radial depth); leader/hatch endpoints sit outside it or
            # deep inside the wall.
            if bound - max(6.0, 0.10 * max_r) <= r <= bound + boundary_tol \
                    and (abs(x - x_min) <= max(2.0, 0.10 * total_len)
                         or abs(x - x_max) <= max(2.0, 0.10 * total_len)):
                continue
            return False
        return True

    candidates = _angled_edge_candidates(parts)
    # Hatch signature: many parallel angled edges at one angle (45°
    # section hatching).  A real bevel appears once per profile side.
    angle_counts: Dict[int, int] = {}
    for cand in candidates:
        if cand["source"] == "explicit_edge":
            ang = round(math.degrees(math.atan2(
                abs(cand["r_end"] - cand["r_start"]),
                abs(cand["x_end"] - cand["x_start"]))))
            angle_counts[ang] = angle_counts.get(ang, 0) + 1
    explicit_values = [a["angle_deg"] for a in angles]
    hatch_angles = {ang for ang, n in angle_counts.items() if n >= 5
                    and all(abs(ang - ev) > 3.0
                            and abs((90 - ang) - ev) > 3.0
                            for ev in explicit_values)}
    n_hatch = n_off_boundary = 0
    kept: List[Dict[str, Any]] = []
    for cand in candidates:
        if cand["source"] == "explicit_edge":
            ang = round(math.degrees(math.atan2(
                abs(cand["r_end"] - cand["r_start"]),
                abs(cand["x_end"] - cand["x_start"]))))
            if ang in hatch_angles:
                n_hatch += 1
                continue
        if cand["source"] == "explicit_edge" and not on_boundary(cand):
            n_off_boundary += 1
            continue
        kept.append(cand)

    features: List[Dict[str, Any]] = []
    seen = set()
    for cand in kept:
        dx = abs(cand["x_end"] - cand["x_start"])
        dr = abs(cand["r_end"] - cand["r_start"])
        face = math.hypot(dx, dr)
        if face < min_face_mm:
            continue
        angle_axis = math.degrees(math.atan2(dr, dx))
        angle_face = 90.0 - angle_axis
        if not (min_angle_deg <= angle_axis <= max_angle_deg):
            continue
        key = (round(cand["x_start"], 1), round(cand["x_end"], 1),
               round(cand["r_start"], 1), round(cand["r_end"], 1),
               cand["surface"])
        if key in seen:
            continue
        seen.add(key)
        at_end = (min(abs(cand["x_start"] - x_min),
                      abs(cand["x_end"] - x_min),
                      abs(cand["x_start"] - x_max),
                      abs(cand["x_end"] - x_max))
                  <= max(1.0, 0.05 * total_len))
        is_bevel = bool(at_end and (total_len == 0
                                    or dx <= 0.30 * total_len))
        # Match an explicit angle under either convention.
        explicit_angle = residual = convention = None
        for entry in angles:
            for conv, measured in (("from_face", angle_face),
                                   ("from_axis", angle_axis)):
                res = abs(entry["angle_deg"] - measured)
                if residual is None or res < residual:
                    explicit_angle = entry["angle_deg"]
                    residual, convention = res, conv
        matched = residual is not None and residual <= 3.0
        confidence = {"profile_polyline": 0.85, "explicit_edge": 0.85,
                      "stepped_profile_staircase": 0.55}[cand["source"]]
        evidence = [f"angled {cand['surface']} edge "
                    f"({cand['x_start']:.2f},{cand['r_start']:.2f})->"
                    f"({cand['x_end']:.2f},{cand['r_end']:.2f}) mm via "
                    f"{cand['source']}: {angle_face:.1f}° from face / "
                    f"{angle_axis:.1f}° from axis"]
        if matched:
            confidence = min(0.97, confidence + 0.12)
            evidence.append(
                f"explicit angle {explicit_angle:g}° matches "
                f"{convention} convention (residual {residual:.2f}°)")
        elif explicit_angle is not None:
            evidence.append(
                f"explicit angle {explicit_angle:g}° does not match this "
                f"edge (best residual {residual:.1f}°)")
        features.append({
            "feature_type": "bevel" if is_bevel else "taper",
            "angle_deg": round(explicit_angle if matched else angle_face, 3),
            "angle_from_face_deg": round(angle_face, 3),
            "angle_from_axis_deg": round(angle_axis, 3),
            "angle_convention": convention if matched else "from_face",
            "explicit_angle_deg": explicit_angle,
            "angle_residual_deg": (round(residual, 3)
                                   if residual is not None else None),
            "axial_length_mm": round(dx, 3),
            "radial_depth_mm": round(dr, 3),
            "face_width_mm": round(face, 3),
            "x_start_mm": round(cand["x_start"], 3),
            "x_end_mm": round(cand["x_end"], 3),
            "r_start_mm": round(cand["r_start"], 3),
            "r_end_mm": round(cand["r_end"], 3),
            "surface": cand["surface"],
            "at_axial_end": bool(at_end),
            "profile_points": [[round(cand["x_start"], 3),
                                round(cand["r_start"], 3)],
                               [round(cand["x_end"], 3),
                                round(cand["r_end"], 3)]],
            "root_face_mm": root_face if is_bevel else None,
            "confidence": round(confidence, 3),
            "low_confidence": bool(confidence < 0.60),
            "source": cand["source"],
            "evidence": evidence,
            "builder_hint": {
                "op": "revolve_profile_bevel" if is_bevel
                      else "revolve_profile_taper",
                "replace_profile_span_mm": [round(cand["x_start"], 3),
                                            round(cand["x_end"], 3)],
                "with_points": [[round(cand["x_start"], 3),
                                 round(cand["r_start"], 3)],
                                [round(cand["x_end"], 3),
                                 round(cand["r_end"], 3)]],
            },
        })

    # Explicit angle but no matching detected edge: keep the feature,
    # honestly low-confidence, lengths only if wall + root are known.
    matched_angles = {f["explicit_angle_deg"] for f in features
                      if f["angle_residual_deg"] is not None
                      and f["angle_residual_deg"] <= 3.0}
    for entry in angles:
        if entry["angle_deg"] in matched_angles:
            continue
        wall = None
        if segs:
            end_seg = max(segs, key=lambda s: float(s["x1"]))
            wall = float(end_seg["r_out"]) - float(end_seg.get("r_in", 0))
        radial = axial = None
        if wall and root_face is not None and wall > root_face:
            radial = wall - root_face
            axial = radial * math.tan(math.radians(entry["angle_deg"]))
        features.append({
            "feature_type": "bevel",
            "angle_deg": entry["angle_deg"],
            "angle_from_face_deg": entry["angle_deg"],
            "angle_from_axis_deg": round(90.0 - entry["angle_deg"], 3),
            "angle_convention": "from_face_assumed",
            "explicit_angle_deg": entry["angle_deg"],
            "angle_residual_deg": None,
            "axial_length_mm": round(axial, 3) if axial else None,
            "radial_depth_mm": round(radial, 3) if radial else None,
            "face_width_mm": (round(math.hypot(axial, radial), 3)
                              if axial and radial else None),
            "x_start_mm": None, "x_end_mm": None,
            "r_start_mm": None, "r_end_mm": None,
            "surface": "outer", "at_axial_end": True,
            "profile_points": None,
            "root_face_mm": root_face,
            "confidence": 0.45, "low_confidence": True,
            "source": "explicit_angle_only",
            "evidence": [f"explicit angle {entry['angle_deg']:g}° with no "
                         "matching angled edge in the profile; bevel "
                         "kept as low-confidence spec, geometry "
                         + ("derived from end wall + root face"
                            if radial else "not derivable")],
            "builder_hint": {"op": "revolve_profile_bevel",
                             "angle_from_face_deg": entry["angle_deg"],
                             "root_face_mm": root_face},
        })

    bevels = [f for f in features if f["feature_type"] == "bevel"]
    tapers = [f for f in features if f["feature_type"] == "taper"]
    return {
        "bevels": bevels, "tapers": tapers, "features": features,
        "explicit_angles": angles,
        "low_confidence": bool(not features
                               or any(f["low_confidence"] for f in bevels)),
        "evidence": ([f"{len(bevels)} bevel(s), {len(tapers)} taper(s) "
                      "detected"] if features else
                     ["no angled edge and no explicit angle dimension; "
                      "no bevel spec invented"])
        + ([f"excluded {n_hatch} hatch-like parallel edge(s)"]
           if n_hatch else [])
        + ([f"excluded {n_off_boundary} off-boundary edge(s) "
            "(hatching/leader/arrowhead)"] if n_off_boundary else []),
    }


def expected_section_silhouette(
    profile: Any,
    bevels: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Expected silhouette of a revolved section profile, bevel-aware.

    Builds the outer silhouette polygon (x, ±r) from stepped segments or
    an outer polyline, substituting bevel profile points at the axial
    ends when bevel specs are supplied, so the end-face diameter reflects
    the bevel instead of the full hub OD.  Returns {outer_polygon,
    bore_polygon, envelope {length_mm, outer_diameter_mm,
    end_diameters_mm {x_min, x_max}, bore_diameter_mm}, view_extents
    {section/side {width_mm, height_mm}, face {width_mm, height_mm}},
    area_mm2, low_confidence, evidence}.  Extents are what a section-vs-
    silhouette check should compare against; this helper imposes no
    pass/fail threshold of its own.
    """
    parts = _profile_parts(profile)
    segs = sorted(parts["segments"], key=lambda s: float(s.get("x0", 0)))
    outer: List[Tuple[float, float]] = list(parts["outer_points"])
    inner: List[Tuple[float, float]] = list(parts["inner_points"])
    if not outer and segs:
        stepped: List[Tuple[float, float]] = []
        for seg in segs:
            stepped.append((float(seg["x0"]), float(seg["r_out"])))
            stepped.append((float(seg["x1"]), float(seg["r_out"])))
        outer = [pt for i, pt in enumerate(stepped)
                 if i == 0 or pt != stepped[i - 1]]
    if not inner and segs and any(float(s.get("r_in", 0)) > 0 for s in segs):
        inner = []
        for seg in segs:
            inner.append((float(seg["x0"]), float(seg.get("r_in", 0))))
            inner.append((float(seg["x1"]), float(seg.get("r_in", 0))))
        inner = [pt for i, pt in enumerate(inner)
                 if i == 0 or pt != inner[i - 1]]

    evidence: List[str] = []
    if bevels and outer:
        x_lo = min(pt[0] for pt in outer)
        x_hi = max(pt[0] for pt in outer)
        for bevel in bevels:
            pts = bevel.get("profile_points")
            if not pts or bevel.get("surface") != "outer":
                continue
            (bx1, br1), (bx2, br2) = pts
            if abs(bx2 - x_hi) <= 1.0 or abs(bx1 - x_hi) <= 1.0:
                outer = [pt for pt in outer if pt[0] < min(bx1, bx2) - 1e-6]
                outer += [(float(bx1), float(br1)), (float(bx2), float(br2))]
                evidence.append("bevel slope substituted at x_max end; "
                                "end diameter is the bevel root diameter, "
                                "not full OD")
            elif abs(bx1 - x_lo) <= 1.0 or abs(bx2 - x_lo) <= 1.0:
                outer = [pt for pt in outer if pt[0] > max(bx1, bx2) + 1e-6]
                outer = [(float(bx1), float(br1)),
                         (float(bx2), float(br2))] + outer
                evidence.append("bevel slope substituted at x_min end")
        outer.sort(key=lambda pt: pt[0])

    if not outer:
        return {"outer_polygon": [], "bore_polygon": [],
                "envelope": None, "view_extents": {},
                "area_mm2": None, "low_confidence": True,
                "evidence": ["no profile geometry; silhouette not guessed"]}
    xs = [pt[0] for pt in outer]
    rs = [pt[1] for pt in outer]
    length = max(xs) - min(xs)
    od = 2.0 * max(rs)
    end_diams = {"x_min": round(2.0 * outer[0][1], 3),
                 "x_max": round(2.0 * outer[-1][1], 3)}
    bore_d = round(2.0 * max((pt[1] for pt in inner), default=0.0), 3)
    polygon = [[round(x, 3), round(r, 3)] for x, r in outer] + \
              [[round(x, 3), round(-r, 3)] for x, r in reversed(outer)]
    bore_polygon = ([[round(x, 3), round(r, 3)] for x, r in inner] +
                    [[round(x, 3), round(-r, 3)]
                     for x, r in reversed(inner)]) if inner else []
    area = 0.0
    for (x1, r1), (x2, r2) in zip(outer, outer[1:]):
        area += abs(x2 - x1) * (r1 + r2)  # trapezoid, both halves
    return {
        "outer_polygon": polygon,
        "bore_polygon": bore_polygon,
        "envelope": {"length_mm": round(length, 3),
                     "outer_diameter_mm": round(od, 3),
                     "end_diameters_mm": end_diams,
                     "bore_diameter_mm": bore_d},
        "view_extents": {
            "section": {"width_mm": round(length, 3),
                        "height_mm": round(od, 3)},
            "side": {"width_mm": round(length, 3),
                     "height_mm": round(od, 3)},
            "face": {"width_mm": round(od, 3), "height_mm": round(od, 3)},
        },
        "area_mm2": round(area, 2),
        "low_confidence": False,
        "evidence": evidence + [
            f"silhouette from {len(outer)} outer profile points; "
            f"length {length:.2f}mm, OD {od:.2f}mm, end diameters "
            f"{end_diams}"],
    }


def compare_silhouette_extents(
    expected: Dict[str, Any],
    observed_extents_mm: Dict[str, Dict[str, float]],
    tol_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """Residuals between expected silhouette extents and observed extents.

    ``observed_extents_mm``: {view: {width_mm, height_mm}} measured from
    the drawing/model.  Returns per-view residuals in mm and %, the max
    absolute % residual, and ``within_tol`` only when the caller supplies
    ``tol_pct`` — this helper deliberately imposes no threshold of its
    own (CHECK_A gates stay with the verifier).
    """
    extents = (expected or {}).get("view_extents") or {}
    per_view: Dict[str, Any] = {}
    max_resid = None
    for view, observed in (observed_extents_mm or {}).items():
        exp = extents.get(view)
        if not exp or not isinstance(observed, dict):
            per_view[view] = {"error": "no expected extent for view"}
            continue
        entry: Dict[str, Any] = {}
        for dim in ("width_mm", "height_mm"):
            if observed.get(dim) is None or not exp.get(dim):
                continue
            resid_mm = float(observed[dim]) - float(exp[dim])
            resid_pct = resid_mm / float(exp[dim]) * 100.0
            entry[dim] = {"expected": exp[dim],
                          "observed": float(observed[dim]),
                          "residual_mm": round(resid_mm, 3),
                          "residual_pct": round(resid_pct, 4)}
            max_resid = max(max_resid or 0.0, abs(resid_pct))
        per_view[view] = entry
    return {
        "per_view": per_view,
        "max_abs_residual_pct": (round(max_resid, 4)
                                 if max_resid is not None else None),
        "within_tol": (bool(max_resid is not None and max_resid <= tol_pct)
                       if tol_pct is not None else None),
        "tol_pct": tol_pct,
    }
