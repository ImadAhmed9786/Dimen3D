"""General-purpose CAD Vector PDF Geometric Reconstructor (Phase 4 Steps 1–4).

Zero vendor/filename/part-name assumptions. Operates purely on geometric primitives extracted by:
  - Step 1: `sheet_segmenter.segment_pdf_sheet()` (borders/title/BOM/rev/notes/iso exclusion,
            assembly detection, explicit units, thick-vs-thin strokes, filled arrowheads, views,
            tessellated circles)
  - Step 2: `dim_line_parser.parse_vector_pdf_dimensions()` (opposing-arrowhead linear dims,
            leader Ø/R/depth/chamfer/thickness/keyway callouts, ±0.5% scale calibration, ±0.1 mm check)
  - Step 3: `callout_classifier.classify_remaining_callouts()` (categorized `non_geometric_callouts`
            vs blocking `unclassified_callouts`)
  - Step 4: General feature builders producing editable OpenCASCADE B-Rep specs:
      * Filleted / rectangular plate with exact matched holes & bores
      * Revolved stepped bushing / collar (Z-axis revolve from concentric circles + Front H/V steps)
      * Open-top shell enclosure (outer L×W×H + fillets + wall/floor pocket + blind holes)
      * Orthogonal bent profile bracket (L-shape / U-shape from Front H/V levels + per-face holes)

Never invents unextracted dimensions or masks assemblies / unmodeled keyways / unclassified text.
"""
from __future__ import annotations

import copy
import logging
import math
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.schemas import ParametricModelSpec
from app.services.cad_verifier import (
    classify_companion_interior_lines,
    classify_concentric_circles,
    classify_interior_segment,
    interior_segment_diagnosis,
    match_diameter_leader,
    match_taper_angle,
    thread_band_candidates,
)
from app.services.profile_extractor import recover_profile_circles
from app.services.callout_classifier import classify_remaining_callouts
from app.services.dim_line_parser import parse_vector_pdf_dimensions
from app.services.feature_dim_graph import build_feature_dim_graph
from app.services.sheet_segmenter import segment_pdf_sheet as _segment_pdf_sheet_uncached

logger = logging.getLogger(__name__)

# Sheet segmentation is deterministic for a given file/page and can
# dominate runtime on dense tessellated sheets (profile-gap bridging
# over thousands of tiny segments).  Analyze -> confirm -> reconstruct
# re-segments the same upload repeatedly in one server process, so
# cache the segmented sheet keyed by file identity; callers always
# receive a deep copy they may mutate.  This does not change any
# segmentation result or gate.
_SEGMENT_CACHE: Dict[Tuple[str, int, int, int], Dict[str, Any]] = {}
_SEGMENT_CACHE_LOCK = threading.Lock()
_SEGMENT_CACHE_MAX = 4


def _segment_pdf_sheet_cached(pdf_path: Path,
                              page_index: int = 0) -> Dict[str, Any]:
    try:
        st = Path(pdf_path).stat()
        key = (str(Path(pdf_path).resolve()), int(page_index),
               int(st.st_mtime_ns), int(st.st_size))
    except Exception:
        return _segment_pdf_sheet_uncached(pdf_path, page_index=page_index)
    with _SEGMENT_CACHE_LOCK:
        hit = _SEGMENT_CACHE.get(key)
        if hit is not None:
            return copy.deepcopy(hit)
    sheet = _segment_pdf_sheet_uncached(pdf_path, page_index=page_index)
    with _SEGMENT_CACHE_LOCK:
        _SEGMENT_CACHE[key] = copy.deepcopy(sheet)
        while len(_SEGMENT_CACHE) > _SEGMENT_CACHE_MAX:
            _SEGMENT_CACHE.pop(next(iter(_SEGMENT_CACHE)))
    return sheet



def _bound_pcd_values(parsed: Dict[str, Any]) -> Tuple[float, ...]:
    """Pitch-circle diameters from bound P.C.D. callouts (mm only).

    Fallback: explicit ``P.C.D.<value>`` remaining-callout text that
    the classifier did not bind (no-space form) is read with the
    classifier's own unit rules -- explicit suffix, else >40 is mm,
    else the sheet unit; unresolved small values are skipped.
    """
    vals = [float(b["value_mm"])
            for b in (parsed.get("_bound_callouts") or [])
            if b.get("kind") == "pcd_dimension"
            and isinstance(b.get("value_mm"), (int, float))
            and float(b["value_mm"]) > 0]
    import re as _re_pcd
    for rec in parsed.get("remaining_callouts") or []:
        txt = str(rec.get("text") if isinstance(rec, dict) else rec)
        m = _re_pcd.fullmatch(
            r"\s*P\.?\s?C\.?\s?D\.?\s*[Ø⌀∅φϕ]?\s*"
            r"(\d+(?:\.\d+)?)\s*(mm|in\.?|inch(?:es)?|\")?\s*",
            txt, _re_pcd.IGNORECASE)
        if not m:
            continue
        val = float(m.group(1))
        suffix = (m.group(2) or "").lower()
        if suffix == "mm":
            mm = val
        elif suffix:
            mm = val * 25.4
        elif val > 40:
            mm = val
        elif parsed.get("unit_used") == "in":
            mm = val * 25.4
        elif parsed.get("unit_used") == "mm":
            mm = val
        else:
            continue
        if mm > 0 and not any(abs(mm - v) <= 0.01 for v in vals):
            vals.append(round(mm, 4))
    return tuple(vals)


def _blocking_concentric_dias(hole: Dict[str, Any]) -> List[float]:
    """Concentric dias beyond the modeled hole that still block.

    Uses the worker-E classification stored by _assign_profile_circles
    (pitch circle / outer diameter / modeled do not block); without a
    stored classification every larger circle blocks (conservative).
    """
    dias = list(hole.get("dias") or [])
    if len(dias) <= 1:
        return []
    cls = hole.get("concentric_classification") or []
    if not cls:
        return dias[1:]
    blocking = [float(c["diameter_mm"]) for c in cls
                if c.get("blocks_verified")]
    # Map back to the drawn dias (classification rounds to 3 dp).
    return [d for d in dias[1:]
            if any(abs(d - b) <= 0.01 for b in blocking)]


def _cluster_vals(vals: List[float], tol: float = 0.25) -> List[float]:
    if not vals:
        return []
    sv = sorted(vals)
    groups: List[List[float]] = [[sv[0]]]
    for v in sv[1:]:
        if abs(v - groups[-1][-1]) <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [round(sum(g) / len(g), 3) for g in groups]


def _view_hv_levels(view: Dict[str, Any], mm_per_pt: float) -> Tuple[List[float], List[float]]:
    """Return clustered horizontal Y-levels (measured bottom-up in mm) and vertical X-levels (left-right in mm)."""
    x0, _, _, y1 = view["bbox"]
    hs: List[float] = []
    ws: List[float] = []
    for sx1, sy1, sx2, sy2 in view.get("segs") or []:
        if abs(sy1 - sy2) < 0.25 and abs(sx2 - sx1) > 1.5:
            hs.append((y1 - sy1) * mm_per_pt)
        elif abs(sx1 - sx2) < 0.25 and abs(sy2 - sy1) > 1.5:
            ws.append((sx1 - x0) * mm_per_pt)
    return _cluster_vals(hs, tol=0.35), _cluster_vals(ws, tol=0.35)


def _match_linear_dim(
    linear_dims: List[Dict[str, Any]],
    target_mm: float,
    view_type: Optional[str] = None,
    axis: Optional[str] = None,
    tol_mm: float = 0.15,
) -> Optional[Dict[str, Any]]:
    cands = []
    for ld in linear_dims:
        ld_vt = ld.get("view_type")
        if view_type and ld_vt not in (view_type, None) and not (view_type == "front" and ld_vt == "section"):
            continue
        if axis and ld.get("axis") != axis:
            continue
        d = abs(float(ld["value_mm"]) - target_mm)
        if d <= tol_mm:
            cands.append((d, ld))
    if not cands:
        return None
    cands.sort(key=lambda t: t[0])
    return cands[0][1]


def _convert_dims_for_fdg(
    parsed_dims: Dict[str, Any],
    unit_used: str,
) -> List[Dict[str, Any]]:
    """Convert Step 2 parsed geometric dimensions into canonical dim dicts for `feature_dim_graph` & `CHECK_E`."""
    out: List[Dict[str, Any]] = []
    idx = 1
    for ld in parsed_dims.get("linear_dims") or []:
        out.append({
            "id": f"ld_{idx}",
            "label": f"{ld['raw_text']} ({ld['axis']} {ld.get('view_type') or 'sheet'})",
            "kind": "length" if ld["axis"] == "H" else "height",
            "value": round(float(ld["value_mm"]), 4),
            "unit": "mm",
            "original_value": ld["value_raw"],
            "original_unit": unit_used,
            "raw_text": str(ld["raw_text"]),
            "source": ld.get("source") or "vector_dim_line",
            "axis": ld["axis"],
            "view_type": ld.get("view_type"),
            "ordinate_position_mm": ld.get("ordinate_position_mm"),
            "confidence": float(ld.get("confidence") or 0.98),
            "bbox": ld.get("bbox"),
            "callout_delta_mm": ld.get("callout_delta_mm"),
            "verified": False,
        })
        idx += 1
    for lc in parsed_dims.get("leader_callouts") or []:
        out.append({
            "id": f"lc_{idx}",
            "label": str(lc.get("raw_text") or lc["kind"]),
            "kind": lc["kind"],
            "value": round(float(lc["value_mm"]), 4),
            "unit": "deg" if lc["kind"] == "angle" else "mm",
            "original_value": lc["value_raw"],
            "original_unit": unit_used,
            "quantity": int(lc.get("quantity", 1)),
            "thru": lc.get("thru"),
            "depth_mm": lc.get("depth_mm"),
            "angle_deg": lc.get("angle_deg"),
            "typ": lc.get("typ"),
            "raw_text": str(lc.get("raw_text") or ""),
            "source": "vector_leader",
            "view_type": lc.get("view_type"),
            "confidence": 0.97,
            "bbox": lc.get("bbox"),
            "verified": False,
        })
        idx += 1
    return out


def _build_pdf_view_bounds_map(
    sheet: Dict[str, Any],
    prep: Dict[str, Any],
    zoom: float = 2.0,
) -> Dict[str, Dict[str, Any]]:
    """Convert segmented thick-stroke PDF view bboxes directly into pixel-space bounds for CHECK_A/B/C."""
    pw_px = float(prep.get("preview_width_px") or 0)
    expected_w = float(sheet.get("page_width_pt") or 0) * zoom
    # Never apply unrotated bounds onto an auto-rotated preview PNG!
    if expected_w <= 10 or abs(pw_px - expected_w) > 8.0:
        return {}
    # Two tall elevations and no front view: the view labelled "top"
    # is a front elevation (a true top view of a tall part cannot have
    # the same height as the side elevation).  Remap it to front so
    # CHECK_A compares the front projection, not the plan.
    _views = list(sheet.get("views") or [])
    _types = [v.get("view_type") for v in _views]
    if "front" not in _types and "top" in _types and "side" in _types:
        _top = next(v for v in _views if v.get("view_type") == "top")
        _side = next(v for v in _views if v.get("view_type") == "side")
        if (_top["h"] > 1.5 * _top["w"] and _side["h"] > 1.5 * _side["w"]
                and abs(_top["h"] - _side["h"]) <= 0.05 * _side["h"]):
            _top = dict(_top)
            _top["view_type"] = "front"
            _views = [_top if v.get("view_type") == "top" else v
                      for v in _views]
    # Ortho alignment: front/top share the x-extent, front/side share
    # the y-extent.  A segmented bbox that is a sub-range of its
    # aligned partner sharing one edge is a truncated segmentation;
    # expand its crop to the partner extent so CHECK_A/B/C compare
    # the full drawn view, not the truncated piece.
    def _expand_aligned(a_type: str, b_type: str, axis: int) -> None:
        nonlocal _views
        a = next((v for v in _views if v.get("view_type") == a_type), None)
        b = next((v for v in _views if v.get("view_type") == b_type), None)
        if a is None or b is None:
            return
        lo, hi = axis, axis + 2
        tol = 2.0
        for narrow, wide in ((a, b), (b, a)):
            n_lo, n_hi = narrow["bbox"][lo], narrow["bbox"][hi]
            w_lo, w_hi = wide["bbox"][lo], wide["bbox"][hi]
            if n_hi - n_lo < w_hi - w_lo - tol \
                    and n_lo >= w_lo - tol and n_hi <= w_hi + tol \
                    and (abs(n_lo - w_lo) <= tol
                         or abs(n_hi - w_hi) <= tol):
                fixed = dict(narrow)
                bbox = list(narrow["bbox"])
                bbox[lo], bbox[hi] = w_lo, w_hi
                fixed["bbox"] = bbox
                _views = [fixed if v is narrow else v for v in _views]
                return
    _expand_aligned("front", "top", 0)
    _expand_aligned("front", "side", 1)
    vb: Dict[str, Dict[str, Any]] = {}
    for v in _views:
        vt = v.get("view_type")
        # A section stands in for the front crop only when the sheet
        # has no real front view; otherwise it would hijack CHECK_A
        # from the actual front elevation (section listed first).
        if vt == "section" and "front" not in _types:
            vt = "front"
        if vt not in ("front", "top", "side") or vt in vb:
            continue
        x0, y0, x1, y1 = v["bbox"]
        # View bboxes span segment centrelines; pad by ~1.5 pt so the
        # crop contains the full outer stroke.  Unpadded, the clipped
        # border reads as a thin frame and silhouette extraction picks
        # an interior loop (e.g. a cutout) as the view outline.
        pad = 1.5 * zoom
        vb[vt] = {
            "x": round(x0 * zoom - pad, 1),
            "y": round(y0 * zoom - pad, 1),
            "w": round((x1 - x0) * zoom + 2 * pad, 1),
            "h": round((y1 - y0) * zoom + 2 * pad, 1),
        }
    return vb


def _try_build_revolved_bushing(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """General Detector A: Z-axis stepped revolved bushing / collar from concentric Top circles + Front step lines."""
    top_v = views_by_type.get("top")
    front_v = views_by_type.get("front")
    if not top_v or not front_v:
        return None
    tw_mm = top_v["w"] * mm_per_pt
    th_mm = top_v["h"] * mm_per_pt
    fh_mm = front_v["h"] * mm_per_pt
    if abs(tw_mm - th_mm) / max(tw_mm, th_mm, 1.0) > 0.04:
        return None
    # Z-axis revolve: the front elevation width IS the top-view
    # diameter.  A much wider front view is an axial-horizontal
    # elevation (handled by the transposed view-role variant), not a
    # disc of that width.
    fw_mm = front_v["w"] * mm_per_pt
    if abs(fw_mm - tw_mm) / max(tw_mm, 1.0) > 0.04:
        return None
    circles = top_v.get("circles") or []
    if len(circles) < 2:
        return None
    # Check concentricity around Top view center
    concentric = [
        c for c in circles
        if math.hypot(c["cx"] - top_v["cx"], c["cy"] - top_v["cy"]) * mm_per_pt <= max(0.8, tw_mm * 0.025)
    ]
    if len(concentric) < 2:
        return None
    # Outer circle must match square Top view diameter!
    diams_mm = sorted([round(c["diameter"] * mm_per_pt, 3) for c in concentric], reverse=True)
    if abs(diams_mm[0] - tw_mm) > max(0.5, tw_mm * 0.025):
        return None
    # Make sure there are NO non-concentric bolt circles dominating
    non_con = [c for c in circles if c not in concentric and c["diameter"] * mm_per_pt >= 1.5]
    if len(non_con) >= 2:
        return None

    # Extract explicit diameters & chamfers from leaders
    leaders = parsed.get("leader_callouts") or []
    diam_leaders = [lc for lc in leaders if lc["kind"] == "diameter"]
    cham_leaders = [lc for lc in leaders if lc["kind"] == "chamfer"]
    chamfer_mm = float(cham_leaders[0]["value_mm"]) if cham_leaders else 0.0

    # Derive inner bore diameter strictly from concentric circles matched against THRU/smallest leader!
    bore_d = 0.0
    thru_leaders = [lc for lc in diam_leaders if lc.get("thru")]
    if thru_leaders:
        bore_d = float(thru_leaders[0]["value_mm"])
        if not any(abs(d - bore_d) <= 0.4 for d in diams_mm):
            missing_info.append(f"Thru bore callout Ø{bore_d:g} mm does not match any concentric circle in Top view.")
            return None
    elif len(diams_mm) >= 2:
        bore_d = diams_mm[-1]

    # Reconstruct exact Z-axis stepped segments from Front view thick-stroke horizontal shoulder levels & vertical widths
    h_lvls, v_lvls = _view_hv_levels(front_v, mm_per_pt)
    if len(h_lvls) < 2:
        return None
    x0_f, _, x1_f, y1_f = front_v["bbox"]
    f_cx_mm = 0.5 * (x1_f - x0_f) * mm_per_pt

    segs: List[Dict[str, float]] = []
    # Slice between consecutive horizontal shoulder lines (skip tiny chamfer sliver <= 1.2 mm by merging into adjacent shoulder!)
    clean_z = [h_lvls[0]]
    for z in h_lvls[1:-1]:
        if (z - clean_z[-1]) > 1.2 and (h_lvls[-1] - z) > max(1.2, chamfer_mm + 0.3):
            clean_z.append(z)
    clean_z.append(h_lvls[-1])

    # Determine outer radius covering each Z band from vertical thick lines in front_v
    raw_v_segs = [
        (0.5 * (sy1 + sy2), sx1)
        for sx1, sy1, sx2, sy2 in (front_v.get("segs") or [])
        if abs(sx1 - sx2) < 0.25 and abs(sy2 - sy1) > 1.0
    ]
    for za, zb in zip(clean_z, clean_z[1:]):
        zmid = 0.5 * (za + zb)
        y_mid_pt = y1_f - (zmid / mm_per_pt)
        span_r: List[float] = []
        for sx1, sy1, sx2, sy2 in (front_v.get("segs") or []):
            if abs(sx1 - sx2) < 0.25:
                y_lo, y_hi = min(sy1, sy2), max(sy1, sy2)
                if y_lo - 1.5 <= y_mid_pt <= y_hi + 1.5:
                    span_r.append(abs((sx1 - x0_f) * mm_per_pt - f_cx_mm))
        if not span_r:
            continue
        r_out = round(max(span_r), 3)
        # Snap r_out to matching concentric top circle radius if within 0.25 mm (eliminates chamfer-edge rounding!)
        for dm in diams_mm:
            if abs(dm / 2.0 - r_out) <= 0.25:
                r_out = round(dm / 2.0, 3)
                break
        segs.append({"x0": round(za, 3), "x1": round(zb, 3), "r_in": round(bore_d / 2.0, 3), "r_out": r_out})

    if not segs:
        return None

    # Validate explicit diameter leaders match our reconstructed radii
    rec_diams = sorted({round(s["r_out"] * 2.0, 2) for s in segs} | ({round(bore_d, 2)} if bore_d > 0 else set()))
    for lc in diam_leaders:
        if not any(abs(rd - lc["value_mm"]) <= 0.25 for rd in rec_diams):
            missing_info.append(f"Diameter leader '{lc['raw_text']}' ({lc['value_mm']:g} mm) could not be matched to a stepped cylinder face.")
            return None

    features_meta: List[Dict[str, Any]] = [
        {
            "id": "outer_envelope",
            "feature_type": "outer_envelope",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": round(tw_mm, 3), "width_mm": round(tw_mm, 3), "height_mm": round(fh_mm, 3)},
        },
    ]
    # Emit each unique stepped diameter ONCE (avoid duplicate OD node between revolved_body and step_1!)
    for si, s in enumerate(segs):
        features_meta.append({
            "id": f"step_{si + 1}",
            "feature_type": "stepped_segment",
            "position_mm": [0.0, 0.0, round(0.5 * (s["x0"] + s["x1"]) - fh_mm / 2.0, 3)],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"outer_diameter_mm": round(s["r_out"] * 2.0, 3), "inner_diameter_mm": round(s["r_in"] * 2.0, 3)},
        })
    if bore_d > 0.2:
        features_meta.append({
            "id": "central_bore",
            "feature_type": "central_bore",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "top",
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": round(bore_d, 3)},
        })
    if chamfer_mm > 0.05:
        features_meta.append({
            "id": "chamfer_top",
            "feature_type": "chamfer",
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"size_mm": round(chamfer_mm, 3)},
        })
    # Merge adjacent bands of equal radii (chamfer/circle-chord levels
    # in the elevation must not fragment a collar into stacked discs).
    merged_segs: List[Dict[str, float]] = []
    for seg in segs:
        if merged_segs and abs(seg["x0"] - merged_segs[-1]["x1"]) <= 0.05 \
                and abs(seg["r_out"] - merged_segs[-1]["r_out"]) <= 0.01 \
                and abs(seg["r_in"] - merged_segs[-1]["r_in"]) <= 0.01:
            merged_segs[-1]["x1"] = seg["x1"]
        else:
            merged_segs.append(dict(seg))
    segs = merged_segs
    axial_mid = 0.5 * (segs[0]["x0"] + segs[-1]["x1"])
    ops: List[Dict[str, Any]] = []
    remaining_texts = tuple(
        str(r.get("text") if isinstance(r, dict) else r)
        for r in (parsed.get("remaining_callouts") or []))

    # Hex prism segment: end-view polygon with diagonal edges, an
    # across-flats dimension, elevation edge lines at the polygon
    # vertex offsets, and axial bands whose revolve diameter is the
    # hex corner-truncation diameter (flats < dia < 1.20*flats; a
    # flange band above that stays round).  Modeled by trimming the
    # truncation cylinder with six flat cuts per hex band — the
    # intersection is exactly the truncated hex prism.
    hex_info: Optional[Dict[str, Any]] = None
    end_profile = _extract_view_profile(top_v, mm_per_pt)
    if end_profile is not None:
        ep_poly = end_profile["polygon"]
        diag_edges = sum(
            1 for i in range(len(ep_poly))
            if abs(ep_poly[(i + 1) % len(ep_poly)][0] - ep_poly[i][0]) > 0.25
            and abs(ep_poly[(i + 1) % len(ep_poly)][1] - ep_poly[i][1]) > 0.25)
        flats = min(end_profile["length"], end_profile["width"])
        max_od = max(sg["r_out"] * 2.0 for sg in segs)
        flats_dim = _match_linear_dim(
            parsed.get("linear_dims") or [], flats, tol_mm=0.15)
        hex_bands = [sg for sg in segs
                     if flats + 0.3 < sg["r_out"] * 2.0 < flats * 1.20
                     and sg["x1"] - sg["x0"] >= 0.4 * flats]
        # Elevation edge lines at interior polygon-vertex offsets.
        vertex_offsets = sorted({round(abs(y - end_profile["width"] / 2.0), 2)
                                 for _x, y in ep_poly
                                 if 0.4 < abs(y - end_profile["width"] / 2.0)
                                 < flats * 0.62})
        elev_offsets = sorted({round(abs(v - f_cx_mm), 2) for v in v_lvls})
        # Elevation edge lines at the principal vertex offsets: the
        # silhouette offset (largest) plus at least one interior
        # vertex offset must match, covering >= 2/3 of the distinct
        # offsets.  Truncation-chord vertices (hex face meeting the
        # corner-truncation cylinder) project as a curve inside the
        # silhouette and carry no straight elevation edge line, so
        # requiring every offset rejects a genuine truncated hex.
        matched_offsets = [
            vo for vo in vertex_offsets
            if any(abs(vo - eo) <= 0.2 for eo in elev_offsets)]
        edge_lines_ok = bool(vertex_offsets) \
            and len(matched_offsets) >= 2 \
            and matched_offsets[-1] == vertex_offsets[-1] \
            and len(matched_offsets) >= math.ceil(2.0 * len(vertex_offsets) / 3.0)
        if diag_edges >= 4 and len(ep_poly) >= 8 \
                and flats < max_od - 1.0 and flats_dim is not None \
                and hex_bands and edge_lines_ok:
            flats = round(float(flats_dim["value_mm"]), 3)
            trunc_dia = round(hex_bands[0]["r_out"] * 2.0, 3)
            base_angle = 0.0 if end_profile["length"] <= end_profile["width"] else 90.0
            radial_h = trunc_dia / 2.0 - flats / 2.0 + 1.0
            for bi, band in enumerate(hex_bands):
                za = round(band["x0"] - axial_mid, 3)
                for k in range(6):
                    ang = math.radians(base_angle + 60.0 * k)
                    dist = flats / 2.0 + radial_h / 2.0
                    ops.append({
                        "id": f"hex_flat_{bi + 1}_{k + 1}",
                        "name": f"Hex flat {flats:g} mm across flats",
                        "op_type": "extrude_cut",
                        "sketch_plane": {"kind": "plane", "plane": "XY",
                                         "offset": za,
                                         "origin": [0, 0, za],
                                         "normal": [0, 0, 1],
                                         "x_dir": [1, 0, 0]},
                        "entities": [{"id": f"hex_flat_{bi + 1}_{k + 1}_e",
                                      "kind": "rect",
                                      "cx": round(dist * math.cos(ang), 3),
                                      "cy": round(dist * math.sin(ang), 3),
                                      "w": round(radial_h, 3),
                                      "h": round(flats * 1.3, 3),
                                      "angle_deg": round(
                                          base_angle + 60.0 * k, 3)}],
                        "constraints": [],
                        "params": {"depth": round(band["x1"] - band["x0"], 3),
                                   "direction": "+", "both": False},
                    })
            hex_info = {
                "across_flats_mm": flats,
                "truncation_diameter_mm": trunc_dia,
                "axial_band_lengths_mm": [round(sg["x1"] - sg["x0"], 3) for sg in hex_bands],
                "evidence": (f"end-view hex polygon + across-flats dim "
                             f"'{flats_dim.get('raw_text')}' + elevation "
                             "edge lines at vertex offsets"),
            }
            features_meta.append({
                "id": "hex_prism", "feature_type": "hex_prism",
                "position_mm": [0.0, 0.0, 0.0],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": "top", "explicit_or_inferred": "explicit",
                "params": {
                    "hex_across_flats_mm": flats,
                    "hex_truncation_diameter_mm": trunc_dia,
                    "hex_axial_length_mm": round(
                        sum(sg["x1"] - sg["x0"] for sg in hex_bands), 3),
                    "width_mm": flats,
                },
            })
        elif diag_edges >= 4 and len(ep_poly) >= 8 \
                and flats < max_od - 1.0 and flats_dim is not None:
            missing_info.append(
                f"Hexagon profile in end view (across-flats ≈{flats:g} mm, "
                f"dimension '{flats_dim.get('raw_text')}') is not modeled as "
                "a hex prism segment — axial extent/silhouette not "
                "determined from the elevation; confirm hex segment "
                "before VERIFIED.")

    # Angled face: an angle callout plus collinear diagonal segments
    # in an elevation/section view at that angle, touching two
    # distinct view-boundary edges (outer silhouette), determine a
    # cutting plane through the revolved body.  Modeled as a
    # half-space extrude cut; the revolve bands above the last
    # vertical-edge level are the angled-face region, so the top
    # segment extends to the full elevation height before trimming.
    angled_face = None
    _angle_leaders = [lc for lc in leaders if lc.get("kind") == "angle"
                      and isinstance(lc.get("angle_deg"), (int, float))]
    for _alc in _angle_leaders:
        _ang = float(_alc["angle_deg"])
        if not (20.0 <= _ang <= 70.0):
            continue
        for _vt in ("section", "front", "side"):
            _view = views_by_type.get(_vt)
            if _view is None:
                continue
            _vw, _vh = _view["w"] * mm_per_pt, _view["h"] * mm_per_pt
            if abs(_vh - fh_mm) > max(1.0, fh_mm * 0.05):
                continue
            # Group diagonal segs by line (slope sign + intercept).
            _groups: Dict[Tuple[int, float], Dict[str, Any]] = {}
            for _x1, _y1, _x2, _y2 in _view_segs_mm(_view, mm_per_pt):
                _dx, _dy = _x2 - _x1, _y2 - _y1
                if abs(_dx) < 1.0 or abs(_dy) < 1.0:
                    continue
                _seg_ang = math.degrees(math.atan2(abs(_dy), abs(_dx)))
                if abs(_seg_ang - _ang) > 2.0:
                    continue
                _slope = 1 if _dx * _dy > 0 else -1
                _intercept = (_y1 - _x1) if _slope > 0 else (_y1 + _x1)
                _key = (_slope, round(_intercept / 0.25))
                _g = _groups.setdefault(_key, {"slope": _slope,
                                               "intercepts": [],
                                               "length": 0.0, "edges": set()})
                _g["intercepts"].append(_intercept)
                _g["length"] += math.hypot(_dx, _dy)
                for _px, _py in ((_x1, _y1), (_x2, _y2)):
                    if _px <= 0.35:
                        _g["edges"].add("left")
                    if _px >= _vw - 0.35:
                        _g["edges"].add("right")
                    if _py >= _vh - 0.35:
                        _g["edges"].add("top")
                    if _py <= 0.35:
                        _g["edges"].add("bottom")
            _cands = [g for g in _groups.values()
                      if len(g["edges"]) >= 2 and g["length"] >= 0.5 * tw_mm]
            if not _cands:
                continue
            _g = max(_cands, key=lambda g: g["length"])
            _b = sorted(_g["intercepts"])[len(_g["intercepts"]) // 2]
            # Plane in centred solid coords: view x = depth axis
            # (Y for section/side, X for front), view y = Z.
            # slope+1: Z = axis + (vw/2 + b - vh/2); slope-1 mirrored.
            _offset = _vw / 2.0 + _b - _vh / 2.0 if _g["slope"] > 0 \
                else _b - _vw / 2.0 - _vh / 2.0
            _axis = 0 if _vt == "front" else 1
            _normal = [0.0, 0.0, 0.0]
            _normal[_axis] = -_g["slope"] / math.sqrt(2.0)
            _normal[2] = 1.0 / math.sqrt(2.0)
            _x_dir = [0.0, 0.0, 0.0]
            _x_dir[1 - _axis] = 1.0
            _origin = [0.0, 0.0, round(_offset, 3)]
            ops.append({
                "id": "angled_face_cut",
                "name": f"Angled face {_ang:g}°",
                "op_type": "extrude_cut",
                "sketch_plane": {"kind": "face", "plane": "XY", "offset": 0.0,
                                 "origin": _origin, "normal": _normal,
                                 "x_dir": _x_dir},
                "entities": [{"id": "angled_face_cut_e", "kind": "rect",
                              "cx": 0.0, "cy": 0.0,
                              "w": round(3.0 * tw_mm, 3),
                              "h": round(3.0 * fh_mm, 3),
                              "angle_deg": 0.0}],
                "constraints": [],
                "params": {"depth": round(2.0 * fh_mm, 3),
                           "direction": "+", "both": False},
            })
            if segs and segs[-1]["x1"] < fh_mm - 0.1:
                segs[-1]["x1"] = round(fh_mm, 3)
            angled_face = {
                "angle_deg": _ang, "source_view": _vt,
                "plane_offset_mm": round(_offset, 3),
                "evidence": (f"angle callout '{_alc.get('raw_text')}' + "
                             f"collinear {_ang:g}° diagonal segments in "
                             f"{_vt} view touching "
                             f"{'/'.join(sorted(_g['edges']))} edges"),
            }
            features_meta.append({
                "id": "angled_face", "feature_type": "angled_face",
                "position_mm": _origin, "orientation": _normal,
                "source_view": _vt, "explicit_or_inferred": "explicit",
                "params": {"angle_deg": _ang,
                           "plane_offset_mm": round(_offset, 3)},
            })
            break
        if angled_face is not None:
            break

    # Concentric circles not assigned to a modeled diameter are
    # assigned only with evidence, else block — never silently dropped:
    #  * thread depiction: diameter between tap-drill and major (or at
    #    tap-drill) of a thread designation on the sheet, larger than
    #    the modeled bore;
    #  * chamfer/edge-break: diameter offset <=0.6 mm from a modeled
    #    bore/step diameter, no dimension at that diameter, no
    #    elevation step at that diameter, and either a consistent
    #    offset magnitude across >=2 extras or an elevation chamfer
    #    inset level near a segment boundary.
    modeled_dias = [sg["r_out"] * 2.0 for sg in segs] + \
        [sg["r_in"] * 2.0 for sg in segs if sg["r_in"] > 0]
    dim_values = [float(d["value_mm"])
                  for d in (parsed.get("linear_dims") or [])]
    dim_values += [float(lc["value_mm"]) for lc in leaders
                   if isinstance(lc.get("value_mm"), (int, float))]

    def _elevation_has_dia(dm: float) -> bool:
        return any(abs(abs(v - f_cx_mm) * 2.0 - dm) <= 0.2
                   for v in v_lvls)

    extra_dias = [dm for dm in diams_mm
                  if not any(abs(dm - md) <= 0.15 for md in modeled_dias)]
    offsets = [abs(dm - min(modeled_dias, key=lambda md: abs(dm - md)))
               for dm in extra_dias]
    consistent = len(offsets) >= 2 and max(offsets) - min(offsets) <= 0.06
    # Raw (unclustered) axial levels: chamfer inset lines cluster into
    # the segment boundary at the _view_hv_levels tolerance.
    raw_axial_levels = [0.5 * (y1 + y2)
                        for x1, y1, x2, y2 in _view_segs_mm(front_v, mm_per_pt)
                        if abs(y1 - y2) < 0.25 and abs(x2 - x1) > 0.3]
    chamfer_inset = any(
        0.12 <= abs(lv - boundary) <= 0.5
        for lv in raw_axial_levels
        for boundary in [sg["x0"] for sg in segs] + [sg["x1"] for sg in segs])
    thread_designations = _thread_designations(leaders, remaining_texts)
    edge_dias: List[float] = []
    thread_dias: List[float] = []
    thread_names: List[str] = []
    unassigned_dias = []
    for dm, off in zip(extra_dias, offsets):
        depiction = None
        for major, tap, name in thread_designations:
            if tap is not None and tap - 0.15 <= dm <= major + 0.15 \
                    and dm > bore_d + 0.5:
                depiction = name
                break
        if depiction is not None:
            if not any(abs(dm - u) <= 0.15 for u in thread_dias):
                thread_dias.append(dm)
            if depiction not in thread_names:
                thread_names.append(depiction)
            continue
        if chamfer_mm > 0.05 and any(
                abs(dm - (md + 2.0 * chamfer_mm)) <= 0.15
                or abs(dm - (md - 2.0 * chamfer_mm)) <= 0.15
                for md in modeled_dias):
            edge_dias.append(dm)
            continue
        if off <= 0.6 and (consistent or chamfer_inset) \
                and not any(abs(dm - dv) <= 0.1 for dv in dim_values) \
                and not _elevation_has_dia(dm):
            edge_dias.append(dm)
            continue
        # Chamfer face diameter: elevation end-face line (near an
        # axial end) whose span equals the circle diameter, offset
        # from the modeled OD by the chamfer inset on both sides.
        end_face = any(
            abs(abs(x2 - x1) - dm) <= 0.2
            and min(abs(0.5 * (y1 + y2) - segs[0]["x0"]),
                    abs(0.5 * (y1 + y2) - segs[-1]["x1"])) <= 1.0
            for x1, y1, x2, y2 in _view_segs_mm(front_v, mm_per_pt)
            if abs(y1 - y2) < 0.25 and abs(x2 - x1) > 0.3)
        if off <= 1.2 and end_face \
                and not any(abs(dm - dv) <= 0.1 for dv in dim_values):
            edge_dias.append(dm)
            continue
        # Chamfer circle: diameter inset from the OD by twice a
        # 45° chamfer segment drawn at an axial end of the elevation
        # (inset ~= axial height ~= (OD-dia)/2), no dim at that dia.
        _inset = off / 2.0
        _chamfer_seg = any(
            abs(abs(x2 - x1) - _inset) <= 0.15
            and abs(abs(y2 - y1) - _inset) <= 0.15
            and min(y1, y2) <= segs[0]["x0"] + _inset + 0.35
            for x1, y1, x2, y2 in _view_segs_mm(front_v, mm_per_pt)
            if abs(x2 - x1) > 0.2 and abs(y2 - y1) > 0.2)
        if 0.15 <= off <= 1.2 and _chamfer_seg \
                and not any(abs(dm - dv) <= 0.1 for dv in dim_values):
            edge_dias.append(dm)
            features_meta.append({
                "id": "end_chamfer", "feature_type": "chamfer",
                "position_mm": [0.0, 0.0, round(-fh_mm / 2.0, 3)],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": "front", "explicit_or_inferred": "explicit",
                "params": {"size_mm": round(_inset, 3),
                           "chamfer_circle_diameter_mm": round(dm, 3)},
            })
            continue
        if not any(abs(dm - u) <= 0.15 for u in unassigned_dias):
            unassigned_dias.append(dm)
    thread_depth = None
    if thread_dias:
        # Explicit thread depth in the callout text (e.g.
        # "1/4-20 UNC 5.00" / depth symbol) models a blind tapped
        # bore; without it the depth blocks specifically.
        import re as _re_td
        for rec in (parsed.get("_bound_callouts") or []):
            if rec.get("kind") != "thread_callout":
                continue
            pt = _parse_thread_callout(rec)
            if not pt:
                continue
            txt = str(rec.get("text") or "")
            m = _re_td.search(
                r"(?:[\u21a7\u25bc]|DEEP|DEPTH)\s*(\d+(?:\.\d+)?)"
                r"|(?:UNC|UNF)\s+(\d+(?:\.\d+)?)\s*$", txt, _re_td.I)
            if m:
                val = float(m.group(1) or m.group(2))
                if 0.5 < val < fh_mm and abs(val - (pt.get("pitch_mm") or -1)) > 0.01:
                    thread_depth = round(val, 3)
                    break
        if thread_depth is not None and segs:
            # Blind bore from the segment-start end to the called-out
            # depth; solid above it (never guess a through bore).
            split_segs: List[Dict[str, float]] = []
            for sg in segs:
                if sg["x1"] <= thread_depth:
                    split_segs.append(sg)
                elif sg["x0"] >= thread_depth:
                    split_segs.append({**sg, "r_in": 0.0})
                else:
                    split_segs.append({**sg, "x1": thread_depth})
                    split_segs.append({**sg, "x0": thread_depth,
                                       "r_in": 0.0})
            segs = split_segs
            features_meta.append({
                "id": "threaded_blind_bore", "feature_type": "blind_hole",
                "position_mm": [0.0, 0.0, round(thread_depth / 2.0 - fh_mm / 2.0, 3)],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": "top", "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": round(bore_d, 3),
                           "depth_mm": thread_depth,
                           "blind_depth_mm": thread_depth},
            })
        else:
            missing_info.append(
                f"Thread {'/'.join(thread_names)} depiction circle(s) "
                f"Ø{', Ø'.join(f'{d:g}' for d in sorted(thread_dias))} mm in "
                "the end view assigned as tap/minor depiction — tapped bore "
                "depth/axial extent not dimensioned in the elevation; "
                "confirm thread depth before VERIFIED.")
    # Angle callouts with no matching taper diagonal in the elevation
    # are angled faces/features the axisymmetric builder cannot model.
    for lc in leaders:
        if lc.get("kind") == "angle" and isinstance(lc.get("angle_deg"), (int, float)):
            if angled_face is not None and abs(
                    float(lc["angle_deg"]) - angled_face["angle_deg"]) <= 0.5:
                continue
            missing_info.append(
                f"Angle callout '{lc.get('raw_text')}' "
                f"({float(lc['angle_deg']):g}°) not modeled by the "
                "axisymmetric builder — confirm angled face/feature "
                "geometry before VERIFIED.")
            break
    if unassigned_dias:
        missing_info.append(
            "Concentric circle(s) Ø"
            + ", Ø".join(f"{d:g}" for d in sorted(unassigned_dias))
            + " mm in the end view are not assigned to a modeled "
              "bore/step diameter — confirm unmodeled feature geometry.")

    # Radial cross-hole (set screw): a concentric circle group centred
    # in the axial elevation is a hole whose axis is radial, normal to
    # that view.  Modeled through the wall to the bore; the smallest
    # circle is the modeled (tap-drill) diameter, larger concentric
    # circles are thread depiction.
    radial_info: Optional[Dict[str, Any]] = None
    front_circles = _view_circles_mm(front_v, mm_per_pt)
    centred = [c for c in front_circles
               if abs(c["cx"] - f_cx_mm) <= 0.6
               and abs(c["cy"] - fh_mm / 2.0) <= max(0.6, fh_mm * 0.08)
               and 1.0 <= c["diameter"] < min(tw_mm, fh_mm)]
    if centred:
        dias_r = sorted({round(c["diameter"], 3) for c in centred})
        hole_d = dias_r[0]
        max_r = max(sg["r_out"] for sg in segs)
        z_pos = round(centred[0]["cy"] - axial_mid, 3)
        ops.append({
            "id": "radial_hole_1",
            "name": f"Radial hole Ø{hole_d:g} mm",
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "face", "plane": "XZ",
                             "offset": 0.0,
                             "origin": [0, round(max_r + 2.0, 3), z_pos],
                             "normal": [0, 1, 0], "x_dir": [1, 0, 0]},
            "entities": [{"id": "radial_hole_1_c", "kind": "circle",
                          "cx": 0.0, "cy": 0.0,
                          "r": round(hole_d / 2.0, 3)}],
            "constraints": [],
            "params": {"depth": round(max_r + 2.0, 3),
                       "direction": "-", "both": False},
        })
        features_meta.append({
            "id": "radial_hole_1", "feature_type": "blind_hole",
            "position_mm": [0.0, round(0.5 * (max_r + bore_d / 2.0), 3),
                            z_pos],
            "orientation": [0.0, 1.0, 0.0],
            "source_view": "front", "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": hole_d,
                       "depth_mm": round(max_r - bore_d / 2.0, 3),
                       "concentric_dias_mm": dias_r},
        })
        radial_info = {"diameter_mm": hole_d,
                       "depiction_dias_mm": dias_r[1:],
                       "axial_position_mm": centred[0]["cy"]}

    spec = ParametricModelSpec(
        part_type="multiview_feature_graph",
        part_name=f"Stepped Revolved ({tw_mm:.1f}×{fh_mm:.1f} mm)",
        units="mm",
        projection=projection,
        length=round(tw_mm, 3),
        width=round(tw_mm, 3),
        height=round(fh_mm, 3),
        outer_diameter=round(max(sg["r_out"] * 2.0 for sg in segs), 3),
        inner_diameter=round(bore_d, 3),
        chamfer_size=round(chamfer_mm, 3),
        hole_pattern_type="none",
        hole_pattern_count=0,
        operations=ops,
        feature_graph={
            "source": "vector_pdf_revolved",
            "revolve_axis": "Z",
            "revolve_segments": segs,
            **({"hex_prism": hex_info} if hex_info else {}),
            **({"angled_face": angled_face} if angled_face else {}),
            **({"radial_hole": radial_info} if radial_info else {}),
            **({"concentric_edge_circles_assigned_mm": sorted(edge_dias),
                "concentric_edge_circle_evidence": (
                    "chamfer/edge-break depiction: small offset from a "
                    "modeled bore/step diameter with consistent offset, "
                    "elevation chamfer inset, or elevation end-face "
                    "span equal to the circle diameter")}
               if edge_dias else {}),
            **({"thread_depiction_circles_assigned_mm": sorted(thread_dias),
                "thread_depiction_evidence": (
                    f"thread {'/'.join(thread_names)} tap/minor "
                    "depiction diameters")}
               if thread_dias else {}),
        },
    )
    return spec, features_meta

def _try_build_plate_with_holes(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """General Detector B: Flat or filleted plate with exact leader-matched holes & central bore."""
    top_v = views_by_type.get("top")
    front_v = views_by_type.get("front")
    if not top_v or not front_v:
        return None
    leaders = parsed.get("leader_callouts") or []
    # Don't grab shell enclosures or brackets (they have wall/floor callouts or nested wall frames!)
    if any(lc["kind"] in ("wall_thickness", "floor_thickness", "keyway") for lc in leaders):
        return None
    L_mm = round(top_v["w"] * mm_per_pt, 3)
    W_mm = round(top_v["h"] * mm_per_pt, 3)
    H_mm = round(front_v["h"] * mm_per_pt, 3)
    if H_mm > min(L_mm, W_mm) * 0.55 or H_mm < 0.8:
        return None
    # Reject if front view has intermediate horizontal shelves/steps (e.g. L/U brackets or bosses!)
    h_lvls, _ = _view_hv_levels(front_v, mm_per_pt)
    if len(h_lvls) > 2:
        return None
    # Never silently ignore top-view circles/slots no leader assigns:
    # fall through to the generic plate/bracket profile builder, which
    # assigns them from geometry or blocks with a specific reason.
    _diam_leaders = [lc for lc in leaders if lc["kind"] == "diameter"]
    _unassigned = [
        c for c in (top_v.get("circles") or [])
        if 1.0 <= c["diameter"] * mm_per_pt
        <= min(top_v["w"], top_v["h"]) * mm_per_pt * 1.02
        and not any(abs(c["diameter"] * mm_per_pt - float(lc["value_mm"]))
                    <= max(0.35, float(lc["value_mm"]) * 0.025)
                    for lc in _diam_leaders)
    ]
    if _unassigned:
        return None
    if _detect_interior_slots_from_view(top_v, mm_per_pt,
                                        list(top_v.get("circles") or [])):
        return None
    # Cross-check front height against linear dim if present
    ld_h = _match_linear_dim(parsed.get("linear_dims") or [], H_mm, view_type="front", axis="V", tol_mm=0.2)
    if ld_h:
        H_mm = round(float(ld_h["value_mm"]), 3)
    ld_l = _match_linear_dim(parsed.get("linear_dims") or [], L_mm, view_type="top", axis="H", tol_mm=0.2)
    if ld_l:
        L_mm = round(float(ld_l["value_mm"]), 3)
    ld_w = _match_linear_dim(parsed.get("linear_dims") or [], W_mm, view_type="top", axis="V", tol_mm=0.2)
    if ld_w:
        W_mm = round(float(ld_w["value_mm"]), 3)

    # Match EVERY diameter leader callout to exact tessellated circles inside top_v!
    top_circles = list(top_v.get("circles") or [])
    holes_out: List[Dict[str, Any]] = []
    features_meta: List[Dict[str, Any]] = [
        {
            "id": "outer_envelope",
            "feature_type": "outer_envelope",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "top",
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": L_mm, "width_mm": W_mm, "height_mm": H_mm},
        }
    ]
    used_circs: set[int] = set()
    for lc in leaders:
        if lc["kind"] != "diameter":
            continue
        val = float(lc["value_mm"])
        qty = int(lc.get("quantity", 1))
        matched = [
            (ci, c) for ci, c in enumerate(top_circles)
            if ci not in used_circs and abs(c["diameter"] * mm_per_pt - val) <= max(0.35, val * 0.025)
        ]
        if len(matched) != qty:
            missing_info.append(
                f"Hole callout '{lc['raw_text']}' specifies {qty}× Ø{val:g} mm, but found {len(matched)} matching circles in Top view."
            )
            return None
        for ci, c in matched:
            used_circs.add(ci)
            hx = round((c["cx"] - top_v["cx"]) * mm_per_pt, 3)
            hy = round((top_v["cy"] - c["cy"]) * mm_per_pt, 3)
            hid = f"hole_{len(holes_out) + 1}"
            dp = float(lc["depth_mm"]) if (lc.get("depth_mm") and not lc.get("thru") and float(lc["depth_mm"]) < H_mm - 0.1) else None
            # Pass depth=None for THRU holes so cad_engine cuts completely past z_min (never leaves a 0.5mm bottom skin!)
            holes_out.append({
                "id": hid,
                "label": f"Hole Ø{val:g} mm ({lc['raw_text']})",
                "x": hx,
                "y": hy,
                "diameter": round(val, 3),
                "depth": dp,
                "count": 1,
                "position_source": "vector_pdf_chain",
            })
            features_meta.append({
                "id": hid,
                "feature_type": "blind_hole" if dp else "through_hole",
                "position_mm": [hx, hy, 0.0],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": "top",
                "explicit_or_inferred": "explicit",
                "position_source": "vector_pdf_chain",
                "params": {"diameter_mm": round(val, 3), "depth_mm": dp},
            })

    # Optional corner fillet radius
    fillet_r = 0.0
    r_leaders = [lc for lc in leaders if lc["kind"] == "fillet_radius"]
    if r_leaders:
        cand_r = float(r_leaders[0]["value_mm"])
        if 0.2 <= cand_r <= min(L_mm, W_mm) * 0.45:
            fillet_r = round(cand_r, 3)
            features_meta.append({
                "id": "corner_fillets",
                "feature_type": "fillet",
                "source_view": "top",
                "explicit_or_inferred": "explicit",
                "params": {"radius_mm": fillet_r},
            })

    spec = ParametricModelSpec(
        part_type="plate_with_holes",
        part_name=f"Plate ({L_mm:g}×{W_mm:g}×{H_mm:g} mm)",
        units="mm",
        projection=projection,
        length=L_mm,
        width=W_mm,
        height=H_mm,
        fillet_radius=fillet_r,
        hole_pattern_type="none",
        hole_pattern_count=0,
        holes=holes_out,
    )
    return spec, features_meta


def _try_build_shell_enclosure(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """General Detector C: Open-top hollow enclosure with wall/floor thickness, corner fillets, bosses & blind holes."""
    top_v = views_by_type.get("top")
    front_v = views_by_type.get("front")
    if not top_v or not front_v:
        return None
    leaders = parsed.get("leader_callouts") or []
    wall_lc = next((lc for lc in leaders if lc["kind"] == "wall_thickness"), None)
    floor_lc = next((lc for lc in leaders if lc["kind"] == "floor_thickness"), None)
    if not wall_lc and not floor_lc:
        return None
    if not wall_lc or not floor_lc:
        missing_info.append("Shell enclosure missing explicit wall or floor thickness callout.")
        return None

    L_mm = round(top_v["w"] * mm_per_pt, 3)
    W_mm = round(top_v["h"] * mm_per_pt, 3)
    H_mm = round(front_v["h"] * mm_per_pt, 3)
    # Snap outer dimensions to exact matching linear dims (±0.15 mm) to eliminate float rounding drift
    ld_l = _match_linear_dim(parsed.get("linear_dims") or [], L_mm, view_type="top", axis="H", tol_mm=0.2)
    if ld_l:
        L_mm = round(float(ld_l["value_mm"]), 3)
    ld_w = _match_linear_dim(parsed.get("linear_dims") or [], W_mm, view_type="top", axis="V", tol_mm=0.2)
    if ld_w:
        W_mm = round(float(ld_w["value_mm"]), 3)
    ld_h = _match_linear_dim(parsed.get("linear_dims") or [], H_mm, view_type="front", axis="V", tol_mm=0.2)
    if ld_h:
        H_mm = round(float(ld_h["value_mm"]), 3)
    wall = float(wall_lc["value_mm"])
    floor = float(floor_lc["value_mm"])
    cav_l = round(L_mm - 2.0 * wall, 3)
    cav_w = round(W_mm - 2.0 * wall, 3)
    cav_d = round(H_mm - floor, 3)
    if cav_l <= 2.0 or cav_w <= 2.0 or cav_d <= 1.0:
        return None

    r_leaders = [lc for lc in leaders if lc["kind"] == "fillet_radius"]
    fillet_r = round(float(r_leaders[0]["value_mm"]), 3) if r_leaders else 0.0
    top_circles = list(top_v.get("circles") or [])

    # Generic boss/pilot-hole pairing: any diameter leader whose circles are concentric with a smaller blind hole!
    hole_lc = next((lc for lc in leaders if lc["kind"] == "diameter" and lc.get("depth_mm")), None)
    boss_lc = next(
        (lc for lc in leaders if lc["kind"] == "diameter" and "BOSS" in str(lc.get("raw_text", "")).upper()),
        None,
    )
    if boss_lc is None and hole_lc is not None:
        h_val_c = float(hole_lc["value_mm"])
        h_circs = [c for c in top_circles if abs(c["diameter"] * mm_per_pt - h_val_c) <= max(0.35, h_val_c * 0.03)]
        for lc in leaders:
            if lc["kind"] != "diameter" or lc is hole_lc or float(lc["value_mm"]) <= h_val_c + 0.5:
                continue
            b_val_c = float(lc["value_mm"])
            b_circs = [c for c in top_circles if abs(c["diameter"] * mm_per_pt - b_val_c) <= max(0.35, b_val_c * 0.03)]
            if b_circs and len(b_circs) == len(h_circs) and all(
                any(math.hypot(bc["cx"] - hc["cx"], bc["cy"] - hc["cy"]) * mm_per_pt <= 0.5 for hc in h_circs)
                for bc in b_circs
            ):
                boss_lc = lc
                break

    ops: List[Dict[str, Any]] = [
        {
            "id": "shell_cavity",
            "name": f"Shell Cavity ({cav_l:g}×{cav_w:g}×{cav_d:g} mm, wall={wall:g}, floor={floor:g})",
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": 0.0, "auto_face_side": "+Z", "origin": [0, 0, 0], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "entities": [{"id": "cav_r", "kind": "rect", "cx": 0.0, "cy": 0.0, "w": cav_l, "h": cav_w}],
            "constraints": [],
            "params": {"depth": cav_d, "direction": "-", "both": False},
        }
    ]
    boss_h_ld = next(
        (ld for ld in (parsed.get("linear_dims") or []) if ld.get("view_type") == "front" and ld.get("axis") == "V" and float(ld["value_mm"]) < H_mm - 1.0),
        None,
    )
    boss_h = float(boss_h_ld["value_mm"]) if boss_h_ld else None
    if boss_lc and boss_h is None:
        missing_info.append("Enclosure internal boss height not explicitly verified.")
    if boss_lc and boss_h is not None:
        b_val = float(boss_lc["value_mm"])
        b_matches = [c for c in top_circles if abs(c["diameter"] * mm_per_pt - b_val) <= max(0.35, b_val * 0.03)]
        if len(b_matches) == int(boss_lc.get("quantity", 1)):
            for bi, c in enumerate(b_matches):
                bx = round((c["cx"] - top_v["cx"]) * mm_per_pt, 3)
                by = round((top_v["cy"] - c["cy"]) * mm_per_pt, 3)
                ops.append({
                    "id": f"boss_{bi + 1}",
                    "name": f"Boss {bi + 1} Ø{b_val:g}×{boss_h:g} mm",
                    "op_type": "extrude_boss",
                    "sketch_plane": {"kind": "plane", "plane": "XY", "offset": round(-H_mm / 2.0 + floor, 3), "origin": [0, 0, round(-H_mm / 2.0 + floor, 3)], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                    "entities": [{"id": f"bc_{bi}", "kind": "circle", "cx": bx, "cy": by, "r": round(b_val / 2.0, 3)}],
                    "constraints": [],
                    "params": {"depth": boss_h, "direction": "+", "both": False},
                })
        else:
            missing_info.append(f"Boss callout '{boss_lc['raw_text']}' count mismatch in Top view.")

    holes_out: List[Dict[str, Any]] = []
    if hole_lc:
        h_val = float(hole_lc["value_mm"])
        h_dp = float(hole_lc["depth_mm"])
        h_matches = [c for c in top_circles if abs(c["diameter"] * mm_per_pt - h_val) <= max(0.35, h_val * 0.03)]
        if len(h_matches) == int(hole_lc.get("quantity", 1)):
            for hi, c in enumerate(h_matches):
                hx = round((c["cx"] - top_v["cx"]) * mm_per_pt, 3)
                hy = round((top_v["cy"] - c["cy"]) * mm_per_pt, 3)
                top_z = round(-H_mm / 2.0 + floor + (boss_h if boss_h else cav_d), 3)
                ops.append({
                    "id": f"pilot_{hi + 1}",
                    "name": f"Pilot Hole {hi + 1} Ø{h_val:g} ↧{h_dp:g} mm",
                    "op_type": "extrude_cut",
                    "sketch_plane": {"kind": "plane", "plane": "XY", "offset": top_z, "origin": [0, 0, top_z], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                    "entities": [{"id": f"ph_{hi}", "kind": "circle", "cx": hx, "cy": hy, "r": round(h_val / 2.0, 3)}],
                    "constraints": [],
                    "params": {"depth": h_dp, "direction": "-", "both": False},
                })
        else:
            missing_info.append(f"Pilot hole callout '{hole_lc['raw_text']}' count mismatch in Top view.")

    features_meta: List[Dict[str, Any]] = [
        {
            "id": "outer_envelope",
            "feature_type": "outer_envelope",
            "source_view": "top",
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": L_mm, "width_mm": W_mm, "height_mm": H_mm, "wall_mm": wall},
        },
        {
            "id": "enclosure_shell",
            "feature_type": "pocket",
            "source_view": "top",
            "explicit_or_inferred": "explicit",
            "params": {"width_mm": cav_w, "length_mm": cav_l, "depth_mm": cav_d, "wall_mm": wall},
        },
    ]
    if fillet_r > 0.05:
        features_meta.append({
            "id": "corner_fillets",
            "feature_type": "fillet",
            "source_view": "top",
            "explicit_or_inferred": "explicit",
            "params": {"radius_mm": fillet_r},
        })
    if boss_lc and boss_h is not None:
        b_val = float(boss_lc["value_mm"])
        b_matches = [c for c in top_circles if abs(c["diameter"] * mm_per_pt - b_val) <= max(0.35, b_val * 0.03)]
        if len(b_matches) == int(boss_lc.get("quantity", 1)):
            for bi, c in enumerate(b_matches):
                features_meta.append({
                    "id": f"boss_{bi + 1}",
                    "feature_type": "through_hole",
                    "position_mm": [round((c["cx"] - top_v["cx"]) * mm_per_pt, 3), round((top_v["cy"] - c["cy"]) * mm_per_pt, 3), 0.0],
                    "orientation": [0.0, 0.0, 1.0],
                    "source_view": "top",
                    "explicit_or_inferred": "explicit",
                    "params": {"diameter_mm": round(b_val, 3), "depth_mm": boss_h},
                })
    if hole_lc:
        h_val = float(hole_lc["value_mm"])
        h_dp = float(hole_lc["depth_mm"])
        h_matches = [c for c in top_circles if abs(c["diameter"] * mm_per_pt - h_val) <= max(0.35, h_val * 0.03)]
        if len(h_matches) == int(hole_lc.get("quantity", 1)):
            for hi, c in enumerate(h_matches):
                features_meta.append({
                    "id": f"pilot_{hi + 1}",
                    "feature_type": "blind_hole",
                    "position_mm": [round((c["cx"] - top_v["cx"]) * mm_per_pt, 3), round((top_v["cy"] - c["cy"]) * mm_per_pt, 3), 0.0],
                    "orientation": [0.0, 0.0, 1.0],
                    "source_view": "top",
                    "explicit_or_inferred": "explicit",
                    "params": {"diameter_mm": round(h_val, 3), "depth_mm": h_dp},
                })
    spec = ParametricModelSpec(
        part_type="plate_with_holes",
        part_name=f"Enclosure ({L_mm:g}×{W_mm:g}×{H_mm:g} mm)",
        units="mm",
        projection=projection,
        length=L_mm,
        width=W_mm,
        height=H_mm,
        fillet_radius=fillet_r,
        hole_pattern_type="none",
        hole_pattern_count=0,
        holes=holes_out,
        operations=ops,
    )
    return spec, features_meta


def _try_build_l_or_u_bracket(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """General Detector D: Orthogonal L-profile or U-profile bracket from Front H/V thick levels + per-face circles."""
    front_v = views_by_type.get("front")
    top_v = views_by_type.get("top")
    side_v = views_by_type.get("side")
    if not front_v or not (top_v or side_v):
        return None
    leaders = parsed.get("leader_callouts") or []
    thk_lc = next((lc for lc in leaders if lc["kind"] == "thickness"), None)
    if not thk_lc:
        return None
    t = float(thk_lc["value_mm"])
    L_mm = round(front_v["w"] * mm_per_pt, 3)
    H_mm = round(front_v["h"] * mm_per_pt, 3)
    W_mm = round((top_v["h"] if top_v else side_v["w"]) * mm_per_pt, 3)
    if t <= 0.4 or t >= min(L_mm, H_mm) * 0.45:
        return None

    h_lvls, v_lvls = _view_hv_levels(front_v, mm_per_pt)
    # Detect L-profile: horizontal level near t AND vertical level near t OR (L - t)
    is_l_left = (
        any(abs(h - t) <= 0.5 for h in h_lvls)
        and any(abs(v - t) <= 0.5 for v in v_lvls)
        and not any(abs(v - (L_mm - t)) <= 0.5 for v in v_lvls)
    )
    is_l_right = (
        any(abs(h - t) <= 0.5 for h in h_lvls)
        and any(abs(v - (L_mm - t)) <= 0.5 for v in v_lvls)
        and not any(abs(v - t) <= 0.5 for v in v_lvls)
    )
    is_u = (
        any(abs(h - t) <= 0.5 for h in h_lvls)
        and any(abs(v - t) <= 0.5 for v in v_lvls)
        and any(abs(v - (L_mm - t)) <= 0.5 for v in v_lvls)
    )
    if not (is_l_left or is_l_right or is_u):
        return None

    x0, y0 = -L_mm / 2.0, -H_mm / 2.0
    if is_l_left:
        poly = [
            [x0, y0], [x0 + L_mm, y0], [x0 + L_mm, y0 + t],
            [x0 + t, y0 + t], [x0 + t, y0 + H_mm], [x0, y0 + H_mm],
        ]
        inner_bend_pts = [[x0 + t, y0 + t]]
        outer_bend_pts = [[x0, y0]]
        kind_lbl = "L-Bracket"
    elif is_l_right:
        poly = [
            [x0, y0], [x0 + L_mm, y0], [x0 + L_mm, y0 + H_mm],
            [x0 + L_mm - t, y0 + H_mm], [x0 + L_mm - t, y0 + t], [x0, y0 + t],
        ]
        inner_bend_pts = [[x0 + L_mm - t, y0 + t]]
        outer_bend_pts = [[x0 + L_mm, y0]]
        kind_lbl = "L-Bracket"
    else:
        poly = [
            [x0, y0], [x0 + L_mm, y0], [x0 + L_mm, y0 + H_mm],
            [x0 + L_mm - t, y0 + H_mm], [x0 + L_mm - t, y0 + t],
            [x0 + t, y0 + t], [x0 + t, y0 + H_mm], [x0, y0 + H_mm],
        ]
        inner_bend_pts = [[x0 + t, y0 + t], [x0 + L_mm - t, y0 + t]]
        outer_bend_pts = [[x0, y0], [x0 + L_mm, y0]]
        kind_lbl = "U-Bracket"

    # Cut per-face holes matched from Top & Side views (never silently ignore hole circles!)
    ops: List[Dict[str, Any]] = []
    features_meta: List[Dict[str, Any]] = [
        {
            "id": "outer_envelope",
            "feature_type": "outer_envelope",
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": L_mm, "width_mm": W_mm, "height_mm": H_mm},
        },
    ]
    if top_v:
        for hi, c in enumerate(top_v.get("circles") or []):
            hd = round(c["diameter"] * mm_per_pt, 3)
            if hd < 1.0:
                continue
            hx = round((c["cx"] - top_v["cx"]) * mm_per_pt, 3)
            # Plane.XZ extrudes along -Y (0 -> -W_mm), so center Y sits at -W_mm / 2.0!
            hy = round((top_v["cy"] - c["cy"]) * mm_per_pt - W_mm / 2.0, 3)
            ops.append({
                "id": f"top_hole_{hi + 1}",
                "name": f"Top Flange Hole Ø{hd:g} mm",
                "op_type": "extrude_cut",
                "sketch_plane": {"kind": "plane", "plane": "XY", "offset": round(y0 + t + 1.0, 3), "origin": [0, 0, round(y0 + t + 1.0, 3)], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                "entities": [{"id": f"th_{hi}", "kind": "circle", "cx": hx, "cy": hy, "r": round(hd / 2.0, 3)}],
                "constraints": [],
                "params": {"depth": t + 4.0, "direction": "-", "both": False},
            })
            features_meta.append({
                "id": f"top_hole_{hi + 1}",
                "feature_type": "through_hole",
                "position_mm": [hx, hy, 0.0],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": "top",
                "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": hd, "depth_mm": t},
            })
    if side_v:
        for hi, c in enumerate(side_v.get("circles") or []):
            hd = round(c["diameter"] * mm_per_pt, 3)
            if hd < 1.0:
                continue
            sy = round((c["cx"] - side_v["cx"]) * mm_per_pt - W_mm / 2.0, 3)
            sz = round((side_v["cy"] - c["cy"]) * mm_per_pt, 3)
            ops.append({
                "id": f"side_hole_{hi + 1}",
                "name": f"Side Leg Hole Ø{hd:g} mm",
                "op_type": "extrude_cut",
                "sketch_plane": {"kind": "plane", "plane": "YZ", "offset": 0.0, "origin": [0, 0, 0], "normal": [1, 0, 0], "x_dir": [0, 1, 0]},
                "entities": [{"id": f"sh_{hi}", "kind": "circle", "cx": sy, "cy": sz, "r": round(hd / 2.0, 3)}],
                "constraints": [],
                "params": {"depth": L_mm + 4.0, "direction": "+", "both": True},
            })
            features_meta.append({
                "id": f"side_hole_{hi + 1}",
                "feature_type": "through_hole",
                "position_mm": [0.0, sy, sz],
                "orientation": [1.0, 0.0, 0.0],
                "source_view": "side",
                "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": hd, "depth_mm": t},
            })

    # Apply explicit bend inside/outside fillets when dimensioned; otherwise block VERIFIED honestly!
    r_leaders = [lc for lc in leaders if lc["kind"] == "fillet_radius"]
    fg_extra: Dict[str, Any] = {}
    if r_leaders:
        r_in = round(float(r_leaders[0]["value_mm"]), 3)
        if 0.2 <= r_in <= min(L_mm, H_mm) * 0.25:
            # Check actual vector endpoints in `front_v`: if thick edges meet directly at the
            # outer bend corner (within 0.6 mm), it is a SHARP outer corner (fillet inner only);
            # otherwise it is a curved sheet-metal outer bend (r_out = r_in + t)!
            fx0, _, fx1, fy1 = front_v["bbox"]
            tol_pt = 0.6 / max(mm_per_pt, 1e-6)
            check_corners = [(fx0, fy1)] if is_l_left else ([(fx1, fy1)] if is_l_right else [(fx0, fy1), (fx1, fy1)])
            is_sharp_outer = any(
                math.hypot(sx - cx_p, sy - cy_p) <= tol_pt
                for cx_p, cy_p in check_corners
                for sx1, sy1, sx2, sy2 in (front_v.get("segs") or [])
                for sx, sy in ((sx1, sy1), (sx2, sy2))
            )
            fg_extra["bend_fillets"] = {
                "inner_radius": r_in,
                "outer_radius": 0.0 if is_sharp_outer else round(r_in + t, 3),
                "inner_pts": inner_bend_pts,
                "outer_pts": [] if is_sharp_outer else outer_bend_pts,
            }
        else:
            missing_info.append(f"Bend radius R{r_in:g} mm out of geometric range for bracket thickness {t:g} mm.")
    else:
        missing_info.append("Sheet-metal bend inside radius not dimensioned — confirm bend radius before manufacturing.")

    if r_leaders and fg_extra.get("bend_fillets"):
        features_meta.append({
            "id": "bend_fillets",
            "feature_type": "fillet",
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"radius_mm": fg_extra["bend_fillets"]["inner_radius"]},
        })
    # Note: cad_engine.py custom_profile extrudes `spec.height` along +Y and maps profile vertical height to `spec.width`!
    spec = ParametricModelSpec(
        part_type="custom_profile",
        part_name=f"{kind_lbl} ({L_mm:g}×{W_mm:g}×{H_mm:g} mm, t={t:g})",
        units="mm",
        projection=projection,
        length=L_mm,
        width=H_mm,
        height=W_mm,
        profile_polygon=poly,
        hole_pattern_type="none",
        hole_pattern_count=0,
        operations=ops,
        feature_graph=fg_extra or None,
    )
    return spec, features_meta


def _try_build_base_with_cyl_boss(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """General Detector E: Rectangular base plate with central cylindrical boss/bore & base mounting holes."""
    top_v = views_by_type.get("top")
    front_v = views_by_type.get("front")
    if not top_v or not front_v:
        return None
    # A circular front view is an end view of a revolved part (collar/
    # bushing), not a boss elevation: circle-chord levels would
    # fabricate a disconnected boss-on-plate.  The circular-front
    # view-role variant builds the single-body revolve instead.
    if _is_circular_view(front_v, mm_per_pt):
        return None
    leaders = parsed.get("leader_callouts") or []
    if any(lc["kind"] in ("wall_thickness", "floor_thickness", "thickness", "keyway") for lc in leaders):
        return None
    L_mm = round(top_v["w"] * mm_per_pt, 3)
    W_mm = round(top_v["h"] * mm_per_pt, 3)
    H_mm = round(front_v["h"] * mm_per_pt, 3)
    top_circles = list(top_v.get("circles") or [])
    if len(top_circles) < 2:
        return None
    # Concentric boss OD + optional bore ID centered at top_v center
    con = sorted(
        [
            c for c in top_circles
            if math.hypot(c["cx"] - top_v["cx"], c["cy"] - top_v["cy"]) * mm_per_pt <= max(0.8, min(L_mm, W_mm) * 0.04)
        ],
        key=lambda c: c["diameter"],
        reverse=True,
    )
    if not con:
        return None
    boss_od = round(con[0]["diameter"] * mm_per_pt, 3)
    if boss_od >= min(L_mm, W_mm) * 0.96 or boss_od < min(L_mm, W_mm) * 0.25:
        return None
    bore_d = round(con[-1]["diameter"] * mm_per_pt, 3) if len(con) >= 2 else 0.0
    h_lvls, _ = _view_hv_levels(front_v, mm_per_pt)
    if len(h_lvls) < 3:
        return None
    # Pick lowest substantive base thickness level matching an explicit front-view dim (total_h - boss_h)
    base_h = None
    for lv in h_lvls[1:-1]:
        if 1.5 <= lv <= H_mm * 0.65:
            # Prefer level whose complement (H - lv) matches a vertical front linear dim!
            if _match_linear_dim(parsed.get("linear_dims") or [], H_mm - lv, view_type="front", axis="V", tol_mm=0.25):
                base_h = round(lv, 3)
                break
    if base_h is None:
        base_h = round(h_lvls[1], 3)
    boss_h = round(H_mm - base_h, 3)
    if boss_h < 2.0 or base_h < 1.5:
        return None

    # Snap outer dims to matching linear dims
    for axis, target_v, vt, key in (("H", L_mm, "top", "L"), ("V", W_mm, "top", "W"), ("V", H_mm, "front", "H")):
        ld = _match_linear_dim(parsed.get("linear_dims") or [], target_v, view_type=vt, axis=axis, tol_mm=0.2)
        if ld:
            if key == "L":
                L_mm = round(float(ld["value_mm"]), 3)
            elif key == "W":
                W_mm = round(float(ld["value_mm"]), 3)
            else:
                H_mm = round(float(ld["value_mm"]), 3)
    boss_h = round(H_mm - base_h, 3)

    base_holes = [c for c in top_circles if c not in con and c["diameter"] * mm_per_pt >= 1.5]
    holes_out: List[Dict[str, Any]] = []
    ops: List[Dict[str, Any]] = [
        {
            "id": "cyl_boss",
            "name": f"Central Boss Ø{boss_od:g}×{boss_h:g} mm",
            "op_type": "extrude_boss",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": round(base_h / 2.0, 3), "origin": [0, 0, round(base_h / 2.0, 3)], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "entities": [{"id": "cb_c", "kind": "circle", "cx": 0.0, "cy": 0.0, "r": round(boss_od / 2.0, 3)}],
            "constraints": [],
            "params": {"depth": boss_h, "direction": "+", "both": False},
        }
    ]
    bore_depth: Optional[float] = None
    if bore_d >= 1.5:
        # Check for an explicit vertical linear dim inside front/section strictly less than H_mm
        # and distinct from base_h / boss_h (identifies a blind central bore, e.g. depth 35 on H=42!).
        cand_depths = [
            round(float(ld["value_mm"]), 3)
            for ld in (parsed.get("linear_dims") or [])
            if ld.get("view_type") in ("front", "section") and ld.get("axis") == "V"
            and base_h + 1.0 < float(ld["value_mm"]) < H_mm - 0.5
            and abs(float(ld["value_mm"]) - boss_h) > 0.5
        ]
        # Verify depth line actually exists as a horizontal edge inside front_v at (H_mm - d)
        h_lvls_set = h_lvls
        for cd in cand_depths:
            if any(abs(lv - (H_mm - cd)) <= 0.6 for lv in h_lvls_set):
                bore_depth = cd
                break
        cut_d = bore_depth if bore_depth is not None else (H_mm + 4.0)
        ops.append({
            "id": "central_bore",
            "name": f"Central Bore Ø{bore_d:g} mm" + (f" (depth {bore_depth:g} mm)" if bore_depth is not None else " (THRU)"),
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": round(base_h / 2.0 + boss_h, 3), "origin": [0, 0, round(base_h / 2.0 + boss_h, 3)], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "entities": [{"id": "br_c", "kind": "circle", "cx": 0.0, "cy": 0.0, "r": round(bore_d / 2.0, 3)}],
            "constraints": [],
            "params": {"depth": cut_d, "direction": "-", "both": False},
        })
    for hi, c in enumerate(base_holes):
        hd = round(c["diameter"] * mm_per_pt, 3)
        hx = round((c["cx"] - top_v["cx"]) * mm_per_pt, 3)
        hy = round((top_v["cy"] - c["cy"]) * mm_per_pt, 3)
        holes_out.append({
            "id": f"hole_{hi + 1}",
            "label": f"Base Hole Ø{hd:g} mm",
            "x": hx,
            "y": hy,
            "diameter": hd,
            "depth": None,
            "count": 1,
            "position_source": "vector_pdf_chain",
        })

    features_meta: List[Dict[str, Any]] = [
        {
            "id": "outer_envelope",
            "feature_type": "outer_envelope",
            "source_view": "top",
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": L_mm, "width_mm": W_mm, "height_mm": H_mm},
        },
        {
            "id": "central_boss_step",
            "feature_type": "stepped_segment",
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"outer_diameter_mm": boss_od},
        },
    ]
    if bore_d >= 1.5:
        features_meta.append({
            "id": "central_bore",
            "feature_type": "blind_hole" if bore_depth is not None else "central_bore",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "top",
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": bore_d, "depth_mm": bore_depth if bore_depth is not None else H_mm},
        })
    for h_d in holes_out:
        features_meta.append({
            "id": h_d["id"],
            "feature_type": "through_hole",
            "position_mm": [h_d["x"], h_d["y"], 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "top",
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": h_d["diameter"], "depth_mm": base_h},
        })
    spec = ParametricModelSpec(
        part_type="plate_with_holes",
        part_name=f"Boss Base ({L_mm:g}×{W_mm:g}×{H_mm:g} mm)",
        units="mm",
        projection=projection,
        length=L_mm,
        width=W_mm,
        height=base_h,
        hole_pattern_type="none",
        hole_pattern_count=0,
        holes=holes_out,
        operations=ops,
    )
    return spec, features_meta


def _try_build_flange_with_bolt_circle(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """General Detector G: Z-axis stepped revolved pipe flange with concentric hub/raised-face & N-hole bolt circle."""
    top_v = views_by_type.get("top")
    front_v = views_by_type.get("front")
    if not top_v or not front_v:
        return None
    tw_mm = top_v["w"] * mm_per_pt
    th_mm = top_v["h"] * mm_per_pt
    fh_mm = front_v["h"] * mm_per_pt
    if abs(tw_mm - th_mm) / max(tw_mm, th_mm, 1.0) > 0.04:
        return None
    # Z-axis revolve: the front elevation width IS the top-view
    # diameter.  A much wider front view is an axial-horizontal
    # elevation (handled by the transposed view-role variant), not a
    # disc of that width.
    fw_mm = front_v["w"] * mm_per_pt
    if abs(fw_mm - tw_mm) / max(tw_mm, 1.0) > 0.04:
        return None
    circles = list(top_v.get("circles") or [])
    if len(circles) < 5:
        return None
    concentric = [
        c for c in circles
        if math.hypot(c["cx"] - top_v["cx"], c["cy"] - top_v["cy"]) * mm_per_pt <= max(0.8, tw_mm * 0.025)
    ]
    non_con = [c for c in circles if c not in concentric and c["diameter"] * mm_per_pt >= 2.0]
    if len(concentric) < 2 or len(non_con) < 3:
        return None
    # Verify outer circle matches Top view width
    con_diams = sorted([round(c["diameter"] * mm_per_pt, 3) for c in concentric], reverse=True)
    if abs(con_diams[0] - tw_mm) > max(0.6, tw_mm * 0.025):
        return None
    # Explicit dimension labels are authoritative over not-to-scale
    # geometry: snap diameters/envelope to a linear-dim label within 2%.
    _label_vals = [float(ld["value_mm"]) for ld in (parsed.get("linear_dims") or [])
                   if not ld.get("scale_outlier")]
    def _snap_label(v: float) -> float:
        cands = [lv for lv in _label_vals if abs(lv - v) <= max(0.6, v * 0.02)]
        return round(min(cands, key=lambda lv: abs(lv - v)), 3) if cands else v
    con_diams = sorted({_snap_label(d) for d in con_diams}, reverse=True)
    tw_mm = _snap_label(tw_mm)
    fh_mm = _snap_label(fh_mm)
    # Verify non-concentric circles form an equal-diameter circular bolt pattern on one PCD!
    bolt_r_list = [math.hypot(c["cx"] - top_v["cx"], c["cy"] - top_v["cy"]) * mm_per_pt for c in non_con]
    bolt_d_list = [c["diameter"] * mm_per_pt for c in non_con]
    pcd_med = float(sum(bolt_r_list) / len(bolt_r_list)) * 2.0
    bd_med = float(sum(bolt_d_list) / len(bolt_d_list))
    if any(abs(r * 2.0 - pcd_med) > max(0.6, pcd_med * 0.025) for r in bolt_r_list):
        return None
    if any(abs(d - bd_med) > max(0.4, bd_med * 0.03) for d in bolt_d_list):
        return None

    leaders = parsed.get("leader_callouts") or []
    diam_leaders = [lc for lc in leaders if lc["kind"] == "diameter"]
    # Snap bolt count/diameter & PCD to explicit leaders when present
    bolt_cnt = len(non_con)
    bolt_d = round(bd_med, 3)
    pcd_mm = round(pcd_med, 3)
    for lc in diam_leaders:
        if abs(float(lc["value_mm"]) - bd_med) <= 0.4 and int(lc.get("quantity", 1)) in (1, bolt_cnt):
            bolt_d = round(float(lc["value_mm"]), 3)
        elif int(lc.get("quantity", 1)) == 1 and abs(float(lc["value_mm"]) - pcd_med) <= 0.6:
            pcd_mm = round(float(lc["value_mm"]), 3)
    # Exact starting bolt hole angle (in XY plane, Y up!)
    angs_deg = sorted(
        (math.degrees(math.atan2(-(c["cy"] - top_v["cy"]), c["cx"] - top_v["cx"])) % 360.0)
        for c in non_con
    )
    phase_deg = round(angs_deg[0], 2)

    # All unique outer/inner diameters seen across concentric circles + single-qty leaders (catches hidden hub Ø70!)
    all_diams = sorted(
        set(con_diams)
        | {round(float(lc["value_mm"]), 3) for lc in diam_leaders if int(lc.get("quantity", 1)) == 1 and abs(float(lc["value_mm"]) - pcd_mm) > 0.6},
        reverse=True,
    )
    if len(all_diams) < 2:
        return None
    # Inner bore = smallest concentric circle diameter (or matching smallest leader)
    bore_d = min(con_diams)
    for lc in diam_leaders:
        if int(lc.get("quantity", 1)) == 1 and abs(float(lc["value_mm"]) - bore_d) <= 0.4:
            bore_d = round(float(lc["value_mm"]), 3)
            break

    # Reconstruct Z-axis stepped segments from front/section view thick horizontal shoulder lines!
    h_lvls, _ = _view_hv_levels(front_v, mm_per_pt)
    if len(h_lvls) < 2:
        return None
    x0_f, _, x1_f, y1_f = front_v["bbox"]
    f_cx_mm = 0.5 * (x1_f - x0_f) * mm_per_pt
    # Merge ultra-thin <=0.35 mm noise lines
    clean_z = [h_lvls[0]]
    for z in h_lvls[1:-1]:
        if (z - clean_z[-1]) >= 0.8 and (h_lvls[-1] - z) >= 0.8:
            clean_z.append(z)
    clean_z.append(h_lvls[-1])

    segs: List[Dict[str, float]] = []
    for za, zb in zip(clean_z, clean_z[1:]):
        zmid = 0.5 * (za + zb)
        y_mid_pt = y1_f - (zmid / mm_per_pt)
        span_r: List[float] = []
        for sx1, sy1, sx2, sy2 in (front_v.get("segs") or []):
            y_lo, y_hi = min(sy1, sy2), max(sy1, sy2)
            if y_hi - y_lo < 0.25:
                continue
            # Sample the segment across the whole Z band (tapered hub walls
            # are diagonal): outer radius = max |x-center| over the band.
            for _frac in (0.15, 0.5, 0.85):
                _z = za + _frac * (zb - za)
                _y = y1_f - (_z / mm_per_pt)
                if y_lo - 0.2 <= _y <= y_hi + 0.2:
                    _t = 0.0 if abs(sy2 - sy1) < 1e-6 else (_y - sy1) / (sy2 - sy1)
                    _t = max(0.0, min(1.0, _t))
                    _x = sx1 + _t * (sx2 - sx1)
                    rc = abs((_x - x0_f) * mm_per_pt - f_cx_mm)
                    if rc > bore_d * 0.5 + 0.5:
                        span_r.append(rc)
        if not span_r:
            continue
        r_out = round(max(span_r), 3)
        for dm in sorted(set(all_diams) | set(_label_vals)):
            if dm > bore_d + 0.5 and abs(dm / 2.0 - r_out) <= max(0.35, r_out * 0.05):
                r_out = round(dm / 2.0, 3)
                break
        # Snap band boundaries to explicit labels (total height, thickness)
        za_s = _snap_label(za) if za > 0.5 else za
        zb_s = _snap_label(zb) if abs(zb - fh_mm) <= max(0.6, fh_mm * 0.02) else zb
        segs.append({"x0": round(za_s, 3), "x1": round(zb_s, 3), "r_in": round(bore_d / 2.0, 3), "r_out": r_out})

    if not segs:
        return None
    max_od = round(max(s["r_out"] * 2.0 for s in segs), 3)

    # Check every non-bolt diameter leader matches a reconstructed stepped cylinder or bore!
    rec_diams = {round(s["r_out"] * 2.0, 2) for s in segs} | {round(bore_d, 2)}
    for lc in diam_leaders:
        val = float(lc["value_mm"])
        if abs(val - bolt_d) <= 0.4 and int(lc.get("quantity", 1)) in (1, bolt_cnt):
            continue
        if abs(val - pcd_mm) <= 0.6:
            continue
        if not any(abs(rd - val) <= 0.35 for rd in rec_diams):
            missing_info.append(f"Flange diameter leader '{lc['raw_text']}' ({val:g} mm) did not match any stepped face.")
            return None

    # Phase 11: weld bevel / taper at axial end. Explicit angle callout +
    # diagonal front-view geometry whose angle matches -> tapered end
    # segment (measured radii), bevel feature recorded. No angle callout
    # or no matching diagonal -> untouched (never invent a bevel).
    bevel_meta = None
    _angle_leaders = [lc for lc in leaders if lc.get("kind") == "angle"]
    if _angle_leaders:
        _ang = float(_angle_leaders[0].get("angle_deg") or 0)
        for sx1, sy1, sx2, sy2 in (front_v.get("segs") or []):
            _dx = abs(sx2 - sx1) * mm_per_pt
            _dy = abs(sy2 - sy1) * mm_per_pt
            if _dx < 1.5 or _dy < 1.0:
                continue
            _geo_ang = math.degrees(math.atan2(_dy, _dx))
            if abs(_geo_ang - _ang) > 4.0 and abs((90.0 - _geo_ang) - _ang) > 4.0:
                continue
            _r1 = abs((sx1 - x0_f) * mm_per_pt - f_cx_mm)
            _r2 = abs((sx2 - x0_f) * mm_per_pt - f_cx_mm)
            _z1 = (y1_f - sy1) * mm_per_pt
            _z2 = (y1_f - sy2) * mm_per_pt
            if min(_r1, _r2) < bore_d / 2.0 - 0.5:
                continue
            # Taper the segment overlapping the diagonal's axial range.
            _zlo, _zhi = min(_z1, _z2), max(_z1, _z2)
            for _s in segs:
                if _s["x0"] - 1.0 <= _zlo and _zhi <= _s["x1"] + 1.0 and _s["x1"] >= fh_mm - 1.0:
                    _r_at_top = _r1 if _z1 > _z2 else _r2
                    _r_at_bot = _r2 if _z1 > _z2 else _r1
                    if _r_at_top < _s["r_out"] - 0.5:
                        _s["r_out0"] = round(max(_r_at_bot, _s["r_out"]), 3)
                        _s["r_out1"] = round(_r_at_top, 3)
                        bevel_meta = {
                            "id": "weld_bevel", "feature_type": "bevel",
                            "position_mm": [0.0, 0.0, round(_zhi - fh_mm / 2.0, 3)],
                            "orientation": [0.0, 0.0, 1.0], "source_view": "front",
                            "explicit_or_inferred": "explicit",
                            "params": {"angle_deg": _ang,
                                       "axial_length_mm": round(_dy, 3),
                                       "radial_depth_mm": round(_dx, 3)},
                        }
                    break
            if bevel_meta:
                break

    features_meta: List[Dict[str, Any]] = [
        {
            "id": "outer_envelope",
            "feature_type": "outer_envelope",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": max_od, "width_mm": max_od, "height_mm": round(fh_mm, 3)},
        }
    ]
    if bevel_meta:
        features_meta.append(bevel_meta)
    for si, s in enumerate(segs):
        features_meta.append({
            "id": f"step_{si + 1}",
            "feature_type": "stepped_segment",
            "position_mm": [0.0, 0.0, round(0.5 * (s["x0"] + s["x1"]) - fh_mm / 2.0, 3)],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"outer_diameter_mm": round(s["r_out"] * 2.0, 3), "inner_diameter_mm": round(s["r_in"] * 2.0, 3)},
        })
    features_meta.append({
        "id": "central_bore",
        "feature_type": "central_bore",
        "position_mm": [0.0, 0.0, 0.0],
        "orientation": [0.0, 0.0, 1.0],
        "source_view": "top",
        "explicit_or_inferred": "explicit",
        "params": {"diameter_mm": round(bore_d, 3)},
    })
    features_meta.append({
        "id": "bolt_circle_pcd",
        "feature_type": "bolt_circle",
        "position_mm": [0.0, 0.0, 0.0],
        "orientation": [0.0, 0.0, 1.0],
        "source_view": "top",
        "explicit_or_inferred": "explicit",
        "params": {"diameter_mm": pcd_mm, "pcd_mm": pcd_mm, "count": bolt_cnt, "hole_diameter_mm": bolt_d},
    })
    for hi, c in enumerate(non_con):
        hx = round((c["cx"] - top_v["cx"]) * mm_per_pt, 3)
        hy = round((top_v["cy"] - c["cy"]) * mm_per_pt, 3)
        features_meta.append({
            "id": f"bolt_hole_{hi + 1}",
            "feature_type": "through_hole",
            "position_mm": [hx, hy, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "top",
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": bolt_d},
        })

    spec = ParametricModelSpec(
        part_type="multiview_feature_graph",
        part_name=f"Pipe Flange (Ø{max_od:g}×{fh_mm:g} mm, {bolt_cnt}×Ø{bolt_d:g} on Ø{pcd_mm:g})",
        units="mm",
        projection=projection,
        length=max_od,
        width=max_od,
        height=round(fh_mm, 3),
        outer_diameter=max_od,
        inner_diameter=round(bore_d, 3),
        hole_pattern_type="none",
        hole_pattern_count=0,
        feature_graph={
            "source": "vector_pdf_flange",
            "revolve_axis": "Z",
            "revolve_segments": segs,
            "bolt_patterns": [{"count": bolt_cnt, "pcd_mm": pcd_mm, "hole_diameter_mm": bolt_d, "phase_deg": phase_deg}],
        },
    )
    return spec, features_meta


def _try_build_flanged_hub(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Flanged hub: bolt-circle face view + stepped axial elevation.

    Face view (side, axis X; or top, axis Z) carries >=3 equal bolt
    holes on one PCD plus concentric step circles.  The elevation's
    radius-vs-axial profile is sampled from its segments and clustered
    into stepped bands; band diameters/boundaries snap to dimension
    labels within printed-rounding tolerance.  A lobed (non-round)
    flange face is extruded from its extracted profile instead of a
    revolve disc.  Central bore / hex bore / keyway are modeled only
    with callout or notch-segment evidence; unassigned concentric
    circles block specifically.
    """
    import re as _re_hub
    face_v = elev_v = None
    axis = None
    side_v, front_v, top_v = (views_by_type.get("side"),
                              views_by_type.get("front"),
                              views_by_type.get("top"))
    if side_v is not None and front_v is not None:
        face_v, elev_v, axis = side_v, front_v, "X"
    elif top_v is not None and front_v is not None:
        face_v, elev_v, axis = top_v, front_v, "Z"
    if face_v is None:
        return None
    face_w = face_v["w"] * mm_per_pt
    face_h = face_v["h"] * mm_per_pt
    elev_w = elev_v["w"] * mm_per_pt
    elev_h = elev_v["h"] * mm_per_pt
    # Elevation radial extent must match the face extent across the
    # axis; axial extent is the other elevation dimension.
    if axis == "X":
        if abs(elev_h - face_h) > max(1.0, face_h * 0.04) or elev_w >= elev_h:
            return None
        axial_raw, radial_extent = elev_w, face_h
    else:
        if abs(elev_w - face_w) > max(1.0, face_w * 0.04) or elev_h >= elev_w:
            return None
        axial_raw, radial_extent = elev_h, face_w
    if axial_raw < 3.0 or radial_extent < 10.0:
        return None
    circles = _view_circles_mm(face_v, mm_per_pt)
    if len(circles) < 5:
        return None
    # Face centre from the concentric group (bolt pattern centre).
    conc = [c for c in circles
            if math.hypot(c["cx"] - face_w / 2.0, c["cy"] - face_h / 2.0)
            <= max(1.0, radial_extent * 0.03)]
    if not conc:
        return None
    fcx = sum(c["cx"] for c in conc) / len(conc)
    fcy = sum(c["cy"] for c in conc) / len(conc)
    conc_dias = sorted({round(c["diameter"], 3) for c in conc}, reverse=True)
    bolts = [c for c in circles if c not in conc and c["diameter"] >= 1.5]
    if len(bolts) < 3:
        return None
    bolt_dias = [c["diameter"] for c in bolts]
    bolt_radii = [math.hypot(c["cx"] - fcx, c["cy"] - fcy) for c in bolts]
    if max(bolt_dias) - min(bolt_dias) > 0.4:
        return None
    if max(bolt_radii) - min(bolt_radii) > max(0.6, radial_extent * 0.02):
        return None
    bolt_cnt = len(bolts)
    bolt_d = round(sum(bolt_dias) / bolt_cnt, 3)
    pcd = round(2.0 * sum(bolt_radii) / bolt_cnt, 3)
    angs = sorted(math.degrees(math.atan2(c["cy"] - fcy, c["cx"] - fcx)) % 360.0
                  for c in bolts)
    gaps = [b - a for a, b in zip(angs, angs[1:])] + [angs[0] + 360.0 - angs[-1]]
    if max(gaps) - min(gaps) > 6.0:
        return None
    spacing_deg = round(360.0 / bolt_cnt, 3)

    leaders = parsed.get("leader_callouts") or []
    bound = parsed.get("_bound_callouts") or []
    linear = parsed.get("linear_dims") or []
    label_vals = [float(d["value_mm"]) for d in linear
                  if not d.get("scale_outlier")]
    label_vals += [float(lc["value_mm"]) for lc in leaders
                   if isinstance(lc.get("value_mm"), (int, float))]
    label_vals += [float(b["value_mm"]) for b in bound
                   if isinstance(b.get("value_mm"), (int, float))]

    def snap(v: float, tol: float = 0.2) -> float:
        cands = [lv for lv in label_vals if abs(lv - v) <= tol]
        return round(min(cands, key=lambda lv: abs(lv - v)), 3) if cands else round(v, 3)

    for lc in leaders:
        if lc["kind"] == "diameter" and abs(float(lc["value_mm"]) - bolt_d) <= 0.4 \
                and int(lc.get("quantity", 1) or 1) in (1, bolt_cnt):
            bolt_d = round(float(lc["value_mm"]), 3)
    for b in bound:
        if isinstance(b.get("value_mm"), (int, float)) \
                and abs(float(b["value_mm"]) - pcd) <= 0.25:
            pcd = round(float(b["value_mm"]), 3)
            break

    # Elevation radius profile r(a) sampled from segments.
    esegs = []
    for x1, y1, x2, y2 in _view_segs_mm(elev_v, mm_per_pt):
        if axis == "X":
            esegs.append((x1, y1 - elev_h / 2.0, x2, y2 - elev_h / 2.0))
        else:
            esegs.append((y1, x1 - elev_w / 2.0, y2, x2 - elev_w / 2.0))
    samples: List[Tuple[float, float]] = []
    a = 0.0
    while a <= axial_raw + 1e-6:
        rmax = 0.0
        for a1, r1, a2, r2 in esegs:
            if max(abs(r1), abs(r2)) < 0.3:
                continue  # centreline
            if min(a1, a2) - 0.03 <= a <= max(a1, a2) + 0.03:
                if abs(a2 - a1) < 1e-6:
                    r = abs(r1)
                else:
                    f = max(0.0, min(1.0, (a - a1) / (a2 - a1)))
                    r = abs(r1 + f * (r2 - r1))
                rmax = max(rmax, r)
        samples.append((round(a, 3), rmax))
        a += 0.1
    solid = [(a, r) for a, r in samples if r > 1.0]
    if len(solid) < 10:
        return None
    a0, a1 = solid[0][0], solid[-1][0]
    span = a1 - a0
    axial = snap(span, tol=0.35)
    if axial < 3.0:
        return None
    scale_a = axial / span if span > 0 else 1.0
    # Plateau radius levels from the sample histogram; samples near a
    # level belong to that cylindrical band, samples between levels
    # form a taper/chamfer band.  (A gradual taper must not merge
    # into the following hub band.)
    from collections import Counter as _Counter
    _bins = _Counter(round(r * 5) / 5.0 for _a, r in solid)
    levels = sorted(r for r, n in _bins.items() if n >= 4)
    merged_levels: List[float] = []
    for r in levels:
        if merged_levels and r - merged_levels[-1] <= 0.35:
            merged_levels[-1] = round(0.5 * (merged_levels[-1] + r), 3)
        else:
            merged_levels.append(r)
    levels = merged_levels
    if len(levels) < 2:
        return None
    def _level_of(r: float) -> Optional[float]:
        best = min(levels, key=lambda lv: abs(lv - r))
        return best if abs(best - r) <= 0.3 else None
    runs: List[Dict[str, Any]] = []
    for sa, r in solid:
        a_pos = round((sa - a0) * scale_a, 3)
        lv = _level_of(r)
        if runs and runs[-1]["level"] == lv:
            runs[-1]["x1"] = a_pos
            runs[-1]["rs"].append(r)
        else:
            runs.append({"level": lv, "x0": a_pos, "x1": a_pos, "rs": [r]})
    # Drop sliver runs (<0.25 mm) into the previous band.
    clean_runs: List[Dict[str, Any]] = []
    for run in runs:
        if clean_runs and run["x1"] - run["x0"] < 0.25:
            clean_runs[-1]["x1"] = run["x1"]
            clean_runs[-1]["rs"].extend(run["rs"])
        elif clean_runs and clean_runs[-1]["level"] == run["level"]:
            clean_runs[-1]["x1"] = run["x1"]
            clean_runs[-1]["rs"].extend(run["rs"])
        else:
            clean_runs.append(run)
    axial_labels = [float(d["value_mm"]) for d in linear
                    if d.get("axis") == ("H" if axis == "X" else "V")]
    cand_bounds = axial_labels + [axial - v for v in axial_labels]
    bands: List[Dict[str, Any]] = []
    for i, run in enumerate(clean_runs):
        x0b = 0.0 if i == 0 else round(0.5 * (clean_runs[i - 1]["x1"] + run["x0"]), 3)
        x1b = round(axial, 3) if i == len(clean_runs) - 1 else round(
            0.5 * (run["x1"] + clean_runs[i + 1]["x0"]), 3)
        for attr in ("x0b", "x1b"):
            v = x0b if attr == "x0b" else x1b
            if 0.3 < v < axial - 0.3:
                cands = [c for c in cand_bounds if abs(c - v) <= 0.2]
                if cands:
                    v = round(min(cands, key=lambda c: abs(c - v)), 3)
                    if attr == "x0b":
                        x0b = v
                    else:
                        x1b = v
        if x1b - x0b < 0.25:
            continue
        if run["level"] is not None:
            r_med = sorted(run["rs"])[len(run["rs"]) // 2]
            band = {"x0": x0b, "x1": x1b,
                    "r_out": round(snap(2.0 * r_med) / 2.0, 3)}
        else:
            band = {"x0": x0b, "x1": x1b,
                    "r_out": round(max(run["rs"][0], run["rs"][-1]), 3),
                    "r_out0": round(run["rs"][0], 3),
                    "r_out1": round(run["rs"][-1], 3)}
        bands.append(band)
    # Adjacent bands must share boundaries exactly.
    for i in range(len(bands) - 1):
        mid = round(0.5 * (bands[i]["x1"] + bands[i + 1]["x0"]), 3)
        bands[i]["x1"] = mid
        bands[i + 1]["x0"] = mid
    if len(bands) < 2:
        return None
    # Merge adjacent equal-radius bands.
    merged: List[Dict[str, Any]] = []
    for band in bands:
        if merged and abs(band["r_out"] - merged[-1]["r_out"]) <= 0.05 \
                and "r_out0" not in band and "r_out0" not in merged[-1]:
            merged[-1]["x1"] = band["x1"]
        else:
            merged.append(dict(band))
    bands = merged
    max_r = max(b["r_out"] for b in bands)
    if max_r < pcd / 2.0 + bolt_d * 0.25:
        return None
    flange_band = max(bands, key=lambda b: b["r_out"])
    # Lobed flange: face extent exceeds the elevation flange diameter.
    face_extent = max(face_w, face_h)
    profile = None
    if 2.0 * flange_band["r_out"] < face_extent - 1.0:
        profile = _extract_view_profile(face_v, mm_per_pt)
        if profile is None:
            return None
    # Central bore / hex evidence from bound callouts + leaders.
    hex_flats = None
    bore_d = None
    for b in bound:
        txt = str(b.get("text") or "").upper()
        val = b.get("value_mm")
        if not isinstance(val, (int, float)):
            continue
        if "HEX" in txt and float(val) < 2.0 * min(b["r_out"] for b in bands):
            hex_flats = round(float(val), 3)
        elif b.get("kind") in ("hole_callout", "limit_dimension") \
                and float(val) < min(2.0 * bb["r_out"] for bb in bands) * 0.75:
            if bore_d is None or float(val) < bore_d:
                bore_d = round(float(val), 3)
    if hex_flats is None:
        for rec in parsed.get("remaining_callouts") or []:
            txt = str(rec.get("text") if isinstance(rec, dict) else rec)
            m = _re_hub.search(r"(\d+(?:\.\d+)?)\s*HEX\s+THRU", txt.upper())
            if m:
                v = float(m.group(1))
                hex_flats = round(v * 25.4 if parsed.get("unit_used") == "in" else v, 3)
    if bore_d is None:
        thru = [float(lc["value_mm"]) for lc in leaders
                if lc["kind"] == "diameter" and lc.get("thru")
                and abs(float(lc["value_mm"]) - bolt_d) > 0.4]
        if thru:
            bore_d = round(min(thru), 3)
    if bore_d is None and conc_dias and conc_dias[-1] < 0.6 * min(
            2.0 * b["r_out"] for b in bands):
        bore_d = conc_dias[-1]
    if bore_d is None and hex_flats is None:
        return None
    if bore_d is None:
        bore_d = hex_flats
    # Inner radius per band: pilot bore on the flange side, hex
    # inscribed circle on the boss side when a hex bore is evidenced.
    for band in bands:
        if hex_flats is not None and band["x1"] <= flange_band["x0"] + 0.01:
            band["r_in"] = round(hex_flats / 2.0, 3)
        else:
            band["r_in"] = round(bore_d / 2.0, 3)
    # Unassigned concentric circles block (chamfer-edge offsets pass).
    band_dias = [2.0 * b["r_out"] for b in bands]
    for dm in conc_dias:
        if any(abs(dm - bd) <= 0.15 for bd in band_dias + [bore_d, hex_flats or -1]):
            continue
        if any(0.15 < abs(dm - bd) <= 0.65 for bd in band_dias + [bore_d]):
            continue  # chamfer/edge-break depiction
        missing_info.append(
            f"Concentric circle Ø{dm:g} mm in the hub face view is not "
            "assigned to a modeled step/bore diameter — confirm "
            "unmodeled feature geometry.")
    # Keyway notch segment in the face view.
    keyway = None
    for x1, y1, x2, y2 in _view_segs_mm(face_v, mm_per_pt):
        mx, my = 0.5 * (x1 + x2) - fcx, 0.5 * (y1 + y2) - fcy
        seg_len = math.hypot(x2 - x1, y2 - y1)
        dist = math.hypot(mx, my)
        if not (1.2 <= seg_len <= bore_d * 0.6
                and bore_d / 2.0 + 0.3 <= dist <= bore_d / 2.0 + 3.5):
            continue
        # Tangent segment (perpendicular to radial direction).
        if dist > 0 and abs((x2 - x1) * mx + (y2 - y1) * my) / (seg_len * dist) > 0.35:
            continue
        keyway = {"angle_deg": round(math.degrees(math.atan2(my, mx)), 3),
                  "top_mm": round(snap(dist, tol=0.25), 3),
                  "width_mm": round(snap(seg_len, tol=0.25), 3)}
        break

    def plane_at(a_pos: float) -> Dict[str, Any]:
        c = round(a_pos - axial / 2.0, 3)
        if axis == "X":
            return {"kind": "face", "plane": "YZ", "offset": 0.0,
                    "origin": [c, 0, 0], "normal": [1, 0, 0], "x_dir": [0, 1, 0]}
        return {"kind": "face", "plane": "XY", "offset": 0.0,
                "origin": [0, 0, c], "normal": [0, 0, 1], "x_dir": [1, 0, 0]}

    ops: List[Dict[str, Any]] = []
    features_meta: List[Dict[str, Any]] = []
    if axis == "X":
        env = {"length_mm": axial, "width_mm": round(face_w, 3),
               "height_mm": round(face_h, 3)}
        orient = [1.0, 0.0, 0.0]
    else:
        env = {"length_mm": round(face_w, 3), "width_mm": round(face_h, 3),
               "height_mm": axial}
        orient = [0.0, 0.0, 1.0]
    features_meta.append({
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
        "source_view": "front", "explicit_or_inferred": "explicit",
        "params": env})
    segs_out = []
    for i, band in enumerate(bands):
        seg = dict(band)
        if profile is not None and band is flange_band:
            # Hub cylinder continues through the lobed flange profile.
            seg["r_out"] = round(min(
                b["r_out"] for b in bands if b is not flange_band), 3)
        segs_out.append(seg)
        features_meta.append({
            "id": f"step_{i + 1}",
            "feature_type": ("taper_segment" if "r_out0" in band
                             else "stepped_segment"),
            "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
            "source_view": "front", "explicit_or_inferred": "explicit",
            "params": {"outer_diameter_mm": round(2.0 * min(
                           band.get("r_out0", band["r_out"]),
                           band.get("r_out1", band["r_out"])), 3),
                       "inner_diameter_mm": round(2.0 * band["r_in"], 3),
                       "length_mm": round(band["x1"] - band["x0"], 3),
                       "axial_start_mm": band["x0"],
                       "axial_end_mm": band["x1"]}})
    if profile is not None:
        ox, oy = profile["origin"]
        pts = [(round(x + ox - fcx, 3), round(y + oy - fcy, 3))
               for x, y in profile["polygon"]]
        entities = [{"id": f"flange_profile_e{i}", "kind": "line",
                     "x1": pts[i][0], "y1": pts[i][1],
                     "x2": pts[(i + 1) % len(pts)][0],
                     "y2": pts[(i + 1) % len(pts)][1]}
                    for i in range(len(pts))]
        ops.append({
            "id": "flange_profile", "name": "Lobed flange profile",
            "op_type": "extrude_boss",
            "sketch_plane": plane_at(flange_band["x0"]),
            "entities": entities, "constraints": [],
            "params": {"depth": round(flange_band["x1"] - flange_band["x0"], 3),
                       "direction": "+", "both": False}})
        features_meta.append({
            "id": "flange_profile", "feature_type": "flange_profile",
            "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
            "source_view": "side" if axis == "X" else "top",
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": round(profile["length"], 3),
                       "width_mm": round(profile["width"], 3),
                       "thickness_mm": round(
                           flange_band["x1"] - flange_band["x0"], 3)}})
        # Lobe pads around bolt holes (quantity diameter callout).
        for b in bound:
            if b.get("kind") == "quantity_dimension" \
                    and isinstance(b.get("value_mm"), (int, float)) \
                    and int(b.get("quantity") or 0) == bolt_cnt:
                for i in range(bolt_cnt):
                    features_meta.append({
                        "id": f"lobe_pad_{i + 1}", "feature_type": "lobe_pad",
                        "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
                        "source_view": "side" if axis == "X" else "top",
                        "explicit_or_inferred": "explicit",
                        "params": {"diameter_mm": round(float(b["value_mm"]), 3)}})
                break
    features_meta.append({
        "id": "central_bore", "feature_type": "central_bore",
        "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
        "source_view": "side" if axis == "X" else "top",
        "explicit_or_inferred": "explicit",
        "params": {"diameter_mm": bore_d, "depth_mm": axial}})
    if hex_flats is not None:
        # Flats orientation: dimension axis in the face view.
        flats_vertical = any(
            abs(float(d["value_mm"]) - hex_flats) <= 0.2
            and d.get("axis") == "V" for d in linear)
        base_ang = 0.0 if flats_vertical else 30.0
        hex_r = hex_flats / math.sqrt(3.0)
        pts = [(round(hex_r * math.cos(math.radians(base_ang + 60 * k)), 3),
                round(hex_r * math.sin(math.radians(base_ang + 60 * k)), 3))
               for k in range(6)]
        hex_end = flange_band["x0"] if profile is not None else axial
        ops.append({
            "id": "hex_bore", "name": f"Hex bore {hex_flats:g} mm across flats",
            "op_type": "extrude_cut", "sketch_plane": plane_at(-1.0),
            "entities": [{"id": f"hex_bore_e{i}", "kind": "line",
                          "x1": pts[i][0], "y1": pts[i][1],
                          "x2": pts[(i + 1) % 6][0], "y2": pts[(i + 1) % 6][1]}
                         for i in range(6)],
            "constraints": [],
            "params": {"depth": round(hex_end + 1.0, 3),
                       "direction": "+", "both": False}})
        features_meta.append({
            "id": "hex_bore", "feature_type": "hex_bore",
            "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
            "source_view": "side" if axis == "X" else "top",
            "explicit_or_inferred": "explicit",
            "params": {"hex_across_flats_mm": hex_flats,
                       "width_mm": hex_flats,
                       "depth_mm": round(hex_end, 3)}})
    if keyway is not None:
        ang = math.radians(keyway["angle_deg"])
        top = keyway["top_mm"]
        ops.append({
            "id": "keyway", "name": f"Keyway {keyway['width_mm']:g} mm wide",
            "op_type": "extrude_cut", "sketch_plane": plane_at(-1.0),
            "entities": [{"id": "keyway_e", "kind": "rect",
                          "cx": round(top / 2.0 * math.cos(ang), 3),
                          "cy": round(top / 2.0 * math.sin(ang), 3),
                          "w": top, "h": keyway["width_mm"],
                          "angle_deg": keyway["angle_deg"]}],
            "constraints": [],
            "params": {"depth": round(axial + 2.0, 3),
                       "direction": "+", "both": False}})
        features_meta.append({
            "id": "keyway", "feature_type": "keyway",
            "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
            "source_view": "side" if axis == "X" else "top",
            "explicit_or_inferred": "explicit",
            "params": {"width_mm": keyway["width_mm"],
                       "depth_mm": top,
                       "height_mm": round(top - bore_d / 2.0, 3)}})
    for lc in leaders:
        if lc["kind"] in ("chamfer", "fillet_radius"):
            features_meta.append({
                "id": f"{lc['kind']}_{len(features_meta)}",
                "feature_type": "chamfer" if lc["kind"] == "chamfer" else "fillet",
                "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
                "source_view": lc.get("view_type") or "front",
                "explicit_or_inferred": "explicit",
                "params": ({"size_mm": round(float(lc["value_mm"]), 3)}
                           if lc["kind"] == "chamfer" else
                           {"radius_mm": round(float(lc["value_mm"]), 3)})})
    flange_c = 0.5 * (flange_band["x0"] + flange_band["x1"]) - axial / 2.0
    features_meta.append({
        "id": "bolt_circle_pcd", "feature_type": "bolt_circle",
        "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
        "source_view": "side" if axis == "X" else "top",
        "explicit_or_inferred": "explicit",
        "params": {"diameter_mm": pcd, "pcd_mm": pcd, "count": bolt_cnt,
                   "hole_diameter_mm": bolt_d, "angle_deg": spacing_deg}})
    for i, c in enumerate(bolts):
        hx, hy = round(c["cx"] - fcx, 3), round(c["cy"] - fcy, 3)
        pos = [round(flange_c, 3), hx, hy] if axis == "X" else [hx, hy, round(flange_c, 3)]
        features_meta.append({
            "id": f"bolt_hole_{i + 1}", "feature_type": "through_hole",
            "position_mm": pos, "orientation": orient,
            "source_view": "side" if axis == "X" else "top",
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": bolt_d,
                       "depth_mm": round(flange_band["x1"] - flange_band["x0"], 3)}})
    if profile is not None:
        # Bolt holes must cut the profile flange boss, which is added
        # by an operation after the revolve bolt-pattern pass.
        for i, c in enumerate(bolts):
            ops.append({
                "id": f"bolt_hole_{i + 1}",
                "name": f"Bolt hole Ø{bolt_d:g} mm",
                "op_type": "extrude_cut",
                "sketch_plane": plane_at(flange_band["x0"] - 1.0),
                "entities": [{"id": f"bolt_hole_{i + 1}_c", "kind": "circle",
                              "cx": round(c["cx"] - fcx, 3),
                              "cy": round(c["cy"] - fcy, 3),
                              "r": round(bolt_d / 2.0, 3)}],
                "constraints": [],
                "params": {"depth": round(
                    flange_band["x1"] - flange_band["x0"] + 2.0, 3),
                    "direction": "+", "both": False}})
    phase = round(angs[0], 3)
    spec = ParametricModelSpec(
        part_type="multiview_feature_graph",
        part_name=(f"Flanged Hub (Ø{2.0 * max_r:g}×{axial:g} mm, "
                   f"{bolt_cnt}×Ø{bolt_d:g} on Ø{pcd:g})"),
        units="mm", projection=projection,
        length=env["length_mm"], width=env["width_mm"], height=env["height_mm"],
        outer_diameter=round(max(2.0 * max_r, face_extent if profile else 0), 3),
        inner_diameter=bore_d,
        hole_pattern_type="none", hole_pattern_count=0,
        operations=ops,
        feature_graph={
            "source": "vector_pdf_flanged_hub",
            "revolve_axis": axis,
            "revolve_segments": segs_out,
            **({} if profile is not None else
               {"bolt_patterns": [{"count": bolt_cnt, "pcd_mm": pcd,
                                   "hole_diameter_mm": bolt_d,
                                   "phase_deg": phase}]}),
            **({"hex_bore": {"across_flats_mm": hex_flats}} if hex_flats else {}),
            **({"keyway": keyway} if keyway else {}),
        },
    )
    return spec, features_meta


def _polygonal_face_evidence(
    view: Dict[str, Any], mm_per_pt: float, face_extent: float,
) -> bool:
    """True when the end-view face is a polygon (hex/octagon plate or
    hex prism), not a circular/square turned face.

    Evidence: extracted outer profile with few vertices, at least
    four long diagonal edges, filling most of the face extent.
    Rounded-corner square flanges (many small arc-chain vertices)
    and plain rectangles do not qualify; a tessellated circle
    extracts as no profile or a many-vertex chain.
    """
    profile = _extract_view_profile(view, mm_per_pt)
    if profile is None:
        return False
    poly = profile["polygon"]
    if not (5 <= len(poly) <= 16):
        return False
    if min(profile["length"], profile["width"]) < 0.55 * face_extent:
        return False
    if profile["area"] < 0.6 * profile["length"] * profile["width"]:
        return False
    diag_min = max(0.6, 0.015 * face_extent)
    diag = sum(
        1 for i in range(len(poly))
        if min(abs(poly[(i + 1) % len(poly)][0] - poly[i][0]),
               abs(poly[(i + 1) % len(poly)][1] - poly[i][1])) >= diag_min)
    return diag >= 4


def _contradicting_axial_view(
    views_by_type: Dict[str, Dict[str, Any]],
    face_v: Dict[str, Any], elev_v: Dict[str, Any],
    face_extent: float, axial_len: float, mm_per_pt: float,
) -> bool:
    """True when another view is a much longer axial elevation of the
    same face diameter: the chosen elevation is then a truncated /
    end-view pairing, and building the short revolve would silently
    drop the long body the other elevation dimensions."""
    for other in views_by_type.values():
        if other is face_v or other is elev_v:
            continue
        ow, oh = other["w"] * mm_per_pt, other["h"] * mm_per_pt
        for radial, axial in ((ow, oh), (oh, ow)):
            if abs(radial - face_extent) <= max(1.2, face_extent * 0.04) \
                    and axial > 1.5 * axial_len and axial > axial_len + 5.0:
                return True
    return False


def _hexagon_flats_in_view(view: Dict[str, Any], mm_per_pt: float,
                           centre: Tuple[float, float],
                           face_extent: float) -> Optional[float]:
    """Across-flats of a centred hexagon drawn in an end view."""
    found = _hexagon_in_view(view, mm_per_pt, centre, face_extent)
    return found[0] if found else None


def _hexagon_in_view(view: Dict[str, Any], mm_per_pt: float,
                     centre: Tuple[float, float],
                     face_extent: float) -> Optional[Tuple[float, float]]:
    """(across_flats_mm, flat_normal_angle_deg) of a centred hexagon.

    Six long edges at a common apothem around the view centre: a
    hex bore/socket (or hex outer profile when the apothem
    approaches the face extent).  The angle is one flat-normal
    direction in view coordinates (y up), modulo 60 degrees.
    Returns None otherwise.
    """
    cx, cy = centre
    edges = []
    for x1, y1, x2, y2 in _view_segs_mm(view, mm_per_pt):
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 0.10 * face_extent:
            continue
        if abs(x2 - x1) < 0.25 or abs(y2 - y1) < 0.25:
            # Two flats of a pointy-top hex are horizontal/vertical
            # only in one orientation; keep H/V edges too, the
            # apothem/angle tests below decide.
            pass
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        apothem = math.hypot(mx - cx, my - cy)
        if not (0.08 * face_extent < apothem < 0.52 * face_extent):
            continue
        # Edge must be tangent: radius to midpoint ⟂ edge.
        dot = abs((mx - cx) * (x2 - x1) + (my - cy) * (y2 - y1)) \
            / max(apothem * length, 1e-9)
        if dot > 0.08:
            continue
        edges.append((apothem, length,
                      math.degrees(math.atan2(my - cy, mx - cx)) % 360.0))
    if len(edges) < 6:
        return None
    # Densest apothem cluster with six distinct directions.
    best = None
    for apo, _ln, _ang in edges:
        grp = [e for e in edges if abs(e[0] - apo) <= 0.35]
        angs = sorted(e[2] for e in grp)
        distinct = []
        for a in angs:
            if not distinct or a - distinct[-1] > 20.0:
                distinct.append(a)
        if len(distinct) >= 6 and (best is None or len(grp) > len(best)):
            best = grp
    if best is None:
        return None
    flats = round(2.0 * sum(e[0] for e in best) / len(best), 3)
    # Flat-normal direction modulo 60 deg (circular mean of the
    # six normal directions folded into one 60-degree sector).
    sx = sum(math.cos(math.radians(6.0 * e[2])) for e in best)
    sy = sum(math.sin(math.radians(6.0 * e[2])) for e in best)
    base_ang = (math.degrees(math.atan2(sy, sx)) / 6.0) % 60.0
    return flats, round(base_ang, 3)


def _try_build_split_collar_ring(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Turned ring/collar from a circular front face + axial side view.

    Evidence: square front view whose extent matches an
    outside-diameter leader, an ID/bore leader inside it, and a
    side companion sharing the front height whose width matches a
    linear axial dimension.  The ring (OD/ID/axial width) is then
    determined even when the face circles are tessellated into
    thousands of tiny segments and no circle entities survive.
    Pin/clamp-screw specs are recorded with their determined
    diameter/depth, but count/position/axis and thread depth stay
    precise questions when the sheet does not dimension them --
    never guessed.
    """
    front = views_by_type.get("front")
    side = views_by_type.get("side")
    if not front or not side:
        return None
    fw, fh = front["w"] * mm_per_pt, front["h"] * mm_per_pt
    sw, sh = side["w"] * mm_per_pt, side["h"] * mm_per_pt
    if min(fw, fh, sw, sh) < 8.0:
        return None
    if abs(fw - fh) > max(1.5, fw * 0.08):
        return None
    if abs(sh - fh) > max(1.5, fh * 0.08) or sw >= fw:
        return None
    leaders = [lc for lc in (parsed.get("leader_callouts") or [])
               if lc.get("kind") == "diameter"
               and isinstance(lc.get("value_mm"), (int, float))]
    od = bore = None
    for lc in leaders:
        desc = str(lc.get("descriptor") or "").lower()
        v = float(lc["value_mm"])
        if any(k in desc for k in ("outside", "outer", "od")):
            od = v
        elif any(k in desc for k in ("id", "bore", "inner")):
            bore = v
    if od is None or bore is None:
        return None
    if abs(od - 0.5 * (fw + fh)) > max(0.35, od * 0.01):
        return None
    if not (0 < bore < od - 5.0):
        return None
    axial = None
    for d in parsed.get("linear_dims") or []:
        if d.get("view_type") == "side" and d.get("axis") == "H" \
                and isinstance(d.get("value_mm"), (int, float)) \
                and abs(float(d["value_mm"]) - sw) <= 0.35:
            axial = float(d["value_mm"])
            break
    if axial is None or axial <= 0:
        return None
    pin_specs = list(parsed.get("pin_specs") or [])
    screw_specs = list(parsed.get("screw_thread_specs") or [])
    notes: List[str] = []
    bound_texts: List[str] = []
    for pin in pin_specs:
        bound_texts.append(str(pin.get("text") or ""))
        if pin.get("depth_determined") and pin.get("length_mm"):
            notes.append(
                f"Pin/target hole Ø{float(pin['diameter_mm']):g} mm, "
                f"depth {float(pin['length_mm']):g} mm is determined "
                f"by '{pin.get('text')}', but pin-hole count, "
                "position and axis are not dimensioned — confirm "
                "before modeling the pin hole(s).")
        else:
            notes.append(
                f"Pin/target spec '{pin.get('text')}': diameter "
                f"Ø{float(pin.get('diameter_mm') or 0):g} mm; pin "
                "length/depth, count, position and axis are not "
                "determined — confirm before modeling.")
    for screw in screw_specs:
        bound_texts.append(str(screw.get("text") or ""))
        notes.append(
            f"Clamp screw '{screw.get('designation')}' "
            f"(major Ø{float(screw.get('major_mm') or 0):g} mm, "
            f"pitch {float(screw.get('pitch_mm') or 0):g} mm, "
            f"{'internal' if screw.get('internal') else 'external'}"
            " thread): thread depth/axial extent, screw count, "
            "position and axis are not dimensioned — confirm depth "
            "(or THRU), screw length and clamp geometry before "
            "VERIFIED.")
    if pin_specs or screw_specs:
        notes.append(
            "Split/clamp construction: split line/gap width and "
            "clamp-screw geometry beyond the callouts above are not "
            "dimensioned — ring envelope/bore only are modeled; "
            "confirm split geometry before VERIFIED.")
    feats: List[Dict[str, Any]] = [
        {"id": "outer_envelope", "feature_type": "outer_envelope",
         "source_view": "front",
         "explicit_or_inferred": "explicit",
         "params": {"length_mm": round(od, 3),
                    "width_mm": round(axial, 3),
                    "height_mm": round(od, 3),
                    "outer_diameter_mm": round(od, 3),
                    "axial_width_mm": round(axial, 3)}},
        {"id": "central_bore", "feature_type": "central_bore",
         "source_view": "front",
         "explicit_or_inferred": "explicit",
         "params": {"diameter_mm": round(bore, 3),
                    "depth_mm": round(axial, 3)}},
    ]
    for i, pin in enumerate(pin_specs):
        feats.append({
            "id": f"pin_spec_{i + 1}", "feature_type": "pin_hole_spec",
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": pin.get("diameter_mm"),
                       "depth_mm": pin.get("length_mm"),
                       "depth_determined": bool(
                           pin.get("depth_determined")),
                       "position_determined": False}})
    for i, screw in enumerate(screw_specs):
        feats.append({
            "id": f"clamp_screw_spec_{i + 1}",
            "feature_type": "clamp_screw_spec",
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"designation": screw.get("designation"),
                       "major_diameter_mm": screw.get("major_mm"),
                       "pitch_mm": screw.get("pitch_mm"),
                       "internal": bool(screw.get("internal")),
                       "depth_mm": screw.get("depth_mm"),
                       "position_determined": False}})
    spec = ParametricModelSpec(
        part_type="multiview_feature_graph",
        part_name=(f"Split Collar Ring (Ø{od:g} x {axial:g} mm, "
                   f"bore Ø{bore:g} mm)"),
        units="mm", projection=projection,
        length=round(od, 3), width=round(axial, 3),
        height=round(od, 3),
        outer_diameter=round(od, 3), inner_diameter=round(bore, 3),
        hole_pattern_type="none", hole_pattern_count=0,
        operations=[],
        feature_graph={
            "source": "vector_pdf_split_collar",
            "profile_plane": "XZ",
            "profile_view": "front",
            "revolve_axis": "Y",
            "revolve_segments": [{
                "x0": 0.0, "x1": round(axial, 3),
                "r_out": round(od / 2.0, 3),
                "r_in": round(bore / 2.0, 3)}],
            "pin_specs": pin_specs,
            "screw_thread_specs": screw_specs,
            "bound_question_texts": [b for b in bound_texts if b],
        },
    )
    missing_info.extend(dict.fromkeys(notes))
    return spec, feats


def _sanitize_step_evidence(node: Any, key: str = "") -> Any:
    """Evidence summary safe to store in feature_graph.

    Raw elevation-step evidence carries datum levels/intervals at
    0.0 and sub-0.1 mm drawn noise; the dimension-sanity scanner
    (correctly) flags non-positive/tiny dimension-like values in
    suggested_params, which would block otherwise-verified turned
    parts.  Store only the determined summary: drop dimension-like
    numerics <= 0.1 mm (datum/noise, not dimensions), keep strings,
    booleans and all real dimensions.  Builder decisions above use
    the raw evidence; this only shapes the stored record.
    """
    dim_like = any(f in key.lower() for f in (
        "_mm", "level", "protrusion", "interval", "diameter",
        "thickness", "depth", "length", "width", "height"))
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            sv = _sanitize_step_evidence(v, str(k))
            if sv is None or sv == [] or sv == {}:
                continue
            out[k] = sv
        return out
    if isinstance(node, (list, tuple)):
        return [sv for sv in (_sanitize_step_evidence(v, key)
                              for v in node)
                if sv is not None and sv != [] and sv != {}]
    if isinstance(node, bool) or node is None:
        return node
    if isinstance(node, (int, float)):
        if dim_like and float(node) <= 0.1:
            return None
        return node
    return node


def _cluster_points_mm(pts, eps: float = 1.6):
    """Connected-component clusters of 2D points (thread depiction)."""
    parent = list(range(len(pts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    grid: Dict[Tuple[int, int], List[int]] = {}
    for i, (x, y) in enumerate(pts):
        grid.setdefault((int(x // eps), int(y // eps)), []).append(i)
    for i, (x, y) in enumerate(pts):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get((int(x // eps) + dx,
                                   int(y // eps) + dy), []):
                    if j > i and math.hypot(pts[j][0] - x,
                                            pts[j][1] - y) <= eps:
                        a, b = find(i), find(j)
                        if a != b:
                            parent[a] = b
    groups: Dict[int, List[Tuple[float, float]]] = {}
    for i, p in enumerate(pts):
        groups.setdefault(find(i), []).append(p)
    return sorted(groups.values(), key=len, reverse=True)


def hub_keyway_top_radius(bore_d: float, width: float, depth: float,
                          convention: str) -> float:
    """Keyway floor radius from axis under a depth convention.

    ``chord``: depth measured from the bore surface at the slot
    edge (floor = sqrt(r^2-(w/2)^2)+depth; T = bore+depth only
    approximately).  ``centreline``: depth from the bore surface
    on the slot centreline (floor = r+depth, T = bore+depth
    exactly, T measured from the opposite bore surface).
    """
    r = bore_d / 2.0
    if convention == "chord":
        return math.sqrt(max(r * r - (width / 2.0) ** 2, 0.0)) + depth
    return r + depth


def _try_build_turned_adapter(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Axisymmetric stepped ring/flange/adapter (Phase 14).

    End view (top/side) with concentric circles (circular face, or a
    square flange face with a bolt pattern) + an axial elevation or
    section (front/side, axial horizontal or vertical) whose
    horizontal step lines give outer/inner radius per axial slice.
    Diameters snap to dimension labels / thread majors within
    printed-rounding tolerance; every concentric circle is assigned
    to a modeled bore/step, a thread depiction, a chamfer edge, or
    blocks with one precise question.  Undimensioned depths/radii are
    never invented: a bore with no inner elevation line is modeled
    through only from its end-view circle, and counterbore/thread
    extents without elevation evidence block specifically.
    """
    import re as _re_t
    # Face/elevation role pairs; axis follows the face role so the
    # labeled projections match (face side -> X, face top -> Z).
    pairs = []
    if views_by_type.get("top") is not None and views_by_type.get("front") is not None:
        pairs.append(("top", "front", "Z"))
    if views_by_type.get("side") is not None and views_by_type.get("front") is not None:
        pairs.append(("side", "front", "X"))
    if views_by_type.get("top") is not None and views_by_type.get("side") is not None:
        pairs.append(("top", "side", "Z"))
    if not pairs:
        return None
    leaders = parsed.get("leader_callouts") or []
    bound = parsed.get("_bound_callouts") or []
    linear = parsed.get("linear_dims") or []
    remaining_texts = tuple(
        str(r.get("text") if isinstance(r, dict) else r)
        for r in (parsed.get("remaining_callouts") or []))
    bound_texts = tuple(str(b.get("text") or "") for b in bound)
    threads = _thread_designations(leaders, remaining_texts + bound_texts)
    # Label diameter candidates (authoritative over drawn geometry).
    label_dias: List[float] = []
    for lc in leaders:
        if lc.get("kind") == "diameter" and isinstance(lc.get("value_mm"), (int, float)) \
                and int(lc.get("quantity", 1) or 1) == 1:
            label_dias.append(float(lc["value_mm"]))
    for b in bound:
        if b.get("kind") in ("diameter_dimension", "dual_unit_dimension",
                             "thread_callout") \
                and isinstance(b.get("value_mm"), (int, float)):
            label_dias.append(float(b["value_mm"]))
    for major, _tap, _name in threads:
        label_dias.append(major)

    def snap_dia(dia: float) -> float:
        tol = max(0.35, dia * 0.012)
        cands = [v for v in label_dias if abs(v - dia) <= tol]
        if cands:
            return round(min(cands, key=lambda v: abs(v - dia)), 3)
        return round(dia, 3)

    for face_type, elev_type, axis in pairs:
        face_v, elev_v = views_by_type[face_type], views_by_type[elev_type]
        face_w, face_h = face_v["w"] * mm_per_pt, face_v["h"] * mm_per_pt
        if min(face_w, face_h) < 8.0 or abs(face_w - face_h) > max(1.5, face_w * 0.08):
            continue  # end view of a turned part is square-ish
        face_extent = 0.5 * (face_w + face_h)
        circles = _view_circles_mm(face_v, mm_per_pt)
        if len(circles) < 2:
            continue
        # Concentric group centre: densest circle centre cluster.
        best_centre, best_group = None, []
        for c in circles:
            grp = [o for o in circles
                   if math.hypot(o["cx"] - c["cx"], o["cy"] - c["cy"]) <= 0.8]
            if len(grp) > len(best_group):
                best_centre, best_group = (c["cx"], c["cy"]), grp
        if len(best_group) < 2:
            continue
        fcx = sum(c["cx"] for c in best_group) / len(best_group)
        fcy = sum(c["cy"] for c in best_group) / len(best_group)
        if math.hypot(fcx - face_w / 2.0, fcy - face_h / 2.0) > max(1.5, face_extent * 0.06):
            continue
        conc = [c for c in circles
                if math.hypot(c["cx"] - fcx, c["cy"] - fcy) <= 0.8]
        conc_dias = sorted({round(c["diameter"], 3) for c in conc
                            if c["diameter"] >= 1.0})
        spurious_dias = [d for d in conc_dias if d > face_extent * 1.02]
        conc_dias = [d for d in conc_dias if d <= face_extent * 1.02]
        if not conc_dias:
            continue
        circular_face = abs(max(conc_dias) - face_extent) <= max(0.8, face_extent * 0.03)
        profile = None
        if not circular_face:
            # Square flange face: extracted profile must fill the
            # square bbox (a lobed/arch face is not a turned flange).
            profile = _extract_view_profile(face_v, mm_per_pt)
            if profile is None or profile["area"] < 0.82 * face_w * face_h:
                continue
        # A polygonal face (hex prism end view, octagon cage plate)
        # is stronger evidence for the hex/plate builders than for a
        # revolve: modeling it round would silently drop the flats.
        if _polygonal_face_evidence(face_v, mm_per_pt, face_extent):
            continue
        # Bolt pattern among non-concentric circles.  Circles are
        # grouped by centre first: a counterbored/chamfered bolt hole
        # draws two concentric circles at one centre (through hole +
        # counterbore depiction), which is one bolt hole, not two
        # hole sizes.  The smallest diameter at each centre is the
        # through hole; a consistent larger diameter at every centre
        # is recorded as an unmodeled counterbore depiction (depth /
        # face side still block below, never guessed).
        bolts = [c for c in circles if c not in conc and c["diameter"] >= 1.5]
        bolt_info = None
        if bolts:
            bolt_groups: List[Dict[str, Any]] = []
            for c in bolts:
                grp = next((g for g in bolt_groups
                            if math.hypot(g["cx"] - c["cx"],
                                          g["cy"] - c["cy"]) <= 0.8), None)
                if grp is None:
                    grp = {"cx": c["cx"], "cy": c["cy"], "dias": []}
                    bolt_groups.append(grp)
                if not any(abs(d - c["diameter"]) <= 0.15
                           for d in grp["dias"]):
                    grp["dias"].append(round(c["diameter"], 3))
            for grp in bolt_groups:
                grp["dias"].sort()
            bdias = [g["dias"][0] for g in bolt_groups]
            radii = [math.hypot(g["cx"] - fcx, g["cy"] - fcy)
                     for g in bolt_groups]
            angs = sorted(math.degrees(math.atan2(g["cy"] - fcy,
                                                  g["cx"] - fcx)) % 360.0
                          for g in bolt_groups)
            gaps = [b - a for a, b in zip(angs, angs[1:])] + [angs[0] + 360.0 - angs[-1]]
            if len(bolt_groups) >= 3 and max(bdias) - min(bdias) <= 0.45 \
                    and max(radii) - min(radii) <= max(0.7, face_extent * 0.02) \
                    and max(gaps) - min(gaps) <= 8.0:
                bolt_d = round(sum(bdias) / len(bdias), 3)
                for lc in leaders:
                    if lc.get("kind") == "diameter" \
                            and isinstance(lc.get("value_mm"), (int, float)) \
                            and abs(float(lc["value_mm"]) - bolt_d) <= max(0.45, bolt_d * 0.08) \
                            and int(lc.get("quantity", 1) or 1) in (1, len(bolt_groups)):
                        bolt_d = round(float(lc["value_mm"]), 3)
                cb_dias = [g["dias"][1] for g in bolt_groups
                           if len(g["dias"]) > 1]
                bolt_info = {"count": len(bolt_groups), "diameter": bolt_d,
                             "pcd": round(2.0 * sum(radii) / len(radii), 3),
                             "phase_deg": round(angs[0], 3),
                             "centres": [(round(g["cx"] - fcx, 3),
                                          round(g["cy"] - fcy, 3))
                                         for g in bolt_groups]}
                if len(cb_dias) == len(bolt_groups) \
                        and max(cb_dias) - min(cb_dias) <= 0.45:
                    bolt_info["counterbore_diameter"] = round(
                        sum(cb_dias) / len(cb_dias), 3)
            else:
                continue  # non-pattern holes: not a plain turned part
        # Elevation orientation: one extent is the face diameter.
        elev_w, elev_h = elev_v["w"] * mm_per_pt, elev_v["h"] * mm_per_pt
        if abs(elev_h - face_extent) <= max(1.2, face_extent * 0.04):
            axial_len, radial_extent, axial_horizontal = round(elev_w, 3), elev_h, True
        elif abs(elev_w - face_extent) <= max(1.2, face_extent * 0.04):
            axial_len, radial_extent, axial_horizontal = round(elev_h, 3), elev_w, False
        else:
            continue
        # Long turned parts (hub inserts, shafts) legitimately run
        # to ~5x diameter; step-line/circle assignment below is the
        # real acceptance test, not the aspect ratio.
        if axial_len < 1.5 or axial_len > 6.0 * face_extent:
            continue
        if _contradicting_axial_view(views_by_type, face_v, elev_v,
                                     face_extent, axial_len, mm_per_pt):
            continue
        # Segments in (axial, signed radius) coordinates.
        esegs: List[Tuple[float, float, float, float]] = []
        for x1, y1, x2, y2 in _view_segs_mm(elev_v, mm_per_pt):
            if axial_horizontal:
                esegs.append((x1, y1 - radial_extent / 2.0,
                              x2, y2 - radial_extent / 2.0))
            else:
                esegs.append((y1, x1 - radial_extent / 2.0,
                              y2, x2 - radial_extent / 2.0))
        # Centreline / hatch / bolt-depiction strokes near the axis
        # are not bore walls: the smallest concentric end-view
        # circle is the bore, so a step line whose diameter is
        # below it (< 84% of the bore diameter; a real smaller
        # inner step would itself be the smallest concentric
        # circle) cannot be a modeled inner surface.  Keeping it
        # makes the band inner radius collapse to the centreline
        # (solid disc with a pinhole) on section views of
        # large-bore parts (pulley/hub class).
        _min_wall_r = max(0.8, 0.42 * min(conc_dias))
        horiz = [s for s in esegs if abs(s[1] - s[3]) < 0.2
                 and abs(s[2] - s[0]) > 0.35 and abs(s[1]) > _min_wall_r]
        if len(horiz) < 2:
            continue
        # Diagonals only when they join a step line end or an axial
        # boundary/shoulder (chamfer/taper), never section hatching.
        horiz_ends = [(min(s[0], s[2]), s[1]) for s in horiz] + \
                     [(max(s[0], s[2]), s[1]) for s in horiz]
        diags = []
        for s in esegs:
            da, dr = abs(s[2] - s[0]), abs(s[3] - s[1])
            if da < 0.15 or dr < 0.15 or math.hypot(da, dr) < 0.35:
                continue
            if da > 0.6 * axial_len or dr > max(1.5, 3.0 * da):
                continue  # shoulder face / hatch, not a taper surface
            joined = any(math.hypot(s[i] - ea, s[i + 1] - er) <= 0.45
                         for i in (0, 2) for ea, er in horiz_ends)
            if joined:
                diags.append(s)
        # Axial slice boundaries from step-line ends / shoulders.
        bounds_a = [0.0, axial_len]
        for s in horiz + diags:
            bounds_a += [min(s[0], s[2]), max(s[0], s[2])]
        for s in esegs:
            if abs(s[2] - s[0]) < 0.2 and abs(s[3] - s[1]) > 1.0 \
                    and max(abs(s[1]), abs(s[3])) > 0.25 * face_extent:
                bounds_a.append(s[0])
        bounds_a = [b for b in _cluster_vals(bounds_a, tol=0.18)
                    if -0.05 <= b <= axial_len + 0.05]
        bounds_a = sorted({round(max(0.0, min(axial_len, b)), 3)
                           for b in bounds_a})
        if len(bounds_a) < 2 or bounds_a[0] > 0.3 or bounds_a[-1] < axial_len - 0.3:
            continue
        bounds_a[0], bounds_a[-1] = 0.0, round(axial_len, 3)
        # Snap total axial length / boundaries to axial labels.
        axial_labels = [float(d["value_mm"]) for d in linear
                        if not d.get("scale_outlier")]
        for lab in axial_labels:
            if abs(lab - axial_len) <= max(0.35, axial_len * 0.012):
                scale_a = lab / axial_len
                bounds_a = [round(b * scale_a, 3) for b in bounds_a]
                axial_len = round(lab, 3)
                break
        cand_bounds = axial_labels + [axial_len - v for v in axial_labels]
        snapped_bounds = []
        for b in bounds_a:
            if 0.3 < b < axial_len - 0.3:
                cands = [c for c in cand_bounds if abs(c - b) <= 0.2]
                if cands:
                    b = round(min(cands, key=lambda c: abs(c - b)), 3)
            snapped_bounds.append(b)
        bounds_a = sorted(set(snapped_bounds))

        def radii_at(a_pos: float) -> List[float]:
            vals = []
            for s in horiz:
                if min(s[0], s[2]) - 0.02 <= a_pos <= max(s[0], s[2]) + 0.02:
                    vals.append(abs(s[1]))
            for s in diags:
                lo, hi = min(s[0], s[2]), max(s[0], s[2])
                if lo - 0.02 <= a_pos <= hi + 0.02 and hi > lo:
                    f = max(0.0, min(1.0, (a_pos - s[0]) / (s[2] - s[0])))
                    vals.append(abs(s[1] + f * (s[3] - s[1])))
            return [v for v in vals if v > _min_wall_r]

        # Phase 26: explicit diameters govern measured profile radii.
        # End-view concentric circles and linear labels matching them
        # (hub OD dimensioned as a height in elevation) are snap
        # targets alongside diameter leaders, so micro-bands at one
        # OD merge instead of fragmenting into depiction slices.
        _snap_targets = list(label_dias) + list(conc_dias) + [
            float(d["value_mm"]) for d in linear
            if isinstance(d.get("value_mm"), (int, float))
            and any(abs(float(d["value_mm"]) - c) <= max(0.35, c * 0.012)
                    for c in conc_dias)]

        def snap_dia_local(dia: float) -> float:
            tol = max(0.35, dia * 0.012)
            cands = [v for v in _snap_targets if abs(v - dia) <= tol]
            if cands:
                return round(min(cands, key=lambda v: abs(v - dia)), 3)
            return round(dia, 3)

        # Through bore from the smallest concentric circle when the
        # elevation carries no inner line for a slice. Phase 26: a
        # bound radial diameter measured in the face view that is
        # far below the smallest concentric circle is the bore the
        # circle group missed (keyway/setscrew depiction breaks the
        # bore circle); explicit dimension governs.
        bore_d = snap_dia_local(min(conc_dias))
        _bound_bore = None
        for _b in bound:
            if _b.get("kind") in ("diameter_dimension",
                                  "dual_unit_dimension") \
                    and isinstance(_b.get("value_mm"), (int, float)) \
                    and _b.get("measure_kind") == "radial_diameter" \
                    and str(_b.get("view_type") or "") == face_type \
                    and 1.0 < float(_b["value_mm"]) < 0.8 * min(conc_dias):
                _bound_bore = float(_b["value_mm"])
                break
        if _bound_bore is not None:
            bore_d = round(_bound_bore, 3)
        bands: List[Dict[str, Any]] = []
        covered = 0.0
        for a0, a1 in zip(bounds_a, bounds_a[1:]):
            if a1 - a0 < 0.1:
                continue
            mid_pos = 0.5 * (a0 + a1)
            if not any(abs(h[2] - h[0]) >= 0.8
                       and min(h[0], h[2]) - 0.02 <= mid_pos
                       <= max(h[0], h[2]) + 0.02 for h in horiz):
                continue
            mid = radii_at(mid_pos)
            if not mid:
                continue
            covered += a1 - a0
            r_out = max(mid)
            r_in = min(mid)
            if r_out - r_in < 0.3:
                r_in = bore_d / 2.0
            band: Dict[str, Any] = {"x0": round(a0, 3), "x1": round(a1, 3),
                                    "r_out": round(snap_dia_local(2.0 * r_out) / 2.0, 3),
                                    "r_in": round(snap_dia_local(2.0 * r_in) / 2.0, 3)}
            # Taper ends (chamfer) from diagonal interpolation only:
            # horizontal lines of adjacent bands end exactly at the
            # boundary and must not contaminate the end radius.  A
            # diagonal is an outer taper when an endpoint radius is
            # near r_out, an inner taper when near r_in.
            for seg_d in diags:
                lo, hi = min(seg_d[0], seg_d[2]), max(seg_d[0], seg_d[2])
                if hi < a0 + 0.05 or lo > a1 - 0.05:
                    continue
                for key, pos in (("0", a0), ("1", a1)):
                    if not (lo - 0.05 <= pos <= hi + 0.05):
                        continue
                    f = max(0.0, min(1.0, (pos - seg_d[0]) / (seg_d[2] - seg_d[0])))
                    r_e = snap_dia(2.0 * abs(seg_d[1] + f * (seg_d[3] - seg_d[1]))) / 2.0
                    if r_e <= _min_wall_r:
                        continue  # centreline/hatch diagonal, not a taper
                    if abs(r_e - band["r_out"]) > 0.12 \
                            and abs(r_e - band["r_out"]) < abs(r_e - band["r_in"]) \
                            and r_e > band["r_in"] + 0.3:
                        band[f"r_out{key}"] = round(r_e, 3)
                    elif abs(r_e - band["r_in"]) > 0.12 \
                            and abs(r_e - band["r_in"]) <= abs(r_e - band["r_out"]) \
                            and r_e < band["r_out"] - 0.3:
                        band[f"r_in{key}"] = round(r_e, 3)
            if band["r_in"] >= band["r_out"] - 0.2:
                band["r_in"] = round(min(bore_d / 2.0, band["r_out"] - 0.5), 3)
            # Phase 26: with a bound bore far below the inner
            # depiction line, a hairline wall (jaw/thread depiction
            # at the OD) is not a bore wall: the bore is the bound
            # diameter. A real counterbore step keeps its diameter
            # only when its wall is substantial.
            if _bound_bore is not None \
                    and band["r_out"] - band["r_in"] < max(
                        1.2, 0.04 * band["r_out"]) \
                    and 2.0 * band["r_in"] > bore_d + 1.0:
                band["r_in"] = round(bore_d / 2.0, 3)
                band.pop("r_in0", None)
                band.pop("r_in1", None)
            bands.append(band)
        if not bands or covered < 0.85 * axial_len:
            continue
        # Merge adjacent equal bands; extend over hairline gaps.
        merged: List[Dict[str, Any]] = []
        for band in bands:
            if merged and abs(band["x0"] - merged[-1]["x1"]) <= 0.25 \
                    and abs(band["r_out"] - merged[-1]["r_out"]) <= 0.06 \
                    and abs(band["r_in"] - merged[-1]["r_in"]) <= 0.06 \
                    and "r_out0" not in band and "r_out1" not in merged[-1] \
                    and "r_in0" not in band and "r_in1" not in merged[-1]:
                merged[-1]["x1"] = band["x1"]
            else:
                if merged and band["x0"] > merged[-1]["x1"]:
                    band = dict(band)
                    band["x0"] = merged[-1]["x1"]
                merged.append(band)
        bands = merged
        bands[0]["x0"] = 0.0
        bands[-1]["x1"] = round(axial_len, 3)
        max_od = max(2.0 * b["r_out"] for b in bands)
        if circular_face and abs(max_od - face_extent) > max(1.2, face_extent * 0.05):
            continue
        if len(bands) < 2 and len(conc_dias) > 2:
            continue
        if profile is not None and not bolt_info and len(conc_dias) < 2:
            continue  # square face needs bore+step or a bolt pattern
        # Square flange: widest band is the flange profile extrusion;
        # the revolve carries the hub bands (flange band radius is
        # reduced to the hub radius so the profile boss is the flange).
        flange_band = None
        flange_bands: List[Dict[str, Any]] = []
        if profile is not None:
            widest = max(bands, key=lambda b: b["r_out"])
            if 2.0 * widest["r_out"] < face_extent - 1.0:
                continue
            # Flange span: contiguous near-face-width bands from one
            # axial end (includes its chamfer band); the revolve
            # carries only the hub bands.
            wide = [b for b in bands if b["r_out"] >= 0.42 * face_extent]
            if bands[0] in wide:
                for b in bands:
                    if b not in wide:
                        break
                    flange_bands.append(b)
            elif bands[-1] in wide:
                for b in reversed(bands):
                    if b not in wide:
                        break
                    flange_bands.append(b)
                flange_bands.reverse()
            else:
                flange_bands = [widest]
            flange_band = {"x0": flange_bands[0]["x0"],
                           "x1": flange_bands[-1]["x1"],
                           "r_out": widest["r_out"]}
            if len(flange_bands) == len(bands):
                # Square face + bolt pattern but no hub band beyond
                # the flange thickness: a flange plate, not a turned
                # adapter.  The plate builders own it (and link its
                # linear dims); a revolve here loses that evidence.
                continue
        notes: List[str] = []
        # Groove/tooth envelope: interior bands whose outer taper
        # drops far below the band OD (belt groove root / tooth
        # profile in the section, not an end chamfer) are modeled
        # at the OD envelope only.  The conical taper slices the
        # diagonal interpolation produced are not the groove
        # profile; claiming them (or the root diameter as a step
        # OD) makes feature verification fail on geometry that was
        # never dimensioned as a plain step.  The unmodeled groove
        # blocks VERIFIED with one precise question instead.
        _groove_roots: List[float] = []
        for _bi, _band in enumerate(bands):
            if _bi in (0, len(bands) - 1):
                continue  # end chamfer/taper is modeled as drawn
            _taper_rs = [float(_band[k]) for k in ("r_out0", "r_out1")
                         if _band.get(k)]
            if not _taper_rs:
                continue
            _drop = float(_band["r_out"]) - min(_taper_rs)
            if _drop > max(0.8, 0.02 * float(_band["r_out"])):
                _groove_roots.append(round(2.0 * min(_taper_rs), 3))
                _band.pop("r_out0", None)
                _band.pop("r_out1", None)
        if _groove_roots:
            _root_d = round(sum(_groove_roots) / len(_groove_roots), 3)
            notes.append(
                f"Outer groove/tooth profile in the {elev_type} elevation "
                f"(root Ø{_root_d:g} mm below the Ø{max_od:g} mm rim) is "
                "not modeled as a groove/teeth form; the rim is modeled "
                f"at its Ø{max_od:g} mm outer envelope only — confirm "
                "groove/tooth geometry before VERIFIED.")
        # End views of this part: the face view plus any other
        # square-ish view of the same extent (the opposite end view
        # is often segmented as 'detail').  Hexagons and thread tap
        # circles are read from all of them.
        end_views: List[Tuple[str, Dict[str, Any], Tuple[float, float]]] = [
            (face_type, face_v, (fcx, fcy))]
        _all_views = list(views_by_type.items()) + [
            (str(_v.get("view_type") or "detail"), _v)
            for _v in (parsed.get("_sheet_views") or [])]
        _seen_bboxes = {tuple(round(float(x), 1) for x in face_v["bbox"]),
                        tuple(round(float(x), 1) for x in elev_v["bbox"])}
        for _vt, _v in _all_views:
            if _v is face_v or _v is elev_v:
                continue
            _bb = tuple(round(float(x), 1) for x in _v["bbox"])
            if _bb in _seen_bboxes:
                continue
            _seen_bboxes.add(_bb)
            _vw, _vh = _v["w"] * mm_per_pt, _v["h"] * mm_per_pt
            if abs(_vw - _vh) > max(1.5, _vw * 0.08):
                continue
            if abs(0.5 * (_vw + _vh) - face_extent) \
                    > max(1.5, face_extent * 0.12):
                continue
            end_views.append((_vt, _v, (_vw / 2.0, _vh / 2.0)))

        def _end_view_circles(view, centre):
            return sorted({round(c["diameter"], 3)
                           for c in _view_circles_mm(view, mm_per_pt)
                           if math.hypot(c["cx"] - centre[0],
                                         c["cy"] - centre[1]) <= 0.8
                           and c["diameter"] >= 1.0})

        # Hex prism modeling: a centred hexagon whose across-flats
        # matches a band outer diameter is a hex outer prism over
        # that band's axial extent (corner truncation circle in the
        # same end view when drawn, else the regular-hex corner
        # diameter); matching a band inner diameter is a hex bore
        # cut over that band.  Modeled with flat cuts / a hex prism
        # cut below — never left round.  A hexagon matching no band
        # blocks precisely (extent not determined).
        hex_models: List[Dict[str, Any]] = []
        hex_features: List[Dict[str, Any]] = []
        for _vt, _v, _centre in end_views:
            _extent = 0.5 * (_v["w"] + _v["h"]) * mm_per_pt
            _hex = _hexagon_in_view(_v, mm_per_pt, _centre, _extent)
            if _hex is None:
                continue
            _flats, _base_ang = _hex
            if _flats >= 0.92 * _extent:
                continue
            _circles = _end_view_circles(_v, _centre)
            _trunc = next((d for d in _circles
                           if _flats + 0.3 < d < _flats * 1.20), None)
            _outer_band = next((
                b for b in bands
                if abs(2.0 * b["r_out"] - _flats) <= 0.35
                and not any(m["band"] is b for m in hex_models)
                and not (flange_band is not None
                         and flange_band["x0"] - 0.01 <= b["x0"]
                         and b["x1"] <= flange_band["x1"] + 0.01)), None)
            _bore_band = next((
                b for b in bands
                if abs(2.0 * b["r_in"] - _flats) <= 0.35
                and _flats < 2.0 * b["r_out"] - 1.0
                and not any(m["band"] is b for m in hex_models)), None)
            if _outer_band is not None:
                _band = _outer_band
                _corner_dia = _trunc or round(
                    _flats / math.cos(math.radians(30.0)), 3)
                _band["r_out"] = round(_corner_dia / 2.0, 3)
                _band.pop("r_out0", None)
                _band.pop("r_out1", None)
                hex_models.append({
                    "kind": "outer", "band": _band, "flats": _flats,
                    "base_angle_deg": _base_ang, "view_type": _vt,
                    "truncation_diameter_mm": _trunc,
                    "corner_diameter_mm": _corner_dia})
                hex_features.append({
                    "id": f"hex_prism_{len(hex_features) + 1}",
                    "feature_type": "hex_prism",
                    "position_mm": [0.0, 0.0, 0.0],
                    "orientation": [1.0, 0.0, 0.0] if axis == "X"
                    else [0.0, 0.0, 1.0],
                    "source_view": _vt,
                    "explicit_or_inferred": "explicit",
                    "params": {
                        "hex_across_flats_mm": _flats,
                        "width_mm": _flats,
                        "hex_truncation_diameter_mm": _corner_dia,
                        "hex_axial_length_mm": round(
                            _band["x1"] - _band["x0"], 3),
                        "axial_start_mm": _band["x0"],
                        "axial_end_mm": _band["x1"]},
                    "note": (f"Hex outer prism {_flats:g} mm across "
                             f"flats over axial {_band['x0']:g}–"
                             f"{_band['x1']:g} mm from the {_vt} end "
                             f"view hexagon"
                             + (f", corners truncated at Ø{_trunc:g} mm"
                                if _trunc else "") + ".")})
            elif _bore_band is not None:
                _band = _bore_band
                hex_models.append({
                    "kind": "bore", "band": _band, "flats": _flats,
                    "base_angle_deg": _base_ang, "view_type": _vt,
                    "truncation_diameter_mm": _trunc,
                    "corner_diameter_mm": round(
                        _flats / math.cos(math.radians(30.0)), 3)})
                hex_features.append({
                    "id": f"hex_bore_{len(hex_features) + 1}",
                    "feature_type": "hex_bore",
                    "position_mm": [0.0, 0.0, 0.0],
                    "orientation": [1.0, 0.0, 0.0] if axis == "X"
                    else [0.0, 0.0, 1.0],
                    "source_view": _vt,
                    "explicit_or_inferred": "explicit",
                    "params": {
                        "hex_across_flats_mm": _flats,
                        "width_mm": _flats,
                        "depth_mm": round(_band["x1"] - _band["x0"], 3),
                        "axial_start_mm": _band["x0"],
                        "axial_end_mm": _band["x1"]},
                    "note": (f"Hex bore {_flats:g} mm across flats "
                             f"cut over axial {_band['x0']:g}–"
                             f"{_band['x1']:g} mm from the {_vt} end "
                             f"view hexagon.")})
            else:
                notes.append(
                    f"Hexagonal bore/socket {_flats:g} mm across flats "
                    f"in the {_vt} end view does not match a modeled "
                    "band outer/inner diameter — confirm hex "
                    "depth/extent before VERIFIED.")
        modeled_dias = sorted({round(2.0 * b[k], 3) for b in bands
                               for k in ("r_out", "r_in", "r_out0", "r_out1",
                                         "r_in0", "r_in1") if b.get(k)})
        # Worker-E concentric classification: a pitch circle (bound
        # P.C.D. value or bolt-hole centres on it) or the outer
        # diameter is not a counterbore step and must not raise the
        # counterbore question; only blocks_verified circles do.
        conc_class = {
            round(c["diameter_mm"], 3): c
            for c in classify_concentric_circles(
                conc_dias, center=(fcx, fcy),
                hole_centers=[(fcx + dx, fcy + dy)
                              for dx, dy in (bolt_info or {}).get(
                                  "centres", [])],
                profile_diameter_mm=(face_extent if circular_face
                                     else None),
                view_extent_mm=face_extent,
                pcd_values_mm=_bound_pcd_values(parsed),
                modeled_diameters_mm=modeled_dias,
                tol_mm=0.22)}
        # Assign every concentric circle.
        assigned: Dict[float, str] = {}
        unassigned: List[float] = []
        for dia in conc_dias:
            if any(abs(dia - md) <= 0.22 for md in modeled_dias):
                assigned[dia] = "modeled bore/step diameter"
                continue
            depiction = next((name for major, tap, name in threads
                              if tap is not None
                              and tap - 0.25 <= dia <= major + 0.25), None)
            if depiction:
                assigned[dia] = f"thread {depiction} depiction"
                continue
            if any(abs(dia - root) <= 0.8 for root in _groove_roots):
                # Groove/tooth root circle: named by the groove
                # envelope note above, not a counterbore step.
                assigned[dia] = ("groove/tooth root depiction "
                                 "(rim envelope modeled; groove form "
                                 "blocks VERIFIED)")
                continue
            if any(0.22 < abs(dia - md) <= 0.7 for md in modeled_dias) and \
                    any(k in b for b in bands for k in ("r_out0", "r_out1",
                                                        "r_in0", "r_in1")):
                assigned[dia] = "chamfer/edge-break depiction"
                continue
            # Flange edge-break circle just inside the modeled OD
            # (the OD circle itself is present in the same view).
            if modeled_dias and 0.22 < max(modeled_dias) - dia <= 1.0 \
                    and any(abs(d - max(modeled_dias)) <= 0.22
                            for d in conc_dias):
                assigned[dia] = "chamfer/edge-break depiction"
                continue
            _cls = conc_class.get(round(dia, 3)) or {}
            if _cls and not _cls.get("blocks_verified"):
                assigned[dia] = (
                    f"{_cls.get('kind')} ({_cls.get('evidence')})")
                continue
            unassigned.append(dia)
        # Companion-elevation step evidence: shoulder levels paired
        # against axial labels prove plate thickness / boss-pad
        # protrusion; a concentric circle with no elevation step
        # line at its radius keeps one precise depth question.
        step_evidence = None
        pad_evidence = None
        plate_pair = None
        try:
            from app.services.cad_verifier import (
                elevation_step_evidence as _elev_step_ev)
            step_evidence = _elev_step_ev(
                esegs, unassigned, axial_labels,
                bolt_circle=(
                    {"pcd_mm": bolt_info["pcd"],
                     "hole_diameter_mm": bolt_info["diameter"],
                     "pad_diameter_mm":
                         bolt_info["counterbore_diameter"]}
                    if bolt_info
                    and bolt_info.get("counterbore_diameter")
                    else None))
        except Exception:
            step_evidence = None
        if step_evidence:
            pad_evidence = step_evidence.get("bolt_pad")
            pairs = step_evidence.get("label_level_pairs") or []
            if pairs:
                plate_pair = pairs[0]
                # Snap band boundaries to the proven shoulder
                # levels (drawn boundary within 0.35 mm of a level
                # paired with an axial label is that shoulder).
                for _lev in (plate_pair["level_lo_mm"],
                             plate_pair["level_hi_mm"]):
                    for _b in bands:
                        if abs(_b["x0"] - _lev) <= 0.35:
                            _b["x0"] = round(_lev, 3)
                        if abs(_b["x1"] - _lev) <= 0.35:
                            _b["x1"] = round(_lev, 3)
                    if flange_band is not None:
                        if abs(flange_band["x0"] - _lev) <= 0.35:
                            flange_band["x0"] = round(_lev, 3)
                        if abs(flange_band["x1"] - _lev) <= 0.35:
                            flange_band["x1"] = round(_lev, 3)
        # Searched-evidence blockers per concentric circle (drawn
        # step diameters / shoulder levels that were checked), so
        # the clarification cites evidence, not a bare question.
        _conc_depth = None
        try:
            from app.services.cad_verifier import (
                concentric_circle_depth_evidence as _conc_depth_ev)
            _conc_depth = _conc_depth_ev(
                esegs, unassigned, bore_diameter_mm=bore_d,
                axial_labels_mm=axial_labels)
        except Exception:
            _conc_depth = None
        _conc_blockers = {
            c["diameter_mm"]: c.get("blocker")
            for c in (_conc_depth or {}).get("circles") or []}
        _conc_ev = {c["diameter_mm"]: c for c in
                    (step_evidence or {}).get("concentric") or []}
        _undet = [d for d in unassigned
                  if not (_conc_ev.get(round(d, 3)) or {}).get(
                      "depth_determined")]
        if len(_undet) >= 2 and len(_undet) == len(unassigned) \
                and _conc_ev:
            _ev0 = _conc_ev[round(_undet[0], 3)]
            _searched = ""
            if _conc_depth:
                _searched = (
                    f"; searched companion-elevation evidence: "
                    f"drawn step diameters "
                    f"{_conc_depth['step_diameters_mm']} mm, axial "
                    f"shoulder levels "
                    f"{_conc_depth['axial_levels_mm']} mm, bore "
                    f"Ø{bore_d:g} mm — no step line at either "
                    "diameter assigns a depth or face side")
            notes.append(
                "Concentric circles "
                + ", ".join(f"Ø{d:g} mm" for d in _undet)
                + f" in the {face_type} end view are not assigned "
                "to a modeled bore/step/thread diameter: "
                + _ev0["evidence"].replace(
                    f"Ø{_undet[0]:g} mm", "either diameter")
                + _searched
                + " — confirm whether they are counterbore/step/"
                "pilot-ring diameters and their depth and face "
                "side before VERIFIED.")
        else:
            for dia in unassigned:
                _cev = _conc_ev.get(round(dia, 3)) or {}
                if _cev.get("depth_determined"):
                    notes.append(
                        f"Concentric circle Ø{dia:g} mm in the "
                        f"{face_type} end view has {_cev['evidence']} "
                        "but is not modeled as a step — confirm "
                        "step geometry before VERIFIED.")
                elif _conc_blockers.get(round(dia, 3)):
                    notes.append(_conc_blockers[round(dia, 3)])
                else:
                    notes.append(
                        f"Concentric circle Ø{dia:g} mm in the {face_type} end view "
                        "is not assigned to a modeled bore/step/thread diameter — "
                        "confirm whether it is a counterbore/step and its depth "
                        "before VERIFIED.")
        # Elevation inner step lines inside a square-flange band are
        # not modeled by the profile extrusion (recess/counterbore).
        if flange_band is not None:
            mid = 0.5 * (flange_band["x0"] + flange_band["x1"])
            inner = [2.0 * v for v in radii_at(mid)
                     if bore_d + 1.0 < 2.0 * v < 2.0 * flange_band["r_out"] - 1.0]
            if inner:
                notes.append(
                    f"Elevation step line(s) Ø{', Ø'.join(f'{d:g}' for d in sorted({round(d, 2) for d in inner}))} mm "
                    "inside the flange band indicate a recess/counterbore "
                    "whose depth is not dimensioned — confirm recess "
                    "depth before VERIFIED.")
        # Thread callouts: modeled band at major/depiction diameter,
        # else one precise question (bound reconciliation is told via
        # feature_graph so it does not add a second generic blocker).
        thread_questions: List[str] = []
        thread_features: List[Dict[str, Any]] = []
        thread_ops_spec: List[Dict[str, Any]] = []
        seen_thread = set()
        for rec in bound:
            if rec.get("kind") != "thread_callout":
                continue
            parsed_thread = _parse_thread_callout(rec)
            if not parsed_thread or parsed_thread["designation"] in seen_thread:
                continue
            seen_thread.add(parsed_thread["designation"])
            major, tap = parsed_thread["major_mm"], parsed_thread["tap_drill_mm"]
            # End-view tap depiction: a concentric circle at the
            # tap (or major) diameter in an end view locates the
            # threaded hole at that end of the part (end-view
            # position relative to the elevation along the axis).
            # Depth only from an explicit depth dimension stacked
            # directly under the thread callout — never guessed.
            _tap_view = None
            if parsed_thread["quantity"] == 1 and tap is not None:
                for _vt, _v, _centre in end_views:
                    _circles = _end_view_circles(_v, _centre)
                    if any(abs(d - tap) <= 0.25 for d in _circles):
                        _tap_view = (_vt, _v)
                        break
            if _tap_view is not None:
                _vt, _v = _tap_view
                _vcx = 0.5 * (_v["bbox"][0] + _v["bbox"][2])
                _vcy = 0.5 * (_v["bbox"][1] + _v["bbox"][3])
                _ecx = 0.5 * (elev_v["bbox"][0] + elev_v["bbox"][2])
                _ecy = 0.5 * (elev_v["bbox"][1] + elev_v["bbox"][3])
                if axial_horizontal:
                    _end = ("start" if _vcx < _ecx - 10.0
                            else "far" if _vcx > _ecx + 10.0 else None)
                else:
                    _end = ("far" if _vcy < _ecy - 10.0
                            else "start" if _vcy > _ecy + 10.0 else None)
                _depth = None
                _tb = rec.get("bbox")
                if _tb and len(_tb) == 4:
                    # Depth dimension stacked under the callout.
                    # Bound records are deduped sheet-wide (identical
                    # depth dims at both ends collapse to one), so
                    # remaining callouts with dual values are read
                    # too — their bboxes keep the two ends apart.
                    _cands = [(float(b["value_mm"]), b["bbox"])
                              for b in bound
                              if b is not rec
                              and b.get("kind") == "dual_unit_dimension"
                              and isinstance(b.get("value_mm"),
                                             (int, float))
                              and b.get("bbox") and len(b["bbox"]) == 4]
                    for _r in (parsed.get("remaining_callouts") or []):
                        if not isinstance(_r, dict):
                            continue
                        _dual = _r.get("dual") or {}
                        if isinstance(_dual.get("value_mm"),
                                      (int, float)) \
                                and _r.get("bbox") \
                                and len(_r["bbox"]) == 4:
                            _cands.append((float(_dual["value_mm"]),
                                           _r["bbox"]))
                    _adj = [v for v, bb in _cands
                            if -6.0 <= bb[1] - _tb[3] <= 25.0
                            and bb[0] < _tb[2] and bb[2] > _tb[0]]
                    _adj = sorted({round(v, 3) for v in _adj
                                   if 0.5 < v < axial_len})
                    if len(_adj) == 1:
                        _depth = _adj[0]
                if _end is not None and _depth is not None:
                    thread_features.append({
                        "id": f"thread_{len(thread_features) + 1}",
                        "feature_type": "threaded_blind_hole",
                        "position_mm": [0.0, 0.0, 0.0],
                        "orientation": [1.0, 0.0, 0.0] if axis == "X"
                        else [0.0, 0.0, 1.0],
                        "source_view": _vt,
                        "explicit_or_inferred": "explicit",
                        "params": {"diameter_mm": tap,
                                   "tap_diameter_mm": tap,
                                   "thread_major_mm": major,
                                   "thread_pitch_mm":
                                       parsed_thread["pitch_mm"],
                                   "depth_mm": _depth,
                                   "end": _end,
                                   "depth_evidence": (
                                       "depth dimension stacked under "
                                       "the thread callout")},
                        "note": (f"Thread {parsed_thread['designation']} "
                                 f"at the {_end} end ({_vt} end-view tap "
                                 f"circle Ø{tap:g} mm); blind hole "
                                 f"modeled at tap diameter, depth "
                                 f"{_depth:g} mm.")})
                    thread_ops_spec.append({
                        "id": f"thread_hole_{len(thread_ops_spec) + 1}",
                        "name": (f"Thread {parsed_thread['designation']} "
                                 f"tap hole Ø{tap:g}×{_depth:g} mm"),
                        "tap_mm": tap, "depth_mm": _depth, "end": _end})
                    continue
                if _end is not None:
                    # Depiction + known extent: a modeled band at the
                    # tap/major depiction diameter contiguous from the
                    # located end, confined by the part end (thru), by
                    # solid, or by a step to a diameter the thread
                    # cannot enter, determines the thread extent from
                    # the elevation geometry — it must not re-block as
                    # an unknown-depth blind hole.  No such band (the
                    # blind-thread case: end-view tap circle only)
                    # still blocks below; depth is never guessed.
                    _lo_d = tap - 0.4
                    _confined = None
                    for _key, _where in (("r_in", "internal"),
                                         ("r_out", "external")):
                        _ordered = sorted(bands, key=lambda b: b["x0"])
                        if _end == "far":
                            _ordered = _ordered[::-1]
                        _expect = 0.0 if _end == "start" else axial_len
                        _chain = []
                        for _b in _ordered:
                            _touch = (_b["x0"] if _end == "start"
                                      else _b["x1"])
                            _dias = [2.0 * float(_b[_key])]
                            for _sfx in ("0", "1"):
                                if _b.get(_key + _sfx):
                                    _dias.append(
                                        2.0 * float(_b[_key + _sfx]))
                            if abs(_touch - _expect) > 0.05 or not (
                                    _lo_d <= sum(_dias) / len(_dias)
                                    <= major + 0.4
                                    and min(_dias) >= tap - 0.8
                                    and max(_dias) <= major + 0.8):
                                break
                            _chain.append(_b)
                            _expect = (_b["x1"] if _end == "start"
                                       else _b["x0"])
                        if not _chain:
                            continue
                        _rest = _ordered[len(_chain):]
                        _next_dia = (2.0 * float(_rest[0][_key])
                                     if _rest else None)
                        # Confined: reaches the opposite end (thru),
                        # ends at solid / a smaller bore the tap
                        # cannot enter (internal), or steps down
                        # below the depiction diameter (external).
                        if not _rest or (
                                _key == "r_in" and _next_dia < tap - 0.4) or (
                                _key == "r_out" and _next_dia < _lo_d):
                            if _key == "r_in" and _rest:
                                # Confined (not thru) internal chain:
                                # band r_in defaults to the smallest
                                # end-view circle when the elevation
                                # has no inner line, so require actual
                                # inner elevation lines at the
                                # depiction diameter covering the
                                # chain extent; partial (blind
                                # hidden-line) coverage keeps blocking.
                                # A thru depiction band is the modeled
                                # through bore itself (end-view bore
                                # inference), extent = part length.
                                _a0c = min(b["x0"] for b in _chain)
                                _a1c = max(b["x1"] for b in _chain)
                                _ivs = []
                                for _s in horiz:
                                    _ld = 2.0 * abs(_s[1])
                                    if tap - 0.8 <= _ld <= major + 0.8:
                                        _lo_i = max(min(_s[0], _s[2]),
                                                    _a0c)
                                        _hi_i = min(max(_s[0], _s[2]),
                                                    _a1c)
                                        if _hi_i > _lo_i:
                                            _ivs.append((_lo_i, _hi_i))
                                _ivs.sort()
                                _cov, _cur = 0.0, None
                                for _lo_i, _hi_i in _ivs:
                                    if _cur is None or _lo_i > _cur[1]:
                                        if _cur:
                                            _cov += _cur[1] - _cur[0]
                                        _cur = [_lo_i, _hi_i]
                                    else:
                                        _cur[1] = max(_cur[1], _hi_i)
                                if _cur:
                                    _cov += _cur[1] - _cur[0]
                                if _cov < 0.8 * (_a1c - _a0c):
                                    continue
                            _confined = (_where, _chain, not _rest)
                            break
                    if _confined is not None:
                        _where, _chain, _thru = _confined
                        _a0 = min(b["x0"] for b in _chain)
                        _a1 = max(b["x1"] for b in _chain)
                        thread_features.append({
                            "id": f"thread_{len(thread_features) + 1}",
                            "feature_type": "thread",
                            "position_mm": [0.0, 0.0, 0.0],
                            "orientation": [1.0, 0.0, 0.0]
                            if axis == "X" else [0.0, 0.0, 1.0],
                            "source_view": _vt,
                            "explicit_or_inferred": "explicit",
                            "params": {
                                "diameter_mm": major,
                                "thread_major_mm": major,
                                "thread_pitch_mm":
                                    parsed_thread["pitch_mm"],
                                "tap_diameter_mm": tap,
                                "axial_length_mm": round(_a1 - _a0, 3),
                                "axial_start_mm": _a0,
                                "axial_end_mm": _a1,
                                "end": _end,
                                "extent_evidence": (
                                    "depiction band contiguous from the "
                                    f"{_end} end, "
                                    + ("through the part" if _thru else
                                       "confined by solid/step in the "
                                       "elevation"))},
                            "note": (
                                f"{_where} thread "
                                f"{parsed_thread['designation']} at the "
                                f"{_end} end ({_vt} end-view tap circle "
                                f"Ø{tap:g} mm) not modeled as a thread "
                                f"form; depiction band modeled over axial "
                                f"{_a0:g}–{_a1:g} mm"
                                + (" (through)." if _thru else
                                   " (extent confined by the elevation "
                                   "step/solid)."))})
                        continue
                    thread_questions.append(parsed_thread["designation"])
                    notes.append(
                        f"Thread {parsed_thread['designation']} is "
                        f"located at the {_end} end ({_vt} end-view "
                        f"tap circle Ø{tap:g} mm) but no depth is "
                        "dimensioned — confirm thread depth before "
                        "VERIFIED.")
                    continue
            lo = (tap - 0.4) if tap is not None else major - 0.15
            ext = [b for b in bands if lo <= 2.0 * b["r_out"] <= major + 0.4]
            intn = [b for b in bands if lo <= 2.0 * b["r_in"] <= major + 0.4]
            if parsed_thread["quantity"] == 1 and (ext or intn):
                where = "external" if ext else "internal"
                band = (ext or intn)[0]
                thread_features.append({
                    "id": f"thread_{len(thread_features) + 1}",
                    "feature_type": "thread",
                    "position_mm": [0.0, 0.0, 0.0],
                    "orientation": [1.0, 0.0, 0.0] if axis == "X" else [0.0, 0.0, 1.0],
                    "source_view": elev_type,
                    "explicit_or_inferred": "explicit",
                    "params": {"diameter_mm": major,
                               "thread_major_mm": major,
                               "thread_pitch_mm": parsed_thread["pitch_mm"],
                               "axial_length_mm": round(band["x1"] - band["x0"], 3),
                               "axial_start_mm": band["x0"],
                               "axial_end_mm": band["x1"]},
                    "note": (f"{where} thread {parsed_thread['designation']} "
                             "not modeled; band modeled at depiction/major "
                             "diameter."),
                })
            else:
                thread_questions.append(parsed_thread["designation"])
                notes.append(
                    f"Thread {parsed_thread['designation']}"
                    f"{' x' + str(parsed_thread['quantity']) if parsed_thread['quantity'] > 1 else ''} "
                    "is not assigned to a modeled bore/outer band — "
                    "confirm threaded feature location and depth "
                    "before VERIFIED.")
        # Blind threaded holes at both ends contradict a through
        # pinhole: band inner radii far below every tap diameter,
        # with no concentric circle at that diameter in any end
        # view, are centreline/depiction artifacts, not a bore.
        if {t["end"] for t in thread_ops_spec} == {"start", "far"}:
            _min_tap = min(t["tap_mm"] for t in thread_ops_spec)
            _end_circles = [d for _vt, _v, _c in end_views
                            for d in _end_view_circles(_v, _c)]
            for _b in bands:
                if 0 < 2.0 * _b["r_in"] < _min_tap - 1.0 and not any(
                        abs(d - 2.0 * _b["r_in"]) <= 0.25
                        for d in _end_circles):
                    _b["r_in"] = 0.0
                    _b.pop("r_in0", None)
                    _b.pop("r_in1", None)
        # Angle/chamfer callouts: taper bands model the chamfer;
        # an angle with no taper geometry blocks precisely.
        chamfer_features: List[Dict[str, Any]] = []
        taper_bands = [b for b in bands if any(
            k in b for k in ("r_out0", "r_out1", "r_in0", "r_in1"))]
        for lc in leaders:
            if lc.get("kind") not in ("chamfer", "angle"):
                continue
            ang = lc.get("angle_deg")
            if not isinstance(ang, (int, float)):
                continue
            if taper_bands:
                chamfer_features.append({
                    "id": f"chamfer_{len(chamfer_features) + 1}",
                    "feature_type": "chamfer",
                    "source_view": elev_type,
                    "explicit_or_inferred": "explicit",
                    "params": {"angle_deg": float(ang),
                               "size_mm": round(max(
                                   abs(b.get("r_out0", b["r_out"]) - b.get("r_out1", b["r_out"]))
                                   for b in taper_bands), 3)},
                })
            else:
                notes.append(
                    f"Chamfer/angle callout '{lc.get('raw_text')}' "
                    f"({float(ang):g}°) has no taper geometry in the "
                    "elevation — confirm chamfer size and location "
                    "before VERIFIED.")
        # Phase 27: hub keyway + radial setscrew modeling from
        # depiction evidence (axis X: elevation radial = model Z,
        # face horizontal = model Y).  Callout gives width/depth /
        # thread size+count; position comes only from drawn
        # geometry: keyway floor lines in the elevation (axial
        # extent + side) corroborated by the face-view notch
        # (width line at the floor radius), setscrew thread-
        # depiction clusters (dense short strokes) in elevation
        # (axial centre + side) and face view (angle).  Depth
        # convention (chord vs centreline/T) is whichever the
        # drawn floor radius matches; no match -> not modeled,
        # the bound-callout blocker stays precise.  Nothing is
        # placed by convention/guess.
        hub_keyway_cuts: List[Dict[str, Any]] = []
        radial_hole_cuts: List[Dict[str, Any]] = []
        hub_features: List[Dict[str, Any]] = []
        if axis == "X" and axial_horizontal and bore_d > 2.0:
            _bore_r = bore_d / 2.0
            # Profile segs are contour-simplified; thread/notch
            # depiction strokes survive in the thin-stroke set.
            _face_segs = _view_segs_mm(face_v, mm_per_pt) + \
                _thin_segs_in_view(face_v, parsed, mm_per_pt)
            _elev_thin = [
                (s[0], s[1] - radial_extent / 2.0,
                 s[2], s[3] - radial_extent / 2.0)
                for s in _thin_segs_in_view(elev_v, parsed,
                                            mm_per_pt)]
            for _rec in bound:
                if _rec.get("kind") != "keyway_callout":
                    continue
                _kw_w = _rec.get("width_mm") or _rec.get("value_mm")
                _kw_d = _rec.get("depth_mm")
                if not (isinstance(_kw_w, (int, float))
                        and isinstance(_kw_d, (int, float))
                        and 0.5 < float(_kw_w) < bore_d
                        and 0.2 < float(_kw_d) < _bore_r):
                    continue
                _kw_w, _kw_d = float(_kw_w), float(_kw_d)
                _tops = {conv: hub_keyway_top_radius(
                    bore_d, _kw_w, _kw_d, conv)
                    for conv in ("chord", "centreline")}
                # Elevation floor lines at a candidate floor radius.
                _floors = []
                for _s in esegs:
                    if abs(_s[1] - _s[3]) > 0.2:
                        continue
                    _len = abs(_s[2] - _s[0])
                    if _len < max(8.0, 2.0 * _kw_w):
                        continue
                    for _conv, _top in _tops.items():
                        if abs(abs(_s[1]) - _top) <= 0.45:
                            _floors.append((
                                _conv, _top, 1 if _s[1] > 0 else -1,
                                min(_s[0], _s[2]), max(_s[0], _s[2])))
                            break
                # One convention must explain every floor line.
                _convs = {f[0] for f in _floors}
                if len(_convs) != 1:
                    continue
                _conv = _convs.pop()
                _top = _tops[_conv]
                # Face notch corroboration per side: a segment of
                # length ~width whose midpoint sits at the floor
                # radius on that side.
                _notch_sides = set()
                for _s in _face_segs:
                    _len = math.hypot(_s[2] - _s[0], _s[3] - _s[1])
                    if abs(_len - _kw_w) > 0.6:
                        continue
                    _mx = (_s[0] + _s[2]) / 2.0 - fcx
                    _my = (_s[1] + _s[3]) / 2.0 - fcy
                    if abs(abs(_my) - _top) <= 0.6 \
                            and abs(_mx) <= _kw_w:
                        _notch_sides.add(1 if _my > 0 else -1)
                # Merge floor intervals per side; interval must lie
                # in a hub band (bore wall present, OD above floor).
                _intervals: Dict[int, List[List[float]]] = {}
                for _c, _t, _side, _a0, _a1 in _floors:
                    _intervals.setdefault(_side, []).append([_a0, _a1])
                _cuts = []
                _ok = bool(_intervals)
                for _side, _ivs in _intervals.items():
                    if _side not in _notch_sides:
                        _ok = False
                        break
                    _ivs.sort()
                    _merged = [_ivs[0]]
                    for _iv in _ivs[1:]:
                        if _iv[0] <= _merged[-1][1] + 0.5:
                            _merged[-1][1] = max(_merged[-1][1], _iv[1])
                        else:
                            _merged.append(_iv)
                    for _a0, _a1 in _merged:
                        _mid = 0.5 * (_a0 + _a1)
                        _band = next((b for b in bands
                                      if b["x0"] - 0.3 <= _mid
                                      <= b["x1"] + 0.3), None)
                        if _band is None \
                                or _band["r_in"] > _bore_r + 0.35 \
                                or _band["r_out"] < _top + 1.0:
                            _ok = False
                            break
                        # Snap ends to part ends / band boundaries.
                        for _end in (0.0, axial_len):
                            if abs(_a0 - _end) <= 1.2:
                                _a0 = _end
                            if abs(_a1 - _end) <= 1.2:
                                _a1 = _end
                        _cuts.append({
                            "width_mm": round(_kw_w, 3),
                            "depth_mm": round(_kw_d, 3),
                            "depth_convention": _conv,
                            "top_radius_mm": round(_top, 3),
                            "bore_diameter_mm": round(bore_d, 3),
                            "t_mm": round(_top + _bore_r, 3),
                            "axial_lo_mm": round(max(0.0, _a0), 3),
                            "axial_hi_mm": round(
                                min(axial_len, _a1), 3),
                            "angle_deg": 90.0 if _side > 0 else -90.0})
                    if not _ok:
                        break
                if _ok and _cuts:
                    hub_keyway_cuts.extend(_cuts)
                    for _cut in _cuts:
                        _ang = math.radians(_cut["angle_deg"])
                        _rmid = (_bore_r + _top) / 2.0
                        hub_features.append({
                            "id": f"keyway_{len(hub_features) + 1}",
                            "feature_type": "hub_keyway",
                            "position_mm": [
                                round(0.5 * (_cut["axial_lo_mm"]
                                             + _cut["axial_hi_mm"])
                                      - axial_len / 2.0, 3),
                                round(_rmid * math.cos(_ang), 3),
                                round(_rmid * math.sin(_ang), 3)],
                            "orientation": [1.0, 0.0, 0.0],
                            "source_view": elev_type,
                            "explicit_or_inferred": "explicit",
                            "params": dict(_cut),
                            "note": (
                                f"Hub keyway {_kw_w:g} wide x "
                                f"{_kw_d:g} deep ({_conv} depth "
                                f"convention, floor radius "
                                f"{_top:g} mm, T={_top + _bore_r:g} "
                                f"mm) over axial "
                                f"{_cut['axial_lo_mm']:g}–"
                                f"{_cut['axial_hi_mm']:g} mm at "
                                f"{_cut['angle_deg']:g}°, from "
                                "elevation floor line + face notch.")})
            for _rec in bound:
                if _rec.get("kind") != "setscrew_callout":
                    continue
                _ss_d = _rec.get("value_mm")
                _ss_q = _rec.get("quantity")
                if not (isinstance(_ss_d, (int, float))
                        and 1.0 < float(_ss_d) < bore_d):
                    continue
                _ss_d = float(_ss_d)
                _max_r = max(b["r_out"] for b in bands)
                # Elevation thread-depiction clusters.
                _pts = []
                for _s in _elev_thin:
                    if math.hypot(_s[2] - _s[0],
                                  _s[3] - _s[1]) >= 2.5:
                        continue
                    _mx = (_s[0] + _s[2]) / 2.0
                    _my = (_s[1] + _s[3]) / 2.0
                    if 0.0 <= _mx <= axial_len \
                            and _bore_r - 2.0 < abs(_my) < _max_r + 1.0:
                        _pts.append((_mx, _my))
                _elev_clusters = []
                for _g in _cluster_points_mm(_pts):
                    if len(_g) < 40:
                        continue
                    _xs = [p[0] for p in _g]
                    _ys = [p[1] for p in _g]
                    _w = max(_xs) - min(_xs)
                    if not (0.5 * _ss_d <= _w <= 1.8 * _ss_d):
                        continue
                    if max(_ys) - min(_ys) < 0.5 * (_max_r - _bore_r):
                        continue
                    if min(_ys) < 0 < max(_ys):
                        continue
                    _elev_clusters.append({
                        "axial_mm": round(
                            0.5 * (min(_xs) + max(_xs)), 3),
                        "side": 1 if min(_ys) > 0 else -1,
                        "count": len(_g)})
                # Face thread-depiction clusters (wall annulus).
                _fpts = []
                for _s in _face_segs:
                    if math.hypot(_s[2] - _s[0],
                                  _s[3] - _s[1]) >= 2.5:
                        continue
                    _mx = (_s[0] + _s[2]) / 2.0 - fcx
                    _my = (_s[1] + _s[3]) / 2.0 - fcy
                    if _bore_r + 1.0 < math.hypot(_mx, _my) \
                            < _max_r + 1.0:
                        _fpts.append((_mx, _my))
                _face_angles = []
                for _g in _cluster_points_mm(_fpts):
                    if len(_g) < 40:
                        continue
                    _xs = [p[0] for p in _g]
                    _ys = [p[1] for p in _g]
                    _cx = 0.5 * (min(_xs) + max(_xs))
                    _cy = 0.5 * (min(_ys) + max(_ys))
                    if math.hypot(_cx, _cy) < _bore_r:
                        continue
                    _ang = math.degrees(math.atan2(_cy, _cx))
                    # Snap to 15° grid only within half a step.
                    _snap = round(_ang / 15.0) * 15.0
                    if abs(_snap - _ang) <= 7.5:
                        _ang = _snap
                    _face_angles.append(round(_ang, 3))
                _qty = int(_ss_q) if isinstance(_ss_q, int) \
                    and _ss_q > 0 else None
                if _qty is None or len(_elev_clusters) != _qty \
                        or len(_face_angles) != _qty:
                    continue
                # Pair by vertical side; each angle used once.
                _used = set()
                _ss_cuts = []
                for _cl in sorted(_elev_clusters,
                                  key=lambda c: c["axial_mm"]):
                    _cand = [a for a in _face_angles
                             if a not in _used
                             and (math.sin(math.radians(a)) > 0.5)
                             == (_cl["side"] > 0)
                             and abs(math.sin(math.radians(a))) > 0.5]
                    if len(_cand) != 1:
                        _ss_cuts = []
                        break
                    _used.add(_cand[0])
                    _band = next((b for b in bands
                                  if b["x0"] - 0.3 <= _cl["axial_mm"]
                                  <= b["x1"] + 0.3), None)
                    if _band is None \
                            or _band["r_in"] > _bore_r + 0.35:
                        _ss_cuts = []
                        break
                    _ss_cuts.append({
                        "diameter_mm": round(_ss_d, 3),
                        "axial_mm": _cl["axial_mm"],
                        "angle_deg": _cand[0],
                        "bore_diameter_mm": round(bore_d, 3),
                        "outer_radius_mm": round(
                            _band["r_out"], 3),
                        "kind": "setscrew"})
                if len(_ss_cuts) == _qty:
                    radial_hole_cuts.extend(_ss_cuts)
                    for _cut in _ss_cuts:
                        _ang = math.radians(_cut["angle_deg"])
                        hub_features.append({
                            "id": f"setscrew_{sum(1 for f in hub_features if f['feature_type'] == 'setscrew_hole') + 1}",
                            "feature_type": "setscrew_hole",
                            "position_mm": [
                                round(_cut["axial_mm"]
                                      - axial_len / 2.0, 3),
                                0.0, 0.0],
                            "orientation": [
                                0.0, round(math.cos(_ang), 4),
                                round(math.sin(_ang), 4)],
                            "source_view": elev_type,
                            "explicit_or_inferred": "explicit",
                            "params": {
                                "diameter_mm": _cut["diameter_mm"],
                                "axial_mm": _cut["axial_mm"],
                                "angle_deg": _cut["angle_deg"],
                                "depth_mm": round(
                                    _cut["outer_radius_mm"]
                                    - _bore_r, 3)},
                            "note": (
                                f"Setscrew radial hole "
                                f"Ø{_ss_d:g} mm (thread major; "
                                "thread form not modeled) at axial "
                                f"{_cut['axial_mm']:g} mm, "
                                f"{_cut['angle_deg']:g}°, through "
                                "hub wall to bore, from thread-"
                                "depiction clusters in elevation + "
                                "face views.")})
        # Build spec: revolve bands + optional flange profile boss +
        # bolt-hole cuts through the flange band.
        orient = [1.0, 0.0, 0.0] if axis == "X" else [0.0, 0.0, 1.0]
        if axis == "X":
            env = {"length_mm": round(axial_len, 3),
                   "width_mm": round(face_w, 3), "height_mm": round(face_h, 3)}
            spec_dims = (round(axial_len, 3), round(face_w, 3), round(face_h, 3))
        else:
            env = {"length_mm": round(face_w, 3),
                   "width_mm": round(face_h, 3),
                   "height_mm": round(axial_len, 3)}
            spec_dims = (round(face_w, 3), round(face_h, 3), round(axial_len, 3))
        features_meta: List[Dict[str, Any]] = [{
            "id": "outer_envelope", "feature_type": "outer_envelope",
            "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
            "source_view": elev_type, "explicit_or_inferred": "explicit",
            "params": env}]
        segs_out = []
        for i, band in enumerate(bands):
            seg = dict(band)
            if band in flange_bands:
                others = [b["r_out"] for b in bands if b not in flange_bands]
                if others:
                    seg["r_out"] = round(min(others), 3)
                    seg.pop("r_out0", None)
                    seg.pop("r_out1", None)
            segs_out.append(seg)
            if band in flange_bands:
                continue
            # A strongly tapered band surface is conical, not a
            # cylinder at the max/min diameter: record start/end
            # diameters instead of claiming a cylindrical OD/ID
            # feature verification would (correctly) fail.  Small
            # chamfer tapers keep the cylindrical claim.
            _step_params: Dict[str, Any] = {
                "length_mm": round(band["x1"] - band["x0"], 3),
                "axial_length_mm": round(band["x1"] - band["x0"], 3),
                "axial_start_mm": band["x0"],
                "axial_end_mm": band["x1"]}
            _out_rs = [float(band[k]) for k in ("r_out", "r_out0", "r_out1")
                       if band.get(k)]
            if max(_out_rs) - min(_out_rs) > max(0.4, 0.01 * max(_out_rs)):
                _step_params["outer_diameter_start_mm"] = round(
                    2.0 * float(band.get("r_out0", band["r_out"])), 3)
                _step_params["outer_diameter_end_mm"] = round(
                    2.0 * float(band.get("r_out1", band["r_out"])), 3)
            else:
                _step_params["outer_diameter_mm"] = round(
                    2.0 * max(_out_rs), 3)
            _in_rs = [float(band[k]) for k in ("r_in", "r_in0", "r_in1")
                      if band.get(k)]
            if _in_rs and max(_in_rs) - min(_in_rs) > max(
                    0.4, 0.01 * max(_in_rs)):
                _step_params["inner_diameter_start_mm"] = round(
                    2.0 * float(band.get("r_in0", band["r_in"])), 3)
                _step_params["inner_diameter_end_mm"] = round(
                    2.0 * float(band.get("r_in1", band["r_in"])), 3)
            elif _in_rs:
                _step_params["inner_diameter_mm"] = round(
                    2.0 * min(_in_rs), 3)
            features_meta.append({
                "id": f"step_{i + 1}", "feature_type": "stepped_segment",
                "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
                "source_view": elev_type, "explicit_or_inferred": "explicit",
                "params": _step_params})
        # Phase 26: contiguous bands at one OD are one physical
        # cylinder; depiction slices (jaw/thread inner lines) must
        # not fragment it into step features whose individual
        # lengths no solid face can match. Merge same-OD contiguous
        # step features (revolve segments keep the inner profile).
        _merged_steps: List[Dict[str, Any]] = []
        for _f in features_meta:
            _pr = _f.get("params") or {}
            if (_merged_steps
                    and _f.get("feature_type") == "stepped_segment"
                    and _merged_steps[-1].get("feature_type")
                    == "stepped_segment"
                    and isinstance(_pr.get("outer_diameter_mm"),
                                   (int, float))
                    and abs(float(_pr["outer_diameter_mm"])
                            - float((_merged_steps[-1].get("params")
                                     or {}).get(
                                         "outer_diameter_mm") or -1))
                    <= 0.12
                    and abs(float(_pr.get("axial_start_mm") or 0)
                            - float((_merged_steps[-1].get("params")
                                     or {}).get("axial_end_mm") or 0))
                    <= 0.25):
                _mp = _merged_steps[-1]["params"]
                _mp["axial_end_mm"] = _pr.get("axial_end_mm")
                _mp["length_mm"] = round(
                    float(_mp["axial_end_mm"])
                    - float(_mp["axial_start_mm"]), 3)
                _mp["axial_length_mm"] = _mp["length_mm"]
                _ins = [float(v) for v in (
                    _mp.get("inner_diameter_mm"),
                    _pr.get("inner_diameter_mm"))
                    if isinstance(v, (int, float))]
                if _ins:
                    _mp["inner_diameter_mm"] = round(min(_ins), 3)
                continue
            _merged_steps.append(_f)
        features_meta = _merged_steps
        # Tapered (bushing) bore: inner radius varies strongly over
        # most of the axial length.  It is modeled as the conical
        # section profile, but it is not a cylindrical bore at the
        # smallest end-view circle, and no plain bore diameter is
        # dimensioned — record it as a tapered bore and block
        # VERIFIED on the undimensioned bore fit instead of letting
        # feature verification fail a cylindrical-bore claim.
        _bore_dias = [2.0 * float(b[k]) for b in bands
                      for k in ("r_in", "r_in0", "r_in1") if b.get(k)]
        # A stepped bore (discrete counterbore diameters) is not a
        # taper: taper evidence is diagonal taper keys over most
        # of the length, or a gradual walk of many distinct bore
        # diameters across slices (section profile of a conical
        # bore sliced into cylindrical bands).
        _taper_axial = sum(
            float(b["x1"]) - float(b["x0"]) for b in bands
            if any(b.get(k) and abs(float(b[k]) - float(b["r_in"])) > 0.2
                   for k in ("r_in0", "r_in1")))
        _band_bore_dias = [2.0 * float(b["r_in"]) for b in bands]
        _bore_range = (max(_bore_dias) - min(_bore_dias)
                       if _bore_dias else 0.0)
        _jumps = [abs(b - a) for a, b in zip(
            _band_bore_dias, _band_bore_dias[1:])]
        _gradual_walk = (
            len({round(d, 2) for d in _band_bore_dias}) >= 6
            and _bore_range > 0
            and (not _jumps or max(_jumps) <= 0.35 * _bore_range))
        if _bore_dias and _bore_range > max(
                1.0, 0.02 * bore_d) and (
                _taper_axial > 0.5 * axial_len or _gradual_walk):
            features_meta.append({
                "id": "central_bore", "feature_type": "tapered_bore",
                "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
                "source_view": face_type,
                "explicit_or_inferred": "explicit",
                "params": {
                    "diameter_start_mm": round(min(_bore_dias), 3),
                    "diameter_end_mm": round(max(_bore_dias), 3),
                    "depth_mm": round(axial_len, 3),
                    "evidence": ("inner section profile tapers "
                                 f"Ø{min(_bore_dias):g}–"
                                 f"Ø{max(_bore_dias):g} mm over the "
                                 "axial length")}})
            notes.append(
                f"Tapered bore modeled from the {elev_type} section "
                f"profile (Ø{min(_bore_dias):g}–Ø{max(_bore_dias):g} mm "
                f"over {axial_len:g} mm); no plain bore diameter / "
                "bushing fit is dimensioned — confirm bore taper and "
                "fit before VERIFIED.")
        else:
            features_meta.append({
                "id": "central_bore", "feature_type": "central_bore",
                "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
                "source_view": face_type, "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": bore_d,
                           "depth_mm": round(axial_len, 3)}})
        features_meta.extend(thread_features)
        features_meta.extend(chamfer_features)
        features_meta.extend(hex_features)
        features_meta.extend(hub_features)

        def plane_at(a_pos: float) -> Dict[str, Any]:
            c = round(a_pos - axial_len / 2.0, 3)
            if axis == "X":
                return {"kind": "face", "plane": "YZ", "offset": 0.0,
                        "origin": [c, 0, 0], "normal": [1, 0, 0],
                        "x_dir": [0, 1, 0]}
            return {"kind": "face", "plane": "XY", "offset": 0.0,
                    "origin": [0, 0, c], "normal": [0, 0, 1],
                    "x_dir": [1, 0, 0]}

        ops: List[Dict[str, Any]] = []
        # Hex prism cuts: outer hex = six flat cuts trimming the
        # corner/truncation cylinder over the band extent; hex bore
        # = hex prism cut over the band extent.
        for _hi, _hm in enumerate(hex_models):
            _band = _hm["band"]
            _flats = _hm["flats"]
            if _hm["kind"] == "outer":
                _radial_h = _hm["corner_diameter_mm"] / 2.0 \
                    - _flats / 2.0 + 1.0
                for _k in range(6):
                    _ang_deg = _hm["base_angle_deg"] + 60.0 * _k
                    _ang = math.radians(_ang_deg)
                    _dist = _flats / 2.0 + _radial_h / 2.0
                    ops.append({
                        "id": f"hex_flat_{_hi + 1}_{_k + 1}",
                        "name": f"Hex flat {_flats:g} mm across flats",
                        "op_type": "extrude_cut",
                        "sketch_plane": plane_at(_band["x0"]),
                        "entities": [{
                            "id": f"hex_flat_{_hi + 1}_{_k + 1}_e",
                            "kind": "rect",
                            "cx": round(_dist * math.cos(_ang), 3),
                            "cy": round(_dist * math.sin(_ang), 3),
                            "w": round(_radial_h, 3),
                            "h": round(_flats * 1.3, 3),
                            "angle_deg": round(_ang_deg, 3)}],
                        "constraints": [],
                        "params": {"depth": round(
                            _band["x1"] - _band["x0"], 3),
                            "direction": "+", "both": False}})
            else:
                _r = _flats / (2.0 * math.cos(math.radians(30.0)))
                _pts = [(round(_r * math.cos(math.radians(
                             _hm["base_angle_deg"] + 30.0 + 60.0 * _k)), 3),
                         round(_r * math.sin(math.radians(
                             _hm["base_angle_deg"] + 30.0 + 60.0 * _k)), 3))
                        for _k in range(6)]
                _a0 = _band["x0"] - (1.0 if _band["x0"] <= 0.01 else 0.0)
                _depth = (_band["x1"] - _band["x0"]
                          + (1.0 if _band["x0"] <= 0.01 else 0.0)
                          + (1.0 if _band["x1"] >= axial_len - 0.01
                             else 0.0))
                ops.append({
                    "id": f"hex_bore_{_hi + 1}",
                    "name": f"Hex bore {_flats:g} mm across flats",
                    "op_type": "extrude_cut",
                    "sketch_plane": plane_at(_a0),
                    "entities": [{
                        "id": f"hex_bore_{_hi + 1}_e{_k}",
                        "kind": "line",
                        "x1": _pts[_k][0], "y1": _pts[_k][1],
                        "x2": _pts[(_k + 1) % 6][0],
                        "y2": _pts[(_k + 1) % 6][1]}
                        for _k in range(6)],
                    "constraints": [],
                    "params": {"depth": round(_depth, 3),
                               "direction": "+", "both": False}})
        # Threaded blind holes at a determined end, explicit depth.
        for _ts in thread_ops_spec:
            if _ts["end"] == "start":
                _plane, _dir = plane_at(-1.0), "+"
            else:
                _plane, _dir = plane_at(axial_len + 1.0), "-"
            ops.append({
                "id": _ts["id"], "name": _ts["name"],
                "op_type": "extrude_cut",
                "sketch_plane": _plane,
                "entities": [{"id": f"{_ts['id']}_c", "kind": "circle",
                              "cx": 0.0, "cy": 0.0,
                              "r": round(_ts["tap_mm"] / 2.0, 3)}],
                "constraints": [],
                "params": {"depth": round(_ts["depth_mm"] + 1.0, 3),
                           "direction": _dir, "both": False}})
        if profile is not None and flange_band is not None:
            ox, oy = profile["origin"]
            pts = [(round(x + ox - fcx, 3), round(y + oy - fcy, 3))
                   for x, y in profile["polygon"]]
            ops.append({
                "id": "flange_profile", "name": "Square flange profile",
                "op_type": "extrude_boss",
                "sketch_plane": plane_at(flange_band["x0"]),
                "entities": [{"id": f"flange_profile_e{i}", "kind": "line",
                              "x1": pts[i][0], "y1": pts[i][1],
                              "x2": pts[(i + 1) % len(pts)][0],
                              "y2": pts[(i + 1) % len(pts)][1]}
                             for i in range(len(pts))],
                "constraints": [],
                "params": {"depth": round(flange_band["x1"] - flange_band["x0"], 3),
                           "direction": "+", "both": False}})
            features_meta.append({
                "id": "flange_profile", "feature_type": "flange_profile",
                "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
                "source_view": face_type, "explicit_or_inferred": "explicit",
                "params": {"length_mm": round(profile["length"], 3),
                           "width_mm": round(profile["width"], 3),
                           "thickness_mm": round(
                               flange_band["x1"] - flange_band["x0"], 3)}})
            # Bore must cut the flange boss too (added after revolve).
            ops.append({
                "id": "flange_bore", "name": f"Bore Ø{bore_d:g} mm",
                "op_type": "extrude_cut",
                "sketch_plane": plane_at(flange_band["x0"] - 1.0),
                "entities": [{"id": "flange_bore_c", "kind": "circle",
                              "cx": 0.0, "cy": 0.0,
                              "r": round(bore_d / 2.0, 3)}],
                "constraints": [],
                "params": {"depth": round(
                    flange_band["x1"] - flange_band["x0"] + 2.0, 3),
                    "direction": "+", "both": False}})
        if bolt_info:
            flange_c = 0.5 * axial_len
            bolt_band = flange_band or max(bands, key=lambda b: b["r_out"])
            flange_c = 0.5 * (bolt_band["x0"] + bolt_band["x1"]) - axial_len / 2.0
            features_meta.append({
                "id": "bolt_circle_pcd", "feature_type": "bolt_circle",
                "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
                "source_view": face_type, "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": bolt_info["pcd"],
                           "pcd_mm": bolt_info["pcd"],
                           "count": bolt_info["count"],
                           "hole_diameter_mm": bolt_info["diameter"],
                           "angle_deg": round(360.0 / bolt_info["count"], 3)}})
            if bolt_info.get("counterbore_diameter") and pad_evidence:
                # Boss pads, not counterbores: modeled as bosses
                # over the proven protrusion intervals; bolt holes
                # cut through pads + plate explicitly below.
                _pad_d = bolt_info["counterbore_diameter"]
                features_meta.append({
                    "id": "bolt_pads", "feature_type": "boss_pad",
                    "position_mm": [0.0, 0.0, 0.0],
                    "orientation": orient,
                    "source_view": elev_type,
                    "explicit_or_inferred": "explicit",
                    "params": {
                        "diameter_mm": _pad_d,
                        "pcd_mm": bolt_info["pcd"],
                        "depth_mm": round(
                            pad_evidence["axial_intervals_mm"][0][1]
                            - pad_evidence["axial_intervals_mm"][0][0],
                            3),
                        "count": bolt_info["count"]},
                    "note": pad_evidence["evidence"] + "."})
                for i, (hx, hy) in enumerate(bolt_info["centres"]):
                    for _pi, (_lo, _hi) in enumerate(
                            pad_evidence["axial_intervals_mm"]):
                        ops.append({
                            "id": f"bolt_pad_{i + 1}_{_pi + 1}",
                            "name": f"Bolt pad Ø{_pad_d:g} mm",
                            "op_type": "extrude_boss",
                            "sketch_plane": plane_at(_lo),
                            "entities": [{
                                "id": f"bolt_pad_{i + 1}_{_pi + 1}_c",
                                "kind": "circle", "cx": hx, "cy": hy,
                                "r": round(_pad_d / 2.0, 3)}],
                            "constraints": [],
                            "params": {"depth": round(_hi - _lo, 3),
                                       "direction": "+",
                                       "both": False}})
                    ops.append({
                        "id": f"bolt_hole_{i + 1}",
                        "name": (f"Bolt hole "
                                 f"Ø{bolt_info['diameter']:g} mm"),
                        "op_type": "extrude_cut",
                        "sketch_plane": plane_at(-1.0),
                        "entities": [{
                            "id": f"bolt_hole_{i + 1}_c",
                            "kind": "circle", "cx": hx, "cy": hy,
                            "r": round(bolt_info["diameter"] / 2.0,
                                       3)}],
                        "constraints": [],
                        "params": {"depth": round(axial_len + 2.0, 3),
                                   "direction": "+",
                                   "both": False}})
            elif bolt_info.get("counterbore_diameter"):
                notes.append(
                    f"{bolt_info['count']} bolt hole(s) Ø{bolt_info['diameter']:g} mm "
                    f"on P.C.D. {bolt_info['pcd']:g} mm each draw a concentric "
                    f"Ø{bolt_info['counterbore_diameter']:g} mm circle "
                    "(counterbore/chamfer depiction) whose depth and face "
                    "side are not determined — confirm counterbore depth "
                    "before VERIFIED.")
            for i, (hx, hy) in enumerate(bolt_info["centres"]):
                pos = [round(flange_c, 3), hx, hy] if axis == "X" else \
                    [hx, hy, round(flange_c, 3)]
                features_meta.append({
                    "id": f"bolt_hole_{i + 1}", "feature_type": "through_hole",
                    "position_mm": pos, "orientation": orient,
                    "source_view": face_type,
                    "explicit_or_inferred": "explicit",
                    "params": {"diameter_mm": bolt_info["diameter"],
                               "depth_mm": round(
                                   axial_len if pad_evidence else
                                   bolt_band["x1"] - bolt_band["x0"], 3)}})
                if profile is not None:
                    ops.append({
                        "id": f"bolt_hole_{i + 1}",
                        "name": f"Bolt hole Ø{bolt_info['diameter']:g} mm",
                        "op_type": "extrude_cut",
                        "sketch_plane": plane_at(bolt_band["x0"] - 1.0),
                        "entities": [{"id": f"bolt_hole_{i + 1}_c",
                                      "kind": "circle", "cx": hx, "cy": hy,
                                      "r": round(bolt_info["diameter"] / 2.0, 3)}],
                        "constraints": [],
                        "params": {"depth": round(
                            bolt_band["x1"] - bolt_band["x0"] + 2.0, 3),
                            "direction": "+", "both": False}})
        if plate_pair is not None:
            features_meta.append({
                "id": "plate_web", "feature_type": "plate_web",
                "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
                "source_view": elev_type,
                "explicit_or_inferred": "explicit",
                "params": {
                    "thickness_mm": plate_pair["label_mm"],
                    "axial_start_mm": plate_pair["level_lo_mm"],
                    "axial_end_mm": plate_pair["level_hi_mm"],
                    "protrusion_lo_mm":
                        plate_pair["protrusion_lo_mm"],
                    "protrusion_hi_mm":
                        plate_pair["protrusion_hi_mm"]},
                "note": (f"Plate {plate_pair['label_mm']:g} mm thick "
                         f"between companion-elevation shoulder "
                         f"levels {plate_pair['level_lo_mm']:g}–"
                         f"{plate_pair['level_hi_mm']:g} mm.")})
        spec = ParametricModelSpec(
            part_type="multiview_feature_graph",
            part_name=(f"Turned Adapter (Ø{max_od:g}×{axial_len:g} mm, "
                       f"{len(bands)} steps)"),
            units="mm", projection=projection,
            length=spec_dims[0], width=spec_dims[1], height=spec_dims[2],
            outer_diameter=round(max_od, 3), inner_diameter=bore_d,
            hole_pattern_type="none", hole_pattern_count=0,
            operations=ops,
            feature_graph={
                "source": "vector_pdf_turned_adapter",
                "revolve_axis": axis,
                "revolve_segments": segs_out,
                **({"bolt_patterns": [{
                    "count": bolt_info["count"], "pcd_mm": bolt_info["pcd"],
                    "hole_diameter_mm": bolt_info["diameter"],
                    "phase_deg": bolt_info["phase_deg"]}]}
                   if bolt_info and profile is None
                   and not pad_evidence else {}),
                "concentric_circles_assigned_mm": {
                    f"{d:g}": why for d, why in sorted(assigned.items())},
                **({"elevation_step_evidence":
                    _sanitize_step_evidence(step_evidence)}
                   if step_evidence else {}),
                **({"spurious_circles_ignored_mm": spurious_dias,
                    "spurious_circle_evidence": (
                        "diameter exceeds end-view extent; not a drawn "
                        "feature of this view")} if spurious_dias else {}),
                **({"thread_unmodeled_questions": thread_questions}
                   if thread_questions else {}),
                **({"hub_keyway_cuts": hub_keyway_cuts}
                   if hub_keyway_cuts else {}),
                **({"radial_hole_cuts": radial_hole_cuts}
                   if radial_hole_cuts else {}),
                **({"hex_prisms": [{
                    "kind": m["kind"],
                    "across_flats_mm": m["flats"],
                    "corner_diameter_mm": m["corner_diameter_mm"],
                    "truncation_diameter_mm":
                        m["truncation_diameter_mm"],
                    "axial_start_mm": m["band"]["x0"],
                    "axial_end_mm": m["band"]["x1"],
                    "source_view": m["view_type"]}
                    for m in hex_models]} if hex_models else {}),
            },
        )
        missing_info.extend(notes)
        return spec, features_meta

    # End-view coupling fallback: segmenter-flagged circular end
    # view(s) (circular_face/end_view_likely, single outer depiction
    # circle) + a flagged elevation whose radial extent is the end
    # diameter.  The plain turned path needs >=2 concentric circles;
    # a coupling whose shaft hole is a symbolic variant (d1/d2) has
    # none.  Build the OD x length revolve with the bore diameter
    # evidenced by elevation circles + a bound dimension, and ask
    # precisely about the variant, hex socket, set-screw threads
    # and slit/flexure lines instead of guessing them.
    for face_type in ("top", "detail", "side", "front"):
        face_v = views_by_type.get(face_type)
        if face_v is None or not face_v.get("end_view_likely") \
                or not face_v.get("circular_face"):
            continue
        face_w, face_h = face_v["w"] * mm_per_pt, face_v["h"] * mm_per_pt
        if abs(face_w - face_h) > max(1.5, face_w * 0.08):
            continue
        face_extent = 0.5 * (face_w + face_h)
        circ_dia = float(face_v["circular_face"]["diameter_pt"]) * mm_per_pt
        if circ_dia < 0.85 * face_extent:
            continue
        # The segmenter's circular-face flag also fires on polygonal
        # faces (hex insert end view, octagon cage plate) whose
        # circumscribed circle it reports.  A polygonal outer
        # profile, or non-concentric face holes this fallback cannot
        # model (rod/bolt holes), is plate/hex evidence, not a
        # coupling: reject instead of building a plain revolve that
        # silently drops those features.
        if _polygonal_face_evidence(face_v, mm_per_pt, face_extent):
            continue
        if any(c["diameter"] >= 1.5
               and math.hypot(c["cx"] - face_w / 2.0,
                              c["cy"] - face_h / 2.0)
               > max(1.5, face_extent * 0.06)
               for c in _view_circles_mm(face_v, mm_per_pt)):
            continue
        for elev_type in ("side", "front", "top"):
            elev_v = views_by_type.get(elev_type)
            if elev_v is None or elev_v is face_v \
                    or not elev_v.get("is_elevation"):
                continue
            elev_w = elev_v["w"] * mm_per_pt
            elev_h = elev_v["h"] * mm_per_pt
            if abs(elev_h - face_extent) <= max(1.2, face_extent * 0.04):
                axial_len, radial, axial_horizontal = elev_w, elev_h, True
            elif abs(elev_w - face_extent) <= max(1.2, face_extent * 0.04):
                axial_len, radial, axial_horizontal = elev_h, elev_w, False
            else:
                continue
            if axial_len < 1.5 or axial_len > 6.0 * face_extent:
                continue
            if _contradicting_axial_view(views_by_type, face_v, elev_v,
                                         face_extent, axial_len,
                                         mm_per_pt):
                continue
            od = snap_dia(round(radial, 3))
            axial_len = round(_snap_to_label(
                axial_len, _label_values(parsed), tol=0.35), 3)
            # Bore evidence: identical elevation circles whose
            # diameter is also a bound dimension.
            elev_circles = _view_circles_mm(elev_v, mm_per_pt)
            bore_d = None
            for c in elev_circles:
                d = round(c["diameter"], 3)
                if 1.0 < d < od - 2.0 and any(
                        abs(d - float(b["value_mm"])) <= 0.15
                        for b in bound
                        if isinstance(b.get("value_mm"), (int, float))):
                    bore_d = snap_dia(d)
                    break
            symbolic = [b for b in bound
                        if str(b.get("kind") or "").startswith("symbolic")]
            if bore_d is None:
                continue
            # Axial bands from elevation shoulder lines.
            bounds_a = [0.0, axial_len]
            inner_lines = 0
            for x1, y1, x2, y2 in _view_segs_mm(elev_v, mm_per_pt):
                a1, r1 = (x1, y1 - radial / 2.0) if axial_horizontal \
                    else (y1, x1 - radial / 2.0)
                a2, r2 = (x2, y2 - radial / 2.0) if axial_horizontal \
                    else (y2, x2 - radial / 2.0)
                if abs(a1 - a2) < 0.2 and abs(r2 - r1) > 0.2 * radial:
                    if 0.75 < a1 < axial_len - 0.75:
                        bounds_a.append(round(a1, 3))
                if abs(r1 - r2) < 0.2 and abs(a2 - a1) > 0.25 * axial_len \
                        and bore_d / 2.0 + 0.4 < abs(r1) < od / 2.0 - 0.4:
                    inner_lines += 1
            bounds_a = sorted({round(b, 3) for b in
                               _cluster_vals(bounds_a, tol=0.6)})
            _labels = _label_values(parsed)
            bounds_a = [0.0] + [
                round(_snap_to_label(
                    b, _labels + [axial_len - v for v in _labels],
                    tol=0.35), 3)
                for b in bounds_a if 0.75 < b < axial_len - 0.75] \
                + [axial_len]
            bounds_a = sorted(set(bounds_a))
            bands = [{"x0": a0, "x1": a1, "r_out": round(od / 2.0, 3),
                      "r_in": round(bore_d / 2.0, 3)}
                     for a0, a1 in zip(bounds_a, bounds_a[1:])
                     if a1 - a0 >= 0.5]
            if not bands:
                continue
            axis = {"top": "Z", "detail": "Z", "side": "X",
                    "front": "Y"}[face_type]
            orient = {"X": [1.0, 0.0, 0.0], "Y": [0.0, 1.0, 0.0],
                      "Z": [0.0, 0.0, 1.0]}[axis]
            if axis == "X":
                env = {"length_mm": axial_len, "width_mm": od,
                       "height_mm": od}
                spec_dims = (axial_len, od, od)
            elif axis == "Y":
                env = {"length_mm": od, "width_mm": axial_len,
                       "height_mm": od}
                spec_dims = (od, axial_len, od)
            else:
                env = {"length_mm": od, "width_mm": od,
                       "height_mm": axial_len}
                spec_dims = (od, od, axial_len)
            notes = []
            covered_texts: List[str] = []
            if symbolic:
                covered_texts += [str(b.get("text") or "")
                                  for b in symbolic]
                notes.append(
                    "Shaft hole diameter is symbolic (d1/d2 variant "
                    f"table); modeled Ø{bore_d:g} mm from the drawn "
                    f"Ø{bore_d:g} mm elevation circles and bound "
                    "dimension — select the d1/d2 variant row to "
                    "confirm shaft hole diameters and tolerances "
                    "before VERIFIED.")
            for b in bound:
                if b.get("kind") == "hex_callout":
                    covered_texts.append(str(b.get("text") or ""))
                    notes.append(
                        f"Hexagonal socket {float(b['value_mm']):g} mm "
                        "not modeled — confirm socket position and "
                        "depth before VERIFIED.")
                elif b.get("kind") in ("tolerance_callout",) \
                        or (b.get("kind") == "reference_dimension"
                            and not isinstance(b.get("value_mm"),
                                               (int, float))):
                    covered_texts.append(str(b.get("text") or ""))
            thread_questions = []
            for rec in bound:
                if rec.get("kind") != "thread_callout":
                    continue
                pt = _parse_thread_callout(rec)
                if pt is None or pt["designation"] in thread_questions:
                    continue
                thread_questions.append(pt["designation"])
                notes.append(
                    f"{pt['quantity']}x thread {pt['designation']} "
                    "set-screw holes not modeled — confirm threaded "
                    "hole positions and depth before VERIFIED.")
            if inner_lines:
                notes.append(
                    "Elevation inner slit/flexure lines inside the "
                    "outer diameter are not modeled — confirm slit/"
                    "flexure geometry before VERIFIED.")
            features_meta = [{
                "id": "outer_envelope", "feature_type": "outer_envelope",
                "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
                "source_view": elev_type,
                "explicit_or_inferred": "explicit", "params": env}]
            for i, band in enumerate(bands):
                features_meta.append({
                    "id": f"step_{i + 1}",
                    "feature_type": "stepped_segment",
                    "position_mm": [0.0, 0.0, 0.0],
                    "orientation": orient, "source_view": elev_type,
                    "explicit_or_inferred": "explicit",
                    "params": {"outer_diameter_mm": od,
                               "inner_diameter_mm": bore_d,
                               "length_mm": round(band["x1"] - band["x0"], 3),
                               "axial_length_mm": round(
                                   band["x1"] - band["x0"], 3),
                               "axial_start_mm": band["x0"],
                               "axial_end_mm": band["x1"]}})
            features_meta.append({
                "id": "central_bore", "feature_type": "central_bore",
                "position_mm": [0.0, 0.0, 0.0], "orientation": orient,
                "source_view": face_type,
                "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": bore_d,
                           "depth_mm": axial_len}})
            # End chamfer from elevation profile corners / bound dim.
            chamfer = next((float(b["value_mm"]) for b in bound
                            if isinstance(b.get("value_mm"), (int, float))
                            and 0.2 < float(b["value_mm"]) <= 1.0), None)
            if chamfer is not None:
                features_meta.append({
                    "id": "chamfer_ends", "feature_type": "chamfer",
                    "source_view": elev_type,
                    "explicit_or_inferred": "explicit",
                    "params": {"size_mm": chamfer}})
            spec = ParametricModelSpec(
                part_type="multiview_feature_graph",
                part_name=(f"Coupling (Ø{od:g}×{axial_len:g} mm, "
                           f"bore Ø{bore_d:g})"),
                units="mm", projection=projection,
                length=spec_dims[0], width=spec_dims[1],
                height=spec_dims[2],
                outer_diameter=od, inner_diameter=bore_d,
                hole_pattern_type="none", hole_pattern_count=0,
                operations=[],
                feature_graph={
                    "source": "vector_pdf_turned_adapter",
                    "revolve_axis": axis,
                    "revolve_segments": bands,
                    "end_view_evidence": {
                        "face_view": face_type,
                        "circular_face_diameter_mm": round(circ_dia, 3),
                        "elevation_view": elev_type},
                    **({"thread_unmodeled_questions": thread_questions}
                       if thread_questions else {}),
                    **({"bound_question_texts": covered_texts}
                       if covered_texts else {}),
                },
            )
            missing_info.extend(notes)
            return spec, features_meta
    return None


def _try_build_pillow_block(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """General Detector H: Pillow-block bearing housing (base plate + arch upright + axial bore + 2× base holes + optional oil hole)."""
    top_v = views_by_type.get("top")
    front_v = views_by_type.get("front")
    if not top_v or not front_v:
        return None
    f_circs = list(front_v.get("circles") or [])
    t_circs = list(top_v.get("circles") or [])
    if len(f_circs) != 1 or len(t_circs) < 2:
        return None
    L_mm = round(front_v["w"] * mm_per_pt, 3)
    H_mm = round(front_v["h"] * mm_per_pt, 3)
    W_mm = round(top_v["h"] * mm_per_pt, 3)
    if abs(top_v["w"] * mm_per_pt - L_mm) > max(1.0, L_mm * 0.03):
        return None
    bore = f_circs[0]
    bore_d = round(bore["diameter"] * mm_per_pt, 3)
    # Bore must sit roughly centered in X and elevated above base in Front view
    fx0, fy0, fx1, fy1 = front_v["bbox"]
    bx_off = abs((bore["cx"] - front_v["cx"]) * mm_per_pt)
    if bx_off > max(1.5, L_mm * 0.04):
        return None
    bore_z = round((fy1 - bore["cy"]) * mm_per_pt, 3)
    arch_r = round(H_mm - bore_z, 3)
    if arch_r <= bore_d * 0.5 + 1.0 or arch_r >= L_mm * 0.45:
        return None
    # Snap arch_r to explicit R leader if present
    leaders = parsed.get("leader_callouts") or []
    r_lds = [lc for lc in leaders if lc["kind"] == "fillet_radius" and abs(float(lc["value_mm"]) - arch_r) <= 0.6]
    if r_lds:
        arch_r = round(float(r_lds[0]["value_mm"]), 3)
    # Find base thickness from Front H levels matching a vertical linear dim
    # (Use h_lvls[1:] because semicircular arch tops have no flat horizontal line at H_mm!)
    h_lvls, _ = _view_hv_levels(front_v, mm_per_pt)
    base_t = None
    for lv in h_lvls[1:]:
        if 2.0 <= lv < bore_z - bore_d * 0.3:
            ld_bt = _match_linear_dim(parsed.get("linear_dims") or [], lv, view_type="front", axis="V", tol_mm=0.35)
            if ld_bt:
                base_t = round(float(ld_bt["value_mm"]), 3)
                break
    if base_t is None:
        return None
    # Snap L, W, bore_z to matching linear dims
    ld_l = _match_linear_dim(parsed.get("linear_dims") or [], L_mm, view_type="front", axis="H", tol_mm=0.3)
    if ld_l:
        L_mm = round(float(ld_l["value_mm"]), 3)
    ld_w = _match_linear_dim(parsed.get("linear_dims") or [], W_mm, view_type="top", axis="V", tol_mm=0.3)
    if ld_w:
        W_mm = round(float(ld_w["value_mm"]), 3)
    ld_bz = _match_linear_dim(parsed.get("linear_dims") or [], bore_z, view_type="front", axis="V", tol_mm=0.3)
    if ld_bz:
        bore_z = round(float(ld_bz["value_mm"]), 3)
    # Separate symmetric base holes from optional center oil hole in Top view
    oil_circs = [c for c in t_circs if abs((c["cx"] - top_v["cx"]) * mm_per_pt) <= 1.0 and abs((c["cy"] - top_v["cy"]) * mm_per_pt) <= 1.0]
    base_circs = [c for c in t_circs if c not in oil_circs]
    if len(base_circs) < 2:
        return None

    # Build genuine editable profile polygon in XZ plane (base + arch upright) extruded along Y=W_mm!
    n_arc = 28
    poly_xz: List[List[float]] = [
        [-L_mm / 2.0, -H_mm / 2.0],
        [L_mm / 2.0, -H_mm / 2.0],
        [L_mm / 2.0, -H_mm / 2.0 + base_t],
        [arch_r, -H_mm / 2.0 + base_t],
    ]
    z_bc = -H_mm / 2.0 + bore_z
    for i in range(n_arc + 1):
        ang = math.pi * i / n_arc
        poly_xz.append([round(arch_r * math.cos(ang), 4), round(z_bc + arch_r * math.sin(ang), 4)])
    poly_xz.extend([
        [-arch_r, -H_mm / 2.0 + base_t],
        [-L_mm / 2.0, -H_mm / 2.0 + base_t],
    ])
    # Cut horizontal axial bore as a GENUINE circular extrude_cut op (creates a true GeomAbs_Cylinder
    # face in OpenCASCADE instead of 36 flat polygon facets — keeps CHECK_E exact at 0.000 mm!).
    ops: List[Dict[str, Any]] = [
        {
            "id": "axial_bore",
            "name": f"Axial Bore Ø{bore_d:g} mm",
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "XZ", "offset": 0.0, "origin": [0, 0, 0], "normal": [0, -1, 0], "x_dir": [1, 0, 0]},
            "entities": [{"id": "pb_bore", "kind": "circle", "cx": 0.0, "cy": z_bc, "r": round(bore_d / 2.0, 3)}],
            "constraints": [],
            "params": {"depth": W_mm + 4.0, "direction": "+", "both": True},
        }
    ]
    features_meta: List[Dict[str, Any]] = [
        {
            "id": "outer_envelope",
            "feature_type": "outer_envelope",
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": L_mm, "width_mm": W_mm, "height_mm": H_mm},
        },
        {
            "id": "arch_radius",
            "feature_type": "fillet",
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"radius_mm": arch_r},
        },
        {
            "id": "axial_bore",
            "feature_type": "central_bore",
            "position_mm": [0.0, round(-W_mm / 2.0, 3), z_bc],
            "orientation": [0.0, 1.0, 0.0],
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": bore_d, "depth_mm": W_mm},
        },
    ]
    # Note: cad_engine custom_profile uses Plane.XZ (normal = -Y), so extruded solid spans Y ∈ [-W_mm, 0]!
    for hi, c in enumerate(base_circs):
        hd = round(c["diameter"] * mm_per_pt, 3)
        hx = round((c["cx"] - top_v["cx"]) * mm_per_pt, 3)
        hy = round((top_v["cy"] - c["cy"]) * mm_per_pt - W_mm / 2.0, 3)
        ops.append({
            "id": f"base_hole_{hi + 1}",
            "name": f"Base Mounting Hole Ø{hd:g} mm",
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": round(-H_mm / 2.0 + base_t + 2.0, 3), "origin": [0, 0, round(-H_mm / 2.0 + base_t + 2.0, 3)], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "entities": [{"id": f"pbh_{hi}", "kind": "circle", "cx": hx, "cy": hy, "r": round(hd / 2.0, 3)}],
            "constraints": [],
            "params": {"depth": base_t + 6.0, "direction": "-", "both": False},
        })
        features_meta.append({
            "id": f"base_hole_{hi + 1}",
            "feature_type": "through_hole",
            "position_mm": [hx, hy, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "top",
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": hd, "depth_mm": base_t},
        })
    for oi, c in enumerate(oil_circs):
        od = round(c["diameter"] * mm_per_pt, 3)
        ox = round((c["cx"] - top_v["cx"]) * mm_per_pt, 3)
        oy = round((top_v["cy"] - c["cy"]) * mm_per_pt - W_mm / 2.0, 3)
        oil_depth = round(arch_r - bore_d / 2.0 + 3.0, 3)
        ops.append({
            "id": f"oil_hole_{oi + 1}",
            "name": f"Oil Hole Ø{od:g} mm",
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": round(H_mm / 2.0 + 2.0, 3), "origin": [0, 0, round(H_mm / 2.0 + 2.0, 3)], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "entities": [{"id": f"pbo_{oi}", "kind": "circle", "cx": ox, "cy": oy, "r": round(od / 2.0, 3)}],
            "constraints": [],
            "params": {"depth": oil_depth + 2.0, "direction": "-", "both": False},
        })
        features_meta.append({
            "id": f"oil_hole_{oi + 1}",
            "feature_type": "through_hole",
            "position_mm": [ox, oy, H_mm / 2.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "top",
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": od, "depth_mm": oil_depth},
        })

    spec = ParametricModelSpec(
        part_type="custom_profile",
        part_name=f"Pillow Block ({L_mm:g}×{W_mm:g}×{H_mm:g} mm, Ø{bore_d:g})",
        units="mm",
        projection=projection,
        length=L_mm,
        width=H_mm,
        height=W_mm,
        profile_polygon=poly_xz,
        hole_pattern_type="none",
        hole_pattern_count=0,
        operations=ops,
    )
    return spec, features_meta


def _try_build_clevis(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """General Detector I: U-fork clevis block (front/section U-slot + side cross-pin hole + optional base blind/thru hole)."""
    front_v = views_by_type.get("front")
    side_v = views_by_type.get("side")
    if not front_v or not side_v:
        return None
    if list(front_v.get("circles") or []) or len(side_v.get("circles") or []) != 1:
        return None
    W_mm = round(front_v["w"] * mm_per_pt, 3)
    H_mm = round(front_v["h"] * mm_per_pt, 3)
    D_mm = round(side_v["w"] * mm_per_pt, 3)
    if abs(side_v["h"] * mm_per_pt - H_mm) > max(1.0, H_mm * 0.03):
        return None
    # Detect symmetric interior U-slot walls in front_v vertical levels
    h_lvls, v_lvls = _view_hv_levels(front_v, mm_per_pt)
    if len(v_lvls) < 4 or len(h_lvls) < 3:
        return None
    # Candidate inner slot wall pairs symmetric around W_mm/2
    slot_pair = None
    for i in range(1, len(v_lvls) - 1):
        for j in range(i + 1, len(v_lvls) - 1):
            xl, xr = v_lvls[i], v_lvls[j]
            if abs((xl) - (W_mm - xr)) <= 0.8 and (xr - xl) >= W_mm * 0.20 and (xr - xl) <= W_mm * 0.75:
                # Prefer widest symmetric inner slot that matches a front H linear dim!
                if _match_linear_dim(parsed.get("linear_dims") or [], xr - xl, view_type="front", axis="H", tol_mm=0.35):
                    slot_pair = (xl, xr)
                    break
        if slot_pair:
            break
    if slot_pair is None:
        return None
    slot_w = round(slot_pair[1] - slot_pair[0], 3)
    # Slot floor height (measured bottom-up in mm) matching a front V linear dim (slot_depth = H - floor_z)!
    floor_z = None
    for lv in h_lvls[1:-1]:
        if 3.0 <= lv <= H_mm * 0.75:
            if _match_linear_dim(parsed.get("linear_dims") or [], H_mm - lv, view_type="front", axis="V", tol_mm=0.35):
                floor_z = round(lv, 3)
                break
    if floor_z is None:
        return None
    ear_t = round((W_mm - slot_w) / 2.0, 3)
    # U-fork profile in XZ plane centered at (0, 0)
    poly_xz = [
        [-W_mm / 2.0, -H_mm / 2.0],
        [W_mm / 2.0, -H_mm / 2.0],
        [W_mm / 2.0, H_mm / 2.0],
        [W_mm / 2.0 - ear_t, H_mm / 2.0],
        [W_mm / 2.0 - ear_t, -H_mm / 2.0 + floor_z],
        [-W_mm / 2.0 + ear_t, -H_mm / 2.0 + floor_z],
        [-W_mm / 2.0 + ear_t, H_mm / 2.0],
        [-W_mm / 2.0, H_mm / 2.0],
    ]
    # Cross-pin circle from side_v (cuts along X through both ears!).
    # Note: cad_engine custom_profile uses Plane.XZ (normal = -Y), so extruded solid spans Y ∈ [-D_mm, 0]!
    pin = side_v["circles"][0]
    pin_d = round(pin["diameter"] * mm_per_pt, 3)
    pin_y = round((pin["cx"] - side_v["cx"]) * mm_per_pt - D_mm / 2.0, 3)
    pin_z = round((side_v["cy"] - pin["cy"]) * mm_per_pt, 3)
    ops: List[Dict[str, Any]] = [
        {
            "id": "cross_pin_hole",
            "name": f"Cross-Pin Hole Ø{pin_d:g} mm",
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "YZ", "offset": 0.0, "origin": [0, 0, 0], "normal": [1, 0, 0], "x_dir": [0, 1, 0]},
            "entities": [{"id": "cp_c", "kind": "circle", "cx": pin_y, "cy": pin_z, "r": round(pin_d / 2.0, 3)}],
            "constraints": [],
            "params": {"depth": W_mm + 4.0, "direction": "+", "both": True},
        }
    ]
    features_meta: List[Dict[str, Any]] = [
        {
            "id": "outer_envelope",
            "feature_type": "outer_envelope",
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": W_mm, "width_mm": D_mm, "height_mm": H_mm},
        },
        {
            "id": "cross_pin_hole",
            "feature_type": "through_hole",
            "position_mm": [0.0, pin_y, pin_z],
            "orientation": [1.0, 0.0, 0.0],
            "source_view": "side",
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": pin_d, "depth_mm": W_mm},
        },
    ]
    # Optional bottom vertical hole (blind or thru) from front/section diameter leader!
    leaders = parsed.get("leader_callouts") or []
    bot_lds = [lc for lc in leaders if lc["kind"] == "diameter" and lc.get("view_type") in ("front", "section")]
    if bot_lds:
        bd_mm = round(float(bot_lds[0]["value_mm"]), 3)
        # Check for explicit blind depth dim strictly < floor_z (e.g. 18 mm on 20 mm floor!)
        b_depth = None
        for ld in (parsed.get("linear_dims") or []):
            if ld.get("view_type") in ("front", "section") and ld.get("axis") == "V":
                v = float(ld["value_mm"])
                if 2.0 <= v < floor_z - 0.5:
                    b_depth = round(v, 3)
                    break
        cut_d = b_depth if b_depth is not None else (floor_z + 4.0)
        ops.append({
            "id": "base_center_hole",
            "name": f"Base Hole Ø{bd_mm:g} mm" + (f" (depth {b_depth:g} mm)" if b_depth is not None else " (THRU)"),
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": round(-H_mm / 2.0 - 0.5, 3), "origin": [0, 0, round(-H_mm / 2.0 - 0.5, 3)], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "entities": [{"id": "bch_c", "kind": "circle", "cx": 0.0, "cy": round(-D_mm / 2.0, 3), "r": round(bd_mm / 2.0, 3)}],
            "constraints": [],
            "params": {"depth": cut_d + 0.5, "direction": "+", "both": False},
        })
        features_meta.append({
            "id": "base_center_hole",
            "feature_type": "blind_hole" if b_depth is not None else "through_hole",
            "position_mm": [0.0, round(-D_mm / 2.0, 3), round(-H_mm / 2.0, 3)],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": bd_mm, "depth_mm": b_depth if b_depth is not None else floor_z},
        })

    spec = ParametricModelSpec(
        part_type="custom_profile",
        part_name=f"Clevis ({W_mm:g}×{D_mm:g}×{H_mm:g} mm, slot {slot_w:g})",
        units="mm",
        projection=projection,
        length=W_mm,
        width=H_mm,
        height=D_mm,
        profile_polygon=poly_xz,
        hole_pattern_type="none",
        hole_pattern_count=0,
        operations=ops,
    )
    return spec, features_meta


def _try_build_vertical_clevis(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Turned-stem clevis: two tall elevations, cross-pin circle in one,
    symmetric fork slot in the other, overall/pin/slot dimensions.

    Stem is a Z-axis revolve (diameter = elevation width); fork slot
    and cross-pin hole are cuts.  A thread designation plus a short
    axial dimension in the circle view evidences a blind tapped bore
    in the stem end (modeled at major diameter, thread recorded).
    """
    import re as _re_cl
    views = [v for k, v in views_by_type.items()
             if v is not None and k in ("top", "front", "side", "detail")]
    tall = [v for v in views if v["h"] > 2.2 * v["w"]]
    if len(tall) < 2:
        return None
    circle_v = slot_v = None
    for v in tall:
        if v.get("circles"):
            circle_v = v
        else:
            slot_v = v
    if circle_v is None or slot_v is None:
        return None
    h_mm = circle_v["h"] * mm_per_pt
    if abs(slot_v["h"] * mm_per_pt - h_mm) > max(1.0, h_mm * 0.05):
        return None
    stem_d = round(circle_v["w"] * mm_per_pt, 3)
    if abs(slot_v["w"] * mm_per_pt - stem_d) > max(0.6, stem_d * 0.1):
        return None
    circles = _view_circles_mm(circle_v, mm_per_pt)
    centred = [c for c in circles
               if abs(c["cx"] - stem_d / 2.0) <= max(0.6, stem_d * 0.1)
               and 1.0 <= c["diameter"] < stem_d]
    if not centred:
        return None
    pin = min(centred, key=lambda c: c["diameter"])
    pin_d = round(pin["diameter"], 3)
    pin_z_from_bottom = pin["cy"]
    # Symmetric slot walls in the companion elevation.
    _h_lvls, v_lvls = _view_hv_levels(slot_v, mm_per_pt)
    slot_w = None
    for xl in v_lvls:
        for xr in v_lvls:
            if xr <= xl:
                continue
            if abs(xl - (stem_d - xr)) <= 0.6 and 0.15 * stem_d <= xr - xl <= 0.8 * stem_d:
                slot_w = round(xr - xl, 3)
    if slot_w is None:
        return None
    linear = parsed.get("linear_dims") or []
    v_dims = [float(d["value_mm"]) for d in linear if d.get("axis") == "V"]
    overall = None
    for v in v_dims:
        if abs(v - h_mm) <= max(0.6, h_mm * 0.03):
            overall = round(v, 3)
    if overall is None:
        return None
    stem_d = round(min([float(d["value_mm"]) for d in linear
                        if abs(float(d["value_mm"]) - stem_d) <= 0.3]
                       or [stem_d]), 3)
    pin_pos = None
    for v in v_dims:
        if abs(v - pin_z_from_bottom) <= 0.6 and v < overall - pin_d:
            pin_pos = round(v, 3)
    if pin_pos is None:
        pin_pos = round(pin_z_from_bottom, 3)
    slot_depth = None
    for d in linear:
        v = float(d["value_mm"])
        if d.get("axis") == "V" and overall * 0.25 <= v <= overall * 0.8 \
                and abs(v - pin_pos) > 1.0:
            slot_depth = round(v, 3)
    if slot_depth is None or pin_pos < overall - slot_depth:
        return None
    # Blind tapped bore in stem end: thread text + short axial dim.
    texts = [str(r.get("text") if isinstance(r, dict) else r)
             for r in (parsed.get("remaining_callouts") or [])]
    thread_m = None
    for txt in texts:
        m = _re_cl.search(r"\bM(\d+(?:\.\d+)?)\b", txt.upper())
        if m and float(m.group(1)) < stem_d:
            thread_m = float(m.group(1))
            break
    bore_depth = None
    if thread_m is not None:
        for v in v_dims:
            if 2.0 <= v <= overall * 0.4 and abs(v - pin_pos) > 1.0 \
                    and abs(v - slot_depth) > 1.0:
                bore_depth = round(v, 3)
                break
    leaders = parsed.get("leader_callouts") or []
    chamfer_size = 0.5
    for b in parsed.get("_bound_callouts") or []:
        if b.get("kind") == "tolerance_dimension" \
                and isinstance(b.get("nominal"), (int, float)) \
                and float(b["nominal"]) < 1.0:
            chamfer_size = round(float(b["nominal"])
                                 * (25.4 if parsed.get("unit_used") == "in" else 1.0), 3)
    r_stem = stem_d / 2.0
    r_bore = thread_m / 2.0 if (thread_m and bore_depth) else 0.0
    segs = []
    if bore_depth:
        segs.append({"x0": 0.0, "x1": chamfer_size,
                     "r_out": r_stem, "r_out0": round(r_stem - chamfer_size, 3),
                     "r_out1": r_stem, "r_in": r_bore})
        segs.append({"x0": chamfer_size, "x1": bore_depth,
                     "r_out": r_stem, "r_in": r_bore})
        segs.append({"x0": bore_depth, "x1": overall,
                     "r_out": r_stem, "r_in": 0.0})
    else:
        segs.append({"x0": 0.0, "x1": chamfer_size, "r_out": r_stem,
                     "r_out0": round(r_stem - chamfer_size, 3),
                     "r_out1": r_stem, "r_in": 0.0})
        segs.append({"x0": chamfer_size, "x1": overall,
                     "r_out": r_stem, "r_in": 0.0})
    z_top = overall / 2.0
    pin_z = round(pin_pos - overall / 2.0, 3)
    ops: List[Dict[str, Any]] = [
        {"id": "fork_slot", "name": f"Fork slot {slot_w:g} mm wide",
         "op_type": "extrude_cut",
         "sketch_plane": {"kind": "face", "plane": "XY", "offset": 0.0,
                          "origin": [0, 0, round(z_top - slot_depth, 3)],
                          "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
         "entities": [{"id": "fork_slot_e", "kind": "rect", "cx": 0.0,
                       "cy": 0.0, "w": round(stem_d + 4.0, 3), "h": slot_w}],
         "constraints": [],
         "params": {"depth": round(slot_depth + 2.0, 3),
                    "direction": "+", "both": False}},
        {"id": "cross_pin_hole", "name": f"Cross-pin hole Ø{pin_d:g} mm",
         "op_type": "extrude_cut",
         "sketch_plane": {"kind": "face", "plane": "XZ", "offset": 0.0,
                          "origin": [0, round(r_stem + 2.0, 3), 0],
                          "normal": [0, 1, 0], "x_dir": [1, 0, 0]},
         "entities": [{"id": "cross_pin_hole_c", "kind": "circle",
                       "cx": 0.0, "cy": round(-pin_z, 3), "r": round(pin_d / 2.0, 3)}],  # XZ sketch local Y is -Z
         "constraints": [],
         "params": {"depth": round(stem_d + 4.0, 3),
                    "direction": "-", "both": False}},
    ]
    # Ear-top chamfers (angle callout in the slot elevation).
    for side_s in (-1.0, 1.0):
        ops.append({
            "id": f"ear_chamfer_{'a' if side_s < 0 else 'b'}",
            "name": "Fork ear top chamfer", "op_type": "extrude_cut",
            "sketch_plane": {"kind": "face", "plane": "YZ", "offset": 0.0,
                             "origin": [round(r_stem + 2.0, 3), 0, 0],
                             "normal": [1, 0, 0], "x_dir": [0, 1, 0]},
            "entities": [{"id": f"ear_chamfer_{'a' if side_s < 0 else 'b'}_e",
                          "kind": "rect",
                          "cx": round(side_s * (r_stem + 0.45), 3),
                          "cy": round(z_top + 0.45, 3),
                          "w": 2.4, "h": 4.0,
                          "angle_deg": round(45.0 * side_s, 3)}],
            "constraints": [],
            "params": {"depth": round(stem_d + 4.0, 3),
                       "direction": "-", "both": False}})
    features_meta: List[Dict[str, Any]] = [
        {"id": "outer_envelope", "feature_type": "outer_envelope",
         "position_mm": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 1.0],
         "source_view": "front", "explicit_or_inferred": "explicit",
         "params": {"length_mm": stem_d, "width_mm": stem_d,
                    "height_mm": overall}},
        {"id": "fork_slot", "feature_type": "slot",
         "position_mm": [0.0, 0.0, round(z_top - slot_depth / 2.0, 3)],
         "orientation": [0.0, 0.0, 1.0], "source_view": "side",
         "explicit_or_inferred": "explicit",
         "params": {"width_mm": slot_w, "length_mm": slot_depth,
                    "depth_mm": slot_depth}},
        {"id": "cross_pin_hole", "feature_type": "through_hole",
         "position_mm": [0.0, 0.0, pin_z], "orientation": [0.0, 1.0, 0.0],
         "source_view": "front", "explicit_or_inferred": "explicit",
         "params": {"diameter_mm": pin_d, "depth_mm": stem_d,
                    "height_mm": pin_pos}},
    ]
    if bore_depth and thread_m:
        features_meta.append({
            "id": "stem_tapped_bore", "feature_type": "blind_hole",
            "position_mm": [0.0, 0.0, round(-z_top + bore_depth / 2.0, 3)],
            "orientation": [0.0, 0.0, 1.0], "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": thread_m, "depth_mm": bore_depth}})
    for lc in leaders:
        if lc["kind"] == "angle":
            features_meta.append({
                "id": f"chamfer_angle_{len(features_meta)}",
                "feature_type": "chamfer",
                "position_mm": [0.0, 0.0, 0.0],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": lc.get("view_type") or "side",
                "explicit_or_inferred": "explicit",
                "params": {"size_mm": chamfer_size,
                           "angle_deg": round(float(lc["value_mm"]), 3)}})
        elif lc["kind"] == "fillet_radius":
            features_meta.append({
                "id": f"slot_fillet_{len(features_meta)}",
                "feature_type": "fillet",
                "position_mm": [0.0, 0.0, 0.0],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": lc.get("view_type") or "side",
                "explicit_or_inferred": "explicit",
                "params": {"radius_mm": round(float(lc["value_mm"]), 3)}})
    spec = ParametricModelSpec(
        part_type="multiview_feature_graph",
        part_name=(f"Clevis (Ø{stem_d:g}×{overall:g} mm, slot {slot_w:g}, "
                   f"pin Ø{pin_d:g})"),
        units="mm", projection=projection,
        length=stem_d, width=stem_d, height=overall,
        outer_diameter=stem_d,
        inner_diameter=thread_m or 0.0,
        hole_pattern_type="none", hole_pattern_count=0,
        operations=ops,
        feature_graph={
            "source": "vector_pdf_vertical_clevis",
            "revolve_axis": "Z",
            "revolve_segments": segs,
            **({"thread_callouts_not_modeled": [
                f"Thread M{thread_m:g} not modeled; blind bore modeled "
                f"at major diameter Ø{thread_m:g} mm, depth "
                f"{bore_depth:g} mm."]} if bore_depth and thread_m else {}),
        },
    )
    return spec, features_meta


def _detect_interior_slots_from_view(
    view: Dict[str, Any],
    mm_per_pt: float,
    existing_circles: List[Dict[str, float]],
) -> List[Dict[str, float]]:
    """Detect closed interior obround/rectangular slot loops inside a Top view (excluding known circles & outer border)."""
    tx0, ty0, tx1, ty1 = view["bbox"]
    segs = list(view.get("segs") or [])
    if len(segs) < 4:
        return []
    # Gather strictly interior non-circle segments
    def _near_circle(x1: float, y1: float, x2: float, y2: float) -> bool:
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        for c in existing_circles:
            if abs(math.hypot(mx - c["cx"], my - c["cy"]) - c["radius"]) <= 0.8:
                return True
        return False

    inner: List[Tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in segs:
        if _near_circle(x1, y1, x2, y2):
            continue
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        if (mx - tx0) * mm_per_pt > 1.0 and (tx1 - mx) * mm_per_pt > 1.0 and (my - ty0) * mm_per_pt > 1.0 and (ty1 - my) * mm_per_pt > 1.0:
            inner.append((x1, y1, x2, y2))
    if len(inner) < 4:
        return []
    # Cluster strictly vertical interior wall pairs with matching Y-ranges -> obround/slot!
    v_lines = [
        (round((0.5 * (x1 + x2) - tx0) * mm_per_pt, 2), round((ty1 - max(y1, y2)) * mm_per_pt, 2), round((ty1 - min(y1, y2)) * mm_per_pt, 2))
        for x1, y1, x2, y2 in inner
        if abs(x1 - x2) < 0.25 and abs(y2 - y1) * mm_per_pt >= 4.0
    ]
    # Deduplicate same (x, y0, y1)
    v_uniq: List[Tuple[float, float, float]] = []
    for vl in v_lines:
        if not any(abs(vl[0] - u[0]) <= 0.3 and abs(vl[1] - u[1]) <= 0.4 and abs(vl[2] - u[2]) <= 0.4 for u in v_uniq):
            v_uniq.append(vl)
    # Match pairs of parallel vertical walls with identical Y-spans (straight slot sides)
    slots: List[Dict[str, float]] = []
    used_v = set()
    for i in range(len(v_uniq)):
        if i in used_v:
            continue
        for j in range(i + 1, len(v_uniq)):
            if j in used_v:
                continue
            x_a, y0_a, y1_a = v_uniq[i]
            x_b, y0_b, y1_b = v_uniq[j]
            span_w = abs(x_b - x_a)
            span_l = y1_a - y0_a
            if abs(y0_a - y0_b) <= 0.5 and abs(y1_a - y1_b) <= 0.5 and 3.0 <= span_w <= 2.0 * span_l + 2.0:
                # Verify there are curved/horizontal end caps near y0_a and y1_a between x_a and x_b!
                x_lo, x_hi = min(x_a, x_b), max(x_a, x_b)
                has_bot = any(
                    x_lo - 0.5 <= (0.5 * (x1 + x2) - tx0) * mm_per_pt <= x_hi + 0.5
                    and abs((ty1 - 0.5 * (y1 + y2)) * mm_per_pt - y0_a) <= span_w * 0.65
                    for x1, y1, x2, y2 in inner
                    if abs(x1 - x2) > 0.25
                )
                has_top = any(
                    x_lo - 0.5 <= (0.5 * (x1 + x2) - tx0) * mm_per_pt <= x_hi + 0.5
                    and abs((ty1 - 0.5 * (y1 + y2)) * mm_per_pt - y1_a) <= span_w * 0.65
                    for x1, y1, x2, y2 in inner
                    if abs(x1 - x2) > 0.25
                )
                if has_bot and has_top:
                    used_v.add(i)
                    used_v.add(j)
                    # Total obround length = span_l (straight side walls) + span_w (two semicircular caps) IF caps bulge past y0/y1!
                    end_ys = [
                        (ty1 - 0.5 * (y1 + y2)) * mm_per_pt
                        for x1, y1, x2, y2 in inner
                        if x_lo - 0.3 <= (0.5 * (x1 + x2) - tx0) * mm_per_pt <= x_hi + 0.3
                        and (y0_a - span_w * 0.7 <= (ty1 - 0.5 * (y1 + y2)) * mm_per_pt <= y1_a + span_w * 0.7)
                    ]
                    tot_y0 = min(end_ys) if end_ys else y0_a
                    tot_y1 = max(end_ys) if end_ys else y1_a
                    slots.append({
                        "cx_mm": round((0.5 * (x_a + x_b)) - (view["w"] * mm_per_pt * 0.5), 3),
                        "cy_mm": round(0.5 * (tot_y0 + tot_y1) - (view["h"] * mm_per_pt * 0.5), 3),
                        "width_mm": round(span_w, 3),
                        "length_mm": round(max(span_l, tot_y1 - tot_y0), 3),
                        "angle_deg": 90.0,
                    })
                    break
    return slots


def _try_build_stepped_block(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """General Detector J: 3-view stepped L-profile block with top/side thru holes and optional thru slots."""
    front_v = views_by_type.get("front")
    top_v = views_by_type.get("top")
    side_v = views_by_type.get("side")
    if not front_v or not top_v or not side_v:
        return None
    if list(front_v.get("circles") or []):
        return None
    # Don't steal thin sheet-metal / L-brackets (which carry thickness or bend fillet leaders!)
    if any(lc["kind"] in ("thickness", "wall_thickness", "floor_thickness", "fillet_radius") for lc in (parsed.get("leader_callouts") or [])):
        return None
    L_mm = round(front_v["w"] * mm_per_pt, 3)
    H_mm = round(front_v["h"] * mm_per_pt, 3)
    W_mm = round(top_v["h"] * mm_per_pt, 3)
    # Ortho alignment: top and front share the x-extent.  A segmented
    # top bbox narrower than the front but sharing one vertical edge
    # with it (and inside its x-range) is a truncated segmentation of
    # the same plan view; hole/slot x positions are recovered from
    # the shared-edge offset instead of rejecting the block.
    top_w_mm = top_v["w"] * mm_per_pt
    top_x_delta = 0.0
    if abs(top_w_mm - L_mm) > max(1.0, L_mm * 0.03):
        _fx0, _fy0, _fx1, _fy1 = front_v["bbox"]
        _tx0, _ty0, _tx1, _ty1 = top_v["bbox"]
        align_tol_pt = max(1.0, L_mm * 0.02) / mm_per_pt
        if top_w_mm >= L_mm \
                or _tx0 < _fx0 - align_tol_pt or _tx1 > _fx1 + align_tol_pt \
                or (abs(_tx0 - _fx0) > align_tol_pt
                    and abs(_tx1 - _fx1) > align_tol_pt):
            return None
        top_x_offset = (_tx0 - _fx0) * mm_per_pt
        top_x_delta = round(top_x_offset - (L_mm - top_w_mm) / 2.0, 3)
        for c in top_v.get("circles") or []:
            local_x = (c["cx"] - _tx0) * mm_per_pt + top_x_offset
            if local_x < -1.0 or local_x > L_mm + 1.0:
                return None
    if abs(side_v["w"] * mm_per_pt - W_mm) > max(1.0, W_mm * 0.03):
        return None
    if abs(side_v["h"] * mm_per_pt - H_mm) > max(1.0, H_mm * 0.03):
        return None
    h_lvls, v_lvls = _view_hv_levels(front_v, mm_per_pt)
    if len(h_lvls) != 3 or len(v_lvls) != 3:
        return None
    step_x = round(v_lvls[1], 3)
    step_h = round(h_lvls[1], 3)
    if not (3.0 <= step_x <= L_mm - 3.0 and 3.0 <= step_h <= H_mm - 3.0):
        return None
    # Determine whether lower step sits on LEFT (x < step_x) or RIGHT (x > step_x) via thick top edge span!
    fx0, fy0, fx1, fy1 = front_v["bbox"]
    top_edges_x = [
        (0.5 * (sx1 + sx2) - fx0) * mm_per_pt
        for sx1, sy1, sx2, sy2 in (front_v.get("segs") or [])
        if abs(sy1 - sy2) < 0.25 and abs(sy1 - fy0) * mm_per_pt <= 0.6 and abs(sx2 - sx1) * mm_per_pt >= 3.0
    ]
    if not top_edges_x:
        return None
    high_on_right = (sum(top_edges_x) / len(top_edges_x)) > step_x
    if high_on_right:
        poly_xz = [
            [-L_mm / 2.0, -H_mm / 2.0],
            [L_mm / 2.0, -H_mm / 2.0],
            [L_mm / 2.0, H_mm / 2.0],
            [-L_mm / 2.0 + step_x, H_mm / 2.0],
            [-L_mm / 2.0 + step_x, -H_mm / 2.0 + step_h],
            [-L_mm / 2.0, -H_mm / 2.0 + step_h],
        ]
    else:
        poly_xz = [
            [-L_mm / 2.0, -H_mm / 2.0],
            [L_mm / 2.0, -H_mm / 2.0],
            [L_mm / 2.0, -H_mm / 2.0 + step_h],
            [-L_mm / 2.0 + step_x, -H_mm / 2.0 + step_h],
            [-L_mm / 2.0 + step_x, H_mm / 2.0],
            [-L_mm / 2.0, H_mm / 2.0],
        ]

    # Snap outer dims to matching linear dims
    ld_l = _match_linear_dim(parsed.get("linear_dims") or [], L_mm, view_type="front", axis="H", tol_mm=0.3)
    if ld_l:
        L_mm = round(float(ld_l["value_mm"]), 3)
    ld_h = _match_linear_dim(parsed.get("linear_dims") or [], H_mm, view_type="front", axis="V", tol_mm=0.3)
    if ld_h:
        H_mm = round(float(ld_h["value_mm"]), 3)

    # Note: cad_engine custom_profile uses Plane.XZ (normal = -Y), so extruded solid spans Y ∈ [-W_mm, 0]!
    ops: List[Dict[str, Any]] = []
    features_meta: List[Dict[str, Any]] = [
        {
            "id": "outer_envelope",
            "feature_type": "outer_envelope",
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": L_mm, "width_mm": W_mm, "height_mm": H_mm},
        }
    ]
    top_circs = list(top_v.get("circles") or [])
    for hi, c in enumerate(top_circs):
        hd = round(c["diameter"] * mm_per_pt, 3)
        hx = round((c["cx"] - top_v["cx"]) * mm_per_pt + top_x_delta, 3)
        hy = round((top_v["cy"] - c["cy"]) * mm_per_pt - W_mm / 2.0, 3)
        ops.append({
            "id": f"top_hole_{hi + 1}",
            "name": f"Vertical Hole Ø{hd:g} mm",
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": round(H_mm / 2.0 + 2.0, 3), "origin": [0, 0, round(H_mm / 2.0 + 2.0, 3)], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "entities": [{"id": f"sth_{hi}", "kind": "circle", "cx": hx, "cy": hy, "r": round(hd / 2.0, 3)}],
            "constraints": [],
            "params": {"depth": H_mm + 6.0, "direction": "-", "both": False},
        })
        features_meta.append({
            "id": f"top_hole_{hi + 1}",
            "feature_type": "through_hole",
            "position_mm": [hx, hy, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "top",
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": hd, "depth_mm": H_mm},
        })
    for hi, c in enumerate(side_v.get("circles") or []):
        hd = round(c["diameter"] * mm_per_pt, 3)
        sy = round((c["cx"] - side_v["cx"]) * mm_per_pt - W_mm / 2.0, 3)
        sz = round((side_v["cy"] - c["cy"]) * mm_per_pt, 3)
        ops.append({
            "id": f"side_hole_{hi + 1}",
            "name": f"Horizontal Cross Hole Ø{hd:g} mm",
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "YZ", "offset": 0.0, "origin": [0, 0, 0], "normal": [1, 0, 0], "x_dir": [0, 1, 0]},
            "entities": [{"id": f"ssh_{hi}", "kind": "circle", "cx": sy, "cy": sz, "r": round(hd / 2.0, 3)}],
            "constraints": [],
            "params": {"depth": L_mm + 4.0, "direction": "+", "both": True},
        })
        features_meta.append({
            "id": f"side_hole_{hi + 1}",
            "feature_type": "through_hole",
            "position_mm": [0.0, sy, sz],
            "orientation": [1.0, 0.0, 0.0],
            "source_view": "side",
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": hd, "depth_mm": L_mm},
        })
    # Detect closed interior through-slots in Top view
    for si, sl in enumerate(_detect_interior_slots_from_view(top_v, mm_per_pt, top_circs)):
        sx = round(sl["cx_mm"] + top_x_delta, 3)
        sy = round(sl["cy_mm"] - W_mm / 2.0, 3)
        ops.append({
            "id": f"top_slot_{si + 1}",
            "name": f"Through Slot ({sl['width_mm']:g}×{sl['length_mm']:g} mm)",
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": round(H_mm / 2.0 + 2.0, 3), "origin": [0, 0, round(H_mm / 2.0 + 2.0, 3)], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "entities": [{"id": f"sl_{si}", "kind": "slot", "cx": sx, "cy": sy, "length": sl["length_mm"], "width": sl["width_mm"], "angle_deg": sl["angle_deg"]}],
            "constraints": [],
            "params": {"depth": H_mm + 6.0, "direction": "-", "both": False},
        })
        features_meta.append({
            "id": f"top_slot_{si + 1}",
            "feature_type": "slot",
            "position_mm": [sx, sy, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "top",
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": sl["length_mm"], "width_mm": sl["width_mm"], "depth_mm": H_mm},
        })

    spec = ParametricModelSpec(
        part_type="custom_profile",
        part_name=f"Stepped Block ({L_mm:g}×{W_mm:g}×{H_mm:g} mm)",
        units="mm",
        projection=projection,
        length=L_mm,
        width=H_mm,
        height=W_mm,
        profile_polygon=poly_xz,
        hole_pattern_type="none",
        hole_pattern_count=0,
        operations=ops,
    )
    return spec, features_meta


# ---------------------------------------------------------------------------
# Phase 12 round 3 (worker I): generic plate/bracket profile builder.
#
# Extrudes the extracted outer profile of the plate face view (rectilinear
# or arc/chamfer-boundary polygon from segmented thick-stroke geometry at
# the calibrated scale) by an explicitly evidenced thickness (companion
# elevation minor extent, thickness/stock callout, or a stock-like linear
# dim matching no face measure), cuts holes from assigned circles
# (distinct centres; diameter cross-checked against leader callouts),
# slots and closed interior loops (window/cutout) when geometry is clear.
# L-brackets: two-leg side/front profile extruded by the companion width.
# Anything unassigned (concentric counterbore steps, companion-view
# circles, unexplained interior edges, unmatched leaders) blocks via
# missing_info instead of being silently dropped; when profile/thickness
# evidence is insufficient it refuses with a specific reason.
# ---------------------------------------------------------------------------

def _view_segs_mm(view: Dict[str, Any], mm_per_pt: float) -> List[Tuple[float, float, float, float]]:
    """View segments in mm, origin at bbox bottom-left, y up."""
    x0, _, _, y1 = view["bbox"]
    return [
        ((sx1 - x0) * mm_per_pt, (y1 - sy1) * mm_per_pt,
         (sx2 - x0) * mm_per_pt, (y1 - sy2) * mm_per_pt)
        for sx1, sy1, sx2, sy2 in (view.get("segs") or [])
    ]


def _view_circles_mm(view: Dict[str, Any], mm_per_pt: float) -> List[Dict[str, float]]:
    x0, _, _, y1 = view["bbox"]
    return [
        {"cx": (c["cx"] - x0) * mm_per_pt, "cy": (y1 - c["cy"]) * mm_per_pt,
         "diameter": c["diameter"] * mm_per_pt, "radius": c["diameter"] * mm_per_pt / 2.0,
         **({"segment_count": c["segment_count"]}
            if isinstance(c.get("segment_count"), (int, float)) else {})}
        for c in (view.get("circles") or [])
    ]


def _poly_signed_area(poly: List[Tuple[float, float]]) -> float:
    return 0.5 * sum(
        poly[i][0] * poly[(i + 1) % len(poly)][1]
        - poly[(i + 1) % len(poly)][0] * poly[i][1]
        for i in range(len(poly))
    )


def _point_in_polygon(pt: Tuple[float, float], poly: List[Tuple[float, float]],
                      tol: float = 0.0) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if tol and _dist_point_seg(pt, (x1, y1), (x2, y2)) <= tol:
            return True
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xin > x:
                inside = not inside
    return inside


def _dist_point_seg(pt: Tuple[float, float], a: Tuple[float, float],
                    b: Tuple[float, float]) -> float:
    px, py = pt
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    if abs(dx) < 1e-12 and abs(dy) < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _simplify_polygon(poly: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Drop duplicate/collinear vertices (arc chains keep their points)."""
    pts: List[Tuple[float, float]] = []
    for p in poly:
        if not pts or math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 0.05:
            pts.append((round(p[0], 3), round(p[1], 3)))
    if len(pts) > 1 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 0.05:
        pts.pop()
    changed = True
    while changed and len(pts) > 3:
        changed = False
        out = []
        for i in range(len(pts)):
            x0, y0 = pts[i - 1]
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % len(pts)]
            cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
            dot = (x1 - x0) * (x2 - x1) + (y1 - y0) * (y2 - y1)
            if abs(cross) <= 0.02 * max(1.0, math.hypot(x1 - x0, y1 - y0)) and dot > 0:
                changed = True
                continue
            out.append(pts[i])
        pts = out
    return pts


def _circular_outer_profile(view: Dict[str, Any],
                            mm_per_pt: float) -> Optional[Dict[str, Any]]:
    """Outer profile of a disc/round face whose boundary is a circle.

    The planar-graph extractor drops circle tessellation, so a round
    face (hub end view, disc plate) has no straight-edged closed
    face.  When the largest detected circle spans the view and is
    centred in it, that circle IS the outer profile; inner circles
    stay available for hole/bore assignment.  A square flange with
    a large bore does not qualify (circle well inside the extent).
    """
    w_mm, h_mm = view["w"] * mm_per_pt, view["h"] * mm_per_pt
    circles = _view_circles_mm(view, mm_per_pt)
    if not circles or min(w_mm, h_mm) < 5.0:
        return None
    outer = max(circles, key=lambda c: c["diameter"])
    dia = outer["diameter"]
    if dia < 0.92 * min(w_mm, h_mm) or dia > 1.04 * max(w_mm, h_mm):
        return None
    if math.hypot(outer["cx"] - w_mm / 2.0,
                  outer["cy"] - h_mm / 2.0) > max(1.0, 0.06 * dia):
        return None
    # A long straight edge across the face is a chord/flat the
    # circle does not describe; leave that profile undetermined.
    for x1, y1, x2, y2 in _view_segs_mm(view, mm_per_pt):
        if math.hypot(x2 - x1, y2 - y1) > 0.75 * dia:
            return None
    r = dia / 2.0
    poly = [(round(r + r * math.cos(2.0 * math.pi * i / 64.0), 3),
             round(r + r * math.sin(2.0 * math.pi * i / 64.0), 3))
            for i in range(64)]
    return {
        "polygon": poly,
        "origin": (round(outer["cx"] - r, 3), round(outer["cy"] - r, 3)),
        "length": round(dia, 3), "width": round(dia, 3),
        "area": round(math.pi * r * r, 3),
        "loops": [], "segs": [],
        "raw_segs": _view_segs_mm(view, mm_per_pt),
        "circles": circles, "gap_corners": [],
        "circular": True, "diameter": round(dia, 3),
    }


def _extract_view_profile(view: Dict[str, Any],
                          mm_per_pt: float) -> Optional[Dict[str, Any]]:
    # Tight snap clustering first (accurate levels); sheets whose
    # stroke coordinates jitter across a wider band only close with
    # a wider cluster diameter, so retry once before giving up.
    prof = _extract_view_profile_once(view, mm_per_pt, 0.3)
    if prof is None:
        prof = _extract_view_profile_once(view, mm_per_pt, 0.6)
    return prof


def _extract_view_profile_once(view: Dict[str, Any], mm_per_pt: float,
                               snap_diam: float) -> Optional[Dict[str, Any]]:
    """Outer closed profile + interior closed loops from view geometry.

    Builds a planar graph from thick-stroke segments (dropping circle
    tessellation and centre lines), closes small corner gaps, prunes
    dangling edges, then enumerates faces by half-edge traversal: the
    unbounded face of the largest component is the outer profile;
    bounded faces of other components are interior loops.
    Returns None when no closed outer profile is determined.
    """
    w_mm = view["w"] * mm_per_pt
    h_mm = view["h"] * mm_per_pt
    circles = _view_circles_mm(view, mm_per_pt)
    segs: List[Tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in _view_segs_mm(view, mm_per_pt):
        length = math.hypot(x2 - x1, y2 - y1)
        # Keep short arc-tessellation chords: a fillet/notch arc is
        # often exported as ~0.5 mm chords, and dropping them leaves
        # a multi-mm gap no leaf bridge may close (gusset notch,
        # extrusion slot fillets).  Circle chords are removed by
        # the tessellation test below, not by length.
        if length < 0.18:
            continue
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        # Circle tessellation chords (ignore bogus circles larger than
        # the view; their circumference coincidentally crosses edges).
        if any(c["diameter"] <= min(w_mm, h_mm) * 1.02
               and abs(math.hypot(mx - c["cx"], my - c["cy"]) - c["radius"]) <= 0.4
               and length <= 0.35 * c["diameter"] + 0.5 for c in circles):
            continue
        is_h = abs(y1 - y2) < 0.25
        is_v = abs(x1 - x2) < 0.25
        # Centre lines: through view centre spanning/reaching the view
        # edge, or through a circle centre extending beyond the circle.
        # "Reaching" includes overshooting the outline: centre lines are
        # drawn past the part edge, so an endpoint beyond the bbox is
        # stronger annotation evidence, not weaker.  (With an exactly
        # trimmed bbox the view centre coincides with the centre line;
        # requiring the endpoint to land within 0.5 mm of the edge kept
        # the overshooting line, which then crossed the outer profile
        # and made it self-intersecting.)
        if is_v and abs(mx - w_mm / 2.0) <= 0.35 and (
                length >= 0.85 * h_mm
                or (length >= 0.25 * h_mm
                    and (min(y1, y2) <= 0.5 or max(y1, y2) >= h_mm - 0.5))):
            continue
        if is_h and abs(my - h_mm / 2.0) <= 0.35 and (
                length >= 0.85 * w_mm
                or (length >= 0.25 * w_mm
                    and (min(x1, x2) <= 0.5 or max(x1, x2) >= w_mm - 0.5))):
            continue
        if (is_h or is_v) and any(
                (abs(my - c["cy"]) <= 0.3 and min(x1, x2) - 0.3 <= c["cx"] <= max(x1, x2) + 0.3
                 or abs(mx - c["cx"]) <= 0.3 and min(y1, y2) - 0.3 <= c["cy"] <= max(y1, y2) + 0.3)
                and max(math.hypot(x1 - c["cx"], y1 - c["cy"]),
                        math.hypot(x2 - c["cx"], y2 - c["cy"])) > c["radius"] + 1.0
                for c in circles):
            continue
        segs.append((x1, y1, x2, y2))
    if len(segs) < 4:
        return _circular_outer_profile(view, mm_per_pt)
    # Dedupe (catalog exports repeat strokes).
    uniq: List[Tuple[float, float, float, float]] = []
    seen = set()
    for s in segs:
        key = tuple(sorted([(round(s[0], 2), round(s[1], 2)),
                            (round(s[2], 2), round(s[3], 2))]))
        if key not in seen:
            seen.add(key)
            uniq.append(s)
    segs = uniq

    # Snap endpoint coordinates into clusters (bounded cluster
    # diameter: chaining on the previous value collapses a dense
    # arc's whole coordinate range into one level).
    def _snap_map(vals: List[float]) -> Dict[float, float]:
        out: Dict[float, float] = {}
        groups: List[List[float]] = []
        for v in sorted(set(round(v, 3) for v in vals)):
            if groups and v - groups[-1][0] <= snap_diam:
                groups[-1].append(v)
            else:
                groups.append([v])
        for g in groups:
            centre = round(sum(g) / len(g), 3)
            for v in g:
                out[v] = centre
        return out

    xs_map = _snap_map([s[0] for s in segs] + [s[2] for s in segs])
    ys_map = _snap_map([s[1] for s in segs] + [s[3] for s in segs])
    snapped = [
        (xs_map[round(s[0], 3)], ys_map[round(s[1], 3)],
         xs_map[round(s[2], 3)], ys_map[round(s[3], 3)])
        for s in segs
    ]
    snapped = [s for s in snapped
               if math.hypot(s[2] - s[0], s[3] - s[1]) >= 0.15]
    if len(snapped) < 4:
        return _circular_outer_profile(view, mm_per_pt)

    nodes: List[Tuple[float, float]] = []
    node_index: Dict[Tuple[float, float], int] = {}

    def _node(p: Tuple[float, float]) -> int:
        key = (round(p[0], 3), round(p[1], 3))
        if key not in node_index:
            node_index[key] = len(nodes)
            nodes.append(key)
        return node_index[key]

    for s in snapped:
        _node((s[0], s[1]))
        _node((s[2], s[3]))
    # HV crossing points become nodes so T/cross junctions split
    # edges.  Indexed by level (short arc chords make the naive
    # O(n^2) scan the profile-extraction bottleneck).
    import bisect as _bisect
    _h_segs = sorted((s for s in snapped if abs(s[1] - s[3]) < 0.25),
                     key=lambda s: s[1])
    _v_segs = sorted((s for s in snapped if abs(s[0] - s[2]) < 0.25),
                     key=lambda s: s[0])
    _v_xs = [s[0] for s in _v_segs]
    for a in _h_segs:
        lo = _bisect.bisect_right(_v_xs, min(a[0], a[2]) + 0.2)
        hi = _bisect.bisect_left(_v_xs, max(a[0], a[2]) - 0.2)
        for b in _v_segs[lo:hi]:
            if min(b[1], b[3]) + 0.2 < a[1] < max(b[1], b[3]) - 0.2:
                _node((b[0], a[1]))

    edges = set()
    _cell = 2.0
    _grid: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
    for p in nodes:
        _grid.setdefault((int(math.floor(p[0] / _cell)),
                          int(math.floor(p[1] / _cell))), []).append(p)
    for s in snapped:
        a_pt, b_pt = (s[0], s[1]), (s[2], s[3])
        on = []
        gx0 = int(math.floor((min(s[0], s[2]) - 0.3) / _cell))
        gx1 = int(math.floor((max(s[0], s[2]) + 0.3) / _cell))
        gy0 = int(math.floor((min(s[1], s[3]) - 0.3) / _cell))
        gy1 = int(math.floor((max(s[1], s[3]) + 0.3) / _cell))
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for p in _grid.get((gx, gy), ()):
                    if _dist_point_seg(p, a_pt, b_pt) <= 0.3:
                        on.append((math.hypot(p[0] - a_pt[0],
                                              p[1] - a_pt[1]), p))
        on.sort()
        chain = [p for _, p in on]
        if not chain or chain[0] != a_pt:
            chain = [a_pt] + chain
        if chain[-1] != b_pt:
            chain = chain + [b_pt]
        for p, q in zip(chain, chain[1:]):
            u, v = _node(p), _node(q)
            if u != v:
                edges.add((min(u, v), max(u, v)))

    def _adjacency(edge_set):
        adj: Dict[int, List[int]] = {}
        for u, v in edge_set:
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)
        return adj

    # Close boundary gaps left by arc chords below the segment filter
    # or bend-region hidden lines: small leaf-leaf gaps directly,
    # collinear leaf pairs along their line, and H/V leaf pairs via
    # their line-intersection corner (recorded as a fillet corner with
    # radius = tangent length, e.g. a bracket bend).
    gap_corners: List[Dict[str, Any]] = []
    for _ in range(3):
        adj = _adjacency(edges)
        leaves = [n for n, nb in adj.items() if len(nb) == 1]
        added = False
        used = set()
        for i, u in enumerate(leaves):
            if u in used:
                continue
            ux, uy = nodes[u]
            u_nb = nodes[adj[u][0]]
            u_h = abs(uy - u_nb[1]) < 0.25
            u_v = abs(ux - u_nb[0]) < 0.25
            best = None  # (distance, v, corner_point or None)
            for v in leaves[i + 1:]:
                if v in used:
                    continue
                vx, vy = nodes[v]
                v_nb = nodes[adj[v][0]]
                v_h = abs(vy - v_nb[1]) < 0.25
                v_v = abs(vx - v_nb[0]) < 0.25
                d = math.hypot(ux - vx, uy - vy)
                corner = None
                if d <= 1.6:
                    pass
                elif abs(ux - vx) <= 0.3 and u_v and v_v \
                        and d <= 0.3 * h_mm:
                    pass  # collinear vertical boundary gap
                elif abs(uy - vy) <= 0.3 and u_h and v_h \
                        and d <= 0.3 * w_mm:
                    pass  # collinear horizontal boundary gap
                elif (u_h and v_v) or (u_v and v_h):
                    corner = (vx, uy) if u_h else (ux, vy)
                    du = math.hypot(ux - corner[0], uy - corner[1])
                    dv = math.hypot(vx - corner[0], vy - corner[1])
                    if du < 0.4 or dv < 0.4 \
                            or abs(du - dv) > max(0.5, 0.25 * max(du, dv)) \
                            or max(du, dv) > 0.3 * min(w_mm, h_mm):
                        continue
                elif d <= 5.0:
                    # Arc-chain tangent gap: incident edges must point
                    # roughly toward the other leaf.
                    def _tangent_ok(leaf, nb, other):
                        ax, ay = leaf[0] - nb[0], leaf[1] - nb[1]
                        bx, by = other[0] - leaf[0], other[1] - leaf[1]
                        na = math.hypot(ax, ay)
                        nb_len = math.hypot(bx, by)
                        return na > 0 and nb_len > 0 and \
                            (ax * bx + ay * by) / (na * nb_len) > 0.3
                    if not (_tangent_ok((ux, uy), u_nb, (vx, vy))
                            and _tangent_ok((vx, vy), v_nb, (ux, uy))):
                        continue
                else:
                    continue
                if best is None or d < best[0]:
                    best = (d, v, corner)
            if best is not None:
                _, v, corner = best
                if corner is None:
                    edges.add((min(u, v), max(u, v)))
                else:
                    cn = _node(corner)
                    edges.add((min(u, cn), max(u, cn)))
                    edges.add((min(v, cn), max(v, cn)))
                    gap_corners.append({
                        "point": corner,
                        "radius": round(0.5 * (
                            math.hypot(ux - corner[0], uy - corner[1])
                            + math.hypot(nodes[v][0] - corner[0],
                                         nodes[v][1] - corner[1])), 3),
                    })
                used.add(u)
                used.add(v)
                added = True
        if not added:
            break
    # Merge aligned components separated by a bend/hidden-line gap
    # (e.g. leg face split into two rectangles by bend tangent lines):
    # same x-extent with a y gap, or same y-extent with an x gap.
    for _ in range(2):
        adj = _adjacency(edges)
        comp_of_tmp: Dict[int, int] = {}
        comps_tmp: List[List[int]] = []
        for start in list(adj):
            if start in comp_of_tmp:
                continue
            stack, comp = [start], []
            comp_of_tmp[start] = len(comps_tmp)
            while stack:
                n = stack.pop()
                comp.append(n)
                for nb in adj[n]:
                    if nb not in comp_of_tmp:
                        comp_of_tmp[nb] = len(comps_tmp)
                        stack.append(nb)
            comps_tmp.append(comp)
        bboxes = []
        for comp in comps_tmp:
            cxs = [nodes[n][0] for n in comp]
            cys = [nodes[n][1] for n in comp]
            bboxes.append((min(cxs), min(cys), max(cxs), max(cys)))
        merged = False
        for i in range(len(comps_tmp)):
            for j in range(i + 1, len(comps_tmp)):
                a, b = bboxes[i], bboxes[j]
                pairs = []
                if abs(a[0] - b[0]) <= 0.4 and abs(a[2] - b[2]) <= 0.4 \
                        and a[2] - a[0] >= 0.7 * w_mm:
                    lo, hi = (a, b) if a[3] <= b[1] else (b, a)
                    if 0 < hi[1] - lo[3] <= 0.25 * h_mm:
                        pairs = [((lo[0], lo[3]), (hi[0], hi[1])),
                                 ((lo[2], lo[3]), (hi[2], hi[1]))]
                elif abs(a[1] - b[1]) <= 0.4 and abs(a[3] - b[3]) <= 0.4 \
                        and a[3] - a[1] >= 0.7 * h_mm:
                    lo, hi = (a, b) if a[2] <= b[0] else (b, a)
                    if 0 < hi[0] - lo[2] <= 0.25 * w_mm:
                        pairs = [((lo[2], lo[1]), (hi[0], hi[1])),
                                 ((lo[2], lo[3]), (hi[0], hi[3]))]
                for p, q in pairs:
                    pn = _node(p)
                    qn = _node(q)
                    if pn != qn and (min(pn, qn), max(pn, qn)) not in edges:
                        edges.add((min(pn, qn), max(pn, qn)))
                        merged = True
        if not merged:
            break
    # Prune dangling edges iteratively.
    while True:
        adj = _adjacency(edges)
        leaves = {n for n, nb in adj.items() if len(nb) <= 1}
        if not leaves:
            break
        new_edges = {(u, v) for u, v in edges if u not in leaves and v not in leaves}
        if len(new_edges) == len(edges):
            break
        edges = new_edges
    if len(edges) < 4:
        return _circular_outer_profile(view, mm_per_pt)
    adj = _adjacency(edges)

    # Components.
    comp_of: Dict[int, int] = {}
    comps: List[List[int]] = []
    for start in list(adj):
        if start in comp_of:
            continue
        stack, comp = [start], []
        comp_of[start] = len(comps)
        while stack:
            n = stack.pop()
            comp.append(n)
            for nb in adj[n]:
                if nb not in comp_of:
                    comp_of[nb] = len(comps)
                    stack.append(nb)
        comps.append(comp)

    # Half-edge face enumeration.
    def _faces() -> List[Tuple[int, List[Tuple[float, float]], float]]:
        directed = [(u, v) for u, v in edges] + [(v, u) for u, v in edges]
        visited = set()
        faces = []
        for d0 in directed:
            if d0 in visited:
                continue
            walk = []
            cur = d0
            for _step in range(len(directed) + 2):
                if cur in visited:
                    break
                visited.add(cur)
                walk.append(cur[0])
                u, v = cur
                nbrs = sorted(
                    adj[v],
                    key=lambda nb: math.atan2(nodes[nb][1] - nodes[v][1],
                                              nodes[nb][0] - nodes[v][0]))
                idx = nbrs.index(u)
                nxt = nbrs[idx - 1]  # predecessor CCW: face kept on left
                cur = (v, nxt)
                if cur == d0:
                    break
            if len(walk) >= 3 and cur == d0:
                poly = [nodes[n] for n in walk]
                faces.append((comp_of[walk[0]], poly, _poly_signed_area(poly)))
        return faces

    faces = _faces()
    # Outer profile: unbounded (negative) face of the component whose
    # bbox is largest; interior loops: bounded faces of other components.
    comp_bbox_area = []
    for comp in comps:
        cxs = [nodes[n][0] for n in comp]
        cys = [nodes[n][1] for n in comp]
        comp_bbox_area.append((max(cxs) - min(cxs)) * (max(cys) - min(cys)))
    outer_comp = max(range(len(comps)), key=lambda i: comp_bbox_area[i])
    neg = [(poly, area) for ci, poly, area in faces if ci == outer_comp and area < -1.0]
    if not neg:
        return _circular_outer_profile(view, mm_per_pt)
    outer_poly, outer_area = min(neg, key=lambda t: t[1])  # most negative
    polygon = _simplify_polygon(list(reversed(outer_poly)))  # CCW
    if len(polygon) < 4:
        return _circular_outer_profile(view, mm_per_pt)
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    origin = (min(xs), min(ys))
    length = max(xs) - min(xs)
    width = max(ys) - min(ys)
    area = abs(_poly_signed_area(polygon))
    if length < 5.0 or width < 5.0 or area < 25.0:
        return _circular_outer_profile(view, mm_per_pt)
    if area / max(length * width, 1e-9) < 0.10:
        return _circular_outer_profile(view, mm_per_pt)
    # Simple-polygon check (non-adjacent edges must not cross).
    def _seg_cross(a, b, c, d):
        def orient(p, q, r):
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
        return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0) \
            and abs(o1) > 1e-9 and abs(o2) > 1e-9 and abs(o3) > 1e-9 and abs(o4) > 1e-9
    n = len(polygon)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _seg_cross(polygon[i], polygon[(i + 1) % n],
                          polygon[j], polygon[(j + 1) % n]):
                return _circular_outer_profile(view, mm_per_pt)
    rel_poly = [(round(x - origin[0], 3), round(y - origin[1], 3)) for x, y in polygon]
    loops = []
    for ci, poly, farea in faces:
        if ci == outer_comp or farea < 4.0:
            continue
        simp = _simplify_polygon(poly)
        if len(simp) < 3:
            continue
        cx = sum(p[0] for p in simp) / len(simp)
        cy = sum(p[1] for p in simp) / len(simp)
        if not _point_in_polygon((cx, cy), polygon, tol=0.3):
            continue
        loops.append({
            "polygon": [(round(x - origin[0], 3), round(y - origin[1], 3)) for x, y in simp],
            "area": round(farea, 3),
        })
    return {
        "polygon": rel_poly,
        "origin": origin,
        "length": round(length, 3),
        "width": round(width, 3),
        "area": round(area, 3),
        "loops": loops,
        "segs": snapped,
        "raw_segs": _view_segs_mm(view, mm_per_pt),
        "circles": circles,
        "gap_corners": [
            {"point": (round(g["point"][0] - origin[0], 3),
                       round(g["point"][1] - origin[1], 3)),
             "radius": g["radius"]}
            for g in gap_corners
        ],
    }


def _detect_slots_both_orientations(view: Dict[str, Any], mm_per_pt: float) -> List[Dict[str, float]]:
    """Interior obround slots (vertical + horizontal), centres rel bbox min."""
    w_mm = view["w"] * mm_per_pt
    h_mm = view["h"] * mm_per_pt
    circles = list(view.get("circles") or [])
    out: List[Dict[str, float]] = []
    for sl in _detect_interior_slots_from_view(view, mm_per_pt, circles):
        out.append({
            "cx": round(sl["cx_mm"] + w_mm / 2.0, 3),
            "cy": round(sl["cy_mm"] + h_mm / 2.0, 3),
            "length": sl["length_mm"], "width": sl["width_mm"], "angle_deg": 90.0,
        })
    x0, y0, x1, y1 = view["bbox"]
    transposed = {
        "bbox": [y0, x0, y1, x1], "w": view["h"], "h": view["w"],
        "cx": view["cy"], "cy": view["cx"],
        "segs": [(sy1, sx1, sy2, sx2) for sx1, sy1, sx2, sy2 in (view.get("segs") or [])],
        "circles": [{**c, "cx": c["cy"], "cy": c["cx"]} for c in circles],
    }
    for sl in _detect_interior_slots_from_view(transposed, mm_per_pt,
                                               list(transposed["circles"])):
        out.append({
            "cx": round(w_mm / 2.0 - sl["cy_mm"], 3),
            "cy": round(h_mm / 2.0 - sl["cx_mm"], 3),
            "length": sl["length_mm"], "width": sl["width_mm"], "angle_deg": 0.0,
        })
    deduped: List[Dict[str, float]] = []
    for sl in out:
        if not any(math.hypot(sl["cx"] - d["cx"], sl["cy"] - d["cy"]) <= 1.0
                   for d in deduped):
            deduped.append(sl)
    return deduped


def _thin_segs_in_view(view: Dict[str, Any], parsed: Dict[str, Any],
                       mm_per_pt: float) -> List[Tuple[float, float, float, float]]:
    """Thin-stroke segments inside a view bbox, mm rel bbox bottom-left.

    Catalog exports draw hole/slot outlines thin while the part
    outline is thick; the segmenter keeps thin strokes sheet-wide
    (dimension lines included), so only segments fully inside the
    view bbox are returned and callers must evidence-match anything
    recovered from them.
    """
    x0, y0, x1, y1 = view["bbox"]
    out = []
    for sx1, sy1, sx2, sy2 in (parsed.get("_thin_segs") or []):
        if min(sx1, sx2) >= x0 - 0.5 and max(sx1, sx2) <= x1 + 0.5 \
                and min(sy1, sy2) >= y0 - 0.5 and max(sy1, sy2) <= y1 + 0.5:
            out.append(((sx1 - x0) * mm_per_pt, (y1 - sy1) * mm_per_pt,
                        (sx2 - x0) * mm_per_pt, (y1 - sy2) * mm_per_pt))
    return out


def _detect_slots_with_thin(view: Dict[str, Any], parsed: Dict[str, Any],
                            mm_per_pt: float) -> List[Dict[str, float]]:
    """Thick-stroke slots plus evidenced thin-stroke slots.

    A thin-stroke slot joins only when its width matches a leader or
    bound dimension value within 0.15 mm (dimension-line artefacts
    inside the view have no such width evidence) and it does not
    overlap an already accepted slot.
    """
    out = _detect_slots_both_orientations(view, mm_per_pt)
    thin_pt = []
    x0, y0, x1, y1 = view["bbox"]
    for s in (parsed.get("_thin_segs") or []):
        if min(s[0], s[2]) >= x0 - 0.5 and max(s[0], s[2]) <= x1 + 0.5 \
                and min(s[1], s[3]) >= y0 - 0.5 and max(s[1], s[3]) <= y1 + 0.5:
            thin_pt.append(s)
    if not thin_pt:
        return out
    evidence = [float(lc["value_mm"]) for lc in (parsed.get("leader_callouts") or [])
                if isinstance(lc.get("value_mm"), (int, float))]
    evidence += [float(b["value_mm"]) for b in (parsed.get("_bound_callouts") or [])
                 if isinstance(b.get("value_mm"), (int, float))]
    thin_view = dict(view)
    thin_view["segs"] = thin_pt
    thin_mm = _thin_segs_in_view(view, {"_thin_segs": thin_pt}, mm_per_pt)

    def _walls_exist(sl):
        # Two parallel straight walls at the slot width offsets,
        # spanning a real straight section (rejects end-cap line
        # pairs misread as a perpendicular slot).
        need = max(2.5, 0.4 * (sl["length"] - sl["width"]))
        for off in (-sl["width"] / 2.0, sl["width"] / 2.0):
            found = False
            for x1, y1, x2, y2 in thin_mm:
                if sl["angle_deg"] == 0:
                    if abs(y1 - y2) <= 0.3 and abs(0.5 * (y1 + y2)
                            - (sl["cy"] + off)) <= 0.35 \
                            and abs(x2 - x1) >= need \
                            and min(x1, x2) <= sl["cx"] <= max(x1, x2):
                        found = True
                else:
                    if abs(x1 - x2) <= 0.3 and abs(0.5 * (x1 + x2)
                            - (sl["cx"] + off)) <= 0.35 \
                            and abs(y2 - y1) >= need \
                            and min(y1, y2) <= sl["cy"] <= max(y1, y2):
                        found = True
            if not found:
                return False
        return True

    cands = [sl for sl in _detect_slots_both_orientations(thin_view, mm_per_pt)
             if any(abs(sl["width"] - ev) <= 0.15 for ev in evidence)
             and _walls_exist(sl)]
    # Prefer the narrowest evidenced width first: merged outlines
    # spanning two real slots are wider and overlap both.
    for sl in sorted(cands, key=lambda s: (s["width"], s["length"])):
        def _bbox(s):
            hl = (s["length"] if s["angle_deg"] == 0 else s["width"]) / 2.0
            hw = (s["width"] if s["angle_deg"] == 0 else s["length"]) / 2.0
            return (s["cx"] - hl, s["cy"] - hw, s["cx"] + hl, s["cy"] + hw)
        a = _bbox(sl)
        overlap = False
        for d in out:
            b = _bbox(d)
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            if ox > 0.5 * min(a[2] - a[0], b[2] - b[0]) \
                    and oy > 0.5 * min(a[3] - a[1], b[3] - b[1]):
                overlap = True
                break
        if not overlap:
            out.append(sl)
    return out


def _profile_long_diagonal_frac(profile: Dict[str, Any]) -> float:
    """Fraction of perimeter in long diagonal edges (isometric views)."""
    poly = profile["polygon"]
    perim = 0.0
    long_diag = 0.0
    thresh = 0.15 * min(profile["length"], profile["width"])
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        edge = math.hypot(x2 - x1, y2 - y1)
        perim += edge
        if abs(x2 - x1) > 0.4 and abs(y2 - y1) > 0.4 and edge > thresh:
            long_diag += edge
    return long_diag / perim if perim else 0.0


def _valid_interior_slot(sl: Dict[str, float], profile: Dict[str, Any]) -> bool:
    """Reject slot-detector false positives (panel/bend/web lines)."""
    length, width = profile["length"], profile["width"]
    if sl["width"] < 2.0 or sl["width"] > 0.6 * sl["length"]:
        return False
    if sl["width"] > 0.45 * min(length, width):
        return False
    if sl["angle_deg"] == 0:
        x0, x1 = sl["cx"] - sl["length"] / 2.0, sl["cx"] + sl["length"] / 2.0
        y0, y1 = sl["cy"] - sl["width"] / 2.0, sl["cy"] + sl["width"] / 2.0
        wall_mids = [(sl["cx"], y0), (sl["cx"], y1)]
    else:
        x0, x1 = sl["cx"] - sl["width"] / 2.0, sl["cx"] + sl["width"] / 2.0
        y0, y1 = sl["cy"] - sl["length"] / 2.0, sl["cy"] + sl["length"] / 2.0
        wall_mids = [(x0, sl["cy"]), (x1, sl["cy"])]
    if x0 < 0.5 or y0 < 0.5 or x1 > length - 0.5 or y1 > width - 0.5:
        return False
    if not _point_in_polygon((sl["cx"], sl["cy"]), profile["polygon"], tol=0.3):
        return False
    poly = profile["polygon"]
    for mid in wall_mids:
        if any(_dist_point_seg(mid, poly[i], poly[(i + 1) % len(poly)]) <= 0.45
               for i in range(len(poly))):
            return False
    return True


# ---------------------------------------------------------------------------
# Phase 12 round 4 (worker K): builder exactness — arc-chain fillet
# measurement, counterbore depth evidence, identical-hole ambiguity,
# descriptor/thread/hex bound reconciliation.
# ---------------------------------------------------------------------------

def _polygon_arc_chains(
    poly: List[Tuple[float, float]],
) -> List[List[Tuple[float, float]]]:
    """Chains of >=3 consecutive diagonal edges (tessellated arcs).

    A single diagonal edge is a chamfer, two are a hex/chamfer pair;
    three or more diagonal edges with consistent turning direction are
    an extracted arc chain whose radius can be measured.
    """
    n = len(poly)
    if n < 5:
        return []
    diag = []
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        diag.append(abs(x2 - x1) > 0.25 and abs(y2 - y1) > 0.25)
    chains: List[List[Tuple[float, float]]] = []
    start = None
    for i in range(2 * n + 1):
        if i < 2 * n and diag[i % n]:
            if start is None:
                start = i
            continue
        if start is not None:
            run = i - start
            if run >= 3 and start < n:
                pts = [poly[(start + j) % n] for j in range(run + 1)]
                # Trim straight-edge endpoints joined to the arc by a
                # sharp turn (>45 deg at the second/penultimate point).
                def _turn_deg(a, b, c):
                    v1 = (b[0] - a[0], b[1] - a[1])
                    v2 = (c[0] - b[0], c[1] - b[1])
                    n1, n2 = math.hypot(*v1), math.hypot(*v2)
                    if n1 < 1e-9 or n2 < 1e-9:
                        return 0.0
                    cosang = max(-1.0, min(1.0,
                                           (v1[0] * v2[0] + v1[1] * v2[1])
                                           / (n1 * n2)))
                    return math.degrees(math.acos(cosang))
                while len(pts) > 4 and _turn_deg(pts[0], pts[1], pts[2]) > 45.0:
                    pts = pts[1:]
                while len(pts) > 4 and _turn_deg(pts[-3], pts[-2], pts[-1]) > 45.0:
                    pts = pts[:-1]
                # Majority turning direction (coordinate snapping can
                # flip the sign at isolated arc points).
                signs = []
                for a, b, c in zip(pts, pts[1:], pts[2:]):
                    cross = (b[0] - a[0]) * (c[1] - b[1]) \
                        - (b[1] - a[1]) * (c[0] - b[0])
                    if abs(cross) > 1e-6:
                        signs.append(1 if cross > 0 else -1)
                if signs and max(signs.count(1), signs.count(-1)) \
                        > 0.5 * len(signs):
                    chains.append(pts)
            start = None
        if i >= n and start is None and chains:
            break
    # Dedupe chains found twice via wrap-around scan.
    uniq: List[List[Tuple[float, float]]] = []
    seen = set()
    for ch in chains:
        key = tuple(ch)
        if key not in seen:
            seen.add(key)
            uniq.append(ch)
    return uniq


def _refine_chain_points(
    chain: List[Tuple[float, float]],
    raw_points: List[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    """Snap polygon chain points back to nearest raw segment endpoints.

    Profile extraction snaps endpoint coordinates into clusters, which
    can shift arc points by ~0.1 mm; the raw view geometry is the
    extracted evidence the radius is measured from.
    """
    if not raw_points:
        return chain
    out = []
    for q in chain:
        cand = min(raw_points,
                   key=lambda r: math.hypot(r[0] - q[0], r[1] - q[1]))
        out.append(cand if math.hypot(cand[0] - q[0], cand[1] - q[1]) <= 0.4
                   else q)
    return out


def _arc_chain_radius_deviation(
    chain: List[Tuple[float, float]], radius: float,
) -> Optional[float]:
    """Min over centres of max |dist(point, centre) - radius|.

    Fixed-radius minimax fit: a shallow arc's free centre/radius fit is
    ill-conditioned (centre and radius drift together), so exactness is
    tested as feasibility — does a centre exist putting every extracted
    polygon point within +/-0.1 mm of the called-out radius?
    Nelder-Mead from several starts, pure Python.
    """
    if len(chain) < 4 or radius <= 0:
        return None

    def objective(c: Tuple[float, float]) -> float:
        return max(abs(math.hypot(x - c[0], y - c[1]) - radius)
                   for x, y in chain)

    cx = sum(p[0] for p in chain) / len(chain)
    cy = sum(p[1] for p in chain) / len(chain)
    # Chord normal direction (centre lies to one side of the chord).
    ax, ay = chain[0]
    bx, by = chain[-1]
    dx, dy = bx - ax, by - ay
    chord = math.hypot(dx, dy)
    if chord < 1e-9:
        return None
    nx, ny = -dy / chord, dx / chord
    half = chord / 2.0
    offset = math.sqrt(max(radius * radius - half * half, 0.0)) \
        if radius > half else 0.0
    mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
    starts = [
        (mx + nx * offset, my + ny * offset),
        (mx - nx * offset, my - ny * offset),
        (cx + nx * radius, cy + ny * radius),
        (cx - nx * radius, cy - ny * radius),
        (cx, cy),
    ]
    best = None
    for start in starts:
        # Nelder-Mead simplex.
        simplex = [start,
                   (start[0] + 1.0, start[1]),
                   (start[0], start[1] + 1.0)]
        vals = [objective(p) for p in simplex]
        for _ in range(300):
            order = sorted(range(3), key=lambda i: vals[i])
            simplex = [simplex[i] for i in order]
            vals = [vals[i] for i in order]
            if vals[-1] - vals[0] < 1e-7:
                break
            centroid = (0.5 * (simplex[0][0] + simplex[1][0]),
                        0.5 * (simplex[0][1] + simplex[1][1]))
            worst = simplex[2]
            reflected = (centroid[0] + (centroid[0] - worst[0]),
                         centroid[1] + (centroid[1] - worst[1]))
            rv = objective(reflected)
            if rv < vals[0]:
                expanded = (centroid[0] + 2.0 * (reflected[0] - centroid[0]),
                            centroid[1] + 2.0 * (reflected[1] - centroid[1]))
                ev = objective(expanded)
                simplex[2], vals[2] = (expanded, ev) if ev < rv \
                    else (reflected, rv)
            elif rv < vals[1]:
                simplex[2], vals[2] = reflected, rv
            else:
                contracted = (centroid[0] + 0.5 * (worst[0] - centroid[0]),
                              centroid[1] + 0.5 * (worst[1] - centroid[1]))
                cv = objective(contracted)
                if cv < vals[2]:
                    simplex[2], vals[2] = contracted, cv
                else:
                    for i in (1, 2):
                        simplex[i] = (simplex[0][0]
                                      + 0.5 * (simplex[i][0] - simplex[0][0]),
                                      simplex[0][1]
                                      + 0.5 * (simplex[i][1] - simplex[0][1]))
                        vals[i] = objective(simplex[i])
        cand = min(vals)
        if best is None or cand < best:
            best = cand
        if best <= 0.02:
            break
    return round(best, 4) if best is not None else None


def _counterbore_depth_evidence(
    hole: Dict[str, Any],
    profile_type: str,
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    thickness: float,
) -> Optional[Tuple[float, str]]:
    """Counterbore depth from companion step geometry or a depth callout.

    Companion evidence: a horizontal floor segment in the front/side
    elevation whose span matches the counterbore diameter, centred on
    the hole's shared-axis coordinate, at a level strictly inside the
    plate thickness.  Callout evidence: remaining text naming a
    counterbore together with an explicit depth value.  Anything weaker
    returns None and the counterbore keeps blocking.
    """
    dias = hole.get("dias") or []
    if len(dias) != 2:
        return None
    cb_dia = dias[1]
    if profile_type == "top":
        for vt, shared in (("front", hole["cx"]), ("side", hole["cy"])):
            view = views_by_type.get(vt)
            if view is None:
                continue
            for x1, y1, x2, y2 in _view_segs_mm(view, mm_per_pt):
                if abs(y1 - y2) > 0.25:
                    continue
                span = abs(x2 - x1)
                centre = 0.5 * (x1 + x2)
                level = 0.5 * (y1 + y2)
                if abs(span - cb_dia) <= 0.6 and abs(centre - shared) <= 0.6 \
                        and 0.5 < level < thickness - 0.5:
                    depth = round(thickness - level, 3)
                    return depth, (f"{vt} view counterbore floor segment "
                                   f"(span {span:.2f} mm at level {level:.2f} mm)")
        # Rotated companion elevation: thickness axis horizontal
        # (view width = plate thickness), counterbore floor is a
        # vertical segment spanning the counterbore diameter,
        # centred on the hole's shared-axis coordinate, at a level
        # strictly inside the thickness.  Depth is from the nearer
        # face; the segment itself is the floor evidence.
        for vt in ("front", "side", "section"):
            view = views_by_type.get(vt)
            if view is None:
                continue
            vw = view["w"] * mm_per_pt
            if abs(vw - thickness) > max(1.0, thickness * 0.08):
                continue
            for x1, y1, x2, y2 in _view_segs_mm(view, mm_per_pt):
                if abs(x1 - x2) > 0.25:
                    continue
                span = abs(y2 - y1)
                centre = 0.5 * (y1 + y2)
                level = 0.5 * (x1 + x2)
                if abs(span - cb_dia) <= 0.6 \
                        and min(abs(centre - hole["cx"]),
                                abs(centre - hole["cy"])) <= 0.6 \
                        and 0.5 < level < thickness - 0.5:
                    depth = round(min(level, thickness - level), 3)
                    return depth, (f"{vt} view counterbore floor segment "
                                   f"(rotated elevation, span {span:.2f} mm "
                                   f"at thickness level {level:.2f} mm)")
            # Symmetric step levels: two interior face levels in the
            # companion elevation, symmetric about the thickness
            # centre, whose spacing is a dimensioned linear value
            # (the web/disc thickness between raised pads or
            # counterbore floors on both faces).  Step depth from
            # each face is then (thickness - spacing) / 2, determined
            # by the elevation + dimension, never assumed.
            level_span: Dict[float, float] = {}
            for x1, y1, x2, y2 in _view_segs_mm(view, mm_per_pt):
                if abs(x1 - x2) <= 0.25 and abs(y2 - y1) > 0.8:
                    lv = round(0.5 * (x1 + x2), 2)
                    level_span[lv] = level_span.get(lv, 0.0) \
                        + abs(y2 - y1)
            vh = view["h"] * mm_per_pt
            levels = sorted(lv for lv, sp in level_span.items()
                            if 0.5 < lv < thickness - 0.5
                            and sp > 0.5 * vh)
            dim_values = [float(d["value_mm"])
                          for d in (parsed.get("linear_dims") or [])
                          if isinstance(d.get("value_mm"), (int, float))]
            dim_values += [float(b["value_mm"])
                           for b in (parsed.get("_bound_callouts") or [])
                           if isinstance(b.get("value_mm"), (int, float))]
            for lo in levels:
                for hi in levels:
                    if hi <= lo:
                        continue
                    if abs((lo + hi) - thickness) > 0.35:
                        continue  # not symmetric about the centre
                    spacing = hi - lo
                    if not any(abs(spacing - dv) <= 0.35
                               for dv in dim_values):
                        continue
                    depth = round(lo, 3)
                    if 0.5 < depth < thickness - 0.5:
                        return depth, (
                            f"{vt} view symmetric step levels at "
                            f"{lo:g}/{hi:g} mm with dimensioned "
                            f"{spacing:g} mm web thickness — step/"
                            f"counterbore depth {depth:g} mm from "
                            f"each face")
    # Depth callout naming the counterbore in the same token.
    import re as _re_cb
    depths = []
    for rec in parsed.get("remaining_callouts") or []:
        txt = str(rec.get("text") if isinstance(rec, dict) else rec)
        if not _re_cb.search(r"COUNTERBORE|C'BORE|CBORE|⌴", txt, _re_cb.I):
            continue
        m = _re_cb.search(
            r"(?:↧|DEEP|DEPTH|DP\.?)\s*(\d+(?:\.\d+)?)|"
            r"(\d+(?:\.\d+)?)\s*(?:MM\s*)?(?:DEEP|DEPTH)\b", txt, _re_cb.I)
        if m:
            depths.append((float(m.group(1) or m.group(2)), txt))
    uniq = {round(d, 3) for d, _ in depths}
    if len(uniq) == 1:
        depth = depths[0][0]
        if 0.5 < depth < thickness - 0.3:
            return round(depth, 3), f"counterbore depth callout '{depths[0][1]}'"
    # Phase 29 glyph-split counterbore leader: the counterbore/depth
    # symbols are drawn strokes, leaving two bare decimals on one
    # baseline under the hole leader ("0.81  0.63" = counterbore
    # diameter + depth). Evidence is strict: first value matches
    # the measured concentric counterbore diameter in sheet units,
    # second is a plausible depth inside the thickness, the pair
    # sits beside a diameter leader for the through hole, and the
    # pair is unique. Anything weaker keeps blocking.
    _per_unit = 25.4 if str(parsed.get("unit_used") or "mm") == "in" else 1.0
    _bare = []
    for rec in parsed.get("remaining_callouts") or []:
        if not isinstance(rec, dict):
            continue
        _txt = str(rec.get("text") or "").strip()
        if _re_cb.fullmatch(r"\d+(?:\.\d+)?|\.\d+", _txt) \
                and rec.get("bbox"):
            _bare.append((float(_txt), _txt, rec["bbox"]))
    _leaders = [lc for lc in parsed.get("leader_callouts") or []
                if lc.get("kind") == "diameter"
                and abs(float(lc.get("value_mm") or 0) - dias[0]) <= 0.25
                and lc.get("bbox")]
    _pairs = []
    for _v1, _t1, _b1 in _bare:
        if abs(_v1 * _per_unit - cb_dia) > 0.2:
            continue
        for _v2, _t2, _b2 in _bare:
            if _b2 is _b1:
                continue
            _cy1, _cy2 = 0.5 * (_b1[1] + _b1[3]), 0.5 * (_b2[1] + _b2[3])
            _h = max(_b1[3] - _b1[1], 1.0)
            if abs(_cy1 - _cy2) > max(4.0, 0.6 * _h):
                continue
            if not (0 <= _b2[0] - _b1[2] <= 90.0):
                continue
            _depth = _v2 * _per_unit
            if not (0.5 < _depth < thickness - 0.3):
                continue
            _near_leader = any(
                abs(0.5 * (lc["bbox"][1] + lc["bbox"][3]) - _cy1)
                <= 3.0 * _h + 12.0
                and lc["bbox"][0] - 90.0 <= _b1[0] <= lc["bbox"][2] + 90.0
                for lc in _leaders)
            if _near_leader:
                _pairs.append((round(_depth, 3), _t1, _t2))
    _uniq_pairs = {d for d, _a, _b in _pairs}
    if len(_uniq_pairs) == 1:
        _depth, _t1, _t2 = _pairs[0]
        return _depth, (
            f"glyph-split counterbore leader '{_t1} {_t2}' "
            f"(diameter matches concentric \u00d8{cb_dia:g} mm; "
            f"depth {_depth:g} mm beside through-hole leader)")
    return None


def _section_bore_steps(
    hole: Dict[str, Any],
    profile_type: str,
    views_by_type: Dict[str, Dict[str, Any]],
    mm_per_pt: float,
    thickness: float,
    target_dias: List[float],
    profile_length: float = 0.0,
    profile_width: float = 0.0,
) -> List[Dict[str, Any]]:
    """Stepped-bore segments determined by a section/side elevation.

    Evidence: paired horizontal bore-wall segments in an elevation
    whose horizontal extent is the plate thickness, at levels
    centre ± dia/2 around the hole's shared-axis coordinate, with a
    vertical floor segment at one wall end.  Returns one record per
    matched diameter with depth from the nearer face; the face side
    (which plate face the section's left edge is) is NOT determined
    by this evidence alone.
    """
    out: List[Dict[str, Any]] = []
    if profile_type != "top":
        return out
    for vt in ("section", "side", "front"):
        view = views_by_type.get(vt)
        if view is None:
            continue
        vw, vh = view["w"] * mm_per_pt, view["h"] * mm_per_pt
        if abs(vw - thickness) > max(1.0, thickness * 0.08):
            continue
        segs = _view_segs_mm(view, mm_per_pt)
        # Elevation vertical axis is the profile axis whose extent
        # matches the elevation height; centre is that coordinate.
        if profile_width and abs(vh - profile_width) <= max(1.0, profile_width * 0.05):
            centres = (hole["cy"],)
        elif profile_length and abs(vh - profile_length) <= max(1.0, profile_length * 0.05):
            centres = (hole["cx"],)
        else:
            centres = (hole["cy"], hole["cx"])
        for dia in target_dias:
            for centre in centres:
                walls = []
                for level in (centre - dia / 2.0, centre + dia / 2.0):
                    spans = [(min(x1, x2), max(x1, x2))
                             for x1, y1, x2, y2 in segs
                             if abs(y1 - y2) <= 0.25
                             and abs(0.5 * (y1 + y2) - level) <= 0.35
                             and abs(x2 - x1) >= 0.8]
                    if spans:
                        walls.append((min(a for a, _b in spans),
                                      max(b for _a, b in spans)))
                if len(walls) != 2:
                    continue
                x0 = max(w[0] for w in walls)
                x1 = min(w[1] for w in walls)
                if x1 - x0 < 0.8:
                    continue
                # Floor: vertical segment at a wall end, spanning
                # from a wall level outward/inward.
                floors = []
                for fx in (x0, x1):
                    if any(abs(x1s - x2s) <= 0.25
                           and abs(0.5 * (x1s + x2s) - fx) <= 0.35
                           and abs(y2s - y1s) >= 0.8
                           for x1s, y1s, x2s, y2s in segs):
                        floors.append(fx)
                if not floors:
                    continue
                # Depth from the face the segment opens on: the end
                # nearer a thickness face, floored at the other end.
                if x0 <= thickness - x1 and x1 in floors:
                    depth, face = x1, "left"
                elif thickness - x1 < x0 and x0 in floors:
                    depth, face = thickness - x0, "right"
                else:
                    continue
                if not (0.5 < depth < thickness - 0.3):
                    continue
                if not any(abs(o["diameter_mm"] - dia) <= 0.15
                           and abs(o["depth_mm"] - depth) <= 0.35
                           for o in out):
                    out.append({
                        "diameter_mm": round(dia, 3),
                        "depth_mm": round(depth, 3),
                        "section_face": face, "source_view": vt,
                        "evidence": (f"{vt} elevation bore walls at "
                                     f"Ø{dia:g} mm with floor at "
                                     f"{depth:g} mm from the {face} face"),
                    })
                break
    return out


def _recover_tessellated_circles(
    profile: Dict[str, Any],
) -> List[Dict[str, float]]:
    """Circles the segmenter missed, recovered from tessellation chords.

    Small holes (Ø2-4 mm at catalog scale) arrive as closed chord
    components the circle detector rejects.  A component qualifies when
    its bbox is square, it has >=8 short chords, and segment endpoints
    cluster on one or more radii around the bbox centre with >=270°
    angular coverage per radius (concentric pairs share a component
    when centre lines join them).  Centre marks (few long strokes) and
    rectangular loops (endpoints not on a common radius) never qualify.
    Coordinates are relative to the view bbox, like profile circles.
    """
    segs = [s for s in (profile.get("raw_segs") or [])
            if 0.05 <= math.hypot(s[2] - s[0], s[3] - s[1]) <= 6.0]
    if len(segs) < 8:
        return []
    # Components by endpoint proximity (grid hash, tol 0.4 mm).
    parent = list(range(len(segs)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    from collections import defaultdict
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    pts: List[Tuple[float, float]] = []
    for s in segs:
        pts.append((s[0], s[1]))
        pts.append((s[2], s[3]))
    for i, (x, y) in enumerate(pts):
        grid[(int(x // 0.4), int(y // 0.4))].append(i)
    for i, (x, y) in enumerate(pts):
        gx, gy = int(x // 0.4), int(y // 0.4)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get((gx + dx, gy + dy), []):
                    if j > i and math.hypot(x - pts[j][0],
                                            y - pts[j][1]) <= 0.4:
                        a, b = find(i // 2), find(j // 2)
                        if a != b:
                            parent[a] = b
    comps: Dict[int, List[Tuple[float, float, float, float]]] = defaultdict(list)
    for i, s in enumerate(segs):
        comps[find(i)].append(s)
    out: List[Dict[str, float]] = []
    for comp in comps.values():
        if len(comp) < 8:
            continue
        xs = [s[0] for s in comp] + [s[2] for s in comp]
        ys = [s[1] for s in comp] + [s[3] for s in comp]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        if w < 1.2 or h < 1.2 or abs(w - h) > 0.2 + 0.04 * max(w, h):
            continue
        if max(w, h) > 0.9 * min(profile["length"], profile["width"]) \
                and len(comp) < 24:
            continue
        cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        # Chords whose BOTH endpoints lie on a common radius around the
        # bbox centre (radial/centre-line strokes never qualify), then
        # cluster chord radii: concentric circles share one component.
        chords: List[Tuple[float, float]] = []  # (radius, midpoint angle)
        for s in comp:
            r1 = math.hypot(s[0] - cx, s[1] - cy)
            r2 = math.hypot(s[2] - cx, s[3] - cy)
            if abs(r1 - r2) > 0.12:
                continue
            mx, my = 0.5 * (s[0] + s[2]), 0.5 * (s[1] + s[3])
            chords.append((0.5 * (r1 + r2),
                           math.degrees(math.atan2(my - cy, mx - cx))))
        chords.sort()
        clusters: List[List[Tuple[float, float]]] = []
        for r, ang in chords:
            # Anchor to cluster start: chaining would merge a real
            # radius into neighbouring depiction strokes.
            if clusters and r - clusters[-1][0][0] <= 0.12:
                clusters[-1].append((r, ang))
            else:
                clusters.append([(r, ang)])
        for cl in clusters:
            if len(cl) < 8:
                continue
            r_mean = sum(r for r, _ in cl) / len(cl)
            # Recovery is for small holes the detector missed; large
            # concentric depiction circles (thread helix/clear
            # aperture) are already segmenter circles or not edges.
            if r_mean < 0.6 or 2.0 * r_mean > max(w, h) + 0.2 \
                    or 2.0 * r_mean > max(
                        8.0, 0.35 * min(profile["length"],
                                        profile["width"])):
                continue
            if max(r for r, _ in cl) - min(r for r, _ in cl) > 0.25:
                continue
            angs = sorted(ang for _, ang in cl)
            gaps = [b - a for a, b in zip(angs, angs[1:])]
            gaps.append(angs[0] + 360.0 - angs[-1])
            if max(gaps) > 50.0:  # arc, not a full circle
                continue
            out.append({"cx": round(cx, 3), "cy": round(cy, 3),
                        "diameter": round(2.0 * r_mean, 3),
                        "radius": round(r_mean, 3), "recovered": True})
    return out


def _thread_designations(
    leaders: List[Dict[str, Any]],
    evidence_texts: Tuple[str, ...] = (),
) -> List[Tuple[float, Optional[float], str]]:
    """(major_mm, tap_drill_mm|None, designation) from leaders/text."""
    out: List[Tuple[float, Optional[float], str]] = []
    texts = [str(t) for t in evidence_texts]
    for lc in leaders or []:
        if lc.get("kind") == "thread":
            texts.append(str(lc.get("raw_text") or ""))
            if isinstance(lc.get("value_mm"), (int, float)):
                out.append((float(lc["value_mm"]), None,
                            str(lc.get("raw_text") or "thread")))
    for txt in texts:
        for m in _re.finditer(
                r"\bM(\d+(?:\.\d+)?)\s*(?:[xX×]\s*|-\s*[Pp]\s*|[Pp]\s*)"
                r"(\d+(?:\.\d+)?)", txt.upper()):
            major, pitch = float(m.group(1)), float(m.group(2))
            out.append((major, round(major - pitch, 4),
                        f"M{major:g}x{pitch:g}"))
        for m in _re.finditer(r"#(\d+)\s*-\s*(\d+)\b", txt):
            major = (0.060 + 0.013 * int(m.group(1))) * 25.4
            out.append((round(major, 4),
                        round(major - 25.4 / int(m.group(2)), 4),
                        f"#{m.group(1)}-{m.group(2)}"))
        for m in _re.finditer(r"\b(\d+)\s*/\s*(\d+)\s*-\s*(\d+)\b", txt):
            major = int(m.group(1)) / int(m.group(2)) * 25.4
            out.append((round(major, 4),
                        round(major - 25.4 / int(m.group(3)), 4),
                        f"{m.group(1)}/{m.group(2)}-{m.group(3)}"))
        for m in _re.finditer(
                r"(\d+(?:\.\d+)?)\s*[\"\u2033]\s*[xX]\s*(\d+(?:\.\d+)?)\s*TPI",
                txt, _re.I):
            major = float(m.group(1)) * 25.4
            out.append((round(major, 4),
                        round(major - 25.4 / float(m.group(2)), 4),
                        f"{m.group(1)}\"x{m.group(2)}TPI"))
        for m in _re.finditer(
                r"(\d+(?:\.\d+)?)\s*[\"\u2033]\s*-\s*(\d+)\b", txt):
            major = float(m.group(1)) * 25.4
            out.append((round(major, 4),
                        round(major - 25.4 / int(m.group(2)), 4),
                        f"{m.group(1)}\"-{m.group(2)}"))
    return out


def _thread_depiction_pair(
    dias: List[float],
    leaders: List[Dict[str, Any]],
    evidence_texts: Tuple[str, ...] = (),
) -> Optional[str]:
    """Concentric pair/triple that depicts a thread, not a counterbore.

    Evidence: a thread designation on the sheet whose tap-drill or
    major diameter matches the smallest circle within 0.15 mm, and
    every larger concentric circle lies within major+0.6 mm (drawn
    minor/major depiction lines).  Returns evidence text or None.
    """
    if len(dias) < 2:
        return None
    small, large = min(dias), max(dias)
    for major, tap, name in _thread_designations(leaders, evidence_texts):
        if large > major + 0.6:
            continue
        if tap is not None and abs(small - tap) <= 0.15 \
                and any(abs(d - major) <= 0.15 for d in dias):
            return (f"thread {name} depiction (tap Ø{tap:g} / "
                    f"major Ø{major:g} mm)")
        if large - small > 0.85:
            continue
        if tap is not None and abs(small - tap) <= 0.15 \
                and large <= major + 0.15:
            return (f"thread {name} depiction (tap Ø{tap:g} / "
                    f"major Ø{major:g} mm)")
        if abs(small - major) <= 0.15:
            return f"thread {name} depiction (major Ø{major:g} mm)"
    return None


def _recover_pcd_pattern_circles(
    profile: Dict[str, Any],
    pcd_values: Tuple[float, ...],
) -> List[Dict[str, Any]]:
    """Hole circles drawn as half-arcs on a bound pitch circle.

    Catalog plates depict counterbored pattern holes at cardinal
    positions as concentric half-arcs (flat side on the centreline
    through the hole centre), merged with the P.C.D. centreline
    circle so component circle recovery rejects them.  Evidence
    required: short-chord components whose flat-side centre lies
    on a bound P.C.D. (within 0.8 mm), radius clusters with >=8
    chords covering the half, and >=3 such centres on the same
    P.C.D. at equal angular spacing with the same diameters.
    Anything weaker returns nothing.  Coordinates rel view bbox,
    like profile circles.
    """
    if not pcd_values or not profile.get("raw_segs"):
        return []
    extent = max(profile["length"], profile["width"])
    segs = [s for s in profile["raw_segs"]
            if 0.5 <= math.hypot(s[2] - s[0], s[3] - s[1])
            <= max(6.0, 0.035 * extent)]
    if len(segs) < 24:
        return []
    mids = [(0.5 * (s[0] + s[2]), 0.5 * (s[1] + s[3])) for s in segs]
    cell = max(2.5, 0.015 * extent)
    adj = max(4.0, 0.022 * extent)
    parent = list(range(len(segs)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    grid: Dict[Tuple[int, int], List[int]] = {}
    for i, (x, y) in enumerate(mids):
        grid.setdefault((int(x // cell), int(y // cell)), []).append(i)
    for (gx, gy), idxs in grid.items():
        neigh: List[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                neigh += grid.get((gx + dx, gy + dy), [])
        for i in idxs:
            for j in neigh:
                if j > i and math.hypot(mids[i][0] - mids[j][0],
                                        mids[i][1] - mids[j][1]) <= adj:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj
    comps: Dict[int, List[Tuple[float, float, float, float]]] = {}
    for i, s in enumerate(segs):
        comps.setdefault(find(i), []).append(s)
    ox, oy = profile["origin"]
    pcx = ox + profile["length"] / 2.0
    pcy = oy + profile["width"] / 2.0
    candidates: List[Dict[str, Any]] = []
    for comp in comps.values():
        if len(comp) < 16:
            continue
        xs = [s[0] for s in comp] + [s[2] for s in comp]
        ys = [s[1] for s in comp] + [s[3] for s in comp]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        if max(w, h) > 0.35 * extent or min(w, h) < 2.0:
            continue
        # Centre candidates: full-circle bbox centre, plus the
        # four half-arc flat-side centres.
        centres = [(0.5 * (min(xs) + max(xs)),
                    0.5 * (min(ys) + max(ys)))]
        if 0.35 < w / max(h, 1e-9) < 0.68:
            centres += [(max(xs), 0.5 * (min(ys) + max(ys))),
                        (min(xs), 0.5 * (min(ys) + max(ys)))]
        if 0.35 < h / max(w, 1e-9) < 0.68:
            centres += [(0.5 * (min(xs) + max(xs)), max(ys)),
                        (0.5 * (min(xs) + max(xs)), min(ys))]
        for cx, cy in centres:
            dist = math.hypot(cx - pcx, cy - pcy)
            pcd = next((p for p in pcd_values
                        if abs(dist - p / 2.0) <= 0.8), None)
            if pcd is None:
                continue
            chords = []
            for s in comp:
                r1 = math.hypot(s[0] - cx, s[1] - cy)
                r2 = math.hypot(s[2] - cx, s[3] - cy)
                if abs(r1 - r2) <= 0.3 and r1 > 0.8:
                    chords.append((0.5 * (r1 + r2), s))
            chords.sort(key=lambda t: t[0])
            clusters: List[List[Tuple[float, Any]]] = []
            for r, s in chords:
                if clusters and r - clusters[-1][0][0] <= 0.3:
                    clusters[-1].append((r, s))
                else:
                    clusters.append([(r, s)])
            dias = []
            for cl in clusters:
                if len(cl) < 8:
                    continue
                r = sum(x for x, _ in cl) / len(cl)
                if 2.0 * r > 0.3 * extent:
                    continue
                angs = sorted(
                    math.degrees(math.atan2(
                        0.5 * (s[1] + s[3]) - cy,
                        0.5 * (s[0] + s[2]) - cx)) % 360.0
                    for _r, s in cl)
                # Half-arc coverage: chords span >=120 degrees.
                span = max(angs) - min(angs)
                if span < 120.0 and 360.0 - span > 200.0:
                    continue
                dias.append(round(2.0 * r, 3))
            if dias:
                candidates.append({
                    "cx": round(cx, 3), "cy": round(cy, 3),
                    "dias": sorted(dias), "pcd": float(pcd),
                    "angle": math.degrees(
                        math.atan2(cy - pcy, cx - pcx)) % 360.0})
                break
    # Pattern validation per (PCD, diameters): >=3 centres, equal
    # angular spacing within 3 degrees.
    out: List[Dict[str, Any]] = []
    groups: Dict[Tuple[float, Tuple[float, ...]],
                 List[Dict[str, Any]]] = {}
    for cand in candidates:
        groups.setdefault(
            (cand["pcd"], tuple(round(d, 1) for d in cand["dias"])),
            []).append(cand)
    for (pcd, dias), grp in groups.items():
        # Dedupe centres.
        uniq = []
        for cand in sorted(grp, key=lambda c: c["angle"]):
            if not any(math.hypot(cand["cx"] - u["cx"],
                                  cand["cy"] - u["cy"]) <= 1.0
                       for u in uniq):
                uniq.append(cand)
        if len(uniq) < 3:
            continue
        angs = sorted(c["angle"] for c in uniq)
        gaps = [b - a for a, b in zip(angs, angs[1:])] \
            + [angs[0] + 360.0 - angs[-1]]
        if max(gaps) - min(gaps) > 3.0:
            continue
        for cand in uniq:
            for dia in dias:
                out.append({"cx": cand["cx"], "cy": cand["cy"],
                            "diameter": dia, "radius": dia / 2.0,
                            "recovered": True,
                            "pcd_pattern_mm": pcd})
    return out


def _snap_circular_profile_to_leader(
    profile: Dict[str, Any],
    leaders: List[Dict[str, Any]],
) -> None:
    """Snap a circular face profile to its diameter leader.

    Stroke-inflated extraction gives Ø230.321 for a Ø230 plate;
    when every polygon vertex lies on the circle (within 0.5 mm)
    and a diameter leader matches the extent within printed-
    rounding tolerance, the label is authoritative: scale the
    polygon about its centre and shift the origin so hole centres
    (rel origin) keep their exact pitch radii.
    """
    length, width = profile["length"], profile["width"]
    poly = profile["polygon"]
    if abs(length - width) > 0.01 * length or len(poly) < 12:
        return
    cx, cy = length / 2.0, width / 2.0
    if any(abs(math.hypot(x - cx, y - cy) - length / 2.0)
           > max(0.5, 0.01 * length) for x, y in poly):
        return
    cands = [float(lc["value_mm"]) for lc in leaders
             if lc.get("kind") == "diameter"
             and isinstance(lc.get("value_mm"), (int, float))
             and abs(float(lc["value_mm"]) - length)
             <= max(0.35, 0.015 * length)]
    if not cands:
        return
    dia = round(min(cands, key=lambda v: abs(v - length)), 3)
    if abs(dia - length) <= 0.001:
        return
    factor = dia / length
    profile["polygon"] = [
        (round((x - cx) * factor + dia / 2.0, 3),
         round((y - cy) * factor + dia / 2.0, 3)) for x, y in poly]
    for lp in profile.get("loops") or []:
        lp["polygon"] = [
            (round((x - cx) * factor + dia / 2.0, 3),
             round((y - cy) * factor + dia / 2.0, 3))
            for x, y in lp["polygon"]]
    ox, oy = profile["origin"]
    profile["origin"] = (round(ox + cx - dia / 2.0, 3),
                         round(oy + cy - dia / 2.0, 3))
    profile["length"] = dia
    profile["width"] = dia
    if profile.get("diameter"):
        profile["diameter"] = dia
    profile["diameter_snapped_mm"] = dia


def _assign_profile_circles(
    profile: Dict[str, Any],
    leaders: List[Dict[str, Any]],
    view_type: str,
    missing_info: List[str],
    note_counterbore: bool = True,
    evidence_texts: Tuple[str, ...] = (),
    snap_values: Tuple[float, ...] = (),
    thin_segs: Optional[List[Tuple[float, float, float, float]]] = None,
    pcd_values: Tuple[float, ...] = (),
) -> List[Dict[str, Any]]:
    """Assign distinct-centre circles to through holes.

    Concentric larger circles are classified (worker E) against the
    profile diameter, view extent, bound P.C.D. values, other hole
    centres and the modeled hole diameter: pitch-circle / outer-
    diameter / modeled circles do not block; only a
    counterbore_step_unknown (blocks_verified) raises the
    counterbore-depth question.  Modeled hole is the smallest
    diameter.  Circles outside the profile or
    larger than it are unassigned and block, never silently cut/dropped.
    Tessellated circles recovered from chords join only with evidence:
    a concentric segmenter circle at the same centre, a diameter
    leader in any ortho view matching within 0.15 mm, or a thread
    designation in the remaining text whose major/tap diameter matches.
    """
    poly = profile["polygon"]
    origin = profile["origin"]
    circles = list(profile["circles"])
    # Spurious circumscribed chains (low-segment circle through a
    # square profile's corners, larger than the view extent) are
    # not holes/bores: reject with reason before outside-profile
    # assignment so they never raise a blocker.
    try:
        from app.services.profile_extractor import (
            filter_spurious_view_circles as _filter_spurious)
        _rel = [{**c, "cx": c["cx"] - origin[0],
                 "cy": c["cy"] - origin[1]} for c in circles]
        _kept, _rejected = _filter_spurious(
            _rel, profile["length"], profile["width"])
        if _rejected:
            profile["spurious_circles_rejected"] = _rejected
            _kept_ids = {id(c) for c in _kept}
            circles = [c for c, r in zip(circles, _rel)
                       if id(r) in _kept_ids]
    except Exception:
        pass
    thread_dias: List[float] = []
    for txt in evidence_texts:
        for m in _re.finditer(
                r"\bM(\d+(?:\.\d+)?)\s*(?:[xX×]\s*|-\s*[Pp]\s*|[Pp]\s*)"
                r"(\d+(?:\.\d+)?)", str(txt).upper()):
            thread_dias += [float(m.group(1)),
                            float(m.group(1)) - float(m.group(2))]
        for m in _re.finditer(r"#(\d+)\s*-\s*(\d+)\b", str(txt)):
            major = (0.060 + 0.013 * int(m.group(1))) * 25.4
            thread_dias += [major, major - 25.4 / int(m.group(2))]
    leader_dias = [float(lc["value_mm"]) for lc in leaders
                   if lc["kind"] in ("diameter", "thread")
                   or "ø" in str(lc.get("raw_text") or "")
                   or "Ø" in str(lc.get("raw_text") or "")]
    recovered = _recover_tessellated_circles(profile)
    # Large OD/ID circles (collar/flange faces): the tessellated
    # recovery above caps diameter for small holes, so a leader-
    # evidenced large circle joins via profile_extractor recovery
    # on short chords (centre/dimension lines excluded), with a
    # leader-radius chord-coverage fallback when knurling joins
    # OD/ID into one component the component fitter rejects.
    _existing_dias = [float(c["diameter"]) for c in circles]
    _unmatched_leaders = [d for d in leader_dias
                          if not any(abs(d - e) <= 0.15
                                     for e in _existing_dias)]
    if _unmatched_leaders and profile.get("raw_segs"):
        _short = [tuple(sg) for sg in profile["raw_segs"]
                  if math.hypot(sg[2] - sg[0], sg[3] - sg[1]) <= 8.0]
        try:
            _large = recover_profile_circles(
                _short, profile["length"], profile["width"])
        except Exception:
            _large = []
        for _rc in _large:
            if any(abs(float(_rc["diameter"]) - d) <= 0.35
                   for d in _unmatched_leaders):
                recovered.append({
                    "cx": float(_rc["cx"]), "cy": float(_rc["cy"]),
                    "diameter": float(_rc["diameter"]),
                    "radius": float(_rc["diameter"]) / 2.0,
                    "recovered": True})
        _pcx = origin[0] + profile["length"] / 2.0
        _pcy = origin[1] + profile["width"] / 2.0
        for _d in _unmatched_leaders:
            if any(abs(float(r["diameter"]) - _d) <= 0.35
                   for r in recovered):
                continue
            _r = _d / 2.0
            _angs = []
            for _x1, _y1, _x2, _y2 in _short:
                _r1 = math.hypot(_x1 - _pcx, _y1 - _pcy)
                _r2 = math.hypot(_x2 - _pcx, _y2 - _pcy)
                if abs(_r1 - _r) <= 0.4 and abs(_r2 - _r) <= 0.4:
                    _angs.append(math.degrees(math.atan2(
                        0.5 * (_y1 + _y2) - _pcy,
                        0.5 * (_x1 + _x2) - _pcx)) % 360.0)
            if len(_angs) < 20:
                continue
            _angs.sort()
            _gaps = [b - a for a, b in zip(_angs, _angs[1:])]
            _gaps.append(_angs[0] + 360.0 - _angs[-1])
            if max(_gaps) <= 60.0:
                recovered.append({
                    "cx": round(_pcx, 3), "cy": round(_pcy, 3),
                    "diameter": round(_d, 3), "radius": round(_r, 3),
                    "recovered": True,
                    "chord_count": len(_angs)})
    if thin_segs:
        # Thin-stroke hole outlines (catalog exports): same recovery,
        # same evidence rule below; coordinates rel view bbox like
        # profile circles.
        recovered += _recover_tessellated_circles({
            "raw_segs": thin_segs, "length": profile["length"],
            "width": profile["width"]})
    for rc in recovered:
        if any(math.hypot(rc["cx"] - c["cx"], rc["cy"] - c["cy"]) <= 0.4
               and abs(rc["diameter"] - c["diameter"]) <= 0.2
               for c in circles):
            continue
        evidenced = (
            any(math.hypot(rc["cx"] - c["cx"], rc["cy"] - c["cy"]) <= 0.4
                for c in profile["circles"])
            or any(abs(rc["diameter"] - d) <= 0.15 for d in leader_dias)
            or any(abs(rc["diameter"] - d) <= 0.15 for d in thread_dias))
        if evidenced:
            circles.append(rc)
    # Half-arc pattern holes on a bound P.C.D.: the bound pitch
    # circle + equal angular spacing + chord radius clusters are
    # the evidence (no leader/thread diameter needed).
    for rc in _recover_pcd_pattern_circles(profile, pcd_values):
        if any(math.hypot(rc["cx"] - c["cx"], rc["cy"] - c["cy"]) <= 0.4
               and abs(rc["diameter"] - c["diameter"]) <= 0.2
               for c in circles):
            continue
        circles.append(rc)
    groups: List[Dict[str, Any]] = []
    for c in circles:
        cx = c["cx"] - origin[0]
        cy = c["cy"] - origin[1]
        if c["diameter"] < 0.8:
            continue
        grp = next((g for g in groups
                    if math.hypot(g["cx"] - cx, g["cy"] - cy) <= 0.4), None)
        if grp is None:
            grp = {"cx": round(cx, 3), "cy": round(cy, 3), "dias": []}
            groups.append(grp)
        if not any(abs(d - c["diameter"]) <= 0.15 for d in grp["dias"]):
            grp["dias"].append(round(c["diameter"], 3))
    diam_leaders = [lc for lc in leaders
                    if (lc["kind"] == "diameter"
                        or "ø" in str(lc.get("raw_text") or "")
                        or "Ø" in str(lc.get("raw_text") or ""))
                    and lc.get("view_type") in (view_type, None)]
    # A diameter leader labelled for another ortho view still snaps
    # the drawn circles when its quantity exactly equals the number
    # of matching circle centres here (view labels are heuristic;
    # e.g. a front plate face segmented as "top" with its 4x hole
    # leader assigned to the side strip).  Quantity mismatch = the
    # companion-view path owns the leader, no snap.
    for lc in leaders:
        if lc["kind"] != "diameter" \
                or lc.get("view_type") in (view_type, None):
            continue
        val = float(lc["value_mm"])
        qty = int(lc.get("quantity", 1) or 1)
        matched = [g for g in groups
                   if any(abs(d - val) <= 0.15 for d in g["dias"])]
        if len(matched) == qty:
            diam_leaders.append(lc)
    # Evidence for concentric classification: centres of the other
    # circle groups inside the profile (pitch-circle test) and the
    # profile centre (outer-diameter / view-extent tests only apply
    # to a group centred on the profile).
    _poly_xs = [pt[0] for pt in poly]
    _poly_ys = [pt[1] for pt in poly]
    _profile_centre = (0.5 * (min(_poly_xs) + max(_poly_xs)),
                       0.5 * (min(_poly_ys) + max(_poly_ys)))
    _inside_centres = [(g["cx"], g["cy"]) for g in groups
                       if _point_in_polygon((g["cx"], g["cy"]), poly,
                                            tol=0.3)]
    holes: List[Dict[str, Any]] = []
    for grp in groups:
        dias = sorted(grp["dias"])
        if profile.get("circular"):
            # The outer boundary circle is the profile itself, not
            # a concentric counterbore around the bore.
            dias = [d for d in dias
                    if d < 0.98 * float(profile.get("diameter") or 0.0)]
            if not dias:
                continue
        # Drop bogus oversize circle detections concentric with a real hole.
        sane = [d for d in dias
                if d <= min(profile["length"], profile["width"]) * 1.02]
        if sane:
            dias = sane
        cx, cy = grp["cx"], grp["cy"]
        if dias[0] > min(profile["length"], profile["width"]) * 1.02 \
                or not _point_in_polygon((cx, cy), poly, tol=0.3):
            missing_info.append(
                f"{view_type} view circle Ø{dias[0]:g} mm at ({cx:g}, {cy:g}) mm "
                "lies outside the extracted plate profile — not assigned to a hole.")
            continue
        r = dias[0] / 2.0
        if not all(_point_in_polygon(pt, poly, tol=0.35) for pt in
                   [(cx - r, cy), (cx + r, cy), (cx, cy - r), (cx, cy + r)]):
            missing_info.append(
                f"{view_type} view circle Ø{dias[0]:g} mm at ({cx:g}, {cy:g}) mm "
                "crosses the plate profile boundary — hole assignment not determined.")
            continue
        dia = dias[0]
        # Cross-check / snap against a diameter leader or bound
        # diameter dimension within printed-rounding tolerance
        # (labels are authoritative over stroke-inflated circles).
        snap_cands = [float(lc["value_mm"]) for lc in diam_leaders]
        snap_cands += [float(v) for v in snap_values
                       if isinstance(v, (int, float))]
        near = [v for v in snap_cands if abs(v - dia) <= max(0.35, dia * 0.012)]
        if near:
            dia = round(min(near, key=lambda v: abs(v - dia)), 3)
        depiction = _thread_depiction_pair(dias, leaders, evidence_texts)
        classification: List[Dict[str, Any]] = []
        if len(dias) > 1 and not depiction:
            _extent = max(profile["length"], profile["width"])
            _centred = math.hypot(
                cx - _profile_centre[0],
                cy - _profile_centre[1]) <= max(1.0, 0.02 * _extent)
            classification = classify_concentric_circles(
                dias, center=(cx, cy),
                hole_centers=[c for c in _inside_centres
                              if math.hypot(c[0] - cx, c[1] - cy) > 0.4],
                profile_diameter_mm=(
                    float(profile["diameter"])
                    if profile.get("circular")
                    and profile.get("diameter") and _centred else None),
                view_extent_mm=_extent if _centred else None,
                pcd_values_mm=pcd_values,
                modeled_diameters_mm=[dia])
        holes.append({"cx": cx, "cy": cy, "diameter": dia, "dias": dias,
                      **({"thread_depiction": depiction} if depiction
                         else {}),
                      **({"concentric_classification": classification}
                         if classification else {})})
        if len(dias) > 1 and note_counterbore and not depiction:
            _blocking = [float(c["diameter_mm"]) for c in classification
                         if c.get("blocks_verified")]
            if _blocking:
                missing_info.append(
                    f"Concentric circle(s) Ø{', Ø'.join(f'{d:g}' for d in _blocking)} mm "
                    f"around hole Ø{dias[0]:g} mm at ({cx:g}, {cy:g}) mm indicate a "
                    "counterbore/step whose depth is not determined — confirm before VERIFIED.")
    # Pitch-circle snap: >=3 hole centres at a common radius whose
    # diameter matches a bound P.C.D. within 0.35 mm sit exactly
    # on that P.C.D. (labels authoritative over stroke geometry);
    # the P.C.D. is then modeled/consumed, not a blocker.
    if pcd_values and len(holes) >= 3:
        for pcd in pcd_values:
            on = [h for h in holes
                  if abs(2.0 * math.hypot(
                      h["cx"] - _profile_centre[0],
                      h["cy"] - _profile_centre[1]) - pcd) <= 0.35]
            if len(on) < 3:
                continue
            for h in on:
                dx = h["cx"] - _profile_centre[0]
                dy = h["cy"] - _profile_centre[1]
                r = math.hypot(dx, dy)
                if r > 0:
                    h["cx"] = round(_profile_centre[0]
                                    + dx / r * pcd / 2.0, 3)
                    h["cy"] = round(_profile_centre[1]
                                    + dy / r * pcd / 2.0, 3)
                    h["pcd_mm"] = float(pcd)
    # Leader cross-check: every diameter leader for this view must match
    # an assigned circle diameter (count too when quantity > 1).  A
    # leader labelled for another ortho view is assigned here when the
    # matching hole count equals its quantity exactly (view labels are
    # heuristic); otherwise the companion-view path owns it.
    all_dias = [d for h in holes for d in h["dias"]]
    for lc in [lc for lc in leaders if lc["kind"] == "diameter"]:
        val = float(lc["value_mm"])
        qty = int(lc.get("quantity", 1) or 1)
        matched = [h for h in holes
                   if any(abs(d - val) <= 0.15 for d in h["dias"])]
        if lc.get("view_type") not in (view_type, None) \
                and len(matched) != qty:
            continue
        if not any(abs(d - val) <= 0.15 for d in all_dias):
            # Worker-E leader match: the leader may dimension the
            # profile outer diameter (filtered from hole circles), a
            # pitch circle through hole centres (no drawn circle), a
            # bound P.C.D. value, or the same circle printed in
            # inches on a dual-unit sheet.  Candidate pitch centres:
            # the profile centre and each assigned hole centre.
            _profile_dia = (float(profile["diameter"])
                            if profile.get("circular")
                            and profile.get("diameter") else None)
            _leader_match = None
            for _centre in [_profile_centre] + [
                    (h["cx"], h["cy"]) for h in holes]:
                _leader_match = match_diameter_leader(
                    val, circle_diameters_mm=all_dias, center=_centre,
                    hole_centers=[(h["cx"], h["cy"]) for h in holes],
                    profile_diameter_mm=_profile_dia,
                    pcd_values_mm=pcd_values, quantity=qty)
                if _leader_match is not None:
                    break
            # An outer-diameter match is unique to the profile; a
            # quantity with no explicit qty prefix in the leader
            # text itself (inferred from a neighbouring note block)
            # does not block it.  Explicit "Nx" / "N PLACES" and
            # pitch-circle quantity mismatches still block.
            _explicit_qty = bool(_re.match(
                r"\s*\d+\s*[xX×]|.*\b\d+\s+PLACES\b",
                str(lc.get("raw_text") or ""), _re.IGNORECASE))
            if _leader_match is not None and (
                    qty <= 1
                    or (_leader_match.get("kind") == "pitch_circle"
                        and _leader_match.get("hole_count") == qty)
                    or (_leader_match.get("kind") == "outer_diameter"
                        and not _explicit_qty)):
                continue
            missing_info.append(
                f"Diameter leader '{lc.get('raw_text')}' ({val:g} mm) does not match "
                f"any {view_type}-view circle within ±0.1 mm — confirm this feature.")
        elif qty > 1 and len(matched) != qty:
            missing_info.append(
                f"Diameter leader '{lc.get('raw_text')}' specifies {qty}× Ø{val:g} mm "
                f"but {len(matched)} matching hole centre(s) were assigned.")
        if lc.get("depth_mm") and not lc.get("thru"):
            missing_info.append(
                f"Blind-hole depth in leader '{lc.get('raw_text')}' "
                f"({float(lc['depth_mm']):g} mm) is not modeled by the generic "
                "plate builder — confirm hole depth.")
    return holes


def _generic_plate_thickness(
    profile_type: str,
    profile: Dict[str, Any],
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    measures: List[float],
) -> Tuple[Optional[float], str]:
    """Explicit thickness evidence only; (None, reason) when undetermined."""
    length, width = profile["length"], profile["width"]
    leaders = parsed.get("leader_callouts") or []
    thk_leader = next((lc for lc in leaders
                       if lc["kind"] in ("thickness", "wall_thickness")), None)
    candidates: List[Tuple[float, str]] = []
    companion_seen = False
    companion_too_thick = False

    def _is_companion(vt: str, view: Dict[str, Any]) -> bool:
        if vt == profile_type:
            return False
        if vt in ("top", "front", "side"):
            return True
        # Section elevation (segmenter flags) is thickness/step
        # companion evidence even when ortho views also exist.
        return vt == "section" and bool(
            view.get("is_elevation") or view.get("has_hatching"))

    def _dim_value_near(value: float, tol: float = 0.35) -> Optional[float]:
        ld = _match_linear_dim(parsed.get("linear_dims") or [], value,
                               tol_mm=tol)
        if ld is not None:
            return round(float(ld["value_mm"]), 3)
        bound_vals = [float(b["value_mm"])
                      for b in (parsed.get("_bound_callouts") or [])
                      if isinstance(b.get("value_mm"), (int, float))]
        near = [v for v in bound_vals if abs(v - value) <= tol]
        return round(min(near, key=lambda v: abs(v - value)), 3) if near else None

    for vt, view in views_by_type.items():
        if not _is_companion(vt, view):
            continue
        extents = [(view["w"] * mm_per_pt, view["h"] * mm_per_pt, f"{vt} view extent")]
        comp_profile = _extract_view_profile(view, mm_per_pt)
        if comp_profile is not None:
            extents.append((comp_profile["length"], comp_profile["width"],
                            f"{vt} view profile"))
        for a, b, src in extents:
            for major, minor in ((a, b), (b, a)):
                if any(abs(major - ext) <= max(1.5, ext * 0.07)
                       for ext in (length, width)):
                    companion_seen = True
                    if 0.8 <= minor <= 0.3 * min(length, width):
                        candidates.append((round(minor, 3), src))
                    elif minor > 0.3 * min(length, width):
                        companion_too_thick = True
    # Dedupe agreeing candidates.
    uniq: List[Tuple[float, str]] = []
    for cand in sorted(candidates):
        if not any(abs(cand[0] - u[0]) <= 0.3 for u in uniq):
            uniq.append(cand)
    if thk_leader is not None:
        t = round(float(thk_leader["value_mm"]), 3)
        if uniq and all(abs(t - u[0]) > 0.3 for u in uniq):
            return None, (f"Thickness callout {t:g} mm disagrees with companion "
                          f"view minor extent {uniq[0][0]:g} mm — thickness not determined.")
        return t, f"thickness callout '{thk_leader.get('raw_text')}'"
    if candidates and max(c[0] for c in candidates) \
            - min(c[0] for c in candidates) <= 0.6:
        vals = sorted(c[0] for c in candidates)
        t = round(vals[len(vals) // 2] if len(vals) % 2
                  else 0.5 * (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]), 3)
        src = "; ".join(sorted({c[1] for c in candidates}))
        snapped_t = _dim_value_near(t)
        if snapped_t is not None:
            t = snapped_t
            src += " + dimension label"
        return t, src
    if len(uniq) > 1:
        return None, ("Companion views give conflicting plate thicknesses "
                      f"({', '.join(f'{u[0]:g}' for u in uniq)} mm) — thickness not determined.")
    # Bent-strip / edge-on strip stock evidence: long parallel line
    # pairs separated by a labelled value (dimension+geometry).
    # This is the sheet thickness even when a companion elevation
    # extent is the bent depth / ball-post height, not thickness.
    _stock_ev = [e for e in (parsed.get("thickness_evidence") or [])
                 if isinstance(e, dict)
                 and isinstance(e.get("value_mm"), (int, float))
                 and 0.5 <= float(e["value_mm"]) <= 0.35 * min(length, width)]
    _stock_vals = sorted({round(float(e["value_mm"]), 3)
                          for e in _stock_ev})
    if len(_stock_vals) == 1:
        _ev = _stock_ev[0]
        return _stock_vals[0], (
            f"stock thickness evidence {_stock_vals[0]:g} mm "
            f"({_ev.get('kind', 'thickness_evidence')}, "
            f"label '{_ev.get('raw_text', _stock_vals[0])}', "
            f"{_ev.get('pair_count', 1)} line pair(s))")
    if companion_too_thick:
        linear_all = parsed.get("linear_dims") or []
        for vt, view in views_by_type.items():
            if not _is_companion(vt, view):
                continue
            vw, vh = view["w"] * mm_per_pt, view["h"] * mm_per_pt
            for major, minor, minor_axis in ((vw, vh, "y"), (vh, vw, "x")):
                if not any(abs(major - ext) <= max(1.5, ext * 0.07)
                           for ext in (length, width)):
                    continue
                # (a) dimensioned minor extent = axial thickness.
                # Arrowed linear dim only: a bound overall-depth
                # dimension matching the companion extent is not
                # evidence the extent is plate thickness.
                ld = _match_linear_dim(linear_all, minor, tol_mm=0.35)
                if ld is not None and minor <= 0.65 * min(length, width):
                    return round(float(ld["value_mm"]), 3), (
                        f"stepped companion {vt} elevation extent "
                        f"{minor:g} mm + linear dim '{ld.get('raw_text')}'")
                # (b) full-span interior level a dimensioned distance
                # from the companion edge (plate face line).
                segs = _view_segs_mm(view, mm_per_pt)
                levels: Dict[float, float] = {}
                for x1, y1, x2, y2 in segs:
                    if minor_axis == "x" and abs(x1 - x2) < 0.25:
                        lv, span = 0.5 * (x1 + x2), abs(y2 - y1)
                    elif minor_axis == "y" and abs(y1 - y2) < 0.25:
                        lv, span = 0.5 * (y1 + y2), abs(x2 - x1)
                    else:
                        continue
                    levels[round(lv, 2)] = max(levels.get(round(lv, 2), 0.0), span)
                for lv, span in sorted(levels.items()):
                    if span < 0.8 * major:
                        continue
                    for dist in (lv, minor - lv):
                        if not (0.8 <= dist <= 0.35 * min(length, width)
                                and dist < minor - 0.8):
                            continue
                        dim_v = _dim_value_near(dist)
                        if dim_v is not None:
                            return dim_v, (
                                f"stepped companion {vt} elevation face "
                                f"level {dist:g} mm from edge + dimension label")
        return None, ("Companion elevation minor extent exceeds 30% of the plate "
                      "face minor extent — not a thin plate profile; thickness/"
                      "step geometry not determined by the generic plate builder.")
    # Stock callout text, e.g. "4.763 STK".
    for rec in parsed.get("remaining_callouts") or []:
        txt = str(rec.get("text") if isinstance(rec, dict) else rec)
        m = _re.search(r"(\d+(?:\.\d+)?)\s*(?:STK|THK|THICK)\b", txt, _re.I)
        if m:
            t = float(m.group(1))
            if 0.8 <= t <= 0.3 * min(length, width):
                return round(t, 3), f"stock callout '{txt}'"
    # Stock-like linear dim: small, no quantity prefix, matches no face
    # measure, and among the smallest dims on the sheet.  Position dims
    # match a level/hole measure or carry a quantity/repeat prefix.
    linear = parsed.get("linear_dims") or []
    if linear:
        smallest = sorted({round(float(d["value_mm"]), 3) for d in linear})[:3]
        stock = []
        for d in linear:
            val = float(d["value_mm"])
            raw = str(d.get("raw_text") or "")
            if val > 0.2 * min(length, width) or val < 0.8:
                continue
            if _re.match(r"\s*\d+\s*[xX]\b", raw):
                continue
            if round(val, 3) not in smallest:
                continue
            if any(abs(val - ms) <= 0.15 for ms in measures):
                continue
            frac_in = val / 25.4 * 16.0
            if "." not in raw and abs(frac_in - round(frac_in)) > 0.02:
                continue
            stock.append((round(val, 3), raw))
        stock = sorted(set(stock))
        if len(stock) == 1:
            return stock[0][0], f"stock-like linear dim '{stock[0][1]}' matching no face measure"
    if companion_seen:
        return None, ("Companion elevation does not determine plate thickness "
                      "(no minor extent matching the plate face) — confirm thickness.")
    return None, ("Plate thickness not determined: no front/side elevation "
                  "segmented and no thickness/stock dimension bound to the "
                  f"{profile_type} profile.")


def _unexplained_interior_segs(
    profile: Dict[str, Any],
    holes: List[Dict[str, Any]],
    slots: List[Dict[str, Any]],
    loops: List[Dict[str, Any]],
    explain_rects: Optional[List[Tuple[float, float, float, float]]] = None,
    modeled_levels: Optional[List[float]] = None,
    label_values: Any = (),
    diagnosed: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[int, float]:
    """Long interior edges not assigned to profile/hole/slot/loop geometry.

    Midpoint explanations first; a segment they miss is then tested
    with worker-E classify_interior_segment (exact collinear overlap
    with a profile/loop edge, whole-segment rect containment, hole
    centreline/tangent, boundary chord at a modeled level).  Levels
    default to hole/slot centre coordinates; callers may add modeled
    step/bend levels.  Unassigned segments keep blocking.
    """
    _loop_edges = [
        (lp["polygon"][i][0], lp["polygon"][i][1],
         lp["polygon"][(i + 1) % len(lp["polygon"])][0],
         lp["polygon"][(i + 1) % len(lp["polygon"])][1])
        for lp in loops if len(lp.get("polygon") or []) >= 2
        for i in range(len(lp["polygon"]))]
    _levels = list(modeled_levels or [])
    for _h in holes:
        _levels += [float(_h["cx"]), float(_h["cy"])]
    for _sl in slots:
        _levels += [float(_sl["cx"]), float(_sl["cy"])]
    poly = profile["polygon"]
    origin = profile["origin"]
    count = 0
    total = 0.0
    for x1, y1, x2, y2 in profile["segs"]:
        seg = (x1 - origin[0], y1 - origin[1], x2 - origin[0], y2 - origin[1])
        length = math.hypot(seg[2] - seg[0], seg[3] - seg[1])
        if length < 4.0:
            continue
        mx, my = 0.5 * (seg[0] + seg[2]), 0.5 * (seg[1] + seg[3])
        if not _point_in_polygon((mx, my), poly, tol=0.3):
            continue
        if any(_dist_point_seg((mx, my), poly[i], poly[(i + 1) % len(poly)]) <= 0.45
               for i in range(len(poly))):
            continue
        if any(math.hypot(mx - h["cx"], my - h["cy"]) <= max(h["dias"]) * 0.75 + 0.5
               for h in holes):
            continue
        explained = False
        for sl in slots:
            hw = (sl["length"] / 2.0 + 0.6) if sl["angle_deg"] == 0 else (sl["width"] / 2.0 + 0.6)
            hh = (sl["width"] / 2.0 + 0.6) if sl["angle_deg"] == 0 else (sl["length"] / 2.0 + 0.6)
            if abs(mx - sl["cx"]) <= hw and abs(my - sl["cy"]) <= hh:
                explained = True
                break
        if explained:
            continue
        for lp in loops:
            lxs = [p[0] for p in lp["polygon"]]
            lys = [p[1] for p in lp["polygon"]]
            if min(lxs) - 0.6 <= mx <= max(lxs) + 0.6 \
                    and min(lys) - 0.6 <= my <= max(lys) + 0.6:
                explained = True
                break
        if explained:
            continue
        if any(rx0 - 0.6 <= mx <= rx1 + 0.6 and ry0 - 0.6 <= my <= ry1 + 0.6
               for rx0, ry0, rx1, ry1 in (explain_rects or [])):
            continue
        if classify_interior_segment(
                seg, polygon=poly, holes=holes,
                modeled_edges=_loop_edges,
                explain_rects=explain_rects or [],
                modeled_levels=_levels) is not None:
            continue
        if diagnosed is not None:
            _diag = interior_segment_diagnosis(
                seg, poly, label_values=label_values)
            if _diag is not None:
                diagnosed.append({**_diag, "seg": [round(v, 3)
                                                   for v in seg],
                                  "length_mm": round(length, 3)})
        count += 1
        total += length
    return count, round(total, 1)


def _nested_counterbored_slots(
    profile: Dict[str, Any],
) -> List[Dict[str, float]]:
    """Closed counterbored slots from nested parallel line pairs.

    Face-view evidence: two pairs of long parallel lines sharing a
    centreline and the same end-centre span — inner pair = through
    slot width, outer pair = counterbore width.  Slot overall length
    is span + width (semicircular ends centred at the line endpoints).
    Caller additionally requires a counterbore-slot callout, so plain
    nested rectangles/step lines never become counterbored slots.
    Coordinates are profile-relative.
    """
    ox, oy = profile["origin"]
    lines = []
    for x1, y1, x2, y2 in profile.get("raw_segs") or []:
        x1, x2 = x1 - ox, x2 - ox
        y1, y2 = y1 - oy, y2 - oy
        if abs(x1 - x2) < 0.25 and abs(y2 - y1) >= 8.0:
            lines.append({"orient": "V", "across": 0.5 * (x1 + x2),
                          "lo": min(y1, y2), "hi": max(y1, y2)})
        elif abs(y1 - y2) < 0.25 and abs(x2 - x1) >= 8.0:
            lines.append({"orient": "H", "across": 0.5 * (y1 + y2),
                          "lo": min(x1, x2), "hi": max(x1, x2)})
    pairs = []
    for i, a in enumerate(lines):
        for b in lines[i + 1:]:
            if a["orient"] != b["orient"]:
                continue
            width = abs(b["across"] - a["across"])
            if width < 3.0 or width > 0.85 * min(profile["length"],
                                                 profile["width"]):
                continue
            if abs(a["lo"] - b["lo"]) > 0.6 or abs(a["hi"] - b["hi"]) > 0.6:
                continue
            pairs.append({"orient": a["orient"],
                          "centre_across": 0.5 * (a["across"] + b["across"]),
                          "width": width,
                          "lo": 0.5 * (a["lo"] + b["lo"]),
                          "hi": 0.5 * (a["hi"] + b["hi"])})
    out: List[Dict[str, float]] = []
    for inner in pairs:
        for outer in pairs:
            if inner is outer or inner["orient"] != outer["orient"]:
                continue
            if abs(inner["centre_across"] - outer["centre_across"]) > 0.3:
                continue
            if outer["width"] < inner["width"] * 1.3:
                continue
            if abs(inner["lo"] - outer["lo"]) > 0.6 \
                    or abs(inner["hi"] - outer["hi"]) > 0.6:
                continue
            span = inner["hi"] - inner["lo"]
            centre_along = 0.5 * (inner["lo"] + inner["hi"])
            if inner["orient"] == "V":
                cx, cy, angle = inner["centre_across"], centre_along, 90.0
            else:
                cx, cy, angle = centre_along, inner["centre_across"], 0.0
            cand = {"cx": round(cx, 3), "cy": round(cy, 3),
                    "length": round(span + inner["width"], 3),
                    "width": round(inner["width"], 3),
                    "angle_deg": angle,
                    "counterbore_width": round(outer["width"], 3),
                    "counterbore_length": round(span + outer["width"], 3),
                    "span_mm": round(span, 3)}
            if not any(math.hypot(cand["cx"] - o["cx"],
                                  cand["cy"] - o["cy"]) <= 1.0
                       for o in out):
                out.append(cand)
    return out


def _counterbored_open_slots(
    profile: Dict[str, Any],
    view_w: float,
) -> List[Dict[str, float]]:
    """Open edge slots with counterbore from parallel line pairs.

    In the plate-face view, an open counterbored slot outside a raised
    central profile shows two nested pairs of horizontal lines sharing
    a centreline: inner pair = slot width, outer pair = counterbore
    width, both spanning from the footprint edge to the slot end
    centre.  Returns slots in view-bbox coordinates.
    """
    ox = profile["origin"][0]
    right_edge = ox + profile["length"]
    levels: List[Dict[str, float]] = []
    for x1, y1, x2, y2 in profile.get("raw_segs") or []:
        if abs(y1 - y2) > 0.25 or abs(x2 - x1) < 8.0:
            continue
        lo, hi = min(x1, x2), max(x1, x2)
        if hi <= ox + 0.5:
            side = -1
        elif lo >= right_edge - 0.5:
            side = 1
        else:
            continue
        y = 0.5 * (y1 + y2)
        lvl = next((lv for lv in levels
                    if lv["side"] == side and abs(lv["y"] - y) <= 0.3),
                   None)
        if lvl is None:
            levels.append({"side": side, "y": y, "lo": lo, "hi": hi})
        else:
            lvl["lo"] = min(lvl["lo"], lo)
            lvl["hi"] = max(lvl["hi"], hi)
    pairs: List[Dict[str, float]] = []
    for i, a in enumerate(levels):
        for b in levels[i + 1:]:
            if a["side"] != b["side"]:
                continue
            width = abs(b["y"] - a["y"])
            if width < 3.0 or width > 0.4 * profile["width"]:
                continue
            lo = max(a["lo"], b["lo"])
            hi = min(a["hi"], b["hi"])
            if hi - lo < 8.0:
                continue
            pairs.append({"side": a["side"],
                          "cy": 0.5 * (a["y"] + b["y"]),
                          "width": width, "lo": lo, "hi": hi})
    slots: List[Dict[str, float]] = []
    for inner in pairs:
        for outer in pairs:
            if inner is outer or inner["side"] != outer["side"]:
                continue
            if abs(inner["cy"] - outer["cy"]) > 0.3:
                continue
            if outer["width"] < inner["width"] * 1.3:
                continue
            # Slot end centre: inner end of the line span.
            x_end = inner["hi"] if inner["side"] < 0 else inner["lo"]
            cand = {"side": inner["side"], "cy": round(inner["cy"], 3),
                    "width": round(inner["width"], 3),
                    "counterbore_width": round(outer["width"], 3),
                    "x_end": round(x_end, 3)}
            if not any(s["side"] == cand["side"]
                       and abs(s["cy"] - cand["cy"]) <= 0.5
                       for s in slots):
                slots.append(cand)
    # Neighbouring slots' edges form a spurious wider nested pair
    # between them; accept smallest widths first and reject any
    # candidate whose counterbore y-range overlaps an accepted slot
    # on the same side.
    accepted: List[Dict[str, float]] = []
    for cand in sorted(slots, key=lambda s: s["width"]):
        lo = cand["cy"] - cand["counterbore_width"] / 2.0
        hi = cand["cy"] + cand["counterbore_width"] / 2.0
        if any(s["side"] == cand["side"]
               and lo < s["cy"] + s["counterbore_width"] / 2.0 - 0.3
               and hi > s["cy"] - s["counterbore_width"] / 2.0 + 0.3
               for s in accepted):
            continue
        accepted.append(cand)
    return sorted(accepted, key=lambda s: (s["side"], s["cy"]))


def _slot_counterbore_depth(
    parsed: Dict[str, Any],
    base_thickness: float,
) -> Optional[Tuple[float, str]]:
    """Counterbore depth from DEEP callout (+ dual-unit partner).

    A dual pair (e.g. 2.67mm / [0.11in] DEEP) differs by inch
    rounding; the midpoint lies within ±0.1 mm of both labels.
    """
    texts = [str(r.get("text") if isinstance(r, dict) else r)
             for r in (parsed.get("remaining_callouts") or [])]
    joined = " ".join(texts).upper()
    if "COUNTERBORE" not in joined or "SLOT" not in joined:
        return None
    deep_vals: List[float] = []
    for txt in texts:
        if "DEEP" not in txt.upper():
            continue
        for m in _re.finditer(r"(\d+(?:\.\d+)?)\s*(mm|in)?", txt, _re.I):
            val = float(m.group(1))
            if (m.group(2) or "").lower() == "in":
                val *= 25.4
            if 0.3 < val < base_thickness:
                deep_vals.append(round(val, 3))
    if not deep_vals:
        return None
    depth = deep_vals[0]
    evidence = f"counterbored slot depth callout {depth:g} mm"
    for txt in texts:
        m = _re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*mm\s*", txt, _re.I)
        if m:
            partner = float(m.group(1))
            if 0.3 < partner < base_thickness \
                    and abs(partner - depth) <= 0.25:
                depth = round(0.5 * (partner + depth), 3)
                evidence = (f"counterbored slot dual depth callout "
                            f"{partner:g} mm / {deep_vals[0]:g} mm "
                            f"(midpoint {depth:g} mm)")
                break
    if not 0.5 < depth < base_thickness - 0.3:
        return None
    return depth, evidence


# ---------------------------------------------------------------------------
# Phase 14 round 3: drawing-axis orientation for profile builders.
#
# Builders construct in a local frame (e.g. bent bracket width/leg_h/
# leg_v), but CHECK_A/B/C compare the labeled front/side/top crops
# against the model X-Z / Y-Z / X-Y projections.  When the labeled
# views are rotated relative to the builder's canonical frame (front
# view is the L elevation, wall face is labelled top, ...), the solid
# must be re-axed so each labeled view is the projection it claims to
# be.  The permutation is chosen generically: the one under which the
# most labeled views show exactly the two local axes that view
# depicts (rotation within a view is verifier-invariant, mirroring is
# not, so signs form a proper rotation and bend/wall sides are kept).
# Profile-plane convention mirrors cad_engine PROFILE_PLANE_AXES:
# plane -> (u_axis, v_axis, normal_axis); spec.length = u extent,
# spec.width = v extent, spec.height = extrusion thickness.
_PROFILE_PLANE_AXES = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}
_PROFILE_PLANE_FOR_VIEW = {"top": "XY", "front": "XZ", "side": "YZ"}
_VIEW_PROJ_AXES = {"front": (0, 2), "side": (1, 2), "top": (0, 1)}


def _choose_axis_perm(
    view_local_axes: List[Tuple[str, Tuple[int, int]]],
    prefer_up_axis: Optional[int] = None,
) -> Tuple[int, int, int]:
    """perm[local_axis] = drawing axis, maximising labeled-view matches.

    view_local_axes: (view label, (local axis shown horizontally,
    local axis shown vertically)) for each labeled view.  A view
    matches when its two local axes land on that label's projection
    axes (order free: in-view rotation is allowed).  Ties prefer the
    local up axis on Z, then the identity permutation.
    """
    import itertools as _it
    best, best_key = (0, 1, 2), None
    for perm in _it.permutations((0, 1, 2)):
        score = 0
        for label, (a, b) in view_local_axes:
            proj = _VIEW_PROJ_AXES.get(label)
            if proj and {perm[a], perm[b]} == set(proj):
                score += 1
        key = (score,
               1 if prefer_up_axis is not None
               and perm[prefer_up_axis] == 2 else 0,
               1 if perm == (0, 1, 2) else 0)
        if best_key is None or key > best_key:
            best, best_key = perm, key
    return best


def _axis_signs(perm: Tuple[int, int, int],
                desired: Dict[int, int]) -> Tuple[int, int, int]:
    """Signs per local axis: desired honoured, last free axis set so
    the transform is a proper rotation (det +1, never a mirror)."""
    # det sign of the permutation itself.
    inv = sum(1 for i in range(3) for j in range(i + 1, 3)
              if perm[i] > perm[j])
    perm_sign = -1 if inv % 2 else 1
    signs = [0, 0, 0]
    for axis, sign in desired.items():
        signs[axis] = 1 if sign >= 0 else -1
    free = [a for a in range(3) if signs[a] == 0]
    for axis in free[:-1]:
        signs[axis] = 1
    if free:
        prod = perm_sign
        for axis in range(3):
            if axis != free[-1]:
                prod *= signs[axis]
        signs[free[-1]] = prod  # det = perm_sign * prod(signs) = +1
    return tuple(signs)  # type: ignore[return-value]


def _reorient_ops_feats(
    ops: List[Dict[str, Any]],
    feats: List[Dict[str, Any]],
    perm: Tuple[int, int, int],
    signs: Tuple[int, int, int],
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    """Rigidly re-axis operation sketch planes + feature positions.

    Sketch entity coordinates are invariant: each plane's origin,
    normal and x_dir transform with the geometry, so the sketch
    basis (x_dir, normal x x_dir) carries the entities along.
    """
    if perm == (0, 1, 2) and signs == (1, 1, 1) \
            and all(abs(t) < 1e-9 for t in translation):
        return

    def vec(v, translate=False):
        out = [0.0, 0.0, 0.0]
        for local_axis in range(3):
            out[perm[local_axis]] = signs[local_axis] * float(v[local_axis])
        if translate:
            out = [out[i] + translation[i] for i in range(3)]
        return [round(x, 3) for x in out]

    for op in ops:
        plane = op.get("sketch_plane")
        if not isinstance(plane, dict):
            continue
        if len(plane.get("origin") or []) == 3:
            plane["origin"] = vec(plane["origin"], translate=True)
        if len(plane.get("normal") or []) == 3:
            plane["normal"] = vec(plane["normal"])
            n = plane["normal"]
            plane["plane"] = ("YZ" if abs(n[0]) > 0.9 else
                              "XZ" if abs(n[1]) > 0.9 else "XY")
            plane["kind"] = "face"
            plane["offset"] = 0.0
        if len(plane.get("x_dir") or []) == 3:
            plane["x_dir"] = vec(plane["x_dir"])
    for feat in feats:
        if len(feat.get("position_mm") or []) == 3:
            feat["position_mm"] = vec(feat["position_mm"], translate=True)
        if len(feat.get("orientation") or []) == 3:
            feat["orientation"] = vec(feat["orientation"])


def _profile_plane_frame(
    perm: Tuple[int, int, int],
    signs: Tuple[int, int, int],
    base_axes: Tuple[int, int],
    base_centre_local: Tuple[float, float, float],
    thickness: float,
    centred_normal: bool = False,
) -> Tuple[str, Tuple[int, int], Tuple[float, float, float]]:
    """cad_engine profile plane for a base face after re-axing.

    base_axes are the local axes spanning the base profile polygon
    (centred coordinates); the remaining local axis is its extrusion
    normal.  Returns (plane, (u_local_axis, v_local_axis),
    translation) where translation maps the local base centre onto
    the cad_engine base solid centre (u/v centred; normal centred
    for XY/YZ and plate_with_holes, [-thickness, 0] for custom XZ).
    """
    normal_local = next(a for a in range(3) if a not in base_axes)
    drawing = {perm[a] for a in base_axes}
    plane = next(name for name, axes in _PROFILE_PLANE_AXES.items()
                 if {axes[0], axes[1]} == drawing)
    u_axis, v_axis, normal_axis = _PROFILE_PLANE_AXES[plane]
    u_local = next(a for a in base_axes if perm[a] == u_axis)
    v_local = next(a for a in base_axes if perm[a] == v_axis)
    cad_centre = [0.0, 0.0, 0.0]
    if plane == "XZ" and not centred_normal:
        cad_centre[normal_axis] = -thickness / 2.0
    rotated_centre = [0.0, 0.0, 0.0]
    for local_axis in range(3):
        rotated_centre[perm[local_axis]] = \
            signs[local_axis] * base_centre_local[local_axis]
    translation = tuple(round(cad_centre[i] - rotated_centre[i], 3)
                        for i in range(3))
    return plane, (u_local, v_local), translation  # type: ignore[return-value]


def _envelope_drawing_axes(
    perm: Tuple[int, int, int],
    extents_local: Tuple[float, float, float],
) -> List[float]:
    """Envelope extents in drawing (X, Y, Z) order."""
    out = [0.0, 0.0, 0.0]
    for local_axis in range(3):
        out[perm[local_axis]] = round(float(extents_local[local_axis]), 3)
    return out


def _try_build_stepped_wing_plate(
    view: Dict[str, Any],
    profile: Dict[str, Any],
    holes: List[Dict[str, Any]],
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    base_thickness: float,
    notes: List[str],
) -> Optional[Tuple[Tuple[ParametricModelSpec, List[Dict[str, Any]]],
                    List[str]]]:
    """Raised-boss plate with counterbored open wing slots.

    Evidence required: a stepped front elevation as wide as the
    footprint (3 levels: base wing level + raised boss span with
    wings both sides); the boss span corroborated in the top view
    (either the extracted profile IS the boss face, or the profile
    is the full footprint and boss edge lines span the top-view
    height at the elevation's boss span); >=2 counterbored open
    slots from nested line pairs, at least one per wing; and a DEEP
    counterbore-slot depth callout.  Base/total heights come from
    the elevation levels snapped to linear dims — the caller's
    thickness may evidence either the base level or the total
    (front-extent) level, but must match one of them.  Anything
    less returns None (generic plate path).
    """
    view_w = view["w"] * mm_per_pt
    view_h = view["h"] * mm_per_pt
    ox, oy = profile["origin"]
    if abs(profile["width"] - view_h) > 1.0 or abs(oy) > 1.0:
        return None
    front = views_by_type.get("front")
    if front is None:
        return None
    fprof = _extract_view_profile(front, mm_per_pt)
    if fprof is None or abs(fprof["length"] - view_w) > 1.5:
        return None
    fpoly = [(x + fprof["origin"][0], y + fprof["origin"][1])
             for x, y in fprof["polygon"]]
    levels = sorted({round(y, 3) for _, y in fpoly})
    if len(levels) != 3:
        return None
    base_rel = levels[1] - levels[0]
    total_rel = levels[2] - levels[0]
    boss_xs = [x for x, y in fpoly if abs(y - levels[2]) <= 0.3]
    if not boss_xs:
        return None
    bx0, bx1 = min(boss_xs), max(boss_xs)
    if bx0 < 7.0 or view_w - bx1 < 7.0 or bx1 - bx0 < 7.0:
        return None
    # Boss span corroboration in the top view, two extraction shapes.
    if abs(bx0 - ox) <= 1.0 \
            and abs(bx1 - (ox + profile["length"])) <= 1.0:
        boss_ox, boss_len_raw = ox, profile["length"]
    elif abs(ox) <= 1.0 and abs(profile["length"] - view_w) <= 1.0:
        # Footprint profile: boss edge lines must span (nearly) the
        # full top-view height at both elevation boss-span edges.
        def _boss_edge(x_edge: float) -> bool:
            return any(
                abs(x1 - x2) <= 0.25 and abs(0.5 * (x1 + x2) - x_edge) <= 1.0
                and abs(y2 - y1) >= 0.8 * profile["width"]
                for x1, y1, x2, y2 in profile.get("raw_segs") or [])
        if not (_boss_edge(bx0) and _boss_edge(bx1)):
            return None
        boss_ox, boss_len_raw = bx0, bx1 - bx0
    else:
        return None
    boss_profile = {**profile, "origin": (boss_ox, oy),
                    "length": boss_len_raw}
    slots = _counterbored_open_slots(boss_profile, view_w)
    if len(slots) < 2 or {s["side"] for s in slots} != {-1, 1}:
        return None

    def snap(value: float, tol: float = 0.3) -> float:
        cands = [float(d["value_mm"])
                 for d in (parsed.get("linear_dims") or [])
                 if abs(float(d["value_mm"]) - value) <= tol]
        return round(min(cands, key=lambda v: abs(v - value)), 3) \
            if cands else round(value, 3)

    length = snap(view_w)
    width = snap(profile["width"])
    boss_len = snap(boss_len_raw)
    boss_wid = snap(profile["width"])
    total_h = snap(total_rel)
    base_snapped = snap(base_rel)
    # Caller thickness must evidence the base or the total level;
    # the modeled base is the elevation's base level either way.
    if min(abs(base_thickness - base_rel),
           abs(base_thickness - base_snapped),
           abs(base_thickness - total_rel),
           abs(base_thickness - total_h)) > 0.35:
        return None
    base_thickness = base_snapped
    boss_h = round(total_h - base_thickness, 3)
    if boss_h <= 0.5:
        return None
    depth_ev = _slot_counterbore_depth(parsed, base_thickness)
    if depth_ev is None:
        return None
    cb_depth, cb_evidence = depth_ev
    sx = length / view_w
    sy = width / profile["width"]
    # Corner chamfer leg from diagonal boundary segments.
    chamfer = 0.0
    for x1, y1, x2, y2 in profile.get("raw_segs") or []:
        if abs(x2 - x1) > 1.5 and abs(y2 - y1) > 1.5 \
                and abs(abs(x2 - x1) - abs(y2 - y1)) <= 0.4 \
                and min(x1, x2) <= 6.0 and min(y1, y2) <= 6.0:
            chamfer = max(chamfer, abs(x2 - x1))
    c = chamfer * sx
    if c > 0.5:
        foot = [(c, 0), (length - c, 0), (length, c), (length, width - c),
                (length - c, width), (c, width), (0, width - c), (0, c)]
    else:
        foot = [(0, 0), (length, 0), (length, width), (0, width)]
    polygon = [[round(x - length / 2.0, 3), round(y - width / 2.0, 3)]
               for x, y in foot]
    ops: List[Dict[str, Any]] = []
    features_meta: List[Dict[str, Any]] = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": "top", "explicit_or_inferred": "explicit",
        "params": {"length_mm": length, "width_mm": width,
                   "height_mm": total_h, "thickness_mm": base_thickness,
                   "boss_length_mm": boss_len, "boss_width_mm": boss_wid,
                   "boss_height_mm": boss_h},
    }]
    boss_cx = (boss_ox + boss_len_raw / 2.0) * sx - length / 2.0
    ops.append({
        "id": "boss_1", "name": f"Boss {boss_len:g}×{boss_wid:g} mm",
        "op_type": "extrude_boss",
        "sketch_plane": {"kind": "plane", "plane": "XY",
                         "offset": round(base_thickness / 2.0, 3),
                         "origin": [0, 0, round(base_thickness / 2.0, 3)],
                         "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
        "entities": [{"id": "boss_1_e", "kind": "rect",
                      "cx": round(boss_cx, 3), "cy": 0.0,
                      "w": boss_len, "h": boss_wid}],
        "constraints": [],
        "params": {"depth": boss_h, "direction": "+", "both": False},
    })
    features_meta.append({
        "id": "boss_1", "feature_type": "boss", "source_view": "front",
        "explicit_or_inferred": "explicit",
        "params": {"length_mm": boss_len, "width_mm": boss_wid,
                   "height_mm": boss_h},
    })
    for hi, h in enumerate(holes):
        hid = f"hole_{hi + 1}"
        hx = round((h["cx"] + ox) * sx - length / 2.0, 3)
        hy = round(h["cy"] * sy - width / 2.0, 3)
        features_meta.append({
            "id": hid, "feature_type": "through_hole",
            "position_mm": [hx, hy, 0.0], "orientation": [0.0, 0.0, 1.0],
            "source_view": "top", "explicit_or_inferred": "explicit",
            "position_source": "vector_pdf_chain",
            "params": {"diameter_mm": h["diameter"], "depth_mm": total_h,
                       "x_from_left_mm": round((h["cx"] + ox) * sx, 3),
                       "y_from_bottom_mm": round(h["cy"] * sy, 3),
                       "x_from_centre_mm": abs(hx),
                       "y_from_centre_mm": abs(hy),
                       **({"concentric_dias_mm": h["dias"],
                           "thread_depiction": h["thread_depiction"]}
                          if h.get("thread_depiction") else {})},
        })
        ops.append({
            "id": hid, "name": f"Hole Ø{h['diameter']:g} mm",
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "XY",
                             "offset": round(base_thickness / 2.0
                                             + boss_h + 2.0, 3),
                             "origin": [0, 0, round(base_thickness / 2.0
                                                    + boss_h + 2.0, 3)],
                             "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "entities": [{"id": f"{hid}_c", "kind": "circle",
                          "cx": hx, "cy": hy,
                          "r": round(h["diameter"] / 2.0, 3)}],
            "constraints": [],
            "params": {"depth": total_h + 4.0, "direction": "-",
                       "both": False},
        })
    for si, sl in enumerate(slots):
        sid = f"slot_{si + 1}"
        # Obround: inner semicircle centre at slot end, outer centre
        # beyond the footprint edge so the slot opens through it.
        if sl["side"] < 0:
            inner_cx, outer_cx = sl["x_end"] * sx, -1.0
        else:
            inner_cx = sl["x_end"] * sx
            outer_cx = length + 1.0
        cy = round(sl["cy"] * sy - width / 2.0, 3)
        for suffix, wdt, depth, feat_type in (
                ("", sl["width"], base_thickness + 4.0, "slot"),
                ("_counterbore", sl["counterbore_width"], cb_depth + 2.0,
                 "counterbore_slot")):
            ent_len = abs(inner_cx - outer_cx) + wdt
            ent_cx = 0.5 * (inner_cx + outer_cx) - length / 2.0
            oid = sid + suffix
            ops.append({
                "id": oid,
                "name": (f"Slot {wdt:g} mm" if not suffix else
                         f"Counterbored slot Ø{wdt:g}×{cb_depth:g} mm"),
                "op_type": "extrude_cut",
                "sketch_plane": {"kind": "plane", "plane": "XY",
                                 "offset": round(base_thickness / 2.0
                                                 + 2.0, 3),
                                 "origin": [0, 0,
                                            round(base_thickness / 2.0
                                                  + 2.0, 3)],
                                 "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                "entities": [{"id": f"{oid}_e", "kind": "slot",
                              "cx": round(ent_cx, 3), "cy": cy,
                              "length": round(ent_len, 3),
                              "width": wdt, "angle_deg": 0.0}],
                "constraints": [],
                "params": {"depth": round(depth, 3), "direction": "-",
                           "both": False},
            })
            features_meta.append({
                "id": oid, "feature_type": feat_type,
                "position_mm": [round(ent_cx, 3), cy, 0.0],
                "orientation": [0.0, 0.0, 1.0], "source_view": "top",
                "explicit_or_inferred": "explicit",
                "params": {"length_mm": round(ent_len, 3),
                           "width_mm": wdt,
                           "depth_mm": (base_thickness if not suffix
                                        else cb_depth),
                           **({"counterbore_depth_mm": cb_depth,
                               "depth_evidence": cb_evidence}
                              if suffix else {})},
            })
    spec = ParametricModelSpec(
        part_type="custom_profile",
        part_name=(f"Stepped Wing Plate ({length:g}×{width:g}×"
                   f"{total_h:g} mm)"),
        units="mm", projection=projection,
        length=length, width=width, height=base_thickness,
        profile_polygon=polygon,
        hole_pattern_type="none", hole_pattern_count=0,
        operations=ops,
        feature_graph={"source": "vector_pdf_generic_plate",
                       "profile_plane": "XY", "profile_view": "top",
                       "stepped_wing_plate": True,
                       "total_height_mm": total_h,
                       "boss_height_mm": boss_h,
                       "counterbore_slot_depth_evidence": cb_evidence},
    )
    return (spec, features_meta), notes


def _apply_bound_hole_spacings(
    holes: List[Dict[str, Any]],
    bound: List[Dict[str, Any]],
    poly: List[Tuple[float, float]],
    notes: List[str],
) -> List[Dict[str, Any]]:
    """Place face holes at dimensioned spacings from bound ±tol dims.

    Catalog sheets are often drawn anisotropically / not to scale:
    the drawn hole spacing can sit outside the printed tolerance
    band while the dimension label is authoritative.  A bound
    tolerance dimension is applied only when it uniquely identifies
    one pair of hole coordinate groups on one face axis (best
    residual within max(0.75 mm, 3x tolerance) and 1.5% of value,
    next distinct group pair at least 0.25 mm worse).  Group shifts
    solve all applied constraints on the axis exactly, anchored to
    the hole-count-weighted centroid (no absolute position is
    invented).  Ambiguous or inconsistent constraints whose drawn
    spacing lies outside the stated band block with a precise
    question instead of being silently consumed by value matching.
    Returns the applied spacing records (evidence for feature_graph).
    """
    applied: List[Dict[str, Any]] = []
    if len(holes) < 2:
        return applied
    tol_dims = []
    for rec in bound or []:
        if rec.get("kind") != "tolerance_dimension":
            continue
        val, tol = rec.get("value_mm"), rec.get("tolerance")
        if isinstance(val, (int, float)) and isinstance(tol, (int, float)) \
                and float(val) > 0 and float(tol) > 0:
            tol_dims.append((float(val), float(tol), str(rec.get("text") or "")))
    if not tol_dims:
        return applied
    for axis, key in ((0, "cx"), (1, "cy")):
        # Coordinate groups on this axis (a hole column/row shares one
        # coordinate; the spacing constraint moves the whole group).
        groups: List[Dict[str, Any]] = []
        for hi, h in enumerate(holes):
            grp = next((g for g in groups
                        if abs(g["coord"] - h[key]) <= 0.4), None)
            if grp is None:
                grp = {"coord": h[key], "holes": []}
                groups.append(grp)
            grp["holes"].append(hi)
        if len(groups) < 2:
            continue
        constraints = []
        for val, tol, text in tol_dims:
            cands = []
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    spacing = abs(groups[j]["coord"] - groups[i]["coord"])
                    resid = spacing - val
                    if abs(resid) <= max(0.75, 3.0 * tol) \
                            and abs(resid) <= 0.015 * val:
                        cands.append((abs(resid), i, j, spacing))
            if not cands:
                continue
            cands.sort()
            best = cands[0]
            if len(cands) > 1 and cands[1][0] <= best[0] + 0.25:
                if best[0] > tol:
                    notes.append(
                        f"Hole spacing dimension '{text}' ({val:g}±{tol:g} mm) "
                        f"matches multiple drawn hole spacings on the "
                        f"{'x' if axis == 0 else 'y'} axis and the modeled "
                        f"spacing {best[3]:g} mm lies outside the stated "
                        "tolerance band — confirm which hole pair it "
                        "dimensions before VERIFIED.")
                continue
            _, i, j, spacing = best
            lo, hi_g = (i, j) if groups[i]["coord"] <= groups[j]["coord"] \
                else (j, i)
            constraints.append({"lo": lo, "hi": hi_g, "value": val,
                                "tol": tol, "text": text,
                                "drawn": round(spacing, 3)})
        if not constraints:
            continue
        # Solve group shifts: shift_hi - shift_lo = value - drawn,
        # weighted-centroid anchor sum(count_g * shift_g) = 0 over
        # involved groups.  Normal equations, Gaussian elimination.
        involved = sorted({c["lo"] for c in constraints}
                          | {c["hi"] for c in constraints})
        idx = {g: k for k, g in enumerate(involved)}
        n = len(involved)
        rows = []
        for c in constraints:
            row = [0.0] * n
            row[idx[c["hi"]]] = 1.0
            row[idx[c["lo"]]] = -1.0
            rows.append((row, c["value"] - c["drawn"]))
        anchor = [float(len(groups[g]["holes"])) for g in involved]
        rows.append((anchor, 0.0))
        # Least squares via normal equations (anchor weighted heavily
        # only through its hole counts; constraints are exact when
        # consistent, checked below).
        ata = [[sum(r[0][a] * r[0][b] for r in rows) for b in range(n)]
               for a in range(n)]
        atb = [sum(r[0][a] * r[1] for r in rows) for a in range(n)]
        # Gaussian elimination with partial pivoting.
        aug = [ata[a] + [atb[a]] for a in range(n)]
        singular = False
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
            if abs(aug[piv][col]) < 1e-9:
                singular = True
                break
            aug[col], aug[piv] = aug[piv], aug[col]
            for r in range(n):
                if r != col and abs(aug[r][col]) > 1e-12:
                    factor = aug[r][col] / aug[col][col]
                    aug[r] = [v - factor * aug[col][k]
                              for k, v in enumerate(aug[r])]
        if singular:
            continue
        shifts = {involved[a]: aug[a][n] / aug[a][a] for a in range(n)}
        # Consistency: every constraint met within 0.05 mm, shifts
        # are scale corrections (<= 1 mm), holes stay in profile.
        if any(abs((shifts[c["hi"]] - shifts[c["lo"]])
                   - (c["value"] - c["drawn"])) > 0.05
               for c in constraints) \
                or any(abs(s) > 1.0 for s in shifts.values()):
            for c in constraints:
                if abs(c["drawn"] - c["value"]) > c["tol"]:
                    notes.append(
                        f"Hole spacing dimension '{c['text']}' "
                        f"({c['value']:g}±{c['tol']:g} mm) is inconsistent "
                        f"with the other dimensioned hole spacings "
                        f"(drawn spacing {c['drawn']:g} mm outside the "
                        "stated band) — confirm hole positions before "
                        "VERIFIED.")
            continue
        moved = []
        for g, shift in shifts.items():
            for hi in groups[g]["holes"]:
                new = dict(holes[hi])
                new[key] = round(holes[hi][key] + shift, 3)
                moved.append((hi, new))
        if any(not _point_in_polygon(
                (new["cx"], new["cy"]), poly, tol=0.3)
               for _, new in moved):
            continue
        for hi, new in moved:
            holes[hi][key] = new[key]
            holes[hi]["position_source"] = "bound_spacing_dimension"
        for c in constraints:
            applied.append({
                "text": c["text"], "axis": "x" if axis == 0 else "y",
                "spacing_mm": c["value"], "tolerance_mm": c["tol"],
                "drawn_spacing_mm": c["drawn"]})
    return applied


def _try_build_generic_plate(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
) -> Tuple[Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]], List[str]]:
    """Extrude plate-face profile by evidenced thickness; cut holes/slots/loops."""
    leaders = parsed.get("leader_callouts") or []
    if any(lc["kind"] in ("floor_thickness", "keyway") for lc in leaders):
        return None, []
    reasons: List[str] = []
    profile_types = [vt for vt in ("top", "front", "side") if vt in views_by_type]
    if not profile_types:
        return None, ["Generic plate/bracket: no top/front/side profile view "
                      "segmented (detail/section only) — plate profile and "
                      "thickness not determined."]
    for profile_type in profile_types:
        view = views_by_type[profile_type]
        profile = _extract_view_profile(view, mm_per_pt)
        if profile is None:
            reasons.append(
                f"Generic plate: {profile_type} view outer profile could not be "
                "closed from segmented geometry — profile not determined.")
            continue
        # A segmenter-flagged plan profile (not isometric-suspect) is a
        # real plate face even when its outline is diagonal-dominated
        # (torque-arm / lever plan shapes); the diagonal-fraction
        # rejection only guards unflagged isometric/detail views.
        _diag_limit = 0.65 if (view.get("plan_profile_likely")
                               and not view.get("isometric_suspect")) else 0.25
        if _profile_long_diagonal_frac(profile) > _diag_limit:
            reasons.append(
                f"Generic plate: {profile_type} view profile is dominated by "
                "long diagonal edges (isometric/detail view, not a plate face).")
            continue
        notes: List[str] = []
        _snap_circular_profile_to_leader(profile, leaders)
        holes = _assign_profile_circles(
            profile, leaders, profile_type, notes, note_counterbore=False,
            evidence_texts=tuple(
                str(r.get("text") if isinstance(r, dict) else r)
                for r in (parsed.get("remaining_callouts") or [])),
            snap_values=tuple(
                float(b["value_mm"]) for b in (parsed.get("_bound_callouts") or [])
                if isinstance(b.get("value_mm"), (int, float))),
            thin_segs=_thin_segs_in_view(view, parsed, mm_per_pt),
            pcd_values=_bound_pcd_values(parsed))
        slots = []
        for sl in _detect_slots_with_thin(view, parsed, mm_per_pt):
            cx = sl["cx"] - profile["origin"][0]
            cy = sl["cy"] - profile["origin"][1]
            cand = {**sl, "cx": round(cx, 3), "cy": round(cy, 3)}
            if _valid_interior_slot(cand, profile):
                slots.append(cand)
        loops = []
        # Hex-socket fastener depictions / hole-outline loops around
        # modeled holes are assigned geometry, not unknown bosses:
        # collected here and reported as one precise question (the
        # counterbore/countersink depth and through diameter under a
        # depicted fastener head are not dimensioned by the loop).
        hex_socket_holes: List[Dict[str, Any]] = []
        for lp in profile["loops"]:
            lxs = [p[0] for p in lp["polygon"]]
            lys = [p[1] for p in lp["polygon"]]
            lw, lh = max(lxs) - min(lxs), max(lys) - min(lys)
            lcx, lcy = 0.5 * (min(lxs) + max(lxs)), 0.5 * (min(lys) + max(lys))
            if lw < 3.0 or lh < 3.0 or lp["area"] < 16.0:
                continue
            # Slot loop: prefer the exact extracted loop polygon over
            # the approximate slot entity (detector length/centre drift).
            slot_like = False
            for sl in list(slots):
                if math.hypot(lcx - sl["cx"], lcy - sl["cy"]) <= 3.5 \
                        and abs(lw - (sl["length"] if sl["angle_deg"] == 0 else sl["width"])) <= 6.0 \
                        and abs(lh - (sl["width"] if sl["angle_deg"] == 0 else sl["length"])) <= 6.0:
                    slots.remove(sl)
                    slot_like = True
                    break
            _host = next((h for h in holes
                          if math.hypot(h["cx"] - lcx, h["cy"] - lcy) <= 0.6),
                         None)
            if _host is not None:
                _hd = max(_host["dias"])
                # Loop tracing the hole circle itself (tessellation
                # face): explained by the modeled hole.
                if 0.8 * _hd <= max(lw, lh) <= 1.02 * _hd \
                        and lp["area"] >= 0.65 * math.pi / 4.0 * _hd * _hd:
                    continue
                # Regular hexagon inside the host circles: hex socket
                # of a depicted fastener head.
                _pts = lp["polygon"]
                if len(_pts) == 6 and max(lw, lh) < _hd:
                    _sides = [math.hypot(_pts[i][0] - _pts[i - 1][0],
                                         _pts[i][1] - _pts[i - 1][1])
                              for i in range(6)]
                    if min(_sides) > 0.7 * max(_sides):
                        _host["hex_socket_mm"] = round(max(lw, lh), 3)
                        hex_socket_holes.append(_host)
                        continue
            if any(min(lxs) - 0.5 <= h["cx"] <= max(lxs) + 0.5
                   and min(lys) - 0.5 <= h["cy"] <= max(lys) + 0.5
                   and max(lw, lh) < 3.0 * max(h["dias"]) for h in holes):
                # Counterbore outline loop merged with the pitch-
                # circle centreline: minor extent equals a modeled
                # concentric diameter of the host hole.
                _cb_host = next(
                    (h for h in holes if len(h["dias"]) >= 2
                     and math.hypot(h["cx"] - lcx, h["cy"] - lcy)
                     <= max(lw, lh) / 2.0
                     and any(abs(min(lw, lh) - d)
                             <= max(1.0, 0.1 * d)
                             for d in h["dias"])), None)
                if _cb_host is not None:
                    continue
                notes.append(
                    f"Interior loop {lw:g}×{lh:g} mm around hole at "
                    f"({lcx:g}, {lcy:g}) mm (boss/counterbore outline?) not modeled.")
                continue
            if lp["area"] > 0.45 * profile["area"]:
                notes.append(
                    f"Interior loop {lw:g}×{lh:g} mm covers "
                    f"{lp['area'] / profile['area'] * 100:.0f}% of the plate face — "
                    "pocket/shell vs through cutout not determined; not cut.")
                continue
            loops.append({**lp, "w": round(lw, 3), "h": round(lh, 3),
                          "cx": round(lcx, 3), "cy": round(lcy, 3),
                          "slot_like": slot_like})
        # Nested counterbored slot (callout + nested line pairs):
        # through slot + counterbore width from geometry; depth is
        # resolved later from callout/companion evidence or blocks.
        counterbored_slot_callout = any(
            "COUNTERBORE" in str(r.get("text") if isinstance(r, dict) else r).upper()
            and "SLOT" in str(r.get("text") if isinstance(r, dict) else r).upper()
            for r in (parsed.get("remaining_callouts") or []))
        if counterbored_slot_callout:
            for nsl in _nested_counterbored_slots(profile):
                if _valid_interior_slot(nsl, profile):
                    slots = [sl for sl in slots
                             if math.hypot(sl["cx"] - nsl["cx"],
                                           sl["cy"] - nsl["cy"]) > 2.0]
                    slots.append(nsl)
        if hex_socket_holes:
            _hdias = sorted({d for h in hex_socket_holes for d in h["dias"]})
            _sock = hex_socket_holes[0]["hex_socket_mm"]
            notes.append(
                f"{len(hex_socket_holes)} hex-socket fastener depiction(s) "
                f"(socket {_sock:g} mm across corners) inside "
                f"Ø{', Ø'.join(f'{d:g}' for d in _hdias)} mm circle(s) — "
                "counterbore/countersink depth and through-hole diameter "
                "under the fastener head not dimensioned; confirm before "
                "VERIFIED.")
        measures: List[float] = [profile["length"], profile["width"]]
        vx = sorted({p[0] for p in profile["polygon"]})
        vy = sorted({p[1] for p in profile["polygon"]})
        measures += [b - a for i, a in enumerate(vx) for b in vx[i + 1:]]
        measures += [b - a for i, a in enumerate(vy) for b in vy[i + 1:]]
        # Hole diameters are not face measures: a stock thickness dim
        # near a tap-drill diameter is still thickness evidence.
        measures += [h["cx"] for h in holes] + [h["cy"] for h in holes]
        measures += [sl["width"] for sl in slots] + [sl["length"] for sl in slots]
        measures += [sl["cx"] for sl in slots] + [sl["cy"] for sl in slots]
        measures += [lp["w"] for lp in loops] + [lp["h"] for lp in loops]
        measures += [lp["cx"] for lp in loops] + [lp["cy"] for lp in loops]
        for lp in loops:
            measures += [min(p[0] for p in lp["polygon"]),
                         min(p[1] for p in lp["polygon"])]
        thickness, evidence = _generic_plate_thickness(
            profile_type, profile, views_by_type, parsed, mm_per_pt, measures)
        if thickness is not None and evidence.startswith("stepped companion"):
            _shank_explained = False
            if hex_socket_holes:
                for _vt, _cv in views_by_type.items():
                    if _vt == profile_type or _vt not in ("top", "front", "side", "section"):
                        continue
                    _cp = _extract_view_profile(_cv, mm_per_pt)
                    if _cp is None:
                        continue
                    for _shared, _rows in (
                            (_cp["width"], [h["cy"] for h in hex_socket_holes]),
                            (_cp["length"], [h["cx"] for h in hex_socket_holes])):
                        _plate_shared = profile["width"] if _rows is not None and _shared == _cp["width"] else profile["length"]
                        if abs(_shared - _plate_shared) > max(1.5, _plate_shared * 0.03):
                            continue
                        _axis = 1 if _shared == _cp["width"] else 0
                        _thick_axis = 1 - _axis
                        # Protrusion bands: polygon edges crossing the
                        # plate-face level bound each protrusion; pair
                        # the crossing coordinates along the shared axis.
                        _poly = _cp["polygon"]
                        _coords = sorted(
                            _poly[i][_axis] for i in range(len(_poly))
                            if (_poly[i][_thick_axis] > thickness + 0.5)
                            != (_poly[i - 1][_thick_axis] > thickness + 0.5))
                        _bands = [[_coords[i], _coords[i + 1]]
                                  for i in range(0, len(_coords) - 1, 2)]
                        if _bands and all(
                                any(abs(0.5 * (a + b) - r) <= 1.0
                                    for a, b in _bands)
                                for r in set(round(r, 1) for r in _rows)):
                            _shank_explained = True
            if not _shank_explained:
                notes.append(
                    f"Plate thickness {thickness:g} mm from {evidence}; "
                    "companion elevation step/protrusion geometry beyond "
                    "the plate face is not modeled — confirm step geometry "
                    "before VERIFIED.")
        thickness_undetermined = False
        if thickness is None:
            # Single-view plate: face profile + evidenced holes are
            # determined, thickness is not.  Build the face at a
            # disclosed placeholder thickness with one precise
            # question (never VERIFIED) instead of no solid at all.
            _extents_dimmed = all(
                any(abs(float(d["value_mm"]) - ext) <= max(0.3, ext * 0.01)
                    for d in (parsed.get("linear_dims") or []))
                for ext in (profile["length"], profile["width"]))
            if len(views_by_type) == 1 and holes and _extents_dimmed \
                    and profile["area"] >= 0.85 * profile["length"] \
                    * profile["width"]:
                thickness = 1.0
                thickness_undetermined = True
                evidence = "undetermined (single view)"
                notes.append(
                    f"Plate thickness not determined: single {profile_type} "
                    f"view ({profile['length']:g}×{profile['width']:g} mm face, "
                    f"{len(holes)} hole(s) modeled) with no elevation or "
                    "stock callout — confirm plate thickness before "
                    "VERIFIED (solid shown at 1.0 mm placeholder).")
            else:
                reasons.append(evidence)
                # A face profile with undetermined thickness is the specific
                # blocker; trying another face would invent a different part.
                if profile_type == "top":
                    break
                continue
        # Stepped wing plate: extracted profile is a raised central
        # boss spanning the view height, with counterbored open slots
        # in the wings on both sides and a stepped front elevation
        # whose width is the full footprint.  Model footprint + boss +
        # slots + counterbore depth; otherwise fall through.
        if profile_type == "top":
            stepped = _try_build_stepped_wing_plate(
                view, profile, holes, views_by_type, parsed, mm_per_pt,
                projection, thickness, notes)
            if stepped is not None:
                return stepped
        # Snap face extents to overall linear dims (labels authoritative
        # within 1%, or the largest dim on that axis/view within 3%
        # below the extent — profile extraction can include centre/
        # extension overshoot lines beyond the part edge); scale
        # profile/centres proportionally per axis.
        length, width = profile["length"], profile["width"]
        for axis, extent, is_x in (("H", length, True), ("V", width, False)):
            _axis_dims = [float(d["value_mm"])
                          for d in (parsed.get("linear_dims") or [])
                          if d.get("view_type") == profile_type
                          and d.get("axis") == axis]
            _overall = max(_axis_dims) if _axis_dims else None
            cands = [v for v in _axis_dims
                     if abs(v - extent) <= max(0.3, extent * 0.01)
                     or (v == _overall
                         and 0 < extent - v <= extent * 0.03)]
            if not cands:
                # Bound overall dimension (catalog sheets with no
                # arrowed linear dims): snap only when the value is
                # extent-like and matches no other face measure, so a
                # hole-spacing dimension cannot masquerade as overall.
                _other_measures = (
                    [h["cx"] for h in holes] + [h["cy"] for h in holes]
                    + [abs(a["cx"] - b["cx"]) for a in holes for b in holes]
                    + [abs(a["cy"] - b["cy"]) for a in holes for b in holes]
                    + [sl["cx"] for sl in slots] + [sl["cy"] for sl in slots])
                cands = [float(b["value_mm"])
                         for b in (parsed.get("_bound_callouts") or [])
                         if isinstance(b.get("value_mm"), (int, float))
                         and abs(float(b["value_mm"]) - extent)
                         <= max(0.3, extent * 0.015)
                         and not any(abs(float(b["value_mm"]) - m) <= 0.15
                                     for m in _other_measures)]
            if not cands:
                continue
            snapped = round(min(cands, key=lambda v: abs(v - extent)), 3)
            if abs(snapped - extent) <= 0.001:
                continue
            factor = snapped / extent
            if is_x:
                profile["polygon"] = [(round(x * factor, 3), y) for x, y in profile["polygon"]]
                for h in holes:
                    h["cx"] = round(h["cx"] * factor, 3)
                for sl in slots:
                    sl["cx"] = round(sl["cx"] * factor, 3)
                for lp in loops:
                    lp["polygon"] = [(round(x * factor, 3), y) for x, y in lp["polygon"]]
                    lp["cx"] = round(lp["cx"] * factor, 3)
                    lp["w"] = round(lp["w"] * factor, 3)
                length = snapped
            else:
                profile["polygon"] = [(x, round(y * factor, 3)) for x, y in profile["polygon"]]
                for h in holes:
                    h["cy"] = round(h["cy"] * factor, 3)
                for sl in slots:
                    sl["cy"] = round(sl["cy"] * factor, 3)
                for lp in loops:
                    lp["polygon"] = [(x, round(y * factor, 3)) for x, y in lp["polygon"]]
                    lp["cy"] = round(lp["cy"] * factor, 3)
                    lp["h"] = round(lp["h"] * factor, 3)
                width = snapped
        # Dimensioned hole spacings override anisotropic drawn
        # positions (bound ±tol dims, uniquely identified groups).
        hole_spacings = _apply_bound_hole_spacings(
            holes, parsed.get("_bound_callouts") or [],
            profile["polygon"], notes)
        # Integrity: a drawn face circle inside the profile that no
        # modeled hole accounts for blocks — never PARTIALLY/VERIFIED
        # with missing=[] while face holes are unmodeled.
        for c in profile.get("circles") or []:
            ccx = c["cx"] - profile["origin"][0]
            ccy = c["cy"] - profile["origin"][1]
            # Account for extent-snap scaling of hole centres.
            ccx *= length / profile["length"] if profile["length"] else 1.0
            ccy *= width / profile["width"] if profile["width"] else 1.0
            if c["diameter"] < 0.8 \
                    or c["diameter"] > min(length, width) * 1.02:
                continue
            if not _point_in_polygon((ccx, ccy), profile["polygon"],
                                     tol=0.3):
                continue
            if any(math.hypot(h["cx"] - ccx, h["cy"] - ccy) <= 0.6
                   for h in holes):
                continue
            note = (f"Drawn {profile_type}-view face circle "
                    f"Ø{c['diameter']:g} mm at ({ccx:g}, {ccy:g}) mm is "
                    "not modeled as a hole — confirm hole diameter/"
                    "position before VERIFIED.")
            if note not in notes:
                notes.append(note)
        poly = profile["polygon"]
        area = abs(_poly_signed_area(poly))
        fillet_leaders = [lc for lc in leaders if lc["kind"] == "fillet_radius"]
        fillet_r = float(fillet_leaders[0]["value_mm"]) if fillet_leaders else 0.0
        # Rectangular face (sharp, or filleted corners matching R leader).
        corner_leg = 0.0
        for i, (x, y) in enumerate(poly):
            dx = min(x, length - x)
            dy = min(y, width - y)
            if dx > 0.4 and dy > 0.4:
                corner_leg = max(corner_leg, min(dx, dy))
            elif max(dx, dy) > 0.6:
                # Vertex on a side edge offset from the corner by a
                # chamfer/fillet diagonal edge.
                for nb in (poly[i - 1], poly[(i + 1) % len(poly)]):
                    if abs(nb[0] - x) > 0.4 and abs(nb[1] - y) > 0.4:
                        corner_leg = max(corner_leg, max(dx, dy))
        corner_tol = max(0.45, fillet_r + 0.6)
        is_rect = area >= 0.92 * length * width and all(
            min(x, length - x) <= 0.45 or min(y, width - y) <= 0.45
            or (min(x, length - x) <= corner_tol
                and min(y, width - y) <= corner_tol)
            for x, y in poly)
        apply_fillet = 0.0
        if is_rect and fillet_r > 0.2 and corner_leg <= fillet_r + 0.6 \
                and fillet_r <= min(length, width) * 0.45:
            apply_fillet = round(fillet_r, 3)
        elif is_rect and corner_leg > 0.6:
            is_rect = False  # chamfered corners: keep exact polygon
        # Fillet corners closed from arc tangent gaps on the outer
        # profile: model via bend_fillets on the extruded profile.
        gap_outer = [
            g for g in (profile.get("gap_corners") or [])
            if any(math.hypot(g["point"][0] - x, g["point"][1] - y) <= 0.45
                   for x, y in poly)
        ]
        bend_fillets = None
        if gap_outer and not is_rect:
            radii = sorted({g["radius"] for g in gap_outer})
            if len(radii) == 1 and radii[0] > 0.2:
                inner_pts, outer_pts = [], []
                for g in gap_outer:
                    gx, gy = g["point"]
                    idx = min(range(len(poly)),
                              key=lambda i: math.hypot(poly[i][0] - gx,
                                                       poly[i][1] - gy))
                    x0, y0 = poly[idx - 1]
                    x1, y1 = poly[idx]
                    x2, y2 = poly[(idx + 1) % len(poly)]
                    cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
                    pt = [round(gx - length / 2.0, 3),
                          round(gy - width / 2.0, 3)]
                    (inner_pts if cross < 0 else outer_pts).append(pt)
                bend_fillets = {
                    "inner_radius": radii[0] if inner_pts else 0.0,
                    "outer_radius": radii[0] if outer_pts else 0.0,
                    "inner_pts": inner_pts, "outer_pts": outer_pts,
                }
        modeled_fillet_r = apply_fillet or (
            bend_fillets["inner_radius"] or bend_fillets["outer_radius"]
            if bend_fillets else 0.0)
        # Fillet callout consumption: modeled exact fillet, or an
        # extracted profile/loop arc chain whose polygon points lie
        # within +/-0.1 mm of the called-out radius (quantity leaders
        # need that many distinct matching chains).  Else it blocks.
        raw_pts = []
        for x1, y1, x2, y2 in _view_segs_mm(view, mm_per_pt):
            raw_pts.append((round(x1 - profile["origin"][0], 3),
                            round(y1 - profile["origin"][1], 3)))
            raw_pts.append((round(x2 - profile["origin"][0], 3),
                            round(y2 - profile["origin"][1], 3)))
        arc_chains = [_refine_chain_points(c, raw_pts)
                      for c in _polygon_arc_chains(poly)]
        for lp in profile.get("loops") or []:
            arc_chains += [_refine_chain_points(c, raw_pts)
                           for c in _polygon_arc_chains(lp["polygon"])]
        arc_fillet_features: List[Dict[str, Any]] = []
        used_chains: set = set()
        unmatched_fillets = []
        for lc in fillet_leaders:
            r_call = float(lc["value_mm"])
            if modeled_fillet_r and abs(r_call - modeled_fillet_r) <= 0.1:
                continue
            import re as _re_qty
            qm = _re_qty.match(r"\s*(\d+)\s*[xX]\b",
                               str(lc.get("raw_text") or ""))
            qty = int(qm.group(1)) if qm else int(lc.get("quantity", 1) or 1)
            matched = []
            for ci, chain in enumerate(arc_chains):
                if ci in used_chains:
                    continue
                dev = _arc_chain_radius_deviation(chain, r_call)
                if dev is not None and dev <= 0.1:
                    matched.append((ci, dev))
                    if len(matched) >= qty:
                        break
            if len(matched) >= qty:
                used_chains.update(ci for ci, _ in matched)
                arc_fillet_features.append({
                    "id": f"arc_fillet_r{r_call:g}",
                    "feature_type": "fillet",
                    "source_view": profile_type,
                    "explicit_or_inferred": "explicit",
                    "params": {
                        "radius_mm": round(r_call, 3),
                        "arc_chain_count": len(matched),
                        "arc_chain_max_deviation_mm": max(d for _, d in matched),
                    },
                })
            else:
                unmatched_fillets.append(lc)
        if unmatched_fillets:
            desc = ", ".join(
                f"'{lc.get('raw_text')}' (R{float(lc['value_mm']):g} mm)"
                for lc in unmatched_fillets)
            notes.append(
                f"Fillet radius callout(s) {desc} not modeled as exact "
                "fillets — profile polygon extracted from geometry; "
                "confirm corner treatment.")
        # Counterbore depth: modeled only with companion step
        # geometry or an explicit counterbore depth callout; else
        # block.  Identical counterbores group into one blocker.
        # Pattern callouts ("4-For M10 ... (Counterbore Depth 11)")
        # assign per pitch-circle pattern: quantity must match the
        # pattern count and screw-size ordering must match P.C.D.
        # ordering (larger screw on the larger pitch circle);
        # anything ambiguous keeps blocking precisely.
        _cb_callouts = []
        for _rec in parsed.get("remaining_callouts") or []:
            _txt = str(_rec.get("text") if isinstance(_rec, dict)
                       else _rec)
            _m = _re.search(
                r"(\d+)\s*[-x×]?\s*(?:for\s+)?M(\d+(?:\.\d+)?)\b"
                r".*?counterbore\s*depth\s*(\d+(?:\.\d+)?)",
                _txt, _re.IGNORECASE)
            if _m:
                _cb_callouts.append({
                    "quantity": int(_m.group(1)),
                    "major_mm": float(_m.group(2)),
                    "depth_mm": float(_m.group(3)),
                    "text": _txt})
        _cb_patterns: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        for _h in holes:
            if _blocking_concentric_dias(_h) \
                    and not _h.get("thread_depiction"):
                _key = (tuple(_h["dias"]), _h.get("pcd_mm"))
                _cb_patterns.setdefault(_key, []).append(_h)
        _cb_depth_by_hole: Dict[int, Tuple[float, str, Dict[str, Any]]] = {}
        _cb_assigned_callouts: List[Dict[str, Any]] = []
        if _cb_callouts and len(_cb_callouts) == len(_cb_patterns):
            _pats = sorted(_cb_patterns.items(),
                           key=lambda kv: (kv[0][1] or 0.0))
            _calls = sorted(_cb_callouts,
                            key=lambda c: c["major_mm"])
            _ok = all(
                len(grp) == call["quantity"]
                and 0.5 < call["depth_mm"] < thickness - 0.3
                for (_key, grp), call in zip(_pats, _calls))
            if len(_pats) > 1:
                _ok = _ok and all(
                    (_pats[i][0][1] or 0.0) < (_pats[i + 1][0][1] or 0.0)
                    and _calls[i]["major_mm"] < _calls[i + 1]["major_mm"]
                    for i in range(len(_pats) - 1))
            if _ok:
                for (_key, grp), call in zip(_pats, _calls):
                    _cb_assigned_callouts.append(call)
                    for _h in grp:
                        _cb_depth_by_hole[id(_h)] = (
                            call["depth_mm"],
                            (f"counterbore pattern callout "
                             f"'{call['text']}' assigned to the "
                             f"P.C.D. {_key[1]:g} mm pattern "
                             f"({len(grp)} holes, quantity and "
                             "screw-size/P.C.D. ordering match)"),
                            call)
        cb_blocked: Dict[Tuple[float, float], List[Dict[str, Any]]] = {}
        for h in holes:
            # Only blocks_verified concentric circles (unknown
            # counterbore/step) enter counterbore handling; pitch-
            # circle / outer-diameter circles are not counterbores.
            _blocking_dias = _blocking_concentric_dias(h)
            if not _blocking_dias or h.get("thread_depiction") \
                    or h.get("hex_socket_mm"):
                continue
            h = {**h, "dias": [h["dias"][0]] + _blocking_dias}
            _pattern_depth = _cb_depth_by_hole.get(id(h)) \
                or next((v for _orig in holes
                         if _orig["cx"] == h["cx"]
                         and _orig["cy"] == h["cy"]
                         for v in [_cb_depth_by_hole.get(id(_orig))]
                         if v), None)
            cb_evidence = (_pattern_depth[0], _pattern_depth[1]) \
                if _pattern_depth else _counterbore_depth_evidence(
                    h, profile_type, views_by_type, parsed, mm_per_pt,
                    thickness)
            if cb_evidence is not None:
                depth, src = cb_evidence
                for _orig in holes:
                    if _orig["cx"] == h["cx"] and _orig["cy"] == h["cy"]:
                        _orig["counterbore"] = {
                            "diameter": h["dias"][1], "depth": depth,
                            "evidence": src,
                        }
            else:
                key = (round(h["dias"][0], 1), round(h["dias"][1], 1))
                cb_blocked.setdefault(key, []).append(h)
        for (hole_d, cb_d), group in cb_blocked.items():
            if len(group) == 1:
                h = group[0]
                _steps = _section_bore_steps(
                    h, profile_type, views_by_type, mm_per_pt, thickness,
                    list(h["dias"][1:]), length, width)
                if _steps:
                    h["section_steps"] = _steps
                    _desc = "; ".join(
                        f"Ø{s['diameter_mm']:g} mm step depth "
                        f"{s['depth_mm']:g} mm ({s['evidence']})"
                        for s in _steps)
                    notes.append(
                        f"Concentric circle(s) Ø{', Ø'.join(f'{d:g}' for d in h['dias'][1:])} mm "
                        f"around hole Ø{h['dias'][0]:g} mm at ({h['cx']:g}, {h['cy']:g}) mm: "
                        f"{_desc} — step depth determined by the section "
                        "elevation, but which plate face it opens on is "
                        "not determined; confirm face side before VERIFIED.")
                else:
                    notes.append(
                        f"Concentric circle(s) Ø{', Ø'.join(f'{d:g}' for d in h['dias'][1:])} mm "
                        f"around hole Ø{h['dias'][0]:g} mm at ({h['cx']:g}, {h['cy']:g}) mm indicate a "
                        "counterbore/step whose depth is not determined — confirm before VERIFIED.")
            else:
                notes.append(
                    f"{len(group)} identical counterbore(s) Ø{cb_d:g} mm "
                    f"around hole Ø{hole_d:g} mm — counterbore depth "
                    "not determined by callout or companion elevation; "
                    "confirm depth before VERIFIED.")
        bound_recs = parsed.get("_bound_callouts") or []
        thread_recs = []
        for rec in bound_recs:
            if rec.get("kind") == "thread_callout":
                pt = _parse_thread_callout(rec)
                if pt and pt["designation"] not in [t["designation"] for t in thread_recs]:
                    thread_recs.append(pt)
        spacing_angles = []
        for lc in leaders:
            if lc["kind"] != "chamfer":
                continue
            ang = lc.get("angle_deg")
            if isinstance(ang, (int, float)) and float(ang) >= 60.0:
                # An obtuse "chamfer" angle is an angular spacing /
                # position callout, not an edge-break size.
                spacing_angles.append((lc, float(ang)))
                continue
            notes.append(
                f"Chamfer callout '{lc.get('raw_text')}' not modeled by the "
                "generic plate builder — confirm edge treatment.")
        thread_questions: List[str] = []
        hole_dias_all = [h["diameter"] for h in holes]
        _hardware_text = " ".join(
            str(r.get("text") if isinstance(r, dict) else r)
            for r in (parsed.get("remaining_callouts") or [])).upper()
        for pt in thread_recs:
            if hex_socket_holes and ("CAP SCREW" in _hardware_text
                                     or "HARDWARE" in _hardware_text):
                continue  # mating fastener, covered by hex-socket question
            lo = (pt["tap_drill_mm"] - 0.4 if pt.get("tap_drill_mm") is not None
                  else pt["major_mm"] - 0.15)
            matched = [d for d in hole_dias_all
                       if lo <= d <= pt["major_mm"] + 0.4]
            if len(matched) >= pt["quantity"]:
                continue
            thread_questions.append(pt["designation"])
            _cb_call = next(
                (c for c in _cb_assigned_callouts
                 if abs(c["major_mm"] - pt["major_mm"]) <= 0.01
                 and c["quantity"] == pt["quantity"]), None)
            if _cb_call is not None:
                # Searched-evidence citation: companion elevation
                # segments checked for paired thread wall lines at
                # the projected pattern-hole centres.  Undetermined
                # stays a precise question; no depth is guessed.
                _thread_ev = ""
                try:
                    from app.services.cad_verifier import (
                        thread_depth_evidence as _thread_depth_ev)
                    _grp = [h for h in holes
                            if (h.get("counterbore") or {}).get(
                                "depth") == _cb_call["depth_mm"]]
                    for _vt, _v in views_by_type.items():
                        if _vt == profile_type or _vt not in (
                                "front", "side", "section", "top"):
                            continue
                        _vw = _v["w"] * mm_per_pt
                        _vh = _v["h"] * mm_per_pt
                        _raw = _view_segs_mm(_v, mm_per_pt)
                        if abs(_vh - thickness) <= 1.0 and (
                                abs(_vw - length) <= 2.0
                                or abs(_vw - width) <= 2.0):
                            _esegs = [(sg[1], sg[0] - _vw / 2.0,
                                       sg[3], sg[2] - _vw / 2.0)
                                      for sg in _raw]
                            _centres = sorted({
                                round(h["cx"] - length / 2.0, 3)
                                for h in _grp}) or [0.0]
                        elif abs(_vw - thickness) <= 1.0 and (
                                abs(_vh - length) <= 2.0
                                or abs(_vh - width) <= 2.0):
                            _esegs = [(sg[0], sg[1] - _vh / 2.0,
                                       sg[2], sg[3] - _vh / 2.0)
                                      for sg in _raw]
                            _centres = sorted({
                                round(h["cy"] - width / 2.0, 3)
                                for h in _grp}) or [0.0]
                        else:
                            continue
                        _ev = _thread_depth_ev(
                            _esegs, pt["major_mm"], thickness,
                            _centres,
                            tap_mm=pt.get("tap_drill_mm"))
                        if _ev.get("depth_determined"):
                            _thread_ev = (
                                f"; companion {_vt} elevation "
                                f"depicts {_ev['evidence']}")
                        else:
                            _thread_ev = (
                                f"; searched companion {_vt} "
                                f"elevation: {_ev['evidence']}")
                        break
                except Exception:
                    _thread_ev = ""
                notes.append(
                    f"{pt['quantity']}x M{pt['major_mm']:g} "
                    "counterbored clearance hole(s) modeled with "
                    f"counterbore depth {_cb_call['depth_mm']:g} mm "
                    f"from callout '{_cb_call['text']}'; the "
                    f"M{pt['major_mm']:g} thread depth/engagement "
                    "is not dimensioned"
                    + _thread_ev
                    + " — confirm thread depth "
                    "before VERIFIED; no standard depth has been "
                    "guessed.")
                continue
            spacing = next((ang for _lc, ang in spacing_angles
                            if abs(ang * pt["quantity"] - 360.0) <= 1.0), None)
            if spacing is not None:
                spacing_angles = [(lc, a) for lc, a in spacing_angles
                                  if a != spacing]
                notes.append(
                    f"{pt['quantity']}x thread {pt['designation']} at "
                    f"{spacing:g}° angular spacing not modeled — confirm "
                    "threaded hole angular positions and depth before "
                    "VERIFIED.")
            else:
                _tsteps = []
                for _h in holes:
                    _tsteps += _section_bore_steps(
                        _h, profile_type, views_by_type, mm_per_pt,
                        thickness,
                        [d for d in (pt["major_mm"], pt.get("tap_drill_mm"))
                         if d], length, width)
                if _tsteps:
                    _tap = pt.get("tap_drill_mm") or pt["major_mm"]
                    _s = min(_tsteps,
                             key=lambda s: abs(s["diameter_mm"] - _tap))
                    notes.append(
                        f"Thread {pt['designation']} not modeled as a "
                        f"thread form: section elevation determines a "
                        f"Ø{_s['diameter_mm']:g} mm bore segment "
                        f"{_s['depth_mm']:g} mm deep from the "
                        f"{_s['section_face']} section face around the "
                        "modeled hole — confirm thread form and face "
                        "side before VERIFIED.")
                else:
                    notes.append(
                        f"Thread {pt['designation']}"
                        f"{' x' + str(pt['quantity']) if pt['quantity'] > 1 else ''} "
                        "not modeled: no modeled hole/bore at the thread "
                        "major/tap diameter — confirm threaded feature "
                        "location and depth before VERIFIED.")
        for lc, ang in spacing_angles:
            notes.append(
                f"Angle callout '{lc.get('raw_text')}' ({ang:g}°) is an "
                "angular spacing/position callout not modeled by the "
                "generic plate builder — confirm feature positions "
                "before VERIFIED.")
        # Symbolic variant dimensions (ØA keyed to a size table):
        # without variant-selection evidence no V-block/variant
        # solid is built at a guessed size — one precise variant
        # question, and bound reconciliation is told via
        # bound_question_texts so it does not duplicate it.
        bound_question_texts: List[str] = []
        _symbolic = [r for r in bound_recs
                     if str(r.get("kind") or "").startswith("symbolic")]
        if _symbolic:
            _sym_texts = sorted({str(r.get("text") or "")
                                 for r in _symbolic})
            bound_question_texts.extend(_sym_texts)
            _vnote = ""
            _angle = next((float(lc["value_mm"]) for lc in leaders
                           if lc.get("kind") == "angle"
                           and isinstance(lc.get("value_mm"),
                                          (int, float))), None)
            for _vt in ("front", "side", "section"):
                _vv = views_by_type.get(_vt)
                if _vv is None:
                    continue
                _vp = _extract_view_profile(_vv, mm_per_pt)
                if _vp is None:
                    continue
                try:
                    from app.services.profile_extractor import (
                        detect_v_notch_profile as _detect_v)
                    _vprof = _detect_v(
                        [[x, y] for x, y in _vp["polygon"]],
                        angle_deg=_angle)
                except Exception:
                    _vprof = None
                if _vprof is not None:
                    _vnote = (
                        f" V-notch profile in the {_vt} view "
                        f"({_vprof['width_mm']:g}×"
                        f"{_vprof['height_mm']:g} mm, notch depth "
                        f"{_vprof['notch_depth_mm']:g} mm, included "
                        f"angle {_vprof['included_angle_deg']:g}°) "
                        "is determined, but the variant size is not.")
                    break
            notes.append(
                "Symbolic dimension(s) "
                + ", ".join(f"'{t}'" for t in _sym_texts)
                + " are keyed to a variant/size table and no "
                "variant selection is evidenced on the sheet — "
                "select the variant row to bind the symbolic "
                "diameter before VERIFIED; no variant size "
                "guessed." + _vnote)
        # Companion-view circles: consumed only as projections of
        # modeled holes (diameter matches a modeled hole/concentric
        # diameter within 0.15 mm AND the shared-axis coordinate aligns
        # with that hole's centre within 0.6 mm after centring the
        # companion extent on the plate extent).  Anything else is a
        # cross-hole on a companion face and blocks specifically,
        # naming thread-depiction evidence when present.
        evidence_texts = tuple(
            str(r.get("text") if isinstance(r, dict) else r)
            for r in (parsed.get("remaining_callouts") or []))
        cross_holes: List[Dict[str, Any]] = []
        for vt, cview in views_by_type.items():
            if vt == profile_type or vt not in ("front", "side", "top"):
                continue
            comp_circles = [c for c in _view_circles_mm(cview, mm_per_pt)
                            if c["diameter"] >= 1.0]
            if not comp_circles:
                continue
            comp_w = cview["w"] * mm_per_pt
            comp_h = cview["h"] * mm_per_pt
            groups_c: List[Dict[str, Any]] = []
            for c in comp_circles:
                grp = next((g for g in groups_c
                            if math.hypot(g["cx"] - c["cx"],
                                          g["cy"] - c["cy"]) <= 0.4), None)
                if grp is None:
                    grp = {"cx": c["cx"], "cy": c["cy"], "dias": []}
                    groups_c.append(grp)
                if not any(abs(d - c["diameter"]) <= 0.15
                           for d in grp["dias"]):
                    grp["dias"].append(round(c["diameter"], 3))
            for grp in groups_c:
                dias = sorted(grp["dias"])
                # Shared-axis coordinate in plate-face frame: the
                # drawing axis common to the face view and this
                # companion view (face top/front/side alike).
                _face_axes = _PROFILE_PLANE_AXES[
                    _PROFILE_PLANE_FOR_VIEW[profile_type]][:2]
                _comp_axes = _VIEW_PROJ_AXES[vt]
                _shared_axis = next(
                    (a for a in _face_axes if a in _comp_axes), None)
                if _shared_axis is None:
                    shared, hole_coords = None, []
                else:
                    _comp_coord = grp["cx"] if _comp_axes[0] == _shared_axis \
                        else grp["cy"]
                    _comp_extent = comp_w if _comp_axes[0] == _shared_axis \
                        else comp_h
                    if _shared_axis == _face_axes[0]:
                        shared = _comp_coord - (_comp_extent - length) / 2.0
                        hole_coords = [h["cx"] for h in holes]
                    else:
                        shared = _comp_coord - (_comp_extent - width) / 2.0
                        hole_coords = [h["cy"] for h in holes]
                projected = shared is not None and any(
                    abs(shared - hc) <= 0.6
                    and any(abs(d - hd) <= 0.15
                            for d in dias for hd in h["dias"])
                    for h, hc in zip(holes, hole_coords))
                if projected:
                    continue
                # Engraved ID mark: tiny companion circle + ID MARK text.
                if max(dias) <= 2.0 and any(
                        "ID MARK" in t.upper() for t in evidence_texts):
                    continue
                # Cross-hole with explicit depth: thread designation
                # matching a depiction diameter, a DEEP depth value in
                # the callout tokens, centre at mid-thickness of the
                # companion elevation.  Modeled blind from the
                # companion-facing edge; no depth evidence -> blocks.
                _modeled_cross = False
                if profile_type == "top" and shared is not None \
                        and abs(comp_h - thickness) <= max(1.0, thickness * 0.15) \
                        and abs(grp["cy"] - comp_h / 2.0) <= max(0.6, thickness * 0.15):
                    import re as _re_cross
                    _joined = " ".join(evidence_texts)
                    _depth_m = _re_cross.search(
                        r"(\d+(?:\.\d+)?)\s*mm\s*(?:\[[^\]]*\]\s*)?DEEP",
                        _joined, _re_cross.I)
                    for _major, _tap, _name in _thread_designations(
                            leaders, evidence_texts):
                        if _depth_m and any(abs(d - _major) <= 0.6 for d in dias) \
                                and _tap is not None \
                                and any(abs(d - _tap) <= 0.35 for d in dias):
                            cross_holes.append({
                                "view": vt, "shared": round(shared, 3),
                                "diameter": round(_major, 3),
                                "depth": round(float(_depth_m.group(1)), 3),
                                "z": round(grp["cy"] - comp_h / 2.0, 3),
                                "thread": _name})
                            _modeled_cross = True
                            break
                if _modeled_cross:
                    continue
                depiction = _thread_depiction_pair(
                    dias, leaders, evidence_texts)
                notes.append(
                    f"{vt} view companion circle(s) "
                    f"Ø{', Ø'.join(f'{d:g}' for d in dias)} mm at "
                    f"({grp['cx']:g}, {grp['cy']:g}) mm not assigned — "
                    + (f"{depiction}; cross-hole face/depth not "
                       "determined by the generic plate builder."
                       if depiction else
                       "cross-hole/counterbore on a companion face not "
                       "modeled by the generic plate builder."))
        # Counterbored-slot callout associates with slots only when a
        # single callout token names both (a counterbore-for-cap-screw
        # note plus a separate clearance-slot note is not a
        # counterbored slot), or nested slot geometry was modeled.
        nested_slots = [sl for sl in slots if sl.get("counterbore_width")]
        if counterbored_slot_callout and slots and not nested_slots:
            notes.append("Counterbored slot callout present — slot counterbore "
                         "diameter/depth not modeled.")
        # Underside step recess: pair of interior lines spanning the
        # full profile width + companion elevation step at the same
        # span on the bottom edge (top edge flat).  Modeled as a
        # shallow recess cut; lines are then explained geometry.
        step_recess = None
        explain_rects: List[Tuple[float, float, float, float]] = []
        for sl in nested_slots:
            hl = sl["counterbore_length"] / 2.0
            hw = sl["counterbore_width"] / 2.0
            if sl["angle_deg"] == 0:
                explain_rects.append((sl["cx"] - hl, sl["cy"] - hw,
                                      sl["cx"] + hl, sl["cy"] + hw))
            else:
                explain_rects.append((sl["cx"] - hw, sl["cy"] - hl,
                                      sl["cx"] + hw, sl["cy"] + hl))
        if profile_type == "top" and views_by_type.get("front") is not None:
            full_span_xs = sorted({
                round(0.5 * (x1 + x2) - profile["origin"][0], 3)
                for x1, y1, x2, y2 in profile.get("raw_segs") or []
                if abs(x1 - x2) < 0.25
                and abs(y2 - y1) >= 0.9 * width
                and 0.5 < 0.5 * (x1 + x2) - profile["origin"][0] < length - 0.5})
            front_view = views_by_type["front"]
            for i, xa in enumerate(full_span_xs):
                for xb in full_span_xs[i + 1:]:
                    if xb - xa < 5.0:
                        continue
                    for fx1, fy1, fx2, fy2 in _view_segs_mm(front_view, mm_per_pt):
                        level = 0.5 * (fy1 + fy2)
                        if abs(fy1 - fy2) > 0.25:
                            continue
                        if abs(min(fx1, fx2) - xa) <= 1.0 \
                                and abs(max(fx1, fx2) - xb) <= 1.0 \
                                and 0.12 < level < thickness / 2.0:
                            step_recess = {"x0": xa, "x1": xb,
                                           "depth": round(level, 3)}
                            break
                    if step_recess:
                        break
                if step_recess:
                    break
            if step_recess:
                explain_rects.append((step_recess["x0"], 0.0,
                                      step_recess["x1"], width))
        _diagnosed: List[Dict[str, Any]] = []
        unexplained_n, unexplained_len = _unexplained_interior_segs(
            profile, holes, slots, loops, explain_rects=explain_rects,
            label_values=_label_values(parsed), diagnosed=_diagnosed)
        if unexplained_n >= 3 or unexplained_len > min(length, width):
            _diag_txt = ""
            if _diagnosed:
                _d0 = max(_diagnosed, key=lambda d: d["length_mm"])
                _diag_txt = (
                    f" Longest is a parallel face line offset "
                    f"{_d0['offset_mm']:g} mm from a profile edge"
                    + (f" (label {_d0['label_mm']:g} mm, stock/step "
                       "thickness)" if _d0.get("label_mm") else "")
                    + " — edge-on strip/step face not modeled by the "
                      "flat plate;")
            notes.append(
                f"{unexplained_n} interior edge segment(s) ({unexplained_len:g} mm) "
                f"in {profile_type} view not assigned to modeled holes/slots/"
                f"cutouts.{_diag_txt} confirm unmodeled feature geometry "
                "before VERIFIED.")

        # Face plane follows the labeled profile view (top XY,
        # front XZ, side YZ); envelope params are drawing-axis
        # extents so CHECK_E compares them to the right solid axes.
        _plane = _PROFILE_PLANE_FOR_VIEW[profile_type]
        _perm = _PROFILE_PLANE_AXES[_plane]
        _env = _envelope_drawing_axes(_perm, (length, width, thickness))
        profile_params: Dict[str, Any] = {
            "length_mm": _env[0], "width_mm": _env[1],
            "height_mm": _env[2], "thickness_mm": thickness,
            "centre_u_mm": round(length / 2.0, 3),
            "centre_v_mm": round(width / 2.0, 3),
        }
        _u_name, _v_name = ("x", "y") if profile_type == "top" else ("u", "v")
        for i, xv in enumerate(sorted({p[0] for p in poly if 0.05 < p[0] < length - 0.05})):
            profile_params[f"{_u_name}_level_{i + 1}_mm"] = round(xv, 3)
        for i, yv in enumerate(sorted({p[1] for p in poly if 0.05 < p[1] < width - 0.05})):
            profile_params[f"{_v_name}_level_{i + 1}_mm"] = round(yv, 3)
        features_meta: List[Dict[str, Any]] = [{
            "id": "outer_envelope", "feature_type": "outer_envelope",
            "source_view": profile_type, "explicit_or_inferred": "explicit",
            "params": profile_params,
        }]
        if apply_fillet or bend_fillets:
            features_meta.append({
                "id": "corner_fillets", "feature_type": "fillet",
                "source_view": profile_type, "explicit_or_inferred": "explicit",
                "params": {"radius_mm": modeled_fillet_r},
            })
        features_meta.extend(arc_fillet_features)
        ops: List[Dict[str, Any]] = []
        holes_out: List[Dict[str, Any]] = []
        for hi, h in enumerate(holes):
            hid = f"hole_{hi + 1}"
            hx = round(h["cx"] - length / 2.0, 3)
            hy = round(h["cy"] - width / 2.0, 3)
            features_meta.append({
                "id": hid, "feature_type": "through_hole",
                "position_mm": [hx, hy, 0.0], "orientation": [0.0, 0.0, 1.0],
                "source_view": profile_type, "explicit_or_inferred": "explicit",
                "position_source": h.get("position_source",
                                         "vector_pdf_chain"),
                "params": {"diameter_mm": h["diameter"], "depth_mm": thickness,
                           "x_from_left_mm": h["cx"], "y_from_bottom_mm": h["cy"],
                           "x_from_centre_mm": abs(hx), "y_from_centre_mm": abs(hy),
                           **({"pcd_mm": h["pcd_mm"]}
                              if h.get("pcd_mm") else {}),
                           **({"concentric_dias_mm": h["dias"],
                               "thread_depiction": h["thread_depiction"]}
                              if h.get("thread_depiction") else {})},
            })
            # spec.holes always lists the modeled face holes (face
            # u/v coordinates); on custom_profile the cut itself is
            # the operation below (cad_engine ignores spec.holes for
            # specialized part types, so no double cut), on rect
            # plates spec.holes is the cut.
            holes_out.append({
                "id": hid, "label": f"Hole Ø{h['diameter']:g} mm",
                "x": hx, "y": hy, "diameter": h["diameter"],
                "depth": None, "count": 1,
                "position_source": h.get("position_source",
                                          "vector_pdf_chain"),
            })
            if not is_rect:
                # Plate footprint is X-Y, thickness along Z (same
                # convention as plate_with_holes): hole axis is Z.
                ops.append({
                    "id": hid, "name": f"Hole Ø{h['diameter']:g} mm",
                    "op_type": "extrude_cut",
                    "sketch_plane": {"kind": "plane", "plane": "XY",
                                     "offset": round(thickness / 2.0 + 2.0, 3),
                                     "origin": [0, 0, round(thickness / 2.0 + 2.0, 3)],
                                     "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                    "entities": [{"id": f"{hid}_c", "kind": "circle",
                                  "cx": hx, "cy": hy, "r": round(h["diameter"] / 2.0, 3)}],
                    "constraints": [],
                    "params": {"depth": thickness + 4.0, "direction": "-", "both": False},
                })
            cb = h.get("counterbore")
            if cb:
                cb_id = f"counterbore_{hi + 1}"
                features_meta.append({
                    "id": cb_id, "feature_type": "counterbore",
                    "position_mm": [hx, hy, 0.0],
                    "orientation": [0.0, 0.0, 1.0],
                    "source_view": profile_type,
                    "explicit_or_inferred": "explicit",
                    "params": {"diameter_mm": cb["diameter"],
                               "depth_mm": cb["depth"],
                               "counterbore_depth_mm": cb["depth"],
                               "depth_evidence": cb["evidence"]},
                })
                ops.append({
                    "id": cb_id,
                    "name": f"Counterbore Ø{cb['diameter']:g}×{cb['depth']:g} mm",
                    "op_type": "extrude_cut",
                    "sketch_plane": {"kind": "plane", "plane": "XY",
                                     "offset": round(thickness / 2.0 + 2.0, 3),
                                     "origin": [0, 0, round(thickness / 2.0 + 2.0, 3)],
                                     "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                    "entities": [{"id": f"{cb_id}_c", "kind": "circle",
                                  "cx": hx, "cy": hy,
                                  "r": round(cb["diameter"] / 2.0, 3)}],
                    "constraints": [],
                    "params": {"depth": round(cb["depth"] + 2.0, 3),
                               "direction": "-", "both": False},
                })
        for si, sl in enumerate(slots):
            sid = f"slot_{si + 1}"
            sx = round(sl["cx"] - length / 2.0, 3)
            sy = round(sl["cy"] - width / 2.0, 3)
            features_meta.append({
                "id": sid, "feature_type": "slot",
                "position_mm": [sx, sy, 0.0], "orientation": [0.0, 0.0, 1.0],
                "source_view": profile_type, "explicit_or_inferred": "explicit",
                "params": {"length_mm": sl["length"], "width_mm": sl["width"],
                           "depth_mm": thickness,
                           "x_from_left_mm": sl["cx"], "y_from_bottom_mm": sl["cy"]},
            })
            ops.append({
                "id": sid, "name": f"Slot {sl['width']:g}×{sl['length']:g} mm",
                "op_type": "extrude_cut",
                "sketch_plane": {"kind": "plane", "plane": "XY",
                                 "offset": round(thickness / 2.0 + 2.0, 3),
                                 "origin": [0, 0, round(thickness / 2.0 + 2.0, 3)],
                                 "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                "entities": [{"id": f"{sid}_e", "kind": "slot", "cx": sx, "cy": sy,
                              "length": sl["length"], "width": sl["width"],
                              "angle_deg": sl["angle_deg"]}],
                "constraints": [],
                "params": {"depth": thickness + 4.0, "direction": "-", "both": False},
            })
            if sl.get("counterbore_width"):
                cb_w = sl["counterbore_width"]
                cb_len = sl["counterbore_length"]
                depth_ev = _slot_counterbore_depth(parsed, thickness)
                cb_id = f"{sid}_counterbore"
                features_meta.append({
                    "id": cb_id, "feature_type": "counterbore_slot",
                    "position_mm": [sx, sy, 0.0],
                    "orientation": [0.0, 0.0, 1.0],
                    "source_view": profile_type,
                    "explicit_or_inferred": "explicit",
                    "params": {"length_mm": cb_len, "width_mm": cb_w,
                               **({"depth_mm": depth_ev[0],
                                   "counterbore_depth_mm": depth_ev[0],
                                   "depth_evidence": depth_ev[1]}
                                  if depth_ev else
                                  {"counterbore_width_mm": cb_w})},
                })
                if depth_ev:
                    ops.append({
                        "id": cb_id,
                        "name": f"Counterbored slot {cb_w:g}×{depth_ev[0]:g} mm",
                        "op_type": "extrude_cut",
                        "sketch_plane": {"kind": "plane", "plane": "XY",
                                         "offset": round(thickness / 2.0 + 2.0, 3),
                                         "origin": [0, 0, round(thickness / 2.0 + 2.0, 3)],
                                         "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                        "entities": [{"id": f"{cb_id}_e", "kind": "slot",
                                      "cx": sx, "cy": sy,
                                      "length": cb_len, "width": cb_w,
                                      "angle_deg": sl["angle_deg"]}],
                        "constraints": [],
                        "params": {"depth": round(depth_ev[0] + 2.0, 3),
                                   "direction": "-", "both": False},
                    })
                else:
                    notes.append(
                        f"Counterbored slot modeled {sl['width']:g}×"
                        f"{sl['length']:g} mm through with counterbore "
                        f"width {cb_w:g} mm from nested geometry — "
                        "counterbore depth not determined by callout "
                        "or companion elevation; confirm depth "
                        "before VERIFIED.")
        if step_recess:
            sr_cx = round(0.5 * (step_recess["x0"] + step_recess["x1"])
                          - length / 2.0, 3)
            sr_w = round(step_recess["x1"] - step_recess["x0"], 3)
            features_meta.append({
                "id": "step_recess_1", "feature_type": "step_recess",
                "position_mm": [sr_cx, 0.0, round(-thickness / 2.0, 3)],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": "front", "explicit_or_inferred": "explicit",
                "params": {"length_mm": sr_w, "width_mm": width,
                           "depth_mm": step_recess["depth"],
                           "step_depth_mm": step_recess["depth"]},
            })
            ops.append({
                "id": "step_recess_1",
                "name": f"Underside step recess {sr_w:g}×{step_recess['depth']:g} mm",
                "op_type": "extrude_cut",
                "sketch_plane": {"kind": "plane", "plane": "XY",
                                 "offset": round(-thickness / 2.0 - 1.0, 3),
                                 "origin": [0, 0, round(-thickness / 2.0 - 1.0, 3)],
                                 "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                "entities": [{"id": "step_recess_1_e", "kind": "rect",
                              "cx": sr_cx, "cy": 0.0,
                              "w": sr_w, "h": round(width + 2.0, 3)}],
                "constraints": [],
                "params": {"depth": round(step_recess["depth"] + 1.0, 3),
                           "direction": "+", "both": False},
            })
        for chi, ch in enumerate(cross_holes):
            ch_id = f"blind_cross_hole_{chi + 1}"
            if ch["view"] == "front":
                hx = round(ch["shared"] - length / 2.0, 3)
                pos = [hx, round(-width / 2.0 + ch["depth"] / 2.0, 3), ch["z"]]
                orient = [0.0, 1.0, 0.0]
                plane = {"kind": "face", "plane": "XZ", "offset": 0.0,
                         "origin": [0, round(-width / 2.0 - 1.0, 3), 0],
                         "normal": [0, 1, 0], "x_dir": [1, 0, 0]}
                ent = {"id": f"{ch_id}_c", "kind": "circle", "cx": hx,
                       "cy": round(-ch["z"], 3), "r": round(ch["diameter"] / 2.0, 3)}
                direction = "+"
            else:
                hy = round(ch["shared"] - width / 2.0, 3)
                pos = [round(length / 2.0 - ch["depth"] / 2.0, 3), hy, ch["z"]]
                orient = [1.0, 0.0, 0.0]
                plane = {"kind": "face", "plane": "YZ", "offset": 0.0,
                         "origin": [round(length / 2.0 + 1.0, 3), 0, 0],
                         "normal": [1, 0, 0], "x_dir": [0, 1, 0]}
                ent = {"id": f"{ch_id}_c", "kind": "circle", "cx": hy,
                       "cy": ch["z"], "r": round(ch["diameter"] / 2.0, 3)}
                direction = "-"
            features_meta.append({
                "id": ch_id, "feature_type": "blind_hole",
                "position_mm": pos, "orientation": orient,
                "source_view": ch["view"],
                "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": ch["diameter"],
                           "depth_mm": ch["depth"],
                           "blind_depth_mm": ch["depth"],
                           "x_from_left_mm": ch["shared"]}})
            ops.append({
                "id": ch_id,
                "name": f"Cross-hole {ch['thread']} ×{ch['depth']:g} mm deep",
                "op_type": "extrude_cut", "sketch_plane": plane,
                "entities": [ent], "constraints": [],
                "params": {"depth": round(ch["depth"] + 1.0, 3),
                           "direction": direction, "both": False}})
        profile_holes: List[List[List[float]]] = []
        for li, lp in enumerate(loops):
            lid = f"cutout_{li + 1}"
            features_meta.append({
                "id": lid, "feature_type": "cutout",
                "position_mm": [round(lp["cx"] - length / 2.0, 3),
                                round(lp["cy"] - width / 2.0, 3), 0.0],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": profile_type, "explicit_or_inferred": "explicit",
                "params": {"length_mm": max(lp["w"], lp["h"]) if lp.get("slot_like") else lp["w"],
                           "width_mm": min(lp["w"], lp["h"]) if lp.get("slot_like") else lp["h"],
                           "depth_mm": thickness,
                           "x_from_left_mm": lp["cx"], "y_from_bottom_mm": lp["cy"]},
            })
            if is_rect:
                if len(lp["polygon"]) == 4:
                    entities = [{"id": f"{lid}_e", "kind": "rect",
                                 "cx": round(lp["cx"] - length / 2.0, 3),
                                 "cy": round(lp["cy"] - width / 2.0, 3),
                                 "w": lp["w"], "h": lp["h"]}]
                else:
                    entities = []
                    pts = lp["polygon"]
                    for ei in range(len(pts)):
                        x1, y1 = pts[ei]
                        x2, y2 = pts[(ei + 1) % len(pts)]
                        entities.append({
                            "id": f"{lid}_e{ei}", "kind": "line",
                            "x1": round(x1 - length / 2.0, 3),
                            "y1": round(y1 - width / 2.0, 3),
                            "x2": round(x2 - length / 2.0, 3),
                            "y2": round(y2 - width / 2.0, 3),
                        })
                ops.append({
                    "id": lid, "name": f"Cutout {lp['w']:g}×{lp['h']:g} mm",
                    "op_type": "extrude_cut",
                    "sketch_plane": {"kind": "plane", "plane": "XY",
                                     "offset": round(thickness / 2.0 + 2.0, 3),
                                     "origin": [0, 0, round(thickness / 2.0 + 2.0, 3)],
                                     "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                    "entities": entities, "constraints": [],
                    "params": {"depth": thickness + 4.0, "direction": "-", "both": False},
                })
            else:
                profile_holes.append([
                    [round(x - length / 2.0, 3), round(y - width / 2.0, 3)]
                    for x, y in lp["polygon"]
                ])
        # Re-axis ops/features from the local face frame (u, v,
        # normal) to the drawing frame of the labeled profile view:
        # top XY (unchanged), front XZ, side YZ.  Polygon/hole
        # coordinates stay (u, v) face coordinates per the cad_engine
        # profile-plane convention; spec.length/width are the u/v
        # extents and spec.height the normal thickness.
        _signs = _axis_signs(_perm, {0: 1, 1: 1})
        _plane2, _uv, _trans = _profile_plane_frame(
            _perm, _signs, (0, 1), (0.0, 0.0, 0.0), thickness,
            centred_normal=is_rect)
        assert _plane2 == _plane and _uv == (0, 1)
        _reorient_ops_feats(ops, features_meta, _perm, _signs, _trans)
        if is_rect:
            spec = ParametricModelSpec(
                part_type="plate_with_holes",
                part_name=f"Plate ({length:g}×{width:g}×{thickness:g} mm)",
                units="mm", projection=projection,
                length=length, width=width, height=thickness,
                fillet_radius=apply_fillet,
                hole_pattern_type="none", hole_pattern_count=0,
                holes=holes_out, operations=ops,
                feature_graph={"source": "vector_pdf_generic_plate",
                               "profile_plane": _plane,
                               "profile_view": profile_type,
                               "thickness_evidence": evidence,
                               **({"thickness_undetermined": True}
                                  if thickness_undetermined else {}),
                               **({"thread_unmodeled_questions": thread_questions}
                                  if thread_questions else {}),
                               **({"bound_question_texts": bound_question_texts}
                                  if bound_question_texts else {}),
                               **({"hex_socket_fasteners": len(hex_socket_holes)}
                                  if hex_socket_holes else {})},
            )
        else:
            spec = ParametricModelSpec(
                part_type="custom_profile",
                part_name=f"Profile Plate ({length:g}×{width:g}×{thickness:g} mm)",
                units="mm", projection=projection,
                length=length, width=width, height=thickness,
                profile_polygon=[[round(x - length / 2.0, 3),
                                  round(y - width / 2.0, 3)] for x, y in poly],
                profile_holes=profile_holes,
                hole_pattern_type="none", hole_pattern_count=0,
                holes=holes_out, operations=ops,
                feature_graph={"source": "vector_pdf_generic_plate",
                               "profile_plane": _plane,
                               "profile_view": profile_type,
                               "thickness_evidence": evidence,
                               **({"hole_spacing_dimensions":
                                   hole_spacings}
                                  if hole_spacings else {}),
                               **({"thickness_undetermined": True}
                                  if thickness_undetermined else {}),
                               **({"bend_fillets": bend_fillets}
                                  if bend_fillets else {}),
                               **({"thread_unmodeled_questions": thread_questions}
                                  if thread_questions else {}),
                               **({"bound_question_texts": bound_question_texts}
                                  if bound_question_texts else {}),
                               **({"hex_socket_fasteners": len(hex_socket_holes)}
                                  if hex_socket_holes else {})},
            )
        return (spec, features_meta), notes
    return None, reasons


def _try_build_generic_l_bracket(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
) -> Tuple[Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]], List[str]]:
    """Two-leg L profile from side/front view extruded by companion width."""
    leaders = parsed.get("leader_callouts") or []
    reasons: List[str] = []
    for profile_type in ("side", "front"):
        view = views_by_type.get(profile_type)
        if view is None:
            continue
        profile = _extract_view_profile(view, mm_per_pt)
        if profile is None:
            continue
        if _profile_long_diagonal_frac(profile) > 0.25:
            continue
        poly = profile["polygon"]
        leg_a, leg_b = profile["length"], profile["width"]
        if profile["area"] / max(leg_a * leg_b, 1e-9) > 0.75:
            continue  # filled rectangle, not an L profile
        # Inner horizontal / vertical edges determine leg thickness.
        inner_h = []
        inner_v = []
        for i in range(len(poly)):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % len(poly)]
            if abs(y1 - y2) < 0.25 and 0.4 < y1 < leg_b - 0.4 \
                    and abs(x2 - x1) >= 0.35 * leg_a:
                inner_h.append(y1)
            if abs(x1 - x2) < 0.25 and 0.4 < x1 < leg_a - 0.4 \
                    and abs(y2 - y1) >= 0.35 * leg_b:
                inner_v.append(x1)
        if len(inner_h) != 1 or len(inner_v) != 1:
            continue
        t_h = min(inner_h[0], leg_b - inner_h[0])
        t_v = min(inner_v[0], leg_a - inner_v[0])
        thickness = round(0.5 * (t_h + t_v), 3)
        if abs(t_h - t_v) > max(0.4, thickness * 0.15) \
                or thickness > 0.35 * min(leg_a, leg_b) \
                or min(leg_a, leg_b) < 2.2 * thickness:
            continue
        # Exactness: profile extraction snaps coordinates into
        # clusters, shrinking extents/inner levels by up to ~0.3 mm.
        # The view bbox extents and raw HV levels are the drawn
        # geometry; snap them to dimension labels / stock evidence
        # when consistent, and rescale the polygon to match.
        _labels = _label_values(parsed)
        _stock = [float(e["value_mm"])
                  for e in (parsed.get("thickness_evidence") or [])
                  if isinstance(e, dict)
                  and isinstance(e.get("value_mm"), (int, float))]
        _h_lvls, _v_lvls = _view_hv_levels(view, mm_per_pt)
        _raw_t = [lv for lv in _h_lvls + _v_lvls
                  if 0.4 < lv < 0.35 * min(leg_a, leg_b)]
        _raw_t += [leg_a - lv for lv in _v_lvls
                   if 0.4 < leg_a - lv < 0.35 * min(leg_a, leg_b)]
        _raw_t += [leg_b - lv for lv in _h_lvls
                   if 0.4 < leg_b - lv < 0.35 * min(leg_a, leg_b)]
        _t_cands = [v for v in _stock + _labels
                    if abs(v - thickness) <= 0.4
                    and any(abs(v - rt) <= 0.4 for rt in _raw_t)]
        if _t_cands:
            thickness = round(min(_t_cands,
                                  key=lambda v: abs(v - thickness)), 3)
        _new_a = _snap_to_label(view["w"] * mm_per_pt, _labels, tol=0.4) \
            if abs(view["w"] * mm_per_pt - leg_a) <= 0.4 else leg_a
        _new_b = _snap_to_label(view["h"] * mm_per_pt, _labels, tol=0.4) \
            if abs(view["h"] * mm_per_pt - leg_b) <= 0.4 else leg_b
        if (_new_a, _new_b) != (leg_a, leg_b):
            _fx, _fy = _new_a / leg_a, _new_b / leg_b
            poly = [(round(x * _fx, 3), round(y * _fy, 3)) for x, y in poly]
            inner_h = [round(inner_h[0] * _fy, 3)]
            inner_v = [round(inner_v[0] * _fx, 3)]
            leg_a, leg_b = round(_new_a, 3), round(_new_b, 3)
        # Normalize: horizontal leg at bottom.
        flip_y = inner_h[0] > leg_b / 2.0
        if flip_y:
            poly = [(x, round(leg_b - y, 3)) for x, y in reversed(poly)]
        # Companion width: another view with one extent matching a leg.
        width = None
        companions: Dict[str, Dict[str, Any]] = {}
        for vt, cview in views_by_type.items():
            if vt == profile_type or vt not in ("top", "front", "side"):
                continue
            comp_profile = _extract_view_profile(cview, mm_per_pt)
            extents = []
            if comp_profile is not None:
                extents.append((comp_profile["length"], comp_profile["width"]))
            extents.append((cview["w"] * mm_per_pt, cview["h"] * mm_per_pt))
            for a, b in extents:
                for major, minor in ((a, b), (b, a)):
                    if any(abs(major - leg) <= max(1.5, leg * 0.07)
                           for leg in (leg_a, leg_b)) \
                            and thickness * 0.8 <= minor <= max(leg_a, leg_b) * 1.2:
                        companions[vt] = {"view": cview, "profile": comp_profile,
                                          "width": round(minor, 3)}
                        if width is None:
                            width = round(minor, 3)
                        break
                if vt in companions:
                    break
        if width is None:
            reasons.append(
                f"Generic L-bracket: {profile_type} view shows an L profile "
                f"({leg_a:g}×{leg_b:g} mm, t={thickness:g} mm) but no companion "
                "view determines the extrusion width.")
            continue
        width = _snap_to_label(width, _labels, tol=0.4)
        notes: List[str] = []
        # Bend fillet evidence: arc chain at the concave corner, or an
        # arc tangent gap closed via the concave corner (radius =
        # tangent length; modeled as an exact fillet on the profile).
        arc_pts = [p for p in poly
                   if 0.4 < p[0] < leg_a - 0.4 and 0.4 < p[1] < leg_b - 0.4
                   and abs(p[0] - inner_v[0]) > 0.4 and abs(p[1] - thickness) > 0.4]
        bend_r = 0.0
        bend_fillets = None
        # Inner bend radius from arc tangent points: where the arc
        # meets the inner faces (x=inner_v above the bend, y=thickness
        # beside it) the offset from the sharp corner is the radius.
        _tang = [p[1] - thickness for p in poly
                 if abs(p[0] - inner_v[0]) <= 0.3
                 and thickness + 0.4 < p[1] < leg_b - 0.4]
        if inner_v[0] > leg_a / 2.0:
            _tang += [inner_v[0] - p[0] for p in poly
                      if abs(p[1] - thickness) <= 0.3
                      and 0.4 < p[0] < inner_v[0] - 0.4]
        else:
            _tang += [p[0] - inner_v[0] for p in poly
                      if abs(p[1] - thickness) <= 0.3
                      and inner_v[0] + 0.4 < p[0] < leg_a - 0.4]
        _tang = [t for t in _tang if 0.2 < t < 0.45 * min(leg_a, leg_b)]
        if arc_pts and _tang:
            bend_r = round(sorted(_tang)[len(_tang) // 2], 3)
        elif arc_pts:
            bend_r = round(max(abs(p[0] - inner_v[0]) for p in arc_pts), 3)
        # Leg-tip rounding radius from gap corners away from the bend
        # (tangent lines of the rounded tips appear in leg face views).
        tip_r = 0.0
        for g in profile.get("gap_corners") or []:
            gx, gy = g["point"]
            if flip_y:
                gy = leg_b - gy
            if abs(gx - inner_v[0]) <= 0.45 and abs(gy - thickness) <= 0.45:
                continue
            if gx <= 1.0 or gy >= leg_b - 1.0 or gx >= leg_a - 1.0:
                tip_r = max(tip_r, float(g["radius"]))
        else:
            for g in profile.get("gap_corners") or []:
                gx, gy = g["point"]
                if flip_y:
                    gy = leg_b - gy
                if abs(gx - inner_v[0]) <= 0.45 and abs(gy - thickness) <= 0.45:
                    bend_r = g["radius"]
                    bend_fillets = {
                        "inner_radius": bend_r, "outer_radius": 0.0,
                        "inner_pts": [[round(gx - leg_a / 2.0, 3),
                                       round(gy - leg_b / 2.0, 3)]],
                        "outer_pts": [],
                    }
                    break
        fillet_leaders = [lc for lc in leaders if lc["kind"] == "fillet_radius"]
        # Bend-radius callout evidence: a small R leader (bend/tip
        # scale, not an arc-slot radius) whose outer bend arc is
        # drawn in the profile — raw arc points on the circle of
        # radius R+t centred one (R+t) from each outer face.  The
        # inner bend is often depicted by a diagonal tangent line,
        # so tangent-offset measurement alone overstates R.
        _bend_callout = None
        _right = inner_v[0] > leg_a / 2.0
        _raw_pts = []
        for _sx1, _sy1, _sx2, _sy2 in _view_segs_mm(view, mm_per_pt):
            _raw_pts += [(_sx1, _sy1), (_sx2, _sy2)]
        if flip_y:
            _raw_pts = [(x, leg_b - y) for x, y in _raw_pts]
        for lc in fillet_leaders:
            _r = float(lc["value_mm"])
            if _r > max(2.5 * thickness, 0.2 * min(leg_a, leg_b)):
                continue
            _cx = leg_a - (_r + thickness) if _right else (_r + thickness)
            _cy = _r + thickness
            _inliers = sum(
                1 for x, y in _raw_pts
                if abs(math.hypot(x - _cx, y - _cy) - (_r + thickness)) <= 0.12
                and (x > _cx - 0.3 if _right else x < _cx + 0.3)
                and y < _cy + 0.3)
            if _inliers >= 4:
                _bend_callout = lc
                bend_r = round(_r, 3)
                break
        if _bend_callout is not None:
            # Rebuild the exact bent profile (inner R, outer R+t).
            def _arc(cx, cy, r, a0, a1, n=6):
                return [(round(cx + r * math.cos(math.radians(
                            a0 + (a1 - a0) * i / n)), 3),
                         round(cy + r * math.sin(math.radians(
                            a0 + (a1 - a0) * i / n)), 3))
                        for i in range(n + 1)]
            _ro = bend_r + thickness
            _exact = ([(0.0, 0.0), (round(leg_a - _ro, 3), 0.0)]
                      + _arc(leg_a - _ro, _ro, _ro, -90, 0)[1:]
                      + [(leg_a, leg_b), (round(leg_a - thickness, 3), leg_b),
                         (round(leg_a - thickness, 3),
                          round(thickness + bend_r, 3))]
                      + _arc(leg_a - thickness - bend_r,
                             thickness + bend_r, bend_r, 0, -90)[1:]
                      + [(0.0, thickness)])
            if not _right:
                _exact = [(round(leg_a - x, 3), y) for x, y in reversed(_exact)]
            poly = _exact
            bend_fillets = None
        elif fillet_leaders and bend_r == 0.0:
            notes.append(
                f"Bend radius callout '{fillet_leaders[0].get('raw_text')}' not "
                "modeled — extracted L profile has a sharp inner corner.")
        elif bend_r > 0 and fillet_leaders and not any(
                abs(float(lc["value_mm"]) - bend_r) <= 0.1
                for lc in fillet_leaders
                if float(lc["value_mm"]) <= max(2.5 * thickness,
                                                0.2 * min(leg_a, leg_b))):
            # Only bend-scale leaders can contradict the modeled bend;
            # larger R leaders are arc slots / face radii, reconciled
            # as bound dimensions, not bend evidence.
            _small = [lc for lc in fillet_leaders
                      if float(lc["value_mm"]) <= max(
                          2.5 * thickness, 0.2 * min(leg_a, leg_b))]
            if _small:
                notes.append(
                    f"Bend radius callout '{_small[0].get('raw_text')}' "
                    f"does not match modeled bend radius {bend_r:g} mm within "
                    "±0.1 mm — confirm corner treatment.")
        elif bend_r == 0.0:
            notes.append("Sheet-metal bend inside radius not dimensioned — "
                         "confirm bend radius before manufacturing.")
        ops: List[Dict[str, Any]] = []
        features_meta: List[Dict[str, Any]] = [{
            "id": "outer_envelope", "feature_type": "outer_envelope",
            "source_view": profile_type, "explicit_or_inferred": "explicit",
            "params": {"length_mm": leg_a, "width_mm": width,
                       "height_mm": leg_b, "thickness_mm": thickness,
                       "inner_leg_a_mm": round(leg_a - thickness, 3),
                       "inner_leg_b_mm": round(leg_b - thickness, 3)},
        }]
        if bend_r > 0.2:
            features_meta.append({
                "id": "bend_fillet", "feature_type": "fillet",
                "source_view": profile_type, "explicit_or_inferred": "explicit",
                "params": {"radius_mm": bend_r,
                           "outer_bend_radius_mm": round(
                               bend_r + thickness, 3)},
            })
        remaining_text = " ".join(
            str(r.get("text") if isinstance(r, dict) else r)
            for r in (parsed.get("remaining_callouts") or [])).upper()
        counterbored_slot_callout = any(
            "COUNTERBORE" in str(r.get("text") if isinstance(r, dict) else r).upper()
            and "SLOT" in str(r.get("text") if isinstance(r, dict) else r).upper()
            for r in (parsed.get("remaining_callouts") or []))
        # Leg assignment from sheet alignment, not view labels (labels
        # are heuristic): a companion sharing the profile view's
        # vertical range is the vertical-leg elevation; one sharing
        # its horizontal range, or stacked with the vertical-leg view,
        # is the horizontal-leg face.  Fallback: top = horizontal.
        def _overlap(a0, a1, b0, b1):
            return max(0.0, min(a1, b1) - max(a0, b0))

        def _leg_is_horizontal(vt, cview):
            px0, py0, px1, py1 = view["bbox"]
            cx0, cy0, cx1, cy1 = cview["bbox"]
            y_ov = _overlap(py0, py1, cy0, cy1) / max(min(py1 - py0, cy1 - cy0), 1e-9)
            x_ov = _overlap(px0, px1, cx0, cx1) / max(min(px1 - px0, cx1 - cx0), 1e-9)
            x_disjoint = cx1 <= px0 + 1.0 or cx0 >= px1 - 1.0
            y_disjoint = cy1 <= py0 + 1.0 or cy0 >= py1 - 1.0
            if y_ov > 0.7 and x_disjoint:
                return False
            if x_ov > 0.7 and y_disjoint:
                return True
            for ovt, ocomp in companions.items():
                if ovt == vt:
                    continue
                ox0, oy0, ox1, oy1 = ocomp["view"]["bbox"]
                ox_ov = _overlap(ox0, ox1, cx0, cx1) / max(
                    min(ox1 - ox0, cx1 - cx0), 1e-9)
                oy_disjoint = cy1 <= oy0 + 1.0 or cy0 >= oy1 - 1.0
                oy_ov = _overlap(oy0, oy1, cy0, cy1) / max(
                    min(oy1 - oy0, cy1 - cy0), 1e-9)
                if ox_ov > 0.7 and oy_disjoint and oy_ov <= 0.7:
                    # Stacked with another companion: the one sharing
                    # the profile row is the vertical leg (handled
                    # above); this one is the horizontal leg face.
                    return True
            return vt == "top"

        # Per-leg holes/slots from companion face views.
        for vt, comp in companions.items():
            cview = comp["view"]
            cprofile = comp["profile"]
            if cprofile is None:
                continue
            face_holes = _assign_profile_circles(
                cprofile, leaders, vt, notes,
                evidence_texts=tuple(
                    str(r.get("text") if isinstance(r, dict) else r)
                    for r in (parsed.get("remaining_callouts") or [])),
                thin_segs=_thin_segs_in_view(cview, parsed, mm_per_pt),
                pcd_values=_bound_pcd_values(parsed))
            face_slots = []
            for sl in _detect_slots_with_thin(cview, parsed, mm_per_pt):
                cx = sl["cx"] - cprofile["origin"][0]
                cy = sl["cy"] - cprofile["origin"][1]
                cand = {**sl, "cx": round(cx, 3), "cy": round(cy, 3)}
                if _valid_interior_slot(cand, cprofile):
                    face_slots.append(cand)
            # Nested counterbored slot: replaces any plain slot at the
            # same centre; counterbore width from geometry, depth only
            # from a DEEP callout (else specific blocker below).
            if counterbored_slot_callout:
                for nsl in _nested_counterbored_slots(cprofile):
                    if _valid_interior_slot(nsl, cprofile):
                        face_slots = [
                            sl for sl in face_slots
                            if math.hypot(sl["cx"] - nsl["cx"],
                                          sl["cy"] - nsl["cy"]) > 2.0]
                        face_slots.append(nsl)
            is_horizontal_leg = _leg_is_horizontal(vt, cview)
            leg_len = leg_a if is_horizontal_leg else leg_b
            # Face axes: one extent is leg length, other is width.
            length_along_x = abs(cprofile["length"] - leg_len) \
                <= abs(cprofile["width"] - leg_len)
            # Bend tangent lines near the bend end are explained.  The
            # bend end in face coordinates is detected from full-width
            # lines at distance t / t+bend_r from either end (face
            # orientation on the sheet may flip the leg direction).
            bend_span = thickness + bend_r + 1.0
            bend_at_far_end = is_horizontal_leg and inner_v[0] > leg_a / 2.0
            for end in (0.0, leg_len):
                hits = 0
                for sx1, sy1, sx2, sy2 in cprofile["segs"]:
                    rx1 = sx1 - cprofile["origin"][0]
                    ry1 = sy1 - cprofile["origin"][1]
                    rx2 = sx2 - cprofile["origin"][0]
                    ry2 = sy2 - cprofile["origin"][1]
                    along1, across1 = (rx1, ry1) if length_along_x else (ry1, rx1)
                    along2, across2 = (rx2, ry2) if length_along_x else (ry2, rx2)
                    if abs(along1 - along2) <= 0.3 \
                            and abs(across2 - across1) >= 0.85 * width \
                            and any(abs(abs(along1 - end) - d) <= 0.6
                                    for d in (thickness, thickness + bend_r)):
                        hits += 1
                if hits:
                    bend_at_far_end = end > 0
                    break
            if bend_at_far_end:
                along_rect = (leg_len - bend_span, leg_len)
            else:
                along_rect = (0.0, bend_span)
            if length_along_x:
                explain = [(along_rect[0], 0.0, along_rect[1], width)]
            else:
                explain = [(0.0, along_rect[0], width, along_rect[1])]
            # Rounded leg tip (radius evidence in the L profile): its
            # tangent line spans the leg width one tip-radius from the
            # far end of each leg face.
            if tip_r > 0.2:
                tip_span = tip_r + 1.0
                far_rect = (0.0, tip_span) if bend_at_far_end \
                    else (leg_len - tip_span, leg_len)
                if length_along_x:
                    explain.append((far_rect[0], 0.0, far_rect[1], width))
                else:
                    explain.append((0.0, far_rect[0], width, far_rect[1]))
            # Counterbore slot outline lines are explained geometry.
            for sl in face_slots:
                if sl.get("counterbore_width"):
                    hl = sl["counterbore_length"] / 2.0
                    hw = sl["counterbore_width"] / 2.0
                    if sl["angle_deg"] == 0:
                        explain.append((sl["cx"] - hl, sl["cy"] - hw,
                                        sl["cx"] + hl, sl["cy"] + hw))
                    else:
                        explain.append((sl["cx"] - hw, sl["cy"] - hl,
                                        sl["cx"] + hw, sl["cy"] + hl))
            unexplained_n, unexplained_len = _unexplained_interior_segs(
                cprofile, face_holes, face_slots, [], explain_rects=explain)
            if unexplained_n >= 2 or unexplained_len > width:
                notes.append(
                    f"{unexplained_n} interior edge segment(s) "
                    f"({unexplained_len:g} mm) in {vt} leg view not assigned "
                    "to modeled holes/slots — confirm unmodeled feature geometry.")
            nested_slots = [sl for sl in face_slots
                            if sl.get("counterbore_width")]
            if counterbored_slot_callout and not nested_slots \
                    and (face_slots or unexplained_n):
                notes.append("Counterbored slot callout present — slot "
                             "counterbore diameter/depth not modeled.")
            # Face along-axis flip: bend end in the face view vs bend
            # end of the leg in solid coordinates (horizontal leg bend
            # at inner_v side; vertical leg bend at the bottom).
            solid_bend_far = (inner_v[0] > leg_a / 2.0) \
                if is_horizontal_leg else False
            flip_along = bend_at_far_end != solid_bend_far

            def _map(cx: float, cy: float) -> Tuple[float, float]:
                along = cx if length_along_x else cy
                across = cy if length_along_x else cx
                if flip_along:
                    along = leg_len - along
                return round(along - leg_len / 2.0, 3), round(across - width / 2.0, 3)
            for hi, h in enumerate(face_holes):
                hid = f"{vt}_hole_{hi + 1}"
                along, across = _map(h["cx"], h["cy"])
                features_meta.append({
                    "id": hid, "feature_type": "through_hole",
                    "source_view": vt, "explicit_or_inferred": "explicit",
                    "params": {"diameter_mm": h["diameter"],
                               "depth_mm": thickness,
                               "x_from_left_mm": h["cx"],
                               "y_from_bottom_mm": h["cy"]},
                })
                if is_horizontal_leg:
                    ops.append({
                        "id": hid, "name": f"Leg Hole Ø{h['diameter']:g} mm",
                        "op_type": "extrude_cut",
                        "sketch_plane": {"kind": "plane", "plane": "XY",
                                         "offset": round(-leg_b / 2.0 + thickness + 1.0, 3),
                                         "origin": [0, 0, round(-leg_b / 2.0 + thickness + 1.0, 3)],
                                         "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                        "entities": [{"id": f"{hid}_c", "kind": "circle",
                                      "cx": along, "cy": round(across - width / 2.0, 3),
                                      "r": round(h["diameter"] / 2.0, 3)}],
                        "constraints": [],
                        "params": {"depth": thickness + 4.0, "direction": "-",
                                   "both": False},
                    })
                else:
                    ops.append({
                        "id": hid, "name": f"Leg Hole Ø{h['diameter']:g} mm",
                        "op_type": "extrude_cut",
                        "sketch_plane": {"kind": "plane", "plane": "YZ", "offset": 0.0,
                                         "origin": [0, 0, 0], "normal": [1, 0, 0],
                                         "x_dir": [0, 1, 0]},
                        "entities": [{"id": f"{hid}_c", "kind": "circle",
                                      "cx": round(across - width / 2.0, 3), "cy": along,
                                      "r": round(h["diameter"] / 2.0, 3)}],
                        "constraints": [],
                        "params": {"depth": leg_a + 4.0, "direction": "+",
                                   "both": True},
                    })
            for si, sl in enumerate(face_slots):
                sid = f"{vt}_slot_{si + 1}"
                along, across = _map(sl["cx"], sl["cy"])
                # Slot angle in face coords -> leg coords.
                angle = sl["angle_deg"]
                if not length_along_x:
                    angle = 90.0 - angle
                features_meta.append({
                    "id": sid, "feature_type": "slot",
                    "source_view": vt, "explicit_or_inferred": "explicit",
                    "params": {"length_mm": sl["length"], "width_mm": sl["width"],
                               "depth_mm": thickness,
                               "x_from_left_mm": sl["cx"],
                               "y_from_bottom_mm": sl["cy"]},
                })
                if is_horizontal_leg:
                    ops.append({
                        "id": sid, "name": f"Leg Slot {sl['width']:g}×{sl['length']:g} mm",
                        "op_type": "extrude_cut",
                        "sketch_plane": {"kind": "plane", "plane": "XY",
                                         "offset": round(-leg_b / 2.0 + thickness + 1.0, 3),
                                         "origin": [0, 0, round(-leg_b / 2.0 + thickness + 1.0, 3)],
                                         "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                        "entities": [{"id": f"{sid}_e", "kind": "slot", "cx": along,
                                      "cy": round(across - width / 2.0, 3),
                                      "length": sl["length"], "width": sl["width"],
                                      "angle_deg": angle}],
                        "constraints": [],
                        "params": {"depth": thickness + 4.0, "direction": "-",
                                   "both": False},
                    })
                else:
                    # YZ sketch: x = across (width), y = along leg (Z).
                    ops.append({
                        "id": sid, "name": f"Leg Slot {sl['width']:g}×{sl['length']:g} mm",
                        "op_type": "extrude_cut",
                        "sketch_plane": {"kind": "plane", "plane": "YZ", "offset": 0.0,
                                         "origin": [0, 0, 0], "normal": [1, 0, 0],
                                         "x_dir": [0, 1, 0]},
                        "entities": [{"id": f"{sid}_e", "kind": "slot",
                                      "cx": round(across - width / 2.0, 3), "cy": along,
                                      "length": sl["length"], "width": sl["width"],
                                      "angle_deg": 90.0 - angle}],
                        "constraints": [],
                        "params": {"depth": leg_a + 4.0, "direction": "+",
                                   "both": True},
                    })
                if sl.get("counterbore_width"):
                    cb_w = sl["counterbore_width"]
                    cb_len = sl["counterbore_length"]
                    depth_ev = _slot_counterbore_depth(parsed, thickness)
                    cb_id = f"{sid}_counterbore"
                    features_meta.append({
                        "id": cb_id, "feature_type": "counterbore_slot",
                        "source_view": vt,
                        "explicit_or_inferred": "explicit",
                        "params": {"length_mm": cb_len, "width_mm": cb_w,
                                   **({"depth_mm": depth_ev[0],
                                       "counterbore_depth_mm": depth_ev[0],
                                       "depth_evidence": depth_ev[1]}
                                      if depth_ev else
                                      {"counterbore_width_mm": cb_w})},
                    })
                    if depth_ev and is_horizontal_leg:
                        ops.append({
                            "id": cb_id,
                            "name": f"Counterbored slot {cb_w:g}×{depth_ev[0]:g} mm",
                            "op_type": "extrude_cut",
                            "sketch_plane": {"kind": "plane", "plane": "XY",
                                             "offset": round(-leg_b / 2.0 + thickness + 1.0, 3),
                                             "origin": [0, 0, round(-leg_b / 2.0 + thickness + 1.0, 3)],
                                             "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                            "entities": [{"id": f"{cb_id}_e", "kind": "slot",
                                          "cx": along,
                                          "cy": round(across - width / 2.0, 3),
                                          "length": cb_len, "width": cb_w,
                                          "angle_deg": angle}],
                            "constraints": [],
                            "params": {"depth": round(depth_ev[0] + 1.0, 3),
                                       "direction": "-", "both": False},
                        })
                    else:
                        notes.append(
                            f"Counterbored slot modeled {sl['width']:g}×"
                            f"{sl['length']:g} mm through with counterbore "
                            f"width {cb_w:g} mm from nested geometry — "
                            "counterbore depth not determined by callout "
                            "or companion elevation; confirm depth "
                            "before VERIFIED.")
        # Re-axis local (leg_a, width, leg_b) to the labeled views:
        # an L profile labelled side must project as the side view
        # (leg_a on Y), not as the front silhouette (leg_a on X).
        _view_axes = [(profile_type, (0, 2))]
        for _vt, _comp in companions.items():
            _horiz = _leg_is_horizontal(_vt, _comp["view"])
            _view_axes.append((_vt, (0, 1) if _horiz else (2, 1)))
        _perm = _choose_axis_perm(_view_axes, prefer_up_axis=2)
        _signs = _axis_signs(_perm, {
            0: 1 if inner_v[0] <= leg_a / 2.0 else -1,
            2: -1 if flip_y else 1})
        _plane, _uv, _trans = _profile_plane_frame(
            _perm, _signs, (0, 2), (0.0, -width / 2.0, 0.0), width)
        _reorient_ops_feats(ops, features_meta, _perm, _signs, _trans)
        _extents = (leg_a, width, leg_b)
        _env = _envelope_drawing_axes(_perm, _extents)
        for _f in features_meta:
            if _f.get("feature_type") == "outer_envelope":
                _f["params"].update({"length_mm": _env[0],
                                     "width_mm": _env[1],
                                     "height_mm": _env[2]})
        _poly_c = [(x - leg_a / 2.0, 0.0, y - leg_b / 2.0) for x, y in poly]
        _poly_uv = [[round(_signs[_uv[0]] * p[_uv[0]], 3),
                     round(_signs[_uv[1]] * p[_uv[1]], 3)]
                    for p in _poly_c]
        if bend_fillets:
            bend_fillets = dict(bend_fillets)
            for _key in ("inner_pts", "outer_pts"):
                bend_fillets[_key] = [
                    [round(_signs[_uv[0]] * (pt[0] if _uv[0] == 0 else pt[1]), 3),
                     round(_signs[_uv[1]] * (pt[0] if _uv[1] == 0 else pt[1]), 3)]
                    for pt in bend_fillets.get(_key) or []]
        spec = ParametricModelSpec(
            part_type="custom_profile",
            part_name=f"L-Bracket ({leg_a:g}×{width:g}×{leg_b:g} mm, t={thickness:g})",
            units="mm", projection=projection,
            length=_extents[_uv[0]], width=_extents[_uv[1]], height=width,
            profile_polygon=_poly_uv,
            hole_pattern_type="none", hole_pattern_count=0,
            operations=ops,
            feature_graph={"source": "vector_pdf_generic_l_bracket",
                           "profile_plane": _plane,
                           "profile_view": profile_type,
                           "thickness_mm": thickness,
                           "envelope_mm": _env,
                           **({"bend_fillets": bend_fillets}
                              if bend_fillets else {})},
        )
        return (spec, features_meta), notes
    return None, reasons



# ---------------------------------------------------------------------------
# Phase 13 worker Y: gusset angle bracket + hex coupler builders.
# Both model only geometry the dimensions / calibrated drawn profile
# determine; genuinely undimensioned features (member thicknesses with
# no dimension, tapped-hole depth, slit width, clamp-screw hole
# diameters/depths) are modeled at drawn size where a projection needs
# them (or left uncut where a diameter would be a guess) and named as
# blocking missing_info — never silently VERIFIED.
# ---------------------------------------------------------------------------

def _label_values(parsed: Dict[str, Any]) -> List[float]:
    vals = [float(d["value_mm"]) for d in (parsed.get("linear_dims") or [])
            if isinstance(d.get("value_mm"), (int, float))]
    vals += [float(lc["value_mm"]) for lc in (parsed.get("leader_callouts") or [])
             if isinstance(lc.get("value_mm"), (int, float))]
    vals += [float(b["value_mm"]) for b in (parsed.get("_bound_callouts") or [])
             if isinstance(b.get("value_mm"), (int, float))]
    return vals


def _snap_to_label(v: float, labels: List[float], tol: float = 0.35) -> float:
    cands = [lv for lv in labels if abs(lv - v) <= tol]
    return round(min(cands, key=lambda lv: abs(lv - v)), 3) if cands else round(v, 3)


def _dim_matches(v: float, labels: List[float], tol: float = 0.12) -> bool:
    return any(abs(lv - v) <= tol for lv in labels)


def _recovered_centres(view: Dict[str, Any], mm_per_pt: float,
                       profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Distinct circle centres rel profile origin, all diameters kept."""
    ox, oy = profile["origin"]
    groups: List[Dict[str, Any]] = []
    raw = list(profile.get("circles") or []) + _recover_tessellated_circles(profile)
    for c in raw:
        cx, cy = c["cx"] - ox, c["cy"] - oy
        grp = next((g for g in groups
                    if math.hypot(g["cx"] - cx, g["cy"] - cy) <= 0.5), None)
        if grp is None:
            grp = {"cx": round(cx, 3), "cy": round(cy, 3), "dias": []}
            groups.append(grp)
        if not any(abs(d - c["diameter"]) <= 0.15 for d in grp["dias"]):
            grp["dias"].append(round(float(c["diameter"]), 3))
    for g in groups:
        g["dias"].sort()
    return groups


def _face_plane(origin, normal, x_dir) -> Dict[str, Any]:
    return {"kind": "face", "plane": "XY", "offset": 0.0,
            "origin": [round(float(v), 3) for v in origin],
            "normal": [float(v) for v in normal],
            "x_dir": [float(v) for v in x_dir]}


def _sketch_xy(point, origin, normal, x_dir) -> Tuple[float, float]:
    # build123d Plane: y_dir = z_dir (normal) x x_dir.
    y_dir = (normal[1] * x_dir[2] - normal[2] * x_dir[1],
             normal[2] * x_dir[0] - normal[0] * x_dir[2],
             normal[0] * x_dir[1] - normal[1] * x_dir[0])
    d = [point[i] - origin[i] for i in range(3)]
    return (round(sum(d[i] * x_dir[i] for i in range(3)), 3),
            round(sum(d[i] * y_dir[i] for i in range(3)), 3))


def _circle_cut_op(op_id: str, name: str, centre, normal, x_dir,
                   dia: float, depth: float) -> Dict[str, Any]:
    """Cutter starting 1 mm before `centre` along -normal, extruded +normal.

    `centre` is a point on the entry face; depth includes the 1 mm lead-in.
    """
    origin = [centre[i] - normal[i] for i in range(3)]
    cx, cy = _sketch_xy(centre, origin, normal, x_dir)
    return {"id": op_id, "name": name, "op_type": "extrude_cut",
            "sketch_plane": _face_plane(origin, normal, x_dir),
            "entities": [{"id": f"{op_id}_c", "kind": "circle",
                          "cx": cx, "cy": cy, "r": round(dia / 2.0, 3)}],
            "constraints": [],
            "params": {"depth": round(depth, 3), "direction": "+",
                       "both": False}}


def _try_build_gusset_bracket(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Two-leg angle bracket with side gusset ribs.

    Geometric signature (labels are heuristic, roles are assigned by
    extents): a rectangular leg elevation carrying a dense hole grid
    (>=16 centres) + slots; a side elevation of the same height whose
    profile is the rib silhouette (long diagonal, area well under its
    bbox); a plan of leg width x side depth with a leg-thickness strip
    and symmetric rib inner-face lines; and an opposite plan (detail
    view) carrying the base slots/cluster.  Leg/base/rib thicknesses
    come from the calibrated drawn levels; when no dimension label
    matches a thickness it blocks by name.  Tapped holes are cut at
    major diameter through their local member with depth named as
    undimensioned; top-face thread positions are recorded, not cut
    (their depth along the leg is not determined at all).
    """
    import re as _re_gus
    views = [v for k, v in views_by_type.items()
             if v is not None and k in ("top", "front", "side", "detail")]
    if len(views) < 4:
        return None
    labels = _label_values(parsed)
    leaders = parsed.get("leader_callouts") or []
    leader_dias = [float(lc["value_mm"]) for lc in leaders
                   if lc.get("kind") == "diameter"
                   and isinstance(lc.get("value_mm"), (int, float))]
    remaining = " ".join(str(r.get("text") if isinstance(r, dict) else r)
                         for r in (parsed.get("remaining_callouts") or []))
    thread_majors = [float(m.group(1)) for m in
                     _re_gus.finditer(r"\bM(\d+(?:\.\d+)?)\s*[xX]\s*\d",
                                      remaining.upper())]

    def snap_dia(d: float) -> float:
        for cand in leader_dias + thread_majors:
            if abs(cand - d) <= 0.15:
                return round(cand, 3)
        return round(d, 3)

    # --- assign view roles by geometry -----------------------------------
    profiles = {}
    for v in views:
        p = _extract_view_profile(v, mm_per_pt)
        if p is not None:
            profiles[id(v)] = p
    elev = side = plan = detail = None
    elev_p = side_p = detail_p = None
    for v in views:
        p = profiles.get(id(v))
        if p is None:
            continue
        w, h = p["length"], p["width"]
        if p["area"] < 0.92 * w * h or min(w, h) < 40.0:
            continue
        centres = [c for c in _recovered_centres(v, mm_per_pt, p)
                   if c["dias"] and c["dias"][0] >= 3.0
                   and 0.0 <= c["cx"] <= w and 0.0 <= c["cy"] <= h]
        if len(centres) >= 16:
            elev, elev_p = v, p
            break
    if elev is None:
        return None
    W = _snap_to_label(elev_p["length"], labels)
    H = _snap_to_label(elev_p["width"], labels)
    for v in views:
        if v is elev:
            continue
        p = profiles.get(id(v))
        if p is None or abs(p["width"] - H) > max(1.5, H * 0.02):
            continue
        if p["length"] >= W or p["area"] > 0.82 * p["length"] * p["width"]:
            continue
        if _profile_long_diagonal_frac(p) < 0.04:
            continue
        side, side_p = v, p
        break
    if side is None:
        return None
    D = _snap_to_label(side_p["length"], labels, tol=0.8)
    # Plan: width matches W, level span matches D, strip + rib lines.
    for v in views:
        if v in (elev, side):
            continue
        if abs(v["w"] * mm_per_pt - W) > max(1.5, W * 0.02):
            continue
        h_lvls, v_lvls = _view_hv_levels(v, mm_per_pt)
        if not h_lvls or abs((max(h_lvls) - min(h_lvls)) - D) > max(1.5, D * 0.03):
            continue
        plan = v
        break
    if plan is None:
        return None
    for v in views:
        if v in (elev, side, plan):
            continue
        p = profiles.get(id(v))
        if p is None:
            continue
        if abs(p["length"] - W) <= max(1.5, W * 0.02) \
                and abs(p["width"] - D) <= max(1.5, D * 0.03):
            detail, detail_p = v, p
            break
    if detail is None:
        return None

    # --- member thicknesses from drawn levels ----------------------------
    side_h, _side_v = _view_hv_levels(side, mm_per_pt)
    base_t_cands = [lv for lv in side_h if 0.08 * H < lv < 0.35 * H]
    if not base_t_cands:
        return None
    base_t = round(max(base_t_cands), 3)
    # Leg thickness: side-profile top edge extent, confirmed by plan strip.
    top_pts = [x for x, y in side_p["polygon"] if y > 0.95 * side_p["width"]]
    if not top_pts:
        return None
    leg_t_side = max(top_pts)
    plan_h, plan_v = _view_hv_levels(plan, mm_per_pt)
    plan_y0 = min(plan_h)
    strip = [lv - plan_y0 for lv in plan_h
             if 0.1 * D < lv - plan_y0 < 0.6 * D]
    if not strip:
        return None
    leg_t = round(min(strip, key=lambda s: abs(s - leg_t_side)), 3)
    if abs(leg_t - leg_t_side) > 2.5 or leg_t >= D * 0.6:
        return None
    # Rib thickness: symmetric inner-face vertical levels in the plan.
    rib_t = None
    for lv in plan_v:
        if 0.04 * W < lv < 0.25 * W and any(
                abs((W - lv) - other) <= 0.6 for other in plan_v):
            rib_t = round(lv, 3)
            break
    if rib_t is None:
        return None

    notes: List[str] = []
    for name, t in (("vertical-leg thickness", leg_t),
                    ("base thickness", base_t),
                    ("side-rib thickness", rib_t)):
        if not _dim_matches(t, labels):
            notes.append(
                f"Gusset bracket {name} ({t:g} mm from calibrated drawn "
                "profile) is not dimensioned on the sheet — confirm "
                "before VERIFIED.")
    notes.append(
        "Interior construction of the legs (solid vs hollow/pocketed "
        "behind the leg faces) is not determined by the orthographic "
        "views (no section) — modeled solid at the drawn envelope "
        "thickness; confirm before VERIFIED.")
    if thread_majors:
        notes.append(
            f"Tapped-hole depth not dimensioned (M{thread_majors[0]:g} "
            "callouts give no depth); bores modeled at major diameter "
            "through their local member for envelope/projection — "
            "confirm thread depth before VERIFIED.")

    # Solid frame: X width centred, Y depth (back face -D/2, front +D/2),
    # Z height (bottom -H/2).  Leg occupies the back strip of the base.
    ops: List[Dict[str, Any]] = []
    feats: List[Dict[str, Any]] = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": "front", "explicit_or_inferred": "explicit",
        "params": {"length_mm": W, "width_mm": D, "height_mm": H,
                   "leg_thickness_mm": leg_t, "base_thickness_mm": base_t,
                   "rib_thickness_mm": rib_t}}]
    # Vertical leg boss.
    leg_origin = [0.0, -D / 2.0 + leg_t / 2.0, -H / 2.0]
    ops.append({
        "id": "vertical_leg", "name": f"Vertical leg {W:g}x{H:g}x{leg_t:g} mm",
        "op_type": "extrude_boss",
        "sketch_plane": _face_plane(leg_origin, [0, 0, 1], [1, 0, 0]),
        "entities": [{"id": "vertical_leg_e", "kind": "rect", "cx": 0.0,
                      "cy": 0.0, "w": W, "h": leg_t, "angle_deg": 0.0}],
        "constraints": [],
        "params": {"depth": H, "direction": "+", "both": False}})
    feats.append({"id": "vertical_leg", "feature_type": "leg",
                  "source_view": "front", "explicit_or_inferred": "explicit",
                  "params": {"length_mm": W, "height_mm": H,
                             "thickness_mm": leg_t}})
    feats.append({"id": "base_leg", "feature_type": "leg",
                  "source_view": "top", "explicit_or_inferred": "explicit",
                  "params": {"length_mm": W, "width_mm": D,
                             "thickness_mm": base_t}})
    # Side ribs from the extracted side silhouette (scaled to snapped D/H).
    sx = D / side_p["length"]
    sy = H / side_p["width"]
    rib_poly = [(round(x * sx - D / 2.0, 3), round(y * sy - H / 2.0, 3))
                for x, y in side_p["polygon"]]
    rib_poly = _simplify_polygon(rib_poly)
    for side_name, x_face in (("left", -W / 2.0), ("right", W / 2.0 - rib_t)):
        origin = [x_face, 0.0, 0.0]
        pts = [_sketch_xy([x_face, yy, zz], origin, [1, 0, 0], [0, 1, 0])
               for yy, zz in rib_poly]
        ops.append({
            "id": f"rib_{side_name}",
            "name": f"Side gusset rib ({side_name}, t={rib_t:g} mm)",
            "op_type": "extrude_boss",
            "sketch_plane": _face_plane(origin, [1, 0, 0], [0, 1, 0]),
            "entities": [{"id": f"rib_{side_name}_e{i}", "kind": "line",
                          "x1": pts[i][0], "y1": pts[i][1],
                          "x2": pts[(i + 1) % len(pts)][0],
                          "y2": pts[(i + 1) % len(pts)][1]}
                         for i in range(len(pts))],
            "constraints": [],
            "params": {"depth": rib_t, "direction": "+", "both": False}})
        feats.append({"id": f"rib_{side_name}", "feature_type": "rib",
                      "source_view": "side",
                      "explicit_or_inferred": "explicit",
                      "params": {"thickness_mm": rib_t, "height_mm": H,
                                 "depth_mm": D}})

    hole_seq = [0]

    def add_hole(centre, normal, x_dir, dia, member_t, source, extra=None):
        hole_seq[0] += 1
        hid = f"hole_{hole_seq[0]}"
        ops.append(_circle_cut_op(
            hid, f"Hole Ø{dia:g} mm ({source})", centre, normal, x_dir,
            dia, member_t + 2.0))
        feats.append({"id": hid, "feature_type": "through_hole",
                      "source_view": source,
                      "explicit_or_inferred": "explicit",
                      "params": {"diameter_mm": dia,
                                 "depth_mm": round(member_t, 3),
                                 **(extra or {})}})

    # Front leg grid holes + slots (through leg thickness, along Y).
    elev_centres = [c for c in _recovered_centres(elev, mm_per_pt, elev_p)
                    if c["dias"] and c["dias"][0] >= 3.0
                    and 0.0 <= c["cx"] <= W and 0.0 <= c["cy"] <= H]
    for c in elev_centres:
        dia = snap_dia(c["dias"][0])
        add_hole([c["cx"] - W / 2.0, -D / 2.0, c["cy"] - H / 2.0],
                 [0, 1, 0], [1, 0, 0], dia, leg_t, "front",
                 {"x_from_left_mm": round(c["cx"], 3),
                  "y_from_bottom_mm": round(c["cy"], 3),
                  "x_from_centre_mm": round(abs(c["cx"] - W / 2.0), 3)})
    slot_w = leader_dias[0] if leader_dias else None
    for i, sl in enumerate(_detect_slots_both_orientations(elev, mm_per_pt)):
        cx = sl["cx"] - elev_p["origin"][0]
        cy = sl["cy"] - elev_p["origin"][1]
        if sl["angle_deg"] != 90.0 or not (0 < cx < W and 0 < cy < H) \
                or sl["width"] > 0.2 * W:
            continue
        width = snap_dia(sl["width"])
        length = round(sl["length"], 3)
        origin = [cx - W / 2.0, -D / 2.0 - 1.0, cy - H / 2.0]
        scx, scy = _sketch_xy(origin, origin, [0, 1, 0], [1, 0, 0])
        ops.append({
            "id": f"front_slot_{i + 1}",
            "name": f"Leg slot {width:g}x{length:g} mm",
            "op_type": "extrude_cut",
            "sketch_plane": _face_plane(origin, [0, 1, 0], [1, 0, 0]),
            "entities": [{"id": f"front_slot_{i + 1}_e", "kind": "slot",
                          "cx": scx, "cy": scy, "length": length,
                          "width": width, "angle_deg": 90.0}],
            "constraints": [],
            "params": {"depth": round(leg_t + 2.0, 3), "direction": "+",
                       "both": False}})
        feats.append({"id": f"front_slot_{i + 1}", "feature_type": "slot",
                      "source_view": "front",
                      "explicit_or_inferred": "explicit",
                      "params": {"width_mm": width, "length_mm": length,
                                 "centre_distance_mm": round(length - width, 3),
                                 "x_from_left_mm": round(cx, 3),
                                 "y_from_bottom_mm": round(cy, 3)}})

    # Rib face holes (both sides, through rib thickness along X).
    rib_centres = [c for c in _recovered_centres(side, mm_per_pt, side_p)
                   if c["dias"] and c["dias"][0] >= 3.0
                   and 0.0 <= c["cx"] <= D and 0.0 <= c["cy"] <= H]
    for c in rib_centres:
        dia = snap_dia(c["dias"][0])
        yy = c["cx"] * sx - D / 2.0
        zz = c["cy"] * sy - H / 2.0
        for x_face, normal in ((-W / 2.0, [1, 0, 0]),
                               (W / 2.0, [-1, 0, 0])):
            add_hole([x_face, yy, zz], normal, [0, 1, 0], dia, rib_t,
                     "side",
                     {"x_from_back_mm": round(c["cx"] * sx, 3),
                      "y_from_bottom_mm": round(c["cy"] * sy, 3)})

    # Plan strip holes: top face of the leg — positions recorded only.
    plan_p = _extract_view_profile(plan, mm_per_pt)
    top_face = []
    if plan_p is not None:
        for c in _recovered_centres(plan, mm_per_pt, plan_p):
            if not c["dias"] or c["dias"][0] < 3.0:
                continue
            if c["cy"] <= leg_t + 2.0 and 0.0 <= c["cx"] <= W:
                top_face.append(c)
    if top_face:
        notes.append(
            f"{len(top_face)} top-face hole(s) in the vertical leg are "
            "positioned on the plan but their depth along the leg is not "
            "dimensioned — not cut; confirm depth before VERIFIED.")
        for i, c in enumerate(top_face):
            feats.append({
                "id": f"top_face_thread_{i + 1}",
                "feature_type": "top_face_thread_position",
                "source_view": "top", "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": snap_dia(c["dias"][0]),
                           "x_from_left_mm": round(c["cx"], 3),
                           "y_from_back_mm": round(c["cy"], 3)}})

    # Base features from the opposite plan (detail): straight slots,
    # cluster holes, arc slots.  Detail y is measured from the front
    # edge, so depth-from-back = D - y.
    detail_slots = []
    for sl in _detect_slots_both_orientations(detail, mm_per_pt):
        cx = sl["cx"] - detail_p["origin"][0]
        cy = sl["cy"] - detail_p["origin"][1]
        if sl["angle_deg"] == 90.0 and 0 < cx < W and 0 < cy < D \
                and sl["width"] <= 0.2 * W:
            detail_slots.append({**sl, "cx": cx, "cy": cy})
    for i, sl in enumerate(detail_slots):
        width = snap_dia(sl["width"])
        length = round(sl["length"], 3)
        origin = [sl["cx"] - W / 2.0, (D - sl["cy"]) - D / 2.0, -H / 2.0 - 1.0]
        ops.append({
            "id": f"base_slot_{i + 1}",
            "name": f"Base slot {width:g}x{length:g} mm",
            "op_type": "extrude_cut",
            "sketch_plane": _face_plane(origin, [0, 0, 1], [1, 0, 0]),
            "entities": [{"id": f"base_slot_{i + 1}_e", "kind": "slot",
                          "cx": 0.0, "cy": 0.0, "length": length,
                          "width": width, "angle_deg": 90.0}],
            "constraints": [],
            "params": {"depth": round(base_t + 2.0, 3), "direction": "+",
                       "both": False}})
        feats.append({"id": f"base_slot_{i + 1}", "feature_type": "slot",
                      "source_view": "top",
                      "explicit_or_inferred": "explicit",
                      "params": {"width_mm": width, "length_mm": length,
                                 "centre_distance_mm": round(length - width, 3),
                                 "x_from_left_mm": round(sl["cx"], 3),
                                 "end_from_back_mm": round(
                                     D - (sl["cy"] + (length - width) / 2.0), 3),
                                 "far_end_from_back_mm": round(
                                     D - (sl["cy"] - (length - width) / 2.0), 3)}})
    if len(detail_slots) >= 2:
        xs = sorted(s["cx"] for s in detail_slots)
        feats.append({"id": "base_slot_spacing", "feature_type": "slot_spacing",
                      "source_view": "top", "explicit_or_inferred": "explicit",
                      "params": {"spacing_mm": round(xs[-1] - xs[0], 3)}})

    detail_centres = _recovered_centres(detail, mm_per_pt, detail_p)
    cluster = []
    for c in detail_centres:
        if not c["dias"]:
            continue
        if c["dias"][0] < 3.0:
            notes.append(
                f"Small Ø{c['dias'][0]:g} mm circle in the base plan at "
                f"({c['cx']:g}, {c['cy']:g}) mm is not dimensioned — "
                "not modeled; confirm dowel/pin feature before VERIFIED.")
            continue
        # Circles inside a straight slot are slot-end depiction/step
        # evidence, not separate holes.
        if any(abs(c["cx"] - s["cx"]) <= s["width"] / 2.0 + 0.5
               and abs(c["cy"] - s["cy"]) <= s["length"] / 2.0
               for s in detail_slots):
            notes.append(
                f"Ø{snap_dia(c['dias'][0]):g} mm circle at base slot end "
                f"({c['cx']:g}, {c['cy']:g}) mm not assigned — confirm "
                "counterbore/step at slot end before VERIFIED.")
            continue
        if 0.0 <= c["cx"] <= W and 0.0 <= c["cy"] <= D:
            cluster.append(c)
    for c in cluster:
        dia = snap_dia(c["dias"][0])
        add_hole([c["cx"] - W / 2.0, (D - c["cy"]) - D / 2.0, -H / 2.0],
                 [0, 0, 1], [1, 0, 0], dia, base_t, "top",
                 {"x_from_left_mm": round(c["cx"], 3),
                  "y_from_front_mm": round(c["cy"], 3),
                  "y_from_back_mm": round(D - c["cy"], 3)})

    # Arc slots around the cluster centre (clearance hole nearest the
    # cluster centroid): diagonal segment midpoints form two radius
    # bands; angular groups give each arc's span.
    if cluster and slot_w:
        ccx = sum(c["cx"] for c in cluster) / len(cluster)
        ccy = sum(c["cy"] for c in cluster) / len(cluster)
        centre_c = min(cluster, key=lambda c: math.hypot(c["cx"] - ccx,
                                                         c["cy"] - ccy))
        ccx, ccy = centre_c["cx"], centre_c["cy"]
        pts = []
        for x1, y1, x2, y2 in _view_segs_mm(detail, mm_per_pt):
            x1 -= detail_p["origin"][0]
            x2 -= detail_p["origin"][0]
            y1 -= detail_p["origin"][1]
            y2 -= detail_p["origin"][1]
            if abs(x2 - x1) <= 0.3 or abs(y2 - y1) <= 0.3:
                continue
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            r = math.hypot(mx - ccx, my - ccy)
            if 0.08 * W < r < 0.35 * W:
                pts.append((math.degrees(math.atan2(my - ccy, mx - ccx)), r))
        # Radius bands: inner/outer arc walls separated by slot width.
        radii = sorted(r for _a, r in pts)
        bands = []
        for r in radii:
            if bands and r - bands[-1][-1] <= 0.6:
                bands[-1].append(r)
            else:
                bands.append([r])
        bands = [b for b in bands if len(b) >= 6]
        if len(bands) >= 2:
            r_in = sum(bands[0]) / len(bands[0])
            r_out = sum(bands[-1]) / len(bands[-1])
            r_mid = 0.5 * (r_in + r_out)
            if abs((r_out - r_in) - slot_w) <= 1.0:
                wall_pts = [(a, r) for a, r in pts
                            if abs(r - r_in) <= 0.6 or abs(r - r_out) <= 0.6]
                angs = sorted(a for a, _r in wall_pts)
                groups = [[angs[0]]]
                for a in angs[1:]:
                    if a - groups[-1][-1] > 25.0:
                        groups.append([a])
                    else:
                        groups[-1].append(a)
                arc_i = 0
                for g in groups:
                    if len(g) < 8 or g[-1] - g[0] < 30.0:
                        continue
                    arc_i += 1
                    a0, a1 = g[0] + 2.0, g[-1] - 2.0
                    # Sketch in base plane: x right, y toward front
                    # (detail y), cutter along +Z from below the base.
                    origin = [ccx - W / 2.0, (D - ccy) - D / 2.0, -H / 2.0 - 1.0]

                    def arc_pt(r, ang_deg):
                        # Detail y toward front = solid -Y.
                        return (round(r * math.cos(math.radians(ang_deg)), 3),
                                round(-r * math.sin(math.radians(ang_deg)), 3))

                    def arc_ent(eid, r, ang0, ang1):
                        return {"id": eid, "kind": "arc",
                                "x1": arc_pt(r, ang0)[0], "y1": arc_pt(r, ang0)[1],
                                "xm": arc_pt(r, 0.5 * (ang0 + ang1))[0],
                                "ym": arc_pt(r, 0.5 * (ang0 + ang1))[1],
                                "x2": arc_pt(r, ang1)[0], "y2": arc_pt(r, ang1)[1]}

                    def cap_ent(eid, ang, r_from, r_to):
                        # Semicircular end cap around centreline end.
                        cen = arc_pt(r_mid, ang)
                        tang = (-math.sin(math.radians(ang)),
                                math.cos(math.radians(ang)))
                        sgn = 1.0 if r_from > r_to else -1.0
                        mid = (round(cen[0] + sgn * tang[0] * slot_w / 2.0, 3),
                               round(cen[1] - sgn * tang[1] * slot_w / 2.0, 3))
                        return {"id": eid, "kind": "arc",
                                "x1": arc_pt(r_from, ang)[0],
                                "y1": arc_pt(r_from, ang)[1],
                                "xm": mid[0], "ym": mid[1],
                                "x2": arc_pt(r_to, ang)[0],
                                "y2": arc_pt(r_to, ang)[1]}

                    ops.append({
                        "id": f"arc_slot_{arc_i}",
                        "name": f"Base arc slot R{r_mid:g} width {slot_w:g} mm",
                        "op_type": "extrude_cut",
                        "sketch_plane": _face_plane(origin, [0, 0, 1], [1, 0, 0]),
                        "entities": [
                            arc_ent(f"arc_slot_{arc_i}_o", r_out, a0, a1),
                            cap_ent(f"arc_slot_{arc_i}_c1", a1, r_out, r_in),
                            arc_ent(f"arc_slot_{arc_i}_i", r_in, a1, a0),
                            cap_ent(f"arc_slot_{arc_i}_c0", a0, r_in, r_out)],
                        "constraints": [],
                        "params": {"depth": round(base_t + 2.0, 3),
                                   "direction": "+", "both": False}})
                    end_ys = [ccy + r_mid * math.sin(math.radians(a))
                              for a in (a0, a1)]
                    feats.append({
                        "id": f"arc_slot_{arc_i}", "feature_type": "arc_slot",
                        "source_view": "top",
                        "explicit_or_inferred": "explicit",
                        "params": {"width_mm": slot_w,
                                   "radius_mm": round(r_mid, 3),
                                   "end_y_from_front_mm": round(
                                       sum(end_ys) / len(end_ys), 3),
                                   "centre_y_from_front_mm": round(ccy, 3),
                                   "angle_deg": round(a1 - a0, 3)}})

    spec = ParametricModelSpec(
        part_type="multiview_feature_graph",
        part_name=(f"Gusset Angle Bracket ({W:g}x{D:g}x{H:g} mm, "
                   f"leg t={leg_t:g}, base t={base_t:g}, rib t={rib_t:g})"),
        units="mm", projection=projection,
        length=W, width=D, height=H,
        hole_pattern_type="none", hole_pattern_count=0,
        operations=ops,
        feature_graph={
            "source": "vector_pdf_gusset_bracket",
            "base_box": {"size": [W, D, base_t],
                         "origin": [0.0, 0.0, -H / 2.0]},
            "leg_thickness_mm": leg_t, "base_thickness_mm": base_t,
            "rib_thickness_mm": rib_t,
        },
    )
    missing_info.extend(dict.fromkeys(notes))
    return spec, feats



# ---------------------------------------------------------------------------
# Phase 14 round 2 worker E: bent sheet-metal L-bracket from paired leg
# face profiles + L-profile elevation, and cast motor-mount bracket
# (base + wall + gussets).  Generic geometry only: shared leg width,
# elevation extents matching leg lengths, sheet thickness from inner
# face lines in the elevation corroborated by a dimension label, holes/
# slots assigned per leg face, gussets only when elevation diagonal and
# symmetric face strip lines agree, fillet callouts consumed only when
# profile arc chains fit the called radius within +/-0.1 mm.  Anything
# undimensioned (bend radius with no arc evidence, counterbore depth,
# thread depth) blocks by name — never guessed.
# ---------------------------------------------------------------------------

def _decimate_polygon(poly: List[Tuple[float, float]],
                      min_spacing: float = 0.35) -> List[Tuple[float, float]]:
    """Drop near-duplicate/collinear points, keep arc shape (<0.03 sagitta)."""
    pts: List[Tuple[float, float]] = []
    for p in poly:
        if not pts or math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) >= min_spacing:
            pts.append((round(p[0], 3), round(p[1], 3)))
    if len(pts) > 1 and math.hypot(pts[0][0] - pts[-1][0],
                                   pts[0][1] - pts[-1][1]) < min_spacing:
        pts.pop()
    changed = True
    while changed and len(pts) > 4:
        changed = False
        out = []
        for i in range(len(pts)):
            x0, y0 = pts[i - 1]
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % len(pts)]
            cross = abs((x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1))
            seg = max(math.hypot(x1 - x0, y1 - y0), math.hypot(x2 - x1, y2 - y1))
            if cross <= 0.01 * seg and seg > 0:
                changed = True
                continue
            out.append(pts[i])
        pts = out
    return pts


def _outer_boundary_profile(view: Dict[str, Any],
                            mm_per_pt: float) -> Optional[Dict[str, Any]]:
    """Outer boundary from exact segment endpoints (no coordinate snapping).

    Fallback for outlines the snapped profile extractor cannot close
    (scalloped/wavy stamped edges whose arc tessellation collapses
    under snap clustering).  Same centre-line / circle-tessellation
    filtering; half-edge traversal of the largest component.
    """
    w_mm = view["w"] * mm_per_pt
    h_mm = view["h"] * mm_per_pt
    circles = _view_circles_mm(view, mm_per_pt)
    segs: List[Tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in _view_segs_mm(view, mm_per_pt):
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 0.05:
            continue
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        if any(c["diameter"] <= min(w_mm, h_mm) * 1.02
               and abs(math.hypot(mx - c["cx"], my - c["cy"]) - c["radius"]) <= 0.4
               and length <= 0.35 * c["diameter"] + 0.5 for c in circles):
            continue
        is_h = abs(y1 - y2) < 0.25
        is_v = abs(x1 - x2) < 0.25
        if is_v and abs(mx - w_mm / 2.0) <= 0.35 and length >= 0.85 * h_mm:
            continue
        if is_h and abs(my - h_mm / 2.0) <= 0.35 and length >= 0.85 * w_mm:
            continue
        if (is_h or is_v) and any(
                (abs(my - c["cy"]) <= 0.3
                 and min(x1, x2) - 0.3 <= c["cx"] <= max(x1, x2) + 0.3
                 or abs(mx - c["cx"]) <= 0.3
                 and min(y1, y2) - 0.3 <= c["cy"] <= max(y1, y2) + 0.3)
                and max(math.hypot(x1 - c["cx"], y1 - c["cy"]),
                        math.hypot(x2 - c["cx"], y2 - c["cy"])) > c["radius"] + 1.0
                for c in circles):
            continue
        segs.append((round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)))
    if len(segs) < 4:
        return None
    nodes: Dict[Tuple[float, float], int] = {}
    pts: List[Tuple[float, float]] = []

    def _node(p: Tuple[float, float]) -> int:
        if p not in nodes:
            nodes[p] = len(pts)
            pts.append(p)
        return nodes[p]

    edges = set()
    for x1, y1, x2, y2 in segs:
        u, v = _node((x1, y1)), _node((x2, y2))
        if u != v:
            edges.add((min(u, v), max(u, v)))
    while True:
        adj: Dict[int, List[int]] = {}
        for u, v in edges:
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)
        leaves = {n for n, nb in adj.items() if len(nb) <= 1}
        if not leaves:
            break
        new_edges = {(u, v) for u, v in edges
                     if u not in leaves and v not in leaves}
        if len(new_edges) == len(edges):
            break
        edges = new_edges
    if len(edges) < 4:
        return None
    adj = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
    comp_of: Dict[int, int] = {}
    comps: List[List[int]] = []
    for start in list(adj):
        if start in comp_of:
            continue
        stack, comp = [start], []
        comp_of[start] = len(comps)
        while stack:
            n = stack.pop()
            comp.append(n)
            for nb in adj[n]:
                if nb not in comp_of:
                    comp_of[nb] = len(comps)
                    stack.append(nb)
        comps.append(comp)

    def _bbox_area(comp: List[int]) -> float:
        xs = [pts[n][0] for n in comp]
        ys = [pts[n][1] for n in comp]
        return (max(xs) - min(xs)) * (max(ys) - min(ys))

    outer_comp = max(range(len(comps)), key=lambda i: _bbox_area(comps[i]))
    directed = [(u, v) for u, v in edges] + [(v, u) for u, v in edges]
    visited = set()
    faces = []
    for d0 in directed:
        if d0 in visited:
            continue
        walk = []
        cur = d0
        for _step in range(len(directed) + 2):
            if cur in visited:
                break
            visited.add(cur)
            walk.append(cur[0])
            u, v = cur
            nbrs = sorted(adj[v],
                          key=lambda nb: math.atan2(pts[nb][1] - pts[v][1],
                                                    pts[nb][0] - pts[v][0]))
            cur = (v, nbrs[nbrs.index(u) - 1])
            if cur == d0:
                break
        if len(walk) >= 3 and cur == d0:
            poly = [pts[n] for n in walk]
            faces.append((comp_of[walk[0]], poly, _poly_signed_area(poly)))
    neg = [(poly, area) for ci, poly, area in faces
           if ci == outer_comp and area < -1.0]
    if not neg:
        return None
    outer_poly, outer_area = min(neg, key=lambda t: t[1])
    polygon = _decimate_polygon(list(reversed(outer_poly)))
    if len(polygon) < 4:
        return None
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    origin = (min(xs), min(ys))
    length = max(xs) - min(xs)
    width = max(ys) - min(ys)
    area = abs(_poly_signed_area(polygon))
    if length < 5.0 or width < 5.0 or area < 25.0:
        return None
    if area / max(length * width, 1e-9) < 0.10:
        return None
    return {
        "polygon": [(round(x - origin[0], 3), round(y - origin[1], 3))
                    for x, y in polygon],
        "origin": origin,
        "length": round(length, 3),
        "width": round(width, 3),
        "area": round(area, 3),
        "loops": [],
        "segs": segs,
        "raw_segs": _view_segs_mm(view, mm_per_pt),
        "circles": circles,
        "gap_corners": [],
        "boundary_fallback": True,
    }


def _leg_face_profile(view: Dict[str, Any],
                      mm_per_pt: float) -> Optional[Dict[str, Any]]:
    profile = _extract_view_profile(view, mm_per_pt)
    if profile is None:
        return _outer_boundary_profile(view, mm_per_pt)
    # Extracted profile cropped by bend strip lines (extents shrink
    # well inside the view): the exact boundary is the leg face.
    if profile["length"] < view["w"] * mm_per_pt - 1.0 \
            or profile["width"] < view["h"] * mm_per_pt - 1.0:
        boundary = _outer_boundary_profile(view, mm_per_pt)
        if boundary is not None and boundary["area"] > profile["area"]:
            return boundary
    return profile


def _circle_fit_deviation(chain: List[Tuple[float, float]],
                          radius: float) -> Optional[float]:
    """Algebraic (Kasa) circle fit; max radial deviation if R matches."""
    n = len(chain)
    if n < 5:
        return None
    sx = sum(p[0] for p in chain)
    sy = sum(p[1] for p in chain)
    sxx = sum(p[0] ** 2 for p in chain)
    syy = sum(p[1] ** 2 for p in chain)
    sxy = sum(p[0] * p[1] for p in chain)
    sz = sum(p[0] ** 2 + p[1] ** 2 for p in chain)
    sxz = sum(p[0] * (p[0] ** 2 + p[1] ** 2) for p in chain)
    syz = sum(p[1] * (p[0] ** 2 + p[1] ** 2) for p in chain)
    # Solve [sxx sxy sx; sxy syy sy; sx sy n] [a b c]^T = [sxz syz sz]
    import copy as _copy
    mat = [[sxx, sxy, sx, sxz], [sxy, syy, sy, syz], [sx, sy, float(n), sz]]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(mat[r][col]))
        if abs(mat[piv][col]) < 1e-9:
            return None
        mat[col], mat[piv] = mat[piv], mat[col]
        div = mat[col][col]
        mat[col] = [v / div for v in mat[col]]
        for r in range(3):
            if r != col and mat[r][col] != 0:
                factor = mat[r][col]
                mat[r] = [v - factor * w for v, w in zip(mat[r], mat[col])]
    a, b, c = mat[0][3], mat[1][3], mat[2][3]
    cx, cy = a / 2.0, b / 2.0
    r_fit = math.sqrt(max(c + cx * cx + cy * cy, 0.0))
    if abs(r_fit - radius) > 0.1:
        return None
    return max(abs(math.hypot(x - cx, y - cy) - radius) for x, y in chain)


def _arc_windows_matching(poly: List[Tuple[float, float]],
                          radius: float, needed: int) -> int:
    """Count non-overlapping polygon arc windows fitting radius ±0.1 mm.

    Scalloped stamped edges tessellate into many short chords; a
    sliding window over the boundary points finds each scallop arc
    without assuming where straight edges break the chain.
    """
    pts = list(poly)
    n = len(pts)
    if n < 8 or radius <= 0:
        return 0
    doubled = pts + pts
    used = [False] * (2 * n)
    count = 0
    for start in range(n):
        if used[start]:
            continue
        matched_end = None
        # Every window size: chord density varies with the export's
        # tessellation, and the smallest fitting window is one arc
        # piece — a larger window can span into the next fillet and
        # hide it.  Chord/turning floors keep near-straight runs
        # from fitting a large radius by accident.
        for size in range(5, 30):
            if start + size > start + n:
                break
            window = doubled[start:start + size]
            chord = math.hypot(window[-1][0] - window[0][0],
                               window[-1][1] - window[0][1])
            if chord > 2.05 * radius or chord < 1.0 * radius:
                continue
            angs = [math.atan2(window[i + 1][1] - window[i][1],
                               window[i + 1][0] - window[i][0])
                    for i in range(len(window) - 1)]
            turn = sum(abs((b - a + math.pi) % (2.0 * math.pi) - math.pi)
                       for a, b in zip(angs, angs[1:]))
            if turn < math.radians(50.0):
                continue
            dev = _circle_fit_deviation(window, radius)
            if dev is not None and dev <= 0.1:
                matched_end = start + size
                break
        if matched_end is not None:
            count += 1
            for i in range(start, matched_end):
                used[i] = True
            if count >= needed:
                break
    return count


def _merged_hv_lines(segs):
    """Merge collinear H/V segment fragments into lines.

    Returns [(orientation, level, start, end)] with orientation "H"
    (level=y, start/end=x) or "V" (level=x, start/end=y).  Segmenters
    may tessellate long strokes; strip/inner-face evidence must not
    depend on stroke fragmentation.
    """
    raw = {"H": [], "V": []}
    for x1, y1, x2, y2 in segs:
        if abs(y1 - y2) < 0.25 and abs(x2 - x1) >= 0.3:
            raw["H"].append((0.5 * (y1 + y2), min(x1, x2), max(x1, x2)))
        elif abs(x1 - x2) < 0.25 and abs(y2 - y1) >= 0.3:
            raw["V"].append((0.5 * (x1 + x2), min(y1, y2), max(y1, y2)))
    out = []
    for orient, items_all in raw.items():
        # Cluster levels within 0.35 mm (tessellation jitter), then
        # merge intervals across small gaps (crossing marks split
        # long strokes into fragments).
        clusters = []
        for item in sorted(items_all):
            if clusters and item[0] - clusters[-1][-1][0] <= 0.35:
                clusters[-1].append(item)
            else:
                clusters.append([item])
        for items in clusters:
            levels = sorted(i[0] for i in items)
            level = round(levels[len(levels) // 2], 3)
            intervals = sorted((i[1], i[2]) for i in items)
            merged = []
            for a, b in intervals:
                if merged and a - merged[-1][1] <= 2.5:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            for a, b in merged:
                if b - a >= 1.0:
                    out.append((orient, level, round(a, 3), round(b, 3)))
    return out


def _elevation_inner_lines(view: Dict[str, Any], mm_per_pt: float):
    """Inner-face lines of an L elevation: (vertical, horizontal) lists
    of (distance_from_nearest_edge, span, tangent_offset, side)."""
    w_mm = view["w"] * mm_per_pt
    h_mm = view["h"] * mm_per_pt
    vert = []
    horiz = []
    segs = list(_view_segs_mm(view, mm_per_pt))
    # The L-profile boundary polygon carries the inner-face edges
    # even when segmenter stroke fragmentation drops their middles.
    boundary = _outer_boundary_profile(view, mm_per_pt)
    if boundary is not None:
        ox, oy = boundary["origin"]
        poly = boundary["polygon"]
        for i in range(len(poly)):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % len(poly)]
            segs.append((x1 + ox, y1 + oy, x2 + ox, y2 + oy))
    for orient, level, start, end in _merged_hv_lines(segs):
        if orient == "V" and end - start >= 0.35 * h_mm:
            dist, side = (level, "left") if level <= w_mm / 2.0 \
                else (w_mm - level, "right")
            if 0.5 < dist < 0.4 * min(w_mm, h_mm):
                vert.append((round(dist, 3), round(end - start, 3),
                             start, end, side))
        if orient == "H" and end - start >= 0.35 * w_mm:
            dist, side = (level, "bottom") if level <= h_mm / 2.0 \
                else (h_mm - level, "top")
            if 0.5 < dist < 0.4 * min(w_mm, h_mm):
                horiz.append((round(dist, 3), round(end - start, 3),
                              start, end, side))
    return vert, horiz, w_mm, h_mm


def _try_build_bent_sheet_bracket(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Two-leg bent sheet bracket: paired leg faces + L elevation.

    Roles are assigned by extents (labels are heuristic): two leg face
    profiles share the bracket width; the third view is the L-profile
    elevation whose extents are the two leg lengths and whose inner
    face lines give one sheet thickness, corroborated by a dimension
    label.  Holes/slots are assigned from each leg face; side gussets
    only when the elevation diagonal and symmetric strip lines in both
    leg faces agree.  Plain rectangular leg faces with at most one
    hole each are left to the generic L-bracket builder.
    """
    labels = _label_values(parsed)
    leaders = parsed.get("leader_callouts") or []
    bound_dias = tuple(
        float(b["value_mm"]) for b in (parsed.get("_bound_callouts") or [])
        if isinstance(b.get("value_mm"), (int, float)))
    evidence_texts = tuple(
        str(r.get("text") if isinstance(r, dict) else r)
        for r in (parsed.get("remaining_callouts") or []))
    view_items = [(vt, v) for vt, v in views_by_type.items()
                  if v is not None and vt in ("top", "front", "side", "section")]
    if len(view_items) < 3:
        return None
    profiles = {}
    for vt, v in view_items:
        p = _leg_face_profile(v, mm_per_pt)
        if p is not None:
            profiles[vt] = p

    # Candidate assignments: elevation + two leg faces.
    candidates = []
    for e_vt, e_view in view_items:
        e_w = e_view["w"] * mm_per_pt
        e_h = e_view["h"] * mm_per_pt
        face_items = [(vt, v) for vt, v in view_items
                      if vt != e_vt and vt in profiles]
        for i in range(len(face_items)):
            for j in range(len(face_items)):
                if i == j:
                    continue
                a_vt, _a_view = face_items[i]
                b_vt, _b_view = face_items[j]
                pa, pb = profiles[a_vt], profiles[b_vt]
                for a_axis in (0, 1):
                    for b_axis in (0, 1):
                        wa = (pa["length"], pa["width"])[a_axis]
                        wb = (pb["length"], pb["width"])[b_axis]
                        if abs(wa - wb) > max(1.5, 0.03 * max(wa, wb)):
                            continue
                        leg_a = (pa["length"], pa["width"])[1 - a_axis]
                        leg_b = (pb["length"], pb["width"])[1 - b_axis]
                        # Elevation x = horizontal leg, y = vertical leg.
                        if abs(e_w - leg_a) <= max(2.0, 0.04 * leg_a) \
                                and abs(e_h - leg_b) <= max(2.0, 0.04 * leg_b):
                            horiz = (a_vt, pa, a_axis, leg_a)
                            vert = (b_vt, pb, b_axis, leg_b)
                        elif abs(e_w - leg_b) <= max(2.0, 0.04 * leg_b) \
                                and abs(e_h - leg_a) <= max(2.0, 0.04 * leg_a):
                            horiz = (b_vt, pb, b_axis, leg_b)
                            vert = (a_vt, pa, a_axis, leg_a)
                        else:
                            continue
                        width = round(0.5 * (wa + wb), 3)
                        # Preference: top-labelled horizontal leg,
                        # elevation-flagged profile view, exact extents,
                        # and an L-silhouette elevation (boundary area
                        # well under its bbox, unlike a leg face).
                        e_prof = profiles.get(e_vt)
                        e_ratio = (e_prof["area"]
                                   / max(e_prof["length"] * e_prof["width"], 1e-9)
                                   if e_prof else 0.5)
                        score = (0 if horiz[0] == "top" else 2) \
                            + (0 if e_view.get("is_elevation") else 1) \
                            + abs(wa - wb) / max(width, 1.0) \
                            + 2.0 * e_ratio
                        candidates.append((score, e_vt, e_view, horiz, vert,
                                           width))
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0])
    _score, e_vt, e_view, horiz, vert, width = candidates[0]
    h_vt, h_prof, h_waxis, leg_h = horiz
    v_vt, v_prof, v_waxis, leg_v = vert
    h_view = views_by_type[h_vt]
    v_view = views_by_type[v_vt]
    leg_h = round(leg_h, 3)
    leg_v = round(leg_v, 3)
    width = _snap_to_label(width, labels, tol=max(0.35, width * 0.01))
    leg_h = _snap_to_label(leg_h, labels, tol=max(0.35, leg_h * 0.01))
    leg_v = _snap_to_label(leg_v, labels, tol=max(0.35, leg_v * 0.01))

    # Sheet thickness from elevation inner-face lines + label.
    vert_lines, horiz_lines, e_w, e_h = _elevation_inner_lines(e_view, mm_per_pt)
    # Bend corner: vertical inner line and horizontal inner line on
    # adjacent sides (left+bottom or right+bottom etc.).  Thickness
    # candidates must agree (one sheet) and match a dimension label.
    thickness = None
    bend_side_x = "left"
    inner_v_line = None
    inner_h_line = None
    for vl in vert_lines:
        for hl in horiz_lines:
            if abs(vl[0] - hl[0]) > 0.4:
                continue
            t_cand = round(0.5 * (vl[0] + hl[0]), 3)
            snapped = _snap_to_label(t_cand, labels, tol=0.35)
            if abs(snapped - t_cand) > 0.35 or snapped >= 0.3 * min(leg_h, leg_v):
                continue
            thickness = snapped
            bend_side_x = vl[4]
            inner_v_line, inner_h_line = vl, hl
            break
        if thickness is not None:
            break
    if thickness is None:
        return None
    t = thickness
    # Sheet-metal guard: a machined angle block (thick legs) is the
    # generic L-bracket builder's class, and a counterbored-slot
    # callout needs its nested-slot modeling.
    if t > 0.12 * min(leg_h, leg_v) or t < 0.8:
        return None
    if any("COUNTERBORE" in txt.upper() and "SLOT" in txt.upper()
           for txt in evidence_texts):
        return None

    # Bend inside radius from arc tangent offsets in the elevation:
    # inner lines start one radius past the bend corner; outer lines
    # start one (radius + t) past it.  No arc evidence -> precise
    # question, sharp corner modeled.
    bend_r = 0.0
    tangent_cands = []
    if inner_v_line is not None:
        tangent_cands.append(inner_v_line[2] - t)
    if inner_h_line is not None:
        # Horizontal inner line x-range starts past the bend corner.
        start = inner_h_line[2] if bend_side_x == "left" \
            else e_w - inner_h_line[3]
        tangent_cands.append(start - t)
    tangent_cands = [c for c in tangent_cands if 0.2 < c < 0.4 * min(leg_h, leg_v)]
    if tangent_cands and max(tangent_cands) - min(tangent_cands) <= 1.0:
        bend_r = round(sorted(tangent_cands)[len(tangent_cands) // 2], 3)
    if bend_r == 0.0:
        # Outer bend arc in the elevation boundary: arc points near
        # the bend corner lie on a circle of radius (bend_r + t)
        # centred one radius from each outer face.  Solve the centre
        # offset c from |p - (c, c)| = c per point; median is robust
        # to gusset/diagonal points in the corner box.
        boundary = _outer_boundary_profile(e_view, mm_per_pt)
        if boundary is not None:
            ox, oy = boundary["origin"]
            box = t + 0.3 * min(leg_h, leg_v)
            centres = []
            for px, py in boundary["polygon"]:
                x, y = px + ox, py + oy
                if bend_side_x == "right":
                    x = e_w - x
                if 0.2 < x < box and 0.2 < y < box and x + y > t:
                    # (x-c)^2 + (y-c)^2 = c^2  ->  c = (x+y) + sqrt(2xy)
                    centres.append((x + y) + math.sqrt(2.0 * x * y))
            centres = [c for c in centres if t + 0.2 < c < t + 0.4 * min(leg_h, leg_v)]
            if len(centres) >= 3:
                # RANSAC: the bend arc points agree on one centre;
                # gusset diagonal / inner-arc points do not.
                corner_pts = []
                for px, py in boundary["polygon"]:
                    x, y = px + ox, py + oy
                    if bend_side_x == "right":
                        x = e_w - x
                    if 0.2 < x < box and 0.2 < y < box:
                        corner_pts.append((x, y))
                best_c, best_inliers = None, 0
                for c in centres:
                    inliers = sum(
                        1 for x, y in corner_pts
                        if abs(math.hypot(x - c, y - c) - c) <= 0.15)
                    if inliers > best_inliers:
                        best_c, best_inliers = c, inliers
                if best_c is not None and best_inliers >= 4:
                    bend_r = round(best_c - t, 3)

    notes: List[str] = []
    fillet_leaders = [lc for lc in leaders if lc["kind"] == "fillet_radius"]
    if bend_r <= 0.2:
        notes.append(
            "Bent bracket bend inside radius is not dimensioned and no "
            "bend arc is drawn in the elevation — confirm bend radius "
            "before VERIFIED.")

    # Per-leg face analysis: bend end, holes, slots, gusset strips.
    def analyse_leg(vt, view, prof, w_axis, leg_len):
        notes_leg: List[str] = []
        holes = _assign_profile_circles(
            prof, leaders, vt, notes_leg, note_counterbore=False,
            evidence_texts=evidence_texts, snap_values=bound_dias,
            thin_segs=_thin_segs_in_view(view, parsed, mm_per_pt),
            pcd_values=_bound_pcd_values(parsed))
        slots = []
        for sl in _detect_slots_with_thin(view, parsed, mm_per_pt):
            cx = sl["cx"] - prof["origin"][0]
            cy = sl["cy"] - prof["origin"][1]
            cand = {**sl, "cx": round(cx, 3), "cy": round(cy, 3)}
            if _valid_interior_slot(cand, prof):
                slots.append(cand)
        # Coordinates in (width, leg) frame.
        def to_wl(cx, cy):
            return (cx, cy) if w_axis == 0 else (cy, cx)
        # Bend end: full-width strip line at t..t+bend_r from an end,
        # or far-end outline narrowing (rounded/chamfered tip).
        strip_at = {0: False, 1: False}
        gusset_strips = []  # (dist_from_width_edge, leg_start, leg_end)
        rel_segs = [(x1 - prof["origin"][0], y1 - prof["origin"][1],
                     x2 - prof["origin"][0], y2 - prof["origin"][1])
                    for x1, y1, x2, y2 in prof["segs"]]
        for orient, level, start, end in _merged_hv_lines(rel_segs):
            # Map merged line to (width, leg) frame.
            if w_axis == 0:
                w_level, l_level = (level, None) if orient == "V" else (None, level)
                w_span = (start, end) if orient == "H" else None
                l_span = (start, end) if orient == "V" else None
            else:
                w_level, l_level = (level, None) if orient == "H" else (None, level)
                w_span = (start, end) if orient == "V" else None
                l_span = (start, end) if orient == "H" else None
            if l_level is not None and w_span is not None \
                    and w_span[1] - w_span[0] >= 0.7 * width:
                for end_i in (0, 1):
                    dist = l_level if end_i == 0 else leg_len - l_level
                    if t - 0.35 <= dist <= t + bend_r + 0.75:
                        strip_at[end_i] = True
            if w_level is not None and l_span is not None \
                    and l_span[1] - l_span[0] >= 4.0:
                dist_edge = min(w_level, width - w_level)
                if 0.5 < dist_edge < 0.25 * width:
                    gusset_strips.append((round(dist_edge, 3),
                                          round(l_span[0], 3),
                                          round(l_span[1], 3)))
        # Outline width near each leg end.
        def outline_span(at_far):
            lo = leg_len - 1.0 if at_far else 0.0
            hi = leg_len if at_far else 1.0
            ws = [to_wl(x, y)[0] for x, y in prof["polygon"]
                  if lo - 0.1 <= to_wl(x, y)[1] <= hi + 0.1]
            return (max(ws) - min(ws)) if len(ws) >= 2 else width
        score = {0: 0.0, 1: 0.0}
        for end in (0, 1):
            if strip_at[end]:
                score[end] += 2.0
            if outline_span(at_far=(end == 0)) < width - 1.0:
                score[end] += 1.0  # narrowed tip at opposite end
        bend_at_far = score[1] > score[0]
        if score[0] == score[1]:
            # Fallback: holes/slots concentrated away from bend end.
            bend_at_far = False
        return {
            "vt": vt, "view": view, "prof": prof, "w_axis": w_axis,
            "leg_len": leg_len, "holes": holes, "slots": slots,
            "notes": notes_leg, "bend_at_far": bend_at_far,
            "gusset_strips": gusset_strips, "to_wl": to_wl,
        }

    leg_h_info = analyse_leg(h_vt, h_view, h_prof, h_waxis, leg_h)
    leg_v_info = analyse_leg(v_vt, v_view, v_prof, v_waxis, leg_v)
    notes.extend(leg_h_info["notes"])
    notes.extend(leg_v_info["notes"])

    # Plain rectangular faces, <=1 hole each, no slots/gussets: the
    # generic L-bracket builder owns that class (tip rounding etc.).
    def plain(info):
        prof = info["prof"]
        return prof["area"] >= 0.98 * prof["length"] * prof["width"] \
            and len(info["holes"]) <= 1 and not info["slots"]
    if plain(leg_h_info) and plain(leg_v_info):
        return None

    # Gussets: elevation diagonal + symmetric strips in both faces.
    diagonal = None
    for x1, y1, x2, y2 in _view_segs_mm(e_view, mm_per_pt):
        if abs(x2 - x1) < 5.0 or abs(y2 - y1) < 5.0:
            continue
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 0.25 * min(e_w, e_h):
            continue
        # Endpoints near the two inner faces.
        def near_inner(px, py):
            dx = px - t if bend_side_x == "left" else (e_w - t) - px
            return abs(dx) <= t + 2.0, abs(py - t) <= t + 2.0
        a_v, a_h = near_inner(x1, y1)
        b_v, b_h = near_inner(x2, y2)
        if (a_v and b_h) or (a_h and b_v):
            diagonal = (x1, y1, x2, y2)
            break
    gusset = None
    strip_ds = []
    for info in (leg_h_info, leg_v_info):
        ds = sorted({d for d, _s, _e in info["gusset_strips"]})
        # Symmetric pair: strip lines at the same distance from both
        # width edges (recorded as distance-from-nearest-edge).
        sym = [d for d in ds
               if sum(1 for dd, _s, _e in info["gusset_strips"]
                      if abs(dd - d) <= 0.3) >= 2]
        strip_ds.append(sym)
    if diagonal is not None and strip_ds[0] and strip_ds[1]:
        g_cands = [d for d in strip_ds[0]
                   if any(abs(d - other) <= 0.6 for other in strip_ds[1])]
        if g_cands:
            g = round(g_cands[0], 3)
            extents = []
            for info in (leg_h_info, leg_v_info):
                ends = []
                for d, s0, s1 in info["gusset_strips"]:
                    if abs(d - g) > 0.6:
                        continue
                    # Extent from bend end along the leg.
                    ends.append(info["leg_len"] - s0 if info["bend_at_far"]
                                else s1)
                extents.append(max(ends) if ends else 0.0)
            if extents[0] > t + 3.0 and extents[1] > t + 3.0:
                gusset = {"thickness": g, "extent_h": round(extents[0], 3),
                          "extent_v": round(extents[1], 3)}
    if diagonal is not None and gusset is None:
        notes.append(
            "Elevation diagonal indicates side gusset ribs, but gusset "
            "thickness/extents are not determined by symmetric strip "
            "lines in the leg faces — confirm gusset geometry before "
            "VERIFIED.")
    if gusset is not None and not _dim_matches(gusset["thickness"], labels) \
            and not _dim_matches(width - 2.0 * gusset["thickness"], labels):
        notes.append(
            f"Gusset rib thickness {gusset['thickness']:g} mm from "
            "calibrated drawn strip lines is not dimensioned — confirm "
            "before VERIFIED.")

    # Fillet/scallop callouts: arc windows in leg face outlines.
    fillet_features = []
    for lc in fillet_leaders:
        r_call = float(lc["value_mm"])
        qty = int(lc.get("quantity", 1) or 1)
        found = 0
        for info in (leg_h_info, leg_v_info):
            found += _arc_windows_matching(info["prof"]["polygon"],
                                           r_call, qty)
            if found >= qty:
                break
        if found >= qty:
            fillet_features.append({
                "id": f"arc_fillet_r{r_call:g}", "feature_type": "fillet",
                "source_view": lc.get("view_type") or h_vt,
                "explicit_or_inferred": "explicit",
                "params": {"radius_mm": round(r_call, 3),
                           "arc_chain_count": found}})
        elif abs(r_call - bend_r) <= 0.1 and bend_r > 0.2:
            fillet_features.append({
                "id": "bend_fillet", "feature_type": "fillet",
                "source_view": e_vt, "explicit_or_inferred": "explicit",
                "params": {"radius_mm": round(r_call, 3)}})
        else:
            notes.append(
                f"Fillet radius callout '{lc.get('raw_text')}' "
                f"(R{r_call:g} mm x{qty}) not modeled as exact fillets — "
                f"only {found} profile arc chain(s) fit within ±0.1 mm; "
                "confirm corner treatment.")

    # Counterbore depth for concentric circles: not determined here.
    for info in (leg_h_info, leg_v_info):
        for h in info["holes"]:
            _blocking_dias = _blocking_concentric_dias(h)
            if _blocking_dias and not h.get("thread_depiction"):
                notes.append(
                    f"Concentric circle(s) Ø{', Ø'.join(f'{d:g}' for d in _blocking_dias)} mm "
                    f"around hole Ø{h['dias'][0]:g} mm in {info['vt']} leg "
                    "face indicate a counterbore/step whose depth is not "
                    "determined — confirm before VERIFIED.")

    # Unexplained interior edges per leg face (bend strip + gusset
    # strips explained).
    for info in (leg_h_info, leg_v_info):
        prof = info["prof"]
        leg_len = info["leg_len"]
        bend_span = t + bend_r + 1.0
        if info["bend_at_far"]:
            along_rect = (leg_len - bend_span, leg_len)
        else:
            along_rect = (0.0, bend_span)
        explain = []
        if info["w_axis"] == 0:
            explain.append((0.0, along_rect[0], width, along_rect[1]))
        else:
            explain.append((along_rect[0], 0.0, along_rect[1], width))
        if gusset is not None:
            g = gusset["thickness"] + 0.6
            extent = gusset["extent_h"] if info is leg_h_info \
                else gusset["extent_v"]
            if info["bend_at_far"]:
                g_along = (leg_len - extent - 0.6, leg_len)
            else:
                g_along = (0.0, extent + 0.6)
            for w_rect in ((0.0, g), (width - g, width)):
                if info["w_axis"] == 0:
                    explain.append((w_rect[0], g_along[0],
                                    w_rect[1], g_along[1]))
                else:
                    explain.append((g_along[0], w_rect[0],
                                    g_along[1], w_rect[1]))
        unexplained_n, unexplained_len = _unexplained_interior_segs(
            prof, info["holes"], info["slots"], [], explain_rects=explain)
        if unexplained_n >= 2 or unexplained_len > width:
            notes.append(
                f"{unexplained_n} interior edge segment(s) "
                f"({unexplained_len:g} mm) in {info['vt']} leg view not "
                "assigned to modeled holes/slots/bend/gusset lines — "
                "confirm unmodeled feature geometry.")

    # ---- solid -------------------------------------------------------
    # Frame: X width centred, Y depth (bend outer face -leg_h/2),
    # Z from horizontal-leg bottom -t/2; vertical leg rises leg_v.
    def leg_coords(info, cx, cy):
        """Face coords -> (width_coord 0..W, leg_coord from bend end)."""
        w_c, l_c = info["to_wl"](cx, cy)
        if info["bend_at_far"]:
            l_c = info["leg_len"] - l_c
        return round(w_c, 3), round(l_c, 3)

    def face_polygon_wl(info):
        pts = []
        for x, y in info["prof"]["polygon"]:
            w_c, l_c = leg_coords(info, x, y)
            pts.append((w_c - width / 2.0, l_c))
        return pts

    ops: List[Dict[str, Any]] = []
    feats: List[Dict[str, Any]] = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": e_vt, "explicit_or_inferred": "explicit",
        "params": {"length_mm": width, "width_mm": leg_h,
                   "height_mm": leg_v, "thickness_mm": t,
                   **({"bend_radius_mm": bend_r} if bend_r > 0.2 else {}),
                   **({"gusset_thickness_mm": gusset["thickness"]}
                      if gusset else {})}}]
    feats.extend(fillet_features)
    if bend_r > 0.2 and not any(f["id"] == "bend_fillet"
                                for f in fillet_features):
        feats.append({"id": "bend_fillet", "feature_type": "fillet",
                      "source_view": e_vt,
                      "explicit_or_inferred": "explicit",
                      "params": {"radius_mm": bend_r}})
    # Vertical leg plate (boss in X-Z plane at back strip).
    v_poly = [(round(x, 3), round(l_c - t / 2.0, 3))
              for x, l_c in face_polygon_wl(leg_v_info)]
    v_origin = [0.0, -leg_h / 2.0, 0.0]
    v_pts = [_sketch_xy([x, -leg_h / 2.0, z], v_origin, [0, 1, 0], [1, 0, 0])
             for x, z in v_poly]
    ops.append({
        "id": "vertical_leg",
        "name": f"Vertical leg {width:g}x{leg_v:g}x{t:g} mm",
        "op_type": "extrude_boss",
        "sketch_plane": _face_plane(v_origin, [0, 1, 0], [1, 0, 0]),
        "entities": _poly_line_entities("vertical_leg", v_pts),
        "constraints": [],
        "params": {"depth": t, "direction": "+", "both": False}})
    feats.append({"id": "vertical_leg", "feature_type": "leg",
                  "source_view": v_vt, "explicit_or_inferred": "explicit",
                  "params": {"length_mm": width, "height_mm": leg_v,
                             "thickness_mm": t}})
    feats.append({"id": "horizontal_leg", "feature_type": "leg",
                  "source_view": h_vt, "explicit_or_inferred": "explicit",
                  "params": {"length_mm": width, "width_mm": leg_h,
                             "thickness_mm": t}})
    # Bend annulus sector across the width.
    if bend_r > 0.2:
        yc = -leg_h / 2.0 + t + bend_r
        zc = -t / 2.0 + t + bend_r
        sector = []
        for k in range(9):
            ang = math.radians(180.0 + 90.0 * k / 8.0)
            sector.append((yc + bend_r * math.cos(ang),
                           zc + bend_r * math.sin(ang)))
        for k in range(8, -1, -1):
            ang = math.radians(180.0 + 90.0 * k / 8.0)
            sector.append((yc + (bend_r + t) * math.cos(ang),
                           zc + (bend_r + t) * math.sin(ang)))
        b_origin = [-width / 2.0, 0.0, 0.0]
        b_pts = [_sketch_xy([-width / 2.0, y, z], b_origin,
                            [1, 0, 0], [0, 1, 0]) for y, z in sector]
        ops.append({
            "id": "bend_sector",
            "name": f"Bend R{bend_r:g} mm (t={t:g})",
            "op_type": "extrude_boss",
            "sketch_plane": _face_plane(b_origin, [1, 0, 0], [0, 1, 0]),
            "entities": _poly_line_entities("bend_sector", b_pts),
            "constraints": [],
            "params": {"depth": width, "direction": "+", "both": False}})
    # Gusset ribs at both width edges.
    if gusset is not None:
        g = gusset["thickness"]
        tri = [(-leg_h / 2.0 + t, -t / 2.0 + t),
               (-leg_h / 2.0 + gusset["extent_h"], -t / 2.0 + t),
               (-leg_h / 2.0 + t, -t / 2.0 + gusset["extent_v"])]
        for side_name, x_face in (("left", -width / 2.0),
                                  ("right", width / 2.0 - g)):
            origin = [x_face, 0.0, 0.0]
            pts = [_sketch_xy([x_face, y, z], origin, [1, 0, 0], [0, 1, 0])
                   for y, z in tri]
            ops.append({
                "id": f"gusset_{side_name}",
                "name": f"Side gusset rib ({side_name}, t={g:g} mm)",
                "op_type": "extrude_boss",
                "sketch_plane": _face_plane(origin, [1, 0, 0], [0, 1, 0]),
                "entities": _poly_line_entities(f"gusset_{side_name}", pts),
                "constraints": [],
                "params": {"depth": g, "direction": "+", "both": False}})
            feats.append({"id": f"gusset_{side_name}",
                          "feature_type": "rib", "source_view": e_vt,
                          "explicit_or_inferred": "explicit",
                          "params": {"thickness_mm": g,
                                     "extent_h_mm": gusset["extent_h"],
                                     "extent_v_mm": gusset["extent_v"]}})
    # Holes and slots per leg.
    for info, is_horiz in ((leg_h_info, True), (leg_v_info, False)):
        for hi, h in enumerate(info["holes"]):
            w_c, l_c = leg_coords(info, h["cx"], h["cy"])
            hid = f"{info['vt']}_hole_{hi + 1}"
            if is_horiz:
                centre = [w_c - width / 2.0, -leg_h / 2.0 + l_c, -t / 2.0]
                normal, x_dir = [0, 0, 1], [1, 0, 0]
                pos = centre
                orient = [0.0, 0.0, 1.0]
            else:
                centre = [w_c - width / 2.0, -leg_h / 2.0, -t / 2.0 + l_c]
                normal, x_dir = [0, 1, 0], [1, 0, 0]
                pos = centre
                orient = [0.0, 1.0, 0.0]
            ops.append(_circle_cut_op(
                hid, f"Leg hole Ø{h['diameter']:g} mm ({info['vt']})",
                centre, normal, x_dir, h["diameter"], t + 2.0))
            feats.append({
                "id": hid, "feature_type": "through_hole",
                "position_mm": [round(v, 3) for v in pos],
                "orientation": orient, "source_view": info["vt"],
                "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": h["diameter"], "depth_mm": t,
                           "x_from_left_mm": round(w_c, 3),
                           "y_from_bend_mm": round(l_c, 3),
                           "x_from_centre_mm": round(abs(w_c - width / 2.0), 3),
                           "y_from_centre_mm": round(abs(l_c - info["leg_len"] / 2.0), 3)}})
        for si, sl in enumerate(info["slots"]):
            w_c, l_c = leg_coords(info, sl["cx"], sl["cy"])
            sid = f"{info['vt']}_slot_{si + 1}"
            # Slot length direction in (width, leg) frame.
            along_leg = (sl["angle_deg"] == 90.0) == (info["w_axis"] == 0)
            angle = 90.0 if along_leg else 0.0
            if is_horiz:
                origin = [w_c - width / 2.0, -leg_h / 2.0 + l_c, t / 2.0 + 1.0]
                plane = _face_plane(origin, [0, 0, 1], [1, 0, 0])
                direction = "-"
                pos = [origin[0], origin[1], 0.0]
                orient = [0.0, 0.0, 1.0]
            else:
                origin = [w_c - width / 2.0, -leg_h / 2.0 - 1.0,
                          -t / 2.0 + l_c]
                plane = _face_plane(origin, [0, 1, 0], [1, 0, 0])
                direction = "+"
                pos = [origin[0], -leg_h / 2.0, origin[2]]
                orient = [0.0, 1.0, 0.0]
                # Sketch y = -Z for normal +Y / x_dir +X.
                angle = -angle
            ops.append({
                "id": sid,
                "name": f"Leg slot {sl['width']:g}x{sl['length']:g} mm ({info['vt']})",
                "op_type": "extrude_cut", "sketch_plane": plane,
                "entities": [{"id": f"{sid}_e", "kind": "slot", "cx": 0.0,
                              "cy": 0.0, "length": sl["length"],
                              "width": sl["width"], "angle_deg": angle}],
                "constraints": [],
                "params": {"depth": round(t + 2.0, 3),
                           "direction": direction, "both": False}})
            feats.append({
                "id": sid, "feature_type": "slot",
                "position_mm": [round(v, 3) for v in pos],
                "orientation": orient, "source_view": info["vt"],
                "explicit_or_inferred": "explicit",
                "params": {"length_mm": sl["length"],
                           "width_mm": sl["width"], "depth_mm": t,
                           "centre_distance_mm": round(sl["length"] - sl["width"], 3),
                           "x_from_left_mm": round(w_c, 3),
                           "y_from_bend_mm": round(l_c, 3),
                           "spacing_from_bend_mm": round(l_c, 3)}})
        # Slot spacing across width (common bound dimension).
        if len(info["slots"]) >= 2:
            ws = sorted(leg_coords(info, sl["cx"], sl["cy"])[0]
                        for sl in info["slots"])
            feats.append({
                "id": f"{info['vt']}_slot_spacing",
                "feature_type": "slot_spacing", "source_view": info["vt"],
                "explicit_or_inferred": "explicit",
                "params": {"spacing_mm": round(ws[-1] - ws[0], 3)}})
    h_poly = [(round(x, 3), round(-leg_h / 2.0 + l_c, 3))
              for x, l_c in face_polygon_wl(leg_h_info)]
    # Re-axis local (width, leg_h, leg_v) to the labeled views: when
    # the labeled front view is the L elevation, leg_h must lie on X
    # (front projection = L silhouette), not width.  Signs keep the
    # bend corner on the side the elevation draws it.
    _perm = _choose_axis_perm(
        [(h_vt, (0, 1) if h_waxis == 0 else (1, 0)),
         (v_vt, (0, 2) if v_waxis == 0 else (2, 0)),
         (e_vt, (1, 2))],
        prefer_up_axis=2)
    _signs = _axis_signs(_perm, {
        1: 1 if bend_side_x == "left" else -1,
        2: 1 if inner_h_line is None or inner_h_line[4] == "bottom"
        else -1})
    _plane, _uv, _trans = _profile_plane_frame(
        _perm, _signs, (0, 1), (0.0, 0.0, 0.0), t)
    _reorient_ops_feats(ops, feats, _perm, _signs, _trans)
    _extents = (width, leg_h, leg_v)
    _env = _envelope_drawing_axes(_perm, _extents)
    for _f in feats:
        if _f.get("feature_type") == "outer_envelope":
            _f["params"].update({"length_mm": _env[0],
                                 "width_mm": _env[1],
                                 "height_mm": _env[2]})
    _poly_uv = [[round(_signs[_uv[0]] * p[_uv[0]], 3),
                 round(_signs[_uv[1]] * p[_uv[1]], 3)] for p in h_poly]
    spec = ParametricModelSpec(
        part_type="custom_profile",
        part_name=(f"Bent Sheet Bracket ({width:g}x{leg_h:g}x{leg_v:g} mm, "
                   f"t={t:g})"),
        units="mm", projection=projection,
        length=_extents[_uv[0]], width=_extents[_uv[1]], height=t,
        profile_polygon=_poly_uv,
        hole_pattern_type="none", hole_pattern_count=0,
        operations=ops,
        feature_graph={"source": "vector_pdf_bent_sheet_bracket",
                       "profile_plane": _plane, "profile_view": h_vt,
                       "thickness_mm": t,
                       "envelope_mm": _env,
                       **({"bend_radius_mm": bend_r} if bend_r > 0.2 else {}),
                       **({"gusset_thickness_mm": gusset["thickness"]}
                          if gusset else {})},
    )
    missing_info.extend(dict.fromkeys(notes))
    return spec, feats



def _try_build_cast_motor_bracket(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Cast L bracket: base plate + vertical wall with large bore +
    side gusset ribs (motor mounting bracket class).

    Roles by extents: wall face (large bore circle, W x H), plan
    (W x D footprint), side elevation (D x H L/gusset silhouette).
    Wall/base thicknesses from elevation profile edges corroborated
    by dimension labels; gusset thickness from strip lines outside
    the wall width in the wall face; counterbore modeled only with
    depth evidence in the elevation, else one precise question.
    Threaded holes with no assigned circles block by name.
    """
    labels = _label_values(parsed)
    leaders = parsed.get("leader_callouts") or []

    def snap_label(value, tol):
        # Prefer the printed (round) dimension over a bracketed
        # inch-conversion value that happens to lie marginally closer.
        cands = [v for v in labels if abs(v - value) <= tol]
        if not cands:
            return round(value, 3)
        def penalty(v):
            decimals = len(f"{v:.3f}".rstrip("0").split(".")[1]) \
                if "." in f"{v:.3f}".rstrip("0") else 0
            return abs(v - value) + 0.04 * decimals
        return round(min(cands, key=penalty), 3)

    view_items = [(vt, v) for vt, v in views_by_type.items()
                  if v is not None and vt in ("top", "front", "side", "section")]
    if len(view_items) < 3:
        return None
    profiles = {}
    for vt, v in view_items:
        p = _extract_view_profile(v, mm_per_pt)
        if p is not None:
            profiles[vt] = p
    # Wall face: large bore circle.
    wall = None
    for vt, v in view_items:
        if vt not in profiles:
            continue
        prof = profiles[vt]
        circles = [c for c in _view_circles_mm(v, mm_per_pt)
                   if c["diameter"] >= 0.3 * min(prof["length"], prof["width"])]
        if not circles:
            continue
        bore = max(circles, key=lambda c: c["diameter"])
        wall = (vt, v, prof, bore)
        break
    if wall is None:
        return None
    w_vt, w_view, w_prof, bore_c = wall
    # Wall face axes: width = longer extent matching plan width.
    plan = None
    elev = None
    for vt, v in view_items:
        if vt == w_vt or vt not in profiles:
            continue
        prof = profiles[vt]
        for w_axis in (0, 1):
            width = (w_prof["length"], w_prof["width"])[w_axis]
            height = (w_prof["length"], w_prof["width"])[1 - w_axis]
            for p_axis in (0, 1):
                p_width = (prof["length"], prof["width"])[p_axis]
                depth = (prof["length"], prof["width"])[1 - p_axis]
                if abs(p_width - width) > max(2.0, 0.03 * width):
                    continue
                # Elevation is the remaining view: D x H.
                for e_vt, e_view in view_items:
                    if e_vt in (w_vt, vt):
                        continue
                    e_w = e_view["w"] * mm_per_pt
                    e_h = e_view["h"] * mm_per_pt
                    if abs(e_w - depth) <= max(2.5, 0.04 * depth) \
                            and abs(e_h - height) <= max(2.5, 0.04 * height):
                        plan = (vt, v, prof, p_axis, depth)
                        elev = (e_vt, e_view)
                        wall_axis = w_axis
                        break
                if plan:
                    break
            if plan:
                break
        if plan:
            break
    if plan is None or elev is None:
        return None
    p_vt, p_view, p_prof, p_axis, depth = plan
    e_vt, e_view = elev
    width = (w_prof["length"], w_prof["width"])[wall_axis]
    height = (w_prof["length"], w_prof["width"])[1 - wall_axis]
    width = snap_label(round(width, 3), tol=max(0.35, width * 0.01))
    height = snap_label(round(height, 3), tol=max(0.35, height * 0.01))
    depth = snap_label(round(depth, 3), tol=max(0.35, depth * 0.01))
    if min(width, height, depth) < 15.0:
        return None

    # Thicknesses from elevation profile edges + labels.
    e_prof = profiles.get(e_vt) or _outer_boundary_profile(e_view, mm_per_pt)
    if e_prof is None:
        return None
    e_poly = e_prof["polygon"]
    # Elevation coords: x = depth from wall outer face, y = height.
    # (Mirror if wall is on the right: wall strip at high x.)
    top_xs = [x for x, y in e_poly if y >= height - 1.0]
    wall_on_left = (sum(top_xs) / len(top_xs) < depth / 2.0) if top_xs else True

    def ex(x):
        return x if wall_on_left else depth - x

    t_wall = None
    t_base = None
    for i in range(len(e_poly)):
        x1, y1 = e_poly[i]
        x2, y2 = e_poly[(i + 1) % len(e_poly)]
        x1, x2 = ex(x1), ex(x2)
        # Vertical inner wall face edge.
        if abs(x1 - x2) < 0.4 and abs(y2 - y1) > 0.25 * height \
                and 0.5 < x1 < 0.35 * depth:
            snapped = snap_label(round(x1, 3), tol=0.6)
            if abs(snapped - x1) <= 0.6:
                t_wall = snapped
        # Horizontal base top edge.
        if abs(y1 - y2) < max(0.4, 0.03 * abs(x2 - x1)) \
                and abs(x2 - x1) > 0.3 * depth \
                and 0.5 < y1 < 0.35 * height:
            level = round(0.5 * (y1 + y2), 3)
            snapped = snap_label(level, tol=0.6)
            if abs(snapped - level) <= 0.6:
                t_base = snapped
    if t_wall is None or t_base is None:
        return None
    if abs(t_wall - t_base) <= 0.4:
        return None  # equal sheet thickness: bent builder territory

    notes: List[str] = []
    # Wall width / gusset strips from wall face profile (width, height frame).
    def w_wl(x, y):
        return (x, y) if wall_axis == 0 else (y, x)

    top_pts = [(w_wl(x, y)[0], w_wl(x, y)[1]) for x, y in w_prof["polygon"]
               if w_wl(x, y)[1] >= height - 1.0]
    if not top_pts:
        return None
    wall_x0 = min(p[0] for p in top_pts)
    wall_x1 = max(p[0] for p in top_pts)
    wall_w = round(wall_x1 - wall_x0, 3)
    wall_w = snap_label(wall_w, tol=max(0.35, wall_w * 0.01))
    wall_x0 = round((width - wall_w) / 2.0, 3)
    wall_x1 = round(wall_x0 + wall_w, 3)
    # Gusset outer faces: profile extent at mid height outside wall.
    mid_xs = [w_wl(x, y)[0] for x, y in w_prof["polygon"]
              if 0.25 * height <= w_wl(x, y)[1] <= 0.75 * height]
    gusset = None
    if mid_xs:
        g_left = wall_x0 - min(mid_xs)
        g_right = max(mid_xs) - wall_x1
        if g_left > 1.0 and g_right > 1.0 and abs(g_left - g_right) <= 1.0:
            g = round(0.5 * (g_left + g_right), 3)
            g_snapped = snap_label(g, tol=0.6)
            if abs(g_snapped - g) <= 0.6:
                g = g_snapped
            else:
                notes.append(
                    f"Gusset rib thickness {g:g} mm from calibrated drawn "
                    "strip lines is not dimensioned — confirm before "
                    "VERIFIED.")
            gusset = {"thickness": g,
                      "x_left": round(wall_x0 - g, 3),
                      "x_right": round(wall_x1, 3)}
    # Gusset diagonal extents from elevation profile.
    diag = None
    for i in range(len(e_poly)):
        x1, y1 = e_poly[i]
        x2, y2 = e_poly[(i + 1) % len(e_poly)]
        x1, x2 = ex(x1), ex(x2)
        if abs(x2 - x1) > 0.15 * depth and abs(y2 - y1) > 0.15 * height:
            diag = (x1, y1, x2, y2)
            break
    if gusset is not None and diag is not None:
        gusset["extent_h"] = round(max(diag[0], diag[2]), 3)
        gusset["extent_v"] = round(max(diag[1], diag[3]), 3)
    elif gusset is not None:
        notes.append(
            "Side gusset ribs indicated by strip lines, but gusset "
            "diagonal extents are not determined in the elevation — "
            "confirm gusset geometry before VERIFIED.")
        gusset = None
    elif diag is not None:
        notes.append(
            "Elevation diagonal indicates side gusset ribs, but gusset "
            "thickness is not determined by strip lines in the wall "
            "face — confirm gusset geometry before VERIFIED.")

    # Bore + counterbore.
    bore_dia = round(bore_c["diameter"], 3)
    leader_dias = sorted({float(lc["value_mm"]) for lc in leaders
                          if lc["kind"] == "diameter"
                          and isinstance(lc.get("value_mm"), (int, float))})
    for d in leader_dias:
        if abs(d - bore_dia) <= max(0.35, bore_dia * 0.012):
            bore_dia = round(d, 3)
    bore_w, bore_h = w_wl(bore_c["cx"] - w_prof["origin"][0],
                          bore_c["cy"] - w_prof["origin"][1])
    cb_dia = None
    for d in leader_dias:
        if bore_dia + 0.3 < d <= bore_dia * 1.25:
            cb_dia = round(d, 3)
    cb_depth = None
    if cb_dia is not None:
        # Depth evidence: elevation vertical line inside the wall
        # thickness at a dimensioned distance from a wall face.
        vert_lines, _hl, _ew, _eh = _elevation_inner_lines(e_view, mm_per_pt)
        for dist, span, _s, _e, side in vert_lines:
            for cand in (dist, t_wall - dist):
                if 0.5 < cand < t_wall - 0.3:
                    snapped = snap_label(round(cand, 3), tol=0.35)
                    if abs(snapped - cand) <= 0.35:
                        cb_depth = snapped
        if cb_depth is None:
            notes.append(
                f"Counterbore Ø{cb_dia:g} mm around bore Ø{bore_dia:g} mm "
                "— counterbore depth not determined by callout or "
                "elevation; confirm depth before VERIFIED.")

    # Other circles in wall/plan faces: through holes.
    def face_holes(vt, view, prof, axis, skip_bore=False):
        holes = []
        for c in _view_circles_mm(view, mm_per_pt):
            cx = c["cx"] - prof["origin"][0]
            cy = c["cy"] - prof["origin"][1]
            if skip_bore and math.hypot(cx - (bore_c["cx"] - w_prof["origin"][0]),
                                        cy - (bore_c["cy"] - w_prof["origin"][1])) <= 0.6:
                continue
            if c["diameter"] < 1.0:
                continue
            w_c, l_c = (cx, cy) if axis == 0 else (cy, cx)
            holes.append({"w": round(w_c, 3), "l": round(l_c, 3),
                          "diameter": round(c["diameter"], 3)})
        return holes

    wall_holes = face_holes(w_vt, w_view, w_prof, wall_axis, skip_bore=True)
    plan_holes = face_holes(p_vt, p_view, p_prof, p_axis)

    # Base mounting slots: identical obround loops in the plan view
    # (closed chord components with a slot aspect), snapped to the
    # bound slot size/position dimensions.  A fourth corner merged
    # with a centreline is completed only from three identical slots
    # on a rectangle (pattern symmetry is the evidence).
    base_slots: List[Dict[str, Any]] = []
    _slot_comps = []
    _psegs = [s for s in _view_segs_mm(p_view, mm_per_pt)
              if 0.05 <= math.hypot(s[2] - s[0], s[3] - s[1])
              <= max(6.0, 0.2 * max(width, depth))]
    if len(_psegs) >= 12:
        from collections import defaultdict as _dd
        _parent = list(range(len(_psegs)))

        def _find(a):
            while _parent[a] != a:
                _parent[a] = _parent[_parent[a]]
                a = _parent[a]
            return a

        _grid = _dd(list)
        _pts = []
        for s in _psegs:
            _pts += [(s[0], s[1]), (s[2], s[3])]
        for i, (x, y) in enumerate(_pts):
            _grid[(int(x // 0.4), int(y // 0.4))].append(i)
        for i, (x, y) in enumerate(_pts):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in _grid.get((int(x // 0.4) + dx,
                                        int(y // 0.4) + dy), []):
                        if j > i and math.hypot(
                                x - _pts[j][0], y - _pts[j][1]) <= 0.4:
                            a, b = _find(i // 2), _find(j // 2)
                            if a != b:
                                _parent[a] = b
        _comps = _dd(list)
        for i, s in enumerate(_psegs):
            _comps[_find(i)].append(s)
        for comp in _comps.values():
            if len(comp) < 12:
                continue
            xs = [s[0] for s in comp] + [s[2] for s in comp]
            ys = [s[1] for s in comp] + [s[3] for s in comp]
            bw, bh = max(xs) - min(xs), max(ys) - min(ys)
            if min(bw, bh) < 2.5 or not 1.25 <= max(bw, bh) / min(bw, bh) <= 2.6:
                continue
            if max(bw, bh) > 0.3 * max(width, depth):
                continue
            _slot_comps.append({
                "cx": round(0.5 * (min(xs) + max(xs)), 3),
                "cy": round(0.5 * (min(ys) + max(ys)), 3),
                "bw": round(bw, 3), "bh": round(bh, 3)})
    _slot_groups: List[List[Dict[str, Any]]] = []
    for comp in _slot_comps:
        grp = next((g for g in _slot_groups
                    if abs(g[0]["bw"] - comp["bw"]) <= 0.15
                    and abs(g[0]["bh"] - comp["bh"]) <= 0.15), None)
        if grp is None:
            grp = []
            _slot_groups.append(grp)
        grp.append(comp)
    _slot_groups = [g for g in _slot_groups if len(g) >= 2]
    if _slot_groups:
        grp = max(_slot_groups, key=len)
        # Rectangle completion from three identical corner slots.
        if len(grp) == 3:
            xs = sorted({round(c["cx"], 1) for c in grp})
            ys = sorted({round(c["cy"], 1) for c in grp})
            if len(xs) == 2 and len(ys) == 2:
                have = {(round(c["cx"], 1), round(c["cy"], 1)) for c in grp}
                missing_corner = [(x, y) for x in xs for y in ys
                                  if (x, y) not in have]
                if len(missing_corner) == 1:
                    grp = grp + [{**grp[0],
                                  "cx": missing_corner[0][0],
                                  "cy": missing_corner[0][1]}]
        for comp in grp:
            length_s = snap_label(round(max(comp["bw"], comp["bh"]), 3),
                                  tol=0.35)
            width_s = snap_label(round(min(comp["bw"], comp["bh"]), 3),
                                 tol=0.35)
            along_width = (comp["bw"] >= comp["bh"]) == (p_axis == 0)
            w_c = comp["cx"] if p_axis == 0 else comp["cy"]
            d_c = comp["cy"] if p_axis == 0 else comp["cx"]
            base_slots.append({
                "w": snap_label(round(w_c, 3), tol=0.2),
                "l": snap_label(round(d_c, 3), tol=0.2),
                "length": length_s, "width": width_s,
                "along_width": along_width})
        base_slots.sort(key=lambda s: (s["l"], s["w"]))

    # Threaded holes: tessellated depiction circles in the wall/plan
    # faces (segmenter circle detector rejects them at catalog
    # scale).  An identical-diameter group matching the callout
    # quantity is modeled at the tap-drill (or major, when no pitch
    # is stated) diameter through its face; threaded depth itself
    # remains one precise question.
    def recovered_groups(prof, axis, face_w, face_l, skip_centre=None):
        groups: List[List[Dict[str, Any]]] = []
        for c in _recover_tessellated_circles(prof):
            w_c = c["cx"] if axis == 0 else c["cy"]
            l_c = c["cy"] if axis == 0 else c["cx"]
            if not (0.5 < w_c < face_w - 0.5 and 0.5 < l_c < face_l - 0.5):
                continue
            if skip_centre is not None and math.hypot(
                    w_c - skip_centre[0], l_c - skip_centre[1]) <= 0.6:
                continue
            hole = {"w": round(w_c, 3), "l": round(l_c, 3),
                    "diameter": round(c["diameter"], 3)}
            grp = next((g for g in groups
                        if abs(g[0]["diameter"] - hole["diameter"]) <= 0.15),
                       None)
            if grp is None:
                grp = []
                groups.append(grp)
            grp.append(hole)
        return groups

    _rec_wall = recovered_groups(w_prof, wall_axis, width, height,
                                 skip_centre=(bore_w, bore_h))
    _rec_plan = recovered_groups(p_prof, p_axis, width, depth)
    thread_questions = []
    thread_holes: List[Dict[str, Any]] = []  # {face, holes, pt, dia}
    assigned_dias = [h["diameter"] for h in wall_holes + plan_holes]
    for rec in parsed.get("_bound_callouts") or []:
        if rec.get("kind") != "thread_callout":
            continue
        pt = _parse_thread_callout(rec)
        if pt is None or pt["designation"] in thread_questions:
            continue
        lo = (pt["tap_drill_mm"] - 0.4 if pt.get("tap_drill_mm") is not None
              else pt["major_mm"] - 0.15)
        matched = [d for d in assigned_dias if lo <= d <= pt["major_mm"] + 0.4]
        if len(matched) >= pt["quantity"]:
            continue
        # Depiction group: exact quantity, drawn diameter below the
        # major (minor/tap depiction), not a coincidental big circle.
        found = None
        for face, groups in (("wall", _rec_wall), ("plan", _rec_plan)):
            for grp in groups:
                if len(grp) == pt["quantity"] and \
                        0.4 * pt["major_mm"] <= grp[0]["diameter"] \
                        <= pt["major_mm"] + 0.4:
                    found = (face, grp)
                    break
            if found:
                break
        if found is not None:
            face, grp = found
            dia = pt["tap_drill_mm"] if pt.get("tap_drill_mm") else pt["major_mm"]
            thread_holes.append({"face": face, "holes": grp,
                                 "pt": pt, "diameter": round(float(dia), 3)})
            thread_questions.append(pt["designation"])
            face_t = t_wall if face == "wall" else t_base
            notes.append(
                f"{pt['quantity']}x thread {pt['designation']} modeled at "
                f"{'tap-drill' if pt.get('tap_drill_mm') else 'major'} "
                f"Ø{dia:g} mm through the {face} (t={face_t:g} mm) at the "
                f"drawn Ø{grp[0]['diameter']:g} mm depiction pattern "
                "positions — confirm threaded depth (through vs blind) "
                "before VERIFIED.")
            continue
        thread_questions.append(pt["designation"])
        notes.append(
            f"{pt['quantity']}x thread {pt['designation']} not modeled: "
            "no assigned hole circles at the thread major/tap diameter "
            "in the wall/plan faces — confirm threaded hole positions "
            "and depth before VERIFIED.")

    # ---- solid -------------------------------------------------------
    # Frame: X width centred, Y depth (wall outer face -depth/2),
    # Z base bottom -t_base/2.
    def p_wl(x, y):
        return (x, y) if p_axis == 0 else (y, x)

    # Base footprint: convex hull of plan profile (chamfered corners),
    # oriented so wall strip is at the back (plan l=0 side checked by
    # wall strip line level; hull is symmetric enough for footprint).
    hull_pts = [(p_wl(x, y)[0] - width / 2.0, p_wl(x, y)[1] - depth / 2.0)
                for x, y in p_prof["polygon"]]
    hull_pts = sorted(set((round(x, 3), round(y, 3)) for x, y in hull_pts))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in hull_pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(hull_pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 4:
        return None
    ops: List[Dict[str, Any]] = []
    feats: List[Dict[str, Any]] = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": e_vt, "explicit_or_inferred": "explicit",
        "params": {"length_mm": width, "width_mm": depth,
                   "height_mm": height, "wall_thickness_mm": t_wall,
                   "base_thickness_mm": t_base,
                   "wall_width_mm": wall_w,
                   **({"gusset_thickness_mm": gusset["thickness"]}
                      if gusset else {})}}]
    # Wall plate with top outline from wall face profile.
    wall_top = []
    for x, y in w_prof["polygon"]:
        w_c, h_c = w_wl(x, y)
        if h_c >= 0.75 * height and wall_x0 - 1.0 <= w_c <= wall_x1 + 1.0:
            wall_top.append((round(w_c - width / 2.0, 3),
                             round(h_c - t_base / 2.0, 3)))
    wall_top = sorted(set(wall_top))
    wall_poly = [(wall_x0 - width / 2.0, -t_base / 2.0),
                 (wall_x1 - width / 2.0, -t_base / 2.0)]
    # Top edge right-to-left along extracted outline.
    wall_poly += [(x, z) for x, z in reversed(wall_top)
                  if z > height - t_base / 2.0 - 0.25 * height]
    if len(wall_poly) < 4:
        wall_poly = [(wall_x0 - width / 2.0, -t_base / 2.0),
                     (wall_x1 - width / 2.0, -t_base / 2.0),
                     (wall_x1 - width / 2.0, height - t_base / 2.0),
                     (wall_x0 - width / 2.0, height - t_base / 2.0)]
    wall_poly = _decimate_polygon(wall_poly, min_spacing=0.2)
    v_origin = [0.0, -depth / 2.0, 0.0]
    v_pts = [_sketch_xy([x, -depth / 2.0, z], v_origin, [0, 1, 0], [1, 0, 0])
             for x, z in wall_poly]
    ops.append({
        "id": "vertical_wall",
        "name": f"Vertical wall {wall_w:g}x{height:g}x{t_wall:g} mm",
        "op_type": "extrude_boss",
        "sketch_plane": _face_plane(v_origin, [0, 1, 0], [1, 0, 0]),
        "entities": _poly_line_entities("vertical_wall", v_pts),
        "constraints": [],
        "params": {"depth": t_wall, "direction": "+", "both": False}})
    feats.append({"id": "vertical_wall", "feature_type": "leg",
                  "source_view": w_vt, "explicit_or_inferred": "explicit",
                  "params": {"length_mm": wall_w, "height_mm": height,
                             "thickness_mm": t_wall}})
    feats.append({"id": "base_plate", "feature_type": "leg",
                  "source_view": p_vt, "explicit_or_inferred": "explicit",
                  "params": {"length_mm": width, "width_mm": depth,
                             "thickness_mm": t_base}})
    if gusset is not None:
        g = gusset["thickness"]
        tri = [(-depth / 2.0 + t_wall, -t_base / 2.0 + t_base),
               (-depth / 2.0 + gusset["extent_h"], -t_base / 2.0 + t_base),
               (-depth / 2.0 + t_wall, -t_base / 2.0 + gusset["extent_v"])]
        for side_name, x_face in (("left", gusset["x_left"] - width / 2.0),
                                  ("right", gusset["x_right"] - width / 2.0)):
            origin = [x_face, 0.0, 0.0]
            pts = [_sketch_xy([x_face, y, z], origin, [1, 0, 0], [0, 1, 0])
                   for y, z in tri]
            ops.append({
                "id": f"gusset_{side_name}",
                "name": f"Side gusset rib ({side_name}, t={g:g} mm)",
                "op_type": "extrude_boss",
                "sketch_plane": _face_plane(origin, [1, 0, 0], [0, 1, 0]),
                "entities": _poly_line_entities(f"gusset_{side_name}", pts),
                "constraints": [],
                "params": {"depth": g, "direction": "+", "both": False}})
            feats.append({"id": f"gusset_{side_name}",
                          "feature_type": "rib", "source_view": e_vt,
                          "explicit_or_inferred": "explicit",
                          "params": {"thickness_mm": g,
                                     "extent_h_mm": gusset["extent_h"],
                                     "extent_from_wall_face_mm": round(
                                         gusset["extent_h"] - t_wall, 3),
                                     "extent_v_mm": gusset["extent_v"],
                                     "gusset_span_mm": round(
                                         gusset["x_right"] + g
                                         - gusset["x_left"], 3)}})
    # Bore + counterbore through wall.
    bore_centre = [bore_w - width / 2.0, -depth / 2.0,
                   bore_h - t_base / 2.0]
    ops.append(_circle_cut_op(
        "bore", f"Bore Ø{bore_dia:g} mm", bore_centre,
        [0, 1, 0], [1, 0, 0], bore_dia, t_wall + 2.0))
    feats.append({"id": "bore", "feature_type": "through_hole",
                  "position_mm": [round(v, 3) for v in bore_centre],
                  "orientation": [0.0, 1.0, 0.0], "source_view": w_vt,
                  "explicit_or_inferred": "explicit",
                  "params": {"diameter_mm": bore_dia, "depth_mm": t_wall,
                             "x_from_left_mm": round(bore_w, 3),
                             "y_from_bottom_mm": round(bore_h, 3),
                             "height_mm": round(bore_h, 3)}})
    if cb_dia is not None and cb_depth is not None:
        ops.append(_circle_cut_op(
            "bore_counterbore",
            f"Counterbore Ø{cb_dia:g}x{cb_depth:g} mm", bore_centre,
            [0, 1, 0], [1, 0, 0], cb_dia, cb_depth + 1.0))
        feats.append({"id": "bore_counterbore",
                      "feature_type": "counterbore",
                      "position_mm": [round(v, 3) for v in bore_centre],
                      "orientation": [0.0, 1.0, 0.0], "source_view": e_vt,
                      "explicit_or_inferred": "explicit",
                      "params": {"diameter_mm": cb_dia,
                                 "depth_mm": cb_depth,
                                 "counterbore_depth_mm": cb_depth}})
    elif cb_dia is not None:
        feats.append({"id": "bore_counterbore",
                      "feature_type": "counterbore",
                      "position_mm": [round(v, 3) for v in bore_centre],
                      "orientation": [0.0, 1.0, 0.0], "source_view": w_vt,
                      "explicit_or_inferred": "explicit",
                      "params": {"diameter_mm": cb_dia,
                                 "counterbore_diameter_mm": cb_dia}})
    for hi, h in enumerate(wall_holes):
        hid = f"wall_hole_{hi + 1}"
        centre = [h["w"] - width / 2.0, -depth / 2.0, h["l"] - t_base / 2.0]
        ops.append(_circle_cut_op(
            hid, f"Wall hole Ø{h['diameter']:g} mm", centre,
            [0, 1, 0], [1, 0, 0], h["diameter"], t_wall + 2.0))
        feats.append({"id": hid, "feature_type": "through_hole",
                      "position_mm": [round(v, 3) for v in centre],
                      "orientation": [0.0, 1.0, 0.0], "source_view": w_vt,
                      "explicit_or_inferred": "explicit",
                      "params": {"diameter_mm": h["diameter"],
                                 "depth_mm": t_wall,
                                 "x_from_left_mm": h["w"],
                                 "y_from_bottom_mm": h["l"]}})
    for hi, h in enumerate(plan_holes):
        hid = f"base_hole_{hi + 1}"
        centre = [h["w"] - width / 2.0, h["l"] - depth / 2.0, -t_base / 2.0]
        ops.append(_circle_cut_op(
            hid, f"Base hole Ø{h['diameter']:g} mm", centre,
            [0, 0, 1], [1, 0, 0], h["diameter"], t_base + 2.0))
        feats.append({"id": hid, "feature_type": "through_hole",
                      "position_mm": [round(v, 3) for v in centre],
                      "orientation": [0.0, 0.0, 1.0], "source_view": p_vt,
                      "explicit_or_inferred": "explicit",
                      "params": {"diameter_mm": h["diameter"],
                                 "depth_mm": t_base,
                                 "x_from_left_mm": h["w"],
                                 "y_from_back_mm": h["l"]}})
    # Base mounting slots through the base plate.
    if base_slots:
        _sx = sorted({s["w"] for s in base_slots})
        _sy = sorted({s["l"] for s in base_slots})
        _spacing_x = round(_sx[-1] - _sx[0], 3) if len(_sx) > 1 else None
        _spacing_y = round(_sy[-1] - _sy[0], 3) if len(_sy) > 1 else None
        for si, sl in enumerate(base_slots):
            sid = f"base_slot_{si + 1}"
            centre = [sl["w"] - width / 2.0, sl["l"] - depth / 2.0,
                      t_base / 2.0 + 1.0]
            ops.append({
                "id": sid,
                "name": f"Base slot {sl['width']:g}x{sl['length']:g} mm",
                "op_type": "extrude_cut",
                "sketch_plane": _face_plane(centre, [0, 0, 1], [1, 0, 0]),
                "entities": [{"id": f"{sid}_e", "kind": "slot", "cx": 0.0,
                              "cy": 0.0, "length": sl["length"],
                              "width": sl["width"],
                              "angle_deg": 0.0 if sl["along_width"] else 90.0}],
                "constraints": [],
                "params": {"depth": round(t_base + 2.0, 3),
                           "direction": "-", "both": False}})
            feats.append({
                "id": sid, "feature_type": "slot",
                "position_mm": [round(centre[0], 3), round(centre[1], 3), 0.0],
                "orientation": [0.0, 0.0, 1.0], "source_view": p_vt,
                "explicit_or_inferred": "explicit",
                "params": {"length_mm": sl["length"],
                           "width_mm": sl["width"],
                           "depth_mm": t_base,
                           "centre_distance_mm": round(
                               sl["length"] - sl["width"], 3),
                           "x_from_left_mm": sl["w"],
                           "y_from_back_mm": sl["l"],
                           **({"spacing_x_mm": _spacing_x}
                              if _spacing_x else {}),
                           **({"spacing_y_mm": _spacing_y}
                              if _spacing_y else {})}})
    # Threaded holes at depiction pattern positions.
    for th in thread_holes:
        holes = th["holes"]
        _hx = sorted({h["w"] for h in holes})
        _hy = sorted({h["l"] for h in holes})
        _sp_x = round(_hx[-1] - _hx[0], 3) if len(_hx) > 1 else None
        _sp_y = round(_hy[-1] - _hy[0], 3) if len(_hy) > 1 else None
        for hi, h in enumerate(holes):
            hid = f"thread_hole_{hi + 1}"
            if th["face"] == "wall":
                centre = [h["w"] - width / 2.0, -depth / 2.0,
                          h["l"] - t_base / 2.0]
                normal, orient, face_t, src = \
                    [0, 1, 0], [0.0, 1.0, 0.0], t_wall, w_vt
            else:
                centre = [h["w"] - width / 2.0, h["l"] - depth / 2.0,
                          -t_base / 2.0]
                normal, orient, face_t, src = \
                    [0, 0, 1], [0.0, 0.0, 1.0], t_base, p_vt
            ops.append(_circle_cut_op(
                hid,
                f"Thread hole {th['pt']['designation']} "
                f"Ø{th['diameter']:g} mm",
                centre, normal, [1, 0, 0], th["diameter"], face_t + 2.0))
            feats.append({
                "id": hid, "feature_type": "through_hole",
                "position_mm": [round(v, 3) for v in centre],
                "orientation": orient, "source_view": src,
                "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": th["diameter"],
                           "depth_mm": face_t,
                           "depiction_diameter_mm": h["diameter"],
                           "thread_major_mm": th["pt"]["major_mm"],
                           "x_from_left_mm": h["w"],
                           "y_from_bottom_mm": h["l"],
                           **({"pattern_spacing_x_mm": _sp_x}
                              if _sp_x else {}),
                           **({"pattern_spacing_y_mm": _sp_y}
                              if _sp_y else {}),
                           **({"pattern_diagonal_mm": round(
                               math.hypot(_sp_x, _sp_y), 3)}
                              if _sp_x and _sp_y else {})}})
    # Re-axis local (width, depth, height) to the labeled views
    # (catalog sheets label the wall face top / plan front, so the
    # front projection is the plan, not the wall silhouette).
    _perm = _choose_axis_perm(
        [(w_vt, (0, 2) if wall_axis == 0 else (2, 0)),
         (p_vt, (0, 1) if p_axis == 0 else (1, 0)),
         (e_vt, (1, 2))],
        prefer_up_axis=2)
    _signs = _axis_signs(_perm, {1: 1 if wall_on_left else -1, 2: 1})
    _plane, _uv, _trans = _profile_plane_frame(
        _perm, _signs, (0, 1), (0.0, 0.0, 0.0), t_base)
    _reorient_ops_feats(ops, feats, _perm, _signs, _trans)
    _extents = (width, depth, height)
    _env = _envelope_drawing_axes(_perm, _extents)
    for _f in feats:
        if _f.get("feature_type") == "outer_envelope":
            _f["params"].update({"length_mm": _env[0],
                                 "width_mm": _env[1],
                                 "height_mm": _env[2]})
    _poly_uv = [[round(_signs[_uv[0]] * p[_uv[0]], 3),
                 round(_signs[_uv[1]] * p[_uv[1]], 3)] for p in hull]
    spec = ParametricModelSpec(
        part_type="custom_profile",
        part_name=(f"Cast Mounting Bracket ({width:g}x{depth:g}x{height:g} mm, "
                   f"wall t={t_wall:g}, base t={t_base:g})"),
        units="mm", projection=projection,
        length=_extents[_uv[0]], width=_extents[_uv[1]], height=t_base,
        profile_polygon=_poly_uv,
        hole_pattern_type="none", hole_pattern_count=0,
        operations=ops,
        feature_graph={"source": "vector_pdf_cast_motor_bracket",
                       "profile_plane": _plane, "profile_view": p_vt,
                       "wall_thickness_mm": t_wall,
                       "base_thickness_mm": t_base,
                       "envelope_mm": _env,
                       **({"thread_unmodeled_questions": thread_questions}
                          if thread_questions else {})},
    )
    missing_info.extend(dict.fromkeys(notes))
    return spec, feats


def _try_build_hex_coupler(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Split-clamp hex-bore coupler: round body with two flats, hex bore,
    side slits, radial clearance holes, clamp-screw positions.

    Signature: an end view (OD wide, flat-to-flat tall, interior hex
    segments + horizontal slit segments at mid-height), an axial view
    OD x length carrying clearance-hole circles on the centreline and
    a symmetric clamp-screw grid, and a second axial view length x
    flat-to-flat.  Body/flats/hex/clearance holes are dimensioned and
    modeled; slit width is drawn-only and blocks by name; clamp-screw
    hole/counterbore diameters and depths are not dimensioned (screw
    callout only) so those holes are positioned in metadata but NOT
    cut — no guessed diameters/depths.
    """
    views = [v for k, v in views_by_type.items()
             if v is not None and k in ("top", "front", "side", "detail")]
    if len(views) < 3:
        return None
    labels = _label_values(parsed)
    bound = parsed.get("_bound_callouts") or []
    remaining = " ".join(str(r.get("text") if isinstance(r, dict) else r)
                         for r in (parsed.get("remaining_callouts") or []))

    # End view + axial views by extents.  The extracted end profile
    # is narrower than the OD (flats/chamfers), so OD comes from the
    # view extent and flat-to-flat from the profile height.  Hex
    # across-flats and slit width are symmetric horizontal level
    # pairs about the profile centre, with diagonal hex edges present.
    end = axial_top = axial_side = None
    end_p = None
    hex_af = slit_w = None
    for v in views:
        p = _extract_view_profile(v, mm_per_pt)
        if p is None:
            continue
        w = v["w"] * mm_per_pt
        h = p["width"]
        if w < 12.0 or h >= w or h < 0.6 * w:
            continue
        h_lvls, _v_lvls = _view_hv_levels(v, mm_per_pt)
        cy = 0.5 * (min(h_lvls) + max(h_lvls)) if h_lvls else h / 2.0
        pairs = []
        for lv in h_lvls:
            mirror = 2.0 * cy - lv
            if lv < cy:
                for other in h_lvls:
                    if abs(other - mirror) <= 0.35:
                        pairs.append(round(other - lv, 3))
                        break
        hex_cands = [d for d in pairs if 0.3 * h < d < 0.85 * h]
        slit_cands = [d for d in pairs if 0.2 < d < 0.15 * w]
        diag = sum(1 for x1, y1, x2, y2 in _view_segs_mm(v, mm_per_pt)
                   if abs(x2 - x1) > 0.25 and abs(y2 - y1) > 0.25
                   and 0.15 * w < math.hypot(
                       0.5 * (x1 + x2) - w / 2.0,
                       0.5 * (y1 + y2) - (cy - min(h_lvls))) < 0.45 * w)
        if not hex_cands or not slit_cands or diag < 6:
            continue
        end, end_p = v, p
        labelled = [d for d in hex_cands if _dim_matches(d, labels, tol=0.4)]
        if not labelled:
            continue
        hex_af = _snap_to_label(labelled[0], labels, tol=0.4)
        slit_w = min(slit_cands)
        break
    if end is None:
        return None
    OD = _snap_to_label(end["w"] * mm_per_pt, labels)
    flats = _snap_to_label(end_p["width"], labels)
    if hex_af >= flats or not (0.2 < slit_w < 0.15 * OD):
        return None
    for v in views:
        if v is end:
            continue
        w_mm, h_mm = v["w"] * mm_per_pt, v["h"] * mm_per_pt
        if abs(w_mm - OD) <= max(0.8, OD * 0.03) and h_mm > OD * 1.15:
            axial_top = v
        elif abs(h_mm - flats) <= max(0.8, flats * 0.04) and w_mm > OD * 1.15:
            axial_side = v
    if axial_top is None or axial_side is None:
        return None
    length = _snap_to_label(axial_top["h"] * mm_per_pt, labels)
    if abs(axial_side["w"] * mm_per_pt - length) > max(1.0, length * 0.03):
        return None

    # Clearance holes + clamp grid from the OD x length axial view.
    # View coords: x across OD, y along length from one end.
    top_p = _extract_view_profile(axial_top, mm_per_pt)
    if top_p is None:
        return None
    centres = _recovered_centres(axial_top, mm_per_pt, top_p)
    # Profile origin x may be offset by flat lines; use view bbox centre
    # for the across-OD coordinate instead.
    view_cx = axial_top["w"] * mm_per_pt / 2.0
    clear_dia = None
    for b in bound:
        if isinstance(b.get("value_mm"), (int, float)) \
                and "CLEARANCE" in remaining.upper() \
                and 1.5 < float(b["value_mm"]) < 0.35 * OD:
            clear_dia = round(float(b["value_mm"]), 3)
    if clear_dia is None:
        # The clearance diameter may arrive as a diameter leader instead
        # of a bound callout (e.g. a drawn-Ø dual leader "2X Ø.165"
        # whose "[4.20] CLEARANCE FOR #8 SCREW" descriptor line stays in
        # remaining_callouts).  Same evidence gate as above: a diameter
        # leader in range plus CLEARANCE text on the sheet; the holes
        # themselves must still match drawn centres on the centreline
        # below, so no diameter is guessed from the descriptor alone.
        for lc in parsed.get("leader_callouts") or []:
            if lc.get("kind") != "diameter":
                continue
            val = lc.get("diameter_mm", lc.get("value_mm"))
            desc = f"{lc.get('descriptor') or ''} {lc.get('raw_text') or ''}"
            if isinstance(val, (int, float)) \
                    and ("CLEARANCE" in remaining.upper()
                         or "CLEARANCE" in desc.upper()) \
                    and 1.5 < float(val) < 0.35 * OD:
                clear_dia = round(float(val), 3)
    clearance = []
    clamp = []
    for c in centres:
        if not c["dias"]:
            continue
        cx_abs = c["cx"] + top_p["origin"][0]
        across = cx_abs - view_cx
        along = c["cy"] + top_p["origin"][1]
        if clear_dia and any(abs(d - clear_dia) <= 0.15 for d in c["dias"]) \
                and abs(across) <= 0.08 * OD:
            clearance.append((across, along))
        elif abs(across) > 0.15 * OD:
            clamp.append((across, along, c["dias"]))
    if not clearance or len(clamp) < 4:
        return None
    clearance.sort(key=lambda t: t[1])
    clamp_xs = _cluster_vals([x for x, _y, _d in clamp], tol=0.5)
    clamp_ys = _cluster_vals([y for _x, y, _d in clamp], tol=0.5)
    if len(clamp_xs) != 2 or len(clamp_ys) < 2:
        return None
    col_spacing = _snap_to_label(clamp_xs[1] - clamp_xs[0], labels)
    col_offset = _snap_to_label(abs(clamp_xs[0]), labels)
    row_pitch = _snap_to_label(clamp_ys[1] - clamp_ys[0], labels) \
        if len(clamp_ys) > 1 else None
    first_row = _snap_to_label(min(clamp_ys), labels)
    clear_spacing = _snap_to_label(
        clearance[-1][1] - clearance[0][1], labels) \
        if len(clearance) > 1 else None
    clear_first = _snap_to_label(clearance[0][1], labels)

    notes: List[str] = []
    if not _dim_matches(slit_w, labels):
        notes.append(
            f"Hex coupler slit width ({slit_w:g} mm from calibrated "
            "drawn profile) is not dimensioned — modeled at drawn "
            "width; confirm before VERIFIED.")
    notes.append(
        f"{len(clamp)} clamp-screw position(s) are dimensioned "
        f"(columns ±{col_offset:g} mm, pitch {row_pitch:g} mm) but "
        "clamp-screw hole/counterbore diameters and depths are not "
        "dimensioned (screw callout only) — holes not cut; confirm "
        "before VERIFIED.")
    notes.append(
        "End chamfers are drawn but not dimensioned — not modeled; "
        "confirm before VERIFIED.")
    notes.append(
        "Full-length slits separate the body into two clamp halves "
        "held by the clamp screws — confirm two-piece construction "
        "before VERIFIED.")

    # Solid frame: axis Y (length), X across OD, Z flat-to-flat.
    ops: List[Dict[str, Any]] = []
    feats: List[Dict[str, Any]] = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": "front", "explicit_or_inferred": "explicit",
        "params": {"length_mm": OD, "width_mm": length,
                   "height_mm": flats, "outer_diameter_mm": OD,
                   "flat_to_flat_mm": flats}}]
    # Flats: cut everything beyond Z = +/-flats/2.
    for i, sgn in enumerate((1.0, -1.0)):
        origin = [0.0, 0.0, sgn * flats / 2.0]
        ops.append({
            "id": f"flat_{i + 1}", "name": f"Body flat at Z={sgn * flats / 2:g} mm",
            "op_type": "extrude_cut",
            "sketch_plane": _face_plane(origin, [0, 0, sgn], [1, 0, 0]),
            "entities": [{"id": f"flat_{i + 1}_e", "kind": "rect",
                          "cx": 0.0, "cy": 0.0, "w": OD + 4.0,
                          "h": length + 4.0, "angle_deg": 0.0}],
            "constraints": [],
            "params": {"depth": OD, "direction": "+", "both": False}})
        feats.append({"id": f"flat_{i + 1}", "feature_type": "flat",
                      "source_view": "front",
                      "explicit_or_inferred": "explicit",
                      "params": {"flat_to_flat_mm": flats,
                                 "offset_mm": round(flats / 2.0, 3)}})
    # Hex bore: flats top/bottom (Z), vertices on X.
    hex_r = hex_af / math.sqrt(3.0)
    hex_pts = [(round(hex_r * math.cos(math.radians(60 * k)), 3),
                round(hex_r * math.sin(math.radians(60 * k)), 3))
               for k in range(6)]
    hex_origin = [0.0, -length / 2.0 - 1.0, 0.0]
    # Sketch plane normal +Y, x_dir +X => sketch y = -Z; hex is
    # symmetric under Z flip, so points map directly.
    ops.append({
        "id": "hex_bore", "name": f"Hex bore {hex_af:g} mm across flats",
        "op_type": "extrude_cut",
        "sketch_plane": _face_plane(hex_origin, [0, 1, 0], [1, 0, 0]),
        "entities": [{"id": f"hex_bore_e{i}", "kind": "line",
                      "x1": hex_pts[i][0], "y1": hex_pts[i][1],
                      "x2": hex_pts[(i + 1) % 6][0],
                      "y2": hex_pts[(i + 1) % 6][1]} for i in range(6)],
        "constraints": [],
        "params": {"depth": round(length + 2.0, 3), "direction": "+",
                   "both": False}})
    feats.append({"id": "hex_bore", "feature_type": "hex_bore",
                  "source_view": "front", "explicit_or_inferred": "explicit",
                  "params": {"hex_across_flats_mm": hex_af,
                             "width_mm": hex_af, "depth_mm": length}})
    # Slits: horizontal, from hex vertex to outer surface, full length.
    for i, sgn in enumerate((1.0, -1.0)):
        x0 = hex_r - 0.5
        x1 = OD / 2.0 + 1.0
        origin = [sgn * 0.5 * (x0 + x1), 0.0, 0.0]
        ops.append({
            "id": f"slit_{i + 1}",
            "name": f"Clamp slit {slit_w:g} mm wide",
            "op_type": "extrude_cut",
            "sketch_plane": _face_plane(origin, [0, 0, 1], [1, 0, 0]),
            "entities": [{"id": f"slit_{i + 1}_e", "kind": "rect",
                          "cx": 0.0, "cy": 0.0, "w": round(x1 - x0, 3),
                          "h": round(length + 2.0, 3), "angle_deg": 0.0}],
            "constraints": [],
            "params": {"depth": slit_w, "direction": "+", "both": True}})
        feats.append({"id": f"slit_{i + 1}", "feature_type": "slit",
                      "source_view": "front",
                      "explicit_or_inferred": "explicit",
                      "params": {"width_mm": slit_w, "length_mm": length}})
    # Radial clearance holes through the top wall into the hex bore.
    for i, (across, along) in enumerate(clearance):
        yy = along - length / 2.0
        hid = f"hole_{i + 1}"
        ops.append(_circle_cut_op(
            hid, f"Clearance hole Ø{clear_dia:g} mm",
            [across, yy, flats / 2.0], [0, 0, -1], [1, 0, 0],
            clear_dia, flats / 2.0 + 1.0))
        feats.append({"id": hid, "feature_type": "through_hole",
                      "source_view": "top",
                      "explicit_or_inferred": "explicit",
                      "params": {"diameter_mm": clear_dia,
                                 "depth_mm": round(flats / 2.0 - hex_af / 2.0, 3),
                                 "axial_from_end_mm": round(along, 3),
                                 **({"spacing_mm": clear_spacing}
                                    if clear_spacing else {})}})
    # Clamp-screw positions: metadata only (diameters/depths undimmed).
    for i, (across, along, _dias) in enumerate(sorted(clamp)):
        feats.append({
            "id": f"clamp_screw_position_{i + 1}",
            "feature_type": "clamp_screw_position",
            "source_view": "top", "explicit_or_inferred": "explicit",
            "params": {"column_offset_mm": col_offset,
                       "column_spacing_mm": col_spacing,
                       "row_pitch_mm": row_pitch,
                       "first_row_from_end_mm": first_row,
                       "axial_from_end_mm": round(along, 3)}})

    spec = ParametricModelSpec(
        part_type="multiview_feature_graph",
        part_name=(f"Hex Shaft Coupler (Ø{OD:g}x{length:g} mm, "
                   f"flats {flats:g}, hex {hex_af:g} AF)"),
        units="mm", projection=projection,
        length=OD, width=length, height=flats,
        outer_diameter=OD, inner_diameter=hex_af,
        hole_pattern_type="none", hole_pattern_count=0,
        operations=ops,
        feature_graph={
            "source": "vector_pdf_hex_coupler",
            "revolve_axis": "Y",
            "revolve_segments": [{
                "x0": 0.0, "x1": length,
                "r_in": round(hex_af / 2.0, 3), "r_out": round(OD / 2.0, 3)}],
            "hex_bore": {"across_flats_mm": hex_af},
            "flat_to_flat_mm": flats, "slit_width_mm": slit_w,
        },
    )
    missing_info.extend(dict.fromkeys(notes))
    return spec, feats


def _snap_standard_radius(value: float) -> Tuple[float, bool]:
    """Snap a geometry-measured radius to a standard 0.5 mm grid value
    only when the measurement is within +/-0.1 mm of it; otherwise keep
    the measured value and report unsnapped (caller flags it)."""
    grid = round(value * 2.0) / 2.0
    if grid > 0 and abs(grid - value) <= 0.1:
        return grid, True
    return round(value, 3), False


def _arc_pts(cx: float, cy: float, r: float, a0: float, a1: float,
             n: int = 6) -> List[Tuple[float, float]]:
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n)))
            for i in range(n + 1)]


def _poly_line_entities(op_id: str,
                        poly: List[Tuple[float, float]]) -> List[Dict[str, Any]]:
    pts = _simplify_polygon(poly)
    return [{"id": f"{op_id}_e{i}", "kind": "line",
             "x1": round(pts[i][0], 3), "y1": round(pts[i][1], 3),
             "x2": round(pts[(i + 1) % len(pts)][0], 3),
             "y2": round(pts[(i + 1) % len(pts)][1], 3)}
            for i in range(len(pts))]


def _try_build_section_step_plate(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Section-step plate: plan profile + section step extrusion.

    Evidence required: a plan (top) view whose outer rectangle and
    C-shaped raised-pad contour (step face, notch back, arm inner
    edges, corner radii from straight-edge insets) are measurable at
    the calibrated scale and match the plan dimensions; a section
    elevation sharing the plan width whose total height and base
    thickness are dimensioned and whose hole/counterbore wall pairs
    match the diameter leader; plan circles assigned to the pad arms.
    Radii are snapped to a standard 0.5 mm grid only when the arc
    measurement is within +/-0.1 mm of it, otherwise flagged.
    """
    top = views_by_type.get("top")
    front = views_by_type.get("front")
    if not top or not front or front.get("view_type") != "section":
        return None
    leaders = [lc for lc in (parsed.get("leader_callouts") or [])
               if lc.get("kind") == "diameter"
               and isinstance(lc.get("value_mm"), (int, float))]
    # The same callout may be bound twice (leader + unarrowed binding);
    # distinct diameters are what disqualify this builder.
    if not leaders or len({round(float(lc["value_mm"]), 3)
                            for lc in leaders}) != 1:
        return None
    hole_dia = float(leaders[0]["value_mm"])
    hole_qty = max(int(lc.get("quantity") or 1) for lc in leaders)
    lin = parsed.get("linear_dims") or []

    def dims(view_type: str, axis: str) -> List[float]:
        return [float(d["value_mm"]) for d in lin
                if d.get("view_type") == view_type and d.get("axis") == axis
                and isinstance(d.get("value_mm"), (int, float))]

    # ---- plan outer rectangle from long straight edges -----------------
    segs = _view_segs_mm(top, mm_per_pt)
    view_h = top["h"] * mm_per_pt
    vert = [s for s in segs if abs(s[0] - s[2]) <= 0.25
            and abs(s[3] - s[1]) >= 0.45 * view_h]
    horiz = [s for s in segs if abs(s[1] - s[3]) <= 0.25
             and abs(s[2] - s[0]) >= 3.0]
    outer = None
    for a in vert:
        for b in vert:
            w_meas = abs(b[0] - a[0])
            if w_meas < 10.0:
                continue
            match = [d for d in dims("top", "H") if abs(d - w_meas) <= 0.4]
            if match and (outer is None or w_meas > outer[2]):
                outer = (min(a[0], b[0]), max(a[0], b[0]), match[0])
    if outer is None:
        return None
    x0, x1, plan_w = outer
    h_segs = [s for s in horiz if abs(s[2] - s[0]) >= 0.12 * plan_w
              and min(s[0], s[2]) >= x0 - 0.5
              and max(s[0], s[2]) <= x1 + 0.5]
    if not h_segs:
        return None
    y0 = min(s[1] for s in h_segs)
    y1 = max(s[1] for s in h_segs)
    plan_h_match = [d for d in dims("top", "V")
                    if abs(d - (y1 - y0)) <= 0.4]
    if not plan_h_match:
        return None
    plan_h = plan_h_match[0]

    # Interior verticals: notch back (long, centred) + step face pair.
    inner_v = [s for s in segs if abs(s[0] - s[2]) <= 0.25
               and x0 + 1.0 < s[0] < x1 - 1.0 and abs(s[3] - s[1]) >= 3.0]
    notch = None
    for s in inner_v:
        length = abs(s[3] - s[1])
        mid = 0.5 * (s[1] + s[3])
        if length >= 0.2 * plan_h and abs(mid - 0.5 * (y0 + y1)) <= 2.0 \
                and (s[0] - x0 < 0.35 * plan_w or x1 - s[0] < 0.35 * plan_w):
            notch = s
            break
    if notch is None:
        return None
    mirrored = (notch[0] - x0) > 0.5 * plan_w

    def lx(x: float) -> float:
        """Plan x -> local pad-at-left coordinate from the pad edge."""
        return (x1 - x) if mirrored else (x - x0)

    notch_x = lx(notch[0])
    step_cands: Dict[float, List[Tuple[float, ...]]] = {}
    for s in inner_v:
        sx = lx(s[0])
        if sx <= notch_x + 2.0 or sx >= 0.8 * plan_w:
            continue
        if abs(s[3] - s[1]) > 0.3 * plan_h:
            continue
        key = next((k for k in step_cands if abs(k - sx) <= 0.4), sx)
        step_cands.setdefault(key, []).append(s)
    step_x = None
    step_segs: List[Tuple[float, ...]] = []
    for sx, group in step_cands.items():
        lows = [s for s in group if min(s[1], s[3]) - y0 <= 0.2 * plan_h]
        highs = [s for s in group if y1 - max(s[1], s[3]) <= 0.2 * plan_h]
        if lows and highs:
            step_x, step_segs = sx, group
            break
    if step_x is None:
        return None
    # Arm inner edges: symmetric horizontal levels between notch & step.
    arm_w = None
    for s in horiz:
        level = min(s[1] - y0, y1 - s[1])
        if not (2.0 < level < 0.45 * plan_h):
            continue
        seg_lx = sorted((lx(s[0]), lx(s[2])))
        if seg_lx[0] >= notch_x - 0.5 and seg_lx[1] <= step_x + 0.5 \
                and abs(s[2] - s[0]) >= 3.0:
            arm_w = level
            break
    if arm_w is None:
        return None

    # Radii from straight-edge insets (arc tangent offsets).
    insets = []
    for s in vert:
        if abs(s[0] - x0) <= 0.4 or abs(s[0] - x1) <= 0.4:
            insets += [min(s[1], s[3]) - y0, y1 - max(s[1], s[3])]
    for s in h_segs:
        if abs(s[1] - y0) <= 0.4 or abs(s[1] - y1) <= 0.4:
            insets += [min(s[0], s[2]) - x0, x1 - max(s[0], s[2])]
    insets = [v for v in insets if 0.3 < v < 0.45 * min(plan_w, plan_h)]
    if len(insets) < 4:
        return None
    # Split outer edges contribute spurious large insets; the corner
    # radius is the densest inset cluster.
    cluster = max(( [v for v in insets if abs(v - c) <= 0.5]
                    for c in insets), key=len)
    if len(cluster) < 4:
        return None
    cluster.sort()
    r_out_meas = cluster[len(cluster) // 2]
    step_low = min(min(s[1], s[3]) for s in step_segs) - y0
    step_high = y1 - max(max(s[1], s[3]) for s in step_segs)
    r_pad_meas = 0.5 * (step_low + step_high)
    notch_inset = min(min(notch[1], notch[3]) - y0 - arm_w,
                      y1 - arm_w - max(notch[1], notch[3]))
    r_notch_meas = abs(notch_inset)
    radii = {}
    for name, meas in (("outer corner", r_out_meas),
                       ("step-face corner", r_pad_meas),
                       ("notch corner", r_notch_meas)):
        value, snapped = _snap_standard_radius(meas)
        radii[name] = value
        if not snapped:
            missing_info.append(
                f"Section-step plate {name} radius measured "
                f"{meas:.2f} mm at calibrated scale is not within "
                f"±0.1 mm of a standard radius — modeled at the "
                f"measured value; confirm before VERIFIED.")
    r_out, r_pad, r_notch = (radii["outer corner"],
                             radii["step-face corner"],
                             radii["notch corner"])
    if min(r_out, r_pad, r_notch) <= 0.2 \
            or step_x - r_pad <= notch_x + r_notch:
        return None

    # Snap pad levels to the 0.5 grid when measurement supports it.
    def snap_level(v: float) -> float:
        value, snapped = _snap_standard_radius(v)
        return value if snapped else round(v, 3)

    notch_x, step_x, arm_w = (snap_level(notch_x), snap_level(step_x),
                              snap_level(arm_w))

    # ---- section: heights + hole/counterbore wall pairs ----------------
    s_segs = _view_segs_mm(front, mm_per_pt)
    sec_h_meas = front["h"] * mm_per_pt
    total_match = [d for d in dims("section", "V")
                   if abs(d - sec_h_meas) <= 0.5]
    if not total_match:
        return None
    total_h = total_match[0]
    base_match = []
    for d in dims("section", "V"):
        if d >= total_h - 2.0:
            continue
        if any(abs(s[1] - s[3]) <= 0.25 and abs(s[1] - d) <= 0.4
               and abs(s[2] - s[0]) >= 0.25 * plan_w for s in s_segs):
            base_match.append(d)
    if not base_match:
        return None
    base_t = max(base_match)
    s_vert = [s for s in s_segs if abs(s[0] - s[2]) <= 0.25
              and abs(s[3] - s[1]) >= 3.0]
    hole_pair = cb_pair = None
    for a in s_vert:
        for b in s_vert:
            if b[0] - a[0] <= 1.0:
                continue
            width = b[0] - a[0]
            a_lo, a_hi = min(a[1], a[3]), max(a[1], a[3])
            b_lo, b_hi = min(b[1], b[3]), max(b[1], b[3])
            if abs(a_lo - b_lo) > 0.4 or abs(a_hi - b_hi) > 0.4:
                continue
            if abs(width - hole_dia) <= 0.4 and abs(a_hi - total_h) <= 0.6 \
                    and 0.5 < a_lo < base_t + 0.5:
                hole_pair = (a, b, a_lo)
            if width > hole_dia + 1.0 and a_lo <= 0.4 \
                    and 0.5 < a_hi < base_t + 0.5:
                cb_pair = (a, b, a_hi)
    if hole_pair is None or cb_pair is None:
        return None
    hole_cx_sec = 0.5 * (hole_pair[0][0] + hole_pair[1][0])
    cb_cx_sec = 0.5 * (cb_pair[0][0] + cb_pair[1][0])
    if abs(hole_cx_sec - cb_cx_sec) > 0.4 \
            or abs(hole_pair[2] - cb_pair[2]) > 0.4:
        return None
    cb_dia_meas = cb_pair[1][0] - cb_pair[0][0]
    cb_dia, cb_snapped = _snap_standard_radius(cb_dia_meas)
    cb_depth, cb_depth_snapped = _snap_standard_radius(cb_pair[2])
    if not (cb_snapped and cb_depth_snapped):
        missing_info.append(
            f"Section-step plate counterbore measured Ø{cb_dia_meas:.2f} "
            f"× {cb_pair[2]:.2f} mm deep in the section is not within "
            f"±0.1 mm of standard values — modeled at the measured "
            f"values; confirm before VERIFIED.")
    # Section step face must agree with the plan step face (either side).
    sec_step = [s[0] for s in s_vert
                if min(s[1], s[3]) <= base_t + 0.5
                and max(s[1], s[3]) >= total_h - 0.5
                and abs(s[0] - hole_pair[1][0]) > 1.0
                and s[0] > hole_cx_sec]
    if not sec_step or min(abs(v - step_x) for v in sec_step) > 0.75:
        return None

    # ---- plan circles assigned to pad arms ------------------------------
    circles = _view_circles_mm(top, mm_per_pt)
    holes = []
    for c in circles:
        if abs(c["diameter"] - hole_dia) > 0.4:
            continue
        # _view_circles_mm is rel. view bbox; segs share that origin.
        cx_local = (x1 - c["cx"]) if mirrored else (c["cx"] - x0)
        cy_local = c["cy"] - y0
        if cx_local >= step_x or not (
                cy_local <= arm_w or cy_local >= plan_h - arm_w):
            return None
        holes.append((cx_local, cy_local))
    if len(holes) != hole_qty or not holes:
        return None
    holes.sort(key=lambda p: p[1])

    # Unexplained paired edge lines in the base region (strip/pocket
    # edges whose depth the section, cut through the strip, cannot show).
    hole_levels = [min(hy, plan_h - hy) for _hx, hy in holes]
    strip_raw = sorted({
        round(min(s[1] - y0, y1 - s[1]), 2) for s in horiz
        if abs(s[2] - s[0]) >= 0.3 * plan_w
        and min(lx(s[0]), lx(s[2])) >= step_x - 0.5
        and min(s[1] - y0, y1 - s[1]) > 1.0
        and abs(min(s[1] - y0, y1 - s[1]) - arm_w) > 1.0
        and all(abs(min(s[1] - y0, y1 - s[1]) - hl) > 0.5
                for hl in hole_levels)})
    strip_levels: List[float] = []
    for v in strip_raw:
        if not strip_levels or v - strip_levels[-1] > 0.15:
            strip_levels.append(v)
    if strip_levels:
        missing_info.append(
            "Section-step plate base region has paired edge lines at "
            + ", ".join(f"{v:g}" for v in strip_levels)
            + " mm from the short ends running from the step face to "
            "the outer edge; the step/pocket depth behind those edges "
            "is not dimensioned and the section plane lies within the "
            "strip, so that underside step is not modeled — confirm "
            "its depth before VERIFIED.")

    # ---- solid: base slab + C pad boss + counterbored holes -------------
    def mx(x_local: float) -> float:
        return (plan_w / 2.0 - x_local) if mirrored else (x_local - plan_w / 2.0)

    base_poly: List[Tuple[float, float]] = []
    for cxr, cyr, a0 in ((r_out, r_out, 180), (plan_w - r_out, r_out, 270),
                         (plan_w - r_out, plan_h - r_out, 0),
                         (r_out, plan_h - r_out, 90)):
        base_poly += _arc_pts(cxr, cyr, r_out, a0, a0 + 90)
    base_poly = [(mx(x), y - plan_h / 2.0) for x, y in base_poly]
    pad_poly: List[Tuple[float, float]] = []
    pad_poly += _arc_pts(r_out, r_out, r_out, 180, 270)
    pad_poly += _arc_pts(step_x - r_pad, r_pad, r_pad, 270, 360)
    pad_poly += _arc_pts(step_x - r_notch, arm_w + r_notch, r_notch, 0, -90)
    pad_poly += _arc_pts(notch_x + r_notch, arm_w + r_notch, r_notch,
                         270, 180)
    pad_poly += _arc_pts(notch_x + r_notch, plan_h - arm_w - r_notch,
                         r_notch, 180, 90)
    pad_poly += _arc_pts(step_x - r_notch, plan_h - arm_w - r_notch,
                         r_notch, 270, 360)
    pad_poly += _arc_pts(step_x - r_pad, plan_h - r_pad, r_pad, 0, 90)
    pad_poly += _arc_pts(r_out, plan_h - r_out, r_out, 90, 180)
    pad_poly = [(mx(x), y - plan_h / 2.0) for x, y in pad_poly]

    ops: List[Dict[str, Any]] = [{
        "id": "step_pad", "name": f"Raised step pad {step_x:g} mm deep",
        "op_type": "extrude_boss",
        "sketch_plane": _face_plane([0, 0, base_t / 2.0], [0, 0, 1],
                                    [1, 0, 0]),
        "entities": _poly_line_entities("step_pad", pad_poly),
        "constraints": [],
        "params": {"depth": round(total_h - base_t, 3), "direction": "+",
                   "both": False}}]
    feats: List[Dict[str, Any]] = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": "top", "explicit_or_inferred": "explicit",
        "params": {"length_mm": plan_w, "width_mm": plan_h,
                   "height_mm": total_h, "thickness_mm": base_t,
                   "corner_radius_mm": r_out}},
        {"id": "step_pad", "feature_type": "boss", "source_view": "section",
         "explicit_or_inferred": "explicit",
         "params": {"length_mm": step_x, "width_mm": plan_h,
                    "height_mm": round(total_h - base_t, 3),
                    "notch_depth_mm": notch_x, "arm_width_mm": arm_w,
                    "step_corner_radius_mm": r_pad,
                    "notch_radius_mm": r_notch}}]
    for i, (hx_local, hy_local) in enumerate(holes):
        hx, hy = mx(hx_local), hy_local - plan_h / 2.0
        hid = f"hole_{i + 1}"
        ops.append(_circle_cut_op(
            hid, f"Hole Ø{hole_dia:g} mm", [hx, hy, -base_t / 2.0],
            [0, 0, 1], [1, 0, 0], hole_dia, total_h + 2.0))
        ops.append(_circle_cut_op(
            f"{hid}_counterbore",
            f"Counterbore Ø{cb_dia:g}×{cb_depth:g} mm",
            [hx, hy, -base_t / 2.0], [0, 0, 1], [1, 0, 0],
            cb_dia, cb_depth + 1.0))
        feats.append({
            "id": hid, "feature_type": "through_hole", "source_view": "top",
            "explicit_or_inferred": "explicit",
            "position_mm": [round(hx, 3), round(hy, 3), 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"diameter_mm": hole_dia, "depth_mm": total_h,
                       "x_from_left_mm": round(hx_local, 3),
                       "x_from_right_mm": round(plan_w - hx_local, 3),
                       "y_from_bottom_mm": round(hy_local, 3),
                       "y_from_top_mm": round(plan_h - hy_local, 3),
                       "counterbore_diameter_mm": cb_dia,
                       "counterbore_depth_mm": cb_depth}})
        feats.append({
            "id": f"{hid}_counterbore", "feature_type": "counterbore",
            "source_view": "section", "explicit_or_inferred": "explicit",
            "position_mm": [round(hx, 3), round(hy, 3), 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"diameter_mm": cb_dia, "depth_mm": cb_depth}})
    spec = ParametricModelSpec(
        part_type="custom_profile",
        part_name=(f"Section-Step Plate ({plan_w:g}×{plan_h:g}×"
                   f"{total_h:g} mm)"),
        units="mm", projection=projection,
        length=plan_w, width=plan_h, height=base_t,
        profile_polygon=[[round(x, 3), round(y, 3)] for x, y in base_poly],
        hole_pattern_type="none", hole_pattern_count=0,
        operations=ops,
        feature_graph={"source": "vector_pdf_section_step_plate",
                       "profile_plane": "XY", "profile_view": "top",
                       "total_height_mm": total_h,
                       "base_thickness_mm": base_t,
                       "step_face_mm": step_x,
                       "radii_mm": {"outer": r_out, "step": r_pad,
                                    "notch": r_notch}},
    )
    return spec, feats


def _try_build_sheet_metal_housing(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Bent sheet-metal housing from front panel + side depth views.

    Evidence required: gauge-stock thickness from the material note;
    a large front panel whose width/height match front dimensions and
    which carries many interior vent-slot/hole loops; a side view of
    matching height whose total depth and wall depth are dimensioned.
    The shell (back panel, four walls, front flange tabs) and the
    front-panel slots/holes are modeled; wall features that only
    section views would determine (wall holes, threaded inserts,
    countersinks, tab holes, bend radius) are flagged, never guessed.
    """
    front = views_by_type.get("front")
    side = views_by_type.get("side")
    if not front or not side or front.get("view_type") != "front":
        return None
    gauge = next((t for t in (parsed.get("thickness_evidence") or [])
                  if t.get("kind") == "gauge_stock"
                  and isinstance(t.get("value_mm"), (int, float))), None)
    if gauge is None:
        return None
    thick = float(gauge["value_mm"])
    lin = parsed.get("linear_dims") or []

    def dims(view_type: str, axis: str) -> List[float]:
        return [float(d["value_mm"]) for d in lin
                if d.get("view_type") == view_type and d.get("axis") == axis
                and isinstance(d.get("value_mm"), (int, float))]

    front_w_meas, front_h_meas = front["w"] * mm_per_pt, front["h"] * mm_per_pt
    width_match = [d for d in dims("front", "H")
                   if abs(d - front_w_meas) <= 0.6]
    height_match = [d for d in dims("front", "V")
                    if abs(d - front_h_meas) <= 0.6]
    side_w_meas, side_h_meas = side["w"] * mm_per_pt, side["h"] * mm_per_pt
    depth_match = [d for d in dims("side", "H")
                   if abs(d - side_w_meas) <= 0.6]
    if not width_match or not height_match or not depth_match:
        return None
    if abs(side_h_meas - front_h_meas) > 0.05 * front_h_meas:
        return None
    panel_w, total_h, total_depth = (width_match[0], height_match[0],
                                     depth_match[0])
    if min(panel_w, total_h, total_depth) < 50.0:
        return None
    # Wall depth: side dimension matching back-edge to wall-front face.
    s_segs = _view_segs_mm(side, mm_per_pt)
    wall_fronts = [s[0] for s in s_segs if abs(s[0] - s[2]) <= 0.25
                   and abs(s[3] - s[1]) >= 0.8 * side_h_meas
                   and 5.0 < s[0] < side_w_meas - 5.0]
    wall_depth = None
    for d in dims("side", "H"):
        if d >= total_depth - 5.0:
            continue
        if any(abs((side_w_meas - xf) - d) <= 0.75 for xf in wall_fronts):
            wall_depth = d
            break
    if wall_depth is None:
        return None
    # Front panel extent + flange-tab strips beyond it.
    f_segs = _view_segs_mm(front, mm_per_pt)
    panel_verts = [s for s in f_segs if abs(s[0] - s[2]) <= 0.25
                   and abs(s[3] - s[1]) >= 0.8 * front_h_meas]
    if not panel_verts:
        return None
    panel_y0 = min(min(s[1], s[3]) for s in panel_verts)
    panel_y1 = max(max(s[1], s[3]) for s in panel_verts)
    tab_segs = [s for s in f_segs if abs(s[1] - s[3]) <= 0.25
                and abs(s[2] - s[0]) >= 0.3 * panel_w
                and (s[1] < panel_y0 - 0.5 or s[1] > panel_y1 + 0.5)]
    if len(tab_segs) < 2:
        return None
    tab_x0 = min(min(s[0], s[2]) for s in tab_segs)
    tab_x1 = max(max(s[0], s[2]) for s in tab_segs)
    tab_w = round(tab_x1 - tab_x0, 3)
    tab_cx = 0.5 * (tab_x0 + tab_x1) - panel_w / 2.0
    panel_h = round(total_h - 2.0 * thick, 3)
    if panel_h <= 10.0 or tab_w <= 10.0:
        return None
    # Interior loops: vent slots + panel holes.
    profile = _extract_view_profile(front, mm_per_pt)
    if profile is None:
        return None
    slots, holes = [], []
    for loop in profile.get("loops") or []:
        pts = loop.get("polygon") or []
        if len(pts) < 4:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        w_loop, h_loop = max(xs) - min(xs), max(ys) - min(ys)
        cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        if min(w_loop, h_loop) >= 2.0 and max(w_loop, h_loop) >= 12.0 \
                and min(w_loop, h_loop) <= 8.0:
            slots.append((cx, cy, w_loop, h_loop))
        elif max(w_loop, h_loop) < 8.0 and min(w_loop, h_loop) >= 1.5 \
                and max(w_loop, h_loop) / min(w_loop, h_loop) <= 1.6:
            holes.append((cx, cy, 0.5 * (w_loop + h_loop)))
    if len(slots) < 8 or not holes:
        return None
    slot_w_meas = sorted(min(s[2], s[3]) for s in slots)[len(slots) // 2]
    slot_w = round(slot_w_meas, 3)
    for b in parsed.get("_bound_callouts") or []:
        if int(b.get("quantity") or 0) == len(slots) \
                and isinstance(b.get("value_mm"), (int, float)) \
                and abs(float(b["value_mm"]) - slot_w_meas) <= 0.35:
            slot_w = float(b["value_mm"])
            break
    hole_dia = round(sorted(h[2] for h in holes)[len(holes) // 2], 3)

    # ---- solid: back panel (XZ) + wall/tab bosses + panel cuts --------
    # Model axes: X panel width, Z height, Y depth (back panel at
    # y in [-thick, 0], walls/tabs extending +Y), matching the front
    # (X-Z) and side (Y-Z) drawing views.
    ops: List[Dict[str, Any]] = []
    feats: List[Dict[str, Any]] = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": "front", "explicit_or_inferred": "explicit",
        "params": {"length_mm": panel_w, "width_mm": total_depth,
                   "height_mm": total_h, "thickness_mm": thick,
                   "wall_depth_mm": wall_depth,
                   "tab_width_mm": tab_w}}]

    def boss(op_id: str, name: str, cx: float, cz: float, w: float,
             h: float, y0: float, depth: float) -> None:
        # Sketch plane normal +Y, x_dir +X => sketch y axis is -Z.
        ops.append({
            "id": op_id, "name": name, "op_type": "extrude_boss",
            "sketch_plane": _face_plane([0, y0, 0], [0, 1, 0], [1, 0, 0]),
            "entities": [{"id": f"{op_id}_e", "kind": "rect",
                          "cx": round(cx, 3), "cy": round(-cz, 3),
                          "w": round(w, 3), "h": round(h, 3),
                          "angle_deg": 0.0}],
            "constraints": [],
            "params": {"depth": round(depth, 3), "direction": "+",
                       "both": False}})
        feats.append({
            "id": op_id, "feature_type": "wall", "source_view": "side",
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": round(w, 3), "width_mm": round(h, 3),
                       "depth_mm": round(depth, 3),
                       "thickness_mm": thick}})

    for side_name, cx in (("left", -panel_w / 2.0 + thick / 2.0),
                          ("right", panel_w / 2.0 - thick / 2.0)):
        boss(f"wall_{side_name}", f"Side wall ({side_name})", cx, 0.0,
             thick, panel_h, -thick, wall_depth)
    for end_name, cz in (("bottom", -panel_h / 2.0 - thick / 2.0),
                         ("top", panel_h / 2.0 + thick / 2.0)):
        boss(f"wall_{end_name}", f"End wall ({end_name})", 0.0, cz,
             panel_w - 2.0 * thick, thick, -thick, wall_depth)
        boss(f"tab_{end_name}", f"Front flange tab ({end_name})",
             tab_cx, cz, tab_w, thick, wall_depth - thick,
             total_depth - wall_depth)
    for i, (cx, cy, w_loop, h_loop) in enumerate(slots):
        vertical = h_loop >= w_loop
        length = round(max(w_loop, h_loop), 3)
        hx, hz = cx - panel_w / 2.0, cy - front_h_meas / 2.0
        ops.append({
            "id": f"vent_slot_{i + 1}",
            "name": f"Vent slot {slot_w:g}×{length:g} mm",
            "op_type": "extrude_cut",
            "sketch_plane": _face_plane([0, -thick - 1.0, 0], [0, 1, 0],
                                        [1, 0, 0]),
            "entities": [{"id": f"vent_slot_{i + 1}_e", "kind": "slot",
                          "cx": round(hx, 3), "cy": round(-hz, 3),
                          "length": length, "width": slot_w,
                          "angle_deg": 90.0 if vertical else 0.0}],
            "constraints": [],
            "params": {"depth": round(thick + 2.0, 3), "direction": "+",
                       "both": False}})
        feats.append({
            "id": f"vent_slot_{i + 1}", "feature_type": "slot",
            "source_view": "front", "explicit_or_inferred": "explicit",
            "position_mm": [round(hx, 3), 0.0, round(hz, 3)],
            "orientation": [0.0, 1.0, 0.0],
            "params": {"width_mm": slot_w, "length_mm": length,
                       "depth_mm": thick,
                       "x_from_left_mm": round(cx, 3),
                       "x_from_right_mm": round(panel_w - cx, 3),
                       "y_from_bottom_mm": round(cy, 3),
                       "y_from_top_mm": round(front_h_meas - cy, 3)}})
    for i, (cx, cy, _dia) in enumerate(holes):
        hx, hz = cx - panel_w / 2.0, cy - front_h_meas / 2.0
        ops.append(_circle_cut_op(
            f"panel_hole_{i + 1}", f"Panel hole Ø{hole_dia:g} mm",
            [hx, -thick, hz], [0, 1, 0], [1, 0, 0], hole_dia,
            thick + 2.0))
        feats.append({
            "id": f"panel_hole_{i + 1}", "feature_type": "through_hole",
            "source_view": "front", "explicit_or_inferred": "explicit",
            "position_mm": [round(hx, 3), 0.0, round(hz, 3)],
            "orientation": [0.0, 1.0, 0.0],
            "params": {"diameter_mm": hole_dia, "depth_mm": thick,
                       "x_from_left_mm": round(cx, 3),
                       "x_from_right_mm": round(panel_w - cx, 3),
                       "y_from_bottom_mm": round(cy, 3),
                       "y_from_top_mm": round(front_h_meas - cy, 3)}})
    missing_info.append(
        "Sheet-metal housing wall features beyond the ingested "
        "front+side views (top/bottom/side wall holes, threaded "
        "inserts, panel-hole countersinks and flange-tab holes from "
        "the section views) are not determined — shell, tabs and "
        "front-panel slots/holes modeled only; confirm wall features "
        "before VERIFIED.")
    missing_info.append(
        f"Sheet-metal housing bend inside radius is not dimensioned "
        f"in the ingested views (stock {thick:g} mm from the material "
        f"note) — bends modeled sharp; confirm bend radius and seam-"
        f"weld corner construction before VERIFIED.")
    spec = ParametricModelSpec(
        part_type="custom_profile",
        part_name=(f"Sheet-Metal Housing ({panel_w:g}×{total_depth:g}×"
                   f"{total_h:g} mm)"),
        units="mm", projection=projection,
        length=panel_w, width=total_depth, height=thick,
        wall_thickness=max(0.5, thick),
        profile_polygon=[[-panel_w / 2.0, -panel_h / 2.0],
                         [panel_w / 2.0, -panel_h / 2.0],
                         [panel_w / 2.0, panel_h / 2.0],
                         [-panel_w / 2.0, panel_h / 2.0]],
        hole_pattern_type="none", hole_pattern_count=0,
        operations=ops,
        feature_graph={"source": "vector_pdf_sheet_metal_housing",
                       "profile_plane": "XZ", "profile_view": "front",
                       "total_height_mm": total_h,
                       "total_depth_mm": total_depth,
                       "wall_depth_mm": wall_depth,
                       "stock_thickness_mm": thick},
    )
    return spec, feats


def _profile_slice_intervals(poly, axis, value):
    """Intervals of the other axis where polygon crosses axis=value."""
    hits = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        if (a[axis] - value) * (b[axis] - value) < 0:
            t = (value - a[axis]) / (b[axis] - a[axis])
            hits.append(a[1 - axis] + t * (b[1 - axis] - a[1 - axis]))
    hits.sort()
    return [(hits[i], hits[i + 1]) for i in range(0, len(hits) - 1, 2)]


def _try_build_bent_profile_bracket(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Multi-bend sheet bracket: bent-strip profile extruded by width.

    Signature: stock thickness callout; a side/front profile whose
    polygon is a thin bent strip (area well under its bbox, HV level
    pairs one stock thickness apart); companion plan/elevation views
    sharing the profile extents, with an inner width dimension
    matching a companion level pair (the extrusion width, narrower
    than the overall width when a base flange wing extends past the
    strip).  Plan-view wing rectangles, evidenced face holes and
    base slots are modeled; anything else blocks by name/bound dim.
    """
    stock = [float(e["value_mm"])
             for e in (parsed.get("thickness_evidence") or [])
             if isinstance(e, dict)
             and isinstance(e.get("value_mm"), (int, float))]
    if len(set(stock)) != 1:
        return None
    t = stock[0]
    labels = _label_values(parsed)
    leaders = parsed.get("leader_callouts") or []
    for profile_type in ("side", "front"):
        view = views_by_type.get(profile_type)
        if view is None or "top" not in views_by_type:
            continue
        profile = _extract_view_profile(view, mm_per_pt)
        if profile is None:
            continue
        leg_a = _snap_to_label(view["w"] * mm_per_pt, labels, tol=0.4)
        leg_b = _snap_to_label(view["h"] * mm_per_pt, labels, tol=0.4)
        if profile["area"] > 0.4 * leg_a * leg_b:
            continue
        h_lvls, v_lvls = _view_hv_levels(view, mm_per_pt)
        level_pairs = sum(
            1 for lvls in (h_lvls, v_lvls)
            for i, a in enumerate(lvls) for b in lvls[i + 1:]
            if abs((b - a) - t) <= 0.35)
        if level_pairs < 2:
            continue
        # Plain two-leg L profiles belong to the generic L builder;
        # multi-bend strips have more HV levels (extra legs/bends).
        if len(h_lvls) + len(v_lvls) < 8:
            continue
        # Companion extents: overall width + extrusion width.
        top_view = views_by_type["top"]
        top_profile = _extract_view_profile(top_view, mm_per_pt)
        if top_profile is None:
            continue
        # Plan axes: one extent matches a profile extent (depth),
        # the other is the overall width.
        plan = [(top_profile["length"], top_profile["width"]),
                (top_view["w"] * mm_per_pt, top_view["h"] * mm_per_pt)]
        overall = None
        for a, b in plan:
            for major, minor in ((a, b), (b, a)):
                if abs(minor - leg_a) <= max(1.0, leg_a * 0.03) \
                        and major > t * 4:
                    overall = _snap_to_label(major, labels, tol=0.4)
        if overall is None:
            continue
        # Extrusion width: a linear dim matching a companion level
        # pair, narrower than overall, not a profile extent.
        width = None
        comp_levels = []
        for vt, cv in views_by_type.items():
            if vt == profile_type or vt not in ("top", "front", "side"):
                continue
            _hl, _vl = _view_hv_levels(cv, mm_per_pt)
            comp_levels += [_hl, _vl]
        for d in (parsed.get("linear_dims") or []):
            val = float(d["value_mm"])
            if not (0.5 * overall <= val < overall - 0.5):
                continue
            if any(abs(val - ext) <= 0.35 for ext in (leg_a, leg_b)):
                continue
            if any(abs((b - a) - val) <= 0.15
                   for lvls in comp_levels
                   for i, a in enumerate(lvls) for b in lvls[i + 1:]):
                width = round(val, 3)
                break
        if width is None:
            width = overall
        # Rescale profile polygon to exact extents.
        fx = leg_a / profile["length"]
        fy = leg_b / profile["width"]
        poly = [(round(x * fx, 3), round(y * fy, 3))
                for x, y in profile["polygon"]]
        notes: List[str] = []
        ops: List[Dict[str, Any]] = []
        features_meta: List[Dict[str, Any]] = [{
            "id": "outer_envelope", "feature_type": "outer_envelope",
            "source_view": profile_type, "explicit_or_inferred": "explicit",
            "params": {"length_mm": overall, "width_mm": leg_a,
                       "height_mm": leg_b, "thickness_mm": t,
                       "extrusion_width_mm": width},
        }]
        # Profile levels as modeled positions (bound dims dimension
        # bend/leg levels, e.g. inner height = leg_b - t).
        for i, lv in enumerate(sorted({round(y, 3) for _x, y in poly
                                       if 0.05 < y < leg_b - 0.05})):
            features_meta[0]["params"][f"profile_v_level_{i + 1}_mm"] = lv
        for i, lv in enumerate(sorted({round(x, 3) for x, _y in poly
                                       if 0.05 < x < leg_a - 0.05})):
            features_meta[0]["params"][f"profile_u_level_{i + 1}_mm"] = lv
        wall_x0 = (overall - width) / 2.0
        # Plan-view wings: plan bands wider than the extrusion width.
        wing_ops = 0
        _wing_rects = []
        if width < overall - 0.5:
            tpoly = top_profile["polygon"]
            # Plan u axis = overall width axis; find its orientation
            # by which plan extent matches overall.
            u_is_x = abs(top_profile["length"] - overall) \
                <= abs(top_profile["width"] - overall)
            v_levels = sorted({round(p[1] if u_is_x else p[0], 3)
                               for p in tpoly})
            for v0, v1 in zip(v_levels, v_levels[1:]):
                if v1 - v0 < 2.0:
                    continue
                vmid = 0.5 * (v0 + v1)
                intervals = _profile_slice_intervals(
                    tpoly, 1 if u_is_x else 0, vmid)
                if not intervals:
                    continue
                u0 = min(a for a, _b in intervals)
                u1 = max(b for _a, b in intervals)
                if u1 - u0 <= width + 1.0:
                    continue
                # Wing depth band in profile-u coordinates: plan v
                # axis is the profile depth axis.
                depth0, depth1 = v0, v1
                if abs((top_profile["width"] if u_is_x
                        else top_profile["length"]) - leg_a) > 1.0:
                    continue
                z_intervals = _profile_slice_intervals(
                    poly, 0, 0.5 * (depth0 + depth1))
                z_intervals = [(a, b) for a, b in z_intervals
                               if abs((b - a) - t) <= 0.6]
                if not z_intervals:
                    notes.append(
                        "Plan-view flange wing wider than the bent strip "
                        "has no matching stock-thickness profile segment "
                        "— confirm wing geometry before VERIFIED.")
                    continue
                z0, z1 = z_intervals[0]
                for wx0, wx1 in ((u0, wall_x0), (wall_x0 + width, u1)):
                    if wx1 - wx0 < 0.5:
                        continue
                    _wing_rects.append([wx0, wx1, depth0, depth1, z0, z1])
            # Merge adjacent bands with identical x/z spans.
            _merged = []
            for rect in sorted(_wing_rects, key=lambda r: (r[0], r[2])):
                if _merged and abs(rect[0] - _merged[-1][0]) <= 0.35 \
                        and abs(rect[1] - _merged[-1][1]) <= 0.35 \
                        and abs(rect[4] - _merged[-1][4]) <= 0.35 \
                        and abs(rect[5] - _merged[-1][5]) <= 0.35 \
                        and abs(rect[2] - _merged[-1][3]) <= 0.35:
                    _merged[-1][3] = rect[3]
                else:
                    _merged.append(list(rect))
            for wx0, wx1, depth0, depth1, z0, z1 in _merged:
                wing_ops += 1
                ops.append({
                    "id": f"flange_wing_{wing_ops}",
                    "name": "Base flange wing",
                    "op_type": "extrude_boss",
                    "sketch_plane": {
                        "kind": "plane", "plane": "XY",
                        "offset": round(z0 - leg_b / 2.0, 3),
                        "origin": [0, 0, round(z0 - leg_b / 2.0, 3)],
                        "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                    "entities": [{
                        "id": f"flange_wing_{wing_ops}_e", "kind": "rect",
                        "cx": round(0.5 * (wx0 + wx1) - overall / 2.0, 3),
                        "cy": round(0.5 * (depth0 + depth1) - leg_a / 2.0, 3),
                        "w": round(wx1 - wx0, 3),
                        "h": round(depth1 - depth0, 3)}],
                    "constraints": [],
                    "params": {"depth": round(z1 - z0, 3),
                               "direction": "+", "both": False},
                })
                features_meta.append({
                    "id": f"flange_wing_{wing_ops}",
                    "feature_type": "flange_wing", "source_view": "top",
                    "explicit_or_inferred": "explicit",
                    "params": {"width_mm": round(wx1 - wx0, 3),
                               "length_mm": round(depth1 - depth0, 3),
                               "thickness_mm": round(z1 - z0, 3),
                               "x_from_left_mm": round(wx0, 3),
                               "y_from_bottom_mm": round(depth0, 3)},
                })
        # Face holes: evidenced circles in the elevation companion
        # (front when profile is side), cut through the vertical
        # strip segment at that height.
        face_type = "front" if profile_type == "side" else "side"
        face_view = views_by_type.get(face_type)
        if face_view is not None:
            face_profile = _extract_view_profile(face_view, mm_per_pt)
            if face_profile is not None:
                hole_notes: List[str] = []
                holes = _assign_profile_circles(
                    face_profile, leaders, face_type, hole_notes,
                    note_counterbore=False,
                    evidence_texts=tuple(
                        str(r.get("text") if isinstance(r, dict) else r)
                        for r in (parsed.get("remaining_callouts") or [])),
                    thin_segs=_thin_segs_in_view(face_view, parsed,
                                                 mm_per_pt),
                    pcd_values=_bound_pcd_values(parsed))
                notes.extend(hole_notes)
                for hi, h in enumerate(holes):
                    # Face x aligns with overall width from the left
                    # edge; face y is profile v (height).
                    hx = h["cx"] + face_profile["origin"][0]
                    hz = h["cy"] + face_profile["origin"][1]
                    u_intervals = [(a, b) for a, b in
                                   _profile_slice_intervals(poly, 1, hz)
                                   if abs((b - a) - t) <= 0.6]
                    if not u_intervals:
                        notes.append(
                            f"Hole Ø{h['diameter']:g} mm at height "
                            f"{hz:g} mm has no stock-thickness strip "
                            "segment at that height — not cut.")
                        continue
                    u0, u1 = u_intervals[0]
                    hid = f"{face_type}_hole_{hi + 1}"
                    centre = [round(hx - overall / 2.0, 3),
                              round(u0 - leg_a / 2.0, 3),
                              round(hz - leg_b / 2.0, 3)]
                    ops.append(_circle_cut_op(
                        hid, f"Wall Hole Ø{h['diameter']:g} mm", centre,
                        (0.0, 1.0, 0.0), (1.0, 0.0, 0.0),
                        h["diameter"], (u1 - u0) + 2.0))
                    features_meta.append({
                        "id": hid, "feature_type": "through_hole",
                        "source_view": face_type,
                        "explicit_or_inferred": "explicit",
                        "params": {"diameter_mm": h["diameter"],
                                   "depth_mm": t,
                                   "x_from_left_mm": round(hx, 3),
                                   "y_from_bottom_mm": round(hz, 3)},
                    })
        # Base slots from the plan view (evidenced thin slots).
        for si, sl in enumerate(_detect_slots_with_thin(
                top_view, parsed, mm_per_pt)):
            cand = {**sl, "cx": round(sl["cx"] - top_profile["origin"][0], 3),
                    "cy": round(sl["cy"] - top_profile["origin"][1], 3)}
            if not _valid_interior_slot(cand, top_profile):
                continue
            u_is_x = abs(top_profile["length"] - overall) \
                <= abs(top_profile["width"] - overall)
            sx, sy = (cand["cx"], cand["cy"]) if u_is_x \
                else (cand["cy"], cand["cx"])
            z_intervals = [(a, b) for a, b in
                           _profile_slice_intervals(poly, 0, sy)
                           if abs((b - a) - t) <= 0.6]
            if not z_intervals:
                continue
            z0, z1 = z_intervals[0]
            sid = f"top_slot_{si + 1}"
            angle = cand["angle_deg"] if u_is_x else 90.0 - cand["angle_deg"]
            ops.append({
                "id": sid,
                "name": f"Base Slot {cand['width']:g}×{cand['length']:g} mm",
                "op_type": "extrude_cut",
                "sketch_plane": {"kind": "plane", "plane": "XY",
                                 "offset": round(z1 - leg_b / 2.0 + 1.0, 3),
                                 "origin": [0, 0,
                                            round(z1 - leg_b / 2.0 + 1.0, 3)],
                                 "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                "entities": [{"id": f"{sid}_e", "kind": "slot",
                              "cx": round(sx - overall / 2.0, 3),
                              "cy": round(sy - leg_a / 2.0, 3),
                              "length": cand["length"],
                              "width": cand["width"], "angle_deg": angle}],
                "constraints": [],
                "params": {"depth": round((z1 - z0) + 2.0, 3),
                           "direction": "-", "both": False},
            })
            features_meta.append({
                "id": sid, "feature_type": "slot", "source_view": "top",
                "explicit_or_inferred": "explicit",
                "params": {"length_mm": cand["length"],
                           "width_mm": cand["width"], "depth_mm": t,
                           "x_from_left_mm": round(sx, 3),
                           "y_from_bottom_mm": round(sy, 3)},
            })
        # Bend radii: small R leaders matching profile arc chains.
        for lc in leaders:
            if lc["kind"] != "fillet_radius":
                continue
            r_call = float(lc["value_mm"])
            if r_call > max(2.5 * t, 0.2 * min(leg_a, leg_b)):
                continue
            if any((_arc_chain_radius_deviation(chain, r_call) or 1.0) <= 0.15
                   for chain in _polygon_arc_chains(poly)):
                features_meta.append({
                    "id": f"bend_fillet_r{r_call:g}",
                    "feature_type": "fillet", "source_view": profile_type,
                    "explicit_or_inferred": "explicit",
                    "params": {"radius_mm": round(r_call, 3),
                               "outer_bend_radius_mm": round(r_call + t, 3)},
                })
                break
        missing_info.extend(dict.fromkeys(notes))
        spec = ParametricModelSpec(
            part_type="custom_profile",
            part_name=f"Bent Profile Bracket ({overall:g}×{leg_a:g}×"
                      f"{leg_b:g} mm, t={t:g})",
            units="mm", projection=projection,
            length=leg_a, width=leg_b, height=width,
            profile_polygon=[[round(x - leg_a / 2.0, 3),
                              round(y - leg_b / 2.0, 3)] for x, y in poly],
            hole_pattern_type="none", hole_pattern_count=0,
            operations=ops,
            feature_graph={"source": "vector_pdf_bent_profile_bracket",
                           "profile_plane": "YZ" if profile_type == "side"
                           else "XZ",
                           "profile_view": profile_type,
                           "thickness_mm": t,
                           "envelope_mm": [overall, leg_a, leg_b]},
        )
        return spec, features_meta
    return None


def _try_build_extrusion_profile(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Constant cross-section extrusion (aluminium profile class).

    Evidence, either:
    - three ortho views: one complex closed cross-section profile
      plus two companion elevations whose extents are (length x
      profile extent) and whose interior line levels are the
      profile's vertex levels projected along the extrusion; or
    - a single complex cross-section view plus an explicit stock/
      delivery length in text ("length 6000 mm"), which blocks as
      a cut-length confirmation rather than silently assuming the
      delivered stock length is the part length.
    The profile polygon (with its interior loops as voids and any
    centre circle as the through bore) is extruded by the length;
    nothing about the cross-section is invented.
    """
    ortho = [vt for vt in ("top", "front", "side") if vt in views_by_type]
    if not ortho:
        return None
    leaders = parsed.get("leader_callouts") or []
    texts = [str(r.get("text") if isinstance(r, dict) else r)
             for r in (parsed.get("remaining_callouts") or [])]
    texts += [str(b.get("text") or "")
              for b in (parsed.get("_bound_callouts") or [])]
    for vt in ortho:
        view = views_by_type[vt]
        profile = _extract_view_profile(view, mm_per_pt)
        if profile is None or profile.get("circular"):
            continue
        poly = profile["polygon"]
        length_u, width_v = profile["length"], profile["width"]
        if min(length_u, width_v) < 8.0 or len(poly) < 10:
            continue
        if not (0.20 <= profile["area"] / (length_u * width_v) <= 0.97):
            continue
        u_levels = sorted({round(p[0], 3) for p in poly})
        v_levels = sorted({round(p[1], 3) for p in poly})
        if len(u_levels) < 5 or len(v_levels) < 5:
            continue  # simple plate outline, not a cross-section
        notes: List[str] = []
        _slot_candidates: List[Dict[str, Any]] = []
        extr_len: Optional[float] = None
        evidence = ""
        snap_u, snap_v = length_u, width_v
        companions = [o for o in ortho if o != vt]
        if len(companions) == 2:
            matched = []
            for o in companions:
                ov = views_by_type[o]
                ow, oh = ov["w"] * mm_per_pt, ov["h"] * mm_per_pt
                # Minor axis of the companion is one profile axis:
                # its interior lines sit at that axis's levels.
                for major, minor, levels, ext in (
                        (ow, oh, u_levels, length_u),
                        (ow, oh, v_levels, width_v),
                        (oh, ow, u_levels, length_u),
                        (oh, ow, v_levels, width_v)):
                    if abs(minor - ext) <= max(0.8, ext * 0.04) \
                            and major >= 1.25 * max(length_u, width_v):
                        matched.append((o, ov, ow, oh, major, minor,
                                        levels))
                        break
            if len(matched) != 2:
                continue
            ls = [m[4] for m in matched]
            if abs(ls[0] - ls[1]) > max(0.8, ls[0] * 0.02):
                continue
            if {id(m[6]) for m in matched} != {id(u_levels), id(v_levels)}:
                continue
            unexplained = 0.0
            explained = 0.0
            _labels_ext = _label_values(parsed)
            for o, ov, ow, oh, major, minor, levels in matched:
                _axis = 1 if levels is v_levels else 0
                ext = width_v if levels is v_levels else length_u
                inset = max(0.0, (minor - ext) / 2.0)
                _horiz = abs(oh - minor) < 1e-6
                # Cluster long interior lines by level, unioning
                # intervals (duplicate strokes / interrupted spans).
                _clusters: List[Dict[str, Any]] = []
                for x1, y1, x2, y2 in _view_segs_mm(ov, mm_per_pt):
                    if _horiz and abs(y1 - y2) < 0.25 \
                            and abs(x2 - x1) >= 0.25 * major:
                        lv = 0.5 * (y1 + y2)
                        iv = (min(x1, x2), max(x1, x2))
                    elif not _horiz and abs(x1 - x2) < 0.25 \
                            and abs(y2 - y1) >= 0.25 * major:
                        lv = 0.5 * (x1 + x2)
                        iv = (min(y1, y2), max(y1, y2))
                    else:
                        continue
                    if lv <= 0.4 or lv >= minor - 0.4:
                        continue  # outline edge
                    _cl = next((c for c in _clusters
                                if abs(c["level"] - lv) <= 0.22), None)
                    if _cl is None:
                        _clusters.append({"level": lv, "intervals": [iv]})
                    else:
                        _cl["intervals"].append(iv)
                _lines = []
                for _cl in _clusters:
                    _ivs = sorted(_cl["intervals"])
                    _merged_iv: List[Tuple[float, float]] = []
                    for _a, _b in _ivs:
                        if _merged_iv and _a <= _merged_iv[-1][1] + 0.3:
                            _merged_iv[-1] = (_merged_iv[-1][0],
                                              max(_merged_iv[-1][1], _b))
                        else:
                            _merged_iv.append((_a, _b))
                    _span = sum(_b - _a for _a, _b in _merged_iv)
                    if _span >= 0.4 * major:
                        _lines.append({
                            "level": round(_cl["level"], 3),
                            "span": round(_span, 3),
                            "intervals": _merged_iv,
                            "major_extent": major})
                # Face spans along this profile axis: polygon edges
                # parallel to the axis (their midpoints are legitimate
                # centreline levels; symmetric pairs about them are
                # groove/hidden features).
                _face_spans = []
                for _i in range(len(poly)):
                    _p, _q = poly[_i], poly[(_i + 1) % len(poly)]
                    if abs(_p[1 - _axis] - _q[1 - _axis]) < 0.25 \
                            and abs(_p[_axis] - _q[_axis]) > 1.5:
                        _face_spans.append((min(_p[_axis], _q[_axis]),
                                            max(_p[_axis], _q[_axis])))
                _cls = classify_companion_interior_lines(
                    _lines, levels, minor, inset=inset,
                    label_values=_labels_ext, face_spans=_face_spans)
                # A groove pair is a narrow symmetric pair; a wide
                # symmetric pairing across a broad face is two
                # unrelated profile/centre lines.  Reclassify those
                # lines on their own evidence.
                _wide = [e for e in _cls["detected_unmodeled"]
                         if e["kind"] == "groove_pair"
                         and e["pair_spacing_mm"] > 2.5]
                if _wide:
                    _cls["detected_unmodeled"] = [
                        e for e in _cls["detected_unmodeled"]
                        if e not in _wide]
                    for _e in _wide:
                        _single = classify_companion_interior_lines(
                            [{k: _e[k] for k in
                              ("level", "span", "intervals",
                               "major_extent")}],
                            levels, minor, inset=inset,
                            label_values=_labels_ext,
                            face_spans=_face_spans)
                        for _k in _cls:
                            _cls[_k].extend(_single[_k])
                # Narrow groove pair the broad-face pairing may have
                # masked (groove edges also interrupted by a slot).
                _non_explained = (_cls["detected_unmodeled"]
                                  + _cls["unexplained"])
                for _i1 in range(len(_non_explained)):
                    for _i2 in range(_i1 + 1, len(_non_explained)):
                        _e1, _e2 = (_non_explained[_i1],
                                    _non_explained[_i2])
                        _spacing = abs(_e1["level"] - _e2["level"])
                        if not (0.2 < _spacing <= 2.5):
                            continue
                        _centre = 0.5 * (_e1["level"] + _e2["level"])
                        _face = next(
                            ((lo, hi) for lo, hi in _face_spans
                             if any(abs(_centre - _m) <= 0.25 for _m in
                                    (inset + 0.5 * (lo + hi),
                                     minor - inset - 0.5 * (lo + hi)))),
                            None)
                        if _face is None:
                            continue
                        if any(e["kind"] == "groove_pair"
                               and abs(e["level"] - _e1["level"]) <= 0.01
                               for e in _cls["detected_unmodeled"]):
                            continue
                        notes.append(
                            f"Groove/hidden feature in {o} companion "
                            f"elevation: symmetric line pair spacing "
                            f"{_spacing:g} mm about profile face centre "
                            f"(face {_face[0]:g}–{_face[1]:g} mm) — "
                            "groove depth/profile not dimensioned; "
                            "confirm before VERIFIED.")
                        _cls["unexplained"] = [
                            e for e in _cls["unexplained"]
                            if e not in (_e1, _e2)]
                explained += sum(e["span"] for e in _cls["explained"])
                unexplained += sum(e["span"]
                                   for e in _cls["unexplained"])
                unexplained += sum(e["span"]
                                   for e in _cls["detected_unmodeled"])
                # Orientation: direct vs mirrored profile mapping,
                # by explained-line agreement.
                _direct = sum(
                    1 for e in _cls["explained"]
                    if any(abs(e["level"] - (inset + pl)) <= 0.45
                           for pl in levels))
                _mirror = sum(
                    1 for e in _cls["explained"]
                    if any(abs(e["level"] - (minor - inset - pl)) <= 0.45
                           for pl in levels))
                for _det in _cls["detected_unmodeled"]:
                    if _det["kind"] == "groove_pair":
                        notes.append(
                            f"Groove/hidden feature in {o} companion "
                            f"elevation: symmetric line pair spacing "
                            f"{_det['pair_spacing_mm']:g} mm about profile "
                            f"face centre (face {_det['face_span'][0]:g}–"
                            f"{_det['face_span'][1]:g} mm) — groove depth/"
                            "profile not dimensioned; confirm before "
                            "VERIFIED.")
                    elif _det["kind"] == "dimensioned_notch_edge":
                        # Open slot in a profile strip: transverse
                        # lines at the gap ends running from a minor
                        # edge inward, depth = edge label, width =
                        # gap label.  Model only with that evidence;
                        # otherwise the detected blocker stands.
                        _ivs = sorted(_det["intervals"])
                        _gap = None
                        for _k in range(len(_ivs) - 1):
                            if abs((_ivs[_k + 1][0] - _ivs[_k][1])
                                   - _det["gap_label_mm"]) <= 0.35:
                                _gap = (_ivs[_k][1], _ivs[_k + 1][0])
                                break
                        _depth = float(_det["edge_label_mm"])
                        _width = float(_det["gap_label_mm"])
                        _edge_side = None
                        if _gap is not None:
                            for _side in (0.0, minor):
                                _ok = True
                                for _gx in _gap:
                                    _tivs = []
                                    for x1, y1, x2, y2 in \
                                            _view_segs_mm(ov, mm_per_pt):
                                        if _horiz:
                                            _along, _lvl1, _lvl2 = \
                                                0.5 * (x1 + x2), y1, y2
                                            _perp = abs(x1 - x2) < 0.25
                                        else:
                                            _along, _lvl1, _lvl2 = \
                                                0.5 * (y1 + y2), x1, x2
                                            _perp = abs(y1 - y2) < 0.25
                                        if _perp and abs(_along - _gx) <= 0.6:
                                            _tivs.append((min(_lvl1, _lvl2),
                                                          max(_lvl1, _lvl2)))
                                    _reach = 0.0
                                    for _ta, _tb in sorted(_tivs):
                                        if min(abs(_ta - _side),
                                               abs(_tb - _side)) <= 0.8 \
                                                or (_reach > 0 and min(
                                                    abs(_ta - _side),
                                                    abs(_tb - _side))
                                                    <= _reach + 0.8):
                                            _reach = max(
                                                _reach,
                                                abs(_ta - _side),
                                                abs(_tb - _side))
                                    if _reach < _depth - _width / 2.0 - 0.8:
                                        _ok = False
                                if _ok:
                                    _edge_side = _side
                                    break
                        if _gap is not None and _edge_side is not None:
                            _slot_candidates.append({
                                "axis": _axis, "view": o,
                                "gap": _gap, "width": _width,
                                "depth": _depth, "minor": minor,
                                "ext": ext, "inset": inset,
                                "edge_side": _edge_side,
                                "mirrored": _mirror > _direct})
                        else:
                            notes.append(
                                f"Dimensioned notch/slot in {o} companion "
                                f"elevation: {_det['evidence']} — slot "
                                "end/edge geometry not determined; "
                                "confirm before VERIFIED.")
                if _cls["unexplained"]:
                    _lvls = ", ".join(
                        f"{e['level']:g}" for e in _cls["unexplained"])
                    notes.append(
                        f"Companion {o} elevation interior line level(s) "
                        f"{_lvls} mm do not match cross-section profile "
                        "levels, face centrelines, a dimensioned notch "
                        "or a groove pair — confirm unmodeled feature "
                        "geometry before VERIFIED.")
            # Hidden/centre lines in companions need not sit at
            # profile levels; extent consistency + a complex
            # profile is the acceptance evidence, unexplained
            # lines block via the notes above.
            if explained <= 0 or unexplained > 1.5 * explained:
                continue
            extr_len = round(_snap_to_label(
                0.5 * (ls[0] + ls[1]), _label_values(parsed),
                tol=0.35), 3)
            for _o, _ov, _ow, _oh, _major, minor, levels in matched:
                if levels is u_levels:
                    snap_u = round(minor, 3)
                else:
                    snap_v = round(minor, 3)
            evidence = ("companion elevations "
                        + "/".join(m[0] for m in matched)
                        + " with profile-level interior lines")
        elif len(ortho) == 1:
            m = None
            for txt in texts:
                m = _re.search(
                    r"\blength\s*[:=]?\s*(\d[\d,]*(?:\.\d+)?)\s*mm\b",
                    txt, _re.I)
                if m:
                    break
            if not m:
                continue
            extr_len = float(m.group(1).replace(",", ""))
            if extr_len < 2.0 * max(length_u, width_v):
                continue
            evidence = f"stock/delivery length text '{m.group(0)}'"
            notes.append(
                f"Extrusion length {extr_len:g} mm taken from "
                "stock/delivery text, not a dimensioned view — "
                "confirm the cut part length before VERIFIED.")
            labels = _label_values(parsed) + [
                float(b["value_mm"])
                for b in (parsed.get("_bound_callouts") or [])
                if isinstance(b.get("value_mm"), (int, float))]
            snap_u = round(_snap_to_label(
                length_u, labels, tol=max(0.35, length_u * 0.02)), 3)
            snap_v = round(_snap_to_label(
                width_v, labels, tol=max(0.35, width_v * 0.02)), 3)
        else:
            continue
        if extr_len is None or extr_len < 2.0:
            continue
        fu = snap_u / length_u if length_u else 1.0
        fv = snap_v / width_v if width_v else 1.0
        poly_s = [(round(x * fu, 3), round(y * fv, 3)) for x, y in poly]
        holes = _assign_profile_circles(
            profile, leaders, vt, notes, note_counterbore=False,
            evidence_texts=tuple(texts),
            snap_values=tuple(
                float(b["value_mm"])
                for b in (parsed.get("_bound_callouts") or [])
                if isinstance(b.get("value_mm"), (int, float))),
            thin_segs=_thin_segs_in_view(view, parsed, mm_per_pt),
            pcd_values=_bound_pcd_values(parsed))
        for h in holes:
            _blocking_dias = _blocking_concentric_dias(h)
            if _blocking_dias:
                notes.append(
                    f"Concentric circle(s) Ø{', Ø'.join(f'{d:g}' for d in _blocking_dias)} mm "
                    f"around bore Ø{h['diameter']:g} mm in the {vt} "
                    "cross-section are not separate modeled voids — "
                    "confirm bore/step geometry before VERIFIED.")
            h["cx"] = round(h["cx"] * fu, 3)
            h["cy"] = round(h["cy"] * fv, 3)
        loops = []
        for lp in profile["loops"]:
            lxs = [p[0] for p in lp["polygon"]]
            lys = [p[1] for p in lp["polygon"]]
            if max(lxs) - min(lxs) < 1.0 or max(lys) - min(lys) < 1.0:
                continue
            loops.append([(round(x * fu, 3), round(y * fv, 3))
                          for x, y in lp["polygon"]])
        plane = _PROFILE_PLANE_FOR_VIEW[vt]
        perm = _PROFILE_PLANE_AXES[plane]
        env = _envelope_drawing_axes(perm, (snap_u, snap_v, extr_len))
        params: Dict[str, Any] = {
            "length_mm": env[0], "width_mm": env[1],
            "height_mm": env[2], "extrusion_length_mm": extr_len,
            "profile_u_mm": snap_u, "profile_v_mm": snap_v,
        }
        for i, xv in enumerate(u_levels):
            if 0.05 < xv * fu < snap_u - 0.05:
                params[f"u_level_{i + 1}_mm"] = round(xv * fu, 3)
        for i, yv in enumerate(v_levels):
            if 0.05 < yv * fv < snap_v - 0.05:
                params[f"v_level_{i + 1}_mm"] = round(yv * fv, 3)
        features_meta: List[Dict[str, Any]] = [{
            "id": "outer_envelope", "feature_type": "outer_envelope",
            "source_view": vt, "explicit_or_inferred": "explicit",
            "params": params,
        }]
        ops: List[Dict[str, Any]] = []
        holes_out: List[Dict[str, Any]] = []
        for hi, h in enumerate(holes):
            hid = f"hole_{hi + 1}"
            hx = round(h["cx"] - snap_u / 2.0, 3)
            hy = round(h["cy"] - snap_v / 2.0, 3)
            features_meta.append({
                "id": hid, "feature_type": "through_hole",
                "source_view": vt, "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": h["diameter"],
                           "depth_mm": extr_len,
                           "x_from_left_mm": h["cx"],
                           "y_from_bottom_mm": h["cy"]},
            })
            holes_out.append({
                "id": hid, "label": f"Bore Ø{h['diameter']:g} mm",
                "x": hx, "y": hy, "diameter": h["diameter"],
                "depth": None, "count": 1,
                "position_source": "vector_pdf_chain",
            })
            ops.append({
                "id": hid, "name": f"Bore Ø{h['diameter']:g} mm",
                "op_type": "extrude_cut",
                "sketch_plane": {"kind": "plane", "plane": "XY",
                                 "offset": round(extr_len / 2.0 + 2.0, 3),
                                 "origin": [0, 0,
                                            round(extr_len / 2.0 + 2.0, 3)],
                                 "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                "entities": [{"id": f"{hid}_c", "kind": "circle",
                              "cx": hx, "cy": hy,
                              "r": round(h["diameter"] / 2.0, 3)}],
                "constraints": [],
                "params": {"depth": extr_len + 4.0, "direction": "-",
                           "both": False},
            })
        # Dimensioned open slot(s) in a profile strip (base flange):
        # cut through the strip band only, semicircular inner end,
        # open at the profile edge.  Local frame: u=0, v=1, extr=2,
        # u/v centred, extrusion centred.
        for _si, _slot in enumerate(_slot_candidates):
            _axis = _slot["axis"]
            _snap_axis = snap_u if _axis == 0 else snap_v
            _snap_other = snap_v if _axis == 0 else snap_u
            _f_axis = _snap_axis / (length_u if _axis == 0 else width_v)
            # Profile-axis coordinate of the open edge and slot inner
            # end (unscaled profile coords, then scaled).
            _edge_prof = (_slot["ext"] if _slot["mirrored"]
                          else 0.0) if _slot["edge_side"] == 0.0 else \
                (0.0 if _slot["mirrored"] else _slot["ext"])
            _inward = -1.0 if _edge_prof > _slot["ext"] / 2.0 else 1.0
            _inner_prof = _edge_prof + _inward * _slot["depth"]
            _mid_prof = 0.5 * (_edge_prof + _inner_prof)
            _strip = [(a, b) for a, b in _profile_slice_intervals(
                poly, _axis, _mid_prof) if b - a > 0.5]
            if len(_strip) != 1:
                notes.append(
                    f"Dimensioned slot {_slot['width']:g}×"
                    f"{_slot['depth']:g} mm in {_slot['view']} companion "
                    "does not cut a single profile strip — confirm slot "
                    "geometry before VERIFIED.")
                continue
            _o0, _o1 = _strip[0]
            _f_other = _snap_other / (width_v if _axis == 0 else length_u)
            _o0c = _o0 * _f_other - _snap_other / 2.0
            _o1c = _o1 * _f_other - _snap_other / 2.0
            _edge_c = _edge_prof * _f_axis - _snap_axis / 2.0
            _inner_c = _inner_prof * _f_axis - _snap_axis / 2.0
            _slot_len = _slot["depth"] + _slot["width"]
            _centre_axis = 0.5 * (_inner_c + _edge_c) \
                - _inward * _slot["width"] / 4.0
            _gap_c = 0.5 * (_slot["gap"][0] + _slot["gap"][1]) \
                - extr_len / 2.0
            _normal = [0.0, 0.0, 0.0]
            _normal[1 - _axis] = 1.0
            _origin = [0.0, 0.0, 0.0]
            _origin[1 - _axis] = round(_o1c + 1.0, 3)
            _sid = f"base_slot_{_si + 1}"
            ops.append({
                "id": _sid,
                "name": f"Open Slot {_slot['width']:g}×{_slot['depth']:g} mm",
                "op_type": "extrude_cut",
                "sketch_plane": {"kind": "face", "plane": "XY",
                                 "offset": 0.0, "origin": _origin,
                                 "normal": _normal,
                                 "x_dir": [0.0, 0.0, 1.0]},
                "entities": [{"id": f"{_sid}_e", "kind": "slot",
                              "cx": round(_gap_c, 3),
                              "cy": round(_centre_axis, 3),
                              "length": round(_slot_len, 3),
                              "width": _slot["width"],
                              "angle_deg": 90.0}],
                "constraints": [],
                "params": {"depth": round((_o1c - _o0c) + 2.0, 3),
                           "direction": "-", "both": False},
            })
            features_meta.append({
                "id": _sid, "feature_type": "slot",
                "source_view": _slot["view"],
                "explicit_or_inferred": "explicit",
                "params": {"width_mm": _slot["width"],
                           "slot_width_mm": _slot["width"],
                           "depth_mm": round(_o1c - _o0c, 3),
                           "slot_depth_mm": _slot["depth"],
                           "length_mm": _slot["depth"],
                           "evidence": (
                               "dimensioned notch edge in companion "
                               "elevation; transverse slot sides from "
                               "the profile edge")},
            })
        signs = _axis_signs(perm, {0: 1, 1: 1})
        _plane2, _uv, trans = _profile_plane_frame(
            perm, signs, (0, 1), (0.0, 0.0, 0.0), extr_len,
            centred_normal=False)
        _reorient_ops_feats(ops, features_meta, perm, signs, trans)
        spec = ParametricModelSpec(
            part_type="custom_profile",
            part_name=(f"Extrusion Profile ({snap_u:g}×{snap_v:g} mm "
                       f"cross-section × {extr_len:g} mm)"),
            units="mm", projection=projection,
            length=snap_u, width=snap_v, height=extr_len,
            profile_polygon=[[round(x - snap_u / 2.0, 3),
                              round(y - snap_v / 2.0, 3)]
                             for x, y in poly_s],
            profile_holes=[[[round(x - snap_u / 2.0, 3),
                             round(y - snap_v / 2.0, 3)] for x, y in lp]
                           for lp in loops],
            hole_pattern_type="none", hole_pattern_count=0,
            holes=holes_out, operations=ops,
            feature_graph={"source": "vector_pdf_extrusion_profile",
                           "profile_plane": plane,
                           "profile_view": vt,
                           "extrusion_length_mm": extr_len,
                           "extrusion_evidence": evidence},
        )
        missing_info.extend(dict.fromkeys(notes))
        return spec, features_meta
    return None


def _try_build_single_elevation_turned(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Turned part from a single axial elevation/section.

    One front/side view whose closed profile fills the view, is
    symmetric about a drawn centreline, and steps through >=3
    outer radii: revolve the half-profile.  Outer radius per axial
    slice comes from the profile silhouette (taper ends kept);
    inner radius from symmetric interior line pairs (bore/step
    walls).  Thread/angle callouts that the revolve cannot model
    exactly block with precise questions.
    """
    ortho = [vt for vt in ("top", "front", "side") if vt in views_by_type]
    # Candidate: the sole ortho elevation, or a detail/section
    # stepped profile whose companion elevation no other builder
    # could pair (scale/axis relationship then blocks precisely).
    if len(ortho) == 1 and ortho[0] in ("front", "side") \
            and "section" not in views_by_type \
            and "detail" not in views_by_type:
        vt = ortho[0]
    elif "detail" in views_by_type:
        vt = "detail"
    elif "section" in views_by_type and len(ortho) <= 1:
        vt = "section"
    else:
        return None
    view = views_by_type[vt]
    is_detail = vt in ("detail", "section")
    profile = _extract_view_profile(view, mm_per_pt)
    if profile is None or profile.get("circular"):
        return None
    vw, vh = view["w"] * mm_per_pt, view["h"] * mm_per_pt
    if not is_detail and (profile["length"] < 0.92 * vw
                          or profile["width"] < 0.92 * vh):
        return None
    axial_horizontal = vw >= vh
    if is_detail:
        # Profile may cover only the finned/stepped middle; the
        # view extent is the axial length, end bands come from
        # centred line spans below.
        axial_len = vw if axial_horizontal else vh
        dia = vh if axial_horizontal else vw
    else:
        axial_len = profile["length"] if axial_horizontal \
            else profile["width"]
        dia = profile["width"] if axial_horizontal else profile["length"]
    if axial_len < 1.3 * dia or dia < 10.0:
        return None
    ox, oy = profile["origin"]
    poly = [(x + ox, y + oy) for x, y in profile["polygon"]]
    if is_detail:
        centre = vh / 2.0 if axial_horizontal else vw / 2.0
        a0 = 0.0
    else:
        centre = (oy + profile["width"] / 2.0) if axial_horizontal \
            else (ox + profile["length"] / 2.0)
        a0 = ox if axial_horizontal else oy

    def to_ar(x: float, y: float) -> Tuple[float, float]:
        return (x - a0, y - centre) if axial_horizontal \
            else (y - a0, x - centre)

    poly_ar = [to_ar(x, y) for x, y in poly]
    segs_ar = []
    for x1, y1, x2, y2 in _view_segs_mm(view, mm_per_pt):
        a1, r1 = to_ar(x1, y1)
        a2, r2 = to_ar(x2, y2)
        segs_ar.append((a1, r1, a2, r2))
    # Centreline may be dashed and/or thin-stroke: sum every axial
    # segment on the axis from both stroke classes.
    _thin_ar = []
    for x1, y1, x2, y2 in _thin_segs_in_view(view, parsed, mm_per_pt):
        a1, r1 = to_ar(x1, y1)
        a2, r2 = to_ar(x2, y2)
        _thin_ar.append((a1, r1, a2, r2))
    centre_span = sum(abs(a2 - a1) for a1, r1, a2, r2
                      in segs_ar + _thin_ar
                      if abs(r1) <= 0.4 and abs(r2) <= 0.4)
    if centre_span < 0.4 * axial_len:
        return None
    bounds = [0.0, axial_len]
    for a1, r1, a2, r2 in segs_ar:
        if abs(a1 - a2) < 0.25 and abs(r2 - r1) > 1.5 \
                and 0.75 < a1 < axial_len - 0.75:
            bounds.append(a1)
    bounds = [b for b in _cluster_vals(bounds, tol=0.35)
              if -0.05 <= b <= axial_len + 0.05]
    bounds = sorted({round(min(max(b, 0.0), axial_len), 3)
                     for b in bounds})
    if len(bounds) < 3 or len(bounds) > 60:
        return None

    def outer_r(a: float) -> Optional[Tuple[float, float]]:
        iv = [(lo, hi) for lo, hi in _profile_slice_intervals(poly_ar, 0, a)
              if hi - lo > 1.0]
        if not iv:
            return None
        return min(i[0] for i in iv), max(i[1] for i in iv)

    bands: List[Dict[str, Any]] = []
    sym_ok = 0.0
    sym_tot = 0.0
    lo_dom = 0.0
    hi_dom = 0.0
    for xa, xb in zip(bounds, bounds[1:]):
        if xb - xa < 0.4:
            continue
        mid = outer_r(0.5 * (xa + xb))
        if mid is None:
            # Centred line span at this axial slice (thread tip /
            # end face beyond the extracted profile).
            spans = []
            for a1, r1, a2, r2 in segs_ar:
                if abs(a1 - a2) < 0.25 and xa - 0.4 <= a1 <= xb + 0.4 \
                        and abs(0.5 * (r1 + r2)) <= 1.0 \
                        and abs(r2 - r1) > 1.0:
                    spans.append((min(r1, r2), max(r1, r2)))
            if not spans:
                continue
            mid = (min(sp[0] for sp in spans),
                   max(sp[1] for sp in spans))
        lo, hi = mid
        sym_tot += xb - xa
        if abs(lo + hi) <= 0.7:
            sym_ok += xb - xa
        # Half-section elevation: one side consistently carries
        # the full outer silhouette, the other the sectioned
        # inner boundary (never exceeding the outer side).
        if -lo >= hi - 0.7:
            lo_dom += xb - xa
        if hi >= -lo - 0.7:
            hi_dom += xb - xa
        r_out = round(max(-lo, hi) if abs(lo + hi) > 0.7
                      else 0.5 * (hi - lo), 3)
        ends = []
        for a in (xa + min(0.3, 0.1 * (xb - xa)),
                  xb - min(0.3, 0.1 * (xb - xa))):
            iv = outer_r(a)
            if iv and abs(iv[0] + iv[1]) > 0.7:
                ends.append(round(max(-iv[0], iv[1]), 3))
            elif iv:
                ends.append(round(0.5 * (iv[1] - iv[0]), 3))
            else:
                ends.append(r_out)
        pos, neg = [], []
        for a1, r1, a2, r2 in segs_ar:
            if abs(r1 - r2) > 0.25 or abs(r1) < 0.8:
                continue
            if min(a1, a2) <= xa + 0.4 and max(a1, a2) >= xb - 0.4 \
                    and abs(r1) < r_out - 0.8:
                (pos if r1 > 0 else neg).append(abs(r1))
        r_in = 0.0
        for c in sorted(set(round(v, 3) for v in pos)):
            if any(abs(v - c) <= 0.3 for v in neg):
                r_in = c
                break
        if r_in == 0.0 and abs(lo + hi) > 0.7:
            # Section-side inner boundary of the profile interval.
            inner = hi if -lo >= hi else -lo
            if 0.8 < inner < r_out - 0.8:
                r_in = round(inner, 3)
        band: Dict[str, Any] = {"x0": round(xa, 3), "x1": round(xb, 3),
                                "r_out": r_out, "r_in": r_in}
        if abs(ends[0] - ends[1]) > 0.15:
            band["r_out0"], band["r_out1"] = ends
        bands.append(band)
    if not bands or sym_tot <= 0 \
            or max(lo_dom, hi_dom) < 0.85 * sym_tot:
        return None
    half_section = sym_ok < 0.85 * sym_tot
    merged: List[Dict[str, Any]] = []
    for b in bands:
        if merged and abs(merged[-1]["x1"] - b["x0"]) <= 0.05 \
                and abs(merged[-1]["r_out"] - b["r_out"]) <= 0.06 \
                and abs(merged[-1]["r_in"] - b["r_in"]) <= 0.06 \
                and "r_out0" not in merged[-1] and "r_out0" not in b:
            merged[-1]["x1"] = b["x1"]
        else:
            merged.append(dict(b))
    radii = {round(b["r_out"], 2) for b in merged}
    if len(radii) < 3 or len(merged) > 40:
        return None
    max_od = round(2.0 * max(b["r_out"] for b in merged), 3)
    bore_d = round(2.0 * min((b["r_in"] for b in merged if b["r_in"] > 0),
                             default=0.0), 3)
    # Diagonal taper walls (cone bore / outer taper): a long
    # diagonal segment at a shallow angle to the axis, inside the
    # outer silhouette, is a modeled taper band with explicit
    # r_in0->r_in1 slope — not a staircase of step radii.  The
    # angle leader then reconciles via match_taper_angle.
    _angle_wants = [float(lc["value_mm"])
                    for lc in (parsed.get("leader_callouts") or [])
                    if lc.get("kind") == "angle"]
    for _a1, _r1, _a2, _r2 in segs_ar:
        _da, _dr = abs(_a2 - _a1), abs(_r2 - _r1)
        if _da < 8.0 or _dr < 0.8:
            continue
        _ang = math.degrees(math.atan2(_dr, _da))
        if not (2.0 <= _ang <= 20.0):
            continue
        if _r1 * _r2 <= 0:
            continue
        _lo_a, _hi_a = min(_a1, _a2), max(_a1, _a2)
        _r_lo = abs(_r1) if _a1 <= _a2 else abs(_r2)
        _r_hi = abs(_r2) if _a1 <= _a2 else abs(_r1)
        _mid = 0.5 * (_lo_a + _hi_a)
        _host = next((b for b in merged
                      if b["x0"] - 0.5 <= _mid <= b["x1"] + 0.5), None)
        if _host is None:
            continue
        _is_inner = 0.5 * (_r_lo + _r_hi) < _host["r_out"] - 1.0
        if not _is_inner:
            continue  # outer taper already in r_out0/r_out1 bands
        if _angle_wants and not any(
                abs(_ang - w) <= 1.0 or abs(2.0 * _ang - w) <= 1.0
                for w in _angle_wants):
            continue
        _new_bands: List[Dict[str, Any]] = []
        for b in merged:
            if b["x1"] <= _lo_a + 0.05 or b["x0"] >= _hi_a - 0.05:
                _new_bands.append(b)
                continue
            _cuts = sorted({b["x0"], b["x1"],
                            max(b["x0"], _lo_a), min(b["x1"], _hi_a)})
            for _xa, _xb in zip(_cuts, _cuts[1:]):
                if _xb - _xa < 0.05:
                    continue
                _nb = dict(b)
                _nb["x0"], _nb["x1"] = round(_xa, 3), round(_xb, 3)
                if _xa >= _lo_a - 0.05 and _xb <= _hi_a + 0.05:
                    def _r_at(_a, _lo=_lo_a, _hi=_hi_a,
                              _rl=_r_lo, _rh=_r_hi):
                        return round(_rl + (_rh - _rl)
                                     * (_a - _lo) / max(_hi - _lo, 1e-9), 3)
                    _nb["r_in0"] = _r_at(_xa)
                    _nb["r_in1"] = _r_at(_xb)
                    _nb["r_in"] = round(0.5 * (_nb["r_in0"]
                                               + _nb["r_in1"]), 3)
                _new_bands.append(_nb)
        merged = _new_bands
    bore_d = round(2.0 * min((b["r_in"] for b in merged if b["r_in"] > 0),
                             default=0.0), 3)
    notes: List[str] = []
    _detail_ev = [e for e in (parsed.get("detail_scale_evidence") or [])
                  if isinstance(e, dict)]
    _scale_determined = any(
        isinstance(e.get("relative_factor"), (int, float))
        and abs(float(e["relative_factor"]) - 1.0) <= 0.01
        for e in _detail_ev)
    _section_determined = any(e.get("kind") == "section"
                              for e in _detail_ev)
    if is_detail and not _scale_determined:
        notes.append(
            f"Stepped turned profile built from the {vt} view only; "
            "its scale/axis relationship to the companion elevation "
            "is not determined — confirm section scale/ratio and "
            "fin/bore dimensions before VERIFIED.")
    if half_section and not _section_determined:
        notes.append(
            f"Single {vt} elevation read as a half-section: outer "
            "radii from the full silhouette side, bore/step radii "
            "from the section side — confirm section interpretation "
            "before VERIFIED.")
    texts = [str(r.get("text") if isinstance(r, dict) else r)
             for r in (parsed.get("remaining_callouts") or [])]
    # Thread callouts (incl. P-pitch M<d>-P<pitch>): assign to a
    # modeled band at major/tap/depiction diameter when one exists;
    # depth/handedness are never guessed, so an assigned thread
    # still asks precisely about depth, and an unassigned one asks
    # about location + depth.  Designations go to
    # thread_unmodeled_questions so bound reconciliation does not
    # add a second generic blocker for the same callout.
    _thread_recs: List[Dict[str, Any]] = []
    _seen_desig = set()
    for _rec in (parsed.get("_bound_callouts") or []):
        if _rec.get("kind") == "thread_callout":
            _pt = _parse_thread_callout(_rec)
            if _pt and _pt["designation"] not in _seen_desig:
                _seen_desig.add(_pt["designation"])
                _thread_recs.append(_pt)
    for _txt in texts:
        for _m in _re.finditer(
                r"\bM\d+(?:\.\d+)?\s*(?:[xX]\s*|-\s*[Pp]\s*|[Pp]\s*)"
                r"\d+(?:\.\d+)?\b|\b\d+\s*/\s*\d+\s*-\s*\d+\b|#\d+\s*-\s*\d+\b",
                _txt):
            _pt = _parse_thread_callout({"text": _m.group(0)})
            if _pt and _pt["designation"] not in _seen_desig:
                _seen_desig.add(_pt["designation"])
                _thread_recs.append(_pt)
    thread_features_se: List[Dict[str, Any]] = []
    thread_questions_se: List[str] = []
    for _pt in _thread_recs:
        _major, _tap = _pt["major_mm"], _pt["tap_drill_mm"]
        _lo = (_tap - 0.4) if _tap is not None else _major - 0.15
        _ext = [b for b in merged if _lo <= 2.0 * b["r_out"] <= _major + 0.4]
        _intn = [b for b in merged
                 if b["r_in"] > 0 and _lo <= 2.0 * b["r_in"] <= _major + 0.4]
        # Dimensioned/confined thread extent: candidate bore bands
        # (thread_band_candidates) forming a contiguous chain from a
        # part end, confined by a step to a smaller bore, solid, or
        # through — depth is then determined by the elevation, not
        # guessed.  A counterbore-depth label at the opposite end
        # (band length + diameter both labelled) likewise proves
        # the end feature geometry.
        _cands = thread_band_candidates(merged, _major, _tap)
        _chain = None
        for _end, _ordered in (("start", sorted(merged, key=lambda b: b["x0"])),
                               ("far", sorted(merged, key=lambda b: -b["x1"]))):
            _expect = 0.0 if _end == "start" else axial_len
            _run = []
            for _b in _ordered:
                _touch = _b["x0"] if _end == "start" else _b["x1"]
                if abs(_touch - _expect) > 0.6 or not any(
                        abs(c["x0"] - _b["x0"]) <= 0.01
                        and abs(c["x1"] - _b["x1"]) <= 0.01
                        for c in _cands):
                    break
                _run.append(_b)
                _expect = _b["x1"] if _end == "start" else _b["x0"]
            if not _run:
                continue
            _rest = _ordered[len(_run):]
            if not _rest or float(_rest[0].get("r_in") or 0) * 2.0 < (_tap or _major) - 0.4:
                _chain = (_end, _run, not _rest)
                break
        if _chain is not None:
            _end, _run, _thru = _chain
            _a0 = min(b["x0"] for b in _run)
            _a1 = max(b["x1"] for b in _run)
            thread_features_se.append({
                "id": f"thread_{len(thread_features_se) + 1}",
                "feature_type": "thread",
                "source_view": vt, "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": _major,
                           "thread_major_mm": _major,
                           "thread_pitch_mm": _pt["pitch_mm"],
                           "tap_diameter_mm": _tap,
                           "axial_length_mm": round(_a1 - _a0, 3),
                           "axial_start_mm": _a0,
                           "axial_end_mm": _a1,
                           "end": _end,
                           "extent_evidence": (
                               "tap-diameter bore band chain from the "
                               f"{_end} end, "
                               + ("through the part" if _thru else
                                  "confined by the bore step"))},
                "note": (f"internal thread {_pt['designation']} at the "
                         f"{_end} end; tap bore Ø{2.0 * _run[0]['r_in']:g} mm "
                         f"modeled over axial {_a0:g}–{_a1:g} mm"
                         + (" (through)." if _thru else
                            " (extent confined by the bore step)."))})
            continue
        thread_questions_se.append(_pt["designation"])
        if _ext or _intn:
            _where = "external" if _ext else "internal"
            _band = (_ext or _intn)[0]
            _dia = 2.0 * (_band["r_out"] if _ext else _band["r_in"])
            thread_features_se.append({
                "id": f"thread_{len(thread_features_se) + 1}",
                "feature_type": "thread",
                "source_view": vt, "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": _major,
                           "thread_major_mm": _major,
                           "thread_pitch_mm": _pt["pitch_mm"],
                           "tap_diameter_mm": _tap,
                           "axial_length_mm": round(
                               _band["x1"] - _band["x0"], 3),
                           "axial_start_mm": _band["x0"],
                           "axial_end_mm": _band["x1"]},
                "note": (f"{_where} thread {_pt['designation']} "
                         f"assigned to the Ø{_dia:g} mm band at axial "
                         f"{_band['x0']:g}–{_band['x1']:g} mm; thread "
                         "form/depth not modeled.")})
            notes.append(
                f"Thread {_pt['designation']} in the single {vt} "
                f"elevation is assigned to the {_where} Ø{_dia:g} mm "
                f"band at axial {_band['x0']:g}–{_band['x1']:g} mm "
                f"(major Ø{_major:g} mm"
                + (f", tap Ø{_tap:g} mm" if _tap else "")
                + ") — confirm thread depth and handedness before "
                "VERIFIED; no depth has been guessed.")
        else:
            notes.append(
                f"Thread {_pt['designation']} in the single {vt} "
                f"elevation is not assigned to a modeled band "
                f"(major Ø{_major:g} mm"
                + (f", tap Ø{_tap:g} mm" if _tap else "")
                + ") — confirm threaded feature location, depth and "
                "handedness before VERIFIED; no depth has been "
                "guessed.")
    angle_params: Dict[str, Any] = {}
    for lc in parsed.get("leader_callouts") or []:
        if lc.get("kind") != "angle":
            continue
        want = float(lc["value_mm"])
        _taper = match_taper_angle(merged, want)
        if _taper["matched"]:
            _m = _taper["matched"][0]
            angle_params = {"angle_deg": want,
                            "taper_half_angle_deg": _m["half_angle_deg"],
                            "taper_convention": _m["convention"],
                            "taper_kind": _m["kind"]}
        else:
            _near = _taper.get("nearest")
            notes.append(
                f"Angle callout '{lc.get('raw_text')}' ({want:g}°) "
                "does not match a modeled taper in the single "
                f"{vt} elevation"
                + (f" (nearest modeled taper half-angle "
                   f"{_near['half_angle_deg']:g}°, included "
                   f"{_near['included_angle_deg']:g}°, axial "
                   f"{_near['x0']:g}–{_near['x1']:g} mm)" if _near else "")
                + " — confirm angled feature geometry before VERIFIED.")
    axis = "X" if (vt == "front" or (is_detail and axial_horizontal)) \
        else "Z" if is_detail else "Y"
    orient = {"X": [1.0, 0.0, 0.0], "Y": [0.0, 1.0, 0.0],
              "Z": [0.0, 0.0, 1.0]}[axis]
    if axis == "X":
        env = {"length_mm": round(axial_len, 3), "width_mm": max_od,
               "height_mm": max_od}
        spec_dims = (round(axial_len, 3), max_od, max_od)
    elif axis == "Z":
        env = {"length_mm": max_od, "width_mm": max_od,
               "height_mm": round(axial_len, 3)}
        spec_dims = (max_od, max_od, round(axial_len, 3))
    else:
        env = {"length_mm": max_od, "width_mm": round(axial_len, 3),
               "height_mm": max_od}
        spec_dims = (max_od, round(axial_len, 3), max_od)
    features_meta: List[Dict[str, Any]] = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": vt, "explicit_or_inferred": "explicit",
        "params": {**env, **angle_params},
    }]
    for i, b in enumerate(merged):
        features_meta.append({
            "id": f"step_{i + 1}", "feature_type": "stepped_segment",
            "source_view": vt, "explicit_or_inferred": "explicit",
            "params": {"outer_diameter_mm": round(2.0 * b["r_out"], 3),
                       "inner_diameter_mm": round(2.0 * b["r_in"], 3),
                       "length_mm": round(b["x1"] - b["x0"], 3),
                       "axial_length_mm": round(b["x1"] - b["x0"], 3),
                       "axial_start_mm": b["x0"],
                       "axial_end_mm": b["x1"]},
        })
    if bore_d > 0:
        features_meta.append({
            "id": "central_bore", "feature_type": "central_bore",
            "source_view": vt, "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": bore_d,
                       "depth_mm": round(axial_len, 3)},
        })
    features_meta.extend(thread_features_se)
    # Labelled counterbore at a part end: end band chain whose
    # bore diameter and axial length both match dimension labels.
    _labels_se = _label_values(parsed)
    for _end, _ordered in (("start", sorted(merged, key=lambda b: b["x0"])),
                           ("far", sorted(merged, key=lambda b: -b["x1"]))):
        if not _ordered or float(_ordered[0].get("r_in") or 0) <= 0:
            continue
        _dia_cb = 2.0 * float(_ordered[0]["r_in"])
        _run = []
        for _b in _ordered:
            if abs(2.0 * float(_b.get("r_in") or 0) - _dia_cb) > 0.15:
                break
            _run.append(_b)
        _len_cb = sum(b["x1"] - b["x0"] for b in _run)
        if _run and len(_run) < len(merged) and any(
                abs(_len_cb - v) <= 0.1 for v in _labels_se) and any(
                abs(_dia_cb - v) <= 0.35 for v in _labels_se):
            features_meta.append({
                "id": f"counterbore_{_end}",
                "feature_type": "counterbore",
                "source_view": vt, "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": round(_dia_cb, 3),
                           "depth_mm": round(_len_cb, 3),
                           "counterbore_depth_mm": round(_len_cb, 3),
                           "end": _end,
                           "depth_evidence": (
                               "end bore band length and diameter "
                               "both match dimension labels")}})
    spec = ParametricModelSpec(
        part_type="multiview_feature_graph",
        part_name=(f"Turned Profile (Ø{max_od:g}×{axial_len:g} mm, "
                   f"{len(merged)} steps, single {vt} elevation)"),
        units="mm", projection=projection,
        length=spec_dims[0], width=spec_dims[1], height=spec_dims[2],
        outer_diameter=max_od, inner_diameter=bore_d,
        hole_pattern_type="none", hole_pattern_count=0,
        operations=[],
        feature_graph={"source": "vector_pdf_single_elevation_turned",
                       "revolve_axis": axis,
                       "revolve_segments": merged,
                       **({"thread_unmodeled_questions":
                           thread_questions_se}
                          if thread_questions_se else {}),
                       "single_elevation_evidence": {
                           "view": vt,
                           "symmetric_fraction": round(sym_ok / sym_tot, 3),
                           "centreline_span_mm": round(centre_span, 3)}},
    )
    missing_info.extend(dict.fromkeys(notes))
    return spec, features_meta


# ---------------------------------------------------------------------------
# Phase 15 round 4: vector integration builders.
# Generic evidence signatures only; gates unchanged, never guess.
# ---------------------------------------------------------------------------

def _stock_thickness_value(parsed: Dict[str, Any]) -> Optional[float]:
    vals = sorted({round(float(e["value_mm"]), 3)
                   for e in (parsed.get("thickness_evidence") or [])
                   if isinstance(e, dict)
                   and isinstance(e.get("value_mm"), (int, float))
                   and float(e["value_mm"]) > 0})
    return vals[0] if len(vals) == 1 else None


def _try_build_ball_post_plate(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Triangular plate + ball post from face view + detail elevation.

    Signature: stock thickness evidence; face view with a long base
    edge, two symmetric diagonals and an arc centred on a post
    circle whose diameter is labelled; detail elevation with an
    edge-on plate strip one stock thickness thick, a centred post
    silhouette and a labelled total height.  The interior face line
    offset one stock thickness from the base edge is the edge-on
    strip face (interior_segment_diagnosis), explained by the
    modeled plate + post, never silently dropped.  Without the
    ball diameter / total height labels the post blocks precisely.
    """
    top = views_by_type.get("top")
    detail = views_by_type.get("detail")
    t = _stock_thickness_value(parsed)
    if top is None or detail is None or t is None:
        return None
    labels = _label_values(parsed)
    segs = _view_segs_mm(top, mm_per_pt)
    circles = _view_circles_mm(top, mm_per_pt)
    # Base edge: longest horizontal segment.
    horiz = [s for s in segs if abs(s[1] - s[3]) < 0.25
             and abs(s[2] - s[0]) > 20.0]
    if not horiz:
        return None
    base = max(horiz, key=lambda s: abs(s[2] - s[0]))
    base_y = 0.5 * (base[1] + base[3])
    base_x0, base_x1 = min(base[0], base[2]), max(base[0], base[2])
    plate_len = base_x1 - base_x0
    if not _dim_matches(plate_len, labels, tol=0.35):
        return None
    # Symmetric diagonals rising from near the base ends.
    diags = []
    for s in segs:
        dx, dy = s[2] - s[0], s[3] - s[1]
        if abs(dx) > 8.0 and abs(dy) > 8.0 \
                and 0.4 < abs(dy / dx) < 2.5:
            diags.append(s)
    left = [s for s in diags if min(s[0], s[2]) <= base_x0 + 2.0]
    right = [s for s in diags if max(s[0], s[2]) >= base_x1 - 2.0]
    if not left or not right:
        return None
    ldiag = max(left, key=lambda s: abs(s[3] - s[1]))
    rdiag = max(right, key=lambda s: abs(s[3] - s[1]))
    def _ends(s):
        pts = [(s[0], s[1]), (s[2], s[3])]
        return min(pts, key=lambda p: p[1]), max(pts, key=lambda p: p[1])
    l_lo, l_hi = _ends(ldiag)
    r_lo, r_hi = _ends(rdiag)
    if abs(l_hi[1] - r_hi[1]) > 1.0 or abs(l_lo[1] - r_lo[1]) > 1.0:
        return None
    cx_plate = 0.5 * (base_x0 + base_x1)
    # Post circle: labelled diameter, centred on plate centreline.
    post = None
    for c in circles:
        if abs(c["cx"] - cx_plate) <= 1.0 \
                and _dim_matches(c["diameter"], labels, tol=0.35) \
                and c["diameter"] > 2.0 * t:
            if post is None or c["diameter"] > post["diameter"]:
                post = c
    if post is None:
        return None
    ball_d = _snap_to_label(post["diameter"], labels, tol=0.35)
    # Detail elevation: edge-on strip pair + total height label.
    dsegs = _view_segs_mm(detail, mm_per_pt)
    strip_levels = sorted({
        round(0.5 * (s[1] + s[3]), 3) for s in dsegs
        if abs(s[1] - s[3]) < 0.25 and abs(s[2] - s[0]) >= 0.7 * plate_len})
    strip = next(((a, b) for a in strip_levels for b in strip_levels
                  if abs((b - a) - t) <= 0.15), None)
    if strip is None:
        return None
    label_h = next((v for v in labels
                    if t + ball_d < v < t + 3.0 * ball_d
                    and any(abs(d["value_mm"] - v) <= 0.01
                            and d.get("view_type") == "detail"
                            for d in (parsed.get("linear_dims") or []))),
                   None)
    notes: List[str] = []
    if label_h is None:
        notes.append(
            f"Ball post Ø{ball_d:g} mm on {t:g} mm plate: total "
            "height above the plate is not dimensioned — confirm "
            "ball-post height before VERIFIED; no height guessed.")
        total_h = t + ball_d
    else:
        # Datum of the height label from the drawn elevation: the
        # ball-top tangent level vs the two strip faces.  A label
        # matching face->ball-top (overall drawn = label + t) is a
        # post height above the plate face, not the overall height;
        # a label matching back->ball-top is the overall.  Neither
        # match keeps the overall reading but blocks precisely.
        face_y, back_y = strip[1], strip[0]
        tangent = [0.5 * (s[1] + s[3]) for s in dsegs
                   if abs(s[1] - s[3]) < 0.25
                   and abs(s[2] - s[0]) >= 0.8 * ball_d
                   and 0.5 * (s[1] + s[3]) > face_y + 0.5 * ball_d]
        total_h = label_h
        if tangent:
            top_y = max(tangent)
            drawn_face = top_y - face_y
            drawn_overall = top_y - back_y
            if abs(label_h - drawn_face) <= 0.35 \
                    and abs(label_h + t - drawn_overall) <= 0.35 \
                    and abs(label_h - drawn_overall) > 0.35:
                total_h = round(label_h + t, 3)
            elif abs(label_h - drawn_overall) > 0.35:
                notes.append(
                    f"Ball-post height label {label_h:g} mm matches "
                    f"neither the drawn plate-face-to-ball-top "
                    f"{drawn_face:.3f} mm nor the drawn overall "
                    f"{drawn_overall:.3f} mm — confirm the height "
                    "datum before VERIFIED.")
    # Face outline: base, side stubs, diagonals, arc about post centre.
    arc_r = math.hypot(l_hi[0] - post["cx"], l_hi[1] - post["cy"])
    poly = [(base_x0, base_y), (base_x1, base_y), r_lo, r_hi]
    a0 = math.atan2(r_hi[1] - post["cy"], r_hi[0] - post["cx"])
    a1 = math.atan2(l_hi[1] - post["cy"], l_hi[0] - post["cx"])
    if a1 < a0:
        a1 += 2.0 * math.pi
    for i in range(1, 16):
        ang = a0 + (a1 - a0) * i / 16.0
        poly.append((post["cx"] + arc_r * math.cos(ang),
                     post["cy"] + arc_r * math.sin(ang)))
    poly += [l_hi, l_lo]
    width = max(p[1] for p in poly) - base_y
    # Interior line diagnosis: long line offset t from base edge is
    # the edge-on strip face; record it as explained evidence.
    diag_evidence = None
    for s in segs:
        if abs(s[1] - s[3]) < 0.25 and abs(s[2] - s[0]) > 0.7 * plate_len:
            rel = (s[0] - base_x0, s[1] - base_y,
                   s[2] - base_x0, s[3] - base_y)
            d = interior_segment_diagnosis(
                rel, [(x - base_x0, y - base_y) for x, y in poly],
                label_values=labels)
            if d is not None and d.get("label_mm") is not None \
                    and abs(d["label_mm"] - t) <= 0.1:
                diag_evidence = d
                break
    holes = []
    for c in circles:
        if c is post or c["diameter"] < 2.0:
            continue
        if math.hypot(c["cx"] - post["cx"], c["cy"] - post["cy"]) <= 1.0:
            continue  # post centre mark / ball flat
        if not (base_x0 <= c["cx"] <= base_x1
                and base_y <= c["cy"] <= base_y + width):
            continue
        dia = _snap_to_label(c["diameter"], labels, tol=0.35)
        if not any(math.hypot(c["cx"] - h["cx"], c["cy"] - h["cy"]) <= 0.6
                   for h in holes):
            holes.append({"cx": c["cx"], "cy": c["cy"], "diameter": dia})
    ops: List[Dict[str, Any]] = []
    features_meta: List[Dict[str, Any]] = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": "top", "explicit_or_inferred": "explicit",
        "params": {"length_mm": round(plate_len, 3),
                   "width_mm": round(width, 3),
                   "height_mm": round(total_h, 3),
                   "thickness_mm": t,
                   "ball_diameter_mm": ball_d},
    }]
    for hi, h in enumerate(holes):
        hid = f"hole_{hi + 1}"
        hx = round(h["cx"] - cx_plate, 3)
        hy = round(h["cy"] - (base_y + width / 2.0), 3)
        ops.append(_circle_cut_op(
            hid, f"Hole Ø{h['diameter']:g} mm", [hx, hy, 0.0],
            (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), h["diameter"], t + 4.0))
        # _circle_cut_op sketch is centred on the hole; move origin
        # above the plate face.
        ops[-1]["sketch_plane"]["origin"] = [hx, hy, round(t / 2.0 + 2.0, 3)]
        ops[-1]["entities"][0]["cx"] = 0.0
        ops[-1]["entities"][0]["cy"] = 0.0
        ops[-1]["params"]["direction"] = "-"
        features_meta.append({
            "id": hid, "feature_type": "through_hole",
            "source_view": "top", "explicit_or_inferred": "explicit",
            "position_mm": [hx, hy, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"diameter_mm": h["diameter"], "depth_mm": t,
                       "x_from_left_mm": round(h["cx"] - base_x0, 3),
                       "y_from_bottom_mm": round(h["cy"] - base_y, 3)}})
    # Ball post: revolve collar + neck + ball arc about vertical axis
    # through the post centre.  Neck radii from detail silhouette
    # vertical/trapezoid lines either side of the post centre.
    post_cx_detail = None
    vert = [0.5 * (s[0] + s[2]) for s in dsegs
            if abs(s[0] - s[2]) < 0.25 and abs(s[3] - s[1]) > 1.5
            and min(s[1], s[3]) >= strip[1] - 0.3]
    if vert:
        post_cx_detail = 0.5 * (min(vert) + max(vert))
    collar_h = 0.0
    neck_r0 = ball_d / 2.0
    neck_r1 = ball_d * 0.32
    neck_top_z = total_h - t - ball_d * 0.65
    if post_cx_detail is not None:
        collar = [s for s in dsegs if abs(s[0] - s[2]) < 0.25
                  and abs(abs(0.5 * (s[0] + s[2]) - post_cx_detail)
                          - ball_d / 2.0) <= 0.4
                  and abs(min(s[1], s[3]) - strip[1]) <= 0.5
                  and abs(s[3] - s[1]) < ball_d]
        if collar:
            collar_h = round(max(max(s[1], s[3]) for s in collar)
                             - strip[1], 3)
        trap = [s for s in dsegs
                if abs(s[2] - s[0]) > 0.5 and abs(s[3] - s[1]) > 3.0
                and min(s[1], s[3]) >= strip[1] + collar_h - 0.3]
        if trap:
            radii = [abs(x - post_cx_detail) for s in trap
                     for x in (s[0], s[2])]
            neck_r0 = round(max(radii), 3)
            neck_r1 = round(min(radii), 3)
            neck_top_z = round(max(max(s[1], s[3]) for s in trap)
                               - strip[1], 3)
    ball_r = ball_d / 2.0
    ball_cz = total_h - t - ball_r
    # Sketch plane XZ through post centre: x_dir X, normal Y,
    # sketch y = -Z.  Profile (r, z) above plate top face.
    px = round(post["cx"] - cx_plate, 3)
    py = round(post["cy"] - (base_y + width / 2.0), 3)
    z0 = t / 2.0
    # Arc start must lie on the ball circle (neck tangent point),
    # otherwise a 3-point arc through an interior point bulges.
    _arc_start_z = ball_cz - math.sqrt(max(ball_r ** 2 - neck_r1 ** 2, 0.0))
    prof_pts = [(0.0, 0.0), (ball_r, 0.0), (ball_r, collar_h),
                (neck_r0, collar_h), (neck_r1, _arc_start_z)]
    neck_top_z = _arc_start_z
    entities = []
    for i, (r1, zz1) in enumerate(prof_pts):
        r2, zz2 = prof_pts[(i + 1) % len(prof_pts)] if i + 1 < len(prof_pts) else (0.0, total_h - t)
        if i + 1 < len(prof_pts):
            entities.append({"id": f"ball_post_l{i}", "kind": "line",
                             "x1": r1, "y1": round(-(z0 + zz1), 3),
                             "x2": r2, "y2": round(-(z0 + zz2), 3)})
    entities.append({"id": "ball_post_arc", "kind": "arc",
                     "x1": neck_r1, "y1": round(-(z0 + neck_top_z), 3),
                     "xm": ball_r, "ym": round(-(z0 + ball_cz), 3),
                     "x2": 0.0, "y2": round(-(z0 + total_h - t), 3)})
    entities.append({"id": "ball_post_axis", "kind": "line",
                     "x1": 0.0, "y1": round(-(z0 + total_h - t), 3),
                     "x2": 0.0, "y2": round(-z0, 3)})
    ops.append({
        "id": "ball_post", "name": f"Ball Post Ø{ball_d:g} mm",
        "op_type": "revolve_boss",
        "sketch_plane": _face_plane([px, py, 0.0], (0.0, 1.0, 0.0),
                                    (1.0, 0.0, 0.0)),
        "entities": entities, "constraints": [],
        "params": {"revolve_axis": "Y", "angle_deg": 360.0},
    })
    features_meta.append({
        "id": "ball_post", "feature_type": "ball_post",
        "source_view": "detail", "explicit_or_inferred": "explicit",
        "params": {"diameter_mm": ball_d,
                   "ball_diameter_mm": ball_d,
                   "height_mm": round(total_h, 3),
                   "post_height_mm": round(total_h - t, 3),
                   "collar_height_mm": collar_h,
                   "neck_radius_mm": neck_r1,
                   "x_from_left_mm": round(post["cx"] - base_x0, 3),
                   "y_from_bottom_mm": round(post["cy"] - base_y, 3),
                   **({"interior_segment_diagnosis": diag_evidence}
                      if diag_evidence else {})}})
    spec = ParametricModelSpec(
        part_type="custom_profile",
        part_name=(f"Ball Post Plate ({plate_len:g}×{width:g}×{t:g} mm, "
                   f"ball Ø{ball_d:g} mm)"),
        units="mm", projection=projection,
        length=round(plate_len, 3), width=round(width, 3),
        height=t, hole_pattern_type="none", hole_pattern_count=0,
        profile_polygon=[[round(x - cx_plate, 3),
                          round(y - (base_y + width / 2.0), 3)]
                         for x, y in poly],
        operations=ops,
        feature_graph={"source": "vector_pdf_ball_post_plate",
                       "profile_plane": "XY", "profile_view": "top",
                       "thickness_mm": t,
                       "total_height_mm": round(total_h, 3)},
    )
    missing_info.extend(dict.fromkeys(notes))
    return spec, features_meta


def _try_build_bent_face_profile(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Bent sheet face profile + companion strip flanges/tabs.

    Signature: stock thickness evidence; a face profile (top/front)
    with holes and interior bend lines; a side companion sharing
    the face height whose strip profile has horizontal flange
    bands one stock thickness thick extending in depth.  Flange/
    tab widths come from the face bend-line spans at the matching
    heights; depth from the companion extent.  Interior bend lines
    are thereby explained, not dropped.
    """
    face_type = "top" if "top" in views_by_type else "front"
    face = views_by_type.get(face_type)
    side = views_by_type.get("side")
    t = _stock_thickness_value(parsed)
    if face is None or side is None or t is None:
        return None
    profile = _extract_view_profile(face, mm_per_pt)
    if profile is None or profile.get("circular"):
        return None
    length, width = profile["length"], profile["width"]
    side_w, side_h = side["w"] * mm_per_pt, side["h"] * mm_per_pt
    if abs(side_h - width) > max(1.5, width * 0.03):
        return None
    if not (t * 3.0 < side_w < width):
        return None
    # Companion flange bands: horizontal strip segments thickness t
    # extending in depth, at heights measured from the face bottom.
    ssegs = _view_segs_mm(side, mm_per_pt)
    bands = []
    # Web strip: vertical lines near one depth edge.
    web_xs = sorted({round(0.5 * (s[0] + s[2]), 3) for s in ssegs
                     if abs(s[0] - s[2]) < 0.25
                     and abs(s[3] - s[1]) > 0.4 * side_h})
    if len(web_xs) < 2 or abs((web_xs[-1] - web_xs[-2]) - t) > 0.6:
        return None
    depth = round(web_xs[-2], 3)  # flange reach from web front face
    if depth < 3.0 * t:
        return None
    h_levels = sorted({round(0.5 * (s[1] + s[3]), 3) for s in ssegs
                       if abs(s[1] - s[3]) < 0.25
                       and abs(s[2] - s[0]) > 0.5 * depth})
    for a in h_levels:
        for b in h_levels:
            if abs((b - a) - t) <= 0.35 and b <= width + 0.5:
                if not any(abs(a - x[0]) <= 0.4 for x in bands):
                    bands.append((a, b))
    bands = sorted(bands)
    if not bands:
        return None
    # Face bend lines: long horizontal interior lines; flange width
    # spans are the line spans near each band height.
    ox, oy = profile["origin"]
    bend_lines = []
    for s in _view_segs_mm(face, mm_per_pt):
        if abs(s[1] - s[3]) < 0.25 and abs(s[2] - s[0]) > 5.0:
            bend_lines.append((round(0.5 * (s[1] + s[3]) - oy, 3),
                               round(min(s[0], s[2]) - ox, 3),
                               round(max(s[0], s[2]) - ox, 3)))
    notes: List[str] = []
    flanges = []
    for a, b in bands:
        spans = [(x0, x1) for y, x0, x1 in bend_lines
                 if abs(y - a) <= 4.5 or abs(y - b) <= 4.5]
        # Widest span set at one bend level = flange/tab widths.
        by_level: Dict[float, List[Tuple[float, float]]] = {}
        for y, x0, x1 in bend_lines:
            if abs(y - a) <= 4.5 or abs(y - b) <= 4.5:
                by_level.setdefault(y, []).append((x0, x1))
        if not by_level:
            notes.append(
                f"Bent flange band at height {a:g}–{b:g} mm in side "
                "companion has no matching face bend line — flange "
                "width not determined; confirm before VERIFIED.")
            continue
        level = max(by_level, key=lambda y: sum(
            x1 - x0 for x0, x1 in by_level[y]))
        for x0, x1 in sorted(by_level[level]):
            if x1 - x0 > 3.0:
                flanges.append({"x0": x0, "x1": x1, "z0": a, "z1": b,
                                "bend_level": level})
    if not flanges:
        return None
    leaders = parsed.get("leader_callouts") or []
    hole_notes: List[str] = []
    holes = _assign_profile_circles(
        profile, leaders, face_type, hole_notes,
        note_counterbore=False,
        evidence_texts=tuple(
            str(r.get("text") if isinstance(r, dict) else r)
            for r in (parsed.get("remaining_callouts") or [])),
        thin_segs=_thin_segs_in_view(face, parsed, mm_per_pt),
        pcd_values=_bound_pcd_values(parsed))
    notes.extend(hole_notes)
    ops: List[Dict[str, Any]] = []
    features_meta: List[Dict[str, Any]] = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": face_type, "explicit_or_inferred": "explicit",
        "params": {"length_mm": round(length, 3),
                   "width_mm": round(side_w, 3),
                   "height_mm": round(width, 3),
                   "thickness_mm": t,
                   "flange_depth_mm": depth},
    }]
    for i, lv in enumerate(sorted({round(p[1], 3)
                                   for p in profile["polygon"]
                                   if 0.05 < p[1] < width - 0.05})):
        features_meta[0]["params"][f"profile_v_level_{i + 1}_mm"] = lv
    for fi, fl in enumerate(flanges):
        fid = f"bent_flange_{fi + 1}"
        # Boss in XY sketch at flange bottom height (centred Z),
        # extending forward (+Y) from the web front face (Y=0).
        ops.append({
            "id": fid, "name": "Bent Flange/Tab",
            "op_type": "extrude_boss",
            "sketch_plane": _face_plane(
                [0.0, 0.0, round(fl["z0"] - width / 2.0, 3)],
                (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            "entities": [{"id": f"{fid}_e", "kind": "rect",
                          "cx": round(0.5 * (fl["x0"] + fl["x1"])
                                      - length / 2.0, 3),
                          "cy": round(depth / 2.0, 3),
                          "w": round(fl["x1"] - fl["x0"], 3),
                          "h": depth}],
            "constraints": [],
            "params": {"depth": round(fl["z1"] - fl["z0"], 3),
                       "direction": "+", "both": False},
        })
        features_meta.append({
            "id": fid, "feature_type": "bent_flange",
            "source_view": "side", "explicit_or_inferred": "explicit",
            "params": {"width_mm": round(fl["x1"] - fl["x0"], 3),
                       "depth_mm": depth,
                       "thickness_mm": t,
                       "height_mm": round(fl["z1"] - fl["z0"], 3),
                       "z_from_bottom_mm": fl["z0"],
                       "bend_level_mm": fl["bend_level"]}})
    for hi, h in enumerate(holes):
        hid = f"hole_{hi + 1}"
        hx = round(h["cx"] - length / 2.0, 3)
        hz = round(h["cy"] - width / 2.0, 3)
        origin = [hx, 2.0, hz]
        normal, x_dir = (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)
        sx, sy = _sketch_xy([hx, 0.0, hz], origin, normal, x_dir)
        ops.append({
            "id": hid, "name": f"Hole Ø{h['diameter']:g} mm",
            "op_type": "extrude_cut",
            "sketch_plane": _face_plane(origin, normal, x_dir),
            "entities": [{"id": f"{hid}_c", "kind": "circle",
                          "cx": sx, "cy": sy,
                          "r": round(h["diameter"] / 2.0, 3)}],
            "constraints": [],
            "params": {"depth": t + 4.0, "direction": "-",
                       "both": False},
        })
        features_meta.append({
            "id": hid, "feature_type": "through_hole",
            "source_view": face_type, "explicit_or_inferred": "explicit",
            "position_mm": [hx, 0.0, hz],
            "orientation": [0.0, 1.0, 0.0],
            "params": {"diameter_mm": h["diameter"], "depth_mm": t,
                       "x_from_left_mm": h["cx"],
                       "y_from_bottom_mm": h["cy"]}})
    spec = ParametricModelSpec(
        part_type="custom_profile",
        part_name=(f"Bent Face Profile ({length:g}×{width:g} mm, "
                   f"t={t:g}, depth {side_w:g})"),
        units="mm", projection=projection,
        length=round(length, 3), width=round(width, 3), height=t,
        hole_pattern_type="none", hole_pattern_count=0,
        profile_polygon=[[round(x - length / 2.0, 3),
                          round(y - width / 2.0, 3)]
                         for x, y in profile["polygon"]],
        operations=ops,
        feature_graph={"source": "vector_pdf_bent_face_profile",
                       "profile_plane": "XZ", "profile_view": face_type,
                       "thickness_mm": t,
                       "envelope_mm": [round(length, 3),
                                       round(side_w, 3),
                                       round(width, 3)]},
    )
    missing_info.extend(dict.fromkeys(notes))
    return spec, features_meta


def _try_build_flanged_slotted_bushing(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Flanged/slotted bushing from top + front + side elevations.

    Signature: top view with centred flange/counterbore circles and
    small holes on a labelled pitch circle; front/side elevations
    sharing the flange width and a labelled total height, with a
    stem step; diameter leaders for flange and stem; a labelled
    slot width in the top view.  Revolve segments come from the
    front inner/outer step lines; holes and the oval slot are cut
    ops.  Anything not dimensioned blocks by name.
    """
    top = views_by_type.get("top")
    front = views_by_type.get("front")
    side = views_by_type.get("side")
    if top is None or front is None or side is None:
        return None
    labels = _label_values(parsed)
    leaders = [lc for lc in (parsed.get("leader_callouts") or [])
               if lc.get("kind") == "diameter"]
    if len(leaders) < 2:
        return None
    circles = _view_circles_mm(top, mm_per_pt)
    tw, th = top["w"] * mm_per_pt, top["h"] * mm_per_pt
    centred = [c for c in circles
               if math.hypot(c["cx"] - tw / 2.0, c["cy"] - th / 2.0) <= 1.0]
    if len(centred) < 2:
        return None
    flange_d = _snap_to_label(max(c["diameter"] for c in centred),
                              [float(lc["value_mm"]) for lc in leaders],
                              tol=0.35)
    stem_d = min(float(lc["value_mm"]) for lc in leaders)
    if not (0 < stem_d < flange_d):
        return None
    # A centred circle at a bound P.C.D. value is the pitch circle
    # (dashed construction geometry through the hole centres), not
    # a counterbore/recess diameter.
    pcd_vals = _bound_pcd_values(parsed)
    counterbore_d = sorted({
        round(c["diameter"], 3) for c in centred
        if c["diameter"] < flange_d - 0.5
        and not any(abs(c["diameter"] - pv) <= 0.35
                    for pv in pcd_vals)})
    counterbore_d = counterbore_d[-1] if counterbore_d else 0.0
    # Drawn oval (stadium) loops in the top view: connected segment
    # components that lie on no detected circle, centred on the
    # flange centre, with straight side segments.  An outer oval
    # enclosing a smaller oval whose minor dimension is the labelled
    # slot width is a recess pocket with an oval slot through its
    # floor; both sizes come from the drawn loop extents.
    _tsegs = _view_segs_mm(top, mm_per_pt)

    def _on_circle(x, y):
        return any(abs(math.hypot(x - c["cx"], y - c["cy"])
                       - c["diameter"] / 2.0) <= 0.18
                   for c in circles)

    _rem = [sg for sg in _tsegs
            if not (_on_circle(sg[0], sg[1])
                    and _on_circle(sg[2], sg[3]))]
    _parent = list(range(len(_rem)))

    def _find(a):
        while _parent[a] != a:
            _parent[a] = _parent[_parent[a]]
            a = _parent[a]
        return a

    _by_pt: Dict[Tuple[float, float], List[int]] = {}
    for _i, _sg in enumerate(_rem):
        _by_pt.setdefault((round(_sg[0], 2), round(_sg[1], 2)),
                          []).append(_i)
        _by_pt.setdefault((round(_sg[2], 2), round(_sg[3], 2)),
                          []).append(_i)
    for _idxs in _by_pt.values():
        for _j in _idxs[1:]:
            _parent[_find(_j)] = _find(_idxs[0])
    _comps: Dict[int, List[Tuple[float, float, float, float]]] = {}
    for _i, _sg in enumerate(_rem):
        _comps.setdefault(_find(_i), []).append(_sg)
    _ovals = []
    _edge_slots = []
    for _comp in _comps.values():
        if len(_comp) < 8:
            continue
        _xs = [v for sg in _comp for v in (sg[0], sg[2])]
        _ys = [v for sg in _comp for v in (sg[1], sg[3])]
        _w = max(_xs) - min(_xs)
        _h = max(_ys) - min(_ys)
        _cx = 0.5 * (min(_xs) + max(_xs))
        _cy = 0.5 * (min(_ys) + max(_ys))
        _straight = max(
            (math.hypot(sg[2] - sg[0], sg[3] - sg[1])
             for sg in _comp
             if abs(sg[0] - sg[2]) < 0.25
             or abs(sg[1] - sg[3]) < 0.25), default=0.0)
        if _straight < 1.2:
            continue
        _rec = {"w": round(_w, 3), "h": round(_h, 3),
                "cx": round(_cx, 3), "cy": round(_cy, 3),
                "major": round(max(_w, _h), 3),
                "minor": round(min(_w, _h), 3),
                "angle_deg": 0.0 if _w >= _h else 90.0}
        if math.hypot(_cx - tw / 2.0, _cy - th / 2.0) <= 1.0 \
                and 3.0 < _rec["minor"] \
                and _rec["major"] < flange_d - 2.0 \
                and _rec["major"] > _rec["minor"] + 0.5:
            _ovals.append(_rec)
        elif math.hypot(_cx - tw / 2.0, _cy - th / 2.0) > 2.0:
            _edge_slots.append(_rec)
    _ovals.sort(key=lambda o: o["major"] * o["minor"], reverse=True)
    # Slot width label in top view (minor dimension of inner oval).
    slot_w = next((float(d["value_mm"])
                   for d in (parsed.get("linear_dims") or [])
                   if d.get("view_type") == "top"
                   and 2.0 < float(d["value_mm"]) < flange_d - 0.5),
                  None)
    slot_oval = None
    recess_oval = None
    if slot_w is not None:
        for _o in _ovals:
            if abs(_o["minor"] - slot_w) <= 0.35:
                slot_oval = _o
                break
        if slot_oval is not None:
            _outer = [o for o in _ovals
                      if o["major"] > slot_oval["major"] + 0.5
                      and o["minor"] > slot_oval["minor"] + 0.5]
            if _outer:
                recess_oval = _outer[-1]
                # The recess is the drawn oval pocket; a centred
                # circle at/below its size is not a round recess.
                if counterbore_d <= recess_oval["major"] + 0.5:
                    counterbore_d = 0.0
    fw, fh = front["w"] * mm_per_pt, front["h"] * mm_per_pt
    sw, sh = side["w"] * mm_per_pt, side["h"] * mm_per_pt
    if abs(fw - flange_d) > 1.0 or abs(sw - flange_d) > 1.0 \
            or abs(fh - sh) > 0.6:
        return None
    height = _snap_to_label(fh, labels, tol=0.35)
    if not _dim_matches(height, labels, tol=0.35):
        return None
    # Front step lines: flange bottom level and inner step levels.
    fsegs = _view_segs_mm(front, mm_per_pt)
    h_lines = []
    for s in fsegs:
        if abs(s[1] - s[3]) < 0.25 and abs(s[2] - s[0]) > 2.0:
            h_lines.append((round(0.5 * (s[1] + s[3]), 3),
                            round(min(s[0], s[2]), 3),
                            round(max(s[0], s[2]), 3)))
    flange_bottom = None
    for y, x0, x1 in h_lines:
        if height * 0.4 < y < height - 0.5 and x0 < 2.0 and x1 > fw - 2.0:
            flange_bottom = y
    if flange_bottom is None:
        # Flange bottom from side full-width line.
        for s in _view_segs_mm(side, mm_per_pt):
            if abs(s[1] - s[3]) < 0.25 and abs(s[2] - s[0]) > 0.8 * sw:
                y = 0.5 * (s[1] + s[3])
                if height * 0.4 < y < height - 0.5:
                    flange_bottom = round(y, 3)
    if flange_bottom is None:
        return None
    flange_t = round(height - flange_bottom, 3)
    # Inner bore steps from front vertical line pairs.
    v_pairs: Dict[float, List[Tuple[float, float]]] = {}
    for s in fsegs:
        if abs(s[0] - s[2]) < 0.25 and abs(s[3] - s[1]) > 1.5:
            x = 0.5 * (s[0] + s[2])
            dia = abs(2.0 * (x - fw / 2.0))
            if 1.0 < dia < flange_d - 0.5:
                v_pairs.setdefault(round(dia, 2), []).append(
                    (min(s[1], s[3]), max(s[1], s[3])))
    inner_steps = []
    for dia, spans in sorted(v_pairs.items()):
        if len(spans) >= 2:
            inner_steps.append((dia, min(a for a, _b in spans),
                                max(b for _a, b in spans)))
    # Oval slot/recess walls and the stem outer wall are not round
    # revolve bores: the slot is cut as a stadium op, the stem OD is
    # the revolve outer radius.  Remaining pairs are the drawn
    # cavity / bottom bore steps.
    slot_wall_span = None
    if slot_oval is not None:
        for dia, a, b in inner_steps:
            if abs(dia - slot_oval["major"]) <= 0.35:
                slot_wall_span = (a, b)
    revolve_steps = [
        (dia, a, b) for dia, a, b in inner_steps
        if abs(dia - stem_d) > 0.35
        and not (slot_oval is not None
                 and abs(dia - slot_oval["major"]) <= 0.35)
        and not (recess_oval is not None
                 and (abs(dia - recess_oval["major"]) <= 0.35
                      or abs(dia - recess_oval["minor"]) <= 0.35))]
    # Recess floor: front horizontal line inside the flange band
    # spanning the slot width; its depth below the flange face is
    # snapped to a printed label when one matches.
    recess_floor_z = None
    recess_depth = None
    if recess_oval is not None:
        for y, x0, x1 in h_lines:
            if flange_bottom < y < height - 0.5 \
                    and x0 < fw / 2.0 < x1 \
                    and abs((x1 - x0) - slot_oval["major"]) <= 0.6:
                recess_floor_z = round(y, 3)
        if recess_floor_z is not None:
            recess_depth = round(height - recess_floor_z, 3)
            _snap = _snap_to_label(recess_depth, labels, tol=0.35)
            if abs(_snap - recess_depth) <= 0.35:
                recess_depth = _snap
                recess_floor_z = round(height - recess_depth, 3)
        else:
            recess_oval = None
    # Revolve segments axial from bottom (z=0).
    bounds = sorted({0.0, height, flange_bottom}
                    | ({recess_floor_z} if recess_floor_z else set())
                    | {round(v, 3) for _d, a, b in revolve_steps
                       for v in (a, b) if 0.0 < v < height})
    segments = []
    for za, zb in zip(bounds, bounds[1:]):
        if zb - za < 0.05:
            continue
        zmid = 0.5 * (za + zb)
        r_out = flange_d / 2.0 if zmid >= flange_bottom else stem_d / 2.0
        r_in = 0.0
        for dia, a, b in revolve_steps:
            if a - 0.05 <= zmid <= b + 0.05:
                r_in = max(r_in, dia / 2.0)
        if counterbore_d and zmid >= height - flange_t + 1.5:
            r_in = max(r_in, counterbore_d / 2.0)
        seg = {"x0": round(za, 3), "x1": round(zb, 3),
               "r_out": round(r_out, 3), "r_in": round(r_in, 3)}
        if segments and abs(segments[-1]["x1"] - seg["x0"]) <= 0.05 \
                and segments[-1]["r_out"] == seg["r_out"] \
                and segments[-1]["r_in"] == seg["r_in"]:
            segments[-1]["x1"] = seg["x1"]
        else:
            segments.append(seg)
    # Recess floor material: when the front elevation draws the
    # counterbore floor line across the centre, the floor is solid
    # material under the recess (the oval slot sits below it, in
    # the stem cavity) -- the revolve must not open the flange
    # centre at the slot-pocket diameter, and the slot cut starts
    # at the floor level, not above the flange.  Without a drawn
    # floor line spanning the centre, the through opening stands.
    if counterbore_d:
        _recess = [s for s in segments
                   if s["r_in"] >= counterbore_d / 2.0 - 0.01
                   and abs(s["r_out"] - flange_d / 2.0) <= 0.01]
        if _recess:
            _floor = min(s["x0"] for s in _recess)
            if any(abs(y - _floor) <= 0.3 and x0 < fw / 2.0 < x1
                   and x1 - x0 >= 0.3 * counterbore_d
                   for y, x0, x1 in h_lines):
                recess_floor_z = _floor
                for s in segments:
                    if abs(s["r_out"] - flange_d / 2.0) <= 0.01 \
                            and s["x1"] <= _floor + 0.05 \
                            and s["x0"] >= flange_bottom - 0.05:
                        s["r_in"] = 0.0
    # Small holes on pitch circle.
    holes = []
    for c in circles:
        if c in centred or c["diameter"] > stem_d / 2.0:
            continue
        r = math.hypot(c["cx"] - tw / 2.0, c["cy"] - th / 2.0)
        if pcd_vals and not any(abs(2.0 * r - p) <= 0.6
                                for p in pcd_vals):
            continue
        holes.append(c)
    notes: List[str] = []
    ops: List[Dict[str, Any]] = []
    features_meta: List[Dict[str, Any]] = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": "top", "explicit_or_inferred": "explicit",
        "params": {"length_mm": flange_d, "width_mm": flange_d,
                   "height_mm": height,
                   "flange_diameter_mm": flange_d,
                   "stem_diameter_mm": stem_d,
                   "flange_thickness_mm": flange_t,
                   "counterbore_diameter_mm": counterbore_d,
                   **({"recess_length_mm": recess_oval["major"],
                       "recess_width_mm": recess_oval["minor"],
                       "recess_depth_mm": recess_depth,
                       "floor_thickness_mm": round(
                           flange_t - recess_depth, 3)}
                      if recess_oval is not None else {}),
                   **({"pcd_mm": pcd_vals[0]} if pcd_vals else {})},
    }]
    for i, seg in enumerate(segments):
        features_meta.append({
            "id": f"step_{i + 1}", "feature_type": "stepped_segment",
            "source_view": "front", "explicit_or_inferred": "explicit",
            "params": {"outer_diameter_mm": round(2 * seg["r_out"], 3),
                       "inner_diameter_mm": round(2 * seg["r_in"], 3),
                       "length_mm": round(seg["x1"] - seg["x0"], 3),
                       "axial_start_mm": seg["x0"],
                       "axial_end_mm": seg["x1"]}})
    for hi, c in enumerate(holes):
        hid = f"hole_{hi + 1}"
        hx = round(c["cx"] - tw / 2.0, 3)
        hy = round(c["cy"] - th / 2.0, 3)
        ops.append(_circle_cut_op(
            hid, f"Hole Ø{c['diameter']:g} mm", [hx, hy, 0.0],
            (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), c["diameter"],
            flange_t + 4.0))
        ops[-1]["sketch_plane"]["origin"] = [hx, hy,
                                            round(height / 2.0 + 2.0, 3)]
        ops[-1]["entities"][0]["cx"] = 0.0
        ops[-1]["entities"][0]["cy"] = 0.0
        ops[-1]["params"]["direction"] = "-"
        features_meta.append({
            "id": hid, "feature_type": "through_hole",
            "source_view": "top", "explicit_or_inferred": "explicit",
            "position_mm": [hx, hy, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"diameter_mm": round(c["diameter"], 3),
                       "depth_mm": flange_t,
                       "x_from_centre_mm": abs(hx),
                       "y_from_centre_mm": abs(hy),
                       **({"pcd_mm": pcd_vals[0]} if pcd_vals else {})}})
    if recess_oval is not None and recess_floor_z is not None:
        # Oval recess pocket cut from the flange face to the drawn
        # floor line; floor material below stays solid except for
        # the oval slot through it.
        ops.append({
            "id": "oval_recess",
            "name": (f"Oval Recess {recess_oval['major']:g}×"
                     f"{recess_oval['minor']:g} mm, "
                     f"{recess_depth:g} mm deep"),
            "op_type": "extrude_cut",
            "sketch_plane": _face_plane(
                [0.0, 0.0, round(height / 2.0 + 1.0, 3)],
                (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            "entities": [{"id": "oval_recess_e", "kind": "slot",
                          "cx": 0.0, "cy": 0.0,
                          "length": recess_oval["major"],
                          "width": recess_oval["minor"],
                          "angle_deg": recess_oval["angle_deg"]}],
            "constraints": [],
            "params": {"depth": round(recess_depth + 1.0, 3),
                       "direction": "-", "both": False},
        })
        features_meta.append({
            "id": "oval_recess", "feature_type": "recess_pocket",
            "source_view": "top", "explicit_or_inferred": "explicit",
            "position_mm": [0.0, 0.0,
                            round(recess_floor_z - height / 2.0, 3)],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"length_mm": recess_oval["major"],
                       "width_mm": recess_oval["minor"],
                       "depth_mm": recess_depth,
                       "recess_depth_mm": recess_depth,
                       "floor_thickness_mm": round(
                           flange_t - recess_depth, 3)}})
        # Open edge slots around the pitch holes: a drawn U-shaped
        # component (parallel sides + semicircular end) wider than
        # the hole, reaching the flange perimeter, at the same
        # floor level as the recess.
        for hi, c in enumerate(holes):
            hx = c["cx"] - tw / 2.0
            hy = c["cy"] - th / 2.0
            _rad = math.hypot(hx, hy)
            if _rad < 1.0:
                continue
            _ux, _uy = hx / _rad, hy / _rad
            for _es in _edge_slots:
                _ex = _es["cx"] - tw / 2.0
                _ey = _es["cy"] - th / 2.0
                if abs(_ex - hx) > 1.0 or abs(_ey - hy) > 2.5:
                    continue
                _width = _es["w"] if abs(_uy) >= abs(_ux) \
                    else _es["h"]
                if _width <= c["diameter"] + 0.8:
                    continue
                if _rad + _width / 2.0 < flange_d / 2.0 - 1.0:
                    continue
                _len = round(_width + 2.0 * (
                    flange_d / 2.0 - _rad + 1.0), 3)
                _off = (_len - _width) / 2.0
                ops.append({
                    "id": f"edge_slot_{hi + 1}",
                    "name": f"Open Edge Slot {_width:g} mm wide",
                    "op_type": "extrude_cut",
                    "sketch_plane": _face_plane(
                        [round(hx + _ux * _off, 3),
                         round(hy + _uy * _off, 3),
                         round(height / 2.0 + 1.0, 3)],
                        (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
                    "entities": [{
                        "id": f"edge_slot_{hi + 1}_e", "kind": "slot",
                        "cx": 0.0, "cy": 0.0,
                        "length": _len, "width": round(_width, 3),
                        "angle_deg": round(math.degrees(
                            math.atan2(_uy, _ux)), 3)}],
                    "constraints": [],
                    "params": {"depth": round(recess_depth + 1.0, 3),
                               "direction": "-", "both": False},
                })
                features_meta.append({
                    "id": f"edge_slot_{hi + 1}",
                    "feature_type": "edge_slot",
                    "source_view": "top",
                    "explicit_or_inferred": "explicit",
                    "position_mm": [round(hx, 3), round(hy, 3), 0.0],
                    "orientation": [0.0, 0.0, 1.0],
                    "params": {"width_mm": round(_width, 3),
                               "slot_width_mm": round(_width, 3),
                               "depth_mm": recess_depth,
                               "x_from_centre_mm": abs(round(hx, 3)),
                               "y_from_centre_mm": abs(round(hy, 3))}})
                break
    if slot_w is not None and (counterbore_d or slot_oval is not None):
        if slot_oval is not None:
            # Slot size from the drawn inner oval loop; depth from
            # the recess floor to the drawn slot-wall bottom (the
            # cavity ceiling line), never through the cavity floor.
            slot_len = slot_oval["major"]
            _slot_angle = slot_oval["angle_deg"]
            if recess_floor_z is not None:
                _bottom = slot_wall_span[0] if slot_wall_span \
                    and slot_wall_span[0] < recess_floor_z \
                    else flange_bottom
                slot_depth = round(recess_floor_z - _bottom, 3)
                slot_origin_z = round(
                    recess_floor_z - height / 2.0, 3)
            else:
                slot_depth = round(height - flange_bottom, 3)
                slot_origin_z = round(height / 2.0 + 2.0, 3)
                slot_depth = round(slot_depth + 2.0, 3)
        else:
            # Oval slot through flange into the pocket: length from
            # the counterbore oval extent in the front inner steps.
            slot_len = round(max([d for d, _a, _b in inner_steps]
                                 + [slot_w + 2.0]), 3)
            _slot_angle = 0.0
            if recess_floor_z is not None:
                slot_depth = round(recess_floor_z, 3)
                slot_origin_z = round(
                    recess_floor_z - height / 2.0, 3)
            else:
                slot_depth = round(height - min(
                    [a for _d, a, _b in inner_steps]
                    + [flange_bottom]), 3)
                slot_origin_z = round(height / 2.0 + 2.0, 3)
        ops.append({
            "id": "oval_slot", "name": f"Oval Slot {slot_w:g} mm wide",
            "op_type": "extrude_cut",
            "sketch_plane": _face_plane(
                [0.0, 0.0, slot_origin_z],
                (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            "entities": [{"id": "oval_slot_e", "kind": "slot",
                          "cx": 0.0, "cy": 0.0,
                          "length": slot_len, "width": slot_w,
                          "angle_deg": _slot_angle}],
            "constraints": [],
            "params": {"depth": round(slot_depth + 2.0, 3)
                       if slot_oval is None else slot_depth,
                       "direction": "-", "both": False},
        })
        features_meta.append({
            "id": "oval_slot", "feature_type": "slot",
            "source_view": "top", "explicit_or_inferred": "explicit",
            "position_mm": [0.0, 0.0, round(height / 2.0 - 1.0, 3)],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"width_mm": slot_w, "slot_width_mm": slot_w,
                       "length_mm": slot_len,
                       "depth_mm": slot_depth,
                       "counterbore_diameter_mm": counterbore_d}})
    else:
        notes.append(
            "Slotted bushing slot width/depth not dimensioned in "
            "the top view — confirm slot geometry before VERIFIED.")
    spec = ParametricModelSpec(
        part_type="multiview_feature_graph",
        part_name=(f"Flanged Slotted Bushing (Ø{flange_d:g} flange, "
                   f"Ø{stem_d:g} stem, H={height:g} mm)"),
        units="mm", projection=projection,
        length=flange_d, width=flange_d, height=height,
        outer_diameter=flange_d,
        inner_diameter=(slot_w if slot_oval is not None
                        else counterbore_d),
        hole_pattern_type="none", hole_pattern_count=0,
        operations=ops,
        feature_graph={"source": "vector_pdf_flanged_slotted_bushing",
                       "revolve_axis": "Z",
                       "revolve_segments": segments,
                       "axial_origin": "bottom"},
    )
    missing_info.extend(dict.fromkeys(notes))
    return spec, features_meta


def _try_build_lone_rect_turned(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Single-elevation turned tube from a lone chamfered rectangle.

    Signature: one front/side view; rectangle profile whose width
    is a labelled diameter and height a labelled length; a smaller
    labelled bore diameter; an interior axial line one wall
    thickness ((OD-ID)/2) from the profile edge (half-section bore
    wall).  Chamfer from the profile corner cut / chamfer label.
    """
    ortho = [vt for vt in ("top", "front", "side") if vt in views_by_type]
    if len(ortho) != 1 or ortho[0] not in ("front", "side"):
        return None
    vt = ortho[0]
    view = views_by_type[vt]
    profile = _extract_view_profile(view, mm_per_pt)
    if profile is None or profile.get("circular"):
        return None
    length_u, width_v = profile["length"], profile["width"]
    if profile["area"] < 0.92 * length_u * width_v:
        return None
    labels = _label_values(parsed)
    # Diameter evidence: linear dims / leaders mentioning Dia, plus
    # diameter leaders.  OD matches profile width, bore is smaller.
    dia_vals = []
    for d in (parsed.get("linear_dims") or []):
        if "DIA" in str(d.get("raw_text") or "").upper():
            dia_vals.append(float(d["value_mm"]))
    for lc in (parsed.get("leader_callouts") or []):
        if lc.get("kind") == "diameter":
            dia_vals.append(float(lc["value_mm"]))
    od = next((v for v in dia_vals if abs(v - length_u) <= 0.35), None)
    bore = next((v for v in dia_vals if v < length_u - 1.0), None)
    axial = next((v for v in labels if abs(v - width_v) <= 0.35), None)
    if od is None or bore is None or axial is None:
        return None
    wall = (od - bore) / 2.0
    # Interior axial line at wall offset from either profile edge.
    ox, oy = profile["origin"]
    wall_line = False
    for s in _view_segs_mm(view, mm_per_pt):
        if abs(s[0] - s[2]) < 0.25 and abs(s[3] - s[1]) > 0.7 * width_v:
            x = 0.5 * (s[0] + s[2]) - ox
            if abs(x - wall) <= 0.35 or abs(x - (length_u - wall)) <= 0.35:
                wall_line = True
    if not wall_line:
        return None
    chamfer = 0.0
    for x, y in profile["polygon"]:
        dx = min(x, length_u - x)
        dy = min(y, width_v - y)
        if dx > 0.1 and dy > 0.1:
            chamfer = max(chamfer, min(dx, dy))
    chamfer = round(chamfer, 3)
    segments = []
    if chamfer > 0.05:
        segments.append({"x0": 0.0, "x1": chamfer,
                         "r_out": round(od / 2.0 - chamfer / 2.0, 3),
                         "r_out0": round(od / 2.0 - chamfer, 3),
                         "r_out1": round(od / 2.0, 3),
                         "r_in": round(bore / 2.0, 3)})
        segments.append({"x0": chamfer, "x1": round(axial - chamfer, 3),
                         "r_out": round(od / 2.0, 3),
                         "r_in": round(bore / 2.0, 3)})
        segments.append({"x0": round(axial - chamfer, 3), "x1": axial,
                         "r_out": round(od / 2.0 - chamfer / 2.0, 3),
                         "r_out0": round(od / 2.0, 3),
                         "r_out1": round(od / 2.0 - chamfer, 3),
                         "r_in": round(bore / 2.0, 3)})
    else:
        segments.append({"x0": 0.0, "x1": axial,
                         "r_out": round(od / 2.0, 3),
                         "r_in": round(bore / 2.0, 3)})
    features_meta: List[Dict[str, Any]] = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": vt, "explicit_or_inferred": "explicit",
        "params": {"length_mm": od, "width_mm": od,
                   "height_mm": axial,
                   "outer_diameter_mm": od,
                   "inner_diameter_mm": bore,
                   "wall_thickness_mm": round(wall, 3),
                   "chamfer_mm": chamfer},
    }, {
        "id": "central_bore", "feature_type": "central_bore",
        "source_view": vt, "explicit_or_inferred": "explicit",
        "params": {"diameter_mm": bore, "depth_mm": axial},
    }]
    if chamfer > 0.05:
        features_meta.append({
            "id": "chamfer_ends", "feature_type": "chamfer",
            "source_view": vt, "explicit_or_inferred": "explicit",
            "params": {"size_mm": chamfer, "chamfer_mm": chamfer}})
    spec = ParametricModelSpec(
        part_type="multiview_feature_graph",
        part_name=(f"Turned Tube (Ø{od:g}×Ø{bore:g}×{axial:g} mm, "
                   f"single {vt} elevation)"),
        units="mm", projection=projection,
        length=od, width=od, height=axial,
        outer_diameter=od, inner_diameter=bore,
        chamfer_size=chamfer,
        hole_pattern_type="none", hole_pattern_count=0,
        feature_graph={"source": "vector_pdf_lone_rect_turned",
                       "revolve_axis": "Z",
                       "revolve_segments": segments,
                       "single_elevation_evidence": {
                           "view": vt, "wall_line_mm": round(wall, 3)}},
    )
    return spec, features_meta


def _try_build_isometric_angle_bracket(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """L angle bracket from isometric dimension evidence.

    Envelope (leg x leg x width) and one leg's hole rows are
    determined by label arithmetic (isometric_angle_bracket_
    evidence); leg/gusset thickness and the second leg's hole
    pattern are not dimensioned and block precisely.  The solid
    uses the smallest thickness candidate as a disclosed
    placeholder so the determined envelope/holes are modeled;
    VERIFIED stays blocked on the returned blockers.
    """
    try:
        from app.services.profile_extractor import (
            isometric_angle_bracket_evidence)
        ev = isometric_angle_bracket_evidence(
            parsed.get("linear_dims") or [],
            parsed.get("leader_callouts") or [])
    except Exception:
        ev = None
    if ev is None:
        return None
    leg, width = ev["leg_mm"], ev["width_mm"]
    hole_d = ev["hole_diameter_mm"]
    positions = ev["hole_positions_mm"]
    candidates = ev["thickness_candidates_mm"]
    t = min(candidates) if candidates else round(leg / 16.0, 3)
    if not (0 < t < leg / 2.0):
        return None
    # L profile in XZ (u=x leg, v=z leg), extruded along -Y by width.
    poly = [[-leg / 2.0, -leg / 2.0], [leg / 2.0, -leg / 2.0],
            [leg / 2.0, -leg / 2.0 + t],
            [-leg / 2.0 + t, -leg / 2.0 + t],
            [-leg / 2.0 + t, leg / 2.0], [-leg / 2.0, leg / 2.0]]
    rows = []
    if ev.get("hole_rows") == 2 and ev.get("row_spacing_mm"):
        rows = [width / 2.0 - ev["row_spacing_mm"] / 2.0,
                width / 2.0 + ev["row_spacing_mm"] / 2.0]
    else:
        rows = [width / 2.0]
    ops: List[Dict[str, Any]] = []
    features_meta: List[Dict[str, Any]] = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": "front", "explicit_or_inferred": "explicit",
        "params": {"length_mm": leg, "width_mm": leg,
                   "height_mm": width, "leg_mm": leg,
                   "bracket_width_mm": width,
                   "thickness_placeholder_mm": t},
    }]
    hi = 0
    for row in rows:
        for pos in positions:
            hi += 1
            hx = round(pos - leg / 2.0, 3)
            hy = round(row - width, 3)  # XZ extrusion Y in [-width, 0]
            ops.append({
                "id": f"hole_{hi}",
                "name": f"Hole Ø{hole_d:g} mm",
                "op_type": "extrude_cut",
                "sketch_plane": {
                    "kind": "plane", "plane": "XY",
                    "offset": round(-leg / 2.0 + t + 2.0, 3),
                    "origin": [0, 0, round(-leg / 2.0 + t + 2.0, 3)],
                    "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
                "entities": [{"id": f"hole_{hi}_c", "kind": "circle",
                              "cx": hx, "cy": hy,
                              "r": round(hole_d / 2.0, 3)}],
                "constraints": [],
                "params": {"depth": round(t + 4.0, 3),
                           "direction": "-", "both": False}})
            features_meta.append({
                "id": f"hole_{hi}", "feature_type": "through_hole",
                "position_mm": [hx, hy, round(-leg / 2.0 + t / 2.0, 3)],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": "front",
                "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": hole_d, "depth_mm": t,
                           "x_from_left_mm": pos,
                           "y_from_edge_mm": row,
                           "pitch_mm": round(
                               positions[1] - positions[0], 3)
                           if len(positions) > 1 else None}})
    spec = ParametricModelSpec(
        part_type="custom_profile",
        part_name=(f"Angle Bracket {leg:g}×{leg:g}×{width:g} mm "
                   f"(Ø{hole_d:g} holes)"),
        units="mm", projection=projection,
        length=leg, width=leg, height=width,
        profile_polygon=poly,
        hole_pattern_type="none", hole_pattern_count=0,
        operations=ops,
        feature_graph={
            "source": "vector_pdf_isometric_angle_bracket",
            "profile_plane": "XZ", "profile_view": "front",
            "isometric_evidence": ev,
            "thickness_undetermined": True,
        },
    )
    # Axis assignment of the small candidates in the isometric view:
    # a vertical (V) small dimension at a leg end can only dimension
    # the horizontal leg's thickness (the vertical axis is the leg
    # normal there); a diagonal (D, width-axis) small dimension at
    # the gusset can only dimension a width-direction gusset size
    # (rib thickness or rib offset from the leg face).  Assignment
    # by dimension-line axis is evidence, but the drawn spans are
    # scale outliers on such sheets, so both stay confirmations --
    # narrowed to exactly what each label can mean.
    _axis_cands: Dict[str, List[float]] = {}
    for _d in parsed.get("linear_dims") or []:
        _v = _d.get("value_mm")
        if isinstance(_v, (int, float)) and any(
                abs(float(_v) - c) <= 0.1 for c in candidates):
            _axis_cands.setdefault(str(_d.get("axis") or "?"),
                                   []).append(float(_v))
    spec.feature_graph["thickness_axis_evidence"] = {
        k: sorted(set(v)) for k, v in _axis_cands.items()}
    _v_cands = sorted(set(_axis_cands.get("V") or []))
    _d_cands = sorted(set(_axis_cands.get("D") or []))
    if _v_cands or _d_cands:
        _parts = []
        if _v_cands:
            _parts.append(
                "vertical dimension(s) "
                + ", ".join(f"{v:g}" for v in _v_cands)
                + " mm at the horizontal leg end dimension the leg "
                "thickness (or its channel lip)")
        if _d_cands:
            _parts.append(
                "width-axis dimension(s) "
                + ", ".join(f"{v:g}" for v in _d_cands)
                + " mm at the gusset dimension the rib thickness "
                "or rib offset from the leg face")
        missing_info.append(
            "Isometric view only (no orthogonal companion): "
            + "; ".join(_parts)
            + " — confirm that assignment, the gusset extent, and "
            "the second leg's hole pattern before VERIFIED; "
            f"envelope {leg:g}x{leg:g}x{width:g} mm and one leg's "
            f"hole rows (Ø{hole_d:g} at {positions} mm) are "
            "determined.")
    else:
        missing_info.extend(ev["blockers"])
    missing_info.append(
        f"Leg thickness modeled at the {t:g} mm candidate as a "
        "disclosed placeholder only — confirm leg thickness "
        "assignment before VERIFIED.")
    return spec, features_meta


def _v_notch_section_evidence(view: Dict[str, Any],
                              mm_per_pt: float) -> Optional[Dict[str, Any]]:
    """V-notch section profile from drawn segment geometry.

    Signature: rectangle W x H, short top lands, two symmetric
    ~45-degree flanks meeting a centred relief slot (vertical slot
    walls + horizontal slot floor below the flank apex).  Returns
    envelope/notch geometry in mm (origin bottom-left); the flank
    apex height follows from the land width at 45 degrees and must
    agree with the slot top level.
    """
    segs = _view_segs_mm(view, mm_per_pt)
    if len(segs) < 10:
        return None
    width = view["w"] * mm_per_pt
    height = view["h"] * mm_per_pt
    if width < 10.0 or height < 10.0:
        return None
    cx = width / 2.0
    # Relief slot: paired verticals straddling the centreline joined
    # by a horizontal floor, all in the upper half.
    slot = None
    for x1, y1, x2, y2 in segs:
        if abs(y1 - y2) > 0.3 or not (0.3 * height < y1 < 0.85 * height):
            continue
        lo, hi = min(x1, x2), max(x1, x2)
        if not (1.0 <= hi - lo <= 0.25 * width
                and abs(0.5 * (lo + hi) - cx) <= 0.6):
            continue
        walls = [s for s in segs
                 if abs(s[0] - s[2]) <= 0.3
                 and min(s[1], s[3]) <= y1 + 0.3
                 and max(s[1], s[3]) >= y1 + 1.0
                 and (abs(s[0] - lo) <= 0.3 or abs(s[0] - hi) <= 0.3)]
        if len(walls) >= 2:
            slot_top = max(max(s[1], s[3]) for s in walls)
            slot = {"x0": lo, "x1": hi, "floor_y": y1,
                    "top_y": slot_top}
            break
    if slot is None:
        return None
    # Flanks: diagonals of slope ~+-1 from a top land down to the
    # slot walls, mirrored about the centreline.
    flanks = []
    for x1, y1, x2, y2 in segs:
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) < 3.0 or abs(abs(dy / dx) - 1.0) > 0.08:
            continue
        top_pt = (x1, y1) if y1 > y2 else (x2, y2)
        bot_pt = (x2, y2) if y1 > y2 else (x1, y1)
        if abs(top_pt[1] - height) > 1.0:
            continue
        if abs(bot_pt[1] - slot["top_y"]) > 1.0:
            continue
        if abs(bot_pt[0] - slot["x0"]) > 1.0 \
                and abs(bot_pt[0] - slot["x1"]) > 1.0:
            continue
        flanks.append((top_pt, bot_pt))
    left = [f for f in flanks if f[0][0] < cx]
    right = [f for f in flanks if f[0][0] > cx]
    if not left or not right:
        return None
    land_l = left[0][0][0]
    land_r = width - right[0][0][0]
    if land_l < 0 or land_r < 0 or abs(land_l - land_r) > 1.0:
        return None
    land = round(0.5 * (land_l + land_r), 3)
    apex_y = height - (cx - land)
    if abs(apex_y - slot["top_y"]) > 2.5 or apex_y <= 0.25 * height:
        return None
    return {
        "width_mm": round(width, 3), "height_mm": round(height, 3),
        "land_mm": land, "apex_y_mm": round(apex_y, 3),
        "slot_x0_mm": round(slot["x0"], 3),
        "slot_x1_mm": round(slot["x1"], 3),
        "slot_floor_y_mm": round(slot["floor_y"], 3),
        "slot_top_y_mm": round(slot["top_y"], 3),
    }


def _try_build_v_block(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """V-block from a V-notch section + column-aligned top view.

    Catalog sheets draw two sizes side by side (each a top view
    column-aligned over its section).  The generic plate builder
    mixes columns (one size's plan, the other's width as
    thickness); this builder pairs by column alignment, models the
    primary (front/top) column as a disclosed placeholder when a
    second size is present, and names the variant selection, the
    bottom locating recess, and any separate bushing as the exact
    remaining questions.  A symbolic workpiece diameter (phi-A
    keyed to a capacity range) and a mating cap-screw note are not
    part geometry once the notch profile is dimensioned.
    """
    all_views = list(parsed.get("_sheet_views")
                     or views_by_type.values())
    angle = next((float(lc["value_mm"])
                  for lc in parsed.get("leader_callouts") or []
                  if lc.get("kind") == "angle"
                  and isinstance(lc.get("value_mm"), (int, float))
                  and 60.0 <= float(lc["value_mm"]) <= 120.0), None)
    if angle is None or abs(angle - 90.0) > 2.0:
        return None
    candidates = []
    for view in all_views:
        if view.get("view_type") not in ("front", "section", "side"):
            continue
        ev = _v_notch_section_evidence(view, mm_per_pt)
        if ev is None:
            continue
        # Column-aligned companion plan view: same x-extent, drawn
        # above/below, carrying the hole circles.
        companion = None
        for other in all_views:
            if other is view or not other.get("circles"):
                continue
            ox0, _, ox1, _ = other["bbox"]
            vx0, _, vx1, _ = view["bbox"]
            overlap = min(ox1, vx1) - max(ox0, vx0)
            if overlap < 0.8 * min(ox1 - ox0, vx1 - vx0):
                continue
            if abs(other["w"] - view["w"]) > 0.05 * view["w"]:
                continue
            if other["h"] * mm_per_pt < 0.5 * ev["width_mm"]:
                continue
            companion = other
            break
        if companion is None:
            continue
        candidates.append((view, companion, ev))
    if not candidates:
        return None
    # Primary column = the one the segmenter labelled front/top;
    # any other column is a second catalog size on the same sheet.
    primary = next(
        (c for c in candidates if c[0].get("view_type") == "front"),
        candidates[0])
    view, companion, ev = primary
    width, height = ev["width_mm"], ev["height_mm"]
    depth = round(companion["h"] * mm_per_pt, 3)
    # Snap envelope to matching linear labels in the paired views.
    dims = parsed.get("linear_dims") or []
    for key, val in (("width_mm", width), ("height_mm", height)):
        lab = next((float(d["value_mm"]) for d in dims
                    if d.get("view_type") in ("front", "top", "side",
                                              "section")
                    and abs(float(d["value_mm"]) - val) <= 0.6), None)
        if lab is not None:
            ev[key] = lab
    width, height = ev["width_mm"], ev["height_mm"]
    lab = next((float(d["value_mm"]) for d in dims
                if abs(float(d["value_mm"]) - depth) <= 0.6), None)
    if lab is not None:
        depth = lab
    land, apex = ev["land_mm"], ev["apex_y_mm"]
    # Apex label corroboration (dimension from the base to the
    # apex level); label governs over drawn slot-top level.
    apex_lab = next((float(d["value_mm"]) for d in dims
                     if d.get("view_type") == view.get("view_type")
                     and d.get("axis") == "V"
                     and abs(float(d["value_mm"]) - apex) <= 0.6), None)
    if apex_lab is not None:
        apex = apex_lab
        land = round(width / 2.0 - (height - apex), 3)
    # Hole pattern from companion circles: smallest repeated
    # diameter is the through hole, next is the counterbore.
    circles = _view_circles_mm(companion, mm_per_pt)
    centres: Dict[Tuple[float, float], List[float]] = {}
    for c in circles:
        if c["diameter"] < 2.0 or c["diameter"] > 0.6 * width:
            continue
        key = (round(c["cx"], 1), round(c["cy"], 1))
        centres.setdefault(key, [])
        if not any(abs(c["diameter"] - d) <= 0.3
                   for d in centres[key]):
            centres[key].append(round(c["diameter"], 3))
    centres = {k: sorted(v) for k, v in centres.items() if len(v) >= 2}
    if len(centres) < 2:
        return None
    # Diameters present at every centre are the through hole and
    # its counterbore; diameters at a subset are the bottom recess
    # depiction.  (Taking the second-smallest overall would pick a
    # recess diameter that only some holes carry.)
    _all_dias = sorted({d for v in centres.values() for d in v})
    _common = [d for d in _all_dias
               if all(any(abs(d - x) <= 0.3 for x in v)
                      for v in centres.values())]
    if len(_common) < 2:
        return None
    hole_d, cb_d = _common[0], _common[1]
    recess_dias = [d for d in _all_dias
                   if not any(abs(d - c) <= 0.3 for c in _common)]
    # Counterbore floor: horizontal section segment spanning a hole
    # at an interior level; its label is the base dimension whose
    # drawn span measures that level (label governs: catalog
    # interior geometry is often drawn not-to-scale).
    segs = _view_segs_mm(view, mm_per_pt)
    floor_drawn = None
    for x1, y1, x2, y2 in segs:
        if abs(y1 - y2) <= 0.3 and abs(x2 - x1) >= cb_d - 1.0 \
                and 0.1 * height < y1 < 0.6 * height:
            floor_drawn = y1
            break
    floor_lab = None
    if floor_drawn is not None:
        floor_lab = next(
            (float(d["value_mm"]) for d in dims
             if d.get("view_type") == view.get("view_type")
             and d.get("axis") == "V"
             and isinstance(d.get("measured_mm"), (int, float))
             and abs(float(d["measured_mm"]) - floor_drawn) <= 0.6
             and float(d["value_mm"]) < apex), None)
    floor_y = floor_lab if floor_lab is not None else floor_drawn
    # Profile polygon (XZ, centred): rectangle, top lands, 45-degree
    # flanks, centred relief slot below the apex.
    hw, hh = width / 2.0, height / 2.0
    sx0 = ev["slot_x0_mm"] - hw
    sx1 = ev["slot_x1_mm"] - hw
    poly = [
        [-hw, -hh], [hw, -hh], [hw, hh], [hw - land, hh],
        [sx1, ev["slot_top_y_mm"] - hh],
        [sx1, ev["slot_floor_y_mm"] - hh],
        [sx0, ev["slot_floor_y_mm"] - hh],
        [sx0, ev["slot_top_y_mm"] - hh],
        [-hw + land, hh], [-hw, hh],
    ]
    ops: List[Dict[str, Any]] = []
    features_meta: List[Dict[str, Any]] = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": "front", "explicit_or_inferred": "explicit",
        "params": {"length_mm": width, "width_mm": depth,
                   "height_mm": height, "thickness_mm": height},
    }, {
        "id": "v_notch", "feature_type": "v_notch",
        "source_view": "front", "explicit_or_inferred": "explicit",
        "params": {"angle_deg": angle, "apex_height_mm": apex,
                   "notch_depth_mm": round(height - apex, 3),
                   "opening_mm": round(width - 2.0 * land, 3),
                   "land_mm": land,
                   "relief_slot_width_mm": round(
                       ev["slot_x1_mm"] - ev["slot_x0_mm"], 3)},
    }]
    hi = 0
    for (cx_mm, cy_mm), dias in sorted(centres.items()):
        hi += 1
        hx = round(cx_mm - hw, 3)
        hy = round(cy_mm - depth, 3)  # XZ extrusion Y in [-depth, 0]
        ops.append({
            "id": f"hole_{hi}", "name": f"Hole Ø{hole_d:g} mm",
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "XY",
                             "offset": round(hh + 2.0, 3),
                             "origin": [0, 0, round(hh + 2.0, 3)],
                             "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "entities": [{"id": f"hole_{hi}_c", "kind": "circle",
                          "cx": hx, "cy": hy, "r": hole_d / 2.0}],
            "constraints": [],
            "params": {"depth": round(height + 4.0, 3),
                       "direction": "-", "both": False}})
        features_meta.append({
            "id": f"hole_{hi}", "feature_type": "through_hole",
            "position_mm": [hx, hy, 0.0], "orientation": [0, 0, 1],
            "source_view": "top", "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": hole_d, "depth_mm": height,
                       "x_from_left_mm": round(cx_mm, 3),
                       "y_from_edge_mm": round(cy_mm, 3)}})
        if floor_y is not None:
            ops.append({
                "id": f"counterbore_{hi}",
                "name": f"Counterbore Ø{cb_d:g} mm",
                "op_type": "extrude_cut",
                "sketch_plane": {"kind": "plane", "plane": "XY",
                                 "offset": round(hh + 2.0, 3),
                                 "origin": [0, 0, round(hh + 2.0, 3)],
                                 "normal": [0, 0, 1],
                                 "x_dir": [1, 0, 0]},
                "entities": [{"id": f"counterbore_{hi}_c",
                              "kind": "circle", "cx": hx, "cy": hy,
                              "r": cb_d / 2.0}],
                "constraints": [],
                "params": {"depth": round(height - floor_y + 2.0, 3),
                           "direction": "-", "both": False}})
            features_meta.append({
                "id": f"counterbore_{hi}",
                "feature_type": "counterbore",
                "position_mm": [hx, hy, round(floor_y - hh, 3)],
                "orientation": [0, 0, 1], "source_view": "front",
                "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": cb_d,
                           "depth_mm": round(height - floor_y, 3),
                           "floor_height_mm": floor_y}})
    spec = ParametricModelSpec(
        part_type="custom_profile",
        part_name=(f"V-Block {width:g}×{depth:g}×{height:g} mm "
                   f"({angle:g}° V, Ø{hole_d:g} holes)"),
        units="mm", projection=projection,
        # custom_profile XZ: length/width are the profile extents,
        # height is the extrusion depth (see angle bracket).
        length=width, width=height, height=depth,
        profile_polygon=poly,
        hole_pattern_type="none", hole_pattern_count=0,
        operations=ops,
        feature_graph={
            "source": "vector_pdf_v_block",
            # Non-geometry / explained bound texts: surface finish,
            # symbolic workpiece diameter, mating cap-screw note.
            "bound_question_texts": sorted({
                str(r.get("text") or "")
                for r in parsed.get("remaining_callouts") or []
                if isinstance(r, dict) and (
                    r.get("surface_finish") is not None
                    or str(r.get("text") or "").startswith("φ")
                    or "CAP SCREW" in str(
                        r.get("text") or "").upper()
                    or "SOCKET-HEAD" in str(
                        r.get("text") or "").upper())}),
            "profile_plane": "XZ", "profile_view": "front",
            "v_notch": ev, "counterbore_floor_mm": floor_y,
            "recess_diameters_mm": recess_dias,
            # Diameter leaders that dimension the separate locating
            # bushing / recess depiction, not the modeled holes:
            # their FDG tie against modeled holes is already asked
            # as the recess/bushing question above.
            "ambiguity_covered_diameters_mm": sorted({
                float(lc["value_mm"])
                for lc in parsed.get("leader_callouts") or []
                if lc.get("kind") == "diameter"
                and isinstance(lc.get("value_mm"), (int, float))
                and not any(abs(float(lc["value_mm"]) - d) <= 0.1
                            for d in (hole_d, cb_d))}),
            "variant_columns": [
                {"width_mm": c[2]["width_mm"],
                 "height_mm": c[2]["height_mm"],
                 "depth_mm": round(c[1]["h"] * mm_per_pt, 3)}
                for c in candidates],
            "modeled_view_types": [view.get("view_type"),
                                   companion.get("view_type")],
        },
    )
    if len(candidates) > 1:
        sizes = "; ".join(
            f"{c[2]['width_mm']:g}×{c[1]['h'] * mm_per_pt:g}×"
            f"{c[2]['height_mm']:g} mm" for c in candidates)
        missing_info.append(
            f"Two V-block sizes are drawn on this sheet ({sizes}); "
            f"the {width:g}×{depth:g}×{height:g} mm size is modeled "
            "as a disclosed placeholder — select the variant/size "
            "before VERIFIED. The symbolic workpiece diameter "
            "(capacity range) is not part geometry: the "
            f"{angle:g}° V profile, apex at {apex:g} mm and relief "
            "slot are dimensioned.")
    if recess_dias:
        missing_info.append(
            "Bottom locating recess depiction Ø"
            + "/Ø".join(f"{d:g}" for d in recess_dias)
            + " mm at a diagonal hole pair is not modeled — "
            "confirm recess diameter/depth and whether the "
            "separate locating bushing is part of the solid "
            "before VERIFIED.")
    if floor_y is None:
        missing_info.append(
            f"Counterbore Ø{cb_d:g} mm floor level is not "
            "determined by the section — confirm counterbore "
            "depth before VERIFIED.")
    return spec, features_meta


def _try_build_generic_plate_bracket(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """General Detector K: generic plate profile / L-bracket builder.

    Runs after the specialized builders.  On refusal, specific reasons
    are appended to missing_info (kept by the caller only when no
    builder builds in any view-role variant).
    """
    residual = parsed.get("scale_residual_rel")
    if isinstance(residual, (int, float)) and residual > 0.005:
        missing_info.append(
            f"Generic plate/bracket: scale residual {residual * 100:.2f}% "
            "exceeds ±0.5% — profile extrusion not determined.")
        return None
    built, notes = _try_build_generic_l_bracket(
        views_by_type, parsed, mm_per_pt, projection)
    if built is not None:
        missing_info.extend(dict.fromkeys(notes))
        return built
    reasons = list(notes)
    built, notes = _try_build_generic_plate(
        views_by_type, parsed, mm_per_pt, projection)
    if built is not None:
        missing_info.extend(dict.fromkeys(notes))
        return built
    reasons.extend(notes)
    # Dedupe, keep order.
    seen = set()
    for reason in reasons:
        if reason not in seen:
            seen.add(reason)
            missing_info.append(reason)
    return None


def _try_build_single_view_stepped_shaft(
    views_by_type: Dict[str, Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: float,
    projection: str,
    missing_info: List[str],
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """General Detector F: Single-view stepped revolved shaft from horizontal/vertical thick lines & Ø/chamfer leaders."""
    front_v = views_by_type.get("front")
    if not front_v or "side" in views_by_type:
        return None
    L_mm = round(front_v["w"] * mm_per_pt, 3)
    H_mm = round(front_v["h"] * mm_per_pt, 3)
    # Allow a companion circular/square end cross-section view (e.g. SECTION A-A of a stepped shaft),
    # while rejecting true 2-view plates/flanges whose top view spans the full shaft length!
    if "top" in views_by_type:
        tv = views_by_type["top"]
        tw_mm = tv["w"] * mm_per_pt
        th_mm = tv["h"] * mm_per_pt
        is_end_section = abs(tw_mm - th_mm) <= max(2.0, max(tw_mm, th_mm) * 0.12) and max(tw_mm, th_mm) <= H_mm * 1.15
        if not is_end_section:
            return None
    if L_mm < H_mm * 1.5 or L_mm < 15.0:
        return None
    leaders = parsed.get("leader_callouts") or []
    diam_leaders = [lc for lc in leaders if lc["kind"] == "diameter"]
    if not diam_leaders:
        return None

    # Snap total length to matching horizontal front linear dim (handles slight chamfer/end trimming)
    h_lds = [ld for ld in (parsed.get("linear_dims") or []) if ld.get("view_type") == "front" and ld.get("axis") == "H"]
    if h_lds:
        max_h_ld = max(h_lds, key=lambda ld: float(ld["value_mm"]))
        if abs(float(max_h_ld["value_mm"]) - L_mm) <= 2.5:
            L_mm = round(float(max_h_ld["value_mm"]), 3)

    x0_f, y0_f, x1_f, y1_f = front_v["bbox"]
    cy_mm = 0.5 * (y1_f - y0_f) * mm_per_pt
    _, v_lvls = _view_hv_levels(front_v, mm_per_pt)
    # Build axial split points from thick vertical edges + end of shaft (skip tiny <=1.5 mm chamfer line)
    xs = [0.0]
    for xv in v_lvls:
        if 1.5 < xv < L_mm - 1.5 and (xv - xs[-1]) > 1.5:
            xs.append(round(xv, 3))
    xs.append(L_mm)
    if len(xs) < 2:
        return None

    segs: List[Dict[str, float]] = []
    for xa, xb in zip(xs, xs[1:]):
        if xb - xa < 1.5:
            continue
        x_mid_pt = x0_f + (0.5 * (xa + xb) / mm_per_pt)
        span_r: List[float] = []
        for sx1, sy1, sx2, sy2 in (front_v.get("segs") or []):
            if abs(sy1 - sy2) < 0.25 and abs(sx2 - sx1) > 1.5:
                x_lo, x_hi = min(sx1, sx2), max(sx1, sx2)
                if x_lo - 1.5 <= x_mid_pt <= x_hi + 1.5:
                    r_cand = abs((y1_f - sy1) * mm_per_pt - cy_mm)
                    if r_cand > 1.5:
                        span_r.append(r_cand)
        if not span_r:
            continue
        r_out = round(max(span_r), 3)
        # Snap to matching explicit Ø leader within ±0.3 mm
        for lc in diam_leaders:
            if abs(float(lc["value_mm"]) / 2.0 - r_out) <= 0.3:
                r_out = round(float(lc["value_mm"]) / 2.0, 3)
                break
        # Merge consecutive equal-radius segments (e.g. a keyway end-line splits a single cylindrical step!)
        if segs and abs(segs[-1]["r_out"] - r_out) <= 0.05:
            segs[-1]["x1"] = round(xb, 3)
        else:
            segs.append({"x0": round(xa, 3), "x1": round(xb, 3), "r_in": 0.0, "r_out": r_out})

    if not segs:
        return None

    cham_leaders = [lc for lc in leaders if lc["kind"] == "chamfer"]
    chamfer_mm = float(cham_leaders[0]["value_mm"]) if cham_leaders else 0.0
    max_od = round(max(s["r_out"] * 2.0 for s in segs), 3)

    # Keyway honesty rule: if a keyway callout exists without explicit depth & length, stay NEEDS CLARIFICATION!
    kw_leaders = [lc for lc in leaders if lc["kind"] == "keyway"]
    if kw_leaders:
        kw_w = float(kw_leaders[0]["value_mm"])
        missing_info.append(
            f"Keyway ({kw_w:g} mm wide) detected without explicit depth/length — confirm keyway dimensions before VERIFIED."
        )

    features_meta: List[Dict[str, Any]] = [
        {
            "id": "outer_envelope",
            "feature_type": "outer_envelope",
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": max_od, "width_mm": L_mm, "height_mm": max_od},
        }
    ]
    for si, s in enumerate(segs):
        features_meta.append({
            "id": f"step_{si + 1}",
            "feature_type": "stepped_segment",
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"outer_diameter_mm": round(s["r_out"] * 2.0, 3), "length_mm": round(s["x1"] - s["x0"], 3)},
        })
    if chamfer_mm > 0.05:
        features_meta.append({
            "id": "chamfer_ends",
            "feature_type": "chamfer",
            "source_view": "front",
            "explicit_or_inferred": "explicit",
            "params": {"size_mm": round(chamfer_mm, 3)},
        })

    spec = ParametricModelSpec(
        part_type="multiview_feature_graph",
        part_name=f"Stepped Shaft (Ø{max_od:g} × L={L_mm:g} mm)",
        units="mm",
        projection=projection,
        length=max_od,
        width=L_mm,
        height=max_od,
        outer_diameter=max_od,
        inner_diameter=0.0,
        chamfer_size=round(chamfer_mm, 3),
        hole_pattern_type="none",
        hole_pattern_count=0,
        feature_graph={
            "source": "vector_pdf_single_view_shaft",
            "revolve_axis": "Y",
            "revolve_segments": segs,
        },
    )
    return spec, features_meta


# ---------------------------------------------------------------------------
# Phase 12 round 2 (worker G): bound-callout reconciliation, dual-unit
# scale correction, unarrowed-dimension binding, view-role variants and
# specific undetermined-geometry reasons.
#
# Invariant: a bound dimension (classifier binding evidence, see
# callout_classifier) is never silently ignored.  It is either consumed
# by a modeled spec/feature dimension within +/-0.1 mm (provenance
# recorded) or it blocks via missing_info.  Gates are unchanged.
# ---------------------------------------------------------------------------

import re as _re

_BOUND_TOL_MM = 0.1


def _dedupe_bound_callouts(bound: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Expand multi-value bound records and collapse per-token duplicates.

    The classifier marks every token of a dual pair, so one dimension
    arrives twice (once per printed token); merged rows carry `duals` /
    `values` lists.  Output: one record per distinct dimension with
    provenance (texts, bbox, reason).
    """
    out: List[Dict[str, Any]] = []
    seen: set = set()
    for rec in bound or []:
        expanded: List[Dict[str, Any]] = []
        if rec.get("duals"):
            for d in rec["duals"]:
                expanded.append({**rec, "value_mm": d.get("value_mm"), "dual": d,
                                 "texts": [d.get("primary_text"), d.get("secondary_text")]})
        elif rec.get("values") and len(rec["values"]) > 1:
            for v in rec["values"]:
                expanded.append({**rec, "value_mm": v.get("value_mm"),
                                 "texts": [v.get("text")]})
        else:
            expanded.append(dict(rec))
        for e in expanded:
            texts = tuple(sorted(str(t) for t in (e.get("texts") or [e.get("text")]) if t))
            val = e.get("value_mm")
            bbox_key = tuple(round(float(x), 1) for x in e["bbox"]) \
                if len(texts) < 2 and e.get("bbox") else ()
            key = (e.get("kind"), texts, bbox_key,
                   round(float(val), 4) if isinstance(val, (int, float)) else None,
                   e.get("value_deg"), e.get("fit"))
            if key in seen:
                continue
            seen.add(key)
            e.pop("duals", None)
            e.pop("values", None)
            out.append(e)
    return out


def _reattach_bound_tolerances(
    bound: List[Dict[str, Any]], remaining: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Restore a printed ± tolerance dropped during classification.

    The parser records ``tolerance: {plus, minus, text}`` on the
    remaining callout (e.g. text '100', tolerance text '100±0.2'),
    but the bound record built from it may carry only the nominal.
    Re-attach only on exact evidence: same printed text and same
    bbox, so a bracketed dual-unit partner's tolerance (different
    text/bbox, different unit) is never attached to the primary.
    The stated tolerance is part of the dimension specification;
    reconciliation then matches a modeled value inside it — the
    ±0.1 mm gate for untoleranced dims is unchanged.
    """
    by_key: Dict[Tuple[str, Tuple[float, ...]], Dict[str, Any]] = {}
    for c in remaining or []:
        if not isinstance(c, dict):
            continue
        tol = c.get("tolerance")
        if not isinstance(tol, dict) or not c.get("bbox"):
            continue
        key = (str(c.get("text") or "").strip(),
               tuple(round(float(x), 1) for x in c["bbox"]))
        by_key[key] = tol
    if not by_key:
        return bound
    for e in bound or []:
        if e.get("tolerance") is not None or not e.get("bbox"):
            continue
        if not isinstance(e.get("value_mm"), (int, float)):
            continue
        key = (str(e.get("text") or "").strip(),
               tuple(round(float(x), 1) for x in e["bbox"]))
        tol = by_key.get(key)
        if tol is None:
            continue
        plus, minus = tol.get("plus"), tol.get("minus")
        if isinstance(plus, (int, float)) \
                and isinstance(minus, (int, float)) \
                and float(plus) > 0 and float(minus) > 0:
            if abs(float(plus) - float(minus)) <= 1e-9:
                e["tolerance"] = float(plus)
            else:
                e["limit_min"] = round(float(e["value_mm"])
                                       - float(minus), 4)
                e["limit_max"] = round(float(e["value_mm"])
                                       + float(plus), 4)
            e["tolerance_text"] = tol.get("text")
    return bound


def _modeled_dim_values(
    spec: Optional[ParametricModelSpec],
    features_meta: List[Dict[str, Any]],
) -> Tuple[List[Tuple[float, str]], List[Tuple[float, str]]]:
    """(length values, angle values) actually modeled, with labels.

    Only builder-set geometry counts: spec fields with non-geometry
    defaults (outer_diameter=80 etc.) are included only when a revolve
    graph / matching feature proves the builder set them.
    """
    vals: List[Tuple[float, str]] = []
    angs: List[Tuple[float, str]] = []

    def add(v: Any, label: str) -> None:
        if isinstance(v, (int, float)) and float(v) > 0.01:
            vals.append((round(float(v), 4), label))

    if spec is None:
        for feat in features_meta or []:
            for k, v in (feat.get("params") or {}).items():
                if k == "angle_deg" and isinstance(v, (int, float)):
                    angs.append((float(v), f"feature:{feat.get('id')}.angle"))
                elif k != "count":
                    add(v, f"feature:{feat.get('id')}.{k}")
        return vals, angs
    add(spec.length, "spec.length")
    add(spec.width, "spec.width")
    add(spec.height, "spec.height")
    if spec.fillet_radius and spec.fillet_radius > 0.01:
        add(spec.fillet_radius, "spec.fillet_radius")
        add(2.0 * spec.fillet_radius, "spec.fillet_diameter")
    if spec.chamfer_size and spec.chamfer_size > 0.01:
        add(spec.chamfer_size, "spec.chamfer_size")
    fg = spec.feature_graph or {}
    segs = fg.get("revolve_segments") or []
    if segs:
        add(spec.outer_diameter, "spec.outer_diameter")
        add(spec.inner_diameter, "spec.inner_diameter")
        for i, s in enumerate(segs):
            add(2.0 * float(s.get("r_out", 0)), f"revolve_segment_{i + 1}.outer_diameter")
            add(2.0 * float(s.get("r_in", 0)), f"revolve_segment_{i + 1}.inner_diameter")
            if s.get("r_out0"):
                add(2.0 * float(s["r_out0"]), f"revolve_segment_{i + 1}.outer_diameter_start")
            if s.get("r_out1"):
                add(2.0 * float(s["r_out1"]), f"revolve_segment_{i + 1}.outer_diameter_end")
            if float(s.get("r_in", 0)) > 0:
                # Radial wall thickness is a commonly bound dimension.
                add(float(s.get("r_out", 0)) - float(s.get("r_in", 0)),
                    f"revolve_segment_{i + 1}.wall_thickness")
            add(abs(float(s.get("x1", 0)) - float(s.get("x0", 0))),
                f"revolve_segment_{i + 1}.axial_length")
            add(abs(float(s.get("x0", 0))), f"revolve_segment_{i + 1}.axial_start")
            add(abs(float(s.get("x1", 0))), f"revolve_segment_{i + 1}.axial_end")
    for bp in fg.get("bolt_patterns") or []:
        add(bp.get("pcd_mm"), "bolt_pattern.pcd")
        add(bp.get("hole_diameter_mm"), "bolt_pattern.hole_diameter")
    holes = list(spec.holes or [])
    for h in holes:
        add(h.diameter, f"hole:{h.id}.diameter")
        if h.depth:
            add(h.depth, f"hole:{h.id}.depth")
        # Hole position dims are commonly dimensioned from an edge/centre.
        add(abs(h.x), f"hole:{h.id}.x_from_centre")
        add(abs(h.y), f"hole:{h.id}.y_from_centre")
        add(spec.length / 2.0 - abs(h.x), f"hole:{h.id}.x_from_edge")
        add(spec.width / 2.0 - abs(h.y), f"hole:{h.id}.y_from_edge")
    for i, h1 in enumerate(holes):
        for h2 in holes[i + 1:]:
            add(abs(h1.x - h2.x), "hole_spacing_x")
            add(abs(h1.y - h2.y), "hole_spacing_y")
            add(math.hypot(h1.x - h2.x, h1.y - h2.y), "hole_spacing")
    for sl in spec.slots or []:
        add(getattr(sl, "length", None), "slot.length")
        add(getattr(sl, "width", None), "slot.width")
    poly = spec.profile_polygon or []
    if len(poly) >= 3:
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
        add(max(xs) - min(xs), "profile.width")
        add(max(ys) - min(ys), "profile.height")
        # Modeled profile vertex levels: position of each distinct
        # u/v level from the profile edges (step/pad heights and
        # notch positions dimensioned from an edge).
        for _vals, _ax in ((xs, "u"), (ys, "v")):
            for _lv in sorted({round(v, 3) for v in _vals}):
                add(_lv - min(_vals), f"profile.{_ax}_level_from_min")
                add(max(_vals) - _lv, f"profile.{_ax}_level_from_max")
        for i in range(len(poly)):
            x1, y1 = float(poly[i][0]), float(poly[i][1])
            x2, y2 = float(poly[(i + 1) % len(poly)][0]), float(poly[(i + 1) % len(poly)][1])
            add(math.hypot(x2 - x1, y2 - y1), f"profile.edge_{i + 1}")
            xp, yp = float(poly[i - 1][0]), float(poly[i - 1][1])
            v1 = (xp - x1, yp - y1)
            v2 = (x2 - x1, y2 - y1)
            n1, n2 = math.hypot(*v1), math.hypot(*v2)
            if n1 > 0.01 and n2 > 0.01:
                cosang = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
                angs.append((round(math.degrees(math.acos(cosang)), 3),
                             f"profile.interior_angle_{i + 1}"))
    op_centres: List[Tuple[float, float]] = []
    # World centres of modeled hole/slot/rect entities (sketch plane
    # origin + entity centre in the plane basis): pairwise per-axis
    # spacings are frame-invariant modeled positions (arc-slot /
    # hole-pattern position dims), unlike sketch coordinates alone
    # when the sketch origin carries the centre.
    world_centres: List[Tuple[str, Tuple[float, float, float]]] = []
    for op in spec.operations or []:
        opd = op.model_dump() if hasattr(op, "model_dump") else dict(op)
        params = opd.get("params") or {}
        add(params.get("depth"), f"operation:{opd.get('id')}.depth")
        plane = opd.get("sketch_plane") or {}
        origin = plane.get("origin") or [0.0, 0.0, 0.0]
        normal = plane.get("normal") or [0.0, 0.0, 1.0]
        x_dir = plane.get("x_dir") or [1.0, 0.0, 0.0]
        if len(origin) == 3 and len(normal) == 3 and len(x_dir) == 3:
            y_dir = (normal[1] * x_dir[2] - normal[2] * x_dir[1],
                     normal[2] * x_dir[0] - normal[0] * x_dir[2],
                     normal[0] * x_dir[1] - normal[1] * x_dir[0])
        else:
            origin, x_dir, y_dir = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], (0.0, 1.0, 0.0)
        for ent in opd.get("entities") or []:
            if ent.get("r"):
                add(2.0 * float(ent["r"]), f"operation:{opd.get('id')}.circle_diameter")
            if ent.get("kind") in ("circle", "slot", "rect") \
                    and isinstance(ent.get("cx"), (int, float)) \
                    and isinstance(ent.get("cy"), (int, float)):
                cx, cy = float(ent["cx"]), float(ent["cy"])
                if ent.get("kind") in ("circle", "slot"):
                    op_centres.append((cx, cy))
                    add(abs(cx),
                        f"operation:{opd.get('id')}.x_from_centre")
                    add(abs(cy),
                        f"operation:{opd.get('id')}.y_from_centre")
                world = tuple(float(origin[a]) + cx * float(x_dir[a])
                              + cy * float(y_dir[a]) for a in range(3))
                # No absolute world coordinates: builder frames have
                # arbitrary origins/offsets, so |coord| is not a
                # dimensioned position.  Pairwise spacings below are.
                world_centres.append((str(opd.get("id")), world))
            add(ent.get("w"), f"operation:{opd.get('id')}.rect_width")
            add(ent.get("h"), f"operation:{opd.get('id')}.rect_height")
            add(ent.get("length"), f"operation:{opd.get('id')}.slot_length")
            add(ent.get("width"), f"operation:{opd.get('id')}.slot_width")
            if ent.get("angle_deg") is not None:
                angs.append((float(ent["angle_deg"]), f"operation:{opd.get('id')}.angle"))
    for i, (x1, y1) in enumerate(op_centres):
        for x2, y2 in op_centres[i + 1:]:
            add(abs(x1 - x2), "operation_centre_spacing_x")
            add(abs(y1 - y2), "operation_centre_spacing_y")
    for i, (id1, w1) in enumerate(world_centres):
        for id2, w2 in world_centres[i + 1:]:
            if id1 == id2:
                continue
            for a, ax in enumerate("xyz"):
                add(abs(w1[a] - w2[a]),
                    f"operation_world_centre_spacing_{ax}")
    # Feature centre spacings per axis (placeholder [0,0,0] positions
    # and the outer envelope carry no position evidence).
    feat_centres = []
    for feat in features_meta or []:
        pos = feat.get("position_mm") or []
        if len(pos) == 3 and feat.get("feature_type") != "outer_envelope" \
                and any(abs(float(v)) > 1e-9 for v in pos):
            feat_centres.append((str(feat.get("id")),
                                 tuple(float(v) for v in pos)))
    for i, (id1, w1) in enumerate(feat_centres):
        for id2, w2 in feat_centres[i + 1:]:
            if id1 == id2:
                continue
            for a, ax in enumerate("xyz"):
                add(abs(w1[a] - w2[a]), f"feature_centre_spacing_{ax}")
    for feat in features_meta or []:
        for k, v in (feat.get("params") or {}).items():
            if k == "count":
                continue
            if k == "angle_deg" and isinstance(v, (int, float)):
                angs.append((float(v), f"feature:{feat.get('id')}.angle"))
            else:
                add(v, f"feature:{feat.get('id')}.{k}")
    return vals, angs


def _parse_thread_callout(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Thread designation -> major / tap-drill diameters (mm) + quantity.

    Metric M<d>x<pitch>: tap drill = d - pitch.  Inch a/b-TPI and
    #n-TPI: tap drill = major - 25.4/TPI.  Quantity from an explicit
    Nx prefix or the record quantity.  Returns None when no thread
    designation is present in the text.
    """
    text = str(rec.get("text") or "")
    upper = text.upper()
    qty = rec.get("quantity")
    qm = _re.match(r"\s*\(?(\d+)\s*[xX\u00d7]\b", text)
    if qm:
        qty = int(qm.group(1))
    qty = int(qty) if isinstance(qty, int) and qty > 0 else 1
    # Metric with explicit pitch: M<d>x<pitch> or the P-designation
    # M<d>-P<pitch> / M<d>P<pitch> (collet-chuck style).  The pitch
    # is part of the designation; tap drill = major - pitch.
    m = _re.search(r"\bM(\d+(?:\.\d+)?)\s*(?:[xX×]\s*|-\s*[Pp]\s*|[Pp]\s*)"
                   r"(\d+(?:\.\d+)?)", upper)
    if m:
        major, pitch = float(m.group(1)), float(m.group(2))
        return {"major_mm": major, "tap_drill_mm": round(major - pitch, 4),
                "pitch_mm": pitch, "quantity": qty,
                "designation": f"M{major:g}x{pitch:g}"}
    m = _re.search(r"\b(\d+)\s*/\s*(\d+)\s*-\s*(\d+)\b", text)
    if m:
        major = int(m.group(1)) / int(m.group(2)) * 25.4
        pitch = 25.4 / int(m.group(3))
        return {"major_mm": round(major, 4),
                "tap_drill_mm": round(major - pitch, 4),
                "pitch_mm": round(pitch, 4), "quantity": qty,
                "designation": f"{m.group(1)}/{m.group(2)}-{m.group(3)}"}
    m = _re.search(r"(\d+(?:\.\d+)?)\s*[\"\u2033]\s*[xX]\s*(\d+(?:\.\d+)?)\s*TPI",
                   text, _re.I)
    if m:
        major = float(m.group(1)) * 25.4
        pitch = 25.4 / float(m.group(2))
        return {"major_mm": round(major, 4),
                "tap_drill_mm": round(major - pitch, 4),
                "pitch_mm": round(pitch, 4), "quantity": qty,
                "designation": f"{m.group(1)}\"x{m.group(2)}TPI"}
    m = _re.search(r"(\d+(?:\.\d+)?)\s*[\"\u2033]\s*-\s*(\d+)\b", text)
    if m:
        major = float(m.group(1)) * 25.4
        pitch = 25.4 / int(m.group(2))
        return {"major_mm": round(major, 4),
                "tap_drill_mm": round(major - pitch, 4),
                "pitch_mm": round(pitch, 4), "quantity": qty,
                "designation": f"{m.group(1)}\"-{m.group(2)}"}
    m = _re.search(r"\bNO\.?\s*(\d+)\s*-\s*(\d+)", upper)
    if m:
        major = (0.060 + 0.013 * int(m.group(1))) * 25.4
        pitch = 25.4 / int(m.group(2))
        return {"major_mm": round(major, 4),
                "tap_drill_mm": round(major - pitch, 4),
                "pitch_mm": round(pitch, 4), "quantity": qty,
                "designation": f"No.{m.group(1)}-{m.group(2)}"}
    m = _re.search(r"#(\d+)\s*-\s*(\d+)\b", text)
    if m:
        major = (0.060 + 0.013 * int(m.group(1))) * 25.4
        pitch = 25.4 / int(m.group(2))
        return {"major_mm": round(major, 4),
                "tap_drill_mm": round(major - pitch, 4),
                "pitch_mm": round(pitch, 4), "quantity": qty,
                "designation": f"#{m.group(1)}-{m.group(2)}"}
    m = _re.search(r"\bM(\d+(?:\.\d+)?)\b", upper)
    if m and isinstance(rec.get("value_mm"), (int, float)):
        major = float(m.group(1))
        pitch = rec.get("pitch")
        if isinstance(pitch, (int, float)) and 0 < float(pitch) < major:
            pitch = float(pitch)
            return {"major_mm": major,
                    "tap_drill_mm": round(major - pitch, 4),
                    "pitch_mm": pitch, "quantity": qty,
                    "designation": f"M{major:g}x{pitch:g}"}
        return {"major_mm": major, "tap_drill_mm": None,
                "pitch_mm": None, "quantity": qty,
                "designation": f"M{major:g}"}
    return None


def _gauge_hole_callout(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Fastener-gauge hole callout -> nominal screw/rivet diameter.

    Forms: '#n CLEARANCE', '#n THRU [Nx]', '#n SCREW' (a hole sized
    for the gauge screw, no TPI = no thread in the part), and
    'a/b RIVET' / 'a/b CLEARANCE' (inch fraction).  The hole itself
    is dimensioned by its depiction/leader diameter; this returns
    only the fastener nominal the modeled hole must clear.
    """
    text = str(rec.get("text") or "")
    upper = text.upper()
    descriptor = str(rec.get("descriptor") or "").upper()
    qty = rec.get("quantity")
    qm = _re.search(r"\b(\d+)\s*[xX]\b", text)
    if qm and not isinstance(qty, int):
        qty = int(qm.group(1))
    qty = int(qty) if isinstance(qty, int) and qty > 0 else None
    gauge = rec.get("gauge")
    if not isinstance(gauge, int):
        gm = _re.search(r"#(\d+)\b(?!\s*-\s*\d)", text)
        gauge = int(gm.group(1)) if gm else None
    if gauge is not None and any(
            w in upper or w in descriptor
            for w in ("CLEARANCE", "THRU", "SCREW")):
        major = rec.get("screw_major_mm") or rec.get("major_mm")
        if not isinstance(major, (int, float)):
            major = (0.060 + 0.013 * gauge) * 25.4
        kind = ("CLEARANCE" if "CLEARANCE" in upper + descriptor
                else "THRU" if "THRU" in upper + descriptor else "SCREW")
        return {"nominal_mm": round(float(major), 4), "descriptor": kind,
                "quantity": qty, "designation": f"#{gauge} {kind}"}
    fm = _re.search(r"\b(\d+)\s*/\s*(\d+)\b", text)
    if fm and any(w in upper or w in descriptor
                  for w in ("RIVET", "CLEARANCE")) \
            and not _re.search(r"\d+\s*/\s*\d+\s*-\s*\d+", text):
        nominal = int(fm.group(1)) / int(fm.group(2)) * 25.4
        kind = "RIVET" if "RIVET" in upper + descriptor else "CLEARANCE"
        return {"nominal_mm": round(nominal, 4), "descriptor": kind,
                "quantity": qty,
                "designation": f"{fm.group(1)}/{fm.group(2)} {kind}"}
    return None


def _reconcile_bound_callouts(
    bound: List[Dict[str, Any]],
    spec: Optional[ParametricModelSpec],
    features_meta: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Annotate each bound dim consumed/unmatched; unmatched blocks.

    Match rule: modeled value within +/-0.1 mm (limit dims: modeled
    value inside [limit_min, limit_max] expanded by 0.1 mm; angles
    within 0.5 deg of a modeled angle).  Centerline/places/descriptor
    callouts with no dimensional value are consumed as annotations.
    A thread callout is consumed when a modeled bore diameter equals
    the thread major or tap-drill diameter within +/-0.1 mm (thread
    itself is not modeled; recorded engineer-visible in the bound
    record and spec.feature_graph).  Mating-hardware descriptors
    (CAP SCREW / FOR USE WITH) are consumed only by a modeled
    clearance hole/slot wider than the screw major diameter.
    Hex/depth callouts match only modeled hex/counterbore features,
    never coincidental values.  Quantity hole/qty dims additionally
    need that many modeled holes of the matched diameter.
    """
    vals, angs = _modeled_dim_values(spec, features_meta)
    spec_hole_dias: List[float] = []
    if spec is not None:
        spec_hole_dias += [float(h.diameter) for h in (spec.holes or [])]
        for bp in (spec.feature_graph or {}).get("bolt_patterns") or []:
            spec_hole_dias += [float(bp.get("hole_diameter_mm") or 0)] * int(bp.get("count") or 0)
    feat_hole_dias: List[float] = []
    for feat in features_meta or []:
        if "hole" in str(feat.get("feature_type") or "") \
                or str(feat.get("feature_type") or "") == "central_bore":
            d = (feat.get("params") or {}).get("diameter_mm")
            if isinstance(d, (int, float)):
                feat_hole_dias.append(float(d))
    # Spec holes, feature holes and hole operations describe the same
    # physical holes; take the most complete source (profile plates
    # carry holes only as operations, rect plates only as spec holes).
    op_hole_dias: List[float] = []
    op_slot_widths: List[float] = []
    if spec is not None:
        for op in spec.operations or []:
            opd = op.model_dump() if hasattr(op, "model_dump") else dict(op)
            for ent in opd.get("entities") or []:
                if ent.get("kind") == "circle" and ent.get("r") \
                        and str(opd.get("id") or "").startswith("hole"):
                    op_hole_dias.append(round(2.0 * float(ent["r"]), 4))
                if ent.get("kind") == "slot" \
                        and isinstance(ent.get("width"), (int, float)):
                    op_slot_widths.append(float(ent["width"]))
    hole_dias = max((spec_hole_dias, feat_hole_dias, op_hole_dias),
                    key=len)
    # Modeled bore diameters for thread reconciliation: holes plus
    # revolve inner diameters (central bore of a revolved part).
    bore_dias = list(hole_dias)
    if spec is not None:
        for seg in (spec.feature_graph or {}).get("revolve_segments") or []:
            if float(seg.get("r_in") or 0) > 0:
                bore_dias.append(round(2.0 * float(seg["r_in"]), 4))
    slot_widths = [
        float((f.get("params") or {}).get("width_mm"))
        for f in features_meta or []
        if "slot" in str(f.get("feature_type") or "")
        and isinstance((f.get("params") or {}).get("width_mm"), (int, float))
    ] + op_slot_widths
    # Modeled THRU hole diameters (blind holes never consume a
    # clearance/rivet/screw gauge callout: their depth would be
    # guessed).  Spec holes with depth None and through_hole
    # features are thru; hole operations on a plate whose spec
    # holes are absent are the thru cuts of that plate.
    thru_hole_dias: List[float] = []
    if spec is not None and spec.holes:
        thru_hole_dias = [float(h.diameter) for h in spec.holes
                          if not h.depth]
    if not thru_hole_dias:
        thru_hole_dias = [
            float((f.get("params") or {}).get("diameter_mm"))
            for f in features_meta or []
            if str(f.get("feature_type") or "") == "through_hole"
            and isinstance((f.get("params") or {}).get("diameter_mm"),
                           (int, float))]
    if not thru_hole_dias:
        thru_hole_dias = list(op_hole_dias)

    def _gauge_hole_match(gauge: Dict[str, Any]) \
            -> Optional[Tuple[float, int]]:
        """Modeled thru holes clearing the fastener nominal.

        Clearance/rivet/screw holes are drawn at the depiction
        diameter, which sits at or just above the fastener nominal
        (printed clearance sizes can round a hair below the gauge
        major, e.g. .163 in for #8).  Require one hole size in the
        clearance band and, when a quantity is stated, that many
        holes; anything else keeps blocking.
        """
        nominal = gauge["nominal_mm"]
        hits = [d for d in thru_hole_dias
                if nominal - 0.1 <= d <= nominal + 0.65]
        if not hits:
            return None
        if max(hits) - min(hits) > 0.15:
            return None  # two hole sizes in band: assignment ambiguous
        if gauge.get("quantity") and len(hits) < gauge["quantity"]:
            return None
        return round(sum(hits) / len(hits), 4), len(hits)

    def _thread_bore_match(thread: Dict[str, Any]) -> Optional[Tuple[str, float]]:
        for label, target in (("major", thread["major_mm"]),
                              ("tap_drill", thread.get("tap_drill_mm"))):
            if target is None:
                continue
            hits = [d for d in bore_dias if abs(d - target) <= _BOUND_TOL_MM]
            if len(hits) >= thread["quantity"]:
                return label, hits[0]
        # Thread depiction bore: modeled diameter strictly between tap
        # drill and major (drawn pitch/minor depiction), quantity exact.
        tap = thread.get("tap_drill_mm")
        if tap is not None and thread["major_mm"] - tap > 0.3:
            hits = [d for d in bore_dias
                    if tap + _BOUND_TOL_MM < d
                    < thread["major_mm"] - _BOUND_TOL_MM]
            if len(hits) >= thread["quantity"]:
                return "depiction", hits[0]
        return None

    # Thread designations present on the sheet (for valued dims that
    # dimension the thread major/tap diameter itself).
    sheet_threads = []
    for rec in bound:
        if str(rec.get("kind") or "") == "thread_callout":
            parsed_thread = _parse_thread_callout(rec)
            if parsed_thread:
                sheet_threads.append(parsed_thread)

    annotated: List[Dict[str, Any]] = []
    blocking: List[str] = []
    for rec in bound:
        e = dict(rec)
        kind = str(e.get("kind") or "bound_dimension")
        texts = e.get("texts") or [e.get("text")]
        prov = "/".join(str(t) for t in texts if t) or str(e.get("text") or kind)
        matched: Optional[str] = None
        delta: Optional[float] = None
        if kind in ("centerline_callout", "places_callout",
                    "descriptor_callout") \
                and not isinstance(e.get("value_mm"), (int, float)) \
                and e.get("value_deg") is None:
            matched = f"annotation:{kind}"
            e["note"] = ("No dimensional value — consumed as annotation; "
                         "the dimension it qualifies reconciles separately.")
        elif kind == "fit_callout" \
                and not isinstance(e.get("value_mm"), (int, float)):
            # ISO fit class alone carries no nominal: consumed only
            # when a nominal dimension on the sheet matches a modeled
            # hole diameter (the fit qualifies that modeled hole).
            _nominals = [float(b["value_mm"]) for b in bound
                         if isinstance(b.get("value_mm"), (int, float))]
            if any(abs(d - n) <= _BOUND_TOL_MM
                   for d in hole_dias for n in _nominals):
                matched = "annotation:fit_callout"
                e["note"] = ("Fit/tolerance class on a modeled hole whose "
                             "nominal dimension reconciles separately.")
        elif kind in ("hole_callout", "thread_callout") \
                and _gauge_hole_callout(e) is not None \
                and _parse_thread_callout(e) is None:
            # Gauge fastener hole ('#8 SCREW 13x' on a flat plate,
            # '#10 CLEARANCE', '5/32 RIVET', '#8 THRU 6x'): no TPI,
            # so no thread in the part — the modeled thru holes at
            # the depiction diameter are the feature.  Consumed
            # only by thru holes clearing the fastener nominal.
            gauge = _gauge_hole_callout(e)
            hit = _gauge_hole_match(gauge)
            if hit is not None:
                hole_d, n_holes = hit
                matched = "gauge_hole:thru_clearance"
                delta = round(hole_d - gauge["nominal_mm"], 4)
                e["note"] = (
                    f"{gauge['designation']} hole: {n_holes} modeled "
                    f"thru hole(s) Ø{hole_d:g} mm clear the "
                    f"Ø{gauge['nominal_mm']:g} mm fastener nominal "
                    f"(depiction diameter modeled; no thread/depth "
                    f"guessed).")
                e["gauge_hole"] = {**gauge, "modeled_diameter_mm": hole_d,
                                   "modeled_count": n_holes}
        elif kind == "thread_callout":
            thread = _parse_thread_callout(e)
            descriptor = str(e.get("descriptor") or "").upper()
            text_upper = str(e.get("text") or "").upper()
            is_hardware = "CAP SCREW" in descriptor \
                or "FOR USE WITH" in text_upper \
                or "Hardware equivalent" in str(e.get("reason") or "") \
                or bool(spec is not None
                        and (spec.feature_graph or {}).get("hex_socket_fasteners"))
            if thread is not None and is_hardware:
                clearances = [d for d in hole_dias + slot_widths
                              if thread["major_mm"] + _BOUND_TOL_MM < d
                              <= thread["major_mm"] + 2.5]
                if clearances:
                    matched = "descriptor:clearance_for_mating_hardware"
                    delta = round(clearances[0] - thread["major_mm"], 4)
                    e["note"] = (
                        f"Mating hardware {thread['designation']} "
                        f"(major Ø{thread['major_mm']:g} mm); modeled "
                        f"clearance Ø{clearances[0]:g} mm — no thread in part.")
                    e["thread"] = thread
            elif thread is not None:
                # Builder-modeled threaded blind hole: tap-diameter
                # cut at a determined end with an explicit callout
                # depth (never a guessed depth).  Consumed on the
                # feature evidence, not a coincidental bore value.
                _tfeat = next((
                    f for f in features_meta or []
                    if str(f.get("feature_type") or "")
                    == "threaded_blind_hole"
                    and isinstance((f.get("params") or {}).get(
                        "thread_major_mm"), (int, float))
                    and abs(float(f["params"]["thread_major_mm"])
                            - thread["major_mm"]) <= _BOUND_TOL_MM
                    and isinstance((f.get("params") or {}).get(
                        "depth_mm"), (int, float))), None)
                if _tfeat is not None:
                    _p = _tfeat["params"]
                    matched = "thread_blind_hole:tap_diameter_depth"
                    delta = 0.0
                    e["note"] = (
                        f"Thread {thread['designation']} not modeled "
                        f"as a thread form; modeled blind hole at tap "
                        f"Ø{float(_p.get('tap_diameter_mm') or _p.get('diameter_mm')):g} mm, "
                        f"depth {float(_p['depth_mm']):g} mm from the "
                        f"{_p.get('end', 'determined')} end "
                        f"({_p.get('depth_evidence', 'explicit depth callout')}).")
                    e["thread"] = thread
                hit = None if matched else _thread_bore_match(thread)
                if hit is None and thread["quantity"] == 1 and spec is not None:
                    # External thread: modeled outer band at the major
                    # or depiction diameter (thread not modeled).
                    _lo = (thread["tap_drill_mm"] - 0.4
                           if thread.get("tap_drill_mm") is not None
                           else thread["major_mm"] - _BOUND_TOL_MM)
                    _ods = [round(2.0 * float(seg["r_out"]), 4)
                            for seg in (spec.feature_graph or {}).get(
                                "revolve_segments") or []
                            if float(seg.get("r_out") or 0) > 0]
                    _ods += [float((f.get("params") or {}).get(
                                 "outer_diameter_mm"))
                             for f in features_meta or []
                             if isinstance((f.get("params") or {}).get(
                                 "outer_diameter_mm"), (int, float))]
                    _ext = [d for d in _ods
                            if _lo <= d <= thread["major_mm"] + 0.4]
                    if _ext:
                        matched = "thread_external:depiction_diameter"
                        delta = round(abs(_ext[0] - thread["major_mm"]), 4)
                        e["note"] = (
                            f"External thread {thread['designation']} not "
                            f"modeled; modeled outer band Ø{_ext[0]:g} mm "
                            f"is the thread major/depiction diameter "
                            f"(major Ø{thread['major_mm']:g} mm).")
                        e["thread"] = thread
                        fg = dict(spec.feature_graph or {})
                        notes_list = list(fg.get(
                            "thread_callouts_not_modeled") or [])
                        if e["note"] not in notes_list:
                            notes_list.append(e["note"])
                        fg["thread_callouts_not_modeled"] = notes_list
                        spec.feature_graph = fg
                if hit is not None:
                    label, bore = hit
                    matched = f"thread_bore:{label}_diameter"
                    delta = round(abs(bore - (
                        thread["major_mm"] if label == "major"
                        else thread["tap_drill_mm"])), 4)
                    e["note"] = (
                        f"Thread {thread['designation']} not modeled; "
                        f"modeled bore Ø{bore:g} mm equals thread "
                        f"{label.replace('_', '-')} diameter "
                        f"Ø{(thread['major_mm'] if label == 'major' else thread['tap_drill_mm']):g} mm."
                        if label != "depiction" else
                        f"Thread {thread['designation']} not modeled; "
                        f"modeled bore Ø{bore:g} mm lies between tap-drill "
                        f"Ø{thread['tap_drill_mm']:g} mm and major "
                        f"Ø{thread['major_mm']:g} mm (thread depiction).")
                    e["thread"] = thread
                    if spec is not None:
                        fg = dict(spec.feature_graph or {})
                        notes_list = list(fg.get("thread_callouts_not_modeled") or [])
                        if e["note"] not in notes_list:
                            notes_list.append(e["note"])
                        fg["thread_callouts_not_modeled"] = notes_list
                        spec.feature_graph = fg
            # Unparsed/unmatched thread callouts block below.
        elif kind == "stock_callout":
            # Stock thickness "t = 2.0": consumed only by a modeled
            # thickness value (feature thickness_mm / spec height on
            # a plate), never a coincidental extent.
            _sm = _re.search(r"(\d+(?:\.\d+)?)", str(e.get("text") or ""))
            if _sm:
                _sv = float(_sm.group(1))
                _hits = [(abs(mv - _sv), label) for mv, label in vals
                         if "thickness" in label and abs(mv - _sv) <= _BOUND_TOL_MM]
                if _hits:
                    matched, delta = min(_hits)[1], round(min(_hits)[0], 4)
                    e["note"] = f"Stock thickness {_sv:g} mm modeled."
        elif kind == "taper_callout":
            # Consumed only by a modeled tapered feature whose
            # diameter rate matches within 0.5% (printed rounding).
            _rate = e.get("taper_rate")
            for _f in features_meta or []:
                _p = _f.get("params") or {}
                _fr = _p.get("taper_rate")
                if isinstance(_rate, (int, float)) \
                        and isinstance(_fr, (int, float)) \
                        and abs(float(_fr) - float(_rate)) \
                        <= max(0.0005, 0.005 * float(_rate)):
                    matched = f"feature:{_f.get('id')}.taper_rate"
                    delta = round(abs(float(_fr) - float(_rate)), 6)
                    e["note"] = (
                        f"Taper rate {float(_rate):.5f} mm/mm "
                        f"modeled on {_f.get('id')} "
                        f"(Ø{float(_p.get('diameter_start_mm') or 0):g}"
                        f"→Ø{float(_p.get('diameter_end_mm') or 0):g} "
                        "mm).")
                    break
        elif kind == "angle_callout" and e.get("value_deg") is not None:
            for av, label in angs:
                if abs(av - float(e["value_deg"])) <= 0.5:
                    matched, delta = label, round(abs(av - float(e["value_deg"])), 3)
                    break
        elif kind in ("pattern_callout", "pcd_dimension",
                      "chamfer_callout", "fit_fragment"):
            # Phase 21: kind-specific consumption. A pattern/PCD/
            # chamfer value matching some modeled extent by
            # coincidence is NOT consumption; only the modeled
            # feature itself (bolt pattern count+PCD, holes on a
            # common circle, modeled chamfer size) consumes it.
            # A fit fragment (no nominal) never consumes here.
            _bps = []
            if spec is not None:
                _bps = list((spec.feature_graph or {}).get(
                    "bolt_patterns") or [])
            _holes_xy = [(float(h.x), float(h.y), float(h.diameter))
                         for h in (spec.holes or [])] if spec else []

            def _circle_pcd():
                if len(_holes_xy) < 3:
                    return None
                cx = sum(h[0] for h in _holes_xy) / len(_holes_xy)
                cy = sum(h[1] for h in _holes_xy) / len(_holes_xy)
                radii = [math.hypot(h[0] - cx, h[1] - cy)
                         for h in _holes_xy]
                if max(radii) - min(radii) <= _BOUND_TOL_MM \
                        and radii[0] > 0.1:
                    return 2.0 * sum(radii) / len(radii)
                return None

            _circ = _circle_pcd()
            if kind == "chamfer_callout":
                _target = e.get("value_mm")
                if isinstance(_target, (int, float)):
                    for mv, label in vals:
                        if "chamfer" in label and abs(
                                mv - float(_target)) <= _BOUND_TOL_MM:
                            matched, delta = label, round(
                                abs(mv - float(_target)), 4)
                            e["note"] = (
                                f"Chamfer leg {float(_target):g} mm "
                                f"modeled ({label}); edge location "
                                f"from builder evidence.")
                            break
            elif kind == "pcd_dimension":
                _target = e.get("value_mm")
                if isinstance(_target, (int, float)):
                    for bp in _bps:
                        if isinstance(bp.get("pcd_mm"), (int, float)) \
                                and abs(float(bp["pcd_mm"])
                                        - float(_target)) \
                                <= _BOUND_TOL_MM:
                            matched = "bolt_pattern.pcd"
                            delta = round(abs(float(bp["pcd_mm"])
                                              - float(_target)), 4)
                            e["note"] = (
                                f"Pitch circle Ø{float(_target):g} mm "
                                f"modeled as bolt pattern "
                                f"({bp.get('count')} holes).")
                            break
                    if matched is None and _circ is not None and abs(
                            _circ - float(_target)) <= _BOUND_TOL_MM:
                        matched = "holes_on_pitch_circle"
                        delta = round(abs(_circ - float(_target)), 4)
                        e["note"] = (
                            f"{len(_holes_xy)} modeled holes lie on "
                            f"Ø{_circ:g} mm pitch circle.")
            elif kind == "pattern_callout":
                _qty = e.get("quantity")
                _pcd = e.get("pcd_mm")
                _pval = e.get("pattern_value_mm")
                _hole_d = e.get("hole_diameter_mm")
                for bp in _bps:
                    if _qty and int(bp.get("count") or 0) != int(_qty):
                        continue
                    if isinstance(_pcd, (int, float)) and not (
                            isinstance(bp.get("pcd_mm"), (int, float))
                            and abs(float(bp["pcd_mm"]) - float(_pcd))
                            <= _BOUND_TOL_MM):
                        continue
                    if isinstance(_hole_d, (int, float)) and not (
                            isinstance(bp.get("hole_diameter_mm"),
                                       (int, float))
                            and abs(float(bp["hole_diameter_mm"])
                                    - float(_hole_d))
                            <= _BOUND_TOL_MM):
                        continue
                    if isinstance(_pval, (int, float)) and not any(
                            isinstance(bp.get(k), (int, float))
                            and abs(float(bp[k]) - float(_pval))
                            <= _BOUND_TOL_MM
                            for k in ("pcd_mm", "hole_diameter_mm")):
                        continue
                    matched = "bolt_pattern"
                    delta = 0.0
                    e["note"] = (
                        f"Pattern modeled as bolt pattern "
                        f"({bp.get('count')}x Ø"
                        f"{float(bp.get('hole_diameter_mm') or 0):g} "
                        f"on Ø{float(bp.get('pcd_mm') or 0):g} PCD).")
                    break
                if matched is None and _circ is not None and (
                        not _qty or len(_holes_xy) == int(_qty)) and (
                        not isinstance(_pcd, (int, float))
                        or abs(_circ - float(_pcd)) <= _BOUND_TOL_MM) \
                        and (not isinstance(_pval, (int, float))
                             or abs(_circ - float(_pval))
                             <= _BOUND_TOL_MM
                             or any(abs(h[2] - float(_pval))
                                    <= _BOUND_TOL_MM
                                    for h in _holes_xy)):
                    matched = "holes_on_pitch_circle"
                    delta = 0.0
                    e["note"] = (
                        f"{len(_holes_xy)} modeled holes lie equally "
                        f"on Ø{_circ:g} mm pitch circle.")
            # fit_fragment: matched stays None (precise blocker).
        elif isinstance(e.get("value_mm"), (int, float)):
            target = float(e["value_mm"])
            lo = e.get("limit_min")
            hi = e.get("limit_max")
            # Explicit ± tolerance on the dimension itself (e.g.
            # 120±0.3 pattern diagonal): a modeled value inside the
            # stated band matches the dimension as specified, the
            # same rule as limit dims below.
            if lo is None and hi is None and e.get("unit") in (None, "mm"):
                _tol = e.get("tolerance")
                if isinstance(_tol, dict):
                    _plus, _minus = _tol.get("plus"), _tol.get("minus")
                    if isinstance(_plus, (int, float)) \
                            and isinstance(_minus, (int, float)) \
                            and float(_plus) > 0 and float(_minus) > 0:
                        lo = target - float(_minus)
                        hi = target + float(_plus)
                elif isinstance(_tol, (int, float)) and float(_tol) > 0:
                    lo = target - float(_tol)
                    hi = target + float(_tol)
                else:
                    # Tolerance printed in the bound text itself
                    # ('100±0.2') with no separate field.
                    _tm = _re.search(
                        r"(\d+(?:\.\d+)?)\s*±\s*(\d+(?:\.\d+)?)",
                        str(e.get("text") or ""))
                    if _tm and abs(float(_tm.group(1)) - target) <= 0.1:
                        lo = target - float(_tm.group(2))
                        hi = target + float(_tm.group(2))
            # Printed-precision tolerance: a 2-decimal inch label is
            # rounded to ±0.005 in (±0.127 mm), so matching within
            # that rounding interval is exact, not a loosened gate.
            tol = _BOUND_TOL_MM
            if e.get("unit") == "in" \
                    and isinstance(e.get("nominal"), (int, float)):
                nom = repr(float(e["nominal"]))
                decimals = len(nom.split(".")[1]) if "." in nom else 0
                tol = max(tol, 0.5 * (10 ** -decimals) * 25.4)
            best: Optional[Tuple[float, str]] = None
            for mv, label in vals:
                # A hole callout is consumed only by a modeled hole
                # diameter, never by a coincidental fillet/level value.
                if kind == "hole_callout" and not any(
                        w in label for w in ("hole", "diameter")) \
                        and not ("HEX" in str(e.get("text") or "").upper()
                                 and "hex" in label):
                    continue
                # Hex across-flats only by a modeled hex feature;
                # depth only by a modeled counterbore/blind depth.
                if kind == "hex_callout" and "hex" not in label:
                    continue
                # Phase 26: keyway/setscrew/groove callouts are
                # consumed only by a modeled feature of the same
                # kind, never by a coincidental segment length /
                # envelope value (a setscrew matched to an axial
                # length is silently-wrong consumption).
                _kind_word = {"keyway_callout": "keyway",
                              "setscrew_callout": "setscrew",
                              "groove_callout": "groove"}.get(kind)
                if _kind_word and _kind_word not in label.lower():
                    continue
                if kind == "depth_callout" and (not any(
                        w in label for w in ("counterbore", "blind"))
                        or label.startswith("operation:")):
                    # Operation depth includes sketch-plane offset; only
                    # feature counterbore/blind depths are true depths.
                    continue
                if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) \
                        and e.get("unit") in (None, "mm"):
                    d = 0.0 if lo - _BOUND_TOL_MM <= mv <= hi + _BOUND_TOL_MM \
                        else min(abs(mv - lo), abs(mv - hi))
                else:
                    d = abs(mv - target)
                if d <= tol + 1e-9 and (best is None or d < best[0]):
                    best = (d, label)
            if best is not None:
                matched, delta = best[1], round(best[0], 4)
                # Phase 27: a keyway callout (width x depth) is
                # consumed only by a modeled hub keyway matching
                # BOTH width and depth; a setscrew callout only
                # when that many modeled setscrew holes match the
                # thread major diameter.  Width/diameter alone is
                # not consumption.
                if kind == "keyway_callout":
                    _kw_feats = [
                        f for f in features_meta or []
                        if str(f.get("feature_type") or "")
                        == "hub_keyway"
                        and isinstance((f.get("params") or {}).get(
                            "width_mm"), (int, float))
                        and abs(float(f["params"]["width_mm"])
                                - target) <= _BOUND_TOL_MM
                        and (not isinstance(e.get("depth_mm"),
                                            (int, float))
                             or (isinstance((f.get("params") or {})
                                            .get("depth_mm"),
                                            (int, float))
                                 and abs(float(f["params"]
                                               ["depth_mm"])
                                         - float(e["depth_mm"]))
                                 <= _BOUND_TOL_MM))]
                    if not _kw_feats:
                        matched = None
                    else:
                        _p = _kw_feats[0]["params"]
                        e["note"] = (
                            f"Hub keyway {float(_p['width_mm']):g} x "
                            f"{float(_p.get('depth_mm') or 0):g} mm "
                            f"modeled ({len(_kw_feats)} extent(s), "
                            f"{_p.get('depth_convention', '')} depth "
                            f"convention, T="
                            f"{float(_p.get('t_mm') or 0):g} mm).")
                if kind == "setscrew_callout":
                    _ss_feats = [
                        f for f in features_meta or []
                        if str(f.get("feature_type") or "")
                        == "setscrew_hole"
                        and isinstance((f.get("params") or {}).get(
                            "diameter_mm"), (int, float))
                        and abs(float(f["params"]["diameter_mm"])
                                - target) <= _BOUND_TOL_MM]
                    _qty_ss = e.get("quantity")
                    if not _ss_feats or (
                            isinstance(_qty_ss, int) and _qty_ss > 0
                            and len(_ss_feats) != _qty_ss):
                        matched = None
                        if isinstance(_qty_ss, int) and _qty_ss > 0:
                            e["quantity_mismatch"] = {
                                "required": _qty_ss,
                                "modeled": len(_ss_feats)}
                    else:
                        e["note"] = (
                            f"{len(_ss_feats)} setscrew radial "
                            f"hole(s) Ø{target:g} mm modeled "
                            "(thread major; thread form not "
                            "modeled) at depiction-evidenced "
                            "axial/angular positions.")
                # Phase 27: quantity Ø leader consumed by modeled
                # corner arcs (diameter = 2x corner radius, count
                # >= quantity), never by holes of another size.
                if kind in ("diameter_dimension", "hole_callout") \
                        and isinstance(e.get("quantity"), int) \
                        and e["quantity"] >= 2:
                    _arc_feats = [
                        f for f in features_meta or []
                        if str(f.get("feature_type") or "")
                        == "corner_arc"
                        and isinstance((f.get("params") or {}).get(
                            "diameter_mm"), (int, float))
                        and abs(float(f["params"]["diameter_mm"])
                                - target) <= _BOUND_TOL_MM
                        and int((f.get("params") or {}).get(
                            "count") or 0) >= e["quantity"]]
                    if _arc_feats:
                        matched = (f"feature:{_arc_feats[0]['id']}"
                                   ".corner_arc_diameter")
                        delta = 0.0
                        e["note"] = (
                            f"{e['quantity']}x Ø{target:g} mm "
                            f"corner arcs R{target / 2:g} mm "
                            "modeled (profile corners, not holes).")
                    elif kind == "diameter_dimension":
                        # Quantity Ø leader with neither that many
                        # holes nor corner arcs: diameter value
                        # alone is not consumption.
                        _n_holes = sum(
                            1 for d in hole_dias
                            if abs(d - target) <= _BOUND_TOL_MM)
                        if _n_holes < e["quantity"]:
                            matched = None
                            e["quantity_mismatch"] = {
                                "required": e["quantity"],
                                "modeled": _n_holes}
                qty = e.get("quantity")
                if kind in ("hole_callout", "quantity_dimension") \
                        and isinstance(qty, int) and qty > 1 \
                        and "corner_arc" not in matched \
                        and any(w in matched for w in ("hole", "diameter")):
                    n_modeled = max(
                        sum(1 for d in hole_dias if abs(d - target) <= _BOUND_TOL_MM),
                        sum(1 for f in features_meta or []
                            if isinstance((f.get("params") or {}).get("diameter_mm"), (int, float))
                            and abs(float(f["params"]["diameter_mm"]) - target) <= _BOUND_TOL_MM))
                    if n_modeled < qty:
                        matched = None
                        e["quantity_mismatch"] = {"required": qty, "modeled": n_modeled}
            if matched is None:
                # A valued dim dimensioning a thread major/tap diameter
                # is consumed with the thread when the modeled bore
                # matches that thread (same provenance rule).
                for thread in sheet_threads:
                    for label, tval in (("major", thread["major_mm"]),
                                        ("tap_drill", thread.get("tap_drill_mm"))):
                        if tval is not None and abs(target - tval) <= _BOUND_TOL_MM \
                                and _thread_bore_match(thread) is not None:
                            matched = f"thread_dimension:{label}_diameter"
                            delta = round(abs(target - tval), 4)
                            e["note"] = (
                                f"Dimensions thread {thread['designation']} "
                                f"{label.replace('_', '-')} diameter; thread "
                                "not modeled, bore matches (see thread callout).")
                            break
                    if matched is not None:
                        break
        e["consumed"] = matched is not None
        e["matched_to"] = matched
        e["match_delta_mm"] = delta
        annotated.append(e)
        if matched is None:
            if isinstance(e.get("value_mm"), (int, float)):
                desc = f"{float(e['value_mm']):g} mm"
            elif e.get("value_deg") is not None:
                desc = f"{float(e['value_deg']):g}°"
            else:
                desc = kind.replace("_", " ")
            extra = ""
            if e.get("quantity_mismatch"):
                qm = e["quantity_mismatch"]
                extra = f" (quantity {qm['required']} required, {qm['modeled']} modeled)"
            blocking.append(
                f"Bound dimension '{prov}' ({kind}, {desc}) is not modeled "
                f"within ±0.1 mm{extra} — confirm/model this feature before VERIFIED."
            )
    # Dual-dimension secondary (bracketed conversion of the primary):
    # one dimension printed twice.  Consumed exactly when its primary
    # partner is consumed; the primary value is authoritative (the
    # bracketed conversion is rounded, e.g. 5.7 mm / [0.23 in]).
    by_text = {str(e.get("text")): e for e in annotated}
    for e in annotated:
        if e.get("consumed") or e.get("dual_role") != "secondary":
            continue
        partner = by_text.get(str(e.get("dual_partner_text")))
        if partner is not None and partner.get("consumed"):
            e["consumed"] = True
            e["matched_to"] = partner.get("matched_to")
            e["note"] = ("Bracketed dual conversion of consumed primary "
                         f"'{e.get('dual_partner_text')}'.")
    # Rebuild blocking from still-unconsumed entries.
    blocking = []
    _thread_questions = set()
    if spec is not None:
        _thread_questions = set((spec.feature_graph or {}).get(
            "thread_unmodeled_questions") or [])
    for e in annotated:
        if e.get("consumed"):
            continue
        if _thread_questions and str(e.get("kind") or "") == "thread_callout":
            _pt = _parse_thread_callout(e)
            if _pt and _pt["designation"] in _thread_questions:
                continue  # builder asked one precise question already
        _covered = set((spec.feature_graph or {}).get(
            "bound_question_texts") or []) if spec is not None else set()
        if str(e.get("text") or "") in _covered:
            continue  # builder asked one precise question already
        kind = str(e.get("kind") or "")
        prov = str(e.get("text") or kind)
        if isinstance(e.get("value_mm"), (int, float)):
            desc = f"{float(e['value_mm']):g} mm"
        elif e.get("value_deg") is not None:
            desc = f"{float(e['value_deg']):g}°"
        else:
            desc = kind.replace("_", " ")
        extra = ""
        if e.get("quantity_mismatch"):
            qm = e["quantity_mismatch"]
            extra = (f" (quantity {qm['required']} required, "
                     f"{qm['modeled']} modeled)")
        blocking.append(
            f"Bound dimension '{prov}' ({kind}, {desc}) is not modeled "
            f"within ±0.1 mm{extra} — confirm/model this feature before VERIFIED.")
    return annotated, blocking


def _unmodeled_thread_questions(
        bound: List[Dict[str, Any]]) -> List[str]:
    """Precise questions for bound thread/counterbore callouts.

    Used when no solid could be built: each thread callout becomes
    one question naming quantity, designation and any dimensioned
    counterbore depth, asking only what is actually undetermined
    (which pitch circle / hole positions it belongs to and the
    through/thread depth) instead of a generic unmodeled list.
    Pitch-circle values bound on the sheet are named as candidates;
    no assignment is guessed.
    """
    pcds = sorted({float(b["value_mm"]) for b in bound or []
                   if b.get("kind") == "pcd_dimension"
                   and isinstance(b.get("value_mm"), (int, float))})
    out: List[str] = []
    for rec in bound or []:
        if rec.get("kind") != "thread_callout" or rec.get("consumed"):
            continue
        thread = _parse_thread_callout(rec)
        if thread is None:
            continue
        text = str(rec.get("text") or "")
        qty = thread["quantity"]
        qm = _re.match(r"\s*\(?(\d+)\s*[-xX×]\s*(?:For\b)?", text)
        if qm:
            qty = int(qm.group(1))
        cb = _re.search(
            r"COUNTERBORE\s*(?:DEPTH|DEEP|DP\.?)?\s*(\d+(?:\.\d+)?)",
            text, _re.IGNORECASE)
        hardware = bool(_re.search(
            r"CAP\s*SCREW|FOR\s+USE\s+WITH", text, _re.IGNORECASE))
        desc = f"{qty}× {thread['designation']}"
        if cb:
            desc += f" counterbored hole(s), counterbore depth {float(cb.group(1)):g} mm dimensioned"
        elif hardware:
            desc += " mating-hardware clearance hole(s)"
        else:
            desc += " threaded hole(s)"
        ask = ("confirm which pitch circle / hole positions they "
               "belong to" if pcds else
               "confirm hole positions")
        if pcds:
            ask += (f" (bound P.C.D. value(s): "
                    f"{', '.join(f'{p:g}' for p in pcds)} mm)")
        ask += (" and the counterbore/through diameters"
                if cb else " and thread depth (or THRU)")
        out.append(f"{desc} not modeled (no solid built) — {ask} "
                   "before VERIFIED; no position/depth guessed.")
    return out


def _correct_dual_unit_scale(
    parsed: Dict[str, Any], bound: List[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Fix a dual-unit sheet where the parser consumed the wrong side.

    Evidence: >=2 parsed linear dims whose raw label equals a bound
    dual dimension's value_mm (the mm side) while the parser converted
    it as inches (value_mm == raw*25.4), covering at least half the
    linear dims — or the symmetric mm/in swap.  The bound inch/mm
    partner left in remaining callouts is the proof; without it nothing
    changes.  Rescales mm_per_pt and the affected dims by 25.4.

    Only genuine dual-unit partners count as evidence: a
    dual_unit_dimension record, or an explicit-unit/depth record whose
    stated unit is the *other* unit.  Same-sheet bound dims (fit,
    tolerance, quantity, thread, ...) carry value_mm in the sheet unit,
    so a raw label equalling one is exactly what a correctly parsed
    sheet looks like — counting those would "correct" every mm sheet
    whose fit/quantity nominals match its linear labels by 25.4x.
    """
    linear = parsed.get("linear_dims") or []
    leaders = parsed.get("leader_callouts") or []
    if len(linear) < 2 or not parsed.get("mm_per_pt"):
        return None
    unit = str(parsed.get("unit_used") or "")

    def _partner_raw_values(from_unit: str) -> List[float]:
        """Raw-label values the bound partners prove, in the true unit.

        from_unit "in" (labels are really mm): partner mm value.
        from_unit "mm" (labels are really inches): partner inch value
        (explicit-inch nominal, or dual record's mm value / 25.4).
        """
        other = "mm" if from_unit == "in" else "in"
        vals: List[float] = []
        for b in bound:
            kind = str(b.get("kind") or "")
            if kind == "dual_unit_dimension" \
                    and isinstance(b.get("value_mm"), (int, float)):
                vals.append(float(b["value_mm"]) if from_unit == "in"
                            else float(b["value_mm"]) / 25.4)
            elif kind in ("explicit_unit_dimension", "depth_callout") \
                    and str(b.get("unit") or "") == other:
                if from_unit == "in" \
                        and isinstance(b.get("value_mm"), (int, float)):
                    vals.append(float(b["value_mm"]))
                elif from_unit == "mm" \
                        and isinstance(b.get("nominal"), (int, float)):
                    vals.append(float(b["nominal"]))
        return vals

    for from_unit, factor in (("in", 1.0 / 25.4), ("mm", 25.4)):
        if unit != from_unit:
            continue
        bound_vals = _partner_raw_values(from_unit)
        if not bound_vals:
            continue
        hits = []
        for ld in linear:
            raw = float(ld.get("value_raw") or 0)
            val = float(ld.get("value_mm") or 0)
            # Parser applied the sheet unit to a label that is already
            # the bound dimension's mm value (or its inch partner).
            expected = raw * 25.4 if from_unit == "in" else raw
            if abs(val - expected) > 0.11:
                continue
            if any(abs(raw - bv) <= 0.11 for bv in bound_vals):
                hits.append(ld)
        if len(hits) < 2 or len(hits) < 0.5 * len(linear):
            continue
        for ld in hits:
            ld["value_mm"] = round(float(ld["value_raw"]), 4) if from_unit == "in" \
                else round(float(ld["value_raw"]) * 25.4, 4)
            ld["dual_unit_corrected"] = True
        for lc in leaders:
            raw = float(lc.get("value_raw") or 0)
            if any(abs(raw - bv) <= 0.11 for bv in bound_vals):
                lc["value_mm"] = round(raw, 4) if from_unit == "in" else round(raw * 25.4, 4)
                lc["dual_unit_corrected"] = True
        parsed["mm_per_pt"] = float(parsed["mm_per_pt"]) * factor
        parsed["unit_used"] = "mm" if from_unit == "in" else "in"
        parsed["issues"] = [
            m for m in (parsed.get("issues") or [])
            if "disagrees with measured span" not in m
        ]
        return {"from_unit": from_unit, "corrected_dims": len(hits),
                "evidence": "bound dual-unit partners match raw labels as mm values"}
    return None


_BARE_NUM = _re.compile(r"^[Ø⌀∅]?\s*(\d+(?:\.\d+)?|\.\d+)$")


def _bind_unarrowed_dimensions(
    sheet: Dict[str, Any], parsed: Dict[str, Any],
    classified: Dict[str, Any], bound: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Bind bare numeric dims on a sheet with no usable arrowheads.

    Generic evidence chain: explicit sheet unit + >=3 bare numeric
    tokens (or bound dims) that match geometric measures (circle
    diameters, view extents, HV level spacings) at ONE common scale
    within 0.5% printed rounding.  On success the scale is calibrated,
    circle/extent tokens become leader/linear dims, and every token is
    recorded as a bound callout with its matched measure as provenance.
    Anything weaker returns None and the sheet stays unhandled/blocked.
    """
    existing_scale = float(parsed["mm_per_pt"]) \
        if parsed.get("scale_calibrated") and parsed.get("mm_per_pt") else None
    if not parsed.get("unit_explicit"):
        return None
    unit = str(parsed.get("unit_used") or "mm")
    per_unit = 25.4 if unit == "in" else 1.0
    # Phase 22: sheet furniture never binds as a dimension.  Tokens
    # the classifier proved non-geometric (frame zone grid, title
    # block), frame-grid labels detected spatially on the sheet
    # words, and ordinate-chain positions (already bound as datum
    # positions, not circle/extent guesses) are excluded by
    # text+bbox identity.
    def _same_token(txt, bbox, other_text, other_bbox):
        if str(txt).strip() != str(other_text or "").strip():
            return False
        if not bbox or not other_bbox:
            return True
        try:
            return (abs(float(bbox[0]) - float(other_bbox[0])) <= 3.0
                    and abs(float(bbox[1]) - float(other_bbox[1])) <= 3.0)
        except (TypeError, ValueError, IndexError):
            return False

    _excluded_tokens = [
        (e.get("text"), e.get("bbox"))
        for e in classified.get("non_geometric_callouts") or []]
    try:
        from app.services.geometry_assignment import frame_grid_indexes
        _words = sheet.get("words") or []
        for _i in frame_grid_indexes(_words):
            _w = _words[_i]
            _excluded_tokens.append(
                (str(_w[4]).strip(),
                 [float(_w[0]), float(_w[1]), float(_w[2]),
                  float(_w[3])]))
    except Exception:
        pass
    _excluded_tokens += [
        (ld.get("raw_text"), ld.get("bbox"))
        for ld in parsed.get("linear_dims") or []
        if ld.get("source") == "ordinate_dimension"]
    tokens: List[Dict[str, Any]] = []
    for c in parsed.get("remaining_callouts") or []:
        txt = str(c.get("text") if isinstance(c, dict) else c).strip()
        m = _BARE_NUM.match(txt)
        if m and float(m.group(1)) > 0:
            _bbox = c.get("bbox") if isinstance(c, dict) else None
            if any(_same_token(txt, _bbox, t, b)
                   for t, b in _excluded_tokens):
                continue
            tokens.append({"text": txt, "value_mm": float(m.group(1)) * per_unit,
                           "bbox": _bbox})
    for b in bound:
        if b.get("kind") == "ordinate_dimension":
            continue  # datum position, not an unarrowed extent guess
        if isinstance(b.get("value_mm"), (int, float)) and float(b["value_mm"]) > 0:
            tokens.append({"text": str(b.get("text") or ""), "value_mm": float(b["value_mm"]),
                           "bbox": b.get("bbox"), "already_bound": True})
    # Dedupe identical printed values (same dim listed once).
    uniq: Dict[float, Dict[str, Any]] = {}
    for t in tokens:
        uniq.setdefault(round(t["value_mm"], 4), t)
    tokens = list(uniq.values())
    if len(tokens) < (1 if existing_scale else 3):
        return None

    measures: List[Dict[str, Any]] = []  # pt sizes with provenance
    for v in sheet.get("views") or []:
        vt = v.get("view_type")
        for c in v.get("circles") or []:
            measures.append({"pt": float(c["diameter"]), "kind": "circle_diameter",
                             "view_type": vt})
        measures.append({"pt": float(v["w"]), "kind": "view_width", "view_type": vt})
        measures.append({"pt": float(v["h"]), "kind": "view_height", "view_type": vt})
        h_lvls, v_lvls = _view_hv_levels(v, 1.0)
        h_lvls = sorted(set(h_lvls) | {0.0, float(v["h"])})
        v_lvls = sorted(set(v_lvls) | {0.0, float(v["w"])})
        for lvls, axis in ((h_lvls, "V"), (v_lvls, "H")):
            for i in range(len(lvls)):
                for j in range(i + 1, len(lvls)):
                    if lvls[j] - lvls[i] > 2.0:
                        measures.append({"pt": lvls[j] - lvls[i], "kind": "level_spacing",
                                         "view_type": vt, "axis": axis})
    if not measures:
        return None

    # Phase 29 dense-sheet speed: identical pt measures are
    # interchangeable for matching (first provenance wins, as
    # before); match_at bisects sorted pts instead of scanning
    # every measure per token. Candidate scales are deduped, and
    # on dense sheets (tokens x measures huge: catalog tables)
    # candidate scales must anchor on a circle diameter / view
    # extent -- level spacings still count as matches, but a scale
    # corroborated only by table-grid spacings is not calibration
    # evidence. Safe direction: may refuse, never silently wrong.
    _seen_pt: Dict[Tuple[float, bool], Dict[str, Any]] = {}
    for ms in measures:
        _seen_pt.setdefault(
            (round(float(ms["pt"]), 3),
             ms["kind"] == "level_spacing"), ms)
    measures = list(_seen_pt.values())
    import bisect as _bisect
    _sorted = sorted(
        (ms for ms in measures
         if not (existing_scale and ms["kind"] == "level_spacing")),
        key=lambda ms: ms["pt"])
    _sorted_pts = [ms["pt"] for ms in _sorted]

    def match_at(scale: float) -> List[Tuple[Dict[str, Any], Dict[str, Any], float]]:
        out = []
        for t in tokens:
            if scale <= 0:
                continue
            target = t["value_mm"] / scale
            i = _bisect.bisect_left(_sorted_pts, target)
            best = None
            for j in (i - 1, i):
                if 0 <= j < len(_sorted):
                    ms = _sorted[j]
                    rel = abs(ms["pt"] * scale - t["value_mm"]) / \
                        max(t["value_mm"], 1e-9)
                    if rel <= 0.005 and (best is None or rel < best[2]):
                        best = (t, ms, rel)
            if best:
                out.append(best)
        return out

    best_matches: List[Tuple[Dict[str, Any], Dict[str, Any], float]] = []
    best_scale = existing_scale or 0.0
    if existing_scale:
        best_matches = match_at(existing_scale)
    _anchors = measures
    if len(tokens) * len(measures) > 2_000_000:
        _anchors = [ms for ms in measures
                    if ms["kind"] != "level_spacing"] or measures
    _seen_scales = set()
    for t in ([] if existing_scale else tokens):
        for ms in _anchors:
            if ms["pt"] <= 0:
                continue
            scale = t["value_mm"] / ms["pt"]
            _key = round(scale, 9)
            if _key in _seen_scales:
                continue
            _seen_scales.add(_key)
            matches = match_at(scale)
            score = (len(matches), -sum(m[2] for m in matches))
            if score > (len(best_matches), -sum(m[2] for m in best_matches)):
                best_matches, best_scale = matches, scale
    min_matches = 1 if existing_scale else 3
    if len(best_matches) < min_matches or len(best_matches) < 0.6 * len(tokens):
        return None
    if existing_scale:
        scale = existing_scale
    else:
        # Refine scale as the median token/measure ratio of matched dims.
        ratios = sorted(t["value_mm"] / ms["pt"] for t, ms, _ in best_matches)
        scale = ratios[len(ratios) // 2]
        best_matches = match_at(scale)
        if len(best_matches) < 3:
            return None
    residual = max(m[2] for m in best_matches)

    parsed["mm_per_pt"] = scale
    parsed["scale_calibrated"] = True
    parsed["scale_residual_rel"] = residual
    matched_texts = set()
    new_bound: List[Dict[str, Any]] = []
    for t, ms, rel in best_matches:
        matched_texts.add(t["text"])
        if not t.get("already_bound"):
            new_bound.append({
                "text": t["text"], "texts": [t["text"]], "bbox": t.get("bbox"),
                "kind": "unarrowed_dimension", "value_mm": round(t["value_mm"], 4),
                "reason": (f"Bare dimension bound by explicit {unit} unit context and "
                           f"{ms['kind']} measure in {ms.get('view_type')} view at common "
                           f"scale {scale:.6f} mm/pt (residual {rel * 100:.3f}%)."),
                "matched_measure": ms["kind"], "matched_view": ms.get("view_type"),
            })
        if ms["kind"] == "circle_diameter":
            parsed.setdefault("leader_callouts", []).append({
                "kind": "diameter", "raw_text": t["text"],
                "value_raw": t["value_mm"] / per_unit, "value_mm": round(t["value_mm"], 4),
                "quantity": 1, "view_type": ms.get("view_type"), "bbox": t.get("bbox"),
                "source": "unarrowed_bound",
            })
        elif ms["kind"] in ("view_width", "view_height"):
            parsed.setdefault("linear_dims", []).append({
                "raw_text": t["text"], "value_raw": t["value_mm"] / per_unit,
                "value_mm": round(t["value_mm"], 4),
                "axis": "H" if ms["kind"] == "view_width" else "V",
                "view_type": ms.get("view_type"), "bbox": t.get("bbox"),
                "source": "unarrowed_bound",
            })
    classified["unclassified_callouts"] = [
        u for u in classified.get("unclassified_callouts") or []
        if str(u.get("text") or "").strip() not in matched_texts
    ]
    return {"scale_mm_per_pt": scale, "matched": len(best_matches),
            "tokens": len(tokens), "residual_rel": residual,
            "new_bound": new_bound}


def _transpose_view(view: Dict[str, Any]) -> Dict[str, Any]:
    """Swap a view's axes (axial-horizontal elevation -> axial-vertical)."""
    x0, y0, x1, y1 = view["bbox"]
    out = dict(view)
    out["bbox"] = [x0, y0, x0 + (y1 - y0), y0 + (x1 - x0)]
    out["w"], out["h"] = view["h"], view["w"]
    out["cx"], out["cy"] = x0 + (view["cy"] - y0), y0 + (view["cx"] - x0)
    out["segs"] = [
        (x0 + (sy1 - y0), y0 + (sx1 - x0), x0 + (sy2 - y0), y0 + (sx2 - x0))
        for sx1, sy1, sx2, sy2 in (view.get("segs") or [])
    ]
    out["circles"] = [
        {**c, "cx": x0 + (c["cy"] - y0), "cy": y0 + (c["cx"] - x0)}
        for c in (view.get("circles") or [])
    ]
    return out


def _is_circular_view(view: Dict[str, Any], mm_per_pt: float) -> bool:
    """Square view whose outer concentric circle spans the view width."""
    if abs(view["w"] - view["h"]) / max(view["w"], view["h"], 1.0) > 0.04:
        return False
    w_mm = view["w"] * mm_per_pt
    con = [c for c in (view.get("circles") or [])
           if math.hypot(c["cx"] - view["cx"], c["cy"] - view["cy"]) * mm_per_pt
           <= max(0.8, w_mm * 0.025)]
    return bool(con) and abs(max(c["diameter"] for c in con) * mm_per_pt - w_mm) \
        <= max(0.6, w_mm * 0.025)


def _view_role_variants(
    views: List[Dict[str, Any]], mm_per_pt: float
) -> List[Tuple[str, Dict[str, Dict[str, Any]]]]:
    """Primary view roles plus generic geometric reassignments.

    Builders key on top/front/side; segmentation labels are heuristic.
    Variants (tried only after the primary assignment fails every
    builder): circular side view as top, detail view as top with
    section as front, and an axial-horizontal front elevation
    transposed to axial-vertical when its height equals the circular
    view diameter.  Builder acceptance checks stay strict, so a wrong
    reassignment simply fails to build.
    """
    primary: Dict[str, Dict[str, Any]] = {}
    for v in views:
        vt = v.get("view_type")
        if vt in ("top", "front", "side") and vt not in primary:
            primary[vt] = v
    # Plan-profile plate face mislabelled "top": no front view, and
    # the side companion is a tall thin strip horizontally beside
    # the face sharing its full vertical extent (front+side share
    # height; a true top view shares width with a front view stacked
    # above/below it).  The face is the front elevation — orient
    # builders (profile_plane XZ) and CHECK_A to it, matching the
    # view-bounds-map remap.  Same tall/equal-height evidence as
    # _build_pdf_view_bounds_map, plus sheet alignment.
    if "front" not in primary and "top" in primary and "side" in primary:
        _top, _side = primary["top"], primary["side"]
        _tx0, _ty0, _tx1, _ty1 = _top["bbox"]
        _sx0, _sy0, _sx1, _sy1 = _side["bbox"]
        if (_top["h"] > 1.5 * _top["w"] and _side["h"] > 1.5 * _side["w"]
                and abs(_top["h"] - _side["h"]) <= 0.05 * _side["h"]
                and abs(_ty0 - _sy0) <= 0.05 * _side["h"]
                and abs(_ty1 - _sy1) <= 0.05 * _side["h"]
                and (_sx1 <= _tx0 + 1.0 or _sx0 >= _tx1 - 1.0)):
            primary["front"] = {**_top, "view_type": "front",
                                "relabeled_from": "top"}
            del primary["top"]
    if "front" not in primary:
        sec = next((v for v in views if v.get("view_type") == "section"), None)
        if sec is not None:
            primary["front"] = sec
    # A section elevation alongside the ortho views is thickness/step
    # companion evidence for the plate/bracket builders (they key on
    # it explicitly; other builders ignore the extra role).
    sec_v = next((v for v in views if v.get("view_type") == "section"), None)
    if sec_v is not None and primary.get("front") is not sec_v:
        primary["section"] = sec_v
    variants: List[Tuple[str, Dict[str, Dict[str, Any]]]] = [("primary", primary)]
    _detail_v = next((v for v in views if v.get("view_type") == "detail"), None)
    if _detail_v is not None:
        # Opposite-plan detail view for the gusset/hex-coupler builders
        # only (caller restricts which builders run in this variant).
        variants.append(("with_detail", {**primary, "detail": _detail_v}))

    side_v = primary.get("side")
    if side_v is not None and _is_circular_view(side_v, mm_per_pt):
        swapped = dict(primary)
        swapped["top"] = side_v
        if primary.get("top") is not None:
            swapped["side"] = primary["top"]
        else:
            swapped.pop("side", None)
        variants.append(("circular_side_as_top", swapped))

    front_v = primary.get("front")
    top_v = primary.get("top")
    if front_v is not None and top_v is not None \
            and _is_circular_view(front_v, mm_per_pt) \
            and not _is_circular_view(top_v, mm_per_pt):
        # Circular end view labelled front + axial rectangle labelled
        # top (shaft collar class): swap so the revolve builder sees
        # top=circular, front=axial elevation (width=diameter).
        swapped = dict(primary)
        swapped["top"] = front_v
        swapped["front"] = top_v
        variants.append(("circular_front_as_top", swapped))

    detail_v = next((v for v in views if v.get("view_type") == "detail"), None)
    section_v = next((v for v in views if v.get("view_type") == "section"), None)
    if detail_v is not None:
        dv = dict(primary)
        dv["top"] = detail_v
        if section_v is not None:
            dv["front"] = section_v
        variants.append(("detail_as_top", dv))

    # Axial-horizontal revolved elevation: front width is the axial
    # length, front height equals the circular view diameter.
    for name, roles in list(variants):
        top_v, front_v = roles.get("top"), roles.get("front")
        if not top_v or not front_v:
            continue
        if not _is_circular_view(top_v, mm_per_pt):
            continue
        fh_mm, fw_mm = front_v["h"] * mm_per_pt, front_v["w"] * mm_per_pt
        td_mm = top_v["w"] * mm_per_pt
        if fw_mm > fh_mm * 1.05 and abs(fh_mm - td_mm) <= max(0.6, td_mm * 0.03):
            tv = dict(roles)
            tv["front"] = _transpose_view(front_v)
            variants.append((f"{name}+front_transposed", tv))
    return variants


def _undetermined_geometry_reasons(
    views: List[Dict[str, Any]],
    parsed: Dict[str, Any],
    mm_per_pt: Optional[float],
    scale_ok: bool,
) -> List[str]:
    """Specific reasons geometry is undetermined (replaces generic gate)."""
    reasons: List[str] = []
    if not scale_ok:
        if parsed.get("raster_variant_table"):
            # Table envelope is authoritative; raster isometric ink
            # scale is inapplicable and variant selection is the
            # precise blocker already reported.
            return reasons
        reasons.append(
            "Dimension-line scale could not be calibrated within ±0.5% — "
            "confirm dimensions manually.")
        return reasons
    types = [v.get("view_type") for v in views if v.get("view_type")]
    if len(views) <= 1:
        reasons.append(
            f"Only one segmented view ({types[0] if types else 'none'}) — "
            "orthogonal views needed to determine the third dimension and "
            "feature placement are missing/merged.")
    roles = {t for t in types if t in ("top", "front", "side", "section", "detail")}
    if "front" not in roles and "section" not in roles:
        reasons.append("No front/section elevation view segmented.")
    if "top" not in roles and "side" not in roles and "detail" not in roles:
        reasons.append("No top/side/detail companion view segmented.")
    if mm_per_pt:
        for v in views:
            circles = [c for c in (v.get("circles") or [])
                       if c["diameter"] * mm_per_pt >= 1.0]
            if circles:
                dias = sorted({round(c["diameter"] * mm_per_pt, 2) for c in circles})
                reasons.append(
                    f"{v.get('view_type')} view has {len(circles)} circle(s) "
                    f"(Ø{', Ø'.join(f'{d:g}' for d in dias)} mm) no builder "
                    "could assign to modeled holes/bores.")
            h_lvls, v_lvls = _view_hv_levels(v, mm_per_pt)
            if len(h_lvls) > 4 or len(v_lvls) > 4:
                reasons.append(
                    f"{v.get('view_type')} view profile has {len(h_lvls)} horizontal / "
                    f"{len(v_lvls)} vertical levels — stepped/bent profile not "
                    "determined by the available dimensions.")
    n_lin = len(parsed.get("linear_dims") or [])
    n_lead = len(parsed.get("leader_callouts") or [])
    reasons.append(
        f"No feature builder matched the segmented views ({', '.join(types) or 'none'}) "
        f"with {n_lin} linear + {n_lead} leader dimension(s); feature/view "
        "confirmation required before solid reconstruction.")
    return reasons


def _resolve_identical_hole_ambiguities(fdg: Dict[str, Any]) -> None:
    """Delegate to the shared FDG resolver (applied on every path).

    Kept as a named entry point for existing callers/tests; the
    evidence gates live in feature_dim_graph so graphs built outside
    the vector reconstructor resolve identical-hole ties too.
    """
    from app.services.feature_dim_graph import (
        resolve_identical_hole_ambiguities)
    resolve_identical_hole_ambiguities(fdg)
    _resolve_identical_step_ambiguities(fdg)


def _resolve_identical_step_ambiguities(fdg: Dict[str, Any]) -> None:
    """Diameter callout tying identical revolve steps is not ambiguous.

    A drawn-Ø leader (e.g. "Ø.540" over "13.72") dimensions the outer
    diameter of a stepped shaft/hub; when two or more modeled steps
    share that exact outer diameter, whichever step the leader touches
    is modeled within ±0.1 mm, so the tie carries no missing
    information — the same evidence rule the FDG resolver applies to
    identical holes. Gates mirror it: diameter role; >=2 modeled
    stepped segments/bosses with outer diameter within ±0.1 mm of the
    callout; the tied-best candidates (within AMBIGUITY_MARGIN, best
    score within MATCH_SCORE_THRESHOLD) are exactly those identical
    steps; a quantity prefix, when present, equals their count.
    Anything else stays ambiguous/unassigned and blocking.
    """
    import re as _re
    from app.services.feature_dim_graph import (
        AMBIGUITY_MARGIN, MATCH_SCORE_THRESHOLD)
    features = {f.get("id"): f for f in fdg.get("features") or []}
    resolved: List[str] = []
    kept_unassigned = []
    for dim in fdg.get("unassigned_dimensions") or []:
        cands = dim.get("candidates") or []
        value = dim.get("value_mm")
        qty_m = _re.match(r"\s*\(?(\d+)\s*[xX×](?=[\sØø∅⌀\d])",
                          str(dim.get("raw_text") or ""))
        qty = int(qty_m.group(1)) if qty_m else None
        identical_ids: List[str] = []
        if isinstance(value, (int, float)) and dim.get("role") in (
                "diameter", "outer_diameter"):
            for fid, feat in features.items():
                if str(feat.get("feature_type") or "") not in (
                        "stepped_segment", "boss"):
                    continue
                dias = [(feat.get("params") or {}).get(k) for k in
                        ("outer_diameter_mm", "inner_diameter_mm")]
                if any(isinstance(dia, (int, float))
                       and abs(float(dia) - float(value)) <= 0.1
                       for dia in dias):
                    identical_ids.append(fid)
        scores = [float(c["score"]) for c in cands
                  if isinstance(c.get("score"), (int, float))]
        tied_ids = {
            c.get("feature_id") for c in cands
            if isinstance(c.get("score"), (int, float)) and scores
            and float(c["score"]) <= min(scores) + AMBIGUITY_MARGIN}
        if isinstance(value, (int, float)) and dim.get("role") in (
                "diameter", "outer_diameter"):
            thread_feats = [
                f for f in features.values()
                if str(f.get("feature_type") or "") == "thread"
                and isinstance((f.get("params") or {}).get("diameter_mm"),
                               (int, float))
                and abs(float(f["params"]["diameter_mm"]) - float(value)) <= 0.1]
            if len(thread_feats) == 1:
                feat = thread_feats[0]
                feat.setdefault("associated_dimensions", []).append({
                    "dim_id": dim.get("dim_id"), "role": dim.get("role"),
                    "value_mm": value, "raw_text": dim.get("raw_text"),
                    "source": dim.get("source"),
                    "explicit": dim.get("explicit", False),
                    "confidence": dim.get("confidence"),
                    "note": (f"Thread callout dimensions modeled thread "
                             f"feature '{feat.get('id')}' "
                             f"(major Ø{float(value):g} mm)."),
                    "match_score": dim.get("match_score"),
                })
                resolved.append(
                    f"Diameter {float(value):g} mm callout matches "
                    f"thread feature '{feat.get('id')}' exactly — "
                    "resolved, not ambiguous.")
                continue
        # Exact-value evidence: exactly one tied candidate carries a
        # modeled outer/inner diameter within +/-0.1 mm of the callout
        # and every other tied candidate is >0.5 mm away — the value
        # itself identifies the feature, so the score tie is not
        # missing information.
        if isinstance(value, (int, float)) and dim.get("role") in (
                "diameter", "outer_diameter") and scores \
                and min(scores) <= MATCH_SCORE_THRESHOLD:
            exact_ids, far = [], True
            for fid in tied_ids:
                feat = features.get(fid) or {}
                dias = [float((feat.get("params") or {}).get(k))
                        for k in ("outer_diameter_mm", "inner_diameter_mm",
                                  "diameter_mm")
                        if isinstance((feat.get("params") or {}).get(k),
                                      (int, float))]
                if any(abs(d - float(value)) <= 0.1 for d in dias):
                    exact_ids.append(fid)
                elif dias and min(abs(d - float(value)) for d in dias) <= 0.5:
                    far = False
            if len(exact_ids) == 1 and far and len(tied_ids) >= 2:
                fid = exact_ids[0]
                feat = features.get(fid)
                if feat is not None:
                    feat.setdefault("associated_dimensions", []).append({
                        "dim_id": dim.get("dim_id"),
                        "role": dim.get("role"),
                        "value_mm": value,
                        "raw_text": dim.get("raw_text"),
                        "source": dim.get("source"),
                        "explicit": dim.get("explicit", False),
                        "confidence": dim.get("confidence"),
                        "note": (f"Diameter callout Ø{float(value):g} mm "
                                 "matches this feature exactly; tied "
                                 "candidates are >0.5 mm away."),
                        "match_score": dim.get("match_score"),
                    })
                resolved.append(
                    f"Diameter {float(value):g} mm callout matches "
                    f"feature '{fid}' exactly — resolved, not ambiguous.")
                continue
        # Tied identical steps, callout diameter != step diameter:
        # the tie is not missing information about which step --
        # the callout dimensions a groove/feature on those steps
        # that is not modeled.  Keep it unassigned (blocking) with
        # that precise note instead of a false step ambiguity.
        if isinstance(value, (int, float)) and dim.get("role") in (
                "diameter", "outer_diameter") and len(tied_ids) >= 2:
            _tied_dias = []
            for fid in tied_ids:
                feat = features.get(fid) or {}
                if str(feat.get("feature_type") or "") not in (
                        "stepped_segment", "boss"):
                    _tied_dias = []
                    break
                _d = (feat.get("params") or {}).get(
                    "outer_diameter_mm")
                if not isinstance(_d, (int, float)):
                    _tied_dias = []
                    break
                _tied_dias.append(float(_d))
            if _tied_dias and max(_tied_dias) - min(_tied_dias) <= 0.1 \
                    and abs(_tied_dias[0] - float(value)) > 0.1:
                dim["note"] = (
                    f"Unassigned — Ø{float(value):g} mm is not the "
                    f"diameter of the identical Ø{_tied_dias[0]:g} "
                    f"mm steps it ties between; it dimensions an "
                    f"unmodeled groove/feature on those steps.")
                kept_unassigned.append(dim)
                resolved.append(
                    f"Diameter {float(value):g} mm callout ties "
                    f"identical Ø{_tied_dias[0]:g} mm steps — "
                    f"unmodeled groove/feature, not ambiguous.")
                continue
        identical = (
            len(identical_ids) >= 2
            and scores and min(scores) <= MATCH_SCORE_THRESHOLD
            and tied_ids == set(identical_ids)
            and (qty is None or qty == len(identical_ids))
        )
        if not identical:
            kept_unassigned.append(dim)
            continue
        for fid in identical_ids:
            feat = features.get(fid)
            if feat is not None:
                feat.setdefault("associated_dimensions", []).append({
                    "dim_id": dim.get("dim_id"),
                    "role": dim.get("role"),
                    "value_mm": value,
                    "raw_text": dim.get("raw_text"),
                    "source": dim.get("source"),
                    "explicit": dim.get("explicit", False),
                    "confidence": dim.get("confidence"),
                    "note": (f"Diameter callout matches "
                             f"{len(identical_ids)} identical steps "
                             f"Ø{float(value):g} mm — not ambiguous."),
                    "match_score": dim.get("match_score"),
                })
        resolved.append(
            f"Diameter {float(value):g} mm callout matches "
            f"{len(identical_ids)} identical steps "
            f"({', '.join(str(i) for i in identical_ids)}) — resolved, "
            f"not ambiguous.")
    if not resolved:
        return
    fdg["unassigned_dimensions"] = kept_unassigned
    resolved_values = []
    for note in resolved:
        m = _re.search(r"Diameter (\S+) mm", note)
        if m:
            resolved_values.append(m.group(1))
    fdg["ambiguities"] = [
        a for a in fdg.get("ambiguities") or []
        if not (a.startswith("Ambiguous diameter")
                and any(f"diameter {v} mm" in a for v in resolved_values))
    ]
    fdg["resolved_ambiguities"] = list(
        fdg.get("resolved_ambiguities") or []) + resolved
    summary = fdg.get("summary") or {}
    summary["unassigned_dim_count"] = len(kept_unassigned)
    summary["ambiguity_count"] = len(fdg["ambiguities"])
    summary["explicit_associated_dim_count"] = sum(
        1 for f in fdg.get("features") or []
        for a in f.get("associated_dimensions") or [] if a.get("explicit"))
    fdg["summary"] = summary


def _orient_revolve_to_drawing_axis(
    spec: ParametricModelSpec,
    features_meta: List[Dict[str, Any]],
    view_role_variant: Optional[str],
) -> bool:
    """Re-axis a Z revolve built from reassigned view roles to the drawing.

    Builders key on top=circular / front=axial-vertical, so sheets
    whose circular view is the side/front view or whose elevation is
    axial-horizontal only build via a view-role variant — but on the
    drawing that geometry is an X-axis revolve (front X-Z axial, side
    Y-Z circular; any front_transposed variant) or a Y-axis revolve
    (front X-Z circular, top X-Y axial; circular_front_as_top).
    Keeping the builder's Z axis makes CHECK_A/B compare the wrong
    projections.  Permute spec fields, feature metadata and operation
    sketch planes to the drawing axis so spec fields match the solid
    bbox axes.  Sketch entity coordinates are unchanged: the plane
    basis vectors permute with the geometry.
    """
    variant = str(view_role_variant or "")
    if "front_transposed" in variant:
        axis = "X"
        perm = (2, 0, 1)  # (x, y, z) -> (z, x, y)
    elif variant == "circular_front_as_top":
        axis = "Y"
        perm = (0, 2, 1)  # (x, y, z) -> (x, z, y)
    else:
        return False
    fg = dict(spec.feature_graph or {})
    if str(fg.get("revolve_axis") or "").upper() != "Z":
        return False
    axial = float(spec.height)
    dia = max(float(spec.length), float(spec.width))
    if axial <= 0.5 or dia <= 0.5:
        return False
    fg["revolve_axis"] = axis
    fg["drawing_axis_evidence"] = variant
    spec.feature_graph = fg
    if axis == "X":
        spec.length, spec.width, spec.height = (
            round(axial, 3), round(dia, 3), round(dia, 3))
    else:
        spec.length, spec.width, spec.height = (
            round(dia, 3), round(axial, 3), round(dia, 3))

    def _perm(vec: Any) -> List[float]:
        v = [float(vec[i]) if i < len(vec) else 0.0 for i in range(3)]
        return [v[perm[0]], v[perm[1]], v[perm[2]]]

    for feat in features_meta or []:
        if len(feat.get("orientation") or []) == 3:
            feat["orientation"] = _perm(feat["orientation"])
        if len(feat.get("position_mm") or []) == 3:
            feat["position_mm"] = _perm(feat["position_mm"])
        if feat.get("feature_type") == "outer_envelope":
            params = dict(feat.get("params") or {})
            params.update({"length_mm": round(spec.length, 3),
                           "width_mm": round(spec.width, 3),
                           "height_mm": round(spec.height, 3)})
            feat["params"] = params
    for op in spec.operations or []:
        plane = op.sketch_plane
        if plane is None:
            continue
        origin = _perm(plane.origin or [0.0, 0.0, 0.0])
        normal = _perm(plane.normal or [0.0, 0.0, 1.0])
        x_dir = _perm(plane.x_dir or [1.0, 0.0, 0.0])
        plane.kind = "face"
        plane.origin = origin
        plane.normal = normal
        plane.x_dir = x_dir
        plane.offset = 0.0
        plane.plane = ("YZ" if abs(normal[0]) > 0.9
                       else "XZ" if abs(normal[1]) > 0.9 else "XY")
    return True


def _raster_variant_table(parsed: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    table = parsed.get("raster_variant_table")
    if not isinstance(table, dict):
        return None
    letters = [str(x) for x in (table.get("letters") or [])]
    variants = [v for v in (table.get("variants") or []) if isinstance(v, dict)]
    if len(letters) < 3 or len(variants) < 2:
        return None
    if any(not v.get("id") or not isinstance(v.get("values"), dict)
           or len(v.get("envelope_mm") or []) < 3 for v in variants):
        return None
    return table


def _raster_variant_parametric(parsed: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Expose a raster isometric variant table in parametric shape.

    The generic text-table detector can misread prose around such a
    table (inventing variant ids from neighbouring words); the
    letter-column table parsed from the sheet is authoritative for
    variant selection.  Values stay in the table unit so the normal
    bind_variant conversion applies exactly once.
    """
    table = _raster_variant_table(parsed)
    if table is None:
        return None
    letters = [str(x) for x in table["letters"]]
    variants = []
    for v in table["variants"]:
        label = str(v["id"])
        if v.get("size_label"):
            label = f"{v['id']} ({v['size_label']})"
        variants.append({
            "id": str(v["id"]), "label": label,
            "values": {letter: float(v["values"][letter])
                       for letter in letters},
            "size_label": v.get("size_label"),
            "envelope_mm": [float(x) for x in v["envelope_mm"]],
            "bbox": v.get("bbox"),
        })
    return {
        "symbols": letters,
        "variants": variants,
        "confidence": 0.95,
        "unit": table.get("unit") or "unknown",
        "fit_classes": {},
        "kind": "raster_variant_table",
        "bbox": table.get("bbox"),
        "tables": [],
        "evidence": {
            "source": "raster_variant_table",
            "unit_proven": bool(table.get("unit_proven")),
            "symbol_labels_on_drawing": letters,
        },
    }


def _selected_raster_variant(
        parsed: Dict[str, Any],
        selected_variant: Optional[str],
        symbol_values: Optional[Dict[str, float]],
) -> Optional[Dict[str, Any]]:
    table = _raster_variant_table(parsed)
    if table is None:
        return None
    letters = [str(x) for x in table["letters"]]
    variants = table["variants"]
    if selected_variant:
        for v in variants:
            if str(v.get("id")) == str(selected_variant):
                return v
        return None
    if symbol_values and all(letter in symbol_values for letter in letters):
        # bind_variant supplies mm; direct callers may supply table-unit
        # values.  Accept either only when it identifies one whole row.
        for v in variants:
            env = [float(x) for x in v["envelope_mm"]]
            if all(abs(float(symbol_values[letter]) - env[i]) <= 0.1
                   for i, letter in enumerate(letters)):
                return v
            if all(abs(float(symbol_values[letter])
                       - float(v["values"][letter])) <= 0.001
                   for letter in letters):
                return v
    return None


def _correct_raster_variant_linear_dims(
        parsed: Dict[str, Any],
        selected_variant: Optional[str],
        symbol_values: Optional[Dict[str, float]],
) -> None:
    """Undo double unit conversion of bound raster-variant dims.

    bind_variant returns mm, while the parser's raster-variant branch
    treats symbol_values as table-unit values and converts again.
    When the supplied values identify a row by its mm envelope, the
    appended linear dims are rewritten to that row's raw/envelope
    pair; no dimension is changed in any other case.
    """
    table = _raster_variant_table(parsed)
    row = _selected_raster_variant(parsed, selected_variant, symbol_values)
    if table is None or row is None or not symbol_values:
        return
    letters = [str(x) for x in table["letters"]]
    env = [float(x) for x in row["envelope_mm"]]
    if not all(letter in symbol_values
               and abs(float(symbol_values[letter]) - env[i]) <= 0.1
               for i, letter in enumerate(letters)):
        return
    unit = str(table.get("unit") or "mm")
    for dim in parsed.get("linear_dims") or []:
        if dim.get("source") != "raster_variant_table":
            continue
        letter = str(dim.get("symbol") or "")
        if letter not in letters:
            continue
        i = letters.index(letter)
        raw = float(row["values"][letter])
        dim["value_raw"] = raw
        dim["value_mm"] = round(env[i], 4)
        dim["raw_text"] = f"{letter} = {raw:g} {unit}"


def _try_build_confirmed_variant_envelope(
        parsed: Dict[str, Any],
        selected_variant: Optional[str],
        symbol_values: Optional[Dict[str, float]],
        projection: str,
) -> Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]]:
    """Envelope plate for an engineer-selected raster variant row.

    Only the three table-letter envelope dimensions are determined;
    the visible hole pattern stays an explicit blocker in the
    parser issue and feature graph.  No variant is ever auto-picked.
    """
    table = _raster_variant_table(parsed)
    row = _selected_raster_variant(parsed, selected_variant, symbol_values)
    if table is None or row is None:
        return None
    letters = [str(x) for x in table["letters"]][:3]
    env = [round(float(x), 3) for x in row["envelope_mm"][:3]]
    if any(v <= 0 for v in env):
        return None
    variant_id = str(row["id"])
    params: Dict[str, Any] = {
        "length_mm": env[0], "width_mm": env[1], "height_mm": env[2],
    }
    for letter, value in zip(letters, env):
        params[f"{letter}_mm"] = value
    spec = ParametricModelSpec(
        part_type="plate_with_holes",
        part_name=(f"Variant Envelope Plate {variant_id} "
                   f"({env[0]:g}×{env[1]:g}×{env[2]:g} mm)"),
        units="mm", projection=projection,
        length=env[0], width=env[1], height=env[2],
        hole_pattern_type="none", hole_pattern_count=0,
        operations=[],
        feature_graph={
            "source": "raster_variant_envelope",
            "profile_plane": "XY", "profile_view": "top",
            "selected_variant": variant_id,
            "variant_letters": letters,
            "variant_values": {letter: float(row["values"][letter])
                               for letter in letters},
            "variant_unit": table.get("unit"),
            "envelope_mm": env,
            "hole_pattern_undimensioned": True,
        },
    )
    features_meta = [{
        "id": "outer_envelope", "feature_type": "outer_envelope",
        "source_view": "isometric", "explicit_or_inferred": "explicit",
        "params": params,
    }]
    return spec, features_meta


def _is_raster_variant_bound_echo(
        rec: Dict[str, Any], parsed: Dict[str, Any]) -> bool:
    """True for bound records that merely restate variant-table cells.

    A record inside the table bbox whose value equals a table entry,
    or an explicit size-label record equal to a variant size/envelope
    value, is consumed by variant selection itself.  Distinct
    dimensions elsewhere on the sheet are untouched.
    """
    table = _raster_variant_table(parsed)
    if table is None:
        return False
    value = rec.get("value_mm")
    if not isinstance(value, (int, float)):
        return False
    values = []
    for v in table["variants"]:
        values.extend(float(x) for x in v["envelope_mm"])
    if not any(abs(float(value) - v) <= 0.1 for v in values):
        return False
    descriptor = str(rec.get("descriptor") or "")
    if descriptor.startswith("VARIANT "):
        return True
    bbox = rec.get("bbox")
    table_bbox = table.get("bbox")
    if bbox and table_bbox and len(bbox) == 4 and len(table_bbox) == 4:
        cx, cy = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
        if (table_bbox[0] - 4 <= cx <= table_bbox[2] + 4
                and table_bbox[1] - 4 <= cy <= table_bbox[3] + 4):
            return True
    # Explicit size labels (e.g. 4"/6"/8") restate the B column /
    # size column of the same table; their text is only the label.
    text = str(rec.get("text") or "").strip()
    if rec.get("kind") == "explicit_unit_dimension" and _re.fullmatch(
            r"\d+(?:\.\d+)?[\"”]", text):
        return True
    return False

def _apply_ordinate_chains(sheet, parsed, classified, bound_callouts):
    """Phase 22: ordinate datum chains -> bound position dimensions.

    A row/column of bare labels including a 0 datum whose label
    coordinate is affine in value (geometry_assignment) is an
    ordinate dimension set: each label is a position from the
    datum, bound to the datum chain -- not an unclassified bare
    number and not an unarrowed circle/extent guess.  Positions
    enter parsed linear_dims (source ordinate_dimension, flagged
    ordinate_position_mm so builders/shaft binding treat them as
    positions, not lengths) and bound_callouts (kind
    ordinate_dimension; reconciliation matches modeled segment
    boundaries/levels, unmatched positions block precisely).
    Requires explicit sheet unit: bare ordinate values with no
    unit evidence stay unclassified/blocking.
    """
    if not parsed.get("unit_explicit"):
        return []
    try:
        from app.services.geometry_assignment import (
            detect_ordinate_chains)
        chains = detect_ordinate_chains(
            sheet.get("words") or [],
            excluded_boxes=sheet.get("excluded_boxes") or [])
    except Exception as exc:
        logger.warning("Ordinate chain detection failed: %s", exc)
        return []
    if not chains:
        return []
    unit = str(parsed.get("unit_used") or "mm")
    per_unit = 25.4 if unit == "in" else 1.0
    linear = parsed.setdefault("linear_dims", [])
    claimed = []  # (text, bbox) of chain labels, for unclass prune
    summary = []
    for chain in chains:
        # View whose extent the chain spans (datum to farthest tick
        # inside the view's axis range, label row beside it).
        _view_type = None
        _max_v = max(p["value"] for p in chain["positions"])
        _lo = chain["datum_coord_pt"]
        _hi = _lo + chain["pt_per_unit"] * _max_v
        _lo, _hi = min(_lo, _hi), max(_lo, _hi)
        for _v in sheet.get("views") or []:
            _bb = _v.get("bbox") or []
            if len(_bb) < 4:
                continue
            if chain["axis"] == "H":
                _ok = (_bb[0] - 0.1 * (_hi - _lo) <= _lo
                       and _hi <= _bb[2] + 0.1 * (_hi - _lo))
            else:
                _ok = (_bb[1] - 0.1 * (_hi - _lo) <= _lo
                       and _hi <= _bb[3] + 0.1 * (_hi - _lo))
            if _ok and _v.get("view_type"):
                _view_type = _v["view_type"]
                break
        positions = []
        for pos in chain["positions"]:
            claimed.append((pos["text"], pos["bbox"]))
            if pos["value"] <= 0:
                continue
            value_mm = round(pos["value"] * per_unit, 4)
            positions.append(value_mm)
            dup = any(
                str(ld.get("raw_text") or "") == pos["text"]
                and abs(float(ld.get("value_mm") or 0) - value_mm) <= 0.1
                and ld.get("bbox") and pos["bbox"]
                and abs(float(ld["bbox"][0]) - pos["bbox"][0]) <= 3.0
                and abs(float(ld["bbox"][1]) - pos["bbox"][1]) <= 3.0
                for ld in linear)
            if not dup:
                linear.append({
                    "raw_text": pos["text"],
                    "value_raw": pos["value"],
                    "value_mm": value_mm,
                    "axis": chain["axis"],
                    "view_type": _view_type,
                    "bbox": pos["bbox"],
                    "source": "ordinate_dimension",
                    "ordinate_position_mm": value_mm,
                    "measured_span_pt": round(
                        abs(chain["pt_per_unit"]) * pos["value"], 3),
                    "confidence": 0.92,
                })
            if not any(b.get("kind") == "ordinate_dimension"
                       and str(b.get("text") or "") == pos["text"]
                       and b.get("bbox") == pos["bbox"]
                       for b in bound_callouts):
                bound_callouts.append({
                    "text": pos["text"], "texts": [pos["text"]],
                    "bbox": pos["bbox"],
                    "kind": "ordinate_dimension",
                    "value_mm": value_mm,
                    "nominal": pos["value"], "unit": unit,
                    "reason": (
                        f"Ordinate dimension: position {value_mm:g} "
                        f"mm from datum 0 along {chain['axis']} "
                        f"(label coordinate affine in value, "
                        f"residual {chain['residual_pt']} pt; "
                        f"binds to the datum chain, role is "
                        f"position not length)."),
                })
        summary.append({"axis": chain["axis"],
                        "positions_mm": sorted(set(positions)),
                        "residual_pt": chain["residual_pt"]})
    if claimed:
        classified["unclassified_callouts"] = [
            u for u in classified.get("unclassified_callouts") or []
            if not any(str(u.get("text") or "").strip() == text
                       and u.get("bbox") and bbox
                       and abs(float(u["bbox"][0]) - bbox[0]) <= 3.0
                       and abs(float(u["bbox"][1]) - bbox[1]) <= 3.0
                       for text, bbox in claimed)]
    parsed["ordinate_chains"] = summary
    # Ordinate label spacing IS drawing scale evidence: label
    # centres sit on their datum ticks, so pt-per-unit from the
    # affine fit calibrates mm_per_pt when no arrowhead scale
    # exists.  An existing calibrated scale is never overridden;
    # disagreement is recorded for the scale gate to judge.
    _best = max(chains, key=lambda c: len(c["positions"]))
    _chain_scale = per_unit / abs(_best["pt_per_unit"])
    _span_pt = abs(_best["pt_per_unit"]) * max(
        p["value"] for p in _best["positions"])
    if parsed.get("scale_calibrated") and parsed.get("mm_per_pt"):
        _rel = abs(float(parsed["mm_per_pt"]) - _chain_scale) \
            / _chain_scale
        parsed["ordinate_scale_rel_diff"] = round(_rel, 5)
    elif _span_pt > 40.0:
        parsed["mm_per_pt"] = _chain_scale
        parsed["scale_calibrated"] = True
        parsed["scale_residual_rel"] = round(
            _best["residual_pt"] / _span_pt, 5)
        parsed["scale_source"] = "ordinate_chain"
    return summary


def reconstruct_cad_vector_pdf(
    pdf_path: Path,
    prep: Dict[str, Any],
    page_index: int = 0,
    projection: str = "third_angle",
    symbol_values: Optional[Dict[str, float]] = None,
    selected_variant: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Run Steps 1–4 on a CAD-exported vector PDF with arrowheads/title-block/assembly markers.

    Returns None ONLY when the PDF is NOT a CAD-exported geometric sheet (e.g., simple prose-label
    synthetic PDF with 0 arrowheads and not an assembly) so existing synthetic path runs untouched.
    """
    # Phase 21: early assembly/weldment routing from extractable
    # text (BOM table / assembly title + balloons) BEFORE sheet
    # segmentation and glyph OCR. Dense assembly sheets carry
    # 3k-18k vector paths; segmenting/OCR-ing them as a single part
    # cost ~265 s/page and still ended in a breakdown refusal.
    # Routing first is both the honest verdict and the runtime fix.
    # Phase 22: outline-text sheets (no extractable text) take the
    # OCR-word path -- rendered page OCR detections group into
    # lines and feed the same BOM header/row detection, with a
    # confidence floor so garbled OCR cannot manufacture a BOM.
    # Only dense vector sheets qualify (assembly sheets carry
    # thousands of paths); sparse detail pages skip the OCR cost.
    try:
        import fitz as _fitz0
        from app.services.bom_extraction import (
            assess_assembly_sheet as _assess_asm,
            lines_from_ocr_words as _lines_from_ocr,
            lines_from_words as _lines_from_words)
        _doc0 = _fitz0.open(str(pdf_path))
        try:
            _page0 = _doc0[page_index]
            _words0 = _page0.get_text("words") or []
            _n_paths = len(_page0.get_drawings() or [])
            _pix = None
            if not _words0 and _n_paths >= 800:
                _pix = _page0.get_pixmap(
                    matrix=_fitz0.Matrix(2.0, 2.0))
        finally:
            _doc0.close()
        _asm = _assess_asm(_lines_from_words(_words0)) if _words0 else None
        if _asm is None and _pix is not None:
            import tempfile as _tf
            from pathlib import Path as _Path
            from app.services.ocr_engine import run_ocr_on_image
            with _tf.NamedTemporaryFile(
                    suffix=".png", delete=False) as _fh:
                _tmp_png = _fh.name
            try:
                _pix.save(_tmp_png)
                _dets = run_ocr_on_image(_Path(_tmp_png),
                                         fast_mode=True)
            finally:
                try:
                    _Path(_tmp_png).unlink()
                except OSError:
                    pass
            _asm = _assess_asm(_lines_from_ocr(_dets))
            if _asm is not None:
                _asm["evidence"] = list(_asm.get("evidence") or []) \
                    + ["outline-text sheet: BOM from OCR words"]
    except Exception as exc:
        logger.warning("Phase 21/22 early assembly routing failed: %s",
                       exc)
        _asm = None
    if _asm is not None:
        return {
            "handled": True,
            "is_assembly": True,
            "spec": None,
            "dims": [],
            "fdg": None,
            "views_present": [],
            "view_bounds_map": {},
            "missing_info": [_asm["question"]],
            "non_geometric_callouts": [],
            "unclassified_callouts": [],
            "bound_callouts": [],
            "units_converted_from": None,
            "scale_calibrated": False,
            "scale_residual_rel": None,
            "parametric": None,
            "multipart": None,
            "selected_variant": selected_variant,
            "bom_rows": _asm["bom_rows"],
            "assembly_evidence": _asm["evidence"],
            "sheet_summary": {
                "excluded_kinds": [],
                "arrowheads": 0,
                "unit_explicit": False,
                "unit_assumed": False,
                "page_selected": page_index,
                "page_scores": [],
                "bound_callouts": 0,
                "bound_unmatched": 0,
                "early_assembly_routing": True,
                "bom_items": len(_asm["bom_rows"]),
            },
        }
    sheet = _segment_pdf_sheet_cached(pdf_path, page_index=page_index)
    # Phase 10: multi-page catalog PDFs — dimension views often live on a
    # later page while page 0 is a cover/overview.  Score every page by
    # arrowheads + substantive views + numeric dimension words and use the
    # strongest dimension page (disclosed in sheet_summary).  Single-page
    # and already-strong first pages are untouched.
    page_selected = page_index
    page_scores: List[Dict[str, Any]] = []
    try:
        import fitz as _fitz
        _doc = _fitz.open(str(pdf_path))
        _npages = len(_doc)
        _doc.close()
    except Exception:
        _npages = 1
    def _page_score(sh: Dict[str, Any]) -> float:
        numeric = sum(1 for w in (sh.get("words") or [])
                      if any(ch.isdigit() for ch in str(w[4])) and len(str(w[4])) <= 8)
        substantive = sum(1 for v in (sh.get("views") or []) if max(v["w"], v["h"]) >= 40.0)
        return len(sh.get("arrowheads") or []) * 3.0 + substantive * 8.0 + min(numeric, 60) * 0.5
    if _npages > 1:
        base_score = _page_score(sheet)
        page_scores.append({"page": page_index, "score": round(base_score, 1),
                            "arrowheads": len(sheet.get("arrowheads") or [])})
        # Quick-scan other pages (arrowheads + numeric words only, no full
        # segmentation) and fully segment only the best candidate.
        best_page, best_quick = page_index, base_score
        try:
            import fitz as _fitz3
            from app.services.arrowhead_detector import detect_arrowheads as _da
            _d3 = _fitz3.open(str(pdf_path))
            for _pi in range(min(_npages, 30)):
                if _pi == page_index:
                    continue
                _pg = _d3[_pi]
                _arrows = _da(_pg.get_drawings() or [])
                _words = _pg.get_text("words") or []
                _numeric = sum(1 for w in _words
                               if any(ch.isdigit() for ch in str(w[4])) and len(str(w[4])) <= 8)
                _quick = len(_arrows) * 3.0 + min(_numeric, 60) * 0.5
                page_scores.append({"page": _pi, "score": round(_quick, 1),
                                    "arrowheads": len(_arrows)})
                if _quick > best_quick:
                    best_page, best_quick = _pi, _quick
            _d3.close()
        except Exception as exc:
            logger.warning("Phase 10 page quick-scan failed: %s", exc)
            best_page = page_index
        if best_page != page_index and best_quick >= base_score + 25.0:
            try:
                _best_sheet = _segment_pdf_sheet_cached(pdf_path, page_index=best_page)
            except Exception:
                _best_sheet = None
            if _best_sheet is not None and len(_best_sheet.get("arrowheads") or []) >= 4:
                sheet = _best_sheet
                page_selected = best_page
                page_index = best_page
                try:
                    import fitz as _fitz2
                    _d2 = _fitz2.open(str(pdf_path))
                    _pix = _d2[best_page].get_pixmap(matrix=_fitz2.Matrix(2.0, 2.0))
                    _pp = prep.get("preview_path")
                    if _pp:
                        _pix.save(str(_pp))
                        prep["preview_width_px"] = _pix.width
                        prep["preview_height_px"] = _pix.height
                    _d2.close()
                except Exception as exc:
                    logger.warning("Phase 10 preview re-render failed: %s", exc)
    parsed = parse_vector_pdf_dimensions(sheet, symbol_values=symbol_values,
                                         pdf_path=pdf_path, page_index=page_index)
    _correct_raster_variant_linear_dims(parsed, selected_variant,
                                        symbol_values)
    classified = classify_remaining_callouts(parsed.get("remaining_callouts") or [], sheet.get("excluded_boxes") or [], unit_context=parsed.get("unit_used"))
    # Phase 12 round 2: forward bound callouts (deduped), correct a
    # dual-unit scale consumed from the wrong side, and bind bare
    # numeric dims by explicit unit + common-scale geometry when
    # arrowheads are absent/unusable (flanged-bushing class).
    bound_callouts = _reattach_bound_tolerances(
        _dedupe_bound_callouts(classified.get("bound_callouts") or []),
        parsed.get("remaining_callouts") or [])
    # Bound fit/tolerance/quantity records may carry only a nominal in
    # sheet units; convert with the sheet unit so reconciliation can
    # match them against modeled geometry within +/-0.1 mm.
    for _b in bound_callouts:
        if not isinstance(_b.get("value_mm"), (int, float)) \
                and isinstance(_b.get("nominal"), (int, float)) \
                and _b.get("kind") in ("fit_dimension",
                                       "tolerance_dimension",
                                       "quantity_dimension",
                                       "explicit_unit_dimension") \
                and not _b.get("unit"):
            _b["value_mm"] = round(float(_b["nominal"]) * (
                25.4 if parsed.get("unit_used") == "in" else 1.0), 4)
            _b["unit"] = parsed.get("unit_used") or "mm"
    # Variant-table cell echoes are consumed by variant selection
    # itself; unselected rows must not block as unmodeled dimensions.
    bound_callouts = [b for b in bound_callouts
                      if not _is_raster_variant_bound_echo(b, parsed)]
    parsed["_bound_callouts"] = bound_callouts
    parsed["_thin_segs"] = sheet.get("thin_segs") or []
    dual_unit_correction = _correct_dual_unit_scale(parsed, bound_callouts)
    _apply_ordinate_chains(sheet, parsed, classified, bound_callouts)
    parsed["_bound_callouts"] = bound_callouts
    unarrowed_binding = _bind_unarrowed_dimensions(
        sheet, parsed, classified, bound_callouts)
    if unarrowed_binding:
        bound_callouts = bound_callouts + unarrowed_binding.pop("new_bound", [])
    if not sheet.get("is_assembly") and len(sheet.get("arrowheads") or []) < 2 \
            and not unarrowed_binding \
            and not _raster_variant_table(parsed) \
            and not (parsed.get("scale_calibrated") and parsed.get("mm_per_pt")
                     and (parsed.get("linear_dims") or parsed.get("leader_callouts"))):
        return None
    non_geo = classified["non_geometric_callouts"]
    unclass = classified["unclassified_callouts"]
    # Stock callouts merged with their dual-unit partner ("t=3.0
    # 0.12\"") and bare symbol fragments ("(R)", "×") from split
    # leader callouts are classified by evidence, not unknown
    # annotations: stock value must match thickness evidence.
    _stock_vals = [float(e["value_mm"])
                   for e in (parsed.get("thickness_evidence") or [])
                   if isinstance(e, dict)
                   and isinstance(e.get("value_mm"), (int, float))]
    _kept_unclass = []
    for _u in unclass:
        _txt = str(_u.get("text") or "").strip()
        _sm = _re.match(r"t\s*=\s*(\d+(?:\.\d+)?)", _txt, _re.I)
        if _sm and any(abs(float(_sm.group(1)) - v) <= 0.1
                       for v in _stock_vals):
            non_geo.append({"text": _txt, "category": "stock_callout",
                            "reason": "Stock thickness callout matching "
                                      "thickness evidence.",
                            "bbox": _u.get("bbox")})
        elif _re.fullmatch(r"[()R×x\s]+", _txt) and len(_txt) <= 4:
            non_geo.append({"text": _txt, "category": "callout_fragment",
                            "reason": "Symbol fragment of a split leader "
                                      "callout; no dimensional value.",
                            "bbox": _u.get("bbox")})
        else:
            _kept_unclass.append(_u)
    unclass = _kept_unclass

    # Phase 9 Steps 3-4: parametric size-table + multi-part sheet detection.
    parametric = None
    multipart = None
    try:
        from app.services.parametric_table import detect_parametric_for_pdf
        from app.services.multipart_sheet import detect_multipart_sheet
        # Phase 40: vector grid columns + outline-text grid-region OCR.
        parametric, _els = detect_parametric_for_pdf(
            str(pdf_path), page_index=page_index,
            grid_lines=sheet.get("thin_segs") or None)
        _mp = detect_multipart_sheet(_els)
        # Only strong multi-part evidence becomes a clarification question;
        # title-only heuristics on catalog sheets are false positives.
        if _mp and (_mp.get("confidence", 0) >= 0.8 or any(
            pt.get("source") in ("numbered_label", "parts_list") for pt in _mp.get("parts", [])
        )):
            multipart = _mp
    except Exception as exc:
        logger.warning("Phase 9 sheet-type detection failed: %s", exc)

    _raster_parametric = _raster_variant_parametric(parsed)
    if _raster_parametric is not None:
        # Letter-column raster table is authoritative; generic text
        # detection around it can invent ids from neighbouring prose.
        parametric = _raster_parametric
        if multipart and multipart.get("low_confidence"):
            multipart = None
    if parametric:
        # Table cells are dimensional but handled by variant selection
        # (Step 3): reclassify unclassified text inside a detected table
        # region as variant_table_cell (recorded, non-blocking). The
        # variant question below remains blocking until engineer selects.
        _boxes = [t.get("bbox") for t in parametric.get("tables", []) if t.get("bbox")]
        if parametric.get("bbox"):
            _boxes.append(parametric["bbox"])
        _kept = []
        for u in unclass:
            bb = u.get("bbox")
            inside = False
            if bb and _boxes:
                cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
                inside = any(b[0] - 4 <= cx <= b[2] + 4 and b[1] - 4 <= cy <= b[3] + 4 for b in _boxes)
            if inside:
                non_geo.append({"text": u["text"], "category": "variant_table_cell",
                                "reason": "Parametric size-table cell; bound via engineer variant selection.",
                                "bbox": bb})
            else:
                _kept.append(u)
        unclass = _kept
        # Dense aligned rows of short/numeric cells on a parametric catalog
        # sheet are size/spec table cells (handled by variant selection),
        # not drawing dimensions. Drawing dimension labels are isolated.
        _rows: Dict[int, list] = {}
        for u in unclass:
            bb = u.get("bbox")
            if bb:
                _rows.setdefault(round(0.5 * (bb[1] + bb[3]) / 7.0), []).append(u)
        _kept2 = []
        for u in unclass:
            bb = u.get("bbox")
            row = _rows.get(round(0.5 * (bb[1] + bb[3]) / 7.0), []) if bb else []
            txt = str(u.get("text") or "")
            if len(row) >= 4 and len(txt) <= 24:
                non_geo.append({"text": txt, "category": "spec_table_cell",
                                "reason": "Dense catalog/spec table row on parametric sheet; bound via variant selection.",
                                "bbox": bb})
            else:
                _kept2.append(u)
        unclass = _kept2
    unit_used = str(parsed.get("unit_used") or "mm")
    units_converted_from = "in" if unit_used == "in" else None
    views = sheet.get("views") or []
    # All segmented views for builders that read companion end
    # views beyond the primary top/front/side roles (e.g. the
    # opposite end view segmented as 'detail').
    parsed["_sheet_views"] = views
    views_present = [v["view_type"] for v in views if v.get("view_type")]
    vb_map = _build_pdf_view_bounds_map(sheet, prep, zoom=2.0)
    if "front" in vb_map and "front" not in views_present \
            and "top" in views_present:
        # Bounds map remapped a tall "top" elevation to front.
        views_present = ["front" if vt == "top" else vt
                         for vt in views_present]

    missing_info: List[str] = list(parsed.get("issues") or [])
    if _raster_variant_table(parsed):
        # Raster isometric ink is not to scale; table values are the
        # authoritative envelope, so scale calibration is inapplicable.
        missing_info = [m for m in missing_info
                        if not m.startswith(
                            "Dimension-line scale could not be calibrated")]
    if parsed.get("scale_calibrated"):
        # Drawing geometry may be nominally not-to-scale; explicit label
        # values are authoritative and builders snap to them.  A label vs
        # measured-span delta inside the ±0.5% calibrated residual does not
        # block VERIFIED (model-vs-label ±0.1 mm is still enforced by
        # CHECK_E); scale outliers remain blocking.
        missing_info = [m for m in missing_info
                        if "disagrees with measured span" not in m]
    if unclass:
        sample = ", ".join(f"'{u['text']}'" for u in unclass[:5])
        missing_info.append(f"{len(unclass)} unclassified annotation(s) require engineer review: {sample}.")
    if parametric and not selected_variant \
            and parametric.get("kind") != "raster_variant_table":
        _vids = [v["id"] for v in parametric.get("variants", [])][:12]
        missing_info.append(
            "Parametric drawing: dimensions are symbols "
            f"({', '.join(parametric.get('symbols', []))}) keyed to a size table. "
            f"Select a variant row to bind dimensions: {', '.join(_vids)}."
        )
    if multipart:
        _labels = [pt["label"] for pt in multipart.get("parts", [])][:12]
        missing_info.append(
            "Multi-part detail sheet detected"
            + (" (part isolation confidence low)" if multipart.get("low_confidence") else "")
            + f". Select which part to reconstruct: {', '.join(_labels)}."
        )

    view_role_variant: Optional[str] = None
    bound_annotated, _bound_blocking = _reconcile_bound_callouts(
        bound_callouts, None, [])

    # Multi-part assembly detection — honest stop, never fabricate a single solid!
    if sheet.get("is_assembly"):
        missing_info.insert(0, "Multi-part assembly drawing detected (not a single part). Separate individual part drawings are required.")
        return {
            "handled": True,
            "is_assembly": True,
            "spec": None,
            "dims": _convert_dims_for_fdg(parsed, unit_used),
            "fdg": None,
            "views_present": views_present,
            "view_bounds_map": vb_map,
            "missing_info": missing_info,
            "non_geometric_callouts": non_geo,
            "unclassified_callouts": unclass,
            "bound_callouts": bound_annotated,
            "units_converted_from": units_converted_from,
            "scale_calibrated": False,
            "scale_residual_rel": parsed.get("scale_residual_rel"),
            "parametric": parametric,
            "multipart": multipart,
            "selected_variant": selected_variant,
            "sheet_summary": {
                "excluded_kinds": sorted({e["kind"] for e in (sheet.get("excluded_boxes") or [])}),
                "arrowheads": len(sheet.get("arrowheads") or []),
                "unit_explicit": bool(parsed.get("unit_explicit")),
                "unit_assumed": bool(parsed.get("unit_assumed")),
                "page_selected": page_selected,
                "page_scores": page_scores,
                "bound_callouts": len(bound_annotated),
                "bound_unmatched": sum(1 for b in bound_annotated if not b.get("consumed")),
                "dual_unit_correction": dual_unit_correction,
                "unarrowed_binding": unarrowed_binding,
                "view_role_variant": view_role_variant,
            },
        }

    dims = _convert_dims_for_fdg(parsed, unit_used)
    mm_per_pt = parsed.get("mm_per_pt")
    scale_ok = bool(parsed.get("scale_calibrated") and mm_per_pt and mm_per_pt > 0)

    built_pair: Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]] = None
    generic_refusal_reasons: List[str] = []
    # Confirmed raster variant: envelope is table-determined even
    # though the isometric ink has no calibrated vector scale.
    built_pair = _try_build_confirmed_variant_envelope(
        parsed, selected_variant, symbol_values, projection)
    if built_pair is not None:
        view_role_variant = "raster_variant"
    if built_pair is None and scale_ok:
        # Evidence hierarchy: specific builders (flange, revolved
        # hex/bushing, stepped block, hex coupler, plate with holes)
        # run before the permissive turned adapter, whose end-view +
        # elevation acceptance also matches hex inserts, cage plates
        # and square flange plates.  The turned adapter still runs
        # before the generic plate/bracket fallback, which can build
        # at placeholder thickness.
        builders = (
            _try_build_flange_with_bolt_circle,
            _try_build_flanged_hub,
            _try_build_revolved_bushing,
            _try_build_shell_enclosure,
            _try_build_pillow_block,
            _try_build_clevis,
            _try_build_vertical_clevis,
            _try_build_l_or_u_bracket,
            _try_build_stepped_block,
            _try_build_base_with_cyl_boss,
            _try_build_single_view_stepped_shaft,
            _try_build_gusset_bracket,
            _try_build_bent_sheet_bracket,
            _try_build_bent_profile_bracket,
            _try_build_cast_motor_bracket,
            _try_build_hex_coupler,
            _try_build_section_step_plate,
            _try_build_sheet_metal_housing,
            _try_build_plate_with_holes,
            _try_build_split_collar_ring,
            _try_build_turned_adapter,
            _try_build_extrusion_profile,
            _try_build_single_elevation_turned,
            _try_build_ball_post_plate,
            _try_build_bent_face_profile,
            _try_build_flanged_slotted_bushing,
            _try_build_lone_rect_turned,
            _try_build_isometric_angle_bracket,
            _try_build_v_block,
            _try_build_generic_plate_bracket,
        )
        # Primary view roles first; generic geometric reassignments
        # (circular side as top, detail as top, axial-horizontal front
        # transposed) only when no builder matched the primary roles.
        # Each attempt gets a scratch missing list: speculative notes
        # from a builder that did not build must not block, while notes
        # from the builder that DID build (keyway, bend radius, ...)
        # are kept.
        for variant_name, views_by_type in _view_role_variants(views, float(mm_per_pt)):
            for builder in builders:
                if variant_name == "with_detail" and builder not in (
                        _try_build_gusset_bracket, _try_build_hex_coupler,
                        _try_build_single_elevation_turned,
                        _try_build_ball_post_plate):
                    continue
                attempt_missing: List[str] = []
                try:
                    built_pair = builder(views_by_type, parsed, float(mm_per_pt),
                                         projection, attempt_missing)
                except Exception as exc:
                    logger.warning("Vector PDF builder %s failed: %s", builder.__name__, exc)
                    built_pair = None
                if built_pair is not None:
                    missing_info.extend(attempt_missing)
                    view_role_variant = variant_name
                    break
                if builder is _try_build_generic_plate_bracket \
                        and variant_name == "primary":
                    # Specific plate/bracket refusal reasons (profile not
                    # closed, thickness not determined, ...) are kept if
                    # no builder builds in any variant.
                    generic_refusal_reasons = attempt_missing
            if built_pair is not None:
                break

    if built_pair is None:
        for reason in generic_refusal_reasons:
            if reason not in missing_info:
                missing_info.append(reason)
        missing_info.extend(_undetermined_geometry_reasons(
            views, parsed, float(mm_per_pt) if mm_per_pt else None, scale_ok))
        unmatched = [b for b in bound_annotated if not b.get("consumed")]
        if unmatched:
            desc = ", ".join(
                f"'{'/'.join(str(t) for t in (b.get('texts') or [b.get('text')]) if t)}'"
                + (f" ({float(b['value_mm']):g} mm)" if isinstance(b.get("value_mm"), (int, float)) else "")
                for b in unmatched[:8])
            missing_info.append(
                f"{len(unmatched)} bound dimension(s) not modeled (no solid built): {desc}.")
            for _q in _unmodeled_thread_questions(bound_annotated):
                if _q not in missing_info:
                    missing_info.append(_q)
        return {
            "handled": True,
            "is_assembly": False,
            "spec": None,
            "dims": dims,
            "fdg": None,
            "views_present": views_present,
            "view_bounds_map": vb_map,
            "missing_info": missing_info,
            "non_geometric_callouts": non_geo,
            "unclassified_callouts": unclass,
            "bound_callouts": bound_annotated,
            "units_converted_from": units_converted_from,
            "scale_calibrated": scale_ok,
            "scale_residual_rel": parsed.get("scale_residual_rel"),
            "parametric": parametric,
            "multipart": multipart,
            "selected_variant": selected_variant,
            "sheet_summary": {
                "excluded_kinds": sorted({e["kind"] for e in (sheet.get("excluded_boxes") or [])}),
                "arrowheads": len(sheet.get("arrowheads") or []),
                "unit_explicit": bool(parsed.get("unit_explicit")),
                "unit_assumed": bool(parsed.get("unit_assumed")),
                "page_selected": page_selected,
                "page_scores": page_scores,
                "bound_callouts": len(bound_annotated),
                "bound_unmatched": sum(1 for b in bound_annotated if not b.get("consumed")),
                "dual_unit_correction": dual_unit_correction,
                "unarrowed_binding": unarrowed_binding,
                "view_role_variant": view_role_variant,
            },
        }

    spec, features_meta = built_pair
    _orient_revolve_to_drawing_axis(spec, features_meta, view_role_variant)
    # Bound-but-unmodeled dimensions block VERIFIED (never silently
    # ignore); matched ones are recorded consumed with provenance.
    bound_annotated, bound_blocking = _reconcile_bound_callouts(
        bound_callouts, spec, features_meta)
    missing_info.extend(bound_blocking)
    # An unclassified bare numeric annotation whose value (sheet unit)
    # equals a modeled dimension within +/-0.1 mm is that dimension's
    # label, not an unknown annotation; likewise a scale-outlier label
    # whose value is modeled identifies its feature.  Anything else
    # keeps blocking.
    _modeled_vals, _modeled_angs = _modeled_dim_values(spec, features_meta)
    _conv = 25.4 if unit_used == "in" else 1.0
    _kept_unclass = []
    for _u in unclass:
        _txt = str(_u.get("text") or "").strip()
        _resolved = False
        try:
            _val = float(_txt) * _conv
        except ValueError:
            _val = None
        if _val is not None and any(abs(_val - mv) <= 0.1
                                    for mv, _lbl in _modeled_vals):
            _resolved = True
        if not _resolved:
            _kept_unclass.append(_u)
    if len(_kept_unclass) != len(unclass):
        unclass = _kept_unclass
        missing_info = [m for m in missing_info
                        if "unclassified annotation" not in m]
        if unclass:
            _sample = ", ".join(f"'{u['text']}'" for u in unclass[:5])
            missing_info.append(
                f"{len(unclass)} unclassified annotation(s) require "
                f"engineer review: {_sample}.")
    import re as _re_outlier
    _kept_missing = []
    for _m in missing_info:
        _om = _re_outlier.search(
            r"Label-span mismatch.*= ([0-9.]+) mm", _m)
        if _om and any(abs(float(_om.group(1)) - mv) <= 0.1
                       for mv, _lbl in _modeled_vals):
            continue
        _kept_missing.append(_m)
    missing_info = _kept_missing
    # Systematic scale-outlier cluster: label values govern over
    # drawn geometry for features actually modeled at the label
    # (envelope, hole margin, counterbore floor, ...).  The cluster
    # question narrows to outlier labels with no modeled feature;
    # a disclosed placeholder thickness does not count as modeled.
    _placeholder_vals = {
        float(f["params"]["thickness_placeholder_mm"])
        for f in features_meta
        if isinstance((f.get("params") or {}).get(
            "thickness_placeholder_mm"), (int, float))}
    _outlier_dims = [d for d in parsed.get("linear_dims") or []
                     if d.get("scale_outlier")]
    if _outlier_dims and any(
            m.startswith("Systematic label-span offset")
            for m in missing_info):
        def _is_modeled(d: Dict[str, Any]) -> bool:
            v = float(d["value_mm"])
            if any(abs(v - p) <= 0.1 for p in _placeholder_vals):
                return False
            return any(abs(v - mv) <= 0.1
                       for mv, _lbl in _modeled_vals)
        _unmodeled = [d for d in _outlier_dims if not _is_modeled(d)]
        _modeled_out = [d for d in _outlier_dims if _is_modeled(d)]
        missing_info = [
            m for m in missing_info
            if not m.startswith("Systematic label-span offset")]
        if _unmodeled:
            _desc = "; ".join(
                f"'{d.get('raw_text')}' ({d.get('view_type')}) label "
                f"{float(d['value_mm']):g} mm vs drawn "
                f"{float(d.get('measured_mm') or 0):g} mm"
                for d in _unmodeled)
            _note = (
                f" Scale-outlier label(s) "
                f"{sorted({float(d['value_mm']) for d in _modeled_out})} "
                "mm are modeled at their labelled values (labels "
                "govern over drawn geometry)."
                if _modeled_out else "")
            missing_info.append(
                "Scale-outlier dimension(s) with no modeled feature: "
                + _desc
                + " — confirm which feature each label dimensions "
                "or that the labelled value governs before "
                "VERIFIED; outliers stay excluded from scale "
                "calibration." + _note)
    # An isometric view labelled "front" by the segmenter is not a
    # front projection: comparing its silhouette to the model's
    # front projection is invalid evidence (CHECK_A would FAIL on
    # projection mismatch, not geometry).  Drop the crop so
    # CHECK_A reports WARN (unverified), never a false PASS/FAIL.
    if "isometric" in str((spec.feature_graph or {}).get("source")
                          or ""):
        vb_map = {k: v for k, v in vb_map.items() if k != "front"}
    # Multi-size catalog sheet: views belonging to another size
    # column are not projections of the modeled size; comparing
    # them FAILs on variant mismatch, not geometry.
    _fg = spec.feature_graph or {}
    if len(_fg.get("variant_columns") or []) > 1 \
            and _fg.get("modeled_view_types"):
        _keep = {str(v) for v in _fg["modeled_view_types"]}
        vb_map = {k: v for k, v in vb_map.items() if k in _keep}
    fdg = build_feature_dim_graph(features_meta, dims, default_unit="mm", views_present=views_present, ambiguities=[])
    _resolve_identical_hole_ambiguities(fdg)
    _covered_dias = (spec.feature_graph or {}).get(
        "ambiguity_covered_diameters_mm") or []
    if _covered_dias and fdg.get("ambiguities"):
        import re as _re_amb
        def _amb_covered(msg: str) -> bool:
            m = _re_amb.search(
                r"Ambiguous diameter ([0-9.]+) mm", msg)
            return bool(m) and any(
                abs(float(m.group(1)) - float(d)) <= 0.1
                for d in _covered_dias)
        fdg["ambiguities"] = [a for a in fdg["ambiguities"]
                              if not _amb_covered(str(a))]
    return {
        "handled": True,
        "is_assembly": False,
        "spec": spec,
        "dims": dims,
        "fdg": fdg,
        "views_present": views_present,
        "view_bounds_map": vb_map,
        "missing_info": missing_info,
        "non_geometric_callouts": non_geo,
        "unclassified_callouts": unclass,
        "bound_callouts": bound_annotated,
        "units_converted_from": units_converted_from,
        "scale_calibrated": scale_ok,
        "scale_residual_rel": parsed.get("scale_residual_rel"),
        "parametric": parametric,
            "multipart": multipart,
            "selected_variant": selected_variant,
            "sheet_summary": {
            "excluded_kinds": sorted({e["kind"] for e in (sheet.get("excluded_boxes") or [])}),
            "arrowheads": len(sheet.get("arrowheads") or []),
            "unit_explicit": bool(parsed.get("unit_explicit")),
            "unit_assumed": bool(parsed.get("unit_assumed")),
            "page_selected": page_selected,
            "page_scores": page_scores,
            "bound_callouts": len(bound_annotated),
            "bound_unmatched": sum(1 for b in bound_annotated if not b.get("consumed")),
            "dual_unit_correction": dual_unit_correction,
            "unarrowed_binding": unarrowed_binding,
            "view_role_variant": view_role_variant,
        },
    }
