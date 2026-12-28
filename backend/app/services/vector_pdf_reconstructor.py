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

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.schemas import ParametricModelSpec
from app.services.callout_classifier import classify_remaining_callouts
from app.services.dim_line_parser import parse_vector_pdf_dimensions
from app.services.feature_dim_graph import build_feature_dim_graph
from app.services.sheet_segmenter import segment_pdf_sheet

logger = logging.getLogger(__name__)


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
            "source": "vector_dim_line",
            "axis": ld["axis"],
            "view_type": ld.get("view_type"),
            "confidence": 0.98,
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
            "unit": "mm",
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
    vb: Dict[str, Dict[str, Any]] = {}
    for v in sheet.get("views") or []:
        vt = v.get("view_type")
        if vt == "section" and "front" not in vb:
            vt = "front"
        if vt not in ("front", "top", "side") or vt in vb:
            continue
        x0, y0, x1, y1 = v["bbox"]
        vb[vt] = {
            "x": round(x0 * zoom, 1),
            "y": round(y0 * zoom, 1),
            "w": round((x1 - x0) * zoom, 1),
            "h": round((y1 - y0) * zoom, 1),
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

    spec = ParametricModelSpec(
        part_type="multiview_feature_graph",
        part_name=f"Stepped Revolved ({tw_mm:.1f}×{fh_mm:.1f} mm)",
        units="mm",
        projection=projection,
        length=round(tw_mm, 3),
        width=round(tw_mm, 3),
        height=round(fh_mm, 3),
        outer_diameter=round(max(s["r_out"] * 2.0 for s in segs), 3),
        inner_diameter=round(bore_d, 3),
        chamfer_size=round(chamfer_mm, 3),
        hole_pattern_type="none",
        hole_pattern_count=0,
        feature_graph={
            "source": "vector_pdf_revolved",
            "revolve_axis": "Z",
            "revolve_segments": segs,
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
            if abs(y0_a - y0_b) <= 0.5 and abs(y1_a - y1_b) <= 0.5 and 3.0 <= span_w <= span_l * 0.95:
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
    if abs(top_v["w"] * mm_per_pt - L_mm) > max(1.0, L_mm * 0.03):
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
        hx = round((c["cx"] - top_v["cx"]) * mm_per_pt, 3)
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
        sx = sl["cx_mm"]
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
    sheet = segment_pdf_sheet(pdf_path, page_index=page_index)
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
                _best_sheet = segment_pdf_sheet(pdf_path, page_index=best_page)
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
    if not sheet.get("is_assembly") and len(sheet.get("arrowheads") or []) < 2:
        return None

    parsed = parse_vector_pdf_dimensions(sheet, symbol_values=symbol_values,
                                         pdf_path=pdf_path, page_index=page_index)
    classified = classify_remaining_callouts(parsed.get("remaining_callouts") or [], sheet.get("excluded_boxes") or [])
    non_geo = classified["non_geometric_callouts"]
    unclass = classified["unclassified_callouts"]

    # Phase 9 Steps 3-4: parametric size-table + multi-part sheet detection.
    parametric = None
    multipart = None
    try:
        from app.services.parametric_table import detect_parametric_sheet, extract_text_elements
        from app.services.multipart_sheet import detect_multipart_sheet
        _els = extract_text_elements(str(pdf_path), page_index=page_index)
        parametric = detect_parametric_sheet(_els)
        _mp = detect_multipart_sheet(_els)
        # Only strong multi-part evidence becomes a clarification question;
        # title-only heuristics on catalog sheets are false positives.
        if _mp and (_mp.get("confidence", 0) >= 0.8 or any(
            pt.get("source") in ("numbered_label", "parts_list") for pt in _mp.get("parts", [])
        )):
            multipart = _mp
    except Exception as exc:
        logger.warning("Phase 9 sheet-type detection failed: %s", exc)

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
    views_present = [v["view_type"] for v in views if v.get("view_type")]
    vb_map = _build_pdf_view_bounds_map(sheet, prep, zoom=2.0)

    missing_info: List[str] = list(parsed.get("issues") or [])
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
    if parametric and not selected_variant:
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
            },
        }

    dims = _convert_dims_for_fdg(parsed, unit_used)
    mm_per_pt = parsed.get("mm_per_pt")
    scale_ok = bool(parsed.get("scale_calibrated") and mm_per_pt and mm_per_pt > 0)
    views_by_type = {}
    for v in views:
        vt = v.get("view_type")
        if vt in ("top", "front", "side") and vt not in views_by_type:
            views_by_type[vt] = v
    # A Section view acts as Front/elevation when no separate Front view is present!
    if "front" not in views_by_type:
        sec_v = next((v for v in views if v.get("view_type") == "section"), None)
        if sec_v is not None:
            views_by_type["front"] = sec_v

    built_pair: Optional[Tuple[ParametricModelSpec, List[Dict[str, Any]]]] = None
    if scale_ok:
        for builder in (
            _try_build_flange_with_bolt_circle,
            _try_build_revolved_bushing,
            _try_build_shell_enclosure,
            _try_build_pillow_block,
            _try_build_clevis,
            _try_build_l_or_u_bracket,
            _try_build_stepped_block,
            _try_build_base_with_cyl_boss,
            _try_build_single_view_stepped_shaft,
            _try_build_plate_with_holes,
        ):
            try:
                built_pair = builder(views_by_type, parsed, float(mm_per_pt), projection, missing_info)
            except Exception as exc:
                logger.warning("Vector PDF builder %s failed: %s", builder.__name__, exc)
                built_pair = None
            if built_pair is not None:
                break

    if built_pair is None:
        if not scale_ok:
            missing_info.append("Dimension-line scale could not be calibrated within ±0.5% — confirm dimensions manually.")
        else:
            missing_info.append("Complex multi-view geometry requires additional feature/view confirmation before solid reconstruction.")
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
            },
        }

    spec, features_meta = built_pair
    fdg = build_feature_dim_graph(features_meta, dims, default_unit="mm", views_present=views_present, ambiguities=[])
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
        },
    }
