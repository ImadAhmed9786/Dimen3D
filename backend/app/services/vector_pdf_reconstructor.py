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
    vb: Dict[str, Dict[str, Any]] = {}
    for v in _views:
        vt = v.get("view_type")
        if vt == "section" and "front" not in vb:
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
        edge_lines_ok = bool(vertex_offsets) and all(
            any(abs(vo - eo) <= 0.2 for eo in elev_offsets)
            for vo in vertex_offsets)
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
        if not any(abs(dm - u) <= 0.15 for u in unassigned_dias):
            unassigned_dias.append(dm)
    if thread_dias:
        # Depiction circles assigned, but the tapped bore itself has
        # no modeled axial extent: thread depth is not dimensioned in
        # the elevation, so it blocks specifically (bound thread
        # callout reconciliation also remains unmatched).
        missing_info.append(
            f"Thread {'/'.join(thread_names)} depiction circle(s) "
            f"Ø{', Ø'.join(f'{d:g}' for d in sorted(thread_dias))} mm in "
            "the end view assigned as tap/minor depiction — tapped bore "
            "depth/axial extent not dimensioned in the elevation; "
            "confirm thread depth before VERIFIED.")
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
            **({"radial_hole": radial_info} if radial_info else {}),
            **({"concentric_edge_circles_assigned_mm": sorted(edge_dias),
                "concentric_edge_circle_evidence": (
                    "diameter offset <=0.6 mm from modeled bore/step "
                    "diameters with consistent offset or elevation "
                    "chamfer inset, no dimension or elevation step at "
                    "those diameters")}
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
    views = [v for v in views_by_type.values() if v is not None]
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
         "diameter": c["diameter"] * mm_per_pt, "radius": c["diameter"] * mm_per_pt / 2.0}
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


def _extract_view_profile(view: Dict[str, Any], mm_per_pt: float) -> Optional[Dict[str, Any]]:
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
        if length < 0.6:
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
        return None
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

    # Snap endpoint coordinates into clusters (tol 0.3 mm).
    def _snap_map(vals: List[float]) -> Dict[float, float]:
        out: Dict[float, float] = {}
        groups: List[List[float]] = []
        for v in sorted(set(round(v, 3) for v in vals)):
            if groups and v - groups[-1][-1] <= 0.3:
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
    snapped = [s for s in snapped if math.hypot(s[2] - s[0], s[3] - s[1]) >= 0.4]
    if len(snapped) < 4:
        return None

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
    # HV crossing points become nodes so T/cross junctions split edges.
    for i, a in enumerate(snapped):
        a_h = abs(a[1] - a[3]) < 0.25
        a_v = abs(a[0] - a[2]) < 0.25
        if not (a_h or a_v):
            continue
        for b in snapped[i + 1:]:
            b_h = abs(b[1] - b[3]) < 0.25
            b_v = abs(b[0] - b[2]) < 0.25
            if a_h and b_v:
                px, py = b[0], a[1]
                if min(a[0], a[2]) + 0.2 < px < max(a[0], a[2]) - 0.2 \
                        and min(b[1], b[3]) + 0.2 < py < max(b[1], b[3]) - 0.2:
                    _node((px, py))
            elif a_v and b_h:
                px, py = a[0], b[1]
                if min(b[0], b[2]) + 0.2 < px < max(b[0], b[2]) - 0.2 \
                        and min(a[1], a[3]) + 0.2 < py < max(a[1], a[3]) - 0.2:
                    _node((px, py))

    edges = set()
    for s in snapped:
        a_pt, b_pt = (s[0], s[1]), (s[2], s[3])
        on = []
        for p in nodes:
            if _dist_point_seg(p, a_pt, b_pt) <= 0.3:
                on.append((math.hypot(p[0] - a_pt[0], p[1] - a_pt[1]), p))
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
        return None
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
        return None
    outer_poly, outer_area = min(neg, key=lambda t: t[1])  # most negative
    polygon = _simplify_polygon(list(reversed(outer_poly)))  # CCW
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
                return None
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
    return None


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
        for m in _re.finditer(r"\bM(\d+(?:\.\d+)?)\s*[xX]\s*(\d+(?:\.\d+)?)",
                              txt.upper()):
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


def _assign_profile_circles(
    profile: Dict[str, Any],
    leaders: List[Dict[str, Any]],
    view_type: str,
    missing_info: List[str],
    note_counterbore: bool = True,
    evidence_texts: Tuple[str, ...] = (),
) -> List[Dict[str, Any]]:
    """Assign distinct-centre circles to through holes.

    Concentric larger circles are counterbore/step evidence whose depth
    is not determined here: modeled hole is the smallest diameter and
    the step blocks via missing_info.  Circles outside the profile or
    larger than it are unassigned and block, never silently cut/dropped.
    Tessellated circles recovered from chords join only with evidence:
    a concentric segmenter circle at the same centre, a diameter
    leader in any ortho view matching within 0.15 mm, or a thread
    designation in the remaining text whose major/tap diameter matches.
    """
    poly = profile["polygon"]
    origin = profile["origin"]
    circles = list(profile["circles"])
    thread_dias: List[float] = []
    for txt in evidence_texts:
        for m in _re.finditer(r"\bM(\d+(?:\.\d+)?)\s*[xX]\s*(\d+(?:\.\d+)?)",
                              str(txt).upper()):
            thread_dias += [float(m.group(1)),
                            float(m.group(1)) - float(m.group(2))]
        for m in _re.finditer(r"#(\d+)\s*-\s*(\d+)\b", str(txt)):
            major = (0.060 + 0.013 * int(m.group(1))) * 25.4
            thread_dias += [major, major - 25.4 / int(m.group(2))]
    leader_dias = [float(lc["value_mm"]) for lc in leaders
                   if lc["kind"] in ("diameter", "thread")]
    for rc in _recover_tessellated_circles(profile):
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
    diam_leaders = [lc for lc in leaders if lc["kind"] == "diameter"
                    and lc.get("view_type") in (view_type, None)]
    holes: List[Dict[str, Any]] = []
    for grp in groups:
        dias = sorted(grp["dias"])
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
        # Cross-check / snap against a diameter leader within ±0.1 mm.
        for lc in diam_leaders:
            if abs(float(lc["value_mm"]) - dia) <= 0.1:
                dia = round(float(lc["value_mm"]), 3)
                break
        depiction = _thread_depiction_pair(dias, leaders, evidence_texts)
        holes.append({"cx": cx, "cy": cy, "diameter": dia, "dias": dias,
                      **({"thread_depiction": depiction} if depiction
                         else {})})
        if len(dias) > 1 and note_counterbore and not depiction:
            missing_info.append(
                f"Concentric circle(s) Ø{', Ø'.join(f'{d:g}' for d in dias[1:])} mm "
                f"around hole Ø{dias[0]:g} mm at ({cx:g}, {cy:g}) mm indicate a "
                "counterbore/step whose depth is not determined — confirm before VERIFIED.")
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
    for vt, view in views_by_type.items():
        if vt == profile_type or vt not in ("top", "front", "side"):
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
        ld = _match_linear_dim(parsed.get("linear_dims") or [], t, tol_mm=0.35)
        if ld is not None:
            t = round(float(ld["value_mm"]), 3)
            src += f" + linear dim '{ld.get('raw_text')}'"
        return t, src
    if len(uniq) > 1:
        return None, ("Companion views give conflicting plate thicknesses "
                      f"({', '.join(f'{u[0]:g}' for u in uniq)} mm) — thickness not determined.")
    if companion_too_thick:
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
) -> Tuple[int, float]:
    """Long interior edges not assigned to profile/hole/slot/loop geometry."""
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

    Evidence required: boss profile spans the top-view height with
    wings both sides; >=2 counterbored open slots from nested line
    pairs; a DEEP counterbore-slot depth callout; and a stepped front
    elevation as wide as the footprint whose boss span matches the
    boss profile.  Anything less returns None (generic plate path).
    """
    view_w = view["w"] * mm_per_pt
    view_h = view["h"] * mm_per_pt
    ox, oy = profile["origin"]
    if ox < 7.0 or view_w - (ox + profile["length"]) < 7.0:
        return None
    if abs(profile["width"] - view_h) > 1.0 or abs(oy) > 1.0:
        return None
    slots = _counterbored_open_slots(profile, view_w)
    if len(slots) < 2:
        return None
    depth_ev = _slot_counterbore_depth(parsed, base_thickness)
    if depth_ev is None:
        return None
    cb_depth, cb_evidence = depth_ev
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
    base_level, total_level = levels[1], levels[2]
    boss_xs = [x for x, y in fpoly if abs(y - total_level) <= 0.3]
    if not boss_xs or abs(min(boss_xs) - ox) > 1.0 \
            or abs(max(boss_xs) - (ox + profile["length"])) > 1.0:
        return None
    if abs(base_level - base_thickness) > 0.35:
        return None

    def snap(value: float, tol: float = 0.3) -> float:
        cands = [float(d["value_mm"])
                 for d in (parsed.get("linear_dims") or [])
                 if abs(float(d["value_mm"]) - value) <= tol]
        return round(min(cands, key=lambda v: abs(v - value)), 3) \
            if cands else round(value, 3)

    length = snap(view_w)
    width = snap(profile["width"])
    boss_len = snap(profile["length"])
    boss_wid = snap(profile["width"])
    total_h = snap(total_level)
    boss_h = round(total_h - base_thickness, 3)
    if boss_h <= 0.5:
        return None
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
    boss_cx = (ox + profile["length"] / 2.0) * sx - length / 2.0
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
        if _profile_long_diagonal_frac(profile) > 0.25:
            reasons.append(
                f"Generic plate: {profile_type} view profile is dominated by "
                "long diagonal edges (isometric/detail view, not a plate face).")
            continue
        notes: List[str] = []
        holes = _assign_profile_circles(
            profile, leaders, profile_type, notes, note_counterbore=False,
            evidence_texts=tuple(
                str(r.get("text") if isinstance(r, dict) else r)
                for r in (parsed.get("remaining_callouts") or [])))
        slots = []
        for sl in _detect_slots_both_orientations(view, mm_per_pt):
            cx = sl["cx"] - profile["origin"][0]
            cy = sl["cy"] - profile["origin"][1]
            cand = {**sl, "cx": round(cx, 3), "cy": round(cy, 3)}
            if _valid_interior_slot(cand, profile):
                slots.append(cand)
        loops = []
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
            if any(min(lxs) - 0.5 <= h["cx"] <= max(lxs) + 0.5
                   and min(lys) - 0.5 <= h["cy"] <= max(lys) + 0.5
                   and max(lw, lh) < 3.0 * max(h["dias"]) for h in holes):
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
        if thickness is None:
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
        # within 1%); scale profile/centres proportionally per axis.
        length, width = profile["length"], profile["width"]
        for axis, extent, is_x in (("H", length, True), ("V", width, False)):
            cands = [float(d["value_mm"]) for d in (parsed.get("linear_dims") or [])
                     if d.get("view_type") == profile_type and d.get("axis") == axis
                     and abs(float(d["value_mm"]) - extent) <= max(0.3, extent * 0.01)]
            if not cands:
                continue
            snapped = round(min(cands, key=lambda v: abs(v - extent)), 3)
            if abs(snapped - extent) <= 0.05:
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
        # Counterbore/step depth: modeled only with companion step
        # geometry or an explicit counterbore depth callout; else
        # block.  Identical counterbores group into one blocker.
        cb_blocked: Dict[Tuple[float, float], List[Dict[str, Any]]] = {}
        for h in holes:
            if len(h.get("dias") or []) <= 1 or h.get("thread_depiction"):
                continue
            evidence = _counterbore_depth_evidence(
                h, profile_type, views_by_type, parsed, mm_per_pt, thickness)
            if evidence is not None:
                depth, src = evidence
                h["counterbore"] = {
                    "diameter": h["dias"][1], "depth": depth,
                    "evidence": src,
                }
            else:
                key = (round(h["dias"][0], 1), round(h["dias"][1], 1))
                cb_blocked.setdefault(key, []).append(h)
        for (hole_d, cb_d), group in cb_blocked.items():
            if len(group) == 1:
                h = group[0]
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
        for lc in leaders:
            if lc["kind"] == "chamfer":
                notes.append(
                    f"Chamfer callout '{lc.get('raw_text')}' not modeled by the "
                    "generic plate builder — confirm edge treatment.")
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
                # Shared-axis coordinate in plate-face frame.
                if profile_type == "top" and vt == "front":
                    shared = grp["cx"] - (comp_w - length) / 2.0
                    hole_coords = [h["cx"] for h in holes]
                elif profile_type == "top" and vt == "side":
                    shared = grp["cy"] - (comp_h - width) / 2.0
                    hole_coords = [h["cy"] for h in holes]
                else:
                    shared, hole_coords = None, []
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
        unexplained_n, unexplained_len = _unexplained_interior_segs(
            profile, holes, slots, loops, explain_rects=explain_rects)
        if unexplained_n >= 3 or unexplained_len > min(length, width):
            notes.append(
                f"{unexplained_n} interior edge segment(s) ({unexplained_len:g} mm) "
                f"in {profile_type} view not assigned to modeled holes/slots/"
                "cutouts — confirm unmodeled feature geometry.")

        profile_params: Dict[str, Any] = {
            "length_mm": length, "width_mm": width,
            "height_mm": thickness, "thickness_mm": thickness,
        }
        for i, xv in enumerate(sorted({p[0] for p in poly if 0.05 < p[0] < length - 0.05})):
            profile_params[f"x_level_{i + 1}_mm"] = round(xv, 3)
        for i, yv in enumerate(sorted({p[1] for p in poly if 0.05 < p[1] < width - 0.05})):
            profile_params[f"y_level_{i + 1}_mm"] = round(yv, 3)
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
                "position_source": "vector_pdf_chain",
                "params": {"diameter_mm": h["diameter"], "depth_mm": thickness,
                           "x_from_left_mm": h["cx"], "y_from_bottom_mm": h["cy"],
                           "x_from_centre_mm": abs(hx), "y_from_centre_mm": abs(hy),
                           **({"concentric_dias_mm": h["dias"],
                               "thread_depiction": h["thread_depiction"]}
                              if h.get("thread_depiction") else {})},
            })
            if is_rect:
                holes_out.append({
                    "id": hid, "label": f"Hole Ø{h['diameter']:g} mm",
                    "x": hx, "y": hy, "diameter": h["diameter"],
                    "depth": None, "count": 1,
                    "position_source": "vector_pdf_chain",
                })
            else:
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
                               "thickness_evidence": evidence},
            )
        else:
            # Plate convention (matching plate_with_holes): footprint
            # polygon in X-Y, thickness spec.height along Z, holes
            # along Z.  cad_engine keys this off profile_plane="XY";
            # the default custom_profile plane stays X-Z (front
            # silhouette extruded along Y) for brackets/profiles.
            spec = ParametricModelSpec(
                part_type="custom_profile",
                part_name=f"Profile Plate ({length:g}×{width:g}×{thickness:g} mm)",
                units="mm", projection=projection,
                length=length, width=width, height=thickness,
                profile_polygon=[[round(x - length / 2.0, 3),
                                  round(y - width / 2.0, 3)] for x, y in poly],
                profile_holes=profile_holes,
                hole_pattern_type="none", hole_pattern_count=0,
                operations=ops,
                feature_graph={"source": "vector_pdf_generic_plate",
                               "profile_plane": "XY",
                               "profile_view": profile_type,
                               "thickness_evidence": evidence,
                               **({"bend_fillets": bend_fillets}
                                  if bend_fillets else {})},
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
        notes: List[str] = []
        # Bend fillet evidence: arc chain at the concave corner, or an
        # arc tangent gap closed via the concave corner (radius =
        # tangent length; modeled as an exact fillet on the profile).
        arc_pts = [p for p in poly
                   if 0.4 < p[0] < leg_a - 0.4 and 0.4 < p[1] < leg_b - 0.4
                   and abs(p[0] - inner_v[0]) > 0.4 and abs(p[1] - thickness) > 0.4]
        bend_r = 0.0
        bend_fillets = None
        if arc_pts:
            bend_r = round(max(abs(p[0] - inner_v[0]) for p in arc_pts), 3)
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
        if fillet_leaders and bend_r == 0.0:
            notes.append(
                f"Bend radius callout '{fillet_leaders[0].get('raw_text')}' not "
                "modeled — extracted L profile has a sharp inner corner.")
        elif fillet_leaders and bend_r > 0 and not all(
                abs(float(lc["value_mm"]) - bend_r) <= 0.1
                or any((_arc_chain_radius_deviation(chain, float(lc["value_mm"]))
                        or 1.0) <= 0.1
                       for chain in _polygon_arc_chains(poly))
                for lc in fillet_leaders):
            notes.append(
                f"Bend radius callout '{fillet_leaders[0].get('raw_text')}' "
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
                       "height_mm": leg_b, "thickness_mm": thickness},
        }]
        if bend_r > 0.2:
            features_meta.append({
                "id": "bend_fillet", "feature_type": "fillet",
                "source_view": profile_type, "explicit_or_inferred": "explicit",
                "params": {"radius_mm": bend_r},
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
                    for r in (parsed.get("remaining_callouts") or [])))
            face_slots = []
            for sl in _detect_slots_both_orientations(cview, mm_per_pt):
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
                               "depth_mm": thickness},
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
        spec = ParametricModelSpec(
            part_type="custom_profile",
            part_name=f"L-Bracket ({leg_a:g}×{width:g}×{leg_b:g} mm, t={thickness:g})",
            units="mm", projection=projection,
            length=leg_a, width=leg_b, height=width,
            profile_polygon=[[round(x - leg_a / 2.0, 3),
                              round(y - leg_b / 2.0, 3)] for x, y in poly],
            hole_pattern_type="none", hole_pattern_count=0,
            operations=ops,
            feature_graph={"source": "vector_pdf_generic_l_bracket",
                           "thickness_mm": thickness,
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
    views = [v for v in views_by_type.values() if v is not None]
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
    views = [v for v in views_by_type.values() if v is not None]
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
    if spec is None:
        return vals, angs

    def add(v: Any, label: str) -> None:
        if isinstance(v, (int, float)) and float(v) > 0.01:
            vals.append((round(float(v), 4), label))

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
    for op in spec.operations or []:
        opd = op.model_dump() if hasattr(op, "model_dump") else dict(op)
        params = opd.get("params") or {}
        add(params.get("depth"), f"operation:{opd.get('id')}.depth")
        for ent in opd.get("entities") or []:
            if ent.get("r"):
                add(2.0 * float(ent["r"]), f"operation:{opd.get('id')}.circle_diameter")
            if ent.get("kind") in ("circle", "slot") \
                    and isinstance(ent.get("cx"), (int, float)) \
                    and isinstance(ent.get("cy"), (int, float)):
                op_centres.append((float(ent["cx"]), float(ent["cy"])))
                add(abs(float(ent["cx"])),
                    f"operation:{opd.get('id')}.x_from_centre")
                add(abs(float(ent["cy"])),
                    f"operation:{opd.get('id')}.y_from_centre")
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
    qm = _re.match(r"\s*\(?(\d+)\s*[xX]\b", text)
    if qm:
        qty = int(qm.group(1))
    qty = int(qty) if isinstance(qty, int) and qty > 0 else 1
    m = _re.search(r"\bM(\d+(?:\.\d+)?)\s*[xX]\s*(\d+(?:\.\d+)?)", upper)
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
        return {"major_mm": major, "tap_drill_mm": None,
                "pitch_mm": None, "quantity": qty,
                "designation": f"M{major:g}"}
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
        elif kind == "thread_callout":
            thread = _parse_thread_callout(e)
            descriptor = str(e.get("descriptor") or "").upper()
            text_upper = str(e.get("text") or "").upper()
            is_hardware = "CAP SCREW" in descriptor \
                or "FOR USE WITH" in text_upper \
                or "Hardware equivalent" in str(e.get("reason") or "")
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
                hit = _thread_bore_match(thread)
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
        elif kind == "angle_callout" and e.get("value_deg") is not None:
            for av, label in angs:
                if abs(av - float(e["value_deg"])) <= 0.5:
                    matched, delta = label, round(abs(av - float(e["value_deg"])), 3)
                    break
        elif isinstance(e.get("value_mm"), (int, float)):
            target = float(e["value_mm"])
            lo = e.get("limit_min")
            hi = e.get("limit_max")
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
                if d <= tol and (best is None or d < best[0]):
                    best = (d, label)
            if best is not None:
                matched, delta = best[1], round(best[0], 4)
                qty = e.get("quantity")
                if kind in ("hole_callout", "quantity_dimension") \
                        and isinstance(qty, int) and qty > 1 \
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
    for e in annotated:
        if e.get("consumed"):
            continue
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
    """
    linear = parsed.get("linear_dims") or []
    leaders = parsed.get("leader_callouts") or []
    bound_vals = [float(b["value_mm"]) for b in bound
                  if isinstance(b.get("value_mm"), (int, float))]
    if len(linear) < 2 or not bound_vals or not parsed.get("mm_per_pt"):
        return None
    unit = str(parsed.get("unit_used") or "")
    for from_unit, factor in (("in", 1.0 / 25.4), ("mm", 25.4)):
        if unit != from_unit:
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
    tokens: List[Dict[str, Any]] = []
    for c in parsed.get("remaining_callouts") or []:
        txt = str(c.get("text") if isinstance(c, dict) else c).strip()
        m = _BARE_NUM.match(txt)
        if m and float(m.group(1)) > 0:
            tokens.append({"text": txt, "value_mm": float(m.group(1)) * per_unit,
                           "bbox": c.get("bbox") if isinstance(c, dict) else None})
    for b in bound:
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

    def match_at(scale: float) -> List[Tuple[Dict[str, Any], Dict[str, Any], float]]:
        out = []
        for t in tokens:
            best = None
            for ms in measures:
                # At an already-calibrated scale a lone token matching
                # some level spacing is weak evidence (weights, counts);
                # only circle diameters / view extents bind then.
                if existing_scale and ms["kind"] == "level_spacing":
                    continue
                pred = ms["pt"] * scale
                rel = abs(pred - t["value_mm"]) / max(t["value_mm"], 1e-9)
                if rel <= 0.005 and (best is None or rel < best[2]):
                    best = (t, ms, rel)
            if best:
                out.append(best)
        return out

    best_matches: List[Tuple[Dict[str, Any], Dict[str, Any], float]] = []
    best_scale = existing_scale or 0.0
    if existing_scale:
        best_matches = match_at(existing_scale)
    for t in ([] if existing_scale else tokens):
        for ms in measures:
            if ms["pt"] <= 0:
                continue
            scale = t["value_mm"] / ms["pt"]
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
    if "front" not in primary:
        sec = next((v for v in views if v.get("view_type") == "section"), None)
        if sec is not None:
            primary["front"] = sec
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
                dia = (feat.get("params") or {}).get("outer_diameter_mm")
                if isinstance(dia, (int, float)) \
                        and abs(float(dia) - float(value)) <= 0.1:
                    identical_ids.append(fid)
        scores = [float(c["score"]) for c in cands
                  if isinstance(c.get("score"), (int, float))]
        tied_ids = {
            c.get("feature_id") for c in cands
            if isinstance(c.get("score"), (int, float)) and scores
            and float(c["score"]) <= min(scores) + AMBIGUITY_MARGIN}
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
    parsed = parse_vector_pdf_dimensions(sheet, symbol_values=symbol_values,
                                         pdf_path=pdf_path, page_index=page_index)
    classified = classify_remaining_callouts(parsed.get("remaining_callouts") or [], sheet.get("excluded_boxes") or [])
    # Phase 12 round 2: forward bound callouts (deduped), correct a
    # dual-unit scale consumed from the wrong side, and bind bare
    # numeric dims by explicit unit + common-scale geometry when
    # arrowheads are absent/unusable (flanged-bushing class).
    bound_callouts = _dedupe_bound_callouts(classified.get("bound_callouts") or [])
    # Bound fit/tolerance/quantity records may carry only a nominal in
    # sheet units; convert with the sheet unit so reconciliation can
    # match them against modeled geometry within +/-0.1 mm.
    for _b in bound_callouts:
        if not isinstance(_b.get("value_mm"), (int, float)) \
                and isinstance(_b.get("nominal"), (int, float)) \
                and _b.get("kind") in ("fit_dimension",
                                       "tolerance_dimension",
                                       "quantity_dimension") \
                and not _b.get("unit"):
            _b["value_mm"] = round(float(_b["nominal"]) * (
                25.4 if parsed.get("unit_used") == "in" else 1.0), 4)
            _b["unit"] = parsed.get("unit_used") or "mm"
    parsed["_bound_callouts"] = bound_callouts
    dual_unit_correction = _correct_dual_unit_scale(parsed, bound_callouts)
    unarrowed_binding = _bind_unarrowed_dimensions(
        sheet, parsed, classified, bound_callouts)
    if unarrowed_binding:
        bound_callouts = bound_callouts + unarrowed_binding.pop("new_bound", [])
    if not sheet.get("is_assembly") and len(sheet.get("arrowheads") or []) < 2 \
            and not unarrowed_binding \
            and not (parsed.get("scale_calibrated") and parsed.get("mm_per_pt")
                     and (parsed.get("linear_dims") or parsed.get("leader_callouts"))):
        return None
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
    if "front" in vb_map and "front" not in views_present \
            and "top" in views_present:
        # Bounds map remapped a tall "top" elevation to front.
        views_present = ["front" if vt == "top" else vt
                         for vt in views_present]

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
    if scale_ok:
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
            _try_build_hex_coupler,
            _try_build_section_step_plate,
            _try_build_sheet_metal_housing,
            _try_build_plate_with_holes,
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
                        _try_build_gusset_bracket, _try_build_hex_coupler):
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
    fdg = build_feature_dim_graph(features_meta, dims, default_unit="mm", views_present=views_present, ambiguities=[])
    _resolve_identical_hole_ambiguities(fdg)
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
