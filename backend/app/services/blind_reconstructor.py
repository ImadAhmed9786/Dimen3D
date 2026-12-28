"""Genuine, General-Purpose, Zero-Hardcode Blind 2D-to-3D CAD Reconstructor.

Accepts ONLY a drawing file path (.dxf, .svg, .png, .jpg, .jpeg, .pdf) — NEVER receives
ground-truth CAD specifications, component names, or benchmark dimensions!

Pipeline:
1. Parse vector geometry (DXF/SVG) or raster CV + OCR (PNG/JPG/PDF).
2. Cluster entities into orthographic/sectional views (FRONT, TOP, SIDE, SECTION).
3. Detect true mechanical features (outer envelopes, stepped revolved profiles, concentric bores,
   through/blind holes, bolt circles, obround slots, rectangular pockets, L/stepped profiles,
   mounting bases, ribs, fillets, chamfers).
4. Build an explicit Feature-to-Dimension Association Graph (feature_dim_graph).
5. Flag missing critical dimensions / ambiguities honestly (returns NEEDS CLARIFICATION).
6. Build genuine editable OpenCASCADE B-Rep solid via build123d (extrude, revolve, boolean cuts,
   fillet, chamfer, circular patterns) + run discrepancy-driven correction loop.
"""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.schemas import ParametricModelSpec
from app.services.feature_dim_graph import build_feature_dim_graph

logger = logging.getLogger(__name__)


def _to_mm(v: float, unit: str = "mm") -> float:
    return float(v) * 25.4 if str(unit).lower() == "in" else float(v)


def _poly_bbox(pts: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _poly_area(pts: List[Tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    a = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        a += x1 * y2 - x2 * y1
    return abs(a) * 0.5


def _is_axis_aligned_rect(pts: List[Tuple[float, float]], tol: float = 0.4) -> bool:
    if len(pts) < 4:
        return False
    clean = list(pts)
    if len(clean) >= 2 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) < tol:
        clean = clean[:-1]
    if len(clean) != 4:
        return False
    x0, y0, x1, y1 = _poly_bbox(clean)
    area_box = (x1 - x0) * (y1 - y0)
    if area_box <= 1.0:
        return False
    return abs(_poly_area(clean) - area_box) / area_box < 0.04


def _cluster_dxf_views(parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Cluster DXF entities into separated orthographic/sectional views using connected bounding boxes."""
    raw_items: List[Dict[str, Any]] = []
    for ln in parsed.get("lines", []):
        if ln.get("line_type") in ("dimension",):
            continue
        b = (min(ln["x1"], ln["x2"]), min(ln["y1"], ln["y2"]), max(ln["x1"], ln["x2"]), max(ln["y1"], ln["y2"]))
        raw_items.append({"kind": "line", "bbox": b, "obj": ln})
    for c in parsed.get("circles", []):
        cx, cy, r = c["cx"], c["cy"], c["radius"]
        raw_items.append({"kind": "circle", "bbox": (cx - r, cy - r, cx + r, cy + r), "obj": c})
    for a in parsed.get("arcs", []):
        cx, cy, r = a["cx"], a["cy"], a["radius"]
        raw_items.append({"kind": "arc", "bbox": (cx - r, cy - r, cx + r, cy + r), "obj": a})
    for pl in parsed.get("polylines", []):
        if not pl.get("points"):
            continue
        raw_items.append({"kind": "polyline", "bbox": _poly_bbox(pl["points"]), "obj": pl})

    if not raw_items:
        return []

    global_x0 = min(it["bbox"][0] for it in raw_items)
    global_x1 = max(it["bbox"][2] for it in raw_items)
    global_y0 = min(it["bbox"][1] for it in raw_items)
    global_y1 = max(it["bbox"][3] for it in raw_items)
    # Gap margin for grouping entities belonging to the same view (strictly smaller than inter-view gap!)
    span = max(global_x1 - global_x0, global_y1 - global_y0, 50.0)
    margin = max(6.0, min(22.0, span * 0.035))

    parent = list(range(len(raw_items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    def overlaps(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
        return not (a[2] + margin < b[0] or b[2] + margin < a[0] or a[3] + margin < b[1] or b[3] + margin < a[1])

    for i in range(len(raw_items)):
        for j in range(i + 1, len(raw_items)):
            if overlaps(raw_items[i]["bbox"], raw_items[j]["bbox"]):
                union(i, j)

    groups: Dict[int, List[Dict[str, Any]]] = {}
    for i, it in enumerate(raw_items):
        groups.setdefault(find(i), []).append(it)

    views: List[Dict[str, Any]] = []
    for grp in groups.values():
        x0 = min(it["bbox"][0] for it in grp)
        y0 = min(it["bbox"][1] for it in grp)
        x1 = max(it["bbox"][2] for it in grp)
        y1 = max(it["bbox"][3] for it in grp)
        if (x1 - x0) < 4.0 and (y1 - y0) < 4.0:
            continue
        views.append({
            "bbox": (x0, y0, x1, y1),
            "width": round(x1 - x0, 3),
            "height": round(y1 - y0, 3),
            "cx": 0.5 * (x0 + x1),
            "cy": 0.5 * (y0 + y1),
            "lines": [it["obj"] for it in grp if it["kind"] == "line"],
            "circles": [it["obj"] for it in grp if it["kind"] == "circle"],
            "arcs": [it["obj"] for it in grp if it["kind"] == "arc"],
            "polylines": [it["obj"] for it in grp if it["kind"] == "polyline"],
            "texts": [],
            "view_type": "unknown",
        })

    # Attach nearby texts strictly to the view whose bbox boundary is CLOSEST (exact distance, no 0-clamp tie!)
    def _dist_to_bbox(px: float, py: float, b: Tuple[float, float, float, float]) -> float:
        bx0, by0, bx1, by1 = b
        dx = max(bx0 - px, 0.0, px - bx1)
        dy = max(by0 - py, 0.0, py - by1)
        return math.hypot(dx, dy)

    for t in parsed.get("texts", []):
        tx, ty = float(t.get("x", 0.0)), float(t.get("y", 0.0))
        if not views:
            break
        best_v = min(views, key=lambda v: _dist_to_bbox(tx, ty, v["bbox"]))
        best_v["texts"].append(t)

    # Classify view types strictly by explicit view labels first, then standard orthographic layout
    label_re = {
        "section": re.compile(r"\b(?:section|sec\.?)\s*[a-z]\s*-\s*[a-z]\b|\bsection\b", re.IGNORECASE),
        "top": re.compile(r"\btop\s*view\b|\bplan\s*view\b|\btop\b", re.IGNORECASE),
        "side": re.compile(r"\bside\s*view\b|\bright\s*view\b|\bleft\s*view\b|\bend\s*view\b|\bside\b", re.IGNORECASE),
        "front": re.compile(r"\bfront\s*view\b|\belevation\b|\bfront\b", re.IGNORECASE),
    }
    used_types: set[str] = set()
    for v in views:
        joined = " ".join(str(t.get("text", "")) for t in v["texts"])
        for vt, pat in label_re.items():
            if pat.search(joined) and vt not in used_types:
                v["view_type"] = vt
                used_types.add(vt)
                break

    # Layout fallback if views unlabeled
    unlabeled = [v for v in views if v["view_type"] == "unknown"]
    if len(views) == 1 and unlabeled:
        unlabeled[0]["view_type"] = "top" if any(re.search(r"top|plan", str(t.get("text", "")), re.I) for t in parsed.get("texts", [])) else "front"
    elif unlabeled:
        unlabeled.sort(key=lambda v: (round(v["cy"] / 30.0), v["cx"]))
        for name in ("front", "side", "top", "section"):
            if name not in used_types and unlabeled:
                # Pick rightmost for side, highest for top
                if name == "side":
                    cand = max(unlabeled, key=lambda v: v["cx"])
                elif name == "top":
                    cand = max(unlabeled, key=lambda v: v["cy"])
                else:
                    cand = unlabeled[0]
                cand["view_type"] = name
                used_types.add(name)
                unlabeled.remove(cand)

    return views


def _extract_stepped_profile_from_view(view: Dict[str, Any]) -> Optional[List[Dict[str, float]]]:
    """Recover true stepped revolved (x0, x1, r_in, r_out) segments from a Side or Section DXF view."""
    x0, y0, x1, y1 = view["bbox"]
    cy_mid = 0.5 * (y0 + y1)
    # Collect visible horizontal/outer closed rectangles or polygons forming stacked cylindrical steps
    vis_rects = []
    for pl in view["polylines"]:
        if pl.get("line_type") in ("hidden", "center", "dimension"):
            continue
        pts = pl.get("points", [])
        if _is_axis_aligned_rect(pts):
            rx0, ry0, rx1, ry1 = _poly_bbox(pts)
            rcy = 0.5 * (ry0 + ry1)
            if abs(rcy - cy_mid) <= max(4.0, (y1 - y0) * 0.12):
                vis_rects.append((rx0, rx1, (ry1 - ry0) / 2.0))

    # Case A: Symmetric rectangles placed end-to-end along X (classic stepped shaft / flanged collar side view!)
    if len(vis_rects) >= 1:
        vis_rects.sort(key=lambda r: (r[0], -r[2]))
        # Check for inner cavity via hidden horizontal lines symmetric around cy_mid
        hid_ys = []
        for ln in view["lines"]:
            if ln.get("line_type") == "hidden" and abs(ln["y1"] - ln["y2"]) < 0.4 and abs(ln["x2"] - ln["x1"]) > 3.0:
                hid_ys.append((min(ln["x1"], ln["x2"]), max(ln["x1"], ln["x2"]), abs(ln["y1"] - cy_mid)))
        # Merge overlapping X bands keeping widest OD AND preserving hidden internal bore step vertices!
        hid_xs = [hx for hx0, hx1, _ in hid_ys for hx in (hx0, hx1)]
        xs = sorted({round(r[0], 2) for r in vis_rects} | {round(r[1], 2) for r in vis_rects} | {round(hx, 2) for hx in hid_xs})
        segs = []
        for a, b in zip(xs, xs[1:]):
            if b - a < 0.5:
                continue
            mid = 0.5 * (a + b)
            covering = [r[2] for r in vis_rects if r[0] <= mid <= r[1]]
            if not covering:
                continue
            ro = max(covering)
            ri_cands = [hr for hx0, hx1, hr in hid_ys if hx0 <= mid <= hx1 and hr < ro - 1.0]
            ri = min(ri_cands) if ri_cands else 0.0
            segs.append({"x0": round(a - x0, 2), "x1": round(b - x0, 2), "r_in": round(ri, 2), "r_out": round(ro, 2)})
        if segs:
            return segs

    # Case B: Single closed symmetric polygon (e.g., revolved cross-section drawn as upper+lower halves or stepped contour!)
    for pl in view["polylines"]:
        if pl.get("line_type") in ("hidden", "center", "dimension"):
            continue
        pts = pl.get("points", [])
        if pl.get("closed") and len(pts) >= 6:
            px0, py0, px1, py1 = _poly_bbox(pts)
            pcy = 0.5 * (py0 + py1)
            # Build axial spans by slicing at distinct X vertices
            if abs(pcy - cy_mid) <= max(4.0, (y1 - y0) * 0.25):
                # Check if section is drawn as a half-profile above centerline (all y >= cy_mid - 1)
                uniq_x = sorted({round(p[0], 2) for p in pts})
                if len(uniq_x) >= 3:
                    segs = []
                    for a, b in zip(uniq_x, uniq_x[1:]):
                        if b - a < 0.5:
                            continue
                        xm = 0.5 * (a + b)
                        # Intersect vertical line x=xm with polygon edges
                        ys_hit = []
                        for i in range(len(pts)):
                            p1, p2 = pts[i], pts[(i + 1) % len(pts)]
                            if (p1[0] <= xm < p2[0]) or (p2[0] <= xm < p1[0]):
                                t = (xm - p1[0]) / (p2[0] - p1[0])
                                ys_hit.append(p1[1] + t * (p2[1] - p1[1]))
                        if len(ys_hit) >= 2:
                            rs = sorted(abs(y - cy_mid) for y in ys_hit)
                            ro = rs[-1]
                            ri = rs[0] if len(ys_hit) >= 4 else 0.0
                            if ri >= ro - 1.0:
                                ri = 0.0
                            if ro >= 1.5:
                                segs.append({"x0": round(a - px0, 2), "x1": round(b - px0, 2), "r_in": round(ri, 2), "r_out": round(ro, 2)})
                    if segs:
                        return segs
    return None


def _detect_obround_slots(view: Dict[str, Any], cx_ref: float, cy_ref: float) -> List[Dict[str, Any]]:
    """Detect closed obround slots (rounded rectangle polylines or paired parallel arcs/lines)."""
    slots: List[Dict[str, Any]] = []
    # Check closed polylines with > 4 vertices inside outer envelope (aspect >= 1.4, rounded end bulge)
    outer_area = max((_poly_area(pl["points"]) for pl in view["polylines"] if pl.get("closed")), default=0.0)
    for idx, pl in enumerate(view["polylines"]):
        pts = pl.get("points", [])
        if not pl.get("closed") or len(pts) < 8:
            continue
        area = _poly_area(pts)
        if area <= 4.0 or (outer_area > 0 and area >= outer_area * 0.90):
            continue
        sx0, sy0, sx1, sy1 = _poly_bbox(pts)
        sw, sh = sx1 - sx0, sy1 - sy0
        long_d, short_d = max(sw, sh), min(sw, sh)
        if short_d >= 2.0 and long_d >= short_d * 1.35:
            rect_area = sw * sh
            obround_area = (long_d - short_d) * short_d + math.pi * (short_d / 2.0) ** 2
            if abs(area - obround_area) / max(obround_area, 1.0) < 0.22 and abs(area - rect_area) / max(rect_area, 1.0) > 0.04:
                slots.append({
                    "id": f"slot_{idx + 1}",
                    "x": round(0.5 * (sx0 + sx1) - cx_ref, 3),
                    "y": round(0.5 * (sy0 + sy1) - cy_ref, 3),
                    "length": round(long_d, 3),
                    "width": round(short_d, 3),
                    "horizontal": sw >= sh,
                })
    return slots


def _build_dxf_view_bounds_map(
    parsed: Dict[str, Any],
    front_v: Optional[Dict[str, Any]],
    top_v: Optional[Dict[str, Any]],
    side_v: Optional[Dict[str, Any]],
    pad_px: int = 12,
) -> Dict[str, Dict[str, int]]:
    """Map DXF world-space view cluster bboxes into exact preview PNG pixel coordinates."""
    tx = parsed.get("dxf_render_transform") or {}
    scale = float(tx.get("scale") or 0.0)
    if scale <= 0.0:
        return {}
    min_x = float(tx["min_x"])
    min_y = float(tx["min_y"])
    ox = float(tx["ox"])
    oy = float(tx["oy"])
    img_w = int(tx["width"])
    img_h = int(tx["height"])

    def _to_px_rect(view: Dict[str, Any]) -> Dict[str, int]:
        bx0, by0, bx1, by1 = view["bbox"]
        px0 = ox + (bx0 - min_x) * scale
        px1 = ox + (bx1 - min_x) * scale
        py_top = img_h - (oy + (by1 - min_y) * scale)
        py_bot = img_h - (oy + (by0 - min_y) * scale)
        x0 = max(0, int(math.floor(min(px0, px1))) - pad_px)
        y0 = max(0, int(math.floor(min(py_top, py_bot))) - pad_px)
        x1 = min(img_w, int(math.ceil(max(px0, px1))) + pad_px)
        y1 = min(img_h, int(math.ceil(max(py_top, py_bot))) + pad_px)
        return {"x": x0, "y": y0, "w": max(1, x1 - x0), "h": max(1, y1 - y0)}

    vb: Dict[str, Dict[str, int]] = {}
    if front_v is not None:
        vb["front"] = _to_px_rect(front_v)
    if top_v is not None:
        vb["top"] = _to_px_rect(top_v)
    if side_v is not None:
        vb["side"] = _to_px_rect(side_v)
    return vb


def _reconstruct_from_vector_dxf(
    parsed: Dict[str, Any],
    extracted_dims: List[Dict[str, Any]],
    unit: str,
    projection: str,
) -> Dict[str, Any]:
    """100% blind geometric reconstruction from multi-view vector DXF entities (NO hardcoded parts!)."""
    views = _cluster_dxf_views(parsed)
    all_text = " ".join(str(t.get("text", "")) for t in parsed.get("texts", []))
    views_present = [v["view_type"] for v in views]
    by_type = {v["view_type"]: v for v in views}

    # Parse explicit scalar role values from texts strictly for dimension association
    def _find_explicit_val(patterns: List[str]) -> Optional[float]:
        for t in parsed.get("texts", []):
            raw = str(t.get("text", ""))
            for pat in patterns:
                m = re.search(pat, raw, re.IGNORECASE)
                if m:
                    return _to_mm(float(m.group(1)), unit)
        return None

    exp_thk = _find_explicit_val([r"(\d+(?:\.\d+)?)\s*(?:mm|in)?\s*(?:thickness|thk|plate\s*thick)"])
    exp_pocket_dp = _find_explicit_val([r"pocket[^\d]{0,12}(\d+(?:\.\d+)?)", r"(\d+(?:\.\d+)?)\s*(?:mm)?\s*(?:pocket\s*depth|dp\b|deep)"])
    exp_wall = _find_explicit_val([r"wall[^\d]{0,10}(\d+(?:\.\d+)?)", r"(\d+(?:\.\d+)?)\s*(?:mm)?\s*wall"])
    exp_fillet = _find_explicit_val([r"\bR\s*(\d+(?:\.\d+)?)\b"])
    exp_chamfer = _find_explicit_val([r"\bC\s*(\d+(?:\.\d+)?)\b", r"chamfer\s*(\d+(?:\.\d+)?)"])
    exp_blind_dp = _find_explicit_val([r"blind[^\d]{0,10}(\d+(?:\.\d+)?)", r"hole\s*depth[^\d]{0,8}(\d+(?:\.\d+)?)"])

    # Identify primary profile view and orthogonal companion views
    front_v = by_type.get("front")
    top_v = by_type.get("top")
    side_v = by_type.get("side")
    sec_v = by_type.get("section")
    main_v = front_v or top_v or (views[0] if views else None)

    missing_info: List[str] = []
    ambiguities: List[str] = []
    features_meta: List[Dict[str, Any]] = []

    if main_v is None:
        return {
            "spec": ParametricModelSpec(part_type="block", part_name="Empty DXF", length=10, width=10, height=10),
            "feature_dim_graph": build_feature_dim_graph([], extracted_dims, unit, views_present),
            "missing_info": ["Drawing contains no parseable geometry."],
            "views_present": views_present,
            "view_bounds_map": {},
        }

    # Check Case 1: Revolved stepped part (shaft / flange / stepped collar / hollow bearing housing)
    # Triggered when a view contains concentric circles AND a companion view (side/section) has a stepped profile!
    circ_view = None
    for cand in (front_v, top_v, main_v):
        if cand and len(cand["circles"]) >= 1:
            # Find biggest circle cluster at same center
            cx0, cy0 = cand["cx"], cand["cy"]
            con = [c for c in cand["circles"] if math.hypot(c["cx"] - cx0, c["cy"] - cy0) <= max(5.0, cand["width"] * 0.12)]
            if len(con) >= 1 and max(c["diameter"] for c in con) >= max(cand["width"], cand["height"]) * 0.60:
                circ_view = cand
                break

    profile_view = sec_v or side_v
    stepped_segs = _extract_stepped_profile_from_view(profile_view) if profile_view else None

    if circ_view is not None and stepped_segs:
        # Also detect internal bore from concentric inner circle if profile_view had solid rects without hidden lines
        cx0, cy0 = circ_view["cx"], circ_view["cy"]
        con_circles = sorted(
            [c for c in circ_view["circles"] if math.hypot(c["cx"] - cx0, c["cy"] - cy0) <= max(4.0, circ_view["width"] * 0.12)],
            key=lambda c: c["diameter"],
            reverse=True,
        )
        max_od = max(s["r_out"] * 2.0 for s in stepped_segs)
        total_len = stepped_segs[-1]["x1"] - stepped_segs[0]["x0"]

        # Bolt-circle holes orbiting circ_view center
        outer_r = con_circles[0]["radius"] if con_circles else max_od / 2.0
        non_con = [c for c in circ_view["circles"] if math.hypot(c["cx"] - cx0, c["cy"] - cy0) > max(6.0, outer_r * 0.28)]
        bolt_patterns = []
        if len(non_con) >= 3:
            mean_r = float(np.mean([math.hypot(c["cx"] - cx0, c["cy"] - cy0) for c in non_con]))
            mean_d = float(np.mean([c["diameter"] for c in non_con]))
            bolt_patterns.append({
                "count": len(non_con),
                "pcd_mm": round(2.0 * mean_r, 3),
                "hole_diameter_mm": round(mean_d, 3),
                "verified": True,
            })

        # Ensure inner bore visible in concentric circle view is carved ONLY if truly an internal cavity
        # (NOT an outer step diameter already represented in stepped_segs!)
        outer_step_diams = {round(s["r_out"] * 2.0, 1) for s in stepped_segs}
        inner_bore_d = 0.0
        if len(con_circles) >= 2:
            vis_inner = [
                c for c in con_circles[1:]
                if c.get("line_type") != "center"
                and c["diameter"] < max_od - 2.0
                and not any(abs(c["diameter"] - od_s) <= 0.8 for od_s in outer_step_diams)
            ]
            if vis_inner:
                inner_bore_d = min(c["diameter"] for c in vis_inner)

        # Confirm cavity strictly via section view, hidden axial lines, or explicit bore annotation!
        has_seg_bore = any(s["r_in"] > 0.5 for s in stepped_segs)
        has_hidden_bore = bool(profile_view and any(l.get("line_type") == "hidden" for l in profile_view["lines"]))
        has_bore_text = bool(re.search(r"\b(bore|id|i\.d\.|thru|through)\b", all_text, re.IGNORECASE))
        if not has_seg_bore and inner_bore_d >= 2.0 and (has_hidden_bore or has_bore_text):
            for s in stepped_segs:
                if inner_bore_d / 2.0 < s["r_out"] - 1.0:
                    s["r_in"] = round(inner_bore_d / 2.0, 3)

        # Optional mounting base / feet when circ_view contains an outer rectangular base wider or lower than circle OD
        base_cfg = None
        for pl in circ_view["polylines"]:
            if pl.get("closed") and _is_axis_aligned_rect(pl["points"]):
                bx0, by0, bx1, by1 = _poly_bbox(pl["points"])
                bw, bh = bx1 - bx0, by1 - by0
                if bw >= max_od * 0.92 and by0 < cy0 - outer_r * 0.65 and bh < max_od * 0.45:
                    base_cfg = {
                        "enabled": True,
                        "width_x": round(bw, 3),
                        "depth_y": round(total_len, 3),
                        "thickness_z": round(bh, 3),
                        "center_to_bottom_z": round(cy0 - by0, 3),
                        "barrel_overlap": 4.0,
                        "bolt_count": 0,
                    }
                    break

        fg: Dict[str, Any] = {
            "source": "blind_dxf_multiview_revolve",
            "revolve_segments": stepped_segs,
            "revolve_axis": "Y",
            "bolt_patterns": bolt_patterns,
        }
        if base_cfg:
            fg["base_plate"] = base_cfg

        # Populate structured feature-to-dimension nodes
        features_meta.append({
            "id": "revolved_body",
            "feature_type": "revolved_body",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 1.0, 0.0],
            "source_view": profile_view["view_type"] if profile_view else "side",
            "explicit_or_inferred": "explicit",
            "params": {"outer_diameter_mm": round(max_od, 3), "length_mm": round(total_len, 3)},
        })
        for si, s in enumerate(stepped_segs):
            features_meta.append({
                "id": f"step_{si + 1}",
                "feature_type": "stepped_segment",
                "position_mm": [0.0, round(0.5 * (s["x0"] + s["x1"]) - total_len / 2.0, 3), 0.0],
                "orientation": [0.0, 1.0, 0.0],
                "source_view": profile_view["view_type"] if profile_view else "side",
                "explicit_or_inferred": "explicit",
                "params": {"outer_diameter_mm": round(s["r_out"] * 2.0, 3), "inner_diameter_mm": round(s["r_in"] * 2.0, 3)},
            })
        if inner_bore_d >= 2.0 or any(s["r_in"] > 0.5 for s in stepped_segs):
            bd_mm = inner_bore_d if inner_bore_d >= 2.0 else min(s["r_in"] * 2.0 for s in stepped_segs if s["r_in"] > 0.5)
            features_meta.append({
                "id": "central_bore",
                "feature_type": "central_bore",
                "position_mm": [0.0, 0.0, 0.0],
                "orientation": [0.0, 1.0, 0.0],
                "relationships": ["coaxial_with:revolved_body"],
                "source_view": circ_view["view_type"],
                "explicit_or_inferred": "explicit",
                "params": {"diameter_mm": round(bd_mm, 3)},
            })
        for bi, bp in enumerate(bolt_patterns):
            features_meta.append({
                "id": f"bolt_circle_{bi + 1}",
                "feature_type": "bolt_circle",
                "position_mm": [0.0, 0.0, 0.0],
                "orientation": [0.0, 1.0, 0.0],
                "source_view": circ_view["view_type"],
                "explicit_or_inferred": "explicit",
                "params": bp,
            })

        fdg = build_feature_dim_graph(features_meta, extracted_dims, unit, views_present, ambiguities)
        fg["feature_dim_graph"] = fdg

        env_w = base_cfg["width_x"] if base_cfg else max_od
        env_h = (base_cfg["center_to_bottom_z"] + max_od / 2.0) if base_cfg else max_od
        spec = ParametricModelSpec(
            part_type="multiview_feature_graph",
            part_name=f"Blind Revolved ({len(stepped_segs)} steps)",
            units=unit,
            projection=projection,
            length=round(env_w, 3),
            width=round(total_len, 3),
            height=round(env_h, 3),
            outer_diameter=round(max_od, 3),
            inner_diameter=round(inner_bore_d, 3),
            feature_graph=fg,
            hole_pattern_type="none",
            hole_pattern_count=0,
        )
        return _attach_dxf_drawing_ir({
            "spec": spec,
            "feature_dim_graph": fdg,
            "missing_info": missing_info,
            "views_present": views_present,
            "view_bounds_map": {},
        }, extracted_dims, unit, projection)

    # Check Case 2: Non-rectangular closed profile in Front/Side view (L-Bracket or Stepped Block!)
    for prof_v in (front_v, side_v):
        if not prof_v:
            continue
        non_rect_polys = [
            pl for pl in prof_v["polylines"]
            if pl.get("closed") and pl.get("line_type") not in ("hidden", "center")
            and len(pl.get("points", [])) >= 6
            and not _is_axis_aligned_rect(pl["points"])
            and _poly_area(pl["points"]) >= prof_v["width"] * prof_v["height"] * 0.25
        ]
        if non_rect_polys and (top_v or side_v or exp_thk):
            best_pl = max(non_rect_polys, key=lambda p: _poly_area(p["points"]))
            px0, py0, px1, py1 = _poly_bbox(best_pl["points"])
            pw, ph = px1 - px0, py1 - py0
            # Extrusion depth comes from companion orthographic view OR explicit thickness/width annotation
            depth = None
            if prof_v is front_v and top_v:
                depth = float(top_v["height"])
            elif prof_v is front_v and side_v:
                depth = float(side_v["width"])
            elif prof_v is side_v and top_v:
                depth = float(top_v["width"])
            elif exp_thk:
                depth = exp_thk
            if depth and depth >= 1.0:
                norm_pts = [[round(px - 0.5 * (px0 + px1), 3), round(py - 0.5 * (py0 + py1), 3)] for px, py in best_pl["points"]]
                features_meta.append({
                    "id": "outer_envelope",
                    "feature_type": "outer_envelope",
                    "position_mm": [0.0, 0.0, 0.0],
                    "orientation": [0.0, 0.0, 1.0],
                    "source_view": prof_v["view_type"],
                    "explicit_or_inferred": "explicit",
                    "params": {"length_mm": round(pw, 3), "width_mm": round(depth, 3), "height_mm": round(ph, 3)},
                })
                fdg = build_feature_dim_graph(features_meta, extracted_dims, unit, views_present, ambiguities)
                # Also capture any circular through-holes visible inside the profile polygon (e.g. side mounting hole)
                prof_holes_norm = []
                for hc in prof_v["circles"]:
                    if hc.get("line_type") == "center":
                        continue
                    hr = float(hc["radius"])
                    hcx = float(hc["cx"]) - 0.5 * (px0 + px1)
                    hcy = float(hc["cy"]) - 0.5 * (py0 + py1)
                    pts_c = [[round(hcx + hr * math.cos(2 * math.pi * k / 24), 3), round(hcy + hr * math.sin(2 * math.pi * k / 24), 3)] for k in range(24)]
                    prof_holes_norm.append(pts_c)
                # Note: cad_engine.py custom_profile extrudes spec.height along Y and maps profile width to spec.length!
                spec = ParametricModelSpec(
                    part_type="custom_profile",
                    part_name="Blind Profile Extrude",
                    units=unit,
                    projection=projection,
                    length=round(pw, 3),
                    width=round(ph, 3),
                    height=round(depth, 3),
                    profile_polygon=norm_pts,
                    profile_holes=prof_holes_norm,
                    hole_pattern_type="none",
                    hole_pattern_count=0,
                    feature_graph={"feature_dim_graph": fdg},
                )
                return _attach_dxf_drawing_ir({
                    "spec": spec,
                    "feature_dim_graph": fdg,
                    "missing_info": missing_info,
                    "views_present": views_present,
                    "view_bounds_map": {},
                }, extracted_dims, unit, projection)

    # Case 3: Prismatic Multi-Feature Part (Mounting Plate / Cavity Housing / Holes / Blind Holes / Slots / Pockets)
    plan_v = top_v or front_v or main_v
    ox0, oy0, ox1, oy1 = plan_v["bbox"]
    # Prefer outer closed polyline bbox over loose construction lines
    outer_rects = [
        pl for pl in plan_v["polylines"]
        if pl.get("closed") and pl.get("line_type") not in ("hidden", "center") and _is_axis_aligned_rect(pl["points"])
    ]
    if outer_rects:
        outer_pl = max(outer_rects, key=lambda p: _poly_area(p["points"]))
        ox0, oy0, ox1, oy1 = _poly_bbox(outer_pl["points"])
        outer_area = _poly_area(outer_pl["points"])
    else:
        outer_area = (ox1 - ox0) * (oy1 - oy0)

    length_mm = round(ox1 - ox0, 3)
    width_mm = round(oy1 - oy0, 3)
    cx_ref, cy_ref = 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)

    # Thickness / height strictly from Side/Front companion view OR explicit thickness annotation!
    height_mm = None
    height_explicit = True
    if plan_v is top_v and front_v:
        height_mm = float(front_v["height"])
    elif plan_v is top_v and side_v:
        height_mm = float(side_v["height"]) if abs(side_v["width"] - width_mm) < abs(side_v["height"] - width_mm) else float(side_v["width"])
    elif plan_v is front_v and side_v:
        height_mm = float(side_v["width"])
    elif exp_thk is not None:
        height_mm = float(exp_thk)
    else:
        # Check standalone THICKNESS / HEIGHT text in extracted_dims
        for d in extracted_dims:
            if d.get("kind") in ("height", "thickness", "wall_thickness") and float(d.get("value", 0)) > 0.5:
                height_mm = _to_mm(float(d["value"]), d.get("unit", unit))
                break
    if height_mm is None or height_mm <= 0.5:
        height_mm = 10.0  # placeholder strictly flagged as missing!
        height_explicit = False
        missing_info.append("Part thickness / height is missing (no side view or explicit thickness callout).")

    # Detect explicit through-holes & blind holes inside plan_v
    holes_out = []
    for idx, c in enumerate(plan_v["circles"]):
        if c.get("line_type") == "center":
            continue
        hd = round(float(c["diameter"]), 3)
        if hd < 0.5 or hd >= max(length_mm, width_mm) * 0.92:
            continue
        hx = round(float(c["cx"]) - cx_ref, 3)
        hy = round(float(c["cy"]) - cy_ref, 3)
        is_blind = bool(c.get("line_type") == "hidden" or (exp_blind_dp is not None and exp_blind_dp < height_mm - 0.5))
        depth_v = round(exp_blind_dp, 3) if (is_blind and exp_blind_dp) else None
        hid = f"hole_{idx + 1}"
        holes_out.append({
            "id": hid,
            "label": f"Hole {idx + 1} Ø{hd:g}",
            "x": hx,
            "y": hy,
            "diameter": hd,
            "depth": depth_v,
            "count": 1,
        })
        features_meta.append({
            "id": hid,
            "feature_type": "blind_hole" if is_blind else "through_hole",
            "position_mm": [hx, hy, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "view_xy": [c["cx"], c["cy"]],
            "source_view": plan_v["view_type"],
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": hd, "depth_mm": depth_v},
        })

    # Detect obround slots
    slots_raw = _detect_obround_slots(plan_v, cx_ref, cy_ref)
    slots_out = []
    for sl in slots_raw:
        slots_out.append({
            "id": sl["id"],
            "label": f"Slot {sl['length']:g}×{sl['width']:g}",
            "x": sl["x"],
            "y": sl["y"],
            "length": sl["length"],
            "width": sl["width"],
            "depth": None,
        })
        features_meta.append({
            "id": sl["id"],
            "feature_type": "slot",
            "position_mm": [sl["x"], sl["y"], 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": plan_v["view_type"],
            "explicit_or_inferred": "explicit",
            "params": {"length_mm": sl["length"], "width_mm": sl["width"]},
        })

    # Detect inner rectangular pockets / shell cavities (nested rectangles smaller than outer contour)
    pockets_ops = []
    for pidx, pl in enumerate(plan_v["polylines"]):
        if not pl.get("closed") or not _is_axis_aligned_rect(pl["points"]):
            continue
        pa = _poly_area(pl["points"])
        if pa <= 25.0 or pa >= outer_area * 0.90:
            continue
        px0, py0, px1, py1 = _poly_bbox(pl["points"])
        pw, ph = px1 - px0, py1 - py0
        pcx, pcy = 0.5 * (px0 + px1) - cx_ref, 0.5 * (py0 + py1) - cy_ref
        p_depth = exp_pocket_dp if (exp_pocket_dp and exp_pocket_dp < height_mm) else max(2.0, height_mm - (exp_wall or min(4.0, height_mm * 0.25)))
        if not exp_pocket_dp and not exp_wall:
            missing_info.append(f"Pocket '{pidx + 1}' depth is unannotated (assumed {p_depth:.1f} mm).")
        pid = f"pocket_{pidx + 1}"
        pockets_ops.append({
            "id": pid,
            "name": f"Pocket {pw:.0f}×{ph:.0f}×{p_depth:.1f} mm",
            "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": 0.0, "auto_face_side": "+Z", "origin": [0, 0, 0], "normal": [0, 0, 1], "x_dir": [1, 0, 0]},
            "entities": [{"id": f"pr_{pidx}", "kind": "rect", "cx": round(pcx, 3), "cy": round(pcy, 3), "w": round(pw, 3), "h": round(ph, 3)}],
            "constraints": [],
            "params": {"depth": round(p_depth, 3), "direction": "-", "both": False},
        })
        features_meta.append({
            "id": pid,
            "feature_type": "pocket",
            "position_mm": [round(pcx, 3), round(pcy, 3), round(height_mm / 2.0 - p_depth / 2.0, 3)],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": plan_v["view_type"],
            "explicit_or_inferred": "explicit" if exp_pocket_dp else "inferred",
            "params": {"width_mm": round(pw, 3), "height_mm": round(ph, 3), "depth_mm": round(p_depth, 3)},
        })

    # Envelope feature node
    features_meta.insert(0, {
        "id": "outer_envelope",
        "feature_type": "outer_envelope",
        "position_mm": [0.0, 0.0, 0.0],
        "orientation": [0.0, 0.0, 1.0],
        "source_view": plan_v["view_type"],
        "explicit_or_inferred": "explicit" if height_explicit else "ambiguous",
        "params": {"length_mm": length_mm, "width_mm": width_mm, "height_mm": round(height_mm, 3)},
    })
    if exp_fillet and exp_fillet > 0.2 and exp_fillet < min(length_mm, width_mm) * 0.25:
        features_meta.append({"id": "fillet_edges", "feature_type": "fillet", "params": {"radius_mm": exp_fillet}})
    if exp_chamfer and exp_chamfer > 0.2 and exp_chamfer < min(height_mm, width_mm) * 0.35:
        features_meta.append({"id": "chamfer_edges", "feature_type": "chamfer", "params": {"size_mm": exp_chamfer}})

    fdg = build_feature_dim_graph(features_meta, extracted_dims, unit, views_present, ambiguities)

    # Guard fillet/chamfer sizes so they never crash OpenCASCADE on thin plates
    safe_fillet = exp_fillet if (exp_fillet and 0.2 <= exp_fillet <= min(length_mm, width_mm) * 0.20) else 0.0
    safe_chamfer = exp_chamfer if (exp_chamfer and 0.2 <= exp_chamfer <= min(height_mm, width_mm) * 0.20 and safe_fillet == 0.0) else 0.0

    spec = ParametricModelSpec(
        part_type="plate_with_holes",
        part_name=f"Blind Reconstructed ({length_mm:g}×{width_mm:g}×{height_mm:g} mm)",
        units=unit,
        projection=projection,
        length=length_mm,
        width=width_mm,
        height=round(height_mm, 3),
        fillet_radius=safe_fillet,
        chamfer_size=safe_chamfer,
        hole_pattern_type="none",
        hole_pattern_count=0,
        holes=holes_out,
        slots=slots_out,
        operations=pockets_ops,
        feature_graph={"feature_dim_graph": fdg},
    )
    built_res = {
        "spec": spec,
        "feature_dim_graph": fdg,
        "missing_info": missing_info,
        "views_present": views_present,
        "view_bounds_map": _build_dxf_view_bounds_map(parsed, front_v, top_v, side_v),
    }
    return _attach_dxf_drawing_ir(built_res, extracted_dims, unit, projection)


def _attach_dxf_drawing_ir(
    built: Dict[str, Any],
    dims: List[Dict[str, Any]],
    unit: str,
    projection: str,
) -> Dict[str, Any]:
    """Attach canonical DrawingIR directly onto every _reconstruct_from_vector_dxf() return value."""
    from app.services.drawing_ir import build_drawing_ir, decide_reconstruction_strategy, evaluate_revolve_evidence

    spec = built["spec"]
    fdg = built["feature_dim_graph"]
    views_present = built["views_present"]
    missing_info = built["missing_info"]
    is_rev = bool(spec.part_type == "multiview_feature_graph" and (spec.feature_graph or {}).get("revolve_segments"))
    ev = evaluate_revolve_evidence(
        has_circular_view=is_rev,
        has_companion_view=(len(views_present) >= 2),
        has_true_periodic_hatch=bool("section" in views_present and is_rev),
        symmetry_score=1.0 if is_rev else 0.5,
    )
    strat = decide_reconstruction_strategy(
        evidence=ev,
        has_non_rect_profile=(spec.part_type == "custom_profile"),
        has_depth_constraint=not any("thickness" in m.lower() for m in missing_info),
        has_prismatic_envelope=not is_rev,
        missing_info=missing_info,
    )
    built["drawing_ir"] = build_drawing_ir(
        source_type="vector_dxf",
        projection=projection,
        units=unit,
        views=[{"view_type": vt, "detection_source": "vector_dxf_cluster"} for vt in views_present],
        dimensions=dims,
        features=fdg.get("features", []),
        evidence=ev,
        strategy_info=strat,
        consistency={"inconsistencies": [], "ambiguities": fdg.get("ambiguities", [])},
        missing_info=missing_info,
        ambiguities=fdg.get("ambiguities", []),
        scale_mm_per_px=1.0,
        scale_verified=not bool(missing_info),
    )
    return built


def analyze_drawing_blind(
    drawing_path: Path,
    file_extension: str,
    conversion_id: str,
    units: str = "mm",
    projection: str = "third_angle",
    page_index: int = 0,
    rotate_deg: int = 0,
    fast_ocr: bool = False,
    symbol_values: Optional[Dict[str, float]] = None,
    selected_variant: Optional[str] = None,
) -> Dict[str, Any]:
    """CANONICAL SINGLE ANALYSIS PIPELINE shared byte-for-byte by production & benchmarks.

    ZERO ground-truth parameters, ZERO magic-number templates (`strict_blind=True`),
    and explicit `fallback_flags` whenever any parser/OCR/propagation step fails.
    """
    from app.config import PREVIEW_DIR
    from app.services.dimension_propagation import (
        apply_propagated_dimensions_to_spec,
        build_dimension_overlay_payload,
        propagate_dimensions_and_check_consistency,
    )
    from app.services.drawing_ir import build_drawing_ir, decide_reconstruction_strategy, evaluate_revolve_evidence
    from app.services.file_processor import prepare_drawing
    from app.services.multiview_engine import analyze_multiview
    from app.services.ocr_engine import (
        detect_unrecognised_annotations,
        extract_dimensions_from_texts,
        run_ocr_on_image,
    )
    from app.services.vision_engine import analyze_raster_drawing

    ext = file_extension.lower()
    prep = prepare_drawing(drawing_path, ext, conversion_id, page_index=page_index, rotate_deg=rotate_deg)
    source_type = prep.get("source_type", "raster")
    preview_path = PREVIEW_DIR / prep["preview_filename"]
    fallback_flags: List[str] = []
    warnings_out: List[str] = []
    inconsistencies_out: List[str] = []
    fdg: Optional[Dict[str, Any]] = None
    drawing_ir: Optional[Dict[str, Any]] = None
    vb_map: Dict[str, Any] = {}
    views_present: List[str] = []
    missing_info: List[str] = []
    detected_views: List[Dict[str, Any]] = []
    suggested_params: Dict[str, Any] = {}
    projection_label = "Third-Angle Projection (ISO/ASME)" if projection == "third_angle" else "First-Angle Projection (ISO)"
    conf_score = 0.35

    if source_type in ("vector_dxf", "vector_svg"):
        geometry = prep
        texts = prep.get("texts", [])
        dims = extract_dimensions_from_texts(texts, default_unit=units, source="explicit_vector")
        for d in prep.get("dxf_dimensions", []):
            if d.get("measurement") is not None:
                dims.append({
                    "id": f"dx_{len(dims) + 1}",
                    "label": d.get("text") or "DXF Dimension",
                    "kind": "unknown",
                    "value": float(d["measurement"]),
                    "unit": prep.get("detected_unit", units),
                    "raw_text": d.get("text") or str(d["measurement"]),
                    "source": "explicit_vector",
                    "confidence": 0.98,
                    "tolerance": None,
                    "verified": False,
                    "notes": "Extracted from native DXF DIMENSION entity.",
                })
        det_unit = prep.get("detected_unit", units)
        if source_type == "vector_dxf":
            built = _reconstruct_from_vector_dxf(prep, dims, det_unit, projection)
            spec = built["spec"]
            suggested_params = spec.model_dump()
            fdg = built["feature_dim_graph"]
            missing_info = list(built["missing_info"])
            views_present = list(built["views_present"])
            vb_map = dict(built.get("view_bounds_map") or {})
            drawing_ir = built.get("drawing_ir")
            detected_views = [
                {"view_type": vt, "detection_source": "vector_dxf_cluster", "confidence": 0.92}
                for vt in views_present
            ]
            conf_score = 0.85 if not missing_info else 0.50
            if drawing_ir is None:
                is_rev = bool(spec.part_type == "multiview_feature_graph" and (spec.feature_graph or {}).get("revolve_segments"))
                ev = evaluate_revolve_evidence(
                    has_circular_view=is_rev,
                    has_companion_view=(len(views_present) >= 2),
                    has_true_periodic_hatch=bool("section" in views_present and is_rev),
                    symmetry_score=1.0 if is_rev else 0.5,
                )
                strat = decide_reconstruction_strategy(
                    evidence=ev,
                    has_non_rect_profile=(spec.part_type == "custom_profile"),
                    has_depth_constraint=not any("thickness" in m.lower() for m in missing_info),
                    has_prismatic_envelope=not is_rev,
                    missing_info=missing_info,
                )
                drawing_ir = build_drawing_ir(
                    source_type=source_type,
                    projection=projection,
                    units=det_unit,
                    views=detected_views,
                    dimensions=dims,
                    features=fdg.get("features", []),
                    evidence=ev,
                    strategy_info=strat,
                    consistency={"inconsistencies": [], "ambiguities": fdg.get("ambiguities", [])},
                    missing_info=missing_info,
                    ambiguities=fdg.get("ambiguities", []),
                    scale_mm_per_px=1.0,
                    scale_verified=not bool(missing_info),
                )
        else:
            mv = analyze_multiview(
                geometry=geometry,
                extracted_dims=dims,
                projection=projection,
                default_unit=units,
                image_path=None,
                strict_blind=True,
            )
            suggested_params = dict(mv["suggested_parameters"])
            detected_views = list(mv.get("detected_views", []))
            views_present = [v["view_type"] for v in detected_views if v.get("view_type")]
            vb_map = {v["view_type"]: v["bounds"] for v in detected_views if v.get("view_type") and v.get("bounds")}
            missing_info = list(mv.get("missing_info", []))
            warnings_out = list(mv.get("warnings", []))
            inconsistencies_out = list(mv.get("inconsistencies", []))
            drawing_ir = mv.get("drawing_ir")
            conf_score = float(mv["confidence_score"])
            projection_label = mv["projection_label"]
    else:
        # Phase 4 Steps 1–4: CAD-exported vector PDFs with arrowheads / title blocks / assembly markers
        # bypass the raster OCR silhouette path and run geometric sheet segmentation + dim-line parsing!
        cad_pdf_res = None
        if source_type == "pdf" and prep.get("is_vector_pdf"):
            try:
                from app.services.vector_pdf_reconstructor import reconstruct_cad_vector_pdf
                cad_pdf_res = reconstruct_cad_vector_pdf(
                    pdf_path=drawing_path,
                    prep=prep,
                    page_index=page_index,
                    projection=projection,
                    symbol_values=symbol_values,
                    selected_variant=selected_variant,
                )
            except Exception as exc:
                logger.warning("CAD vector PDF path fallback on %s: %s", conversion_id, exc)
                cad_pdf_res = None

        if cad_pdf_res is not None:
            dims = list(cad_pdf_res["dims"])
            views_present = list(cad_pdf_res["views_present"])
            vb_map = dict(cad_pdf_res["view_bounds_map"])
            missing_info = list(cad_pdf_res["missing_info"])
            detected_views = [
                {
                    "view_type": vt,
                    "detection_source": "cad_pdf_segmenter",
                    "bounds": vb_map.get(vt) or (vb_map.get("front") if vt == "section" else None),
                    "confidence": 0.96,
                }
                for vt in views_present
            ]
            geometry = {
                "source_type": "pdf",
                "layers": ["cad_pdf_vector"],
                "bbox": None,
                "counts": {"views": len(views_present), "dims": len(dims)},
                "circles": [],
                "texts": [],
            }
            if cad_pdf_res["spec"] is not None:
                suggested_params = cad_pdf_res["spec"].model_dump()
                fdg = cad_pdf_res["fdg"]
                conf_score = 0.88 if not missing_info else 0.55
            else:
                # Assembly or complex sheet needing clarification — do NOT fabricate a silent solid!
                suggested_params = {
                    "part_type": "plate_with_holes",
                    "part_name": "Assembly / Unresolved CAD Sheet" if cad_pdf_res["is_assembly"] else "Unresolved CAD Drawing",
                    "units": "mm",
                    "projection": projection,
                    "length": 100.0,
                    "width": 60.0,
                    "height": 12.0,
                    "hole_pattern_type": "none",
                    "hole_pattern_count": 0,
                    "_assumed_defaults_used": ["length", "width", "height"],
                }
                conf_score = 0.25
            extra_pdf_meta = {
                "non_geometric_callouts": cad_pdf_res["non_geometric_callouts"],
                "unclassified_callouts": cad_pdf_res["unclassified_callouts"],
                "units_converted_from": cad_pdf_res["units_converted_from"],
                "is_assembly": cad_pdf_res["is_assembly"],
                "sheet_summary": cad_pdf_res["sheet_summary"],
                "scale_calibrated": cad_pdf_res["scale_calibrated"],
                "scale_residual_rel": cad_pdf_res["scale_residual_rel"],
                "parametric": cad_pdf_res.get("parametric"),
                "multipart": cad_pdf_res.get("multipart"),
                "selected_variant": selected_variant,
            }
        else:
            extra_pdf_meta = None
            if source_type == "pdf":
                try:
                    from app.services.multipart_sheet import detect_multipart_sheet as _dmp
                    from app.services.parametric_table import (
                        detect_parametric_sheet as _dps,
                        extract_text_elements as _ete,
                    )
                    _els = _ete(str(drawing_path), page_index=page_index)
                    _param = _dps(_els)
                    _mp2 = _dmp(_els)
                    extra_pdf_meta = {}
                    if _param:
                        extra_pdf_meta["parametric"] = _param
                        if not selected_variant:
                            missing_info.append(
                                "Parametric drawing: dimensions are symbols "
                                f"({', '.join(_param.get('symbols', []))}) keyed to a size table. "
                                "Select a variant row to bind dimensions: "
                                + ", ".join(v["id"] for v in _param.get("variants", [])[:12]) + "."
                            )
                    if _mp2 and (_mp2.get("confidence", 0) >= 0.8 or any(
                        pt.get("source") in ("numbered_label", "parts_list")
                        for pt in _mp2.get("parts", [])
                    )):
                        extra_pdf_meta["multipart"] = _mp2
                    if not extra_pdf_meta:
                        extra_pdf_meta = None
                except Exception as exc:
                    logger.warning("Fallback sheet-type detection failed: %s", exc)
            try:
                geometry = analyze_raster_drawing(preview_path)
                warnings_out.extend(geometry.get("parser_warnings", []))
            except Exception as exc:
                logger.warning("Vision parser fallback on %s: %s", conversion_id, exc)
                fallback_flags.append(f"VISION_PARSER_FAILED: {exc}")
                geometry = {
                    "image_width_px": prep.get("preview_width_px", 800),
                    "image_height_px": prep.get("preview_height_px", 600),
                    "lines": [], "circles": [], "arcs": [], "polylines": [],
                    "rectangles": [], "polygons": [], "view_regions": [],
                    "detected_views_hint": [], "bbox": None, "counts": {},
                }
                warnings_out.append(f"Vision parser failed ({exc}); manual dimension verification required.")
            geometry["source_type"] = source_type
            texts = list(prep.get("texts", []))
            try:
                ocr_texts = run_ocr_on_image(preview_path, fast_mode=fast_ocr)
            except Exception as exc:
                logger.warning("OCR fallback on %s: %s", conversion_id, exc)
                fallback_flags.append(f"OCR_FAILED: {exc}")
                ocr_texts = []
                warnings_out.append(f"OCR could not read text from this scan ({exc}); verify all dimensions manually.")
            all_texts = texts + ocr_texts
            geometry["texts"] = all_texts
            src = "explicit_vector" if texts else "explicit_ocr"
            dims = extract_dimensions_from_texts(all_texts, default_unit=units, source=src)
            mv = analyze_multiview(
                geometry=geometry,
                extracted_dims=dims,
                projection=projection,
                default_unit=units,
                image_path=preview_path,
                strict_blind=True,
            )
            suggested_params = dict(mv["suggested_parameters"])
            detected_views = list(mv.get("detected_views", []))
            views_present = [v["view_type"] for v in detected_views if v.get("view_type")]
            vb_map = {v["view_type"]: v["bounds"] for v in detected_views if v.get("view_type") and v.get("bounds")}
            missing_info = list(mv.get("missing_info", []))
            warnings_out.extend(mv.get("warnings", []))
            inconsistencies_out.extend(mv.get("inconsistencies", []))
            drawing_ir = mv.get("drawing_ir")
            conf_score = float(mv["confidence_score"])
            projection_label = mv["projection_label"]

            # Phase 9 Steps 4-5: multi-part detection + raster dimension lines.
            try:
                from app.services.multipart_sheet import detect_multipart_sheet
                _mp = detect_multipart_sheet(all_texts)
                if _mp and (_mp.get("confidence", 0) >= 0.8 or any(
                    pt.get("source") in ("numbered_label", "parts_list") for pt in _mp.get("parts", [])
                )):
                    extra_pdf_meta = {"multipart": _mp}
                    _labels = [pt["label"] for pt in _mp.get("parts", [])][:12]
                    missing_info.append(
                        "Multi-part detail sheet detected"
                        + (" (part isolation confidence low)" if _mp.get("low_confidence") else "")
                        + f". Select which part to reconstruct: {', '.join(_labels)}."
                    )
            except Exception as exc:
                logger.warning("Multipart detection failed: %s", exc)
            try:
                from app.services.raster_dim_parser import (
                    calibrate_scale, parse_raster_dimensions, raster_verdict_input,
                )
                _rd = parse_raster_dimensions(str(preview_path), all_texts)
                _cal = calibrate_scale(_rd.get("dimensions") or [])
                # Phase 11: raster view pairing / per-view scale / part
                # isolation wired into the verdict path. Multi-part sheets
                # block reconstruction until one part is isolated; single-
                # part sheets keep the existing dim-append behaviour.
                _verdict = raster_verdict_input(_rd)
                if extra_pdf_meta is None:
                    extra_pdf_meta = {}
                extra_pdf_meta["raster_dimensions"] = {
                    "dimensions": _rd.get("dimensions") or [],
                    "lines_detected": _rd.get("lines_detected"),
                    "arrowheads_detected": _rd.get("arrowheads_detected"),
                    "unbound_tokens": _rd.get("unbound_tokens") or [],
                    "scale_calibration": _cal,
                    "evidence": _rd.get("evidence"),
                    "verdict_input": _verdict,
                }
                if (_verdict.get("sheet") or {}).get("multi_part_suspected"):
                    for _reason in _verdict.get("clarification_reasons") or []:
                        _msg = f"Raster multi-part sheet: {_reason}."
                        if _msg not in missing_info:
                            missing_info.append(_msg)
                for _d in _rd.get("dimensions") or []:
                    if not _d.get("low_confidence") and _d.get("confidence", 0) >= 0.6:
                        dims.append({
                            "id": f"raster_dim_{len(dims) + 1}",
                            "label": _d.get("text") or "raster dimension",
                            "kind": _d.get("kind") or "linear",
                            "value": float(_d["value_mm_or_raw"]),
                            "unit": "mm",
                            "raw_text": _d.get("text") or "",
                            "source": "raster_dim_line",
                            "confidence": float(_d.get("confidence") or 0.6),
                            "verified": False,
                            "notes": "Bound to detected raster dimension line/arrowheads.",
                        })
            except Exception as exc:
                logger.warning("Raster dimension parsing failed: %s", exc)

            # Phase 3: Measure exact hole center coordinates & tight Top/Front view bounds from vector PDF
            # or sub-pixel raster contour calibration (ZERO `hole_margin` proportion placement!).
            assumed_defaults = set(suggested_params.get("_assumed_defaults_used") or [])
            if (
                suggested_params.get("part_type") == "plate_with_holes"
                and "length" not in assumed_defaults
                and "width" not in assumed_defaults
                and "height" not in assumed_defaults
            ):
                from app.services.hole_position_extractor import extract_plate_holes_and_views

                exp_hd = float(suggested_params.get("hole_pattern_diameter") or 0.0) or None
                exp_hc = int(suggested_params.get("hole_pattern_count") or 0) or None
                hole_res = extract_plate_holes_and_views(
                    image_path=preview_path,
                    length_mm=float(suggested_params["length"]),
                    width_mm=float(suggested_params["width"]),
                    height_mm=float(suggested_params["height"]),
                    expected_hole_diameter_mm=exp_hd,
                    expected_hole_count=exp_hc,
                    pdf_vector_rects=prep.get("pdf_vector_rects") if prep.get("is_vector_pdf") else None,
                    pdf_vector_circles=prep.get("pdf_vector_circles") if prep.get("is_vector_pdf") else None,
                )
                if hole_res["view_bounds_map"]:
                    vb_map = dict(hole_res["view_bounds_map"])
                    detected_views = [
                        {
                            "view_type": vt,
                            "detection_source": "pdf_vector_rect" if prep.get("is_vector_pdf") else "raster_ortho_rect",
                            "bounds": b,
                            "confidence": 0.96 if prep.get("is_vector_pdf") else 0.90,
                        }
                        for vt, b in vb_map.items()
                    ]
                    views_present = list(vb_map.keys())
                    if "top" in vb_map and "front" in vb_map:
                        # Drop stale single-view complaints once BOTH clean orthographic views are paired!
                        missing_info = [
                            m for m in missing_info
                            if "Single orthographic view" not in m
                            and "Height / thickness (3rd dimension)" not in m
                            and "Missing Top and Side orthographic projections" not in m
                            and "No hatched sectional view detected" not in m
                            and "differ by" not in m
                        ]
                        inconsistencies_out = [
                            inc for inc in inconsistencies_out
                            if "differ by" not in inc
                        ]
                if hole_res["calibrated"] and not hole_res["issues"] and hole_res["holes"]:
                    suggested_params["holes"] = hole_res["holes"]
                    suggested_params["hole_pattern_type"] = "none"
                    suggested_params["hole_pattern_count"] = 0
                    suggested_params["_hole_calibration"] = {
                        "calibrated": True,
                        "scale_residual_rel": hole_res["scale_residual_rel"],
                        "scale_x_mm_per_px": hole_res["scale_x_mm_per_px"],
                        "scale_y_mm_per_px": hole_res["scale_y_mm_per_px"],
                        "source": hole_res["holes"][0]["position_source"],
                    }
                else:
                    # Never fall back to `hole_margin` proportion guessing when calibration/count fails!
                    suggested_params["holes"] = []
                    suggested_params["hole_pattern_type"] = "none"
                    suggested_params["hole_pattern_count"] = 0
                    for iss in hole_res["issues"]:
                        if iss not in missing_info:
                            missing_info.append(iss)
                    if exp_hc and not hole_res["issues"]:
                        missing_info.append(
                            f"Could not measure {exp_hc}× hole center positions from the drawing — confirm positions manually."
                        )

    # Phase 9 Step 1: sanity-bound every extracted dimension/param.
    # Implausible values -> NEEDS CLARIFICATION naming the suspect, never
    # HTTP 422 / exception / silent clamp.
    suspect_dimensions: List[Dict[str, Any]] = []
    try:
        from app.services.dimension_sanity import sanitize_dims, sanitize_suggested_params
        suggested_params, _sus_p, _sus_msgs = sanitize_suggested_params(suggested_params)
        dims, _sus_d = sanitize_dims(dims)
        suspect_dimensions = list(_sus_p) + list(_sus_d)
        for _m in _sus_msgs:
            if _m not in missing_info:
                missing_info.append(_m)
        for _sd in _sus_d:
            _m = (f"Suspect dimension value {_sd.get('value')} ({_sd.get('reason')}) "
                  "requires engineer confirmation — not used.")
            if _m not in missing_info:
                missing_info.append(_m)
    except Exception as exc:
        logger.warning("Dimension sanity failed: %s", exc)
        fallback_flags.append(f"SANITY_CHECK_FAILED: {exc}")

    if fdg is None:
        seed_feats: List[Dict[str, Any]] = [{
            "id": "outer_envelope",
            "feature_type": "outer_envelope",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "source_view": "front",
            "params": {
                "length_mm": float(suggested_params.get("length", 0.0) or 0.0),
                "width_mm": float(suggested_params.get("width", 0.0) or 0.0),
                "height_mm": float(suggested_params.get("height", 0.0) or 0.0),
            },
        }]
        seed_holes = list(suggested_params.get("holes") or [])
        for idx_h, h in enumerate(seed_holes):
            seed_feats.append({
                "id": str(h.get("id") or f"hole_{idx_h + 1}"),
                "feature_type": "blind_hole" if h.get("depth") else "through_hole",
                "position_mm": [float(h.get("x", 0.0)), float(h.get("y", 0.0)), 0.0],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": "top",
                "position_source": h.get("position_source") or ("vector" if source_type in ("vector_dxf", "vector_svg") else "engineer-confirmed"),
                "params": {"diameter_mm": float(h.get("diameter", 0.0) or 0.0), "depth_mm": h.get("depth")},
            })
        for idx_s, s in enumerate(suggested_params.get("slots") or []):
            seed_feats.append({
                "id": str(s.get("id") or f"slot_{idx_s + 1}"),
                "feature_type": "slot",
                "position_mm": [float(s.get("x", 0.0)), float(s.get("y", 0.0)), 0.0],
                "orientation": [0.0, 0.0, 1.0],
                "source_view": "top",
                "params": {
                    "length_mm": float(s.get("length", 0.0) or 0.0),
                    "width_mm": float(s.get("width", 0.0) or 0.0),
                    "depth_mm": s.get("depth"),
                },
            })
        fdg = build_feature_dim_graph(seed_feats, dims, default_unit=units, views_present=views_present, ambiguities=inconsistencies_out)

    # Surface any feature-dim-graph ambiguities directly as missing_info (NEEDS CLARIFICATION)
    for amb in fdg.get("ambiguities") or []:
        if amb not in missing_info:
            missing_info.append(amb)

    prop_res = None
    unrec_list: List[Dict[str, Any]] = []
    overlay_payload: Optional[Dict[str, Any]] = None
    try:
        prop_res = propagate_dimensions_and_check_consistency(fdg.get("features", []))
        fdg["features"] = prop_res["features"]
        suggested_params = apply_propagated_dimensions_to_spec(suggested_params, prop_res)
        unrec_list = detect_unrecognised_annotations(geometry.get("texts", []), dims) if source_type in ("raster", "pdf") else []
        overlay_payload = build_dimension_overlay_payload(
            dims=dims,
            fdg=fdg,
            prop_result=prop_res,
            unrecognised=unrec_list,
            image_width_px=prep.get("preview_width_px"),
            image_height_px=prep.get("preview_height_px"),
        )
        for cf in prop_res.get("conflicts", []):
            inconsistencies_out.append(cf["message"])
    except Exception as exc:
        logger.warning("Dimension propagation/overlay failed on %s: %s", conversion_id, exc)
        fallback_flags.append(f"PROPAGATION_FAILED: {exc}")

    # Guarantee fallback flags never pass silently
    if fallback_flags:
        suggested_params["_fallback_flags"] = list(fallback_flags)

    analysis_payload: Dict[str, Any] = {
        "source_type": source_type,
        "rotate_deg": rotate_deg,
        "layers": geometry.get("layers", []),
        "bbox": geometry.get("bbox"),
        "counts": geometry.get("counts", {}),
        "circle_count": len(geometry.get("circles", [])),
        "circles_preview": geometry.get("circles", [])[:24],
        "text_count": len(geometry.get("texts", [])),
        "raw_texts": [t.get("text", "") for t in geometry.get("texts", [])[:120]],
        "view_count": len(views_present),
        "missing_info": missing_info,
        "warnings": warnings_out,
        "inconsistencies": inconsistencies_out,
        "confidence_score": conf_score,
        "fallback_flags": fallback_flags,
        "suspect_dimensions": suspect_dimensions,
        "multiview": {
            "projection": projection,
            "projection_label": projection_label,
            "detected_views": detected_views,
            "view_count": len(views_present),
            "warnings": warnings_out,
            "inconsistencies": inconsistencies_out,
            "missing_info": missing_info,
        },
        "feature_dim_graph": fdg,
    }
    if drawing_ir:
        analysis_payload["drawing_ir"] = drawing_ir
    if locals().get("extra_pdf_meta"):
        analysis_payload.update(extra_pdf_meta)
    if prop_res is not None:
        analysis_payload["unrecognised_annotations"] = unrec_list
        analysis_payload["propagation_result"] = {
            "groups": prop_res["groups"],
            "propagated_count": prop_res["propagated_count"],
            "conflicts": prop_res["conflicts"],
            "missing_dimensions": prop_res["missing_dimensions"],
            "needs_confirmation": prop_res["needs_confirmation"],
        }
    if overlay_payload is not None:
        analysis_payload["dimension_overlay"] = overlay_payload

    return {
        "prep": prep,
        "preview_path": preview_path,
        "source_type": source_type,
        "geometry": geometry,
        "dims": dims,
        "suggested_params": suggested_params,
        "fdg": fdg,
        "drawing_ir": drawing_ir,
        "views_present": views_present,
        "view_bounds_map": vb_map,
        "missing_info": missing_info,
        "confidence_score": conf_score,
        "fallback_flags": fallback_flags,
        "analysis_payload": analysis_payload,
    }


def reconstruct_blind_from_drawing(
    drawing_path: Path,
    units: str = "mm",
    projection: str = "third_angle",
    out_verification_path: Optional[Path] = None,
    max_iterations: int = 5,
) -> Dict[str, Any]:
    """TRUE blind end-to-end reconstruction: ONLY the drawing file enters this function!

    Calls the exact same `analyze_drawing_blind()` + `reconstruct_and_revalidate_multiview()`
    used by production uploads (byte-for-byte unified pipeline).
    """
    from app.config import PREVIEW_DIR
    from app.services.validation_engine import reconstruct_and_revalidate_multiview

    cid = f"blind_{drawing_path.stem}"
    ana = analyze_drawing_blind(
        drawing_path=drawing_path,
        file_extension=drawing_path.suffix.lower(),
        conversion_id=cid,
        units=units,
        projection=projection,
        page_index=0,
        fast_ocr=False,
    )
    spec = ParametricModelSpec(**ana["suggested_params"])
    preview_path: Path = ana["preview_path"]
    verif_png = out_verification_path or (PREVIEW_DIR / f"{cid}_verify.png")
    part, cad_result, report, updated_spec, history = reconstruct_and_revalidate_multiview(
        spec_dict=spec.model_dump(),
        filename=drawing_path.name,
        analysis=ana["analysis_payload"],
        dimensions=ana["dims"],
        original_image_path=preview_path if preview_path.is_file() else None,
        view_bounds_map=ana["view_bounds_map"],
        out_verification_path=verif_png,
        max_iterations=max_iterations,
    )
    return {
        "filename": drawing_path.name,
        "source_type": ana["source_type"],
        "views_present": ana["views_present"],
        "part": part,
        "cad_result": cad_result,
        "spec": updated_spec,
        "feature_dim_graph": ana["fdg"],
        "drawing_ir": ana["drawing_ir"],
        "report": report,
        "iteration_history": history,
        "verification_status": report.get("verification_status", "PARTIALLY VERIFIED"),
        "missing_info": ana["missing_info"],
        "fallback_flags": ana["fallback_flags"],
    }
