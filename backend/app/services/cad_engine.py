"""Genuine 3D CAD solid modeling kernel powered by build123d / OpenCASCADE (OCP)."""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

from app.schemas import ParametricModelSpec

logger = logging.getLogger(__name__)


def _safe_fillet(shape: Any, radius: float, feature_log: List[Dict[str, Any]],
                 axis: str = "Z") -> Any:
    if radius <= 0:
        return shape
    try:
        from build123d import fillet, Axis
        edges = shape.edges().filter_by(getattr(Axis, axis))
        if not edges:
            edges = shape.edges()
        res = fillet(edges, radius)
        feature_log.append({
            "id": "fillet_1",
            "name": f"Fillet (R{radius:g} mm)",
            "type": "fillet",
            "parameters": {"radius": radius},
            "status": "ok",
        })
        return res
    except Exception as exc:
        logger.warning("Fillet R%s skipped: %s", radius, exc)
        feature_log.append({
            "id": "fillet_1",
            "name": f"Fillet (R{radius:g} mm) — skipped",
            "type": "fillet",
            "parameters": {"radius": radius},
            "status": "warning",
            "note": str(exc),
        })
        return shape


def _safe_chamfer(shape: Any, size: float, feature_log: List[Dict[str, Any]]) -> Any:
    if size <= 0:
        return shape
    try:
        from build123d import chamfer
        top_z = shape.bounding_box().max.Z
        top_edges = [e for e in shape.edges() if abs(e.bounding_box().center().Z - top_z) < 0.05]
        if not top_edges:
            top_edges = list(shape.edges())[:4]
        res = chamfer(top_edges, size)
        feature_log.append({
            "id": "chamfer_1",
            "name": f"Chamfer (C{size:g} mm)",
            "type": "chamfer",
            "parameters": {"size": size},
            "status": "ok",
        })
        return res
    except Exception as exc:
        logger.warning("Chamfer C%s skipped: %s", size, exc)
        feature_log.append({
            "id": "chamfer_1",
            "name": f"Chamfer (C{size:g} mm) — skipped",
            "type": "chamfer",
            "parameters": {"size": size},
            "status": "warning",
            "note": str(exc),
        })
        return shape


def _as_single_solid(obj: Any) -> Any:
    if hasattr(obj, "bounding_box"):
        try:
            if hasattr(obj, "solids"):
                sols = list(obj.solids())
                if len(sols) > 1:
                    return obj
        except Exception as exc:
            logger.debug("Single-solid check skipped: %s", exc)
        return obj
    if hasattr(obj, "solids"):
        sols = list(obj.solids())
        if sols:
            return max(sols, key=lambda s: float(s.volume))
    if isinstance(obj, (list, tuple)) and obj:
        return max(obj, key=lambda s: float(getattr(s, "volume", 0.0)))
    return obj


def _build_multiview_feature_graph(spec: ParametricModelSpec, feature_log: List[Dict[str, Any]]) -> Any:
    """General-purpose multi-view feature-graph B-Rep builder (NO hardcoded part geometry!).

    Executes real OpenCASCADE CAD operations driven strictly by spec.feature_graph extracted from
    orthographic and sectional views:
      1. Stepped revolve profile (hollow or solid) around the Y axis (so Front X-Z shows circular
         face/bores, Side/Section Y-Z shows axial stepped cross-section, Top X-Y shows width×depth).
         Falls back to prismatic base extrude ONLY when no revolved/sectional profile was detected.
      2. Optional mounting base / feet (extrude + boolean_union, overlapped to guarantee 1 connected solid).
      3. Optional triangular gusset ribs (extrude + boolean_union).
      4. Optional bolt-circle hole patterns (circular_pattern boolean_cut).
      5. Optional forced axial bore cut (used by discrepancy repair if section lacks cavity).
    """
    import build123d as bd

    fg = dict(spec.feature_graph or {})
    segs = list(fg.get("revolve_segments") or [])
    part = None
    max_outer_r = 0.0
    axial_len = float(spec.width)

    if segs:
        # Clean & validate stepped segments [(x0, x1, r_in, r_out)]
        clean_segs = []
        for s in segs:
            x0, x1 = float(s.get("x0", 0.0)), float(s.get("x1", 0.0))
            if x1 <= x0 + 0.05:
                # Only degenerate slivers are dropped; a 0.5 mm
                # chamfer/taper band is legitimate geometry.
                continue
            ro = max(0.5, float(s.get("r_out", 20.0)))
            ri = max(0.0, float(s.get("r_in", 0.0)))
            # Thin-wall bushings are legitimate (wall < 1.5mm); only an
            # impossible bore (ri >= ro) is clamped, never a thin wall.
            if ri >= ro:
                ri = max(0.0, ro - 0.5)
            # Phase 11: tapered/bevel segment ends (r_out0/r_out1, r_in0/r_in1)
            ro0 = max(0.5, float(s.get("r_out0", ro)))
            ro1 = max(0.5, float(s.get("r_out1", ro)))
            ri0 = max(0.0, float(s.get("r_in0", ri)))
            ri1 = max(0.0, float(s.get("r_in1", ri)))
            clean_segs.append((x0, x1, ri, ro, ri0, ri1, ro0, ro1))

        if clean_segs:
            # Build closed half-section polygon around X axis in Plane.XY: outer forward, inner backward
            outer_pts: List[Tuple[float, float]] = [(clean_segs[0][0], clean_segs[0][6])]
            for x0, x1, _, ro, ri0, ri1, ro0, ro1 in clean_segs:
                outer_pts.append((x0, ro0))
                outer_pts.append((x1, ro1))
            inner_pts: List[Tuple[float, float]] = []
            for x0, x1, ri, _, ri0, ri1, ro0, ro1 in reversed(clean_segs):
                inner_pts.append((x1, ri1))
                inner_pts.append((x0, ri0))
            # Remove consecutive duplicates
            raw_poly = outer_pts + inner_pts
            dedup: List[Tuple[float, float]] = []
            for pt in raw_poly:
                if not dedup or (abs(pt[0] - dedup[-1][0]) > 0.05 or abs(pt[1] - dedup[-1][1]) > 0.05):
                    dedup.append(pt)
            if len(dedup) >= 3:
                if dedup[0] != dedup[-1]:
                    dedup.append(dedup[0])
                with bd.BuildPart() as bp_rev:
                    with bd.BuildSketch(bd.Plane.XY):
                        bd.Polygon(*dedup, align=None)
                    bd.revolve(axis=bd.Axis.X)
                axial_start = clean_segs[0][0]
                axial_end = clean_segs[-1][1]
                axial_len = max(1.0, axial_end - axial_start)
                max_outer_r = max(s[3] for s in clean_segs)
                rev_axis = str(fg.get("revolve_axis") or "Y").upper()
                centered = _as_single_solid(bp_rev.part).moved(bd.Location((-(axial_start + axial_end) / 2.0, 0.0, 0.0)))
                if rev_axis == "Z":
                    # Rotate -90° around Y so axial +X maps cleanly onto +Z (Top view X-Y is circular!)
                    part = centered.rotate(bd.Axis.Y, -90.0)
                elif rev_axis == "X":
                    # Native axis: Front X-Z is the axial elevation and the
                    # Side Y-Z view is circular (axial-horizontal drawing).
                    part = centered
                else:
                    # Rotate +90° around Z so revolution axis lies along Y (Front X-Z is circular!)
                    part = centered.rotate(bd.Axis.Z, 90.0)
                if float(spec.chamfer_size or 0.0) > 0.05:
                    part = _safe_chamfer(part, float(spec.chamfer_size), feature_log)
                feature_log.append({
                    "id": "mv_revolve",
                    "name": f"Section Revolve ({len(clean_segs)} steps, Ø{2 * max_outer_r:.1f} max × L={axial_len:.1f} mm, axis={rev_axis})",
                    "type": "revolve",
                    "parameters": {"step_count": len(clean_segs), "max_od_mm": round(2 * max_outer_r, 2), "length_mm": round(axial_len, 2), "axis": rev_axis},
                    "status": "ok",
                })

                # Phase 23: bound parallel keyways (width/length/
                # depth/position/end shape all callout-bound by
                # the shaft binder).  Slot cut on +Y in the Z-axis
                # frame (axial z centred, lo face at -L/2), then
                # rotated with the part frame.  Rounded ends are
                # end-mill semicircles (centres inset width/2);
                # square/open ends are proven shapes, not defaults.
                for kw_idx, kw in enumerate(
                        fg.get("keyway_cuts") or []):
                    kw_w = float(kw["width_mm"])
                    kw_d = float(kw["depth_mm"])
                    kw_r = float(kw["host_diameter_mm"]) / 2.0
                    kw_lo = float(kw["axial_lo_mm"]) - axial_len / 2.0
                    kw_hi = float(kw["axial_hi_mm"]) - axial_len / 2.0
                    kw_end = str(kw.get("end_type") or "square")
                    y0 = kw_r - kw_d
                    y1 = kw_r + 2.0
                    z0, z1 = kw_lo, kw_hi
                    if kw_end.startswith("open"):
                        if kw_lo <= -axial_len / 2.0 + 0.11:
                            z0 -= 2.0
                        if kw_hi >= axial_len / 2.0 - 0.11:
                            z1 += 2.0
                    cut = bd.Box(
                        kw_w, y1 - y0, z1 - z0,
                        align=(bd.Align.CENTER, bd.Align.MIN,
                               bd.Align.MIN)).moved(
                        bd.Location((0.0, y0, z0)))
                    cyl_centres = []
                    if kw_end in ("rounded", "open_rounded"):
                        # Capsule profile: box spans centre-to-
                        # centre only; semicircles close the ends.
                        if kw_lo > -axial_len / 2.0 + 0.11:
                            cyl_centres.append(kw_lo + kw_w / 2.0)
                            z0 = kw_lo + kw_w / 2.0
                        if kw_hi < axial_len / 2.0 - 0.11:
                            cyl_centres.append(kw_hi - kw_w / 2.0)
                            z1 = kw_hi - kw_w / 2.0
                        cut = bd.Box(
                            kw_w, y1 - y0, max(z1 - z0, 0.01),
                            align=(bd.Align.CENTER, bd.Align.MIN,
                                   bd.Align.MIN)).moved(
                            bd.Location((0.0, y0, z0)))
                    for zc in cyl_centres:
                        cyl = bd.Cylinder(
                            radius=kw_w / 2.0, height=y1 - y0).rotate(
                            bd.Axis.X, 90.0).moved(
                            bd.Location((0.0, (y0 + y1) / 2.0, zc)))
                        cut = _as_single_solid(cut + cyl)
                    if rev_axis == "X":
                        cut = cut.rotate(bd.Axis.Y, 90.0)
                    elif rev_axis != "Z":
                        cut = cut.rotate(bd.Axis.X, -90.0)
                    part = _as_single_solid(part - cut)
                    feature_log.append({
                        "id": f"mv_keyway_{kw_idx}",
                        "name": (f"Keyway {kw_w:g}×"
                                 f"{float(kw['length_mm']):g} depth "
                                 f"{kw_d:g} ({kw_end}) in "
                                 f"Ø{2 * kw_r:g} step"),
                        "type": "keyway",
                        "parameters": {
                            "width_mm": kw_w,
                            "length_mm": float(kw["length_mm"]),
                            "depth_mm": kw_d,
                            "end_type": kw_end},
                        "status": "ok",
                    })

                # Phase 27: hub keyway / split-slot box cuts and
                # radial (setscrew) hole cuts on the revolve.
                # angle_deg is in the radial plane: 0 = +Y (axis X,
                # CCW toward +Z), +X (axis Z, toward +Y), +X
                # (axis Y, toward +Z).  Axial positions are from
                # the revolve start face; the solid is centred.
                def _radial_box(axial_lo, axial_hi, width,
                                r_lo, r_hi, angle_deg):
                    a_c = 0.5 * (axial_lo + axial_hi) - axial_len / 2.0
                    a_len = max(axial_hi - axial_lo, 0.01)
                    r_c = 0.5 * (r_lo + r_hi)
                    r_h = max(r_hi - r_lo, 0.01)
                    if rev_axis == "X":
                        cut = bd.Box(a_len, width, r_h).moved(
                            bd.Location((a_c, 0.0, r_c)))
                        return cut.rotate(bd.Axis.X, angle_deg - 90.0)
                    if rev_axis == "Z":
                        cut = bd.Box(width, r_h, a_len).moved(
                            bd.Location((0.0, r_c, a_c)))
                        return cut.rotate(bd.Axis.Z, angle_deg - 90.0)
                    cut = bd.Box(r_h, a_len, width).moved(
                        bd.Location((r_c, a_c, 0.0)))
                    return cut.rotate(bd.Axis.Y, -angle_deg)

                for hk_idx, hk in enumerate(
                        fg.get("hub_keyway_cuts") or []):
                    bore_r = float(hk["bore_diameter_mm"]) / 2.0
                    top_r = float(hk["top_radius_mm"])
                    lo = float(hk["axial_lo_mm"])
                    hi = float(hk["axial_hi_mm"])
                    # Open at a part end face when the extent
                    # reaches it; closed ends stay exact.
                    lo_c = lo - 2.0 if lo <= 0.11 else lo
                    hi_c = hi + 2.0 if hi >= axial_len - 0.11 else hi
                    cut = _radial_box(
                        lo_c, hi_c, float(hk["width_mm"]),
                        bore_r - 1.0, top_r,
                        float((hk.get("angle_deg") if hk.get("angle_deg") is not None else 90.0)))
                    part = _as_single_solid(part - cut)
                    feature_log.append({
                        "id": f"mv_hub_keyway_{hk_idx}",
                        "name": (f"Hub keyway "
                                 f"{float(hk['width_mm']):g} wide, "
                                 f"floor radius {top_r:g} mm "
                                 f"({hk.get('depth_convention', '')} "
                                 "depth convention)"),
                        "type": "keyway",
                        "parameters": {
                            "width_mm": float(hk["width_mm"]),
                            "depth_mm": float(hk["depth_mm"]),
                            "top_radius_mm": top_r,
                            "angle_deg": float(
                                (hk.get("angle_deg") if hk.get("angle_deg") is not None else 90.0))},
                        "status": "ok",
                    })
                for sp_idx, sp in enumerate(
                        fg.get("split_slot_cuts") or []):
                    bore_r = float(sp["bore_diameter_mm"]) / 2.0
                    lo = float(sp.get("axial_lo_mm") or 0.0)
                    hi = float(sp.get("axial_hi_mm") or axial_len)
                    cut = _radial_box(
                        lo - 2.0 if lo <= 0.11 else lo,
                        hi + 2.0 if hi >= axial_len - 0.11 else hi,
                        float(sp["width_mm"]), bore_r - 1.0,
                        float(sp["outer_radius_mm"]) + 2.0,
                        float((sp.get("angle_deg") if sp.get("angle_deg") is not None else 90.0)))
                    part = _as_single_solid(part - cut)
                    feature_log.append({
                        "id": f"mv_split_slot_{sp_idx}",
                        "name": (f"Split slot "
                                 f"{float(sp['width_mm']):g} wide"),
                        "type": "split_slot",
                        "parameters": {
                            "width_mm": float(sp["width_mm"]),
                            "angle_deg": float(
                                (sp.get("angle_deg") if sp.get("angle_deg") is not None else 90.0))},
                        "status": "ok",
                    })
                for rh_idx, rh in enumerate(
                        fg.get("radial_hole_cuts") or []):
                    bore_r = float(rh["bore_diameter_mm"]) / 2.0
                    out_r = float(rh["outer_radius_mm"])
                    ang = float((rh.get("angle_deg") if rh.get("angle_deg") is not None else 90.0))
                    a_c = float(rh["axial_mm"]) - axial_len / 2.0
                    r_lo, r_hi = bore_r - 1.0, out_r + 2.0
                    r_c = 0.5 * (r_lo + r_hi)
                    cyl = bd.Cylinder(
                        radius=float(rh["diameter_mm"]) / 2.0,
                        height=r_hi - r_lo)
                    if rev_axis == "X":
                        cyl = cyl.moved(bd.Location((a_c, 0.0, r_c)))
                        cyl = cyl.rotate(bd.Axis.X, ang - 90.0)
                    elif rev_axis == "Z":
                        cyl = cyl.rotate(bd.Axis.X, -90.0).moved(
                            bd.Location((0.0, r_c, a_c)))
                        cyl = cyl.rotate(bd.Axis.Z, ang - 90.0)
                    else:
                        cyl = cyl.rotate(bd.Axis.Y, 90.0).moved(
                            bd.Location((r_c, a_c, 0.0)))
                        cyl = cyl.rotate(bd.Axis.Y, -ang)
                    part = _as_single_solid(part - cyl)
                    feature_log.append({
                        "id": f"mv_radial_hole_{rh_idx}",
                        "name": (f"{rh.get('kind', 'Radial')} hole "
                                 f"Ø{float(rh['diameter_mm']):g} mm "
                                 f"at axial "
                                 f"{float(rh['axial_mm']):g} mm, "
                                 f"{ang:g}°"),
                        "type": "setscrew_hole"
                        if rh.get("kind") == "setscrew"
                        else "radial_hole",
                        "parameters": {
                            "diameter_mm": float(rh["diameter_mm"]),
                            "axial_mm": float(rh["axial_mm"]),
                            "angle_deg": ang},
                        "status": "ok",
                    })

    if part is None and isinstance(fg.get("base_box"), dict):
        # Explicit prismatic base member (e.g. gusset-bracket base leg);
        # remaining members/holes arrive as spec.operations.  Size is
        # builder-determined geometry, origin is the box bottom centre.
        bb_cfg = fg["base_box"]
        bs = [max(0.5, float(v)) for v in (bb_cfg.get("size") or [])]
        bo = [float(v) for v in (bb_cfg.get("origin") or [0.0, 0.0, 0.0])]
        while len(bs) < 3:
            bs.append(1.0)
        while len(bo) < 3:
            bo.append(0.0)
        part = bd.Box(bs[0], bs[1], bs[2],
                      align=(bd.Align.CENTER, bd.Align.CENTER,
                             bd.Align.MIN)).moved(
            bd.Location((bo[0], bo[1], bo[2])))
        axial_len = bs[1]
        max_outer_r = min(bs[0], bs[2]) / 2.0
        feature_log.append({
            "id": "mv_base_box",
            "name": f"Base Member ({bs[0]:.1f}×{bs[1]:.1f}×{bs[2]:.1f} mm)",
            "type": "extrude",
            "parameters": {"length": bs[0], "width": bs[1], "height": bs[2]},
            "status": "ok",
        })

    if part is None:
        # Prismatic multi-view fallback (actual Front × Top × Side box extrude, NEVER 2D blob silhouette!)
        L = max(1.0, float(spec.length))
        W = max(1.0, float(spec.width))
        H = max(1.0, float(spec.height))
        part = bd.Box(L, W, H)
        axial_len = W
        max_outer_r = min(L, H) / 2.0
        feature_log.append({
            "id": "mv_base_prism",
            "name": f"Multi-View Base Extrude ({L:.1f}×{W:.1f}×{H:.1f} mm) [FALLBACK]",
            "type": "extrude",
            "parameters": {"length": L, "width": W, "height": H},
            "status": "fallback",
            "fallback_used": True,
            "note": "No revolve segments extracted — fell back to bounding prismatic box.",
        })

    # Optional mounting base / feet (extrude + boolean_union fused into body with overlap)
    base_cfg = fg.get("base_plate")
    if isinstance(base_cfg, dict) and base_cfg.get("enabled", True):
        bw = max(10.0, float(base_cfg.get("width_x", spec.length)))
        bd_len = max(10.0, float(base_cfg.get("depth_y", max(axial_len, spec.width))))
        bt = max(4.0, float(base_cfg.get("thickness_z", max(8.0, float(spec.height) * 0.12))))
        overlap = max(2.0, float(base_cfg.get("barrel_overlap", 4.0)))
        # Base rests so overall part Z bottom hits -base_drop (computed from overall height when provided)
        z_drop = float(base_cfg.get("center_to_bottom_z", max_outer_r + bt * 0.5))
        base_top_z = -z_drop + bt
        base_solid = bd.Box(bw, bd_len, bt, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(
            bd.Location((0.0, 0.0, -z_drop))
        )
        # Saddle / pedestal connecting base top into barrel bottom so solid_count == 1 guaranteed!
        ped_h = max(0.0, (-max_outer_r + overlap) - base_top_z)
        if ped_h > 0.5:
            ped_w = min(bw * 0.80, max(20.0, max_outer_r * 1.45))
            ped_d = min(bd_len, max(12.0, axial_len * 0.90))
            pedestal = bd.Box(ped_w, ped_d, ped_h + 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(
                bd.Location((0.0, 0.0, base_top_z - 1.0))
            )
            base_solid = _as_single_solid(base_solid + pedestal)
        # Base mounting holes (2 or 4 corners if specified)
        b_holes = int(base_cfg.get("bolt_count", 0))
        b_hd = float(base_cfg.get("bolt_diameter_mm", 10.0))
        if b_holes >= 2 and b_hd >= 2.0:
            mx = min(bw * 0.22, max(10.0, b_hd * 1.6))
            my = min(bd_len * 0.22, max(10.0, b_hd * 1.6))
            pts = (
                [(-bw / 2.0 + mx, 0.0), (bw / 2.0 - mx, 0.0)]
                if b_holes == 2
                else [
                    (-bw / 2.0 + mx, -bd_len / 2.0 + my),
                    (bw / 2.0 - mx, -bd_len / 2.0 + my),
                    (-bw / 2.0 + mx, bd_len / 2.0 - my),
                    (bw / 2.0 - mx, bd_len / 2.0 - my),
                ]
            )
            for hx, hy in pts:
                hc = bd.Cylinder(radius=b_hd / 2.0, height=bt + 8.0).moved(bd.Location((hx, hy, -z_drop + bt / 2.0)))
                base_solid = _as_single_solid(base_solid - hc)

        part = _as_single_solid(part + base_solid)
        feature_log.append({
            "id": "mv_mounting_base",
            "name": f"Mounting Base ({bw:.1f}×{bd_len:.1f}×{bt:.1f} mm, drop={z_drop:.1f} mm)",
            "type": "extrude",
            "parameters": {"width_x": round(bw, 2), "depth_y": round(bd_len, 2), "thickness_z": round(bt, 2)},
            "status": "ok",
        })

        # Optional side gusset ribs linking base to barrel
        rib_cfg = fg.get("ribs")
        if isinstance(rib_cfg, dict) and rib_cfg.get("enabled", False):
            rt = max(3.0, float(rib_cfg.get("thickness", 10.0)))
            r_span = max(8.0, bw / 2.0 - max_outer_r * 0.45)
            r_top_z = max(-z_drop + bt + 6.0, -max_outer_r * 0.30)
            for side_s in (-1.0, 1.0):
                with bd.BuildPart() as bp_r:
                    with bd.BuildSketch(bd.Plane.XZ):
                        with bd.BuildLine():
                            bd.Polyline(
                                (side_s * (bw / 2.0 - 4.0), base_top_z - 0.5),
                                (side_s * max(6.0, max_outer_r * 0.55), base_top_z - 0.5),
                                (side_s * max(6.0, max_outer_r * 0.55), r_top_z),
                                (side_s * (bw / 2.0 - 4.0), base_top_z - 0.5),
                            )
                        bd.make_face()
                    bd.extrude(amount=rt / 2.0, both=True)
                part = _as_single_solid(part + bp_r.part)
            feature_log.append({
                "id": "mv_ribs",
                "name": f"2× Side Support Gusset Ribs (t={rt:.1f} mm, span={r_span:.1f} mm)",
                "type": "rib",
                "parameters": {"thickness": rt},
                "status": "ok",
            })

    # Optional forced internal bore cut (triggered by discrepancy repair if section lacked cavity)
    forced_bore = float(fg.get("forced_bore_mm", 0.0) or 0.0)
    if forced_bore >= 2.0 and forced_bore < max(4.0, 2.0 * max_outer_r - 3.0):
        bb = part.bounding_box()
        cut_len = float(bb.size.Y) + 8.0
        bore_cyl = bd.Cylinder(radius=forced_bore / 2.0, height=cut_len).rotate(bd.Axis.X, 90.0).moved(
            bd.Location((0.0, (float(bb.min.Y) + float(bb.max.Y)) / 2.0, 0.0))
        )
        part = _as_single_solid(part - bore_cyl)
        feature_log.append({
            "id": "mv_forced_bore",
            "name": f"Through-Bore Cut (Ø{forced_bore:.1f} mm — repair pass)",
            "type": "hole",
            "parameters": {"diameter_mm": forced_bore},
            "status": "ok",
        })

    # Optional circular bolt-hole patterns detected in front/circular view
    # Cut cleanly through the ACTUAL flange segment(s) whose radius encloses the bolt circle PCD!
    rev_axis_bp = str(fg.get("revolve_axis") or "Y").upper()
    for b_idx, bp in enumerate(fg.get("bolt_patterns") or []):
        cnt = int(bp.get("count", 0))
        pcd = float(bp.get("pcd_mm", 0.0))
        hd = float(bp.get("hole_diameter_mm", 0.0))
        phase_deg = float(bp.get("phase_deg", 0.0) or 0.0)
        if cnt < 3 or pcd <= 6.0 or hd < 1.5 or pcd >= max_outer_r * 2.2:
            continue
        r_pcd = pcd / 2.0
        bb = part.bounding_box()
        flange_span = None
        if segs:
            x_min_s = min(float(s["x0"]) for s in segs)
            x_max_s = max(float(s["x1"]) for s in segs)
            x_mid = 0.5 * (x_min_s + x_max_s)
            enc = [s for s in segs if float(s["r_out"]) >= r_pcd + hd * 0.25]
            if enc:
                f0 = min(float(s["x0"]) for s in enc) - x_mid
                f1 = max(float(s["x1"]) for s in enc) - x_mid
                flange_span = (f0, f1)
        if rev_axis_bp == "Z":
            if flange_span is not None:
                a_cut0, a_cut1 = flange_span[0] - 2.0, flange_span[1] + 2.0
            else:
                a_cut0, a_cut1 = float(bb.min.Z) - 2.0, float(bb.max.Z) + 2.0
            cut_len = max(4.0, a_cut1 - a_cut0)
            z_cut_c = 0.5 * (a_cut0 + a_cut1)
            for i in range(cnt):
                ang = math.radians(phase_deg) + 2.0 * math.pi * i / cnt
                hx = r_pcd * math.cos(ang)
                hy = r_pcd * math.sin(ang)
                hc = bd.Cylinder(radius=hd / 2.0, height=cut_len).moved(
                    bd.Location((hx, hy, z_cut_c))
                )
                part = _as_single_solid(part - hc)
        elif rev_axis_bp == "X":
            if flange_span is not None:
                x_cut0, x_cut1 = flange_span[0] - 2.0, flange_span[1] + 2.0
            else:
                x_cut0, x_cut1 = float(bb.min.X) - 2.0, float(bb.max.X) + 2.0
            cut_len = max(4.0, x_cut1 - x_cut0)
            x_cut_c = 0.5 * (x_cut0 + x_cut1)
            for i in range(cnt):
                ang = math.radians(phase_deg) + 2.0 * math.pi * i / cnt
                hy = r_pcd * math.cos(ang)
                hz = r_pcd * math.sin(ang)
                hc = bd.Cylinder(radius=hd / 2.0, height=cut_len).rotate(bd.Axis.Y, 90.0).moved(
                    bd.Location((x_cut_c, hy, hz))
                )
                part = _as_single_solid(part - hc)
        else:
            if flange_span is not None:
                y_cut0, y_cut1 = flange_span[0] - 2.0, flange_span[1] + 2.0
            else:
                y_cut0, y_cut1 = float(bb.min.Y) - 2.0, float(bb.max.Y) + 2.0
            cut_len = max(4.0, y_cut1 - y_cut0)
            y_cut_c = 0.5 * (y_cut0 + y_cut1)
            for i in range(cnt):
                ang = math.radians(phase_deg) + 2.0 * math.pi * i / cnt
                hx = r_pcd * math.cos(ang)
                hz = r_pcd * math.sin(ang)
                hc = bd.Cylinder(radius=hd / 2.0, height=cut_len).rotate(bd.Axis.X, 90.0).moved(
                    bd.Location((hx, y_cut_c, hz))
                )
                part = _as_single_solid(part - hc)
        feature_log.append({
            "id": f"mv_bolt_circle_{b_idx}",
            "name": f"{cnt}× Ø{hd:.1f} mm Bolt Circle (PCD Ø{pcd:.1f} mm)",
            "type": "pattern_hole",
            "parameters": {"count": cnt, "pcd_mm": pcd, "hole_diameter_mm": hd, "phase_deg": phase_deg},
            "status": "ok",
        })

    return part


def compute_mass_properties(volume_mm3: float) -> Dict[str, Any]:
    """Compute exact part volume (cm³) and estimated weights (kg) for common engineering alloys."""
    vol_cm3 = max(0.0, float(volume_mm3)) / 1000.0
    return {
        "volume_cm3": round(vol_cm3, 3),
        "aluminum_6061_kg": round(vol_cm3 * 0.00270, 4),  # 2.70 g/cm³
        "mild_steel_kg": round(vol_cm3 * 0.00785, 4),     # 7.85 g/cm³
        "densities_g_cm3": {"aluminum_6061": 2.70, "mild_steel": 7.85},
    }


def _safe_pos(val: Any, fallback: float, name: str, warnings: List[str]) -> float:
    try:
        v = float(val)
    except Exception:
        warnings.append(f"Missing/invalid '{name}'; defaulted to {fallback:g} mm.")
        return fallback
    if not math.isfinite(v) or v <= 0.1:
        warnings.append(f"Non-positive '{name}' ({v}); defaulted to safe {fallback:g} mm.")
        return fallback
    return min(v, 10000.0)


# Profile-plane convention for plate/profile builders (custom_profile and
# plate_with_holes), keyed by feature_graph["profile_plane"]:
#   plane -> (u_axis, v_axis, normal_axis) indices into (X, Y, Z).
# The 2D profile polygon / hole centres are (u, v) face coordinates,
# spec.length is the u extent, spec.width the v extent, and spec.height
# the extrusion thickness along the normal axis.  A plate whose face is
# the drawing's side view is therefore "YZ" (face Y-Z, thickness along
# X, centred on X=0), the front view is "XZ" (face X-Z, thickness along
# Y), and the top view is "XY" (face X-Y, thickness along Z).  Builders
# must emit operations/hole features in the same frame: sketch_plane
# plane=<plane> (normal = the normal axis, x_dir = the u axis), entity
# coordinates (u, v) centred on the face, feature position_mm with the
# normal coordinate 0 and orientation along the normal axis.
PROFILE_PLANE_AXES: Dict[str, Tuple[int, int, int]] = {
    "XY": (0, 1, 2),
    "XZ": (0, 2, 1),
    "YZ": (1, 2, 0),
}
PROFILE_PLANE_FOR_VIEW: Dict[str, str] = {
    "top": "XY",
    "front": "XZ",
    "side": "YZ",
}


def resolve_profile_plane(feature_graph: Any, default: str = "XZ") -> str:
    """Canonical profile plane from a spec feature_graph (unknown -> default)."""
    plane = str((feature_graph or {}).get("profile_plane") or default).upper()
    return plane if plane in PROFILE_PLANE_AXES else default


def _axis_cylinder(bd: Any, radius: float, length: float,
                   center: Tuple[float, float, float], axis_idx: int) -> Any:
    """Centred cylinder whose axis lies along X/Y/Z (axis_idx 0/1/2)."""
    cyl = bd.Cylinder(radius=radius, height=length)
    if axis_idx == 0:
        cyl = cyl.rotate(bd.Axis.Y, 90.0)
    elif axis_idx == 1:
        cyl = cyl.rotate(bd.Axis.X, 90.0)
    return cyl.moved(bd.Location(center))


def build_solid_part(spec: ParametricModelSpec) -> Tuple[Any, List[Dict[str, Any]]]:
    """Construct a genuine B-Rep solid using build123d / OpenCASCADE."""
    import build123d as bd

    feature_log: List[Dict[str, Any]] = []
    clamp_warnings: List[str] = []
    L = _safe_pos(spec.length, 100.0, "length", clamp_warnings)
    W = _safe_pos(spec.width, 60.0, "width", clamp_warnings)
    H = _safe_pos(spec.height, 12.0, "height", clamp_warnings)
    if clamp_warnings:
        feature_log.append({
            "id": "fallback_defaults",
            "name": "Safe Fallback Dimensions Applied",
            "type": "warning",
            "parameters": {"length": L, "width": W, "height": H},
            "status": "warning",
            "note": " ".join(clamp_warnings),
        })

    # Oriented plate frame (plate_with_holes only; default XY is the
    # legacy footprint plate).  Hole/slot/pattern features below are
    # (u, v) face coordinates cut along the plane normal.
    plate_plane = (resolve_profile_plane(spec.feature_graph, default="XY")
                   if spec.part_type == "plate_with_holes" else "XY")
    plate_u_axis, plate_v_axis, plate_normal_axis = PROFILE_PLANE_AXES[plate_plane]
    plate_oriented = plate_plane != "XY"

    if spec.part_type == "block":
        part = bd.Box(L, W, H)
        feature_log.append({
            "id": "base_extrude",
            "name": f"Base Extrude ({L:g}×{W:g}×{H:g} mm)",
            "type": "extrude",
            "parameters": {"length": L, "width": W, "height": H},
            "status": "ok",
        })

    elif spec.part_type == "plate_with_holes":
        # Face L×W in the profile plane, thickness H along its normal
        # (YZ: Box(H, L, W) — side-view face, thickness along X).
        box_dims = [0.0, 0.0, 0.0]
        box_dims[plate_u_axis] = L
        box_dims[plate_v_axis] = W
        box_dims[plate_normal_axis] = H
        part = bd.Box(*box_dims)
        feature_log.append({
            "id": "base_plate",
            "name": f"Base Plate ({L:g}×{W:g}×{H:g} mm, face {plate_plane})",
            "type": "extrude",
            "parameters": {"length": L, "width": W, "height": H,
                           "profile_plane": plate_plane},
            "status": "ok",
        })

    elif spec.part_type == "cylinder_flange":
        od = float(spec.outer_diameter)
        id_ = float(spec.inner_diameter)
        bd_d = float(spec.boss_diameter)
        bh = float(spec.boss_height)
        flange = bd.Cylinder(radius=od / 2.0, height=H, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        part = flange
        feature_log.append({
            "id": "flange_base",
            "name": f"Flange Disk (Ø{od:g} × {H:g} mm)",
            "type": "extrude",
            "parameters": {"outer_diameter": od, "thickness": H},
            "status": "ok",
        })
        if bd_d > id_ and bh > 0:
            boss = bd.Cylinder(
                radius=bd_d / 2.0, height=bh, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
            ).moved(bd.Location((0, 0, H)))
            part = part + boss
            feature_log.append({
                "id": "flange_boss",
                "name": f"Center Boss (Ø{bd_d:g} × {bh:g} mm)",
                "type": "boolean_union",
                "parameters": {"boss_diameter": bd_d, "boss_height": bh},
                "status": "ok",
            })
        if id_ > 0.2 and id_ < od:
            bore = bd.Cylinder(
                radius=id_ / 2.0, height=H + bh + 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
            ).moved(bd.Location((0, 0, -2.0)))
            part = part - bore
            feature_log.append({
                "id": "center_bore",
                "name": f"Center Bore (Ø{id_:g} mm THRU)",
                "type": "hole",
                "parameters": {"inner_diameter": id_},
                "status": "ok",
            })

    elif spec.part_type == "l_bracket":
        t = min(float(spec.wall_thickness), min(L, W, H) * 0.45)
        base = bd.Box(L, W, t, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        upright = bd.Box(t, W, H, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.MIN)).moved(
            bd.Location((-L / 2.0, 0, 0))
        )
        part = base + upright
        feature_log.append({
            "id": "bracket_base",
            "name": f"Horizontal Leg ({L:g}×{W:g}×{t:g} mm)",
            "type": "extrude",
            "parameters": {"length": L, "width": W, "wall_thickness": t},
            "status": "ok",
        })
        feature_log.append({
            "id": "bracket_upright",
            "name": f"Vertical Leg ({H:g}×{W:g}×{t:g} mm)",
            "type": "boolean_union",
            "parameters": {"height": H, "wall_thickness": t},
            "status": "ok",
        })

    elif spec.part_type == "revolved_shaft":
        # Genuine revolution of a stepped shaft profile around the Z axis
        od = float(spec.outer_diameter)
        step_d = float(spec.boss_diameter) if spec.boss_diameter > 0 else od * 0.65
        total_len = L
        shoulder_len = max(5.0, min(spec.step_length if spec.step_length > 0 else L * 0.4, L * 0.85))
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.BuildLine():
                    pts = [
                        (0, 0),
                        (od / 2.0, 0),
                        (od / 2.0, shoulder_len),
                        (step_d / 2.0, shoulder_len),
                        (step_d / 2.0, total_len),
                        (0, total_len),
                        (0, 0),
                    ]
                    bd.Polyline(*pts)
                bd.make_face()
            bd.revolve(axis=bd.Axis.Z)
        part = bp.part
        feature_log.append({
            "id": "revolve_shaft",
            "name": f"Revolve Profile (Ø{od:g} / Ø{step_d:g} × {total_len:g} mm)",
            "type": "revolve",
            "parameters": {"outer_diameter": od, "step_diameter": step_d, "length": total_len},
            "status": "ok",
        })

    elif spec.part_type == "enclosure_shell":
        t = min(float(spec.wall_thickness), min(L, W, H) * 0.35)
        outer = bd.Box(L, W, H, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        inner = bd.Box(
            max(1.0, L - 2 * t), max(1.0, W - 2 * t), max(1.0, H - t + 1.0),
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        ).moved(bd.Location((0, 0, t)))
        part = outer - inner
        feature_log.append({
            "id": "enclosure_base",
            "name": f"Enclosure Shell ({L:g}×{W:g}×{H:g}, t={t:g} mm)",
            "type": "shell",
            "parameters": {"length": L, "width": W, "height": H, "wall_thickness": t},
            "status": "ok",
        })

    elif spec.part_type == "slotted_rib_bracket":
        # Exact parametric B-Rep solid: slotted obround base + rear-flush vertical boss + tangent rib
        # Profile lies in the X-Z plane (front view) and extrudes along +Y (depth from rear face Y=0).
        c2c = float(spec.slot_length)               # e.g., 108 mm
        r_out = float(spec.base_outer_radius)       # e.g., 34 mm
        r_in = float(spec.slot_inner_radius)        # e.g., 15 mm
        base_depth = float(spec.height)             # e.g., 52 mm
        boss_y = float(spec.boss_offset_y)          # e.g., 76 mm (vertical height above slot axis)
        r_boss = float(spec.boss_outer_radius)      # e.g., 25 mm
        hole_d = float(spec.boss_hole_diameter)     # e.g., 18 mm
        boss_depth = float(spec.boss_depth)         # e.g., 34 mm (flush with rear face)
        rib_depth = float(spec.rib_depth)           # e.g., 22 mm (flush with rear face)
        trans_fillet = float(spec.fillet_radius) if spec.fillet_radius > 0 else 15.0

        # Front view orientation: X = horizontal, Z = vertical, Y = depth (0 = rear flat face, +Y = forward)
        x_left = -c2c / 2.0
        x_right = c2c / 2.0

        # 1. Slotted obround base (flush from Y=0 rear face to Y=-base_depth stepped front face)
        with bd.BuildPart() as bp_base:
            with bd.BuildSketch(bd.Plane.XZ):
                bd.SlotCenterToCenter(c2c, 2.0 * r_out)
                bd.SlotCenterToCenter(c2c, 2.0 * r_in, mode=bd.Mode.SUBTRACT)
            bd.extrude(amount=base_depth)  # Plane.XZ normal is -Y -> faces Three.js front/iso camera!
        base_solid = bp_base.part
        feature_log.append({
            "id": "slotted_base",
            "name": f"Slotted Base (c2c={c2c:g}, R{r_out:g}/R{r_in:g}, depth={base_depth:g} mm)",
            "type": "extrude",
            "parameters": {"slot_length": c2c, "outer_radius": r_out, "inner_radius": r_in, "depth": base_depth},
            "status": "ok",
        })

        # 2. Rear-flush vertical boss lug centered at (x_right, boss_y)
        with bd.BuildPart() as bp_boss:
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.BuildLine():
                    p1 = (x_right - r_boss, 0.0)
                    p2 = (x_right - r_boss, boss_y)
                    p3 = (x_right + r_boss, boss_y)
                    p4 = (x_right + r_boss, 0.0)
                    bd.Line(p1, p2)
                    bd.ThreePointArc(p2, (x_right, boss_y + r_boss), p3)
                    bd.Line(p3, p4)
                    bd.Line(p4, p1)
                bd.make_face()
            bd.extrude(amount=boss_depth)
        boss_solid = bp_boss.part

        # Inner corner fillet (R15) where left vertical edge of boss meets top horizontal edge of base (Z = r_out)
        boss_with_fillet = boss_solid
        if trans_fillet > 0.1:
            try:
                with bd.BuildPart() as bp_fil:
                    with bd.BuildSketch(bd.Plane.XZ):
                        fx = x_right - r_boss
                        fz = r_out
                        r_f = min(trans_fillet, c2c - r_boss - 2.0, boss_y - r_out - 2.0)
                        if r_f > 0.5:
                            arc_center = (fx - r_f, fz + r_f)
                            with bd.BuildLine():
                                bd.Line((fx - r_f, fz), (fx, fz))
                                bd.Line((fx, fz), (fx, fz + r_f))
                                mid = (
                                    arc_center[0] + r_f * math.cos(-math.pi / 4.0),
                                    arc_center[1] + r_f * math.sin(-math.pi / 4.0),
                                )
                                bd.ThreePointArc((fx, fz + r_f), mid, (fx - r_f, fz))
                            bd.make_face()
                    bd.extrude(amount=boss_depth)
                boss_with_fillet = boss_solid + bp_fil.part
                feature_log.append({
                    "id": "boss_base_fillet",
                    "name": f"Corner Fillet (R{trans_fillet:g} mm)",
                    "type": "fillet",
                    "parameters": {"radius": trans_fillet},
                    "status": "ok",
                })
            except Exception as exc:
                logger.warning("Bracket transition fillet skipped: %s", exc)

        # Cut Ø18 through-hole in boss
        with bd.BuildPart() as bp_hole:
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.Locations((x_right, boss_y)):
                    bd.Circle(radius=hole_d / 2.0)
            bd.extrude(amount=(boss_depth + 4.0))
        boss_hole = bp_hole.part.moved(bd.Location((0, 2.0, 0)))

        # Cut through-slot clearance out of boss bottom overlap so the slot stays 100% open
        with bd.BuildPart() as bp_slot_clear:
            with bd.BuildSketch(bd.Plane.XZ):
                bd.SlotCenterToCenter(c2c, 2.0 * r_in)
            bd.extrude(amount=(base_depth + 4.0))
        slot_clear = bp_slot_clear.part.moved(bd.Location((0, 2.0, 0)))

        part = (base_solid + boss_with_fillet) - boss_hole - slot_clear
        feature_log.append({
            "id": "vertical_boss",
            "name": f"Vertical Boss (R{r_boss:g}, H={boss_y:g}, Ø{hole_d:g}, depth={boss_depth:g} mm)",
            "type": "boolean_union",
            "parameters": {"boss_outer_radius": r_boss, "boss_offset_y": boss_y, "hole_diameter": hole_d, "depth": boss_depth},
            "status": "ok",
        })

        # 3. Exact mathematical external upper-left tangent rib (flush from Y=0 rear face to Y=-rib_depth)
        dx = x_right - x_left
        dz = boss_y - 0.0
        dist = math.hypot(dx, dz)
        if dist > abs(r_out - r_boss) + 1.0 and rib_depth > 0.2:
            base_ang = math.atan2(dz, dx)
            cos_alpha = max(-1.0, min(1.0, (r_out - r_boss) / dist))
            alpha = math.acos(cos_alpha)
            normal_ang = base_ang + alpha

            t1 = (x_left + r_out * math.cos(normal_ang), r_out * math.sin(normal_ang))
            t2 = (x_right + r_boss * math.cos(normal_ang), boss_y + r_boss * math.sin(normal_ang))

            with bd.BuildPart() as bp_rib:
                with bd.BuildSketch(bd.Plane.XZ):
                    with bd.BuildLine():
                        bd.Polyline(
                            t1,
                            t2,
                            (x_right, boss_y),
                            (x_right, r_out * 0.5),
                            (x_left, r_out * 0.5),
                            t1,
                        )
                    bd.make_face()
                bd.extrude(amount=rib_depth)
            rib_solid = bp_rib.part
            part = (part + rib_solid) - boss_hole - slot_clear
            feature_log.append({
                "id": "tangent_rib",
                "name": f"Tangent Rib / Gusset (depth={rib_depth:g} mm, rear-flush)",
                "type": "extrude",
                "parameters": {"rib_depth": rib_depth, "tangent_start": [round(t1[0], 2), round(t1[1], 2)], "tangent_end": [round(t2[0], 2), round(t2[1], 2)]},
                "status": "ok",
            })

    elif spec.part_type == "flanged_boss_bracket":
        # Genuine OpenCASCADE B-Rep solid: Flanged Upright Bracket with Boss, 2x Base Holes, Rear Lip & 60° Rib
        base_w = float(spec.length)                  # 72 mm
        base_d = float(spec.width)                   # 35 mm
        base_t = float(spec.height)                  # 10 mm
        boss_h = float(spec.boss_offset_y)           # 60 mm (hole center height from bottom)
        boss_od = float(spec.outer_diameter)         # 30 mm (R15 top)
        boss_id = float(spec.inner_diameter)         # 12 mm (through-hole)
        boss_d = float(spec.boss_depth)              # 13 mm (rear-flush boss thickness)
        hole_spacing = float(spec.hole_pattern_pcd)  # 48 mm (c-t-c)
        base_hd = float(spec.hole_pattern_diameter)  # 12 mm
        rib_t = float(spec.rib_depth)                # 10 mm centered rib
        web_t = max(4.0, boss_d - 5.0)               # 8 mm upright column (5 mm rear recess)
        fillet_r = float(spec.fillet_radius) if spec.fillet_radius > 0 else 15.0
        rear_lip_h = 6.0
        rear_recess = max(0.0, boss_d - web_t)       # 5 mm
        front_corner_r = max(4.0, (base_w - hole_spacing) / 2.0)  # 12 mm rounded front corners
        hole_y_from_rear = min(base_d - base_hd * 0.6, max(boss_d + 4.0, 23.0))

        # Coordinate frame: X = width (-base_w/2 .. +base_w/2), Z = vertical (0 = bottom),
        # Y = depth (0 = flat rear face, -base_d = front edge facing Three.js camera).

        # 1. Base plate with rounded front corners (-Y front, 0 rear)
        with bd.BuildPart() as bp_base:
            with bd.BuildSketch(bd.Plane.XY):
                with bd.BuildLine():
                    hw = base_w / 2.0
                    rc = min(front_corner_r, hw - 1.0, base_d - 2.0)
                    p1 = (-hw, 0.0)
                    p2 = (hw, 0.0)
                    p3 = (hw, -(base_d - rc))
                    p4 = (hw - rc, -base_d)
                    p5 = (-hw + rc, -base_d)
                    p6 = (-hw, -(base_d - rc))
                    bd.Line(p1, p2)
                    bd.Line(p2, p3)
                    bd.ThreePointArc(p3, (hw - rc * (1 - 0.7071), -(base_d - rc * (1 - 0.7071))), p4)
                    bd.Line(p4, p5)
                    bd.ThreePointArc(p5, (-hw + rc * (1 - 0.7071), -(base_d - rc * (1 - 0.7071))), p6)
                    bd.Line(p6, p1)
                bd.make_face()
            bd.extrude(amount=base_t)
        base_solid = bp_base.part
        feature_log.append({
            "id": "flanged_base",
            "name": f"Base Plate ({base_w:g}×{base_d:g}×{base_t:g} mm, rounded front R{front_corner_r:g})",
            "type": "extrude",
            "parameters": {"length": base_w, "width": base_d, "height": base_t},
            "status": "ok",
        })

        # 2. Upright column with 2× R15 base transition fillets and semicircular top
        r_col = boss_od / 2.0
        col_y_back = -rear_recess
        with bd.BuildPart() as bp_col:
            with bd.BuildSketch(bd.Plane.XZ):
                rf = min(fillet_r, (base_w - boss_od) / 2.0 - 0.5, boss_h - base_t - 4.0)
                with bd.BuildLine():
                    p_bl = (-r_col - rf, base_t)
                    p_br = (r_col + rf, base_t)
                    p_rr = (r_col, base_t + rf)
                    p_tr = (r_col, boss_h)
                    p_tl = (-r_col, boss_h)
                    p_ll = (-r_col, base_t + rf)
                    bd.Line(p_bl, p_br)
                    if rf > 0.5:
                        mid_r = (r_col + rf - rf * 0.7071, base_t + rf - rf * 0.7071)
                        mid_l = (-r_col - rf + rf * 0.7071, base_t + rf - rf * 0.7071)
                        bd.ThreePointArc(p_br, mid_r, p_rr)
                    bd.Line(p_rr, p_tr)
                    bd.ThreePointArc(p_tr, (0.0, boss_h + r_col), p_tl)
                    bd.Line(p_tl, p_ll)
                    if rf > 0.5:
                        bd.ThreePointArc(p_ll, mid_l, p_bl)
                bd.make_face()
            bd.extrude(amount=web_t)
        col_solid = bp_col.part.moved(bd.Location((0, col_y_back, 0)))

        # Rear bottom lip flush from Y=0 to Y=-rear_recess up to rear_lip_h
        if rear_recess > 0.2:
            lip_solid = bd.Box(
                boss_od, rear_recess, min(rear_lip_h, base_t),
                align=(bd.Align.CENTER, bd.Align.MAX, bd.Align.MIN),
            )
            base_solid = base_solid + lip_solid

        # 3. Rear-flush cylindrical boss (Ø30, depth 13 mm from Y=0)
        with bd.BuildPart() as bp_boss:
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.Locations((0.0, boss_h)):
                    bd.Circle(radius=r_col)
            bd.extrude(amount=boss_d)
        boss_solid = bp_boss.part

        part = base_solid + col_solid + boss_solid
        feature_log.append({
            "id": "upright_boss",
            "name": f"Upright & Cylindrical Boss (Ø{boss_od:g}, H={boss_h:g}, depth={boss_d:g} mm, 2×R{fillet_r:g})",
            "type": "boolean_union",
            "parameters": {"outer_diameter": boss_od, "boss_height": boss_h, "boss_depth": boss_d},
            "status": "ok",
        })

        # 4. Centered front triangular gusset rib (thickness rib_t, 60° slope from base top to column)
        rib_run = max(4.0, base_d - boss_d)
        rib_rise = min(boss_h - r_col - base_t - 1.0, rib_run * math.tan(math.radians(60.0)))
        if rib_t > 0.2 and rib_rise > 2.0:
            y_col_front = -(rear_recess + web_t)
            y_rib_tip = max(-base_d + 1.5, y_col_front - rib_run)
            with bd.BuildPart() as bp_rib2:
                with bd.BuildSketch(bd.Plane.YZ):
                    with bd.BuildLine():
                        bd.Polyline(
                            (y_col_front + 0.5, base_t - 0.5),
                            (y_rib_tip, base_t),
                            (y_col_front + 0.5, base_t + rib_rise),
                            (y_col_front + 0.5, base_t - 0.5),
                        )
                    bd.make_face()
                bd.extrude(amount=rib_t / 2.0, both=True)
            part = part + bp_rib2.part
            feature_log.append({
                "id": "center_rib",
                "name": f"Center Gusset Rib ({rib_t:g} mm, 60° slope)",
                "type": "extrude",
                "parameters": {"rib_thickness": rib_t, "angle_deg": 60},
                "status": "ok",
            })

        # 5. Cut Ø12 boss through-hole
        with bd.BuildPart() as bp_bh:
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.Locations((0.0, boss_h)):
                    bd.Circle(radius=boss_id / 2.0)
            bd.extrude(amount=boss_d + 6.0)
        part = part - bp_bh.part.moved(bd.Location((0, 3.0, 0)))

        # 6. Cut 2× Ø12 base mounting holes at ±hole_spacing/2
        for sx in (-hole_spacing / 2.0, hole_spacing / 2.0):
            hcyl = bd.Cylinder(radius=base_hd / 2.0, height=base_t + 6.0).moved(
                bd.Location((sx, -hole_y_from_rear, base_t / 2.0))
            )
            part = part - hcyl
        feature_log.append({
            "id": "base_holes",
            "name": f"2× Ø{base_hd:g} Base Holes (spacing={hole_spacing:g} mm) + Ø{boss_id:g} Boss Bore",
            "type": "hole",
            "parameters": {"base_hole_d": base_hd, "spacing": hole_spacing, "boss_hole_d": boss_id},
            "status": "ok",
        })

    elif spec.part_type == "revolved_housing":
        # Mathematical constraint guard: bore must NEVER exceed flange outer diameter!
        if spec.bore_rear_d >= spec.outer_diameter - 10 or spec.bore_mid_d >= spec.outer_diameter - 6:
            raise ValueError(
                f"Invalid housing geometry: bore diameter (Ø{spec.bore_rear_d:g} / Ø{spec.bore_mid_d:g}) "
                f"must be smaller than outer flange diameter (Ø{spec.outer_diameter:g} mm). "
                "Update OD or switch part type."
            )
        from app.services.revolved_housing_engine import build_revolved_housing
        part, _conf_map = build_revolved_housing(spec, feature_log)

    elif spec.part_type == "revolved_vessel":
        from app.services.revolved_vessel_engine import build_revolved_vessel
        part, _conf_map = build_revolved_vessel(spec, feature_log)

    elif spec.part_type == "custom_profile":
        # Genuine OpenCASCADE B-Rep extrusion of the actual extracted 2D drawing silhouette & inner holes!
        # Profile plane convention (feature_graph["profile_plane"], see
        # PROFILE_PLANE_AXES): polygon/hole coordinates are (u, v) face
        # coordinates, spec.length = u extent, spec.height = extrusion
        # depth along the plane normal.
        #   "XY" = top-view plate footprint in X-Y, thickness along Z
        #          (centred, matching plate_with_holes; holes along Z).
        #   "YZ" = side-view plate face in Y-Z, thickness along X
        #          (centred on X=0; holes along X), so CHECK_B compares
        #          the side crop against the Y-Z projection of the face
        #          and CHECK_A/C see the thickness strip.
        #   default "XZ" = front silhouette in X-Z, extrusion along -Y
        #          (L/U brackets, pillow block, clevis, stepped block,
        #          blind/AI front-profile extrusions).
        profile_plane = resolve_profile_plane(spec.feature_graph)
        prof_u_axis, prof_v_axis, prof_normal_axis = PROFILE_PLANE_AXES[profile_plane]
        prof_bd_plane = getattr(bd.Plane, profile_plane)
        poly_pts = spec.profile_polygon
        depth = float(spec.height) if spec.height > 0.5 else 25.0
        target_w = float(spec.length) if spec.length > 0.5 else 100.0
        if poly_pts and len(poly_pts) >= 3:
            xs = [float(p[0]) for p in poly_pts]
            ys = [float(p[1]) for p in poly_pts]
            cur_w = max(max(xs) - min(xs), 1e-3)
            # Re-scale dynamically whenever user edits Length (X) in Parametric Editor!
            scale = target_w / cur_w
            cx = (max(xs) + min(xs)) / 2.0
            cy = (max(ys) + min(ys)) / 2.0
            outer_scaled = [((float(p[0]) - cx) * scale, (float(p[1]) - cy) * scale) for p in poly_pts]
            _profile_failed = False
            try:
                with bd.BuildPart() as bp_prof:
                    with bd.BuildSketch(prof_bd_plane):
                        bd.Polygon(*outer_scaled, align=None)
                    bd.extrude(amount=depth)
                part = bp_prof.part
            except Exception as exc:
                # Degenerate/self-intersecting extracted silhouette:
                # never crash the conversion.  Placeholder box, flagged
                # fallback so VERIFIED stays blocked.
                logger.warning("Profile polygon extrude failed: %s", exc)
                part = bd.Box(L, W, H)
                _profile_failed = True
                feature_log.append({
                    "id": "profile_polygon_failed",
                    "name": "Profile polygon invalid — placeholder block",
                    "type": "extrude",
                    "parameters": {"length": L, "width": W, "height": H},
                    "status": "fallback",
                    "fallback_used": True,
                    "note": f"Silhouette polygon rejected by CAD kernel: {exc}",
                })
            if profile_plane in ("XY", "YZ"):
                # Plate planes are centred on the normal axis (XZ keeps
                # its legacy Y in [-depth, 0] front-profile frame).
                centre_off = [0.0, 0.0, 0.0]
                centre_off[prof_normal_axis] = -depth / 2.0
                part = part.moved(bd.Location(tuple(centre_off)))
            # Optional sheet-metal / bracket bend fillets along extrusion-axis
            # corners (explicitly dimensioned only!)
            bf = (spec.feature_graph or {}).get("bend_fillets")
            if isinstance(bf, dict):
                r_in = float(bf.get("inner_radius") or 0.0)
                r_out = float(bf.get("outer_radius") or 0.0)
                def _fillet_y_corners(shape: Any, pts_xz: List[List[float]], rad: float, tag: str) -> Any:
                    if rad <= 0.05 or not pts_xz:
                        return shape
                    # Match edges parallel to the extrusion (normal) axis
                    # whose profile-plane center lies within 0.6 mm of
                    # the target bend corner.
                    y_edges = []
                    for e in shape.edges():
                        try:
                            tang = e.tangent_at(0.5)
                            if abs((tang.X, tang.Y, tang.Z)[prof_normal_axis]) < 0.95:
                                continue
                            ec = e.bounding_box().center()
                            ec_uv = (float(ec.X), float(ec.Y), float(ec.Z))
                            for px, pz in pts_xz:
                                sx = (float(px) - cx) * scale
                                sz = (float(pz) - cy) * scale
                                if math.hypot(ec_uv[prof_u_axis] - sx,
                                              ec_uv[prof_v_axis] - sz) <= 0.6:
                                    y_edges.append(e)
                                    break
                        except Exception:
                            continue
                    if not y_edges:
                        return shape
                    try:
                        out_s = bd.fillet(y_edges, rad)
                        feature_log.append({
                            "id": f"bend_fillet_{tag}",
                            "name": f"Bend Fillet {tag} (R{rad:g} mm, {len(y_edges)} edge(s))",
                            "type": "fillet",
                            "parameters": {"radius": rad, "edge_count": len(y_edges)},
                            "status": "ok",
                        })
                        return out_s
                    except Exception as exc:
                        logger.warning("Bend fillet %s R%s skipped: %s", tag, rad, exc)
                        return shape

                part = _fillet_y_corners(part, bf.get("inner_pts") or [], r_in, "inner")
                part = _fillet_y_corners(part, bf.get("outer_pts") or [], r_out, "outer")
            feature_log.append({
                "id": "profile_extrude",
                "name": f"Drawing Silhouette Extrude ({len(outer_scaled)} pts, W={target_w:g}, D={depth:g} mm)",
                "type": "extrude",
                "parameters": {"width": target_w, "depth": depth, "vertices": len(outer_scaled),
                               "profile_plane": profile_plane},
                "status": "fallback" if _profile_failed else "ok",
                **({"fallback_used": True} if _profile_failed else {}),
            })
            # Cut detected inner holes/slots (through the extrusion axis)
            holes_cut = 0
            for idx_h, h_pts in enumerate(
                    [] if _profile_failed else spec.profile_holes):
                if len(h_pts) < 3:
                    continue
                h_scaled = [((float(p[0]) - cx) * scale, (float(p[1]) - cy) * scale) for p in h_pts]
                try:
                    with bd.BuildPart() as bp_h:
                        with bd.BuildSketch(prof_bd_plane):
                            bd.Polygon(*h_scaled, align=None)
                        bd.extrude(amount=depth + 4.0)
                    # Cutter spans the centred plate (XY/YZ) or the
                    # legacy XZ frame (solid Y in [-depth, 0], cutter
                    # extrudes toward -Y from Y=+2).
                    cutter_off = [0.0, 0.0, 0.0]
                    cutter_off[prof_normal_axis] = (
                        -depth / 2.0 - 2.0 if profile_plane in ("XY", "YZ")
                        else 2.0)
                    part = part - bp_h.part.moved(
                        bd.Location(tuple(cutter_off)))
                    holes_cut += 1
                except Exception as exc:
                    logger.warning("Profile hole %d skipped: %s", idx_h, exc)
            if holes_cut:
                feature_log.append({
                    "id": "profile_holes",
                    "name": f"{holes_cut}× Inner Cavity / Hole Cuts (from drawing)",
                    "type": "hole",
                    "parameters": {"count": holes_cut},
                    "status": "ok",
                })
        else:
            # Fallback if no polygon was stored yet (same plane frame:
            # face L×W, thickness H along the normal; XZ legacy box).
            if profile_plane == "YZ":
                part = bd.Box(H, L, W)
            elif profile_plane == "XY":
                part = bd.Box(L, W, H)
            else:
                part = bd.Box(L, W, H)
            feature_log.append({
                "id": "profile_fallback",
                "name": f"Base Block ({L:g}×{W:g}×{H:g} mm — no contour extracted)",
                "type": "extrude",
                "parameters": {"length": L, "width": W, "height": H},
                "status": "warning",
            })

    elif spec.part_type == "multiview_feature_graph":
        part = _build_multiview_feature_graph(spec, feature_log)

    elif spec.part_type == "custom_script":
        from app.services.ai_cad_coder import execute_cad_script
        part, script_log, merged = execute_cad_script(
            spec.cad_script or "",
            spec.script_params or None,
        )
        feature_log.extend(script_log)
        if merged:
            spec.script_params = merged

    elif spec.part_type == "stepped_block":
        base = bd.Box(L, W, H, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        sh = float(spec.step_height) if spec.step_height > 0 else H * 0.8
        sl = max(2.0, min(float(spec.step_length) if spec.step_length > 0 else L * 0.45, L - 1.0))
        step = bd.Box(sl, W, sh, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.MIN)).moved(
            bd.Location((-L / 2.0, 0, H))
        )
        part = base + step
        feature_log.append({
            "id": "step_base",
            "name": f"Base Block ({L:g}×{W:g}×{H:g} mm)",
            "type": "extrude",
            "parameters": {"length": L, "width": W, "height": H},
            "status": "ok",
        })
        feature_log.append({
            "id": "step_upper",
            "name": f"Upper Step ({sl:g}×{W:g}×{sh:g} mm)",
            "type": "boolean_union",
            "parameters": {"step_length": sl, "step_height": sh},
            "status": "ok",
        })
    else:
        part = bd.Box(L, W, H)

    # Apply fillet and chamfer only for generic templates (specialized/custom brackets apply geometry natively)
    if spec.part_type not in ("slotted_rib_bracket", "flanged_boss_bracket", "revolved_housing", "revolved_vessel", "custom_profile", "custom_script", "multiview_feature_graph"):
        if spec.fillet_radius > 0:
            # Plate corner fillets run along the plate normal axis.
            part = _safe_fillet(
                part, float(spec.fillet_radius), feature_log,
                axis="XYZ"[plate_normal_axis] if plate_oriented else "Z")

        if spec.chamfer_size > 0:
            part = _safe_chamfer(part, float(spec.chamfer_size), feature_log)

    # Apply pattern holes ONLY for generic templates (specialized CAD engines build their own exact holes!)
    bb = part.bounding_box()
    z_min, z_max = bb.min.Z, bb.max.Z
    part_total_h = max(0.5, z_max - z_min)
    # Oriented plate: features are (u, v) face coords, thickness H
    # along the normal, plate centred on the normal axis.
    plate_span = H if plate_oriented else part_total_h

    def _plate_center(u: float, v: float,
                      normal_coord: float) -> Tuple[float, float, float]:
        coords = [0.0, 0.0, 0.0]
        coords[plate_u_axis] = u
        coords[plate_v_axis] = v
        coords[plate_normal_axis] = normal_coord
        return (coords[0], coords[1], coords[2])

    if spec.part_type not in ("slotted_rib_bracket", "flanged_boss_bracket", "revolved_housing", "revolved_vessel", "custom_profile", "custom_script", "multiview_feature_graph") and spec.hole_pattern_type != "none" and spec.hole_pattern_count > 0:
        hd = float(spec.hole_pattern_diameter)
        cut_h = plate_span + 4.0
        hole_pts: List[Tuple[float, float]] = []

        if spec.hole_pattern_type == "corners":
            mx = min(float(spec.hole_margin), L * 0.35)
            my = min(float(spec.hole_margin), W * 0.35)
            hole_pts = [
                (-L / 2.0 + mx, -W / 2.0 + my),
                (L / 2.0 - mx, -W / 2.0 + my),
                (L / 2.0 - mx, W / 2.0 - my),
                (-L / 2.0 + mx, W / 2.0 - my),
            ]
        elif spec.hole_pattern_type == "linear":
            n = max(1, int(spec.hole_pattern_count))
            span = max(0.0, L - 2 * float(spec.hole_margin))
            if n == 1:
                hole_pts = [(0.0, 0.0)]
            else:
                for i in range(n):
                    hole_pts.append((-span / 2.0 + span * i / (n - 1), 0.0))
        elif spec.hole_pattern_type == "circular":
            n = max(1, int(spec.hole_pattern_count))
            r_pcd = float(spec.hole_pattern_pcd) / 2.0
            for i in range(n):
                ang = 2.0 * math.pi * i / n
                hole_pts.append((r_pcd * math.cos(ang), r_pcd * math.sin(ang)))

        cut_ok = 0
        cut_failed: List[str] = []
        for hx, hy in hole_pts:
            if plate_oriented:
                cyl = _axis_cylinder(bd, hd / 2.0, cut_h,
                                     _plate_center(hx, hy, 0.0),
                                     plate_normal_axis)
            else:
                cyl = bd.Cylinder(radius=hd / 2.0, height=cut_h).moved(
                    bd.Location((hx, hy, (z_min + z_max) / 2.0))
                )
            try:
                part = part - cyl
                cut_ok += 1
            except Exception as exc:
                logger.warning("Pattern hole cut failed at (%s, %s): %s", hx, hy, exc)
                cut_failed.append(f"({hx:.1f},{hy:.1f}): {exc}")

        if cut_failed:
            feature_log.append({
                "id": "hole_pattern_failed",
                "name": f"FAILED {len(cut_failed)}/{len(hole_pts)}× Ø{hd:g} mm ({spec.hole_pattern_type} pattern)",
                "type": "pattern_hole",
                "parameters": {"count_ok": cut_ok, "count_failed": len(cut_failed), "diameter": hd},
                "status": "failed",
                "error": "; ".join(cut_failed[:3]),
            })
        elif cut_ok:
            feature_log.append({
                "id": "hole_pattern",
                "name": f"{cut_ok}× Ø{hd:g} mm ({spec.hole_pattern_type} pattern)",
                "type": "pattern_hole",
                "parameters": {
                    "count": cut_ok,
                    "diameter": hd,
                    "pattern_type": spec.hole_pattern_type,
                },
                "status": "ok",
            })

    _SPECIALIZED = ("slotted_rib_bracket", "flanged_boss_bracket", "revolved_housing", "revolved_vessel", "custom_profile", "custom_script", "multiview_feature_graph")

    # Apply explicit template holes (specialized engines define their own geometry; post-gen cuts use spec.operations)
    for idx, hole in enumerate([] if spec.part_type in _SPECIALIZED else spec.holes):
        hd = float(hole.diameter)
        # Treat any hole whose depth meets/exceeds part thickness as a true through-cut (never leave a 0.5 mm bottom skin!)
        is_thru_cut = (not hole.depth) or (float(hole.depth) >= plate_span - 0.05)
        depth = (plate_span + 4.0) if is_thru_cut else float(hole.depth)
        if plate_oriented:
            # Blind holes enter from the +normal face.
            n_center = 0.0 if is_thru_cut else (plate_span / 2.0 - depth / 2.0 + 0.5)
            cyl = _axis_cylinder(bd, hd / 2.0, depth,
                                 _plate_center(float(hole.x), float(hole.y),
                                               n_center),
                                 plate_normal_axis)
        else:
            z_center = (z_min + z_max) / 2.0 if is_thru_cut else (z_max - depth / 2.0 + 0.5)
            cyl = bd.Cylinder(radius=hd / 2.0, height=depth).moved(bd.Location((float(hole.x), float(hole.y), z_center)))
        try:
            part = part - cyl
            feature_log.append({
                "id": hole.id or f"hole_{idx}",
                "name": f"{hole.label} (Ø{hd:g} mm)",
                "type": "hole",
                "parameters": {"x": hole.x, "y": hole.y, "diameter": hd, "depth": hole.depth},
                "status": "ok",
            })
        except Exception as exc:
            logger.warning("Explicit hole %s failed: %s", hole.id, exc)
            feature_log.append({
                "id": hole.id or f"hole_{idx}",
                "name": f"FAILED {hole.label} (Ø{hd:g} mm)",
                "type": "hole",
                "parameters": {"x": hole.x, "y": hole.y, "diameter": hd, "depth": hole.depth},
                "status": "failed",
                "error": str(exc),
            })

    # Apply explicit template slots
    for idx, slot in enumerate([] if spec.part_type in _SPECIALIZED else spec.slots):
        sl = max(float(slot.length), float(slot.width) + 0.2)
        sw = float(slot.width)
        depth = float(slot.depth) if slot.depth else plate_span + 4.0
        try:
            with bd.BuildPart() as sp:
                with bd.BuildSketch(
                        getattr(bd.Plane, plate_plane)
                        if plate_oriented else bd.Plane.XY):
                    bd.SlotOverall(sl, sw)
                bd.extrude(amount=depth, both=True)
            if plate_oriented:
                n_center = ((plate_span / 2.0 - depth / 2.0 + 0.5)
                            if slot.depth else 0.0)
                cutter = sp.part.moved(bd.Location(_plate_center(
                    float(slot.x), float(slot.y), n_center)))
            else:
                z_center = (z_max - depth / 2.0 + 0.5) if slot.depth else (z_min + z_max) / 2.0
                cutter = sp.part.moved(bd.Location((float(slot.x), float(slot.y), z_center)))
            part = part - cutter
            feature_log.append({
                "id": slot.id or f"slot_{idx}",
                "name": f"{slot.label} ({sl:g}×{sw:g} mm)",
                "type": "slot",
                "parameters": {"x": slot.x, "y": slot.y, "length": sl, "width": sw},
                "status": "ok",
            })
        except Exception as exc:
            logger.warning("Slot cut %s failed: %s", slot.id, exc)
            feature_log.append({
                "id": slot.id or f"slot_{idx}",
                "name": f"FAILED {slot.label} ({sl:g}×{sw:g} mm)",
                "type": "slot",
                "parameters": {"x": slot.x, "y": slot.y, "length": sl, "width": sw},
                "status": "failed",
                "error": str(exc),
            })

    # Optional mirror
    if spec.mirror_x:
        try:
            mirrored = bd.mirror(part, about=bd.Plane.YZ)
            part = part + mirrored
            feature_log.append({
                "id": "mirror_x",
                "name": "Mirror across YZ Plane",
                "type": "mirror",
                "parameters": {"plane": "YZ"},
                "status": "ok",
            })
        except Exception as exc:
            logger.warning("Mirror X failed: %s", exc)
            feature_log.append({
                "id": "mirror_x",
                "name": "FAILED Mirror across YZ Plane",
                "type": "mirror",
                "parameters": {"plane": "YZ"},
                "status": "failed",
                "error": str(exc),
            })

    if spec.mirror_y:
        try:
            mirrored = bd.mirror(part, about=bd.Plane.XZ)
            part = part + mirrored
            feature_log.append({
                "id": "mirror_y",
                "name": "Mirror across XZ Plane",
                "type": "mirror",
                "parameters": {"plane": "XZ"},
                "status": "ok",
            })
        except Exception as exc:
            logger.warning("Mirror Y failed: %s", exc)
            feature_log.append({
                "id": "mirror_y",
                "name": "FAILED Mirror across XZ Plane",
                "type": "mirror",
                "parameters": {"plane": "XZ"},
                "status": "failed",
                "error": str(exc),
            })

    # Apply user-created parametric SolidWorks-style feature stack (sketches, bosses, cuts, revolves, holes, fillets, patterns, transforms)
    if getattr(spec, "operations", None):
        from app.services.feature_operations import apply_operations
        part = apply_operations(part, spec.operations, feature_log)

    return part, feature_log


def tessellate_solid(shape: Any, linear_deflection: float = 0.25) -> Dict[str, Any]:
    """Tessellate an OpenCASCADE B-Rep solid per face (with selectable topology metadata) for Three.js."""
    topology: Dict[str, Any] = {"faces": [], "edges": [], "vertices": []}
    face_tri_ids: List[int] = []
    flat_verts: List[float] = []
    flat_indices: List[int] = []
    edge_segments: List[float] = []
    vert_count = 0
    tri_count = 0

    try:
        from app.services.feature_operations import extract_brep_topology_mesh
        topo_mesh = extract_brep_topology_mesh(shape, linear_deflection=linear_deflection)
        if topo_mesh["triangle_count"] > 0:
            flat_verts = topo_mesh["vertices"]
            flat_indices = topo_mesh["indices"]
            edge_segments = topo_mesh["edges"]
            face_tri_ids = topo_mesh["face_tri_ids"]
            vert_count = topo_mesh["vertex_count"]
            tri_count = topo_mesh["triangle_count"]
            topology = topo_mesh["topology"]
    except Exception as exc:
        logger.warning("Per-face topology tessellation fallback: %s", exc)

    if tri_count == 0:
        vertices, triangles = shape.tessellate(tolerance=linear_deflection, angular_tolerance=0.2)
        for v in vertices:
            flat_verts.extend([round(float(v.X), 4), round(float(v.Y), 4), round(float(v.Z), 4)])
        for tri in triangles:
            flat_indices.extend([int(tri[0]), int(tri[1]), int(tri[2])])
        vert_count = len(vertices)
        tri_count = len(triangles)
        try:
            for edge in shape.edges():
                n_pts = 2 if edge.geom_type.name == "LINE" else 20
                try:
                    pts = [edge.position_at(i / n_pts) for i in range(n_pts + 1)]
                    for i in range(len(pts) - 1):
                        p0, p1 = pts[i], pts[i + 1]
                        edge_segments.extend([
                            round(float(p0.X), 3), round(float(p0.Y), 3), round(float(p0.Z), 3),
                            round(float(p1.X), 3), round(float(p1.Y), 3), round(float(p1.Z), 3),
                        ])
                except Exception:
                    continue
        except Exception as exc:
            logger.debug("Single-solid check skipped: %s", exc)

    bb = shape.bounding_box()
    volume = float(getattr(shape, "volume", 0.0) or 0.0)
    area = float(getattr(shape, "area", 0.0) or 0.0)
    is_valid = bool(shape.is_valid()) if callable(getattr(shape, "is_valid", None)) else bool(getattr(shape, "is_valid", True))

    return {
        "mesh": {
            "vertices": flat_verts,
            "indices": flat_indices,
            "edges": edge_segments,
            "face_tri_ids": face_tri_ids,
            "vertex_count": vert_count,
            "triangle_count": tri_count,
            "edge_segment_count": len(edge_segments) // 6,
            "topology": topology,
        },
        "properties": {
            "is_valid_solid": is_valid,
            "volume_mm3": round(volume, 2),
            "surface_area_mm2": round(area, 2),
            "mass_properties": compute_mass_properties(volume),
            "bounding_box": {
                "min_x": round(float(bb.min.X), 3),
                "min_y": round(float(bb.min.Y), 3),
                "min_z": round(float(bb.min.Z), 3),
                "max_x": round(float(bb.max.X), 3),
                "max_y": round(float(bb.max.Y), 3),
                "max_z": round(float(bb.max.Z), 3),
                "size_x": round(float(bb.size.X), 3),
                "size_y": round(float(bb.size.Y), 3),
                "size_z": round(float(bb.size.Z), 3),
            },
            "face_count": len(shape.faces()),
            "edge_count": len(shape.edges()),
            "vertex_count": len(shape.vertices()),
        },
    }


def generate_cad_result(spec: ParametricModelSpec) -> Tuple[Any, Dict[str, Any]]:
    """Build genuine solid, validate it, tessellate it, and return full CAD metadata."""
    part, feature_log = build_solid_part(spec)
    tess = tessellate_solid(part)
    result = {
        "kernel": "build123d / OpenCASCADE (OCP)",
        "part_name": spec.part_name,
        "part_type": spec.part_type,
        "feature_tree": feature_log,
        "mesh": tess["mesh"],
        "properties": tess["properties"],
    }
    return part, result


def export_solid_file(part: Any, fmt: str, out_path: Path) -> None:
    """Export an OpenCASCADE solid to STEP, IGES, or STL."""
    import build123d as bd

    fmt = fmt.lower()
    if fmt in ("step", "stp"):
        bd.export_step(part, str(out_path))
    elif fmt in ("iges", "igs"):
        from OCP.IGESControl import IGESControl_Controller, IGESControl_Writer
        from OCP.Interface import Interface_Static

        IGESControl_Controller.Init_s()
        Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
        writer = IGESControl_Writer("MM", 0)
        writer.AddShape(part.wrapped)
        writer.ComputeModel()
        ok = writer.Write(str(out_path))
        if not ok:
            raise RuntimeError("OpenCASCADE IGESControl_Writer failed to write IGES file.")
    elif fmt == "stl":
        bd.export_stl(part, str(out_path), tolerance=0.1, angular_tolerance=0.2)
    elif fmt == "dxf":
        _export_orthographic_dxf(part, out_path)
    else:
        raise ValueError(f"Unsupported CAD export format: {fmt}")


def _export_orthographic_dxf(part: Any, out_path: Path) -> None:
    """Export genuine 1:1 mm 2D orthographic CAD drawing (Front / Top / Side) via OpenCASCADE HLR + ezdxf."""
    import ezdxf
    import numpy as np
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepLib import BRepLib
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()
    doc.layers.add("VISIBLE", color=7)
    doc.layers.add("LABELS", color=4)

    bb = part.bounding_box()
    sx, sy, sz = float(bb.size.X), float(bb.size.Y), float(bb.size.Z)
    gap = max(25.0, max(sx, sy, sz) * 0.30)

    # Third-angle orthographic sheet layout (1:1 mm)
    views = [
        ("FRONT VIEW (X-Z)", (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), 0.0, 0.0, False),
        ("TOP VIEW (X-Y)", (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 0.0, max(sz, 20.0) + gap, False),
        ("SIDE VIEW (Y-Z)", (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), max(sx, 20.0) + gap, 0.0, False),
    ]

    for label, vdir, xdir, ox, oy, flip_v in views:
        hlr = HLRBRep_Algo()
        hlr.Add(part.wrapped)
        hlr.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*vdir), gp_Dir(*xdir))))
        hlr.Update()
        hlr.Hide()
        hls = HLRBRep_HLRToShape(hlr)
        min_x, max_y = 1e9, -1e9
        for comp in (hls.VCompound(), hls.OutLineVCompound()):
            if comp is None or comp.IsNull():
                continue
            exp = TopExp_Explorer(comp, TopAbs_EDGE)
            while exp.More():
                e = TopoDS.Edge_s(exp.Current())
                try:
                    BRepLib.BuildCurve3d_s(e)
                    cur = BRepAdaptor_Curve(e)
                    u0, u1 = cur.FirstParameter(), cur.LastParameter()
                    n_pts = 2 if cur.GetType().name == "GeomAbs_Line" else 24
                    pts = []
                    for u in np.linspace(u0, u1, n_pts):
                        p = cur.Value(float(u))
                        px = ox + float(p.X())
                        py = oy + (-float(p.Y()) if flip_v else float(p.Y()))
                        pts.append((px, py))
                        min_x = min(min_x, px)
                        max_y = max(max_y, py)
                    if len(pts) >= 2:
                        msp.add_lwpolyline(pts, dxfattribs={"layer": "VISIBLE"})
                except Exception as exc:
                    logger.debug("DXF edge projection skipped: %s", exc)
                exp.Next()
        if min_x < 1e8:
            msp.add_text(label, dxfattribs={"layer": "LABELS", "height": max(3.5, max(sx, sy, sz) * 0.035)}).set_placement(
                (min_x, max_y + 6.0)
            )

    doc.saveas(str(out_path))
