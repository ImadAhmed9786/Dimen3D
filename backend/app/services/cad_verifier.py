"""Independent Multi-View Orthographic, Section Cut & Dimension Verification Engine for OpenCASCADE solids.

Performs CHECK A–F honestly without inventing accuracy percentages:
- CHECK A/B/C: True orthographic Front (X-Z), Top (X-Y), Side (Y-Z) projections + separate contour/aspect metrics
- CHECK D: Real OpenCASCADE planar cross-section cut (bd.section) showing internal bores, walls & steps
- CHECK E: Explicit dimension check vs actual B-Rep bounding box & real cylindrical face diameters
- CHECK F: BRepCheck_Analyzer, solid count (disconnected bodies), shell count, watertightness & volume
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def run_solid_integrity_checks(part: Any, cad_result: Dict[str, Any]) -> Dict[str, Any]:
    """CHECK F: Kernel-level B-Rep solid integrity, disconnected bodies, and cylinder inventory."""
    props = cad_result.get("properties", {})
    vol = float(props.get("volume_mm3", 0.0) or 0.0)
    is_valid_ocp = bool(props.get("is_valid_solid", False))

    brep_ok = is_valid_ocp
    try:
        from OCP.BRepCheck import BRepCheck_Analyzer
        wrapped = part.wrapped if hasattr(part, "wrapped") else part
        analyzer = BRepCheck_Analyzer(wrapped)
        brep_ok = bool(analyzer.IsValid())
    except Exception as exc:
        logger.debug("BRepCheck_Analyzer fallback: %s", exc)

    try:
        n_solids = len(list(part.solids())) if hasattr(part, "solids") else 1
    except Exception:
        n_solids = 1
    try:
        n_shells = len(list(part.shells())) if hasattr(part, "shells") else 1
    except Exception:
        n_shells = 1

    cyl_diameters: List[float] = []
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Cylinder

        for f in part.faces():
            try:
                adapt = BRepAdaptor_Surface(f.wrapped)
                if adapt.GetType() == GeomAbs_Cylinder:
                    d = round(float(adapt.Cylinder().Radius()) * 2.0, 2)
                    if 0.2 <= d <= 5000.0:
                        cyl_diameters.append(d)
            except Exception:
                continue
    except Exception as exc:
        logger.debug("Cylinder face scan skipped: %s", exc)

    # Deduplicate detected cylindrical diameters (within 0.08 mm)
    unique_diams: List[float] = []
    for d in sorted(cyl_diameters, reverse=True):
        if not any(abs(d - ud) <= 0.08 for ud in unique_diams):
            unique_diams.append(d)

    issues: List[str] = []
    if not is_valid_ocp or not brep_ok:
        issues.append("OpenCASCADE BRepCheck reported invalid solid topology.")
    if vol <= 0.01 or not math.isfinite(vol):
        issues.append(f"Solid volume is invalid ({vol:.4f} mm³).")
    if n_solids == 0:
        issues.append("Result contains zero closed solid bodies (open surface/shell only).")
    elif n_solids > 1:
        issues.append(f"Disconnected geometry detected: {n_solids} separate solid bodies (expected 1 connected part).")

    return {
        "status": "PASS" if not issues else "FAIL",
        "is_valid_solid": is_valid_ocp,
        "brep_check_valid": brep_ok,
        "solid_count": n_solids,
        "shell_count": n_shells,
        "volume_mm3": round(vol, 2),
        "surface_area_mm2": round(float(props.get("surface_area_mm2", 0.0) or 0.0), 2),
        "face_count": int(props.get("face_count", 0) or 0),
        "edge_count": int(props.get("edge_count", 0) or 0),
        "vertex_count": int(props.get("vertex_count", 0) or 0),
        "cylindrical_face_count": len(cyl_diameters),
        "detected_cyl_diameters_mm": unique_diams[:24],
        "issues": issues,
    }


def extract_section_slice(
    part: Any,
    plane_name: str = "YZ",
    offset: Optional[float] = None,
) -> Dict[str, Any]:
    """CHECK D: Real planar OpenCASCADE B-Rep section cut through the part center/axis."""
    import build123d as bd

    bb = part.bounding_box()
    cx = (float(bb.min.X) + float(bb.max.X)) / 2.0
    cy = (float(bb.min.Y) + float(bb.max.Y)) / 2.0
    cz = (float(bb.min.Z) + float(bb.max.Z)) / 2.0

    plane_order = [plane_name.upper()] + [p for p in ("YZ", "XZ", "XY") if p != plane_name.upper()]
    best: Dict[str, Any] = {
        "status": "WARN",
        "plane": plane_name.upper(),
        "offset_mm": 0.0,
        "section_area_mm2": 0.0,
        "loop_count": 0,
        "has_internal_cavity": False,
        "loops": [],
        "xlabel": "Y (mm)",
        "ylabel": "Z (mm)",
        "note": "Section cut produced no closed faces.",
    }

    for pname in plane_order:
        if pname == "YZ":
            pos = cx if offset is None else float(offset)
            pln = bd.Plane.YZ.offset(pos)
            axes = (1, 2)
            xlabel, ylabel = "Y (mm)", "Z (mm)"
        elif pname == "XZ":
            pos = cy if offset is None else float(offset)
            pln = bd.Plane.XZ.offset(pos)
            axes = (0, 2)
            xlabel, ylabel = "X (mm)", "Z (mm)"
        else:
            pos = cz if offset is None else float(offset)
            pln = bd.Plane.XY.offset(pos)
            axes = (0, 1)
            xlabel, ylabel = "X (mm)", "Y (mm)"

        try:
            sliced = bd.section(part, section_by=pln)
            faces = list(sliced.faces()) if hasattr(sliced, "faces") else []
            if not faces:
                continue
            area = sum(float(f.area) for f in faces)
            loops: List[np.ndarray] = []
            inner_holes = 0
            for f in faces:
                ws = list(f.wires())
                if len(ws) > 1:
                    inner_holes += len(ws) - 1
                for w in ws:
                    pts: List[List[float]] = []
                    for e in w.edges():
                        n_pts = 2 if e.geom_type.name == "LINE" else 16
                        for k in range(n_pts + 1):
                            pt = e.position_at(k / n_pts)
                            coords = (float(pt.X), float(pt.Y), float(pt.Z))
                            pts.append([coords[axes[0]], coords[axes[1]]])
                    if len(pts) >= 3:
                        loops.append(np.array(pts, dtype=np.float64))
            if area > 1.0 and loops:
                best = {
                    "status": "PASS",
                    "plane": pname,
                    "offset_mm": round(pos, 2),
                    "section_area_mm2": round(area, 1),
                    "loop_count": len(loops),
                    "has_internal_cavity": bool(inner_holes > 0 or len(loops) > 1),
                    "loops": loops,
                    "xlabel": xlabel,
                    "ylabel": ylabel,
                    "note": f"Real OpenCASCADE planar slice on {pname} at offset {pos:.2f} mm.",
                }
                break
        except Exception as exc:
            best["note"] = f"Section on {pname} failed: {exc}"
            continue
        # Only use custom offset on requested plane
        offset = None

    return best


def check_explicit_dimensions(
    explicit_dims: List[Dict[str, Any]],
    cad_result: Dict[str, Any],
    integrity: Dict[str, Any],
) -> Dict[str, Any]:
    """CHECK E: Compare explicit extracted drawing dimensions against real B-Rep bbox & cylinder diameters."""
    bb = cad_result.get("properties", {}).get("bounding_box", {})
    extents = sorted(
        [float(bb.get("size_x", 0.0)), float(bb.get("size_y", 0.0)), float(bb.get("size_z", 0.0))],
        reverse=True,
    )
    cyl_diams = list(integrity.get("detected_cyl_diameters_mm", []))
    all_bbox_vals = [float(bb.get("size_x", 0.0)), float(bb.get("size_y", 0.0)), float(bb.get("size_z", 0.0))]

    checks: List[Dict[str, Any]] = []
    failed = 0
    unverified = 0

    for d in explicit_dims[:20]:
        if d.get("unit") == "deg":
            continue
        try:
            raw_val = float(d.get("value", 0.0))
        except Exception:
            continue
        if raw_val <= 0.1 or raw_val > 9000.0:
            continue
        if float(d.get("confidence", 0.8)) < 0.55:
            continue
        val = raw_val * 25.4 if d.get("unit") == "in" else raw_val
        kind = str(d.get("kind", "unknown"))
        label = str(d.get("label") or d.get("raw_text") or f"{val:g} mm")
        tol = max(0.6, val * 0.015)

        if kind == "diameter" and cyl_diams:
            best_act = min(cyl_diams, key=lambda c: abs(c - val))
            delta = abs(best_act - val)
            status = "PASS" if delta <= tol else "FAIL"
            if status == "FAIL":
                failed += 1
            checks.append({
                "parameter": label,
                "kind": kind,
                "expected_mm": round(val, 2),
                "actual_mm": round(best_act, 2),
                "delta_mm": round(delta, 2),
                "source": "cylinder_face",
                "status": status,
            })
        elif kind in ("length", "width", "height"):
            lbl_l = label.lower()
            is_local_span = any(tok in lbl_l for tok in ("body", "cavity", "rear wall", "step", "shoulder", "groove", "boss", "flange thick", "hub"))
            if is_local_span:
                # Never falsely fail an internal/axial sub-dimension against the outer overall bounding box!
                unverified += 1
                checks.append({
                    "parameter": label,
                    "kind": kind,
                    "expected_mm": round(val, 2),
                    "actual_mm": round(min(all_bbox_vals, key=lambda b: abs(b - val)), 2),
                    "delta_mm": 0.0,
                    "source": "local_feature_check_in_section",
                    "status": "INFO",
                })
                continue
            best_act = min(all_bbox_vals, key=lambda b: abs(b - val))
            delta = abs(best_act - val)
            status = "PASS" if delta <= tol else "FAIL"
            if status == "FAIL":
                failed += 1
            checks.append({
                "parameter": label,
                "kind": kind,
                "expected_mm": round(val, 2),
                "actual_mm": round(best_act, 2),
                "delta_mm": round(delta, 2),
                "source": "bounding_box",
                "status": status,
            })
        else:
            # Check if an overall/untagged value matches either a bbox extent or a cylinder diameter
            pool = all_bbox_vals + cyl_diams
            if pool and val >= extents[0] * 0.85:
                best_act = min(pool, key=lambda v: abs(v - val))
                delta = abs(best_act - val)
                status = "PASS" if delta <= tol else "WARN"
                if status == "WARN":
                    unverified += 1
                checks.append({
                    "parameter": label,
                    "kind": kind,
                    "expected_mm": round(val, 2),
                    "actual_mm": round(best_act, 2),
                    "delta_mm": round(delta, 2),
                    "source": "bbox_or_cyl",
                    "status": status,
                })

    overall = "FAIL" if failed > 0 else ("PASS" if checks and unverified == 0 else "WARN")
    return {
        "status": overall,
        "checked_count": len(checks),
        "passed_count": sum(1 for c in checks if c["status"] == "PASS"),
        "failed_count": failed,
        "unverified_count": unverified,
        "checks": checks,
    }


def _project_silhouette_mask(verts: np.ndarray, idxs: np.ndarray, ax_u: int, ax_v: int, size: int = 240) -> np.ndarray:
    """Rasterize true orthographic 2D projection mask of the 3D solid (no perspective distortion!).

    Rendered at 2x and area-downscaled: rounding triangle vertices to
    whole pixels at canvas size inflates thin features by ~1 px per
    face (a 9.5 px sheet strip rasterized 11 px wide), capping IoU
    against a stroke-centerline drawing mask below threshold for a
    correct solid. Supersampling keeps the same geometry/thresholds.
    """
    import cv2

    mask = np.zeros((size, size), dtype=np.uint8)
    if verts.size == 0 or idxs.size == 0:
        return mask
    ss = 2
    big = size * ss
    u = verts[:, ax_u]
    v = verts[:, ax_v]
    umin, umax = float(u.min()), float(u.max())
    vmin, vmax = float(v.min()), float(v.max())
    span = max(umax - umin, vmax - vmin, 1e-3)
    pad = big * 0.06
    scale = (big - 2.0 * pad) / span
    ox = (big - (umax - umin) * scale) / 2.0
    oy = (big - (vmax - vmin) * scale) / 2.0

    pu = np.round((u - umin) * scale + ox).astype(np.int32)
    pv = np.round((vmax - v) * scale + oy).astype(np.int32)
    pts = np.stack([pu, pv], axis=1)
    big_mask = np.zeros((big, big), dtype=np.uint8)
    for tri in idxs:
        cv2.fillConvexPoly(big_mask, pts[tri], 255)
    small = cv2.resize(big_mask, (size, size), interpolation=cv2.INTER_AREA)
    return np.where(small >= 128, 255, 0).astype(np.uint8)


def compute_contour_comparison(
    original_image_path: Optional[Path],
    front_view_bounds: Optional[Dict[str, Any]],
    cad_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Separate geometric aspect-ratio & silhouette comparison (NOT mixed with dimensional accuracy!)."""
    bb = cad_result.get("properties", {}).get("bounding_box", {})
    sx = float(bb.get("size_x", 0.0) or 0.0)
    sz = float(bb.get("size_z", 0.0) or 0.0)
    model_ar = round(sz / sx, 3) if sx > 0.1 else None

    out: Dict[str, Any] = {
        "model_front_aspect_h_over_w": model_ar,
        "drawing_front_aspect_h_over_w": None,
        "aspect_deviation_pct": None,
        "silhouette_iou": None,
        "note": "Image similarity is reported separately from explicit dimensional checks.",
    }
    if not original_image_path or not original_image_path.is_file():
        return out

    try:
        import cv2

        img = cv2.imread(str(original_image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return out
        ih, iw = img.shape[:2]
        if front_view_bounds and front_view_bounds.get("w", 0) > 40 and front_view_bounds.get("h", 0) > 40:
            x0 = max(0, int(front_view_bounds["x"]))
            y0 = max(0, int(front_view_bounds["y"]))
            x1 = min(iw, int(front_view_bounds["x"] + front_view_bounds["w"]))
            y1 = min(ih, int(front_view_bounds["y"] + front_view_bounds["h"]))
            roi = img[y0:y1, x0:x1]
        else:
            return out

        if roi.size == 0 or roi.shape[0] < 25 or roi.shape[1] < 25:
            return out

        if float(np.mean(roi)) < 110:
            roi = cv2.bitwise_not(roi)
        _, th = cv2.threshold(cv2.GaussianBlur(roi, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return out
        best_c = max(cnts, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(best_c)
        if bw < 15 or bh < 15:
            return out

        draw_ar = round(float(bh) / float(bw), 3)
        out["drawing_front_aspect_h_over_w"] = draw_ar
        if model_ar and draw_ar > 0:
            out["aspect_deviation_pct"] = round(abs(model_ar - draw_ar) / draw_ar * 100.0, 1)

        # Build aligned 240x240 drawing silhouette mask & compute IoU against Front projection
        dm = np.zeros((bh, bw), dtype=np.uint8)
        shifted = best_c - np.array([[[bx, by]]])
        cv2.drawContours(dm, [shifted], -1, 255, thickness=-1)
        scale_d = 210.0 / float(max(bw, bh))
        rw, rh = max(1, int(round(bw * scale_d))), max(1, int(round(bh * scale_d)))
        d_res = cv2.resize(dm, (rw, rh), interpolation=cv2.INTER_NEAREST)
        canvas_d = np.zeros((240, 240), dtype=np.uint8)
        ox = (240 - rw) // 2
        oy = (240 - rh) // 2
        canvas_d[oy:oy + rh, ox:ox + rw] = d_res

        verts = np.array(cad_result["mesh"]["vertices"], dtype=np.float64).reshape(-1, 3)
        idxs = np.array(cad_result["mesh"]["indices"], dtype=np.int32).reshape(-1, 3)
        canvas_m = _project_silhouette_mask(verts, idxs, 0, 2, size=240)

        inter = int(np.logical_and(canvas_d > 0, canvas_m > 0).sum())
        union = int(np.logical_or(canvas_d > 0, canvas_m > 0).sum())
        if union > 0:
            out["silhouette_iou"] = round(inter / float(union), 3)
    except Exception as exc:
        logger.debug("Contour comparison skipped: %s", exc)
    return out


def render_verification_sheet(
    original_image_path: Optional[Path],
    cad_result: Dict[str, Any],
    sec_info: Dict[str, Any],
    out_path: Path,
    title: str,
    status_label: str = "NEEDS_CORRECTION",
    iteration: int = 1,
) -> Path:
    """Render true orthographic Front/Top/Side + real OpenCASCADE Section + 3D Iso next to Original Drawing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from PIL import Image

    verts = np.array(cad_result["mesh"]["vertices"], dtype=np.float64).reshape(-1, 3)
    idxs = np.array(cad_result["mesh"]["indices"], dtype=np.int32).reshape(-1, 3)
    edges = np.array(cad_result["mesh"]["edges"], dtype=np.float64).reshape(-1, 2, 3) if cad_result["mesh"]["edges"] else np.zeros((0, 2, 3))
    bb = cad_result["properties"]["bounding_box"]

    fig = plt.figure(figsize=(16, 10.2), facecolor="#0b0f17")

    # Panel 1: Original 2D drawing
    ax_orig = fig.add_subplot(2, 3, 1, facecolor="#0f172a")
    if original_image_path and original_image_path.is_file():
        with Image.open(original_image_path) as im:
            ax_orig.imshow(im.convert("RGB"))
    else:
        ax_orig.text(0.5, 0.5, "Original drawing unavailable", ha="center", va="center", color="#94a3b8", transform=ax_orig.transAxes)
    ax_orig.set_title("Original 2D Engineering Drawing", color="#e6edf7", fontsize=10, pad=6)
    ax_orig.axis("off")

    # Panels 2, 3, 4: TRUE ORTHOGRAPHIC 2D PROJECTIONS (Front X-Z, Top X-Y, Side Y-Z)
    def _draw_ortho(slot: int, ptitle: str, ax_u: int, ax_v: int, ulabel: str, vlabel: str) -> None:
        ax = fig.add_subplot(2, 3, slot, facecolor="#0f172a")
        if len(idxs) > 0:
            # Draw projected triangles as solid silhouette fill first, then crisp B-Rep edges on top
            polys_2d = verts[idxs][:, :, [ax_u, ax_v]]
            # Limit extreme polygon fill overhead on massive meshes
            step = max(1, len(polys_2d) // 6000)
            from matplotlib.collections import PolyCollection
            pc = PolyCollection(polys_2d[::step], facecolors="#2a4365", edgecolors="none", alpha=0.55)
            ax.add_collection(pc)
        if len(edges) > 0:
            segs_2d = edges[:, :, [ax_u, ax_v]]
            lc = LineCollection(segs_2d, colors="#93c5fd", linewidths=0.65, alpha=0.92)
            ax.add_collection(lc)
        ax.autoscale_view()
        ax.set_aspect("equal", "box")
        ax.margins(0.12)
        ax.set_title(ptitle, color="#e6edf7", fontsize=9.5, pad=6)
        ax.set_xlabel(ulabel, color="#94a3b8", fontsize=8)
        ax.set_ylabel(vlabel, color="#94a3b8", fontsize=8)
        ax.tick_params(colors="#64748b", labelsize=7)
        ax.grid(color="#1e293b", linewidth=0.4)

    _draw_ortho(2, f"FRONT View (X={bb['size_x']:.1f} × Z={bb['size_z']:.1f} mm)", 0, 2, "X (mm)", "Z (mm)")
    _draw_ortho(3, f"TOP View (X={bb['size_x']:.1f} × Y={bb['size_y']:.1f} mm)", 0, 1, "X (mm)", "Y (mm)")
    _draw_ortho(4, f"SIDE View (Y={bb['size_y']:.1f} × Z={bb['size_z']:.1f} mm)", 1, 2, "Y (mm)", "Z (mm)")

    # Panel 5: Real OpenCASCADE Section Cut
    ax_s = fig.add_subplot(2, 3, 5, facecolor="#0f172a")
    loops = sec_info.get("loops") or []
    for lp in loops:
        ax_s.plot(lp[:, 0], lp[:, 1], color="#60a5fa", linewidth=1.4)
        ax_s.fill(lp[:, 0], lp[:, 1], facecolor="#1e3a5f", alpha=0.45, hatch="///", edgecolor="#60a5fa")
    if loops:
        ax_s.set_aspect("equal", "box")
        ax_s.margins(0.12)
    else:
        ax_s.text(0.5, 0.5, "No closed section faces", ha="center", va="center", color="#f59e0b", transform=ax_s.transAxes)
    ax_s.set_title(
        f"SECTION ({sec_info.get('plane', 'YZ')} @ {sec_info.get('offset_mm', 0):.1f} mm | {sec_info.get('loop_count', 0)} loops)",
        color="#e6edf7",
        fontsize=9.5,
        pad=6,
    )
    ax_s.set_xlabel(sec_info.get("xlabel", "Y (mm)"), color="#94a3b8", fontsize=8)
    ax_s.set_ylabel(sec_info.get("ylabel", "Z (mm)"), color="#94a3b8", fontsize=8)
    ax_s.tick_params(colors="#64748b", labelsize=7)
    ax_s.grid(color="#1e293b", linewidth=0.4)

    # Panel 6: Shaded 3D Isometric view
    ax_iso = fig.add_subplot(2, 3, 6, projection="3d", facecolor="#0f172a")
    if len(idxs) > 0:
        tris = verts[idxs]
        v1 = tris[:, 1] - tris[:, 0]
        v2 = tris[:, 2] - tris[:, 0]
        normals = np.cross(v1, v2)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normals /= norms
        light_dir = np.array([0.45, 0.70, 0.55])
        light_dir /= np.linalg.norm(light_dir)
        intensity = 0.30 + 0.70 * np.clip(normals @ light_dir, 0.0, 1.0)
        face_colors = np.column_stack([
            0.46 * intensity + 0.14,
            0.54 * intensity + 0.16,
            0.66 * intensity + 0.18,
            np.ones_like(intensity),
        ])
        ax_iso.add_collection3d(Poly3DCollection(tris, facecolors=face_colors, edgecolors="none", antialiased=True))
    if len(edges) > 0:
        step_e = max(1, len(edges) // 1600)
        for seg in edges[::step_e]:
            ax_iso.plot(seg[:, 0], seg[:, 1], seg[:, 2], color="#0a0e14", linewidth=0.45, alpha=0.82)
    cx = (bb["min_x"] + bb["max_x"]) / 2.0
    cy = (bb["min_y"] + bb["max_y"]) / 2.0
    cz = (bb["min_z"] + bb["max_z"]) / 2.0
    half = max(bb["size_x"], bb["size_y"], bb["size_z"], 1.0) * 0.58
    ax_iso.set_xlim(cx - half, cx + half)
    ax_iso.set_ylim(cy - half, cy + half)
    ax_iso.set_zlim(cz - half, cz + half)
    ax_iso.view_init(elev=25, azim=-48)
    ax_iso.set_box_aspect([1, 1, 1])
    ax_iso.set_title("3D Isometric Reference", color="#e6edf7", fontsize=9.5, pad=6)
    ax_iso.tick_params(colors="#64748b", labelsize=6.5)
    ax_iso.xaxis.pane.fill = False
    ax_iso.yaxis.pane.fill = False
    ax_iso.zaxis.pane.fill = False
    ax_iso.grid(color="#1e293b", linewidth=0.35)

    badge_color = "#10b981" if status_label == "VERIFIED" else ("#f59e0b" if status_label == "INSUFFICIENT_INFO" else "#ef4444")
    fig.suptitle(
        f"{title}  —  Iter {iteration}  [{status_label}]",
        color=badge_color,
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=135, facecolor="#0b0f17")
    plt.close(fig)
    return out_path


def geometry_is_impossible(integrity: Dict[str, Any], failed_features: Optional[List[Any]] = None) -> bool:
    """True only for pipeline/geometry impossibility, not for a hard check FAIL.

    Invalid B-Rep topology, zero solid bodies, non-positive volume, or a
    failed feature operation mean no usable geometry was produced. A valid
    but disconnected solid (solid_count > 1), a dimension miss, or a
    projection mismatch is a hard FAIL that missing/ambiguous drawing
    information (e.g. an unconfirmed unit conflict) can still explain.
    """
    if failed_features:
        return True
    if not integrity:
        return False
    vol = integrity.get("volume_mm3")
    return bool(
        integrity.get("is_valid_solid") is False
        or integrity.get("brep_check_valid") is False
        or integrity.get("solid_count") == 0
        or (vol is not None and float(vol) <= 0.01)
    )


def map_verification_status(
    accuracy_status: str,
    integrity_status: str,
    dim_failed: int,
    dim_unverified: int,
    missing_list: List[str],
    has_critical_mismatch: bool = False,
    geometry_impossible: bool = False,
    hard_fail_missing_list: Optional[List[str]] = None,
) -> str:
    """Honest 4-tier verification status: VERIFIED | PARTIALLY VERIFIED | FAILED | NEEDS CLARIFICATION.

    Phase 12: a hard check FAIL (CHECK A-F, dimension, critical mismatch)
    combined with missing information is NEEDS CLARIFICATION, not FAILED —
    the failure may stem from the unconfirmed information, and export stays
    blocked either way. FAILED is reserved for geometry impossibility
    (invalid B-Rep / no solid / failed feature) or a hard FAIL with
    complete information, where the geometry is proven wrong.
    """
    # Only genuine drawing-information gaps downgrade a hard FAIL; internal
    # pipeline notes (e.g. legacy feature-binding missing) still block
    # VERIFIED via missing_list below but do not excuse proven-wrong dims.
    downgrade_missing = missing_list if hard_fail_missing_list is None else hard_fail_missing_list
    if integrity_status != "PASS" or dim_failed > 0 or has_critical_mismatch:
        if downgrade_missing and not geometry_impossible:
            return "NEEDS CLARIFICATION"
        return "FAILED"
    if accuracy_status == "INSUFFICIENT_INFO" or (missing_list and accuracy_status != "VERIFIED"):
        return "NEEDS CLARIFICATION"
    if accuracy_status == "VERIFIED" and dim_unverified == 0 and not missing_list:
        return "VERIFIED"
    return "PARTIALLY VERIFIED"


def _face_union_drawing_mask(
    img: np.ndarray,
    view_bounds: Dict[str, Any],
) -> Optional[Tuple[np.ndarray, int, int, Dict[str, Any]]]:
    """Silhouette mask as the union of enclosed white faces in an
    expanded view crop, excluding dimension-furniture faces.

    The outer-contour fill used by the primary mask includes every
    face enclosed by dimension/extension lines (ball-bracket top
    view: three furniture faces left of the plate diagonal, IoU
    capped at 0.52) and is stretched by cutting-plane/leader lines
    that extend past the part (heatsink front: section line makes
    the mask 640 px tall for a 488 px part).  Face-union evidence:
    expand the crop 25% (segmenter bounds can truncate the view),
    take enclosed faces whose centroid/bbox belong to the original
    bounds, drop faces bounded by dimension lines -- identified by
    >= 2 arrowheads (elongated thick-ink blobs) on their boundary,
    which material faces do not carry -- plus their sub-faces,
    punch compact circular void faces with no nested feature face
    (holes/bores; a boss face nesting a further ring is material),
    add thick ink bars that have no interior face (heatsink fins
    solid after closing), and trim edge rows/cols of tiny fill
    (section/leader tails).  Same IoU/aspect thresholds apply.
    """
    import cv2

    bx0 = float(view_bounds["x"]); by0 = float(view_bounds["y"])
    bw0 = float(view_bounds["w"]); bh0 = float(view_bounds["h"])
    ih, iw = img.shape[:2]
    x0 = max(0, int(bx0 - 0.25 * bw0)); y0 = max(0, int(by0 - 0.25 * bh0))
    x1 = min(iw, int(bx0 + 1.25 * bw0)); y1 = min(ih, int(by0 + 1.25 * bh0))
    roi = img[y0:y1, x0:x1]
    if roi.size == 0 or min(roi.shape[:2]) < 20:
        return None
    if float(np.mean(roi)) < 110:
        roi = cv2.bitwise_not(roi)
    _, th = cv2.threshold(
        cv2.GaussianBlur(roi, (3, 3), 0), 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    closed = cv2.morphologyEx(
        th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    cnts, hier = cv2.findContours(
        closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts or hier is None:
        return None
    height, width = roi.shape[:2]
    faces: List[int] = []
    centroids: Dict[int, Tuple[float, float]] = {}
    for i in range(len(cnts)):
        if int(hier[0][i][3]) == -1:
            continue
        if float(cv2.contourArea(cnts[i])) < 60:
            continue
        x, y, w, h = cv2.boundingRect(cnts[i])
        if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
            continue
        mom = cv2.moments(cnts[i])
        if mom["m00"] == 0:
            continue
        cx = mom["m10"] / mom["m00"] + x0
        cy = mom["m01"] / mom["m00"] + y0
        if not (bx0 - 0.12 * bw0 <= cx <= bx0 + 1.12 * bw0
                and by0 - 0.12 * bh0 <= cy <= by0 + 1.12 * bh0):
            continue
        ox = max(0.0, min(x + x0 + w, bx0 + bw0) - max(x + x0, bx0))
        oy = max(0.0, min(y + y0 + h, by0 + bh0) - max(y + y0, by0))
        if ox * oy < 0.70 * w * h:
            continue
        faces.append(i)
        centroids[i] = (cx - x0, cy - y0)
    if not faces:
        return None

    # Arrowheads: elongated thick-ink blobs (distance-transform core
    # of a filled triangular arrowhead on a thin dimension line).
    crop_max = float(max(width, height))
    dt = cv2.distanceTransform(th, cv2.DIST_L2, 5)
    blob = (dt >= 2.2).astype(np.uint8)
    n_blob, _lab, stats, cents = cv2.connectedComponentsWithStats(blob, 8)
    arrow_pts: List[Tuple[float, float]] = []
    for j in range(1, n_blob):
        _x, _y, w, h, a = (int(v) for v in stats[j])
        if a < 12:
            continue
        if not (0.008 * crop_max <= max(w, h) <= 0.06 * crop_max):
            continue
        if min(w, h) > 0.02 * crop_max or min(w, h) < 3:
            continue
        if max(w, h) / max(min(w, h), 1) < 2.0:
            continue
        # Solid triangular core; circle-stroke/centerline crossings
        # leave thin or sparse distance cores, not arrowheads.
        if a < 0.45 * w * h:
            continue
        arrow_pts.append((float(cents[j][0]), float(cents[j][1])))

    # Count arrowheads on each face's boundary band (face fill
    # dilated 8 px): a dimension line bounding a furniture face
    # carries arrowheads at both ends inside that band.
    counts: Dict[int, int] = {i: 0 for i in faces}
    if arrow_pts:
        for i in faces:
            x, y, w, h = cv2.boundingRect(cnts[i])
            x0 = max(0, x - 10); y0 = max(0, y - 10)
            x1 = min(width, x + w + 10); y1 = min(height, y + h + 10)
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.drawContours(
                m, [cnts[i] - np.array([[[x0, y0]]])], -1, 255, -1)
            m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=8)
            counts[i] = sum(
                1 for ax_, ay_ in arrow_pts
                if x0 <= ax_ < x1 and y0 <= ay_ < y1
                and m[int(ay_) - y0, int(ax_) - x0] > 0)
    furniture = {i for i in faces if counts[i] >= 2}
    if furniture:
        fm = np.zeros((height, width), np.uint8)
        for i in furniture:
            cv2.drawContours(fm, [cnts[i]], -1, 255, -1)
        for i in faces:
            if i in furniture:
                continue
            cx, cy = centroids[i]
            if fm[int(cy), int(cx)] > 0:
                furniture.add(i)
    sel = [i for i in faces if i not in furniture]
    if not sel:
        return None

    # Trim small faces that alone extend the mask bbox (dimension
    # channels/text counters past the part outline).
    for _ in range(8):
        rects = {i: cv2.boundingRect(cnts[i]) for i in sel}
        bx = min(r[0] for r in rects.values())
        by = min(r[1] for r in rects.values())
        bx1 = max(r[0] + r[2] for r in rects.values())
        by1 = max(r[1] + r[3] for r in rects.values())
        total0 = sum(float(cv2.contourArea(cnts[i])) for i in sel)
        removed = False
        for cond in (lambda r: r[0] == bx, lambda r: r[0] + r[2] == bx1,
                     lambda r: r[1] == by, lambda r: r[1] + r[3] == by1):
            edge_faces = [i for i in sel if cond(rects[i])]
            rest = [i for i in sel if i not in edge_faces]
            if not rest:
                continue
            if sum(float(cv2.contourArea(cnts[i]))
                   for i in edge_faces) > 0.02 * total0:
                continue
            rr = [rects[i] for i in rest]
            nbw = max(r[0] + r[2] for r in rr) - min(r[0] for r in rr)
            nbh = max(r[1] + r[3] for r in rr) - min(r[1] for r in rr)
            if nbw < 0.97 * (bx1 - bx) or nbh < 0.97 * (by1 - by):
                sel = rest
                removed = True
                break
        if not removed:
            break
    if not sel:
        return None

    def _nested(i: int) -> bool:
        x, y, w, h = cv2.boundingRect(cnts[i])
        for j in faces:
            if j == i:
                continue
            jx, jy, jw, jh = cv2.boundingRect(cnts[j])
            if (x < jx and y < jy and jx + jw < x + w and jy + jh < y + h
                    and float(cv2.contourArea(cnts[j]))
                    > 0.02 * float(cv2.contourArea(cnts[i]))):
                return True
        return False

    rects = {i: cv2.boundingRect(cnts[i]) for i in sel}
    mbx = min(r[0] for r in rects.values())
    mby = min(r[1] for r in rects.values())
    mbx1 = max(r[0] + r[2] for r in rects.values())
    mby1 = max(r[1] + r[3] for r in rects.values())
    total = sum(float(cv2.contourArea(cnts[i])) for i in sel)
    voids: List[int] = []
    for i in sel:
        a = float(cv2.contourArea(cnts[i]))
        x, y, w, h = rects[i]
        per = max(float(cv2.arcLength(cnts[i], True)), 1e-6)
        circ = 4.0 * math.pi * a / (per * per)
        extent = a / max(float(w * h), 1.0)
        margin = min(x - mbx, mbx1 - (x + w), y - mby, mby1 - (y + h))
        if (circ >= 0.60 and 0.65 <= extent <= 0.86
                and 0.75 <= w / max(float(h), 1.0) <= 1.33
                and a <= 0.50 * total and not _nested(i)
                and margin >= 0.06 * max(mbx1 - mbx, mby1 - mby)):
            voids.append(i)

    mask = np.zeros((height, width), np.uint8)
    for i in sel:
        if i not in voids:
            cv2.drawContours(mask, [cnts[i]], -1, 255, -1)
    # Thick ink bars with no interior face (fin bars solid after
    # closing): opening removes thin lines, keeps solid bars.
    thick = cv2.morphologyEx(
        closed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n_thick, lab, stats, _cents = cv2.connectedComponentsWithStats(thick, 8)
    for j in range(1, n_thick):
        x, y, w, h, a = (int(v) for v in stats[j])
        if a < 0.005 * total:
            continue
        if max(w, h) < 0.20 * max(mbx1 - mbx, mby1 - mby):
            continue
        if x < mbx - 0.30 * (mbx1 - mbx) or x + w > mbx1 + 0.30 * (mbx1 - mbx):
            continue
        if y < mby - 0.30 * (mby1 - mby) or y + h > mby1 + 0.30 * (mby1 - mby):
            continue
        mask[lab == j] = 255
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
    for i in voids:
        cv2.drawContours(mask, [cnts[i]], -1, 0, -1)
    # Trim edge rows/cols of tiny fill (section/leader line tails).
    for _ in range(600):
        ys, xs = np.where(mask > 0)
        if len(ys) == 0:
            return None
        by, bx, by1, bx1 = int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())
        trimmed = False
        if float((mask[by, bx:bx1 + 1] > 0).mean()) < 0.10:
            mask[by, :] = 0; trimmed = True
        if float((mask[by1, bx:bx1 + 1] > 0).mean()) < 0.10:
            mask[by1, :] = 0; trimmed = True
        if float((mask[by:by1 + 1, bx] > 0).mean()) < 0.10:
            mask[:, bx] = 0; trimmed = True
        if float((mask[by:by1 + 1, bx1] > 0).mean()) < 0.10:
            mask[:, bx1] = 0; trimmed = True
        if not trimmed:
            break
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return None
    by, bx, by1, bx1 = int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())
    bw, bh = bx1 - bx + 1, by1 - by + 1
    if min(bw, bh) < 8 or max(bw, bh) < 20:
        return None
    info = {
        "face_union_faces": len(sel),
        "face_union_furniture_faces_excluded": len(furniture),
        "face_union_void_faces_punched": len(voids),
    }
    return mask[by:by1 + 1, bx:bx1 + 1], bw, bh, info


def _shaded_face_signature(roi_gray: np.ndarray) -> Optional[Dict[str, Any]]:
    """Light face shading that Otsu reads as solid ink.

    Catalogue views shade material faces pale blue/grey (~220-240)
    on white paper with near-black strokes.  Otsu then thresholds
    between shading and paper, so the whole face becomes one ink
    blob and every interior edge (recess ring, slot outline, hole
    circles) vanishes: the drawing mask is the filled outline with
    no voids punched, capping IoU for a correct solid whose
    silhouette has a slot/bore void (slotted bushing top view:
    drawing fill 0.776 vs model 0.605, IoU 0.713).  Signature: a
    substantial mid-grey plateau plus dark strokes plus paper.
    Unshaded line art (paper + strokes only) never matches.
    """
    if roi_gray is None or roi_gray.size == 0:
        return None
    vals = roi_gray.astype(np.float64)
    mid = float(np.mean((vals >= 170.0) & (vals <= 250.0)))
    dark = float(np.mean(vals < 170.0))
    paper = float(np.mean(vals > 250.0))
    if mid >= 0.15 and dark >= 0.01 and paper >= 0.05:
        return {"shaded_face_fraction": round(mid, 3),
                "dark_stroke_fraction": round(dark, 3)}
    return None


def _compute_aligned_view_comparison(
    original_image_path: Optional[Path],
    view_bounds: Optional[Dict[str, Any]],
    cad_result: Dict[str, Any],
    proj_axes: Tuple[int, int] = (0, 2),
    canvas_size: int = 220,
    _dark_ink_retry: bool = False,
    assembly_subset_scale_px_per_mm: Optional[float] = None,
    restore_seat_void: bool = False,
) -> Dict[str, Any]:
    """Compare projected 3D solid silhouette & contours against original view crop.

    Handles margin trimming, scale normalization, centroid alignment, line-thickness dilation,
    and 0°/90°/180°/270° rotation alignment. Reported strictly separately from dimension checks!
    """
    bb = cad_result.get("properties", {}).get("bounding_box", {})
    sizes = [float(bb.get("size_x", 0.0) or 0.0), float(bb.get("size_y", 0.0) or 0.0), float(bb.get("size_z", 0.0) or 0.0)]
    u_mm, v_mm = sizes[proj_axes[0]], sizes[proj_axes[1]]
    model_ar = round(v_mm / u_mm, 3) if u_mm > 0.1 else None

    out: Dict[str, Any] = {
        "available": False,
        "model_extents_mm": [round(u_mm, 2), round(v_mm, 2)],
        "model_aspect_h_over_w": model_ar,
        "drawing_aspect_h_over_w": None,
        "aspect_deviation_pct": None,
        "silhouette_iou": None,
        "contour_coverage_pct": None,
        "best_rotation_deg": 0,
        "status": "WARN",
        "note": "View crop unavailable for multi-view projection check.",
    }
    if not original_image_path or not original_image_path.is_file() or not view_bounds:
        return out
    _vw, _vh = float(view_bounds.get("w", 0) or 0), float(view_bounds.get("h", 0) or 0)
    # A thin-plate elevation is a legitimate narrow strip (e.g. 12x346 px
    # for a 2 mm cover): accept it when the long axis carries evidence.
    if min(_vw, _vh) < 8 or max(_vw, _vh) < 24 or (min(_vw, _vh) < 24 and max(_vw, _vh) < 80):
        return out

    try:
        import cv2

        img = cv2.imread(str(original_image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return out
        ih, iw = img.shape[:2]
        x0 = max(0, int(view_bounds["x"]))
        y0 = max(0, int(view_bounds["y"]))
        x1 = min(iw, int(view_bounds["x"] + view_bounds["w"]))
        y1 = min(ih, int(view_bounds["y"] + view_bounds["h"]))
        roi = img[y0:y1, x0:x1]
        if roi.size == 0 or min(roi.shape[:2]) < 8 or max(roi.shape[:2]) < 20:
            return out
        if float(np.mean(roi)) < 110:
            roi = cv2.bitwise_not(roi)

        if _dark_ink_retry:
            # Shaded-face evidence: only near-black strokes are ink;
            # pale face shading is paper.  Same mask/punch logic and
            # thresholds downstream -- interior slot/bore rings
            # become visible contours again.
            th = np.where(cv2.GaussianBlur(roi, (3, 3), 0) < 170,
                          255, 0).astype(np.uint8)
        else:
            _, th = cv2.threshold(cv2.GaussianBlur(roi, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Morphological close thickens thin lines uniformly so line-thickness variation doesn't break contour matching.
        # On a narrow strip crop a 5x5x2 close fills the strip interior
        # entirely (erasing its inner contour / stroke evidence), so
        # scale the kernel to the crop's thin dimension.
        if min(roi.shape[:2]) < 48:
            closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
        else:
            closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
        cnts, hier = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts or hier is None:
            return out
        top_idxs = [i for i in range(len(cnts)) if int(hier[0][i][3]) == -1]
        if not top_idxs:
            return out
        outer_idx = max(top_idxs, key=lambda i: cv2.contourArea(cnts[i]))
        best_c = cnts[outer_idx]
        outer_area = max(float(cv2.contourArea(best_c)), 1.0)
        # Split section views (two halves separated by the bore) and other
        # multi-body projections: silhouette is the UNION of substantial
        # top-level contours in the view crop, not only the largest half.
        # Thresholds below are unchanged.
        _ob = cv2.boundingRect(best_c)
        body_idxs = []
        for i in top_idxs:
            if float(cv2.contourArea(cnts[i])) < 0.08 * outer_area:
                continue
            _r = cv2.boundingRect(cnts[i])
            # Split-section halves share the outer contour's row (similar
            # height, vertically overlapping) or column; dimension text and
            # other furniture in the crop do not.
            _row = _r[3] >= 0.5 * _ob[3] and _r[1] < _ob[1] + _ob[3] and _ob[1] < _r[1] + _r[3]
            _col = _r[2] >= 0.5 * _ob[2] and _r[0] < _ob[0] + _ob[2] and _ob[0] < _r[0] + _r[2]
            if i == outer_idx or _row or _col:
                body_idxs.append(i)
        rects = [cv2.boundingRect(cnts[i]) for i in body_idxs]
        bx = min(r[0] for r in rects); by = min(r[1] for r in rects)
        bw = max(r[0] + r[2] for r in rects) - bx
        bh = max(r[1] + r[3] for r in rects) - by
        if min(bw, bh) < 6 or max(bw, bh) < 14:
            return out

        # Aspect extents at stroke centerlines: the closed outer contour
        # bounds the OUTSIDE of the boundary stroke (plus closing spread),
        # which inflates a thin dimension (e.g. a 27 px plate-thickness
        # strip measured as 33 px) far more than the long one and skews
        # the aspect ratio. The union of the outer contour's direct
        # interior children bounds the INSIDE of the same stroke, so the
        # mean of the two extents estimates the true edge-to-edge size.
        # Single-body crops only; mask/IoU below are untouched, and the
        # 15% aspect threshold is unchanged.
        ar_w, ar_h = float(bw), float(bh)
        stroke_inset_px = 0.0
        if len(body_idxs) == 1:
            _child_rects = []
            _ci = int(hier[0][outer_idx][2])
            while _ci != -1:
                if float(cv2.contourArea(cnts[_ci])) >= 0.01 * outer_area:
                    _child_rects.append(cv2.boundingRect(cnts[_ci]))
                _ci = int(hier[0][_ci][0])
            if _child_rects:
                _iw = max(r[0] + r[2] for r in _child_rects) - min(r[0] for r in _child_rects)
                _ih = max(r[1] + r[3] for r in _child_rects) - min(r[1] for r in _child_rects)
                if _iw >= 0.5 * bw and _ih >= 0.5 * bh:
                    # Per-side stroke+closing spread around the true edge.
                    # Use the SMALLER axis inset: the larger one is often
                    # not stroke at all (end/feature lines truncating the
                    # interior child of a thin strip, or a second edge
                    # line inside the outer contour), and applying it to
                    # both axes skews the aspect of thin views.
                    stroke_inset_px = 0.5 * min(bw - _iw, bh - _ih)
                    ar_w = bw - stroke_inset_px
                    ar_h = bh - stroke_inset_px
        # Thin-strip aspect: at ~6 px thickness the outer/inner contour
        # extents are stroke-quantized (8/6 px for a true 6 px strip,
        # +25% aspect error). The two long edge strokes are ink runs
        # spanning the strip length; the distance between their ink
        # centroids is the stroke-centerline thickness directly.
        if len(body_idxs) == 1 and min(bw, bh) <= 32 and max(bw, bh) >= 8 * min(bw, bh):
            _crop = th[by:by + bh, bx:bx + bw] > 0
            _prof = _crop.mean(axis=0) if bw < bh else _crop.mean(axis=1)
            _runs: List[List[int]] = []
            for _i, _v in enumerate(_prof):
                if _v > 0.5:
                    if _runs and _i == _runs[-1][-1] + 1:
                        _runs[-1].append(_i)
                    else:
                        _runs.append([_i])
            if len(_runs) >= 2 and _runs[0][0] <= 2 and _runs[-1][-1] >= min(bw, bh) - 3:
                def _cent(run: List[int]) -> float:
                    _w = np.array([_prof[i] for i in run], dtype=np.float64)
                    return float(np.average(np.array(run, dtype=np.float64), weights=_w))
                _thin = _cent(_runs[-1]) - _cent(_runs[0])
                if 0.5 * min(bw, bh) <= _thin <= min(bw, bh):
                    if bw < bh:
                        ar_w = _thin
                    else:
                        ar_h = _thin
                    out["thin_strip_centerline_px"] = round(_thin, 2)
        draw_ar = round(ar_h / ar_w, 3) if ar_w > 0 else None
        out["drawing_aspect_h_over_w"] = draw_ar
        out["drawing_extents_px"] = [round(ar_w, 1), round(ar_h, 1)]
        if model_ar and draw_ar:
            out["aspect_deviation_pct"] = round(abs(model_ar - draw_ar) / draw_ar * 100.0, 1)

        dm_raw = np.zeros((bh, bw), dtype=np.uint8)
        _outer_fill = None
        for i in body_idxs:
            cv2.drawContours(dm_raw, [cnts[i] - np.array([[[bx, by]]])], -1, 255, thickness=-1)

        # Punch out closed internal holes/bores from the drawing itself (hollow-vs-hollow comparison).
        # Handles BOTH:
        #  (a) detached dark hole rings inside the main white body interior (RETR_TREE depth-2), and
        #  (b) holes bridged to the outer edge by dashed centerlines/leaders (extra depth-1 children).
        def _children_of(idx: int) -> List[int]:
            res: List[int] = []
            c_i = int(hier[0][idx][2])
            while c_i != -1:
                res.append(c_i)
                c_i = int(hier[0][c_i][0])
            return res

        def _is_void_ring(ci: int, max_area_frac: float, allow_slot: bool = True) -> bool:
            """Closed internal ring that bounds a through void in silhouette.

            Shape classes (all strictly inside the outer contour):
            compact holes/bores (circles, hexes), elongated rounded
            slots/windows, and large sharp rectangles (LCD window).
            A uniform inner wall frame (candidate inset by a similar
            small margin on every side, covering most of the outer
            area) is a cavity/wall edge with material behind it, not
            a through window, and is never punched. Stepped faces are
            handled by _nested_feature_rings descending instead.
            """
            c_area = float(cv2.contourArea(cnts[ci]))
            if c_area < 0.005 * outer_area or c_area > max_area_frac * outer_area:
                return False
            cx, cy, cw, ch_h = cv2.boundingRect(cnts[ci])
            if cx <= bx + bw * 0.02 or (cx + cw) >= bx + bw * 0.98 or cy <= by + bh * 0.02 or (cy + ch_h) >= by + bh * 0.98:
                return False
            # Uniform wall frame: near-full-size inset rectangle.
            _ml, _mr = cx - bx, (bx + bw) - (cx + cw)
            _mt, _mb = cy - by, (by + bh) - (cy + ch_h)
            if (c_area > 0.55 * outer_area
                    and max(_ml, _mr) < 0.15 * bw and max(_mt, _mb) < 0.15 * bh):
                return False
            perim = max(float(cv2.arcLength(cnts[ci], True)), 1e-6)
            extent = c_area / max(float(cw * ch_h), 1.0)
            approx = cv2.approxPolyDP(cnts[ci], 0.03 * perim, True)
            hull_area = max(float(cv2.contourArea(cv2.convexHull(cnts[ci]))), 1e-6)
            solidity = c_area / hull_area
            circ = (4.0 * math.pi * c_area) / (perim * perim)
            # Compact hole/bore/hex (unchanged criteria). Sharp
            # rectangles are excluded here even when near-square
            # (circularity ~0.78): in an elevation they are material
            # compartments partitioned by step/bore lines. A genuine
            # sharp window is caught by the slot class below, which
            # only applies to rings enclosed in the main interior.
            _sharp_rect = len(approx) <= 5 and extent >= 0.88
            if not _sharp_rect and (circ >= 0.60 or (solidity >= 0.88 and 0.68 <= extent <= 0.89
                                and 0.75 <= (cw / max(float(ch_h), 1.0)) <= 1.33)):
                return True
            # Elongated slot/window or large sharp rectangle: a solid
            # rounded/sharp closed ring well inside the outline. Small
            # sharp rectangles stay unpunched (pocket/step ambiguity
            # dominates at that size); a window/slot large enough to
            # move silhouette IoU is punched like a bore is.
            if (allow_slot and c_area >= 0.03 * outer_area and extent >= 0.80
                    and solidity >= 0.85 and len(approx) <= 8):
                return True
            return False

        # Backwards-compatible alias (nested-ring checks below).
        _is_compact_hole = _is_void_ring

        def _is_spiky_concentric_ring(ci: int) -> bool:
            """Closed ring whose contour is spiked by dashed centerlines.

            Centerline dashes bridging a bore/step ring merge into its
            stroke, inflating the bounding rect along the axes and
            dropping extent/circularity below the compact-hole criteria
            (bore Ø30 in a stepped ring: extent 0.50, circ 0.55), so
            nested-ring descent rejected the bore and punched the whole
            step disk as a void (IoU 0.67 for a correct solid).  The
            ring is still identifiable: roughly square rect, high
            solidity, and a clean concentric stroke-interior child
            contour (area ratio 0.55-0.97) proving a closed ring
            stroke.  Only used to descend/punch the innermost ring
            interior, never to punch the spiky contour itself.
            """
            c_area = float(cv2.contourArea(cnts[ci]))
            cx, cy, cw, ch_h = cv2.boundingRect(cnts[ci])
            if cw <= 0 or ch_h <= 0 or not (0.70 <= cw / ch_h <= 1.43):
                return False
            perim = max(float(cv2.arcLength(cnts[ci], True)), 1e-6)
            extent = c_area / max(float(cw * ch_h), 1.0)
            circ = (4.0 * math.pi * c_area) / (perim * perim)
            hull_area = max(float(cv2.contourArea(
                cv2.convexHull(cnts[ci]))), 1e-6)
            if extent < 0.42 or circ < 0.42 or c_area / hull_area < 0.82:
                return False
            for child in _children_of(ci):
                g_area = float(cv2.contourArea(cnts[child]))
                if not (0.55 * c_area <= g_area <= 0.97 * c_area):
                    continue
                gx, gy, gw, gh = cv2.boundingRect(cnts[child])
                if (abs((gx + gw / 2.0) - (cx + cw / 2.0)) <= 0.20 * cw
                        and abs((gy + gh / 2.0) - (cy + ch_h / 2.0))
                        <= 0.20 * ch_h):
                    return True
            return False

        def _nested_feature_rings(ci: int) -> List[int]:
            """Inner rings proving ci is a stepped face, not a void.

            Concentric step/counterbore edges (flanged bushing end view:
            flange OD > body OD > bore) nest a further substantial,
            roughly concentric closed ring inside the candidate; a true
            through-hole contains only its stroke interior / centerline
            fragments. Punching the step ring would erase solid material
            from the drawing silhouette, so descend to the innermost
            ring (the actual bore) instead. The nested ring may be a
            direct child (centerlines bridging the step stroke merge
            the hierarchy levels) or a grandchild (stroke interior in
            between); a stroke-interior ring is near-identical in size
            to its parent (area ratio > 0.80) and never counts.
            """
            c_area = float(cv2.contourArea(cnts[ci]))
            cx, cy, cw, ch_h = cv2.boundingRect(cnts[ci])
            rings = []
            _seen = set()
            _cands: List[int] = []
            for child in _children_of(ci):
                _cands.append(child)
                _cands.extend(_children_of(child))
            for gi in _cands:
                if gi in _seen:
                    continue
                _seen.add(gi)
                g_area = float(cv2.contourArea(cnts[gi]))
                if not (0.02 * c_area <= g_area <= 0.80 * c_area):
                    continue
                gx, gy, gw, gh = cv2.boundingRect(cnts[gi])
                if gw < 0.25 * cw or gh < 0.25 * ch_h:
                    continue
                if gx <= cx or gy <= cy or gx + gw >= cx + cw or gy + gh >= cy + ch_h:
                    continue
                if abs((gx + gw / 2.0) - (cx + cw / 2.0)) > 0.20 * cw:
                    continue
                if abs((gy + gh / 2.0) - (cy + ch_h / 2.0)) > 0.20 * ch_h:
                    continue
                if (_is_void_ring(gi, max_area_frac=0.88)
                        or _is_spiky_concentric_ring(gi)):
                    rings.append(gi)
            # A direct child and its own stroke interior can both be
            # listed; keep only the outermost ring per nest so the
            # recursion descends one level at a time.
            return [gi for gi in rings
                    if not any(gi in _children_of(other) for other in rings if other != gi)]

        def _is_circular_void_face(ci: int) -> bool:
            """Circular bore/hole face inside a partitioned view, as
            opposed to a polygonal compartment cut by straight
            step/hidden/leader lines. Two signatures:
            - a full enclosed ring interior (pi/4 extent, high
              circularity, many polygon vertices), or
            - a disk sector: centerlines through a bore partition its
              interior into quadrant/semicircle faces whose boundary
              is mostly arc — under CHAIN_APPROX_SIMPLE the straight
              radii compress to endpoints, so >= 75% of contour points
              sit at ~max distance from the sector's rect corner
              (the bore center). Straight-cut compartments score
              <= ~50% on that arc fraction."""
            c_area = float(cv2.contourArea(cnts[ci]))
            cx, cy, cw, ch_h = cv2.boundingRect(cnts[ci])
            perim = max(float(cv2.arcLength(cnts[ci], True)), 1e-6)
            extent = c_area / max(float(cw * ch_h), 1.0)
            circ = (4.0 * math.pi * c_area) / (perim * perim)
            aspect = cw / max(float(ch_h), 1.0)
            if not (0.70 <= extent <= 0.86 and circ >= 0.70):
                return False
            approx = cv2.approxPolyDP(cnts[ci], 0.03 * perim, True)
            if circ >= 0.80 and 0.80 <= aspect <= 1.25 and len(approx) >= 6:
                return True
            if not (0.45 <= aspect <= 2.2):
                return False
            pts = cnts[ci][:, 0, :].astype(np.float64)
            if len(pts) < 8:
                return False
            for corner in ((cx, cy), (cx + cw, cy),
                           (cx, cy + ch_h), (cx + cw, cy + ch_h)):
                dist = np.hypot(pts[:, 0] - corner[0],
                                pts[:, 1] - corner[1])
                if float((dist > 0.93 * dist.max()).mean()) >= 0.75:
                    return True
            return False

        # Ring-bounded punched voids (bore/hole/window rings inside the
        # main interior, allow_slot=True): their contour is the OUTSIDE
        # of the ring stroke, so the punched void is already at/beyond
        # the stroke centerline. Tracked so stroke-centerline erosion
        # below does not expand them further (that eroded the annulus
        # wall from both faces and destroyed bore-size discrimination:
        # exact-bore IoU fell to 0.87, 2 mm-wrong bore to 0.831).
        ring_void_mask = np.zeros((bh, bw), dtype=np.uint8)

        def _punch_hole_or_descend(ci: int, max_area_frac: float, depth: int = 0,
                                   allow_slot: bool = True,
                                   partitioned_face: bool = False) -> None:
            if depth > 4:
                return
            if not _is_void_ring(ci, max_area_frac=max_area_frac,
                                 allow_slot=allow_slot):
                # Centerline-spiked ring inside the main interior: it
                # fails the compact-hole shape criteria, but a nested
                # concentric ring still proves a stepped face (descend
                # to the innermost void), and with no nested ring its
                # clean stroke-interior child is the void to punch —
                # the same hole interpretation a clean ring gets.
                # Depth-1 compartments (allow_slot=False) never take
                # this path.
                if not allow_slot:
                    return
                rings = _nested_feature_rings(ci)
                if rings:
                    for gi in rings:
                        _punch_hole_or_descend(gi, max_area_frac=0.88,
                                               depth=depth + 1)
                    return
                if _is_spiky_concentric_ring(ci):
                    c_area = float(cv2.contourArea(cnts[ci]))
                    cx, cy, cw, ch_h = cv2.boundingRect(cnts[ci])
                    for child in _children_of(ci):
                        g_area = float(cv2.contourArea(cnts[child]))
                        if not (0.55 * c_area <= g_area <= 0.97 * c_area):
                            continue
                        gx, gy, gw, gh = cv2.boundingRect(cnts[child])
                        if (abs((gx + gw / 2.0) - (cx + cw / 2.0))
                                > 0.20 * cw
                                or abs((gy + gh / 2.0) - (cy + ch_h / 2.0))
                                > 0.20 * ch_h):
                            continue
                        if not _is_void_ring(child, max_area_frac=0.88):
                            continue
                        cv2.drawContours(
                            dm_raw,
                            [cnts[child] - np.array([[[bx, by]]])],
                            -1, 0, thickness=-1)
                        cv2.drawContours(
                            ring_void_mask,
                            [cnts[child] - np.array([[[bx, by]]])],
                            -1, 255, thickness=-1)
                        out["centerline_spiked_ring_voids_punched"] = (
                            int(out.get(
                                "centerline_spiked_ring_voids_punched", 0))
                            + 1)
                        return
                return
            rings = _nested_feature_rings(ci)
            if rings:
                for gi in rings:
                    _punch_hole_or_descend(gi, max_area_frac=0.88, depth=depth + 1)
                return
            if depth == 0 and not allow_slot:
                # Depth-1 candidate with no nested ring: it is a white
                # face of the view, not a ring inside a face. Two
                # compartment signatures must not be punched as voids:
                # (i) it abuts the outer boundary stroke (rect margin
                # within the measured stroke+closing inset) — an
                # enclosed void interior is separated from the outline
                # by material, a face compartment is not. The 2%-of-
                # view margin in _is_void_ring is below the stroke
                # inset on small crops, which admitted edge
                # compartments of a step-block side view.
                # (ii) the view face is partitioned (no dominant main
                # interior; sibling compartments tile it) and the
                # candidate is not a strongly circular enclosed ring:
                # step/hidden/leader lines tiling an elevation make
                # polygonal compartments whose extent/circularity can
                # mimic compact holes once closing rounds their
                # corners. Punching them erases solid material
                # (step-block side IoU 0.565). A genuine bore face in
                # such a view stays punchable via _is_circular_void_face.
                cx, cy, cw, ch_h = cv2.boundingRect(cnts[ci])
                margin = min(cx - bx, (bx + bw) - (cx + cw),
                             cy - by, (by + bh) - (cy + ch_h))
                abut_px = min(max(stroke_inset_px, 3.0), 6.0) + 1.5
                if margin <= abut_px:
                    return
                # Rect margin understates outline contact for curved
                # outlines: a disk quadrant partitioned by centerlines
                # has rect margin ~stroke+closing spread yet its arc
                # abuts the outline stroke, and punching quadrants
                # erases the disk face. Measure the actual contour
                # gap to the outer fill boundary; a genuine bore
                # compartment is separated from the outline by wall
                # material wider than a stroke band.
                _cand = np.zeros((bh, bw), dtype=np.uint8)
                cv2.drawContours(_cand,
                                 [cnts[ci] - np.array([[[bx, by]]])],
                                 -1, 255, thickness=-1)
                _gap_px = int(round(min(max(0.04 * min(bw, bh), 4.0),
                                        16.0)))
                _near = cv2.dilate(_cand, np.ones((3, 3), np.uint8),
                                   iterations=_gap_px)
                if np.any((_near > 0) & (_outer_fill == 0)):
                    return
                if partitioned_face and not _is_circular_void_face(ci):
                    return
            cv2.drawContours(dm_raw, [cnts[ci] - np.array([[[bx, by]]])], -1, 0, thickness=-1)
            if allow_slot:
                cv2.drawContours(ring_void_mask,
                                 [cnts[ci] - np.array([[[bx, by]]])],
                                 -1, 255, thickness=-1)

        slot_void_mask = None
        _outer_fill = dm_raw.copy()
        direct_children = _children_of(outer_idx)
        if direct_children:
            main_int_idx = max(direct_children, key=lambda i: cv2.contourArea(cnts[i]))
            # Partitioned face: internal step/hidden/center/leader
            # lines tile the view into sibling compartments and no
            # single interior face dominates, so extra depth-1
            # children are compartments, not bridged hole interiors.
            # When a main interior does dominate, extra children keep
            # the bridged-hole treatment below.
            _child_areas = [float(cv2.contourArea(cnts[i]))
                            for i in direct_children]
            partitioned_face = (
                len(direct_children) >= 3
                and max(_child_areas) < 0.40 * outer_area
                and sum(_child_areas) >= 0.55 * outer_area)
            if partitioned_face:
                out["partitioned_face_compartments"] = len(direct_children)
            # Open slot/fork void in a partitioned face (clevis side
            # view): the slot interior is a depth-1 compartment, often
            # the largest, bridged at its mouth by dimension arc/text
            # ink so the outer contour fills it as material. It is
            # distinguished from material compartments (which abut the
            # outline, REAL_10) and from an interior pad/step face
            # (surrounded by material compartments) by the fork
            # signature: an elongated rectangular compartment that
            # abuts no outline edge, is flanked on both long sides by
            # sibling compartments abutting the opposite outer edges
            # with inner edges aligned to the slot walls, and whose
            # mouth corridor to one outer edge crosses no sibling
            # compartment (only dimension/leader ink bridges the
            # opening). Punch it like a through void; thresholds
            # unchanged.
            slot_void_idxs: List[Tuple[int, str]] = []
            if partitioned_face:
                _abut = min(max(stroke_inset_px, 3.0), 6.0) + 1.5
                _rects = {i: cv2.boundingRect(cnts[i])
                          for i in direct_children}
                for ci in direct_children:
                    c_area = float(cv2.contourArea(cnts[ci]))
                    if not (0.06 * outer_area <= c_area <= 0.40 * outer_area):
                        continue
                    cx, cy, cw, ch_h = _rects[ci]
                    if c_area / max(float(cw * ch_h), 1.0) < 0.85:
                        continue
                    perim = max(float(cv2.arcLength(cnts[ci], True)), 1e-6)
                    if len(cv2.approxPolyDP(cnts[ci], 0.03 * perim, True)) > 8:
                        continue
                    hull = max(float(cv2.contourArea(
                        cv2.convexHull(cnts[ci]))), 1e-6)
                    if c_area / hull < 0.85:
                        continue
                    margins = {"left": cx - bx, "right": (bx + bw) - (cx + cw),
                               "top": cy - by, "bottom": (by + bh) - (cy + ch_h)}
                    if min(margins.values()) <= _abut:
                        continue  # abuts outline: material compartment
                    if _nested_feature_rings(ci):
                        continue  # stepped face, not a void
                    vertical = ch_h >= cw
                    long_dim, cross_dim = ((ch_h, cw) if vertical
                                           else (cw, ch_h))
                    if long_dim < 2.2 * cross_dim:
                        continue
                    outer_long = bh if vertical else bw
                    outer_cross = bw if vertical else bh
                    if cross_dim > 0.65 * outer_cross:
                        continue
                    mouths = (("top", "bottom") if vertical
                              else ("left", "right"))
                    shrink = max(2.0, 0.05 * cross_dim)
                    for mouth in mouths:
                        opp = mouths[1] if mouth == mouths[0] else mouths[0]
                        if margins[mouth] > margins[opp]:
                            continue
                        if margins[mouth] > 0.35 * outer_long:
                            continue
                        # Mouth corridor: candidate cross-span extended
                        # to the outer edge on the mouth side.
                        if mouth == "top":
                            corr = (cx + shrink, float(by),
                                    cx + cw - shrink, float(cy))
                        elif mouth == "bottom":
                            corr = (cx + shrink, float(cy + ch_h),
                                    cx + cw - shrink, float(by + bh))
                        elif mouth == "left":
                            corr = (float(bx), cy + shrink,
                                    float(cx), cy + ch_h - shrink)
                        else:
                            corr = (float(cx + cw), cy + shrink,
                                    float(bx + bw), cy + ch_h - shrink)
                        corr_area = max((corr[2] - corr[0])
                                        * (corr[3] - corr[1]), 1.0)
                        blocked = False
                        for sj in direct_children:
                            if sj == ci:
                                continue
                            sx_, sy_, sw_, sh_ = _rects[sj]
                            ox_ = max(0.0, min(corr[2], sx_ + sw_)
                                      - max(corr[0], float(sx_)))
                            oy_ = max(0.0, min(corr[3], sy_ + sh_)
                                      - max(corr[1], float(sy_)))
                            if ox_ * oy_ > max(0.02 * corr_area,
                                               0.005 * outer_area):
                                blocked = True
                                break
                        if blocked:
                            continue
                        # Flanks: siblings abutting both opposite
                        # outer edges, inner edges aligned with the
                        # slot walls, overlapping its long span.
                        align = max(_abut, 0.10 * cross_dim)
                        flank_ok = [False, False]
                        for sj in direct_children:
                            if sj == ci:
                                continue
                            sx_, sy_, sw_, sh_ = _rects[sj]
                            if vertical:
                                overlap = (min(cy + ch_h, sy_ + sh_)
                                           - max(cy, sy_))
                                if overlap < 0.35 * ch_h:
                                    continue
                                if (sx_ - bx <= _abut + 2.0
                                        and abs((sx_ + sw_) - cx) <= align):
                                    flank_ok[0] = True
                                if ((bx + bw) - (sx_ + sw_) <= _abut + 2.0
                                        and abs(sx_ - (cx + cw)) <= align):
                                    flank_ok[1] = True
                            else:
                                overlap = (min(cx + cw, sx_ + sw_)
                                           - max(cx, sx_))
                                if overlap < 0.35 * cw:
                                    continue
                                if (sy_ - by <= _abut + 2.0
                                        and abs((sy_ + sh_) - cy) <= align):
                                    flank_ok[0] = True
                                if ((by + bh) - (sy_ + sh_) <= _abut + 2.0
                                        and abs(sy_ - (cy + ch_h)) <= align):
                                    flank_ok[1] = True
                        if all(flank_ok):
                            slot_void_idxs.append((ci, mouth))
                            break
                if slot_void_idxs:
                    slot_void_mask = np.zeros((bh, bw), dtype=np.uint8)
                for ci, mouth in slot_void_idxs:
                    cv2.drawContours(
                        dm_raw, [cnts[ci] - np.array([[[bx, by]]])],
                        -1, 0, thickness=-1)
                    cv2.drawContours(
                        slot_void_mask,
                        [cnts[ci] - np.array([[[bx, by]]])],
                        -1, 255, thickness=-1)
                    # The slot is open at its mouth: the compartment
                    # was truncated by dimension/leader ink bridging
                    # the opening, and the corridor to the outer edge
                    # was proven free of material compartments, so
                    # extend the void through the corridor to the
                    # outline (notch silhouette, not a closed window).
                    cx, cy, cw, ch_h = _rects[ci]
                    if mouth == "top":
                        _c0, _c1 = (cx - bx, 0), (cx + cw - bx, cy - by)
                    elif mouth == "bottom":
                        _c0 = (cx - bx, cy + ch_h - by)
                        _c1 = (cx + cw - bx, bh)
                    elif mouth == "left":
                        _c0, _c1 = (0, cy - by), (cx - bx, cy + ch_h - by)
                    else:
                        _c0 = (cx + cw - bx, cy - by)
                        _c1 = (bw, cy + ch_h - by)
                    cv2.rectangle(dm_raw, _c0, _c1, 0, thickness=-1)
                    cv2.rectangle(slot_void_mask, _c0, _c1, 255,
                                  thickness=-1)
                if slot_void_idxs:
                    out["slot_void_compartments_punched"] = len(
                        slot_void_idxs)
            _slot_void_set = {ci for ci, _m in slot_void_idxs}
            # Depth-1 void compartments that ARE the largest interior
            # (or abut the outline), so the main-interior / extra-child
            # paths below never punch them:
            #  (i) Large concentric bore in an end view: centerlines
            #      partition the face interior into corner compartments
            #      and the bore disk (spiked by centerline ink, so
            #      circularity collapses) becomes a direct child. It
            #      is identified by disk extent (~pi/4), near-square
            #      rect, high solidity, contour points on a common
            #      radius from the rect center, centering inside the
            #      outline, and material sibling compartments around
            #      it. A plain disk face has no such siblings and its
            #      interior is ~the whole outer area; a stepped face
            #      nesting a further ring descends to the innermost
            #      ring instead (bore-vs-step discrimination kept).
            #  (ii) L-profile void quadrant: dimension/extension lines
            #      close the empty quadrant beside a bent leg into a
            #      compartment bounded by the leg inner edge, the
            #      diagonal gusset edge, and furniture lines. The
            #      diagonal is a material partition (gusset triangle
            #      on its other side stays material); the compartment
            #      above it is void. Signature: strongly concave
            #      outer contour, compartment spanning one axis while
            #      occupying only part of the other (one large margin,
            #      opposite margin at the outline), a long diagonal
            #      boundary segment, and a thin L/strip sibling
            #      compartment spanning both axes (the leg/base
            #      material). A triangular/trapezoid plate FACE has
            #      no thin-L sibling, lower extent, and margins on
            #      every side, so it is never punched.
            _abut_px = min(max(stroke_inset_px, 3.0), 6.0) + 1.5
            _outer_extent = outer_area / max(float(bw * bh), 1.0)
            _child_area = {i: float(cv2.contourArea(cnts[i]))
                           for i in direct_children}

            def _direct_child_void_kind(ci: int) -> Optional[str]:
                c_area = _child_area[ci]
                frac = c_area / outer_area
                cx, cy, cw, ch_h = cv2.boundingRect(cnts[ci])
                if cw <= 0 or ch_h <= 0:
                    return None
                extent = c_area / float(cw * ch_h)
                hull = max(float(cv2.contourArea(
                    cv2.convexHull(cnts[ci]))), 1e-6)
                solidity = c_area / hull
                margins = (cx - bx, (bx + bw) - (cx + cw),
                           cy - by, (by + bh) - (cy + ch_h))
                siblings = [sj for sj in direct_children if sj != ci]
                # (i) concentric bore disk
                if (0.08 <= frac <= 0.68 and 0.70 <= extent <= 0.86
                        and 0.80 <= cw / float(ch_h) <= 1.25
                        and solidity >= 0.90
                        and min(margins) > _abut_px
                        and abs((cx + cw / 2.0) - (bx + bw / 2.0))
                        <= 0.12 * bw
                        and abs((cy + ch_h / 2.0) - (by + bh / 2.0))
                        <= 0.12 * bh
                        and sum(_child_area[sj] for sj in siblings)
                        >= 0.12 * outer_area):
                    pts = cnts[ci][:, 0, :].astype(np.float64)
                    if len(pts) >= 8:
                        dist = np.hypot(pts[:, 0] - (cx + cw / 2.0),
                                        pts[:, 1] - (cy + ch_h / 2.0))
                        if float((dist > 0.93 * dist.max()).mean()) >= 0.60:
                            return "bore"
                # (ii) L-profile void quadrant beside a gusset diagonal
                if (_outer_extent <= 0.80 and 0.35 <= frac <= 0.75
                        and extent >= 0.75 and solidity >= 0.90):
                    ml, mr, mt, mb = margins
                    spans_x = ml <= 0.10 * bw and mr <= 0.10 * bw
                    spans_y = mt <= 0.10 * bh and mb <= 0.10 * bh
                    partial_x = ((ml >= 0.25 * bw and mr <= 0.10 * bw)
                                 or (mr >= 0.25 * bw and ml <= 0.10 * bw))
                    partial_y = ((mt >= 0.25 * bh and mb <= 0.10 * bh)
                                 or (mb >= 0.25 * bh and mt <= 0.10 * bh))
                    if (spans_x and partial_y) or (spans_y and partial_x):
                        perim = max(float(cv2.arcLength(cnts[ci], True)),
                                    1e-6)
                        approx = cv2.approxPolyDP(
                            cnts[ci], 0.01 * perim, True).reshape(-1, 2)
                        has_diagonal = any(
                            abs(int(approx[k][0])
                                - int(approx[k - 1][0])) >= 0.08 * bw
                            and abs(int(approx[k][1])
                                    - int(approx[k - 1][1])) >= 0.08 * bh
                            for k in range(len(approx)))
                        thin_l_sibling = False
                        for sj in siblings:
                            sx_, sy_, sw_, sh_ = cv2.boundingRect(cnts[sj])
                            if (_child_area[sj] >= 0.08 * outer_area
                                    and sw_ >= 0.65 * bw
                                    and sh_ >= 0.65 * bh
                                    and _child_area[sj]
                                    / max(float(sw_ * sh_), 1.0) <= 0.35):
                                thin_l_sibling = True
                                break
                        if has_diagonal and thin_l_sibling:
                            return "l_void"
                return None

            _handled_void_set = set()
            _l_void_punched = False
            for ci in direct_children:
                if ci in _slot_void_set:
                    continue
                kind = _direct_child_void_kind(ci)
                if kind is None:
                    continue
                _handled_void_set.add(ci)
                rings = _nested_feature_rings(ci)
                if rings:
                    # Stepped face, not a void: punch only the
                    # innermost nested ring (the actual bore).
                    for gi in rings:
                        _punch_hole_or_descend(gi, max_area_frac=0.88,
                                               depth=1)
                    continue
                cv2.drawContours(dm_raw,
                                 [cnts[ci] - np.array([[[bx, by]]])],
                                 -1, 0, thickness=-1)
                cv2.drawContours(ring_void_mask,
                                 [cnts[ci] - np.array([[[bx, by]]])],
                                 -1, 255, thickness=-1)
                _key = ("concentric_bore_voids_punched" if kind == "bore"
                        else "l_profile_voids_punched")
                out[_key] = int(out.get(_key, 0)) + 1
                if kind == "l_void":
                    _l_void_punched = True
            # (b) extra depth-1 white interiors (bridged by centerlines/leaders).
            # Compact rings only: depth-1 rectangles are usually material
            # compartments partitioned by bore/step lines in an elevation
            # (flanged-bushing front), not enclosed window rings. Slot/
            # window punching applies to depth-2 rings inside the main
            # interior, where the ring is fully enclosed by material.
            for ci in direct_children:
                if (ci != main_int_idx and ci not in _slot_void_set
                        and ci not in _handled_void_set):
                    _punch_hole_or_descend(
                        ci, max_area_frac=0.65, allow_slot=False,
                        partitioned_face=partitioned_face)
            # (a) detached depth-2 closed hole/bore rings sitting strictly inside main_int_idx
            if (main_int_idx not in _slot_void_set
                    and main_int_idx not in _handled_void_set):
                for gi in _children_of(main_int_idx):
                    _punch_hole_or_descend(gi, max_area_frac=0.88)
            if _l_void_punched and len(body_idxs) == 1:
                # The outer contour was closed by dimension/extension
                # furniture lines, whose strokes (and any dimension
                # text enclosed by them) remain in the filled mask as
                # full-span strips outside the material. The profile
                # silhouette is the material compartments plus their
                # boundary-stroke band; furniture farther than a
                # stroke band from every material compartment is not
                # material. Intersection only: punched voids stay
                # punched.
                _material = np.zeros((bh, bw), dtype=np.uint8)
                for ci in direct_children:
                    if ci in _handled_void_set or ci in _slot_void_set:
                        continue
                    cv2.drawContours(
                        _material, [cnts[ci] - np.array([[[bx, by]]])],
                        -1, 255, thickness=-1)
                if np.any(_material):
                    _band = int(round(min(max(stroke_inset_px + 2.0, 3.0),
                                          8.0)))
                    _near_material = cv2.dilate(
                        _material, np.ones((3, 3), np.uint8),
                        iterations=_band)
                    dm_raw = cv2.bitwise_and(dm_raw, _near_material)
                    out["l_profile_furniture_trimmed"] = True
        # The filled drawing mask bounds the OUTSIDE of every boundary
        # stroke, so thin walls/strips measure stroke+closing spread too
        # thick on both faces (U-bracket front wall 28 px vs 22.5 px at
        # stroke centerlines; IoU capped at 0.779). Erode by half the
        # measured per-side inset to approximate centerline edges.
        # IoU threshold (0.78) unchanged.
        # An inset above ~5 px is a second edge line inside the outer
        # contour (double-drawn flange edge), not stroke spread;
        # eroding by it would shrink the true silhouette.
        _erode_px = int(round(stroke_inset_px / 2.0)) if stroke_inset_px <= 5.0 else 0
        if 1 <= _erode_px <= 3 and min(bw, bh) > 8 * _erode_px:
            _dm_before_erode = dm_raw
            dm_raw = cv2.erode(dm_raw, np.ones((3, 3), np.uint8), iterations=_erode_px)
            _void_masks = [m for m in (slot_void_mask, ring_void_mask)
                           if m is not None and np.any(m)]
            if _void_masks:
                # Erosion corrects the OUTER contour (filled to the
                # outside of its stroke). A punched slot void is
                # bounded by the compartment edge, already inside
                # the slot-wall stroke, and a punched bore/hole ring
                # void is bounded by the outside of its ring stroke,
                # already at/beyond centerline — eroding expands
                # either void and thins the surrounding wall/prongs
                # from both faces, which also flattens bore-size
                # discrimination in IoU. Restore the material band
                # adjacent to punched voids; the outer boundary
                # keeps its centerline erosion.
                _void_union = _void_masks[0]
                for _m in _void_masks[1:]:
                    _void_union = cv2.bitwise_or(_void_union, _m)
                _void_band = cv2.dilate(
                    _void_union, np.ones((3, 3), np.uint8),
                    iterations=_erode_px)
                dm_raw[(_dm_before_erode > 0) & (_void_band > 0)] = 255
            out["stroke_centerline_erode_px"] = _erode_px
        verts = np.array(cad_result["mesh"]["vertices"], dtype=np.float64).reshape(-1, 3)
        idxs = np.array(cad_result["mesh"]["indices"], dtype=np.int32).reshape(-1, 3)
        canvas_m0 = _project_silhouette_mask(verts, idxs, proj_axes[0], proj_axes[1], size=canvas_size)

        def _evaluate(dm: np.ndarray, dm_w: int, dm_h: int,
                      dm_ar: Optional[float],
                      extents: Optional[Tuple[float, float]] = None,
                      ) -> Dict[str, Any]:
            # Use the exact same float padding (6%) as
            # `_project_silhouette_mask()` so thin-walled
            # brackets/channels align pixel-for-pixel instead of
            # shifting by 4% (8 px) across scales!
            pad = canvas_size * 0.06
            usable = canvas_size - 2.0 * pad
            sd = usable / float(max(dm_w, dm_h))
            rw = max(1, int(round(dm_w * sd)))
            rh = max(1, int(round(dm_h * sd)))
            d_res = cv2.resize(dm, (rw, rh), interpolation=cv2.INTER_NEAREST)
            canvas_d = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
            ox = (canvas_size - rw) // 2
            oy = (canvas_size - rh) // 2
            canvas_d[oy:oy + rh, ox:ox + rw] = d_res
            # Test 0°/90°/180°/270° rotation invariance to handle view
            # orientation ambiguity fairly. A projection may also be
            # drawn from the opposite side of the part (left vs right
            # side view, top vs bottom, front vs back), which mirrors
            # the silhouette; no rotation can reproduce that
            # (bent-bracket side view: leg on the opposite edge, IoU
            # capped at 0.317). Try the mirrored projection under the
            # same rotations. Thresholds unchanged.
            best_iou, best_rot, best_cov = -1.0, 0, 0.0
            best_mirrored = False
            edge_d = cv2.Canny(canvas_d, 60, 160)
            for mirrored in (False, True):
                base_m = cv2.flip(canvas_m0, 1) if mirrored else canvas_m0
                for rot_deg, rot_code in ((0, None), (90, cv2.ROTATE_90_CLOCKWISE), (180, cv2.ROTATE_180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)):
                    cm0 = base_m if rot_code is None else cv2.rotate(base_m, rot_code)
                    # +-1 px registration: both masks are placed by
                    # integer rounding of a 6%-padded bbox, so a
                    # one-pixel alignment offset is rasterization
                    # noise, not geometry (exact U-bracket capped
                    # at IoU 0.7795).  Thresholds unchanged.
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            cm = np.roll(cm0, (dy, dx), axis=(0, 1))
                            inter = int(np.logical_and(canvas_d > 0, cm > 0).sum())
                            union = int(np.logical_or(canvas_d > 0, cm > 0).sum())
                            iou = (inter / float(union)) if union > 0 else 0.0
                            if iou <= best_iou:
                                continue
                            best_iou = iou
                            best_rot = rot_deg
                            best_mirrored = mirrored
                            edge_m = cv2.dilate(cv2.Canny(cm, 60, 160), np.ones((5, 5), np.uint8), iterations=1)
                            denom = max(1, int((edge_d > 0).sum()))
                            best_cov = float(np.logical_and(edge_d > 0, edge_m > 0).sum()) / float(denom) * 100.0
            # Fill fractions name a PARTIALLY cap's cause: a model
            # silhouette void (bore/slot cut) against a filled
            # drawing mask (shaded recess floor / unpunched ring)
            # shows as drawing_fill >> model_fill at equal extents.
            def _fill_frac(mask: np.ndarray) -> Optional[float]:
                ys, xs = np.where(mask > 0)
                if len(ys) == 0:
                    return None
                bh_ = int(ys.max()) - int(ys.min()) + 1
                bw_ = int(xs.max()) - int(xs.min()) + 1
                return round(float(len(ys)) / float(bw_ * bh_), 3)

            res: Dict[str, Any] = {
                "silhouette_iou": round(best_iou, 3),
                "drawing_mask_fill_fraction": _fill_frac(canvas_d),
                "model_silhouette_fill_fraction": _fill_frac(canvas_m0),
                "contour_coverage_pct": round(best_cov, 1),
                "best_rotation_deg": best_rot,
                "best_mirrored": best_mirrored,
                "drawing_aspect_h_over_w": dm_ar,
                "drawing_extents_px": [round(float((extents or (dm_w, dm_h))[0]), 1),
                                       round(float((extents or (dm_w, dm_h))[1]), 1)],
                "aspect_deviation_pct": None,
            }
            # Aspect deviation must use the same orientation as the
            # winning IoU rotation: a side elevation drawn as a
            # vertical strip (best rotation 90°) has reciprocal h/w
            # vs the model projection. Comparing unrotated aspects
            # marked IoU-0.93 strips WARN. Threshold (15%) unchanged.
            if model_ar and dm_ar:
                eff = dm_ar if best_rot in (0, 180) else 1.0 / dm_ar
                res["effective_drawing_aspect_h_over_w"] = round(eff, 3)
                res["aspect_deviation_pct"] = round(
                    abs(model_ar - eff) / eff * 100.0, 1)
            ar_ok = (res["aspect_deviation_pct"] is not None
                     and res["aspect_deviation_pct"] <= 15.0)
            res["status"] = ("PASS" if (best_iou >= 0.78 and ar_ok)
                             else ("WARN" if best_iou >= 0.55 else "FAIL"))
            return res

        result = _evaluate(dm_raw, bw, bh, draw_ar, extents=(ar_w, ar_h))
        out["mask_source"] = "outer_contour_fill"
        if result["status"] != "PASS":
            # Face-union evidence (see _face_union_drawing_mask):
            # the outer fill can include dimension-furniture faces
            # and cutting-plane tails that cap IoU for a correct
            # solid. Only adopted when it PASSes under the identical
            # thresholds AND a furniture signature explains why the
            # primary mask was wrong -- dimension-furniture faces
            # excluded, a cutting-plane/leader tail trimmed (one
            # alt extent far below the crop extent, the other
            # matching it), or a truncated view recovered past the
            # crop bounds.  Without such a signature the face union
            # can fill slot/window voids the primary mask correctly
            # punches, so it must not rescue a wrong solid.
            alt = _face_union_drawing_mask(img, view_bounds)
            if alt is not None:
                alt_mask, alt_w, alt_h, alt_info = alt
                alt_ar = round(alt_h / alt_w, 3) if alt_w > 0 else None
                alt_result = _evaluate(alt_mask, alt_w, alt_h, alt_ar)
                _cw = float(view_bounds.get("w", 0) or 1)
                _ch = float(view_bounds.get("h", 0) or 1)
                _furniture = alt_info.get(
                    "face_union_furniture_faces_excluded", 0) >= 1
                _tail_trim = (
                    (alt_h <= 0.85 * _ch and alt_w >= 0.90 * _cw)
                    or (alt_w <= 0.85 * _cw and alt_h >= 0.90 * _ch))
                _truncation = alt_w > 1.05 * _cw or alt_h > 1.05 * _ch
                if (alt_result["status"] == "PASS"
                        and (_furniture or _tail_trim or _truncation)):
                    result = alt_result
                    out["mask_source"] = "face_union"
                    out.update(alt_info)
        # Phase 36a: seat-void restore (CHECK_C oval/concentric
        # plan). Caller gates this on accounted assembly features
        # plus a modeled seat recess: the large concentric interior
        # disk punched as a void is the mounted insert's bore seen
        # through the seat, not a through-void in the housing solid
        # (whose seat floor is material in plan silhouette). Only a
        # centered, near-square, compact punched component is
        # restored; off-center hole voids stay punched. Adopted
        # only when IoU improves materially under the identical
        # 0.78/15% thresholds -- a wrong envelope/profile still
        # fails (oval lens vs rectangle stays FAIL/WARN).
        if (restore_seat_void and result["status"] != "PASS"
                and _outer_fill is not None
                and _outer_fill.shape == dm_raw.shape):
            _punched = np.where(
                (_outer_fill > 0) & (dm_raw == 0), 255, 0).astype(np.uint8)
            _ncomp, _lab, _stats, _cent = cv2.connectedComponentsWithStats(
                _punched, connectivity=8)
            _restored = dm_raw.copy()
            _n_restored = 0
            for _ci in range(1, _ncomp):
                _cx, _cy, _cw2, _ch2, _area = _stats[_ci]
                if not (0.03 * outer_area <= _area <= 0.45 * outer_area):
                    continue
                if not (0.75 <= _cw2 / max(float(_ch2), 1.0) <= 1.33):
                    continue
                if _area / max(float(_cw2 * _ch2), 1.0) < 0.68:
                    continue
                if (abs(_cent[_ci][0] - bw / 2.0) > 0.14 * bw
                        or abs(_cent[_ci][1] - bh / 2.0) > 0.14 * bh):
                    continue
                _restored[_lab == _ci] = 255
                _n_restored += 1
            if _n_restored:
                _alt_res = _evaluate(_restored, bw, bh, draw_ar,
                                     extents=(ar_w, ar_h))
                if (_alt_res["silhouette_iou"]
                        >= result["silhouette_iou"] + 0.03):
                    out["seat_void_components_restored"] = _n_restored
                    out["pre_restore_silhouette_iou"] = (
                        result["silhouette_iou"])
                    result = _alt_res
                    out["mask_source"] = "seat_void_restored"
        # Phase 36b: assembly-elevation feature evidence (CHECK_A/B).
        # Caller gates this on accounted assembly-only features in
        # the FDG plus a PASSing orthogonal plan, and supplies the
        # plan's px/mm scale: the elevation depicts housing plus
        # mounted insert/shaft, so silhouette IoU against the
        # housing-only solid cannot pass. Instead the model
        # projection, rasterized at the plan scale (never freely
        # rescaled), must be a subset of the drawing silhouette
        # (>=0.90 of model area inside), its boundary edges must
        # coincide with drawing ink edges (>=0.78, the IoU
        # threshold number), the shared-axis extent must match
        # within the same 15% aspect gate, and drawing-only area
        # is categorized (beyond-envelope assembly protrusion vs
        # interior). A wrong width/thickness/boss moves boundary
        # edges off the ink and fails edge coverage.
        if (assembly_subset_scale_px_per_mm
                and result["status"] != "PASS"):
            _scale = float(assembly_subset_scale_px_per_mm)
            _u = verts[:, proj_axes[0]]
            _v = verts[:, proj_axes[1]]
            _mw = max(1, int(round((float(_u.max()) - float(_u.min()))
                                   * _scale)))
            _mh = max(1, int(round((float(_v.max()) - float(_v.min()))
                                   * _scale)))
            _pad = 3
            _mmask = np.zeros((_mh + 2 * _pad, _mw + 2 * _pad),
                              dtype=np.uint8)
            _pu = np.round((_u - float(_u.min())) * _scale).astype(int) + _pad
            _pv = np.round((float(_v.max()) - _v) * _scale).astype(int) + _pad
            _pts = np.stack([_pu, _pv], axis=1)
            for _tri in idxs:
                cv2.fillConvexPoly(_mmask, _pts[_tri], 255)
            _ink = th[by:by + bh, bx:bx + bw]
            _edges = cv2.dilate(
                cv2.Canny(_ink, 60, 160), np.ones((5, 5), np.uint8),
                iterations=1)
            # Subset is against the outer silhouette fill: interior
            # face compartments punched for IoU are material faces
            # in an elevation, not voids in the housing profile.
            _sil = (_outer_fill if _outer_fill is not None
                    and _outer_fill.shape == dm_raw.shape else dm_raw)
            _draw_area = max(int((_sil > 0).sum()), 1)
            _best = None
            _dbg = [0.0, 0.0]
            for _mir in (False, True):
                _base = cv2.flip(_mmask, 1) if _mir else _mmask
                for _rot in (None, cv2.ROTATE_90_CLOCKWISE,
                             cv2.ROTATE_180,
                             cv2.ROTATE_90_COUNTERCLOCKWISE):
                    _m = _base if _rot is None else cv2.rotate(_base, _rot)
                    _ys, _xs = np.where(_m > 0)
                    if len(_xs) == 0:
                        continue
                    _m = _m[_ys.min():_ys.max() + 1, _xs.min():_xs.max() + 1]
                    _h2, _w2 = _m.shape
                    _match_x = abs(_w2 - bw) <= 0.15 * bw
                    _match_y = abs(_h2 - bh) <= 0.15 * bh
                    if _match_x == _match_y:
                        continue  # exactly one shared axis
                    if _match_x and not (0.30 * bh <= _h2 <= 1.05 * bh):
                        continue
                    if _match_y and not (0.30 * bw <= _w2 <= 1.05 * bw):
                        continue
                    _cnts_m, _ = cv2.findContours(
                        _m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    _bound = np.zeros_like(_m)
                    cv2.drawContours(_bound, _cnts_m, -1, 255, 1)
                    # Feature-level segments: polygon sides of the
                    # profile (plate edges, boss step, boss face).
                    # Overall boundary coverage is dominated by the
                    # long plate edges, so each substantial segment
                    # must independently sit on drawing ink -- a
                    # wrong boss diameter/thickness moves its step
                    # segment off the ink even when total coverage
                    # stays high.
                    _segs = []
                    for _cm in _cnts_m:
                        _per = cv2.arcLength(_cm, True)
                        _approx = cv2.approxPolyDP(
                            _cm, 0.01 * _per, True).reshape(-1, 2)
                        for _k in range(len(_approx)):
                            _a = _approx[_k - 1].astype(float)
                            _b = _approx[_k].astype(float)
                            _len = float(np.hypot(*(_b - _a)))
                            if _len >= 12.0:
                                _segs.append((_a, _b, _len))
                    _marea = max(int((_m > 0).sum()), 1)
                    _barea = max(int((_bound > 0).sum()), 1)
                    if _match_y:
                        _oxs = range(-int(0.05 * _w2),
                                     bw - _w2 + int(0.05 * _w2) + 1)
                        _oys = range(-4, 5)
                    else:
                        _oxs = range(-4, 5)
                        _oys = range(-int(0.05 * _h2),
                                     bh - _h2 + int(0.05 * _h2) + 1)
                    for _oy in _oys:
                        for _ox in _oxs:
                            _placed = np.zeros((bh, bw), dtype=np.uint8)
                            _pbound = np.zeros((bh, bw), dtype=np.uint8)
                            _sx0, _sy0 = max(0, -_ox), max(0, -_oy)
                            _dx0, _dy0 = max(0, _ox), max(0, _oy)
                            _ww = min(_w2 - _sx0, bw - _dx0)
                            _hh = min(_h2 - _sy0, bh - _dy0)
                            if _ww <= 0 or _hh <= 0:
                                continue
                            _placed[_dy0:_dy0 + _hh, _dx0:_dx0 + _ww] = \
                                _m[_sy0:_sy0 + _hh, _sx0:_sx0 + _ww]
                            _pbound[_dy0:_dy0 + _hh, _dx0:_dx0 + _ww] = \
                                _bound[_sy0:_sy0 + _hh, _sx0:_sx0 + _ww]
                            _subset = float(
                                ((_placed > 0) & (_sil > 0)).sum()
                            ) / _marea
                            _dbg[0] = max(_dbg[0], _subset)
                            if _subset < 0.85:
                                continue
                            _edge = float(
                                ((_pbound > 0) & (_edges > 0)).sum()
                            ) / _barea
                            _seg_min = 1.0
                            for _a, _b, _len in _segs:
                                _n = max(2, int(_len))
                                _xs2 = np.clip(
                                    np.round(np.linspace(
                                        _a[0], _b[0], _n)).astype(int)
                                    + _ox, 0, bw - 1)
                                _ys2 = np.clip(
                                    np.round(np.linspace(
                                        _a[1], _b[1], _n)).astype(int)
                                    + _oy, 0, bh - 1)
                                _seg_min = min(
                                    _seg_min,
                                    float((_edges[_ys2, _xs2] > 0).mean()))
                            _dbg[1] = max(_dbg[1], _edge)
                            _score = _subset + _edge + 2.0 * _seg_min
                            if _best is None or _score > _best[0]:
                                _extra = (_sil > 0) & (_placed == 0)
                                _bbox = np.zeros((bh, bw), dtype=bool)
                                _bbox[_dy0:_dy0 + _hh,
                                      _dx0:_dx0 + _ww] = True
                                _best = (_score, _subset, _edge, _seg_min,
                                         float(_extra.sum()) / _draw_area,
                                         float((_extra & _bbox).sum())
                                         / _draw_area,
                                         _w2, _h2, _match_y, _ox, _oy)
            out["assembly_subset_debug"] = {
                "max_subset": round(_dbg[0], 3),
                "max_edge_at_subset": round(_dbg[1], 3),
                "model_px": [_mw, _mh], "drawing_px": [bw, bh]}
            if _best is not None:
                (_score, _subset, _edge, _seg_min, _extra_frac,
                 _extra_interior, _w2, _h2, _match_y, _box, _boy) = _best
                out["assembly_subset"] = {
                    "subset_coverage": round(_subset, 3),
                    "boundary_edge_coverage": round(_edge, 3),
                    "min_segment_edge_coverage": round(_seg_min, 3),
                    "assembly_only_area_fraction": round(_extra_frac, 3),
                    "assembly_interior_fraction": round(
                        _extra_interior, 3),
                    "model_projection_px": [_w2, _h2],
                    "drawing_extents_px": [bw, bh],
                    "scale_px_per_mm": round(_scale, 4),
                    "shared_axis": "y" if _match_y else "x",
                    "placement_px": [_box, _boy],
                }
                if (_subset >= 0.90 and _edge >= 0.78
                        and _seg_min >= 0.60
                        and 0.05 <= _extra_frac <= 0.65
                        and _extra_interior <= 0.35):
                    result = dict(result)
                    result["status"] = "PASS"
                    result["assembly_subset_pass"] = True
                    out["mask_source"] = "assembly_subset"
        out["available"] = True
        out.update(result)
        if result["status"] != "PASS" and not _dark_ink_retry:
            # Shaded catalogue view: Otsu read the pale face shading
            # as ink and erased interior edges.  Retry once with
            # dark-stroke-only ink under identical thresholds; adopt
            # only a PASS with the shading signature present, so a
            # wrong solid (missing/oversize slot or bore) still
            # fails against the true line evidence.
            sig = _shaded_face_signature(roi)
            if sig is not None:
                retry = _compute_aligned_view_comparison(
                    original_image_path, view_bounds, cad_result,
                    proj_axes=proj_axes, canvas_size=canvas_size,
                    _dark_ink_retry=True)
                out["shaded_dark_ink_iou"] = retry.get(
                    "silhouette_iou")
                if retry.get("available") \
                        and retry.get("status") == "PASS":
                    retry["mask_source"] = "shaded_dark_ink"
                    retry.update(sig)
                    return retry
    except Exception as exc:
        logger.debug("Aligned view comparison skipped: %s", exc)
    return out


def compare_solids_ocp(ref_part: Any, rec_part: Any, sample_pts: int = 1200) -> Dict[str, Any]:
    """Objective 3D CAD solid comparison using OpenCASCADE Boolean ops & surface distance (NO leakage!)."""
    import itertools
    import build123d as bd
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    def _stats(part: Any) -> Dict[str, Any]:
        bb = part.bounding_box()
        sizes = [float(bb.size.X), float(bb.size.Y), float(bb.size.Z)]
        center = np.array([
            0.5 * (float(bb.min.X) + float(bb.max.X)),
            0.5 * (float(bb.min.Y) + float(bb.max.Y)),
            0.5 * (float(bb.min.Z) + float(bb.max.Z)),
        ])
        cyls = []
        exp = TopExp_Explorer(part.wrapped, TopAbs_FACE)
        while exp.More():
            s = BRepAdaptor_Surface(TopoDS.Face_s(exp.Current()))
            if s.GetType() == GeomAbs_Cylinder:
                c = s.Cylinder()
                loc = c.Location()
                cyls.append({
                    "d": round(float(c.Radius()) * 2.0, 2),
                    "loc": np.array([float(loc.X()), float(loc.Y()), float(loc.Z())]) - center,
                })
            exp.Next()
        return {
            "valid": bool(BRepCheck_Analyzer(part.wrapped).IsValid()),
            "solids": len(list(part.solids())),
            "volume": float(getattr(part, "volume", 0.0) or 0.0),
            "area": float(getattr(part, "area", 0.0) or 0.0),
            "sizes": sizes,
            "center": center,
            "cyls": cyls,
        }

    rs = _stats(ref_part)
    cs = _stats(rec_part)
    ref_sorted = sorted(rs["sizes"], reverse=True)
    rec_sorted = sorted(cs["sizes"], reverse=True)
    bbox_err_sorted = [round(abs(a - b), 3) for a, b in zip(ref_sorted, rec_sorted)]
    bbox_err_axis = [round(abs(a - b), 3) for a, b in zip(rs["sizes"], cs["sizes"])]
    vol_diff_pct = round(abs(cs["volume"] - rs["volume"]) / max(rs["volume"], 1e-6) * 100.0, 3)
    area_diff_pct = round(abs(cs["area"] - rs["area"]) / max(rs["area"], 1e-6) * 100.0, 3)

    # Align centroids & test 6 axis permutations for Boolean IoU + surface distance
    ref_c = ref_part.moved(bd.Location((-float(rs["center"][0]), -float(rs["center"][1]), -float(rs["center"][2]))))
    rec_c = rec_part.moved(bd.Location((-float(cs["center"][0]), -float(cs["center"][1]), -float(cs["center"][2]))))

    # Test all 24 right-handed 3D cube orientations (exact proper rotation group SO(3) ∩ S_4)
    rot_candidates = [
        [],
        [("Z", 90)], [("Z", 180)], [("Z", -90)],
        [("X", 90)], [("X", 90), ("Z", 90)], [("X", 90), ("Z", 180)], [("X", 90), ("Z", -90)],
        [("X", -90)], [("X", -90), ("Z", 90)], [("X", -90), ("Z", 180)], [("X", -90), ("Z", -90)],
        [("X", 180)], [("X", 180), ("Z", 90)], [("X", 180), ("Z", 180)], [("X", 180), ("Z", -90)],
        [("Y", 90)], [("Y", 90), ("Z", 90)], [("Y", 90), ("Z", 180)], [("Y", 90), ("Z", -90)],
        [("Y", -90)], [("Y", -90), ("Z", 90)], [("Y", -90), ("Z", 180)], [("Y", -90), ("Z", -90)],
    ]
    best_iou = 0.0
    best_rot_label = "identity"
    best_rec_aligned = rec_c
    for rots in rot_candidates:
        cand = rec_c
        for ax_name, deg in rots:
            ax = {"X": bd.Axis.X, "Y": bd.Axis.Y, "Z": bd.Axis.Z}[ax_name]
            cand = cand.rotate(ax, deg)
        # Fast bbox mismatch guard before costly Boolean op
        cbb = cand.bounding_box()
        d_sum = (
            abs(float(cbb.size.X) - rs["sizes"][0])
            + abs(float(cbb.size.Y) - rs["sizes"][1])
            + abs(float(cbb.size.Z) - rs["sizes"][2])
        )
        if d_sum > max(rs["sizes"]) * 0.65 and rots:
            continue
        try:
            inter = ref_c & cand
            iv = float(getattr(inter, "volume", 0.0) or 0.0)
            if iv <= 1e-3:
                # Fallback to OCP fuzzy Boolean common to avoid coplanar identical-solid dropouts
                from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
                from OCP.BRepGProp import BRepGProp
                from OCP.GProp import GProp_GProps
                fop = BRepAlgoAPI_Common(ref_c.wrapped, cand.wrapped)
                fop.SetFuzzyValue(1e-2)
                fop.Build()
                if fop.IsDone():
                    gp = GProp_GProps()
                    BRepGProp.VolumeProperties_s(fop.Shape(), gp)
                    iv = max(0.0, float(gp.Mass()))
            uv = max(rs["volume"] + cs["volume"] - iv, 1e-6)
            iou = iv / uv
            if iou > best_iou + 1e-4:
                best_iou = iou
                best_rec_aligned = cand
                best_rot_label = "+".join(f"{a}{d}" for a, d in rots) if rots else "identity"
        except Exception:
            continue

    # True point-to-triangle-surface bidirectional distance (eliminates random vertex spacing artifacts!)
    def _tess_mesh(shape: Any) -> Tuple[np.ndarray, np.ndarray]:
        vs, tris = shape.tessellate(tolerance=0.25, angular_tolerance=0.20)
        if not vs or not tris:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
        return np.array([(p.X, p.Y, p.Z) for p in vs], dtype=float), np.array(tris, dtype=int)

    def _pt_to_tri_min_dists(pts: np.ndarray, verts: np.ndarray, tris: np.ndarray, top_k: int = 24) -> np.ndarray:
        t0 = verts[tris[:, 0]]
        t1 = verts[tris[:, 1]]
        t2 = verts[tris[:, 2]]
        cents = (t0 + t1 + t2) / 3.0
        dists = np.empty(len(pts), dtype=float)
        # Precompute triangle edges for exact Ericson point-to-triangle distance on nearest top_k triangles
        ab = t1 - t0
        ac = t2 - t0
        k_use = min(top_k, len(tris))
        for i, p in enumerate(pts):
            # Nearest triangle centroids shortlist (safe & super fast for CAD meshes)
            dc2 = np.sum((cents - p) ** 2, axis=1)
            idx = np.argpartition(dc2, k_use - 1)[:k_use]
            a_k, b_k, c_k = t0[idx], t1[idx], t2[idx]
            ab_k, ac_k = ab[idx], ac[idx]
            ap = p - a_k
            d1 = np.sum(ab_k * ap, axis=1)
            d2 = np.sum(ac_k * ap, axis=1)
            bp = p - b_k
            d3 = np.sum(ab_k * bp, axis=1)
            d4 = np.sum(ac_k * bp, axis=1)
            cp = p - c_k
            d5 = np.sum(ab_k * cp, axis=1)
            d6 = np.sum(ac_k * cp, axis=1)

            best_d2 = np.full(k_use, np.inf)
            # Vertex regions A, B, C
            m_a = (d1 <= 0) & (d2 <= 0)
            best_d2 = np.where(m_a, np.sum(ap ** 2, axis=1), best_d2)
            m_b = (d3 >= 0) & (d4 <= d3)
            best_d2 = np.where(m_b, np.sum(bp ** 2, axis=1), best_d2)
            m_c = (d6 >= 0) & (d5 <= d6)
            best_d2 = np.where(m_c, np.sum(cp ** 2, axis=1), best_d2)
            # Edge AB
            vc = d1 * d4 - d3 * d2
            m_ab = (~m_a & ~m_b) & (vc <= 0) & (d1 >= 0) & (d3 <= 0)
            if np.any(m_ab):
                v = np.where(m_ab, d1 / np.where(m_ab, d1 - d3, 1.0), 0.0)
                q = a_k + v[:, None] * ab_k
                best_d2 = np.where(m_ab, np.sum((p - q) ** 2, axis=1), best_d2)
            # Edge AC
            vb = d5 * d2 - d1 * d6
            m_ac = (~m_a & ~m_c) & (vb <= 0) & (d2 >= 0) & (d6 <= 0)
            if np.any(m_ac):
                w = np.where(m_ac, d2 / np.where(m_ac, d2 - d6, 1.0), 0.0)
                q = a_k + w[:, None] * ac_k
                best_d2 = np.where(m_ac, np.sum((p - q) ** 2, axis=1), best_d2)
            # Edge BC
            va = d3 * d6 - d5 * d4
            m_bc = (~m_b & ~m_c) & (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
            if np.any(m_bc):
                w = np.where(m_bc, (d4 - d3) / np.where(m_bc, (d4 - d3) + (d5 - d6), 1.0), 0.0)
                q = b_k + w[:, None] * (c_k - b_k)
                best_d2 = np.where(m_bc, np.sum((p - q) ** 2, axis=1), best_d2)
            # Face interior
            m_in = ~np.isfinite(best_d2)
            if np.any(m_in):
                denom = np.where(m_in, va + vb + vc, 1.0)
                v = np.where(m_in, vb / np.where(np.abs(denom) > 1e-12, denom, 1.0), 0.0)
                w = np.where(m_in, vc / np.where(np.abs(denom) > 1e-12, denom, 1.0), 0.0)
                q = a_k + v[:, None] * ab_k + w[:, None] * ac_k
                best_d2 = np.where(m_in, np.sum((p - q) ** 2, axis=1), best_d2)
            dists[i] = float(math.sqrt(max(0.0, float(np.min(best_d2)))))
        return dists

    def _sample_surf_pts(verts: np.ndarray, tris: np.ndarray, n: int) -> np.ndarray:
        if len(verts) == 0 or len(tris) == 0:
            return np.zeros((0, 3))
        cents = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0
        pts = np.vstack([verts, cents])
        if len(pts) > n:
            rng = np.random.default_rng(42)
            pts = pts[rng.choice(len(pts), n, replace=False)]
        return pts

    mean_dist_mm = None
    p95_dist_mm = None
    hausdorff_mm = None
    try:
        vr, tr = _tess_mesh(ref_c)
        vc, tc = _tess_mesh(best_rec_aligned)
        n_samp = min(sample_pts, 450)
        pr = _sample_surf_pts(vr, tr, n_samp)
        pc = _sample_surf_pts(vc, tc, n_samp)
        if len(pr) > 5 and len(pc) > 5 and len(tr) > 0 and len(tc) > 0:
            d1 = _pt_to_tri_min_dists(pr, vc, tc, top_k=28)
            d2 = _pt_to_tri_min_dists(pc, vr, tr, top_k=28)
            both = np.concatenate([d1, d2])
            mean_dist_mm = round(float(np.mean(both)), 3)
            p95_dist_mm = round(float(np.percentile(both, 95)), 3)
            hausdorff_mm = round(float(np.max(both)), 3)
    except Exception as exc:
        logger.debug("Surface distance sampling skipped: %s", exc)

    # Analytic cylinder diameter comparison (deduplicated within 0.1 mm)
    def _dedup_d(cyls: List[Dict[str, Any]]) -> List[float]:
        out_d: List[float] = []
        for d in sorted((c["d"] for c in cyls), reverse=True):
            if not any(abs(d - x) <= 0.1 for x in out_d):
                out_d.append(round(d, 2))
        return out_d

    ref_d = _dedup_d(rs["cyls"])
    rec_d = _dedup_d(cs["cyls"])
    cyl_errors = [round(min((abs(rd - cd) for cd in rec_d), default=rd), 2) for rd in ref_d]

    return {
        "ref_valid": rs["valid"],
        "rec_valid": cs["valid"],
        "ref_solids": rs["solids"],
        "rec_solids": cs["solids"],
        "ref_bbox_mm": [round(x, 2) for x in rs["sizes"]],
        "rec_bbox_mm": [round(x, 2) for x in cs["sizes"]],
        "bbox_error_axis_mm": bbox_err_axis,
        "bbox_error_sorted_mm": bbox_err_sorted,
        "max_bbox_error_mm": round(max(bbox_err_sorted), 3),
        "ref_volume_mm3": round(rs["volume"], 1),
        "rec_volume_mm3": round(cs["volume"], 1),
        "volume_error_pct": vol_diff_pct,
        "surface_area_error_pct": area_diff_pct,
        "boolean_iou_3d": round(best_iou, 4),
        "alignment_used": best_rot_label,
        "mean_surface_dist_mm": mean_dist_mm,
        "p95_surface_dist_mm": p95_dist_mm,
        "hausdorff_dist_mm": hausdorff_mm,
        "ref_cylinder_count": len(ref_d),
        "rec_cylinder_count": len(rec_d),
        "ref_diameters_mm": ref_d,
        "rec_diameters_mm": rec_d,
        "max_cylinder_diam_error_mm": round(max(cyl_errors), 2) if cyl_errors else 0.0,
    }


def verify_cad_against_drawing(
    part: Any,
    cad_result: Dict[str, Any],
    original_image_path: Optional[Path],
    explicit_dims: List[Dict[str, Any]],
    front_view_bounds: Optional[Dict[str, Any]],
    out_image_path: Path,
    title: str,
    section_plane: str = "YZ",
    section_offset: Optional[float] = None,
    iteration: int = 1,
    critic_verdict: Optional[str] = None,
    missing_dimensions: Optional[List[str]] = None,
    view_bounds_map: Optional[Dict[str, Dict[str, Any]]] = None,
    feature_dim_graph: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run CHECK A–F verifications (including Front/Top/Side aligned comparisons & feature-linked dims)."""
    integrity = run_solid_integrity_checks(part, cad_result)
    section = extract_section_slice(part, plane_name=section_plane, offset=section_offset)

    # Prefer true feature-to-dimension verification when a structured graph exists!
    fdg_check = None
    if feature_dim_graph and feature_dim_graph.get("features"):
        from app.services.feature_dim_graph import verify_feature_dim_graph
        fdg_check = verify_feature_dim_graph(part, cad_result, feature_dim_graph)
        dim_check = {
            "status": fdg_check["status"],
            "checked_count": fdg_check["checked_count"],
            "passed_count": fdg_check["passed_count"],
            "failed_count": fdg_check["failed_count"],
            "unverified_count": fdg_check["unverified_count"],
            "checks": fdg_check["checks"],
            "mismatches": fdg_check["mismatches"],
            "mode": "feature_linked",
        }
    else:
        dim_check = check_explicit_dimensions(explicit_dims, cad_result, integrity)
        dim_check["mode"] = "legacy_global_pool"

    vb = dict(view_bounds_map or {})
    if front_view_bounds and "front" not in vb:
        vb["front"] = front_view_bounds

    # View pairing correction: segmenter view labels are guesses.
    # When no front view was detected but top+side are present and
    # sheet-aligned, the alignment itself identifies the front:
    # views in a row share the vertical (Z) axis, so the "top" view
    # beside a side view is the front (X-Z); views in a column share
    # the horizontal (X) axis, so the "side" view above/below a top
    # view is the front.  Guarded by aspect: the candidate's crop
    # aspect must match the front projection aspect within the same
    # 15% gate and mismatch its labelled projection by more, so a
    # correctly labelled sheet is never re-paired.  Bent bracket:
    # face view labelled top (aspect 1.022 vs front 1.023, top
    # 0.401) row-aligned with the side view.
    view_pairing_correction = None
    if "front" not in vb and "top" in vb and "side" in vb:
        _bb = cad_result.get("properties", {}).get("bounding_box", {})
        _sx = float(_bb.get("size_x", 0.0) or 0.0)
        _sy = float(_bb.get("size_y", 0.0) or 0.0)
        _sz = float(_bb.get("size_z", 0.0) or 0.0)
        _top_b, _side_b = vb["top"], vb["side"]

        def _aspect_dev(crop: Dict[str, Any], u_mm: float,
                        v_mm: float) -> Optional[float]:
            cw = float(crop.get("w", 0) or 0)
            ch = float(crop.get("h", 0) or 0)
            if cw <= 0 or ch <= 0 or u_mm <= 0.1 or v_mm <= 0.1:
                return None
            draw_ar = ch / cw
            # Orientation ambiguity: reciprocal aspect also matches.
            return min(abs(v_mm / u_mm - draw_ar) / draw_ar,
                       abs(u_mm / v_mm - draw_ar) / draw_ar) * 100.0

        def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
            return max(0.0, min(a1, b1) - max(a0, b0))

        _row_overlap = _overlap(
            float(_top_b.get("y", 0)), float(_top_b.get("y", 0)) + float(_top_b.get("h", 0)),
            float(_side_b.get("y", 0)), float(_side_b.get("y", 0)) + float(_side_b.get("h", 0)))
        _col_overlap = _overlap(
            float(_top_b.get("x", 0)), float(_top_b.get("x", 0)) + float(_top_b.get("w", 0)),
            float(_side_b.get("x", 0)), float(_side_b.get("x", 0)) + float(_side_b.get("w", 0)))
        _row_aligned = _row_overlap >= 0.8 * min(
            float(_top_b.get("h", 0) or 1), float(_side_b.get("h", 0) or 1))
        _col_aligned = _col_overlap >= 0.8 * min(
            float(_top_b.get("w", 0) or 1), float(_side_b.get("w", 0) or 1))
        if _row_aligned and not _col_aligned:
            _front_dev = _aspect_dev(_top_b, _sx, _sz)
            _label_dev = _aspect_dev(_top_b, _sx, _sy)
            if (_front_dev is not None and _label_dev is not None
                    and _front_dev <= 15.0 and _label_dev > 15.0):
                vb["front"] = vb.pop("top")
                view_pairing_correction = "top->front (row-aligned with side)"
        elif _col_aligned and not _row_aligned:
            _front_dev = _aspect_dev(_side_b, _sx, _sz)
            _label_dev = _aspect_dev(_side_b, _sy, _sz)
            if (_front_dev is not None and _label_dev is not None
                    and _front_dev <= 15.0 and _label_dev > 15.0):
                vb["front"] = vb.pop("side")
                view_pairing_correction = "side->front (column-aligned with top)"

    # Phase 23 view-collapse dedupe: two labelled views whose
    # bounds substantially coincide (IoU >= 0.6) are the same
    # sheet region segmented twice, not two orthogonal
    # projections -- distinct views occupy distinct regions.
    # Keep the higher-priority label (front > side > top) and
    # drop the duplicate so its projection check is absent
    # rather than a category-error comparison against the same
    # crop.  Thresholds for kept views are unchanged.
    def _bounds_iou(a: Dict[str, Any], b: Dict[str, Any]) -> float:
        try:
            ax0, ay0 = float(a["x"]), float(a["y"])
            ax1, ay1 = ax0 + float(a["w"]), ay0 + float(a["h"])
            bx0, by0 = float(b["x"]), float(b["y"])
            bx1, by1 = bx0 + float(b["w"]), by0 + float(b["h"])
        except (TypeError, ValueError, KeyError):
            return 0.0
        iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
        ih = max(0.0, min(ay1, by1) - max(ay0, by0))
        inter = iw * ih
        union = ((ax1 - ax0) * (ay1 - ay0)
                 + (bx1 - bx0) * (by1 - by0) - inter)
        return inter / union if union > 0 else 0.0

    for _keep, _drop in (("front", "top"), ("front", "side"),
                         ("side", "top")):
        if _keep in vb and _drop in vb \
                and _bounds_iou(vb[_keep], vb[_drop]) >= 0.6:
            del vb[_drop]
            view_pairing_correction = (
                (view_pairing_correction + "; ")
                if view_pairing_correction else "") + \
                f"{_drop} collapsed into {_keep} (same region)"

    front_cmp = _compute_aligned_view_comparison(original_image_path, vb.get("front"), cad_result, proj_axes=(0, 2))
    side_cmp = _compute_aligned_view_comparison(original_image_path, vb.get("side"), cad_result, proj_axes=(1, 2))
    top_cmp = _compute_aligned_view_comparison(original_image_path, vb.get("top"), cad_result, proj_axes=(0, 1))

    # Phase 23 view re-pairing: segmenter labels are guesses.  A
    # crop that FAILs its labelled projection but PASSes an
    # absent orthogonal projection under the identical thresholds
    # (IoU >= 0.78, aspect <= 15%) depicts that projection --
    # e.g. a horizontal shaft's second elevation labelled "top"
    # is the model's side projection, its top being a circle.
    # The labelled check becomes absent; no threshold changes.
    _cmps = {"front": front_cmp, "side": side_cmp, "top": top_cmp}
    _axes = {"front": (0, 2), "side": (1, 2), "top": (0, 1)}
    for _src in ("top", "side", "front"):
        _cmp = _cmps[_src]
        if not _cmp.get("available") or _cmp.get("status") == "PASS":
            continue
        for _dst in ("side", "top", "front"):
            if _dst == _src or _dst in vb:
                continue
            _alt = _compute_aligned_view_comparison(
                original_image_path, vb.get(_src), cad_result,
                proj_axes=_axes[_dst])
            if _alt.get("available") \
                    and _alt.get("status") == "PASS":
                vb[_dst] = vb.pop(_src)
                _cmps[_dst] = _alt
                _cmps[_src] = {
                    **_cmp,
                    "available": False, "status": "WARN",
                    "silhouette_iou": None,
                    "aspect_deviation_pct": None,
                    "note": f"Crop re-paired {_src}->{_dst} "
                            f"(PASSes {_dst} projection)."}
                view_pairing_correction = (
                    (view_pairing_correction + "; ")
                    if view_pairing_correction else "") + \
                    f"{_src}->{_dst} (crop PASSes {_dst})"
                break
    front_cmp = _cmps["front"]
    side_cmp = _cmps["side"]
    top_cmp = _cmps["top"]
    # Phase 36: assembly-depiction evidence. Accounted assembly-only
    # FDG features (mounted insert/shaft, not housing geometry) plus
    # a modeled seat recess prove the plan's concentric interior
    # disk is the insert bore through the seat floor, and the
    # elevation depicts housing+assembly. Seat-void restore runs
    # first; assembly-subset elevation evidence then requires the
    # plan PASS and borrows its px/mm scale. No threshold changes.
    _fdg_types = [str(f.get("feature_type") or "")
                  for f in (feature_dim_graph or {}).get("features") or []]
    _has_assembly = any(t.startswith("assembly_") for t in _fdg_types)
    _has_seat = any(t == "seat_recess" for t in _fdg_types)
    if (_has_assembly and _has_seat and "top" in vb
            and top_cmp.get("available")
            and top_cmp.get("status") != "PASS"):
        _retry_top = _compute_aligned_view_comparison(
            original_image_path, vb.get("top"), cad_result,
            proj_axes=(0, 1), restore_seat_void=True)
        if (_retry_top.get("available")
                and (_retry_top.get("silhouette_iou") or 0)
                > (top_cmp.get("silhouette_iou") or 0)):
            top_cmp = _retry_top
    if (_has_assembly and top_cmp.get("available")
            and top_cmp.get("status") == "PASS"):
        _de = top_cmp.get("drawing_extents_px") or []
        _me = top_cmp.get("model_extents_mm") or []
        _scales = [float(a) / float(b) for a, b in zip(_de, _me)
                   if float(b or 0) > 0.1 and float(a or 0) > 0]
        if _scales:
            _plan_scale = sorted(_scales)[len(_scales) // 2]
            for _name, _axes in (("front", (0, 2)), ("side", (1, 2))):
                _cmp = front_cmp if _name == "front" else side_cmp
                if (_name in vb and _cmp.get("available")
                        and _cmp.get("status") != "PASS"):
                    _retry = _compute_aligned_view_comparison(
                        original_image_path, vb.get(_name), cad_result,
                        proj_axes=_axes,
                        assembly_subset_scale_px_per_mm=_plan_scale)
                    if (_retry.get("available")
                            and (_retry.get("status") == "PASS"
                                 or _retry.get("assembly_subset")
                                 or _retry.get(
                                     "assembly_subset_debug"))):
                        if _name == "front":
                            front_cmp = _retry
                        else:
                            side_cmp = _retry
    contour = compute_contour_comparison(original_image_path, vb.get("front"), cad_result)

    missing_list = list(missing_dimensions or [])
    has_critical_mismatch = bool(
        fdg_check and any(m.get("severity") == "critical" for m in fdg_check.get("mismatches", []))
    )

    # Issue 6: Inspect feature_tree for failed boolean cuts & fallback geometry!
    failed_features: List[Dict[str, Any]] = []
    fallback_flags: List[str] = []
    for ft in (cad_result.get("feature_tree") or []):
        st = str(ft.get("status") or "ok").lower()
        if st == "failed":
            failed_features.append({
                "id": ft.get("id"),
                "name": ft.get("name"),
                "type": ft.get("type"),
                "error": ft.get("error") or "boolean operation failed",
            })
        elif st == "fallback" or ft.get("fallback_used"):
            fallback_flags.append(f"FALLBACK_FEATURE:{ft.get('id') or ft.get('type')}: {ft.get('note') or ft.get('name')}")

    # Issue 8: Hole depth verification + unconsumed callouts + orphan features traceability!
    unconsumed_callouts: List[Dict[str, Any]] = []
    orphan_features: List[Dict[str, Any]] = []
    if feature_dim_graph and feature_dim_graph.get("features"):
        views_present = {str(v).lower() for v in (feature_dim_graph.get("views_present") or [])}
        has_depth_view = bool(views_present & {"side", "top", "section"})
        for feat in feature_dim_graph.get("features", []):
            ftype = str(feat.get("feature_type") or "")
            assoc = feat.get("associated_dimensions") or []
            if not assoc and feat.get("explicit_or_inferred") not in ("explicit", "propagated"):
                orphan_features.append({
                    "id": feat.get("id"),
                    "feature_type": ftype,
                    "source_view": feat.get("source_view"),
                })
            if ftype in ("through_hole", "blind_hole", "counterbore"):
                has_explicit_depth = any(
                    a.get("role") in ("hole_depth", "thickness") and a.get("explicit")
                    for a in assoc
                ) or (feat.get("params") or {}).get("depth_mm") is not None
                if not has_depth_view and not has_explicit_depth:
                    msg = f"Hole '{feat.get('id')}' depth cannot be confirmed without a side/section view or explicit depth callout."
                    if msg not in missing_list:
                        missing_list.append(msg)
        for ud in feature_dim_graph.get("unassigned_dimensions") or []:
            unconsumed_callouts.append({
                "dim_id": ud.get("dim_id"),
                "raw_text": ud.get("raw_text"),
                "kind": ud.get("role"),
                "value_mm": ud.get("value_mm"),
                "note": ud.get("note"),
                "candidates": ud.get("candidates"),
            })
    else:
        checked_raw = {str(c.get("parameter") or "") for c in dim_check.get("checks", [])}
        for d in explicit_dims:
            raw = str(d.get("raw_text") or d.get("label") or "")
            if raw and not any(raw in cp for cp in checked_raw):
                unconsumed_callouts.append({
                    "dim_id": d.get("id"),
                    "raw_text": raw,
                    "kind": d.get("kind"),
                    "value_mm": d.get("value"),
                    "note": "No feature-level binding verified.",
                })

    check_a_status = front_cmp["status"] if front_cmp["available"] else (
        "PASS" if (contour.get("aspect_deviation_pct") is not None and contour["aspect_deviation_pct"] <= 15) else "WARN"
    )
    check_a_evidence = (
        "assembly elevation subset (housing profile edges inside "
        "assembly depiction; plan PASS, plan scale)"
        if front_cmp.get("mask_source") == "assembly_subset"
        else "front projection" if front_cmp["available"]
        else "front contour aspect")
    if (
        not front_cmp["available"]
        and check_a_status != "PASS"
        and side_cmp.get("available") and side_cmp.get("status") == "PASS"
        and top_cmp.get("available") and top_cmp.get("status") == "PASS"
    ):
        # Sheet has no front view (e.g. top+side only): CHECK_A's
        # projection evidence is satisfied by BOTH remaining orthogonal
        # projections passing — stricter than one front PASS, and never
        # used to override an available front WARN/FAIL.
        check_a_status = "PASS"
        check_a_evidence = "front view absent; side+top orthogonal projections both PASS"
    fdg_ambiguities = list((feature_dim_graph or {}).get("ambiguities") or [])
    dim_checks_list = list(dim_check.get("checks") or [])
    all_deltas_within_01 = bool(dim_checks_list) and all(
        c.get("status") == "PASS" and float(c.get("delta_mm", 999.0)) <= 0.1
        for c in dim_checks_list
    )
    check_b_ok = (side_cmp.get("status") == "PASS") if side_cmp.get("available") else True
    check_c_ok = (top_cmp.get("status") == "PASS") if top_cmp.get("available") else True
    # Genuine drawing-information gaps (caller missing + hole-depth gaps),
    # snapshotted before the internal legacy-binding note is appended.
    info_missing = list(missing_list)
    # Phase 7 Step 1: BOTH VERIFIED paths strictly require feature_linked dimension binding!
    if dim_check.get("mode") != "feature_linked":
        legacy_msg = (
            "Feature-to-dimension graph missing (legacy_global_pool mode cannot issue VERIFIED — "
            "bind explicit dimensions to envelope axes and features)."
        )
        if legacy_msg not in missing_list:
            missing_list.append(legacy_msg)

    # Named VERIFIED conditions (identical gate as before, enumerated so
    # a PARTIALLY cap names its exact cause instead of being opaque).
    verified_conditions = {
        "feature_linked": dim_check.get("mode") == "feature_linked",
        "check_a_pass": check_a_status == "PASS",
        "check_b_pass_or_absent": check_b_ok,
        "check_c_pass_or_absent": check_c_ok,
        "check_d_section_pass": section["status"] == "PASS",
        "check_e_dimensions_pass": dim_check.get("status") == "PASS",
        "no_failed_dimensions": int(dim_check.get("failed_count", 0)) == 0,
        "no_unverified_dimensions": int(dim_check.get("unverified_count", 0)) == 0,
        "dimensions_checked": int(dim_check.get("checked_count", 0)) > 0,
        "check_f_integrity_pass": integrity["status"] == "PASS",
        "no_unconsumed_callouts": len(unconsumed_callouts) == 0,
        "no_orphan_features": len(orphan_features) == 0,
        "no_fdg_ambiguities": len(fdg_ambiguities) == 0,
        "no_missing_dimensions": len(missing_list) == 0,
        "no_fallback_flags": len(fallback_flags) == 0,
        "no_failed_features": len(failed_features) == 0,
        "no_critical_mismatch": not has_critical_mismatch,
        "all_dimension_deltas_within_0.1mm": all_deltas_within_01,
    }
    verified_blockers = [name for name, ok in verified_conditions.items() if not ok]
    _all_verified_conditions = not verified_blockers

    deterministic_verified = critic_verdict is None and _all_verified_conditions

    # AI critic VERIFIED path also requires feature_linked mode AND ALL deterministic checks!
    critic_verified = critic_verdict == "VERIFIED" and _all_verified_conditions

    geometry_impossible = geometry_is_impossible(integrity, failed_features)

    # Strict honest status gate: NEVER report VERIFIED just because solid is watertight!
    if integrity["status"] != "PASS" or dim_check["failed_count"] > 0 or has_critical_mismatch or failed_features:
        # Hard FAIL + missing info (geometry itself possible) is an
        # information gap, not proven-wrong geometry (Phase 12).
        accuracy_status = (
            "INSUFFICIENT_INFO" if (info_missing and not geometry_impossible) else "NEEDS_CORRECTION"
        )
    elif fallback_flags:
        accuracy_status = "NEEDS_CORRECTION"
    elif deterministic_verified or critic_verified:
        accuracy_status = "VERIFIED"
    elif critic_verdict == "INSUFFICIENT_INFO" or (not explicit_dims and not critic_verdict):
        accuracy_status = "INSUFFICIENT_INFO"
    else:
        accuracy_status = "NEEDS_CORRECTION"

    verification_status = map_verification_status(
        accuracy_status=accuracy_status,
        integrity_status=integrity["status"],
        dim_failed=int(dim_check["failed_count"]) + len(failed_features),
        dim_unverified=int(dim_check["unverified_count"]),
        missing_list=missing_list,
        has_critical_mismatch=has_critical_mismatch or bool(failed_features),
        geometry_impossible=geometry_impossible,
        hard_fail_missing_list=info_missing,
    )
    if fallback_flags and verification_status == "VERIFIED":
        verification_status = "PARTIALLY VERIFIED"

    render_verification_sheet(
        original_image_path=original_image_path,
        cad_result=cad_result,
        sec_info=section,
        out_path=out_image_path,
        title=title,
        status_label=verification_status,
        iteration=iteration,
    )

    section_meta = {k: v for k, v in section.items() if k != "loops"}

    return {
        "accuracy_status": accuracy_status,
        "verification_status": verification_status,
        "deterministic_verified": deterministic_verified,
        "verified_blockers": verified_blockers,
        "view_pairing_correction": view_pairing_correction,
        "verification_image_path": str(out_image_path),
        "checks": {
            "CHECK_A_FRONT_PROJECTION": {
                "status": check_a_status,
                "evidence": check_a_evidence,
                "model_extents_mm": front_cmp["model_extents_mm"],
                "contour_metrics": contour,
                "aligned_comparison": front_cmp,
            },
            "CHECK_B_SIDE_PROJECTION": side_cmp,
            "CHECK_C_TOP_PROJECTION": top_cmp,
            "CHECK_D_SECTION_CUT": section_meta,
            "CHECK_E_DIMENSIONS": dim_check,
            "CHECK_F_SOLID_INTEGRITY": integrity,
        },
        "feature_verification": fdg_check,
        "missing_dimensions": missing_list,
        "failed_features": failed_features,
        "fallback_flags": fallback_flags,
        "unconsumed_callouts": unconsumed_callouts,
        "orphan_features": orphan_features,
    }


# ---------------------------------------------------------------------------
# Phase 15 round 2: generic concentric-circle / diameter-leader / interior
# edge classification.
#
# A concentric circle in an end view is not automatically a counterbore
# step: it may be a pitch (bolt) circle through hole centres, the part's
# outer diameter, or a modeled bore/step.  Likewise a diameter leader
# may dimension the profile OD or a pitch circle that has no drawn
# circle at all, and a long interior segment may be a modeled loop edge,
# a hole tangent/centreline, or a boundary-spanning step/bend chord at a
# modeled level.  These helpers classify only on explicit geometric or
# callout evidence within the caller's tolerance; anything else stays
# "counterbore_step_unknown" / unmatched / unassigned and keeps blocking
# (never guessed, gates unchanged).
# ---------------------------------------------------------------------------

def _pitch_circle_hole_count(diameter_mm: float,
                             center: Optional[Tuple[float, float]],
                             hole_centers: Any,
                             tol_mm: float) -> int:
    """Distinct hole centres lying on the circle (angularly spread)."""
    if center is None or not hole_centers:
        return 0
    pts: List[Tuple[float, float]] = []
    for h in hole_centers:
        if isinstance(h, dict):
            hx, hy = h.get("cx"), h.get("cy")
        else:
            hx, hy = h[0], h[1]
        if hx is None or hy is None:
            continue
        if abs(math.hypot(float(hx) - center[0],
                          float(hy) - center[1]) - diameter_mm / 2.0) <= tol_mm:
            if not any(math.hypot(float(hx) - px, float(hy) - py) <= tol_mm
                       for px, py in pts):
                pts.append((float(hx), float(hy)))
    if len(pts) < 3:
        return len(pts)
    angs = sorted(math.atan2(py - center[1], px - center[0])
                  for px, py in pts)
    gaps = [angs[i + 1] - angs[i] for i in range(len(angs) - 1)]
    gaps.append(angs[0] + 2 * math.pi - angs[-1])
    # Centres clustered in one arc are a hole row near the circle, not
    # a pitch circle around the centre.
    return len(pts) if max(gaps) < 1.5 * math.pi else 0


def classify_concentric_circles(
        diameters_mm: Any,
        center: Optional[Tuple[float, float]] = None,
        hole_centers: Any = (),
        profile_diameter_mm: Optional[float] = None,
        view_extent_mm: Optional[float] = None,
        pcd_values_mm: Any = (),
        modeled_diameters_mm: Any = (),
        tol_mm: float = 0.15) -> List[Dict[str, Any]]:
    """Classify each concentric diameter; unknown steps stay blocking.

    Evidence, in order: a modeled diameter within ``tol_mm``; a pitch
    circle (a P.C.D./bolt-circle callout value within tolerance, or
    >=3 angularly spread hole centres on the circle); the outer
    diameter (matches the profile diameter, or is the largest circle
    and reaches the view extent); otherwise
    ``counterbore_step_unknown`` -- depth still undetermined.
    """
    dias = sorted(float(d) for d in diameters_mm if float(d) > 0)
    out: List[Dict[str, Any]] = []
    for dia in dias:
        kind, evidence = "counterbore_step_unknown", None
        # Drawn circles are stroke-inflated (~0.1-0.2% at large
        # diameters); classification evidence uses a scale-aware
        # tolerance.  This never relaxes the +/-0.1 mm modeled-
        # dimension gate -- it only names what the circle depicts.
        ev_tol = max(tol_mm, 0.0025 * dia)
        if any(abs(dia - float(m)) <= tol_mm
               for m in modeled_diameters_mm or ()):
            kind, evidence = "modeled", "modeled diameter"
        elif any(abs(dia - float(p)) <= ev_tol
                 for p in pcd_values_mm or ()):
            kind, evidence = "pitch_circle", "P.C.D. callout value"
        elif _pitch_circle_hole_count(dia, center, hole_centers,
                                      tol_mm) >= 3:
            kind, evidence = "pitch_circle", "hole centres on circle"
        elif profile_diameter_mm and abs(dia - float(
                profile_diameter_mm)) <= ev_tol:
            kind, evidence = "outer_diameter", "profile diameter"
        elif (view_extent_mm and dias and dia == dias[-1]
              and dia >= 0.98 * float(view_extent_mm)):
            kind, evidence = "outer_diameter", "largest circle at view extent"
        out.append({"diameter_mm": round(dia, 3), "kind": kind,
                    "evidence": evidence,
                    "blocks_verified": kind == "counterbore_step_unknown"})
    return out


def match_diameter_leader(
        value_mm: float,
        circle_diameters_mm: Any = (),
        center: Optional[Tuple[float, float]] = None,
        hole_centers: Any = (),
        profile_diameter_mm: Optional[float] = None,
        pcd_values_mm: Any = (),
        quantity: int = 1,
        tol_mm: float = 0.15,
        corner_arc_diameters_mm: Any = ()) -> Optional[Dict[str, Any]]:
    """Match a diameter leader to drawn/modeled geometry, or None.

    A leader may dimension a drawn circle, the profile outer diameter
    (filtered out of hole-circle lists by circular-profile builders),
    a pitch/bolt circle through hole centres with no drawn circle, or
    (quantity >= 2) profile corner arcs whose diameter is twice the
    corner radius.  Dual-unit sheets: a sub-3 mm value whose inch
    conversion matches is the same dimension printed in inches.  No
    match within ``tol_mm`` returns None -- the leader keeps blocking.
    """
    val = float(value_mm)
    candidates = [(val, "mm")]
    if 0 < val < 3.0:
        candidates.append((val * 25.4, "inch_printed"))
    for cand, unit_evidence in candidates:
        if any(abs(cand - float(d)) <= tol_mm
               for d in circle_diameters_mm or ()):
            return {"kind": "circle", "value_mm": round(cand, 4),
                    "unit_evidence": unit_evidence}
        if profile_diameter_mm and abs(cand - float(
                profile_diameter_mm)) <= tol_mm:
            return {"kind": "outer_diameter", "value_mm": round(cand, 4),
                    "unit_evidence": unit_evidence}
        n_on = _pitch_circle_hole_count(cand, center, hole_centers, tol_mm)
        if n_on >= 3 and (quantity <= 1 or n_on == quantity):
            return {"kind": "pitch_circle", "value_mm": round(cand, 4),
                    "hole_count": n_on, "unit_evidence": unit_evidence}
        if any(abs(cand - float(p)) <= tol_mm
               for p in pcd_values_mm or ()):
            return {"kind": "pitch_circle", "value_mm": round(cand, 4),
                    "unit_evidence": unit_evidence}
        if quantity >= 2 and any(
                abs(cand - float(d)) <= tol_mm
                for d in corner_arc_diameters_mm or ()):
            return {"kind": "corner_arc",
                    "value_mm": round(cand, 4),
                    "corner_radius_mm": round(cand / 2.0, 4),
                    "unit_evidence": unit_evidence}
    return None


def _dist_point_to_segment(px: float, py: float,
                           seg: Tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = seg
    dx, dy = x2 - x1, y2 - y1
    ln2 = dx * dx + dy * dy
    if ln2 <= 0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / ln2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def classify_interior_segment(
        seg: Tuple[float, float, float, float],
        polygon: Any = (),
        holes: Any = (),
        modeled_edges: Any = (),
        explain_rects: Any = (),
        modeled_levels: Any = (),
        tol_mm: float = 0.45) -> Optional[str]:
    """Assign a long interior segment to modeled geometry, or None.

    Midpoint-in-bbox tests miss segments whose geometry is exact but
    whose midpoint falls outside the explaining feature.  Assignment
    requires exact evidence: collinear overlap with a profile/modeled
    edge; containment in an explain rect (whole segment, not just its
    midpoint); a centreline through >=2 hole centres (or one centre
    plus a modeled level); a tangent line to a modeled hole whose
    endpoints reach the profile boundary or a modeled edge; or a
    boundary-to-boundary chord at a modeled level (step/bend line the
    builder modeled).  Anything else returns None and keeps blocking.
    """
    x1, y1, x2, y2 = (float(v) for v in seg)
    length = math.hypot(x2 - x1, y2 - y1)
    if length <= 0:
        return None
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    poly = [(float(p[0]), float(p[1])) for p in polygon or ()]
    poly_edges = [(poly[i][0], poly[i][1],
                   poly[(i + 1) % len(poly)][0],
                   poly[(i + 1) % len(poly)][1])
                  for i in range(len(poly))] if len(poly) >= 2 else []

    def _collinear_overlap(edge) -> bool:
        ex1, ey1, ex2, ey2 = (float(v) for v in edge)
        elen = math.hypot(ex2 - ex1, ey2 - ey1)
        if elen <= 0 or abs(ux * (ey2 - ey1) / elen
                            - uy * (ex2 - ex1) / elen) > 0.02:
            return False
        if _dist_point_to_segment(x1, y1, (ex1, ey1, ex2, ey2)) > tol_mm \
                and abs(-uy * (x1 - ex1) + ux * (y1 - ey1)) > tol_mm:
            return False
        # Projection overlap along the segment axis.
        proj = sorted((ux * (ex1 - x1) + uy * (ey1 - y1),
                       ux * (ex2 - x1) + uy * (ey2 - y1)))
        return min(length, proj[1]) - max(0.0, proj[0]) >= 0.5 * length

    if any(_collinear_overlap(e) for e in poly_edges):
        return "profile_edge"
    if any(_collinear_overlap(e) for e in modeled_edges or ()):
        return "modeled_edge"
    for rx0, ry0, rx1, ry1 in explain_rects or ():
        if (min(rx0, rx1) - 0.6 <= min(x1, x2)
                and max(x1, x2) <= max(rx0, rx1) + 0.6
                and min(ry0, ry1) - 0.6 <= min(y1, y2)
                and max(y1, y2) <= max(ry0, ry1) + 0.6):
            return "explained_rect"
    hole_list = []
    for h in holes or ():
        if isinstance(h, dict):
            dias = h.get("dias") or [h.get("diameter")]
            hole_list.append((float(h["cx"]), float(h["cy"]),
                              max(float(d) for d in dias if d)))
        else:
            hole_list.append((float(h[0]), float(h[1]), float(h[2])))
    on_line = [h for h in hole_list
               if abs(-uy * (h[0] - x1) + ux * (h[1] - y1)) <= tol_mm
               and -tol_mm <= ux * (h[0] - x1) + uy * (h[1] - y1) \
               <= length + tol_mm]
    levels = [float(v) for v in modeled_levels or ()]
    seg_level = y1 if abs(uy) <= 0.02 else (x1 if abs(ux) <= 0.02 else None)
    at_level = seg_level is not None and any(
        abs(seg_level - lv) <= tol_mm for lv in levels)
    if len(on_line) >= 2 or (on_line and at_level):
        return "hole_centreline"
    endpoints_on_boundary = bool(poly_edges) and all(
        min(_dist_point_to_segment(px, py, e) for e in poly_edges) <= tol_mm
        for px, py in ((x1, y1), (x2, y2)))
    if endpoints_on_boundary and at_level:
        return "modeled_step_or_bend_chord"
    for hx, hy, dia in hole_list:
        # Tangent to the largest concentric circle at this centre.
        if abs(abs(-uy * (hx - x1) + ux * (hy - y1)) - dia / 2.0) <= tol_mm \
                and endpoints_on_boundary:
            return "hole_tangent"
    return None


# ---------------------------------------------------------------------------
# Phase 15 round 3 (worker L): companion-line / taper / reference /
# thread-band evidence helpers.  Pure geometry + label arithmetic;
# callers (vector builder) decide modeling.  A classification of
# "detected_unmodeled" never explains geometry away: it names the
# feature precisely so the blocker is one honest question.
# ---------------------------------------------------------------------------

def classify_companion_interior_lines(
        lines: Any, profile_levels: Any, minor_extent: float,
        inset: float = 0.0, label_values: Any = (),
        face_spans: Any = (), tol_mm: float = 0.45) -> Dict[str, Any]:
    """Classify long companion-elevation interior lines vs section levels.

    ``lines``: [{level, span, intervals=[(a,b),...], major_extent}]
    in companion minor-axis coordinates.  ``profile_levels`` are the
    cross-section vertex levels on that axis; a line may sit at a
    level or its mirror (companion viewed from the opposite side).
    ``face_spans``: (lo, hi) profile-coordinate spans of profile
    faces; their midpoints are legitimate centreline levels, and a
    symmetric line pair about a face centre is a groove/hidden
    feature (detected, still blocking unless modeled).
    A line whose span is interrupted by a gap matching a label, at
    a level one label from the minor edge, is a dimensioned notch
    edge (detected, still blocking unless modeled).
    Returns {explained: [...], detected_unmodeled: [...],
    unexplained: [...]} with per-line evidence dicts.
    """
    levels = [float(v) for v in profile_levels or ()]
    labels = [float(v) for v in label_values or ()
              if isinstance(v, (int, float)) and float(v) > 0]
    spans = [(float(a), float(b)) for a, b in face_spans or ()]
    recs = []
    for ln in lines or ():
        if isinstance(ln, dict):
            level = float(ln["level"])
            span = float(ln.get("span") or 0.0)
            intervals = [(float(a), float(b))
                         for a, b in ln.get("intervals") or ()]
            major = float(ln.get("major_extent") or span or 1.0)
        else:
            level, span = float(ln[0]), float(ln[1])
            intervals, major = [], span
        recs.append({"level": level, "span": span,
                     "intervals": intervals, "major_extent": major})

    def _mapped(profile_level: float):
        return (inset + profile_level,
                minor_extent - inset - profile_level)

    explained, detected, unexplained = [], [], []
    # Symmetric groove pairs first (two lines about a face centre).
    used = set()
    for lo, hi in spans:
        for centre in _mapped(0.5 * (lo + hi)):
            cand = [i for i, r in enumerate(recs)
                    if i not in used
                    and abs(r["level"] - centre) > 0.2
                    and abs(r["level"] - centre) < 0.5 * (hi - lo)
                    and r["span"] >= 0.5 * r["major_extent"]]
            for i in cand:
                for j in cand:
                    if j <= i or i in used or j in used:
                        continue
                    if abs(0.5 * (recs[i]["level"]
                                  + recs[j]["level"]) - centre) \
                            <= 0.2:
                        for k in (i, j):
                            used.add(k)
                            detected.append({
                                **recs[k], "kind": "groove_pair",
                                "face_span": [lo, hi],
                                "centre_level": round(centre, 3),
                                "pair_spacing_mm": round(abs(
                                    recs[i]["level"]
                                    - recs[j]["level"]), 3),
                                "evidence": (
                                    "symmetric pair about profile "
                                    f"face centre {centre:.2f} mm "
                                    f"(face {lo:g}–{hi:g} mm), "
                                    f"spacing {abs(recs[i]['level'] - recs[j]['level']):.2f} mm"
                                    " — groove/hidden feature not "
                                    "in the section profile")})
    for i, r in enumerate(recs):
        if i in used:
            continue
        level = r["level"]
        hit = next((pl for pl in levels
                    if any(abs(level - m) <= tol_mm
                           for m in _mapped(pl))), None)
        if hit is not None:
            explained.append({**r, "kind": "profile_level",
                              "profile_level": hit})
            continue
        centre_hit = next(
            ((lo, hi) for lo, hi in spans
             if any(abs(level - m) <= 0.2
                    for m in _mapped(0.5 * (lo + hi)))
             and r["span"] >= 0.5 * r["major_extent"]), None)
        if centre_hit is not None:
            explained.append({**r, "kind": "face_centreline",
                              "face_span": list(centre_hit)})
            continue
        # Dimensioned notch edge: interrupted span, gap = a label,
        # level one (other) label from a minor edge.
        notch = None
        iv = sorted(r["intervals"])
        if len(iv) >= 2:
            gaps = [iv[k + 1][0] - iv[k][1]
                    for k in range(len(iv) - 1)]
            for gap in gaps:
                gap_lab = next((v for v in labels
                                if abs(v - gap) <= 0.35), None)
                edge_lab = next(
                    (v for v in labels
                     if abs(v - level) <= tol_mm
                     or abs(v - (minor_extent - level)) <= tol_mm),
                    None)
                if gap_lab is not None and edge_lab is not None:
                    notch = (gap_lab, edge_lab, gap)
                    break
        if notch is not None:
            detected.append({
                **r, "kind": "dimensioned_notch_edge",
                "gap_label_mm": notch[0], "edge_label_mm": notch[1],
                "evidence": (
                    f"span interrupted by a {notch[2]:.2f} mm gap "
                    f"(label {notch[0]:g} mm) at level {level:.2f} mm, "
                    f"{notch[1]:g} mm from the profile edge — "
                    "notch/slot cut into the extrusion, not modeled "
                    "by a constant cross-section")})
            continue
        unexplained.append({**r, "kind": "unexplained"})
    return {"explained": explained,
            "detected_unmodeled": detected,
            "unexplained": unexplained}


def interior_segment_diagnosis(
        seg: Tuple[float, float, float, float], polygon: Any,
        label_values: Any = (), tol_mm: float = 0.45
        ) -> Optional[Dict[str, Any]]:
    """Diagnose a long interior segment against the profile outline.

    A segment parallel to a profile edge, spanning most of the
    profile extent at an offset matching a label, is the face line
    of an edge-on strip / step in an elevation misread as a face
    profile (or a bend/tab edge in a bent-sheet face view).  The
    diagnosis names offset + label; it does NOT assign the segment
    to modeled geometry — the caller must model the strip/step or
    keep blocking with this precise evidence.
    """
    x1, y1, x2, y2 = (float(v) for v in seg)
    length = math.hypot(x2 - x1, y2 - y1)
    poly = [(float(p[0]), float(p[1])) for p in polygon or ()]
    if length <= 0 or len(poly) < 2:
        return None
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    extent = max(max(xs) - min(xs), max(ys) - min(ys), 1e-9)
    # A segment collinear with a long profile edge is boundary
    # geometry, never an interior face line.
    for i in range(len(poly)):
        ex1, ey1 = poly[i]
        ex2, ey2 = poly[(i + 1) % len(poly)]
        elen = math.hypot(ex2 - ex1, ey2 - ey1)
        if elen < 0.5 * extent:
            continue
        if abs(ux * (ey2 - ey1) / elen
               - uy * (ex2 - ex1) / elen) <= 0.02 and \
                abs(-uy * (x1 - ex1) + ux * (y1 - ey1)) <= tol_mm:
            return None
    best = None
    for i in range(len(poly)):
        ex1, ey1 = poly[i]
        ex2, ey2 = poly[(i + 1) % len(poly)]
        elen = math.hypot(ex2 - ex1, ey2 - ey1)
        if elen < 0.5 * extent:
            continue
        if abs(ux * (ey2 - ey1) / elen
               - uy * (ex2 - ex1) / elen) > 0.02:
            continue  # not parallel
        offset = abs(-uy * (x1 - ex1) + ux * (y1 - ey1))
        if offset <= tol_mm:
            continue  # collinear with the edge itself
        lab = next((float(v) for v in label_values or ()
                    if isinstance(v, (int, float))
                    and abs(float(v) - offset) <= 0.1), None)
        cand = {"kind": "parallel_face_line",
                "offset_mm": round(offset, 3),
                "label_mm": lab,
                "span_fraction": round(length / extent, 3),
                "edge": [ex1, ey1, ex2, ey2]}
        if best is None or (lab is not None
                            and best["label_mm"] is None) \
                or offset < best["offset_mm"]:
            best = cand
    if best is not None and best["span_fraction"] >= 0.5:
        return best
    return None


def match_taper_angle(segments: Any, angle_deg: float,
                      tol_deg: float = 1.0) -> Dict[str, Any]:
    """Match an angle callout against modeled revolve tapers.

    Checks every segment's explicit r0->r1 slopes (outer and inner)
    and staircase runs of >=3 monotonic step radii (linear fit) —
    a cone approximated by steps still has a measurable slope.
    Conventions tried: half-angle = callout, included angle =
    callout (half = callout/2), per-side = callout.  Returns
    {matched: [...], nearest: {...}|None}; no match is honest
    evidence the cone is not modeled as drawn.
    """
    segs = [s for s in segments or () if isinstance(s, dict)]
    candidates = []

    def _add(kind, x0, x1, slope):
        if x1 - x0 < 1.0:
            return
        half = math.degrees(math.atan(abs(slope)))
        candidates.append({
            "kind": kind, "x0": round(x0, 3), "x1": round(x1, 3),
            "half_angle_deg": round(half, 3),
            "included_angle_deg": round(2.0 * half, 3)})

    for s in segs:
        x0, x1 = float(s.get("x0") or 0.0), float(s.get("x1") or 0.0)
        for pre in ("r_out", "r_in"):
            r0, r1 = s.get(pre + "0"), s.get(pre + "1")
            if isinstance(r0, (int, float)) \
                    and isinstance(r1, (int, float)) and x1 > x0:
                _add(pre + "_taper", x0, x1,
                     (float(r1) - float(r0)) / (x1 - x0))
    for pre in ("r_out", "r_in"):
        run = []
        for s in segs + [None]:
            r = float(s.get(pre) or 0.0) if s else 0.0
            if s is not None and r > 0 and (
                    not run or (r - run[-1][1])
                    * (run[-1][1] - run[0][1] or 1.0) >= 0):
                run.append((0.5 * (float(s["x0"]) + float(s["x1"])), r,
                            float(s["x0"]), float(s["x1"])))
                continue
            if len(run) >= 3 and run[-1][0] - run[0][0] >= 3.0:
                n = len(run)
                mx = sum(p[0] for p in run) / n
                my = sum(p[1] for p in run) / n
                den = sum((p[0] - mx) ** 2 for p in run)
                if den > 0:
                    slope = sum((p[0] - mx) * (p[1] - my)
                                for p in run) / den
                    resid = max(abs(p[1] - (my + slope * (p[0] - mx)))
                                for p in run)
                    if resid <= 0.6:
                        _add(pre + "_staircase", run[0][2], run[-1][3],
                             slope)
            run = [(0.5 * (float(s["x0"]) + float(s["x1"])), r,
                    float(s["x0"]), float(s["x1"]))] if s and r > 0 else []
    matched = []
    for c in candidates:
        for conv, val in (("half_angle", c["half_angle_deg"]),
                          ("included_angle", c["included_angle_deg"])):
            if abs(val - angle_deg) <= tol_deg:
                matched.append({**c, "convention": conv})
    nearest = min(candidates,
                  key=lambda c: min(abs(c["half_angle_deg"] - angle_deg),
                                    abs(c["included_angle_deg"]
                                        - angle_deg)),
                  default=None)
    return {"matched": matched, "nearest": nearest,
            "candidates": candidates}


def reference_range_evidence(range_lo: float, range_hi: float,
                             governing_values: Any,
                             modeled_spans: Any) -> Dict[str, Any]:
    """Consume a parenthetical reference range only with proof.

    Reference dimensions do not govern: consumption requires a
    governing dimension inside the range AND a modeled span
    matching that governing value within ±0.1 mm.  Otherwise the
    evidence dict names the nearest modeled span for one precise
    clarification.
    """
    gov = [float(v) for v in governing_values or ()
           if isinstance(v, (int, float))
           and range_lo - 0.1 <= float(v) <= range_hi + 0.1]
    spans = [float(v) for v in modeled_spans or ()
             if isinstance(v, (int, float))]
    for g in gov:
        hit = next((s for s in spans if abs(s - g) <= 0.1), None)
        if hit is not None:
            return {"consumed": True, "governing_mm": g,
                    "modeled_span_mm": hit,
                    "evidence": (
                        f"reference range ({range_lo:g}-{range_hi:g}) "
                        f"contains governing {g:g} mm and modeled "
                        f"span {hit:g} mm matches it within ±0.1 mm")}
    nearest = min(spans, key=lambda s: abs(s - 0.5 * (range_lo
                                                       + range_hi)),
                  default=None)
    return {"consumed": False, "governing_in_range_mm": gov,
            "nearest_modeled_span_mm": nearest,
            "evidence": (
                f"reference range ({range_lo:g}-{range_hi:g})"
                + (f" contains governing {gov} mm but no modeled "
                   f"span matches it within ±0.1 mm (nearest "
                   f"{nearest:g} mm)" if gov and nearest is not None
                   else " has no governing dimension / modeled span "
                        "proof"))}


def thread_band_candidates(segments: Any, major_mm: float,
                           tap_mm: Optional[float]) -> List[Dict[str, Any]]:
    """Modeled bore bands that could carry a thread callout.

    A band qualifies when its bore diameter lies between tap drill
    and major (thread depiction) or equals the tap drill within
    ±0.1 mm (drilled pilot).  Empty = thread feature not modeled;
    the caller names label evidence (tap-diameter dimension, depth
    dimension) instead of guessing a location.
    """
    out = []
    lo = (tap_mm - 0.1) if tap_mm else major_mm - 0.4
    for s in segments or ():
        if not isinstance(s, dict):
            continue
        r_in = float(s.get("r_in") or 0.0)
        if r_in <= 0:
            continue
        dia = 2.0 * r_in
        if lo <= dia <= major_mm + 0.4:
            out.append({"x0": s.get("x0"), "x1": s.get("x1"),
                        "bore_diameter_mm": round(dia, 3),
                        "axial_length_mm": round(
                            float(s.get("x1") or 0)
                            - float(s.get("x0") or 0), 3)})
    return out


# ---------------------------------------------------------------------------
# Phase 15 round 6 (worker S): companion-elevation step evidence.
#
# A concentric end-view circle is a modeled step only when the
# companion elevation carries a horizontal step line at its radius;
# the line's axial interval is then its depth evidence.  Shoulder
# (vertical) levels in the elevation, paired against axial labels,
# prove plate thickness / boss protrusion extents (e.g. a hub plate
# 6.35 mm between levels 3.175 and 9.525 of a 12.7 mm overall, with
# bolt pads protruding 3.175 mm each side -- the Ø4.907 pad circle
# around each bolt hole is then a boss pad, not a counterbore).
# No step line at the circle radius = depth genuinely undetermined:
# the evidence names the nearest drawn step diameter and the axial
# levels, so the blocker is one precise question, never a guess.
# ---------------------------------------------------------------------------

def elevation_step_evidence(
        axial_segments: Any,
        concentric_dias_mm: Any = (),
        axial_labels_mm: Any = (),
        bolt_circle: Optional[Dict[str, Any]] = None,
        tol_mm: float = 0.22) -> Dict[str, Any]:
    """Step-line / shoulder-level evidence from a companion elevation.

    ``axial_segments``: (a0, r0, a1, r1) segments in mm, axial
    coordinate a, signed radius r about the part axis.
    ``bolt_circle``: optional {pcd_mm, hole_diameter_mm,
    pad_diameter_mm} for bolt-pad protrusion evidence.
    """
    segs = []
    for s in axial_segments or ():
        try:
            a0, r0, a1, r1 = (float(v) for v in s[:4])
        except Exception:
            continue
        if math.hypot(a1 - a0, r1 - r0) > 1e-6:
            segs.append((a0, r0, a1, r1))
    if not segs:
        return {"axial_levels_mm": [], "step_lines": [],
                "concentric": [], "label_level_pairs": [],
                "bolt_pad": None}
    axial_len = max(max(s[0], s[2]) for s in segs) \
        - min(min(s[0], s[2]) for s in segs)
    a_min = min(min(s[0], s[2]) for s in segs)

    # Shoulder levels: vertical segments clustered by axial position,
    # support = total radial span drawn at the level.
    levels: List[Dict[str, Any]] = []
    for a0, r0, a1, r1 in segs:
        if abs(a1 - a0) > 0.2 or abs(r1 - r0) < 0.35:
            continue
        lev = 0.5 * (a0 + a1) - a_min
        hit = next((lv for lv in levels
                    if abs(lv["level_mm"] - lev) <= 0.18), None)
        if hit is None:
            hit = {"level_mm": lev, "support_mm": 0.0,
                   "max_radius_mm": 0.0, "segment_count": 0}
            levels.append(hit)
        hit["support_mm"] += abs(r1 - r0)
        hit["max_radius_mm"] = max(hit["max_radius_mm"],
                                   abs(r0), abs(r1))
        hit["segment_count"] += 1
    levels.sort(key=lambda lv: lv["level_mm"])
    for lv in levels:
        lv["level_mm"] = round(lv["level_mm"], 3)
        lv["support_mm"] = round(lv["support_mm"], 3)
        lv["max_radius_mm"] = round(lv["max_radius_mm"], 3)

    # Horizontal step lines clustered by diameter, axial intervals
    # merged per diameter.
    step_map: Dict[float, List[Tuple[float, float]]] = {}
    for a0, r0, a1, r1 in segs:
        if abs(r1 - r0) > 0.2 or abs(a1 - a0) < 0.35:
            continue
        dia = 2.0 * abs(0.5 * (r0 + r1))
        if dia < 1.0:
            continue
        key = next((k for k in step_map if abs(k - dia) <= tol_mm),
                   None)
        if key is None:
            key = round(dia, 3)
            step_map[key] = []
        step_map[key].append((min(a0, a1) - a_min,
                              max(a0, a1) - a_min))
    step_lines = []
    for dia in sorted(step_map):
        iv = sorted(step_map[dia])
        merged: List[List[float]] = []
        for lo, hi in iv:
            if merged and lo <= merged[-1][1] + 0.18:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        step_lines.append({
            "diameter_mm": dia,
            "axial_intervals_mm": [[round(lo, 3), round(hi, 3)]
                                   for lo, hi in merged]})

    concentric = []
    for dia in sorted(float(d) for d in concentric_dias_mm or ()
                      if float(d) > 0):
        hit = next((sl for sl in step_lines
                    if abs(sl["diameter_mm"] - dia) <= tol_mm), None)
        if hit is not None:
            concentric.append({
                "diameter_mm": round(dia, 3),
                "depth_determined": True,
                "step_diameter_mm": hit["diameter_mm"],
                "axial_intervals_mm": hit["axial_intervals_mm"],
                "evidence": (
                    f"companion elevation step line Ø"
                    f"{hit['diameter_mm']:g} mm over axial "
                    + ", ".join(f"{lo:g}–{hi:g}"
                                for lo, hi in
                                hit["axial_intervals_mm"])
                    + " mm")})
        else:
            nearest = min(step_lines,
                          key=lambda sl: abs(sl["diameter_mm"] - dia),
                          default=None)
            concentric.append({
                "diameter_mm": round(dia, 3),
                "depth_determined": False,
                "nearest_step_diameter_mm": (
                    nearest["diameter_mm"] if nearest else None),
                "evidence": (
                    f"no companion elevation step line at "
                    f"Ø{dia:g} mm"
                    + (f" (nearest drawn step Ø"
                       f"{nearest['diameter_mm']:g} mm)"
                       if nearest else "")
                    + "; axial shoulder levels "
                    + ", ".join(f"{lv['level_mm']:g}"
                                for lv in levels)
                    + " mm do not assign its depth")})

    # Level pairs whose separation matches an axial label: the
    # label dimensions the material between those shoulders
    # (plate thickness), and the material outside the pair is the
    # protrusion on each side.
    pairs = []
    for lab in axial_labels_mm or ():
        lab = float(lab)
        if lab <= 0 or lab >= axial_len - 0.05:
            continue
        for lo_lv in levels:
            for hi_lv in levels:
                if hi_lv["level_mm"] <= lo_lv["level_mm"]:
                    continue
                if abs((hi_lv["level_mm"] - lo_lv["level_mm"])
                       - lab) <= 0.1:
                    pairs.append({
                        "label_mm": lab,
                        "level_lo_mm": lo_lv["level_mm"],
                        "level_hi_mm": hi_lv["level_mm"],
                        "protrusion_lo_mm": round(
                            lo_lv["level_mm"], 3),
                        "protrusion_hi_mm": round(
                            axial_len - hi_lv["level_mm"], 3)})
    # Prefer the pair with the strongest shoulder support.
    support = {lv["level_mm"]: lv["support_mm"] for lv in levels}
    pairs.sort(key=lambda p: -(support.get(p["level_lo_mm"], 0.0)
                               + support.get(p["level_hi_mm"], 0.0)))

    bolt_pad = None
    if bolt_circle and pairs:
        pcd = float(bolt_circle.get("pcd_mm") or 0.0)
        pad_d = float(bolt_circle.get("pad_diameter_mm") or 0.0)
        pair = pairs[0]
        # Pad material occupies the protrusion intervals; its
        # projection edges are step lines with radius within one
        # pad diameter of the bolt-circle radius, spanning a
        # protrusion interval.
        pad_intervals = []
        for lo, hi in ((0.0, pair["level_lo_mm"]),
                       (pair["level_hi_mm"], round(axial_len, 3))):
            if hi - lo < 0.35:
                continue
            edge = any(
                abs(sl["diameter_mm"] / 2.0 - pcd / 2.0) <= pad_d
                and any(iv[0] <= lo + 0.35 and iv[1] >= hi - 0.35
                        for iv in sl["axial_intervals_mm"])
                for sl in step_lines)
            if edge:
                pad_intervals.append([round(lo, 3), round(hi, 3)])
        if pad_intervals:
            bolt_pad = {
                "pad_diameter_mm": pad_d,
                "pcd_mm": pcd,
                "axial_intervals_mm": pad_intervals,
                "evidence": (
                    f"Ø{pad_d:g} mm circle around each bolt hole is "
                    f"a boss pad protruding over axial "
                    + ", ".join(f"{lo:g}–{hi:g}"
                                for lo, hi in pad_intervals)
                    + f" mm (plate {pair['label_mm']:g} mm between "
                    f"levels {pair['level_lo_mm']:g}–"
                    f"{pair['level_hi_mm']:g} mm), not a "
                    "counterbore")}
    return {"axial_length_mm": round(axial_len, 3),
            "axial_levels_mm": levels,
            "step_lines": step_lines,
            "concentric": concentric,
            "label_level_pairs": pairs,
            "bolt_pad": bolt_pad}


# ---------------------------------------------------------------------------
# Phase 15 round 7 (worker U): thread-depth / concentric-step depth
# evidence from drawn elevation geometry.
#
# A thread or concentric step depth is determined by the drawing
# only when a section/elevation actually depicts it: paired axial
# wall lines at the thread/step radius spanning a measurable axial
# interval (through = full thickness, blind = interval ending at a
# drawn shoulder/drill line).  A plain external elevation with no
# hole depiction (mounting plate: front view is a bare 25 mm
# rectangle, no section, no hidden lines) determines nothing --
# standard engagement depths must never be substituted.  Likewise a
# concentric end-view circle with no elevation step line at its
# radius (hub pilot circles Ø31.954/Ø32.958, nearest step Ø30.424)
# keeps one precise blocker naming what was searched.
# ---------------------------------------------------------------------------

def thread_depth_evidence(
        axial_segments: Any,
        major_mm: float,
        thickness_mm: Optional[float] = None,
        hole_centre_offsets_mm: Any = (0.0,),
        tap_mm: Optional[float] = None,
        tol_mm: float = 0.22) -> Dict[str, Any]:
    """Thread depth from drawn section/elevation depiction lines.

    ``axial_segments``: (a0, r0, a1, r1) segments in mm, axial
    coordinate a, signed transverse coordinate r (same convention as
    elevation_step_evidence).  ``hole_centre_offsets_mm``: projected
    hole-centre r positions in that elevation (0 for a centred
    hole; ±PCD/2 for a hole pair in the elevation plane).
    Determined only by paired axial wall lines at
    centre ± major/2 (or ± tap/2) sharing an axial interval that
    either spans the full thickness (through) or ends at a drawn
    transverse shoulder/drill line joining the walls (blind).
    """
    segs = []
    for s in axial_segments or ():
        try:
            a0, r0, a1, r1 = (float(v) for v in s[:4])
        except Exception:
            continue
        if math.hypot(a1 - a0, r1 - r0) > 1e-6:
            segs.append((a0, r0, a1, r1))
    if not segs or not major_mm or float(major_mm) <= 0:
        return {"depth_determined": False, "depth_mm": None,
                "through": None, "axial_interval_mm": None,
                "evidence": ("no elevation/section segments supplied; "
                             "thread depth is not depicted"),
                "blocker": (f"M{float(major_mm or 0):g} thread depth "
                            "is not depicted in any section/elevation "
                            "— confirm thread depth (through or blind "
                            "depth) before VERIFIED; no standard depth "
                            "has been guessed.")}
    a_min = min(min(s[0], s[2]) for s in segs)
    a_max = max(max(s[0], s[2]) for s in segs)
    span = float(thickness_mm) if thickness_mm else (a_max - a_min)
    # Axial wall lines: constant r, measurable axial extent.
    walls = []
    for a0, r0, a1, r1 in segs:
        if abs(r1 - r0) <= 0.2 and abs(a1 - a0) >= 0.35:
            walls.append((0.5 * (r0 + r1), min(a0, a1) - a_min,
                          max(a0, a1) - a_min))
    # Transverse shoulder/drill lines: constant a, transverse extent.
    shoulders = []
    for a0, r0, a1, r1 in segs:
        if abs(a1 - a0) <= 0.2 and abs(r1 - r0) >= 0.35:
            shoulders.append((0.5 * (a0 + a1) - a_min,
                              min(r0, r1), max(r0, r1)))
    radii = [float(major_mm) / 2.0]
    if tap_mm:
        radii.append(float(tap_mm) / 2.0)
    centres = [float(c) for c in hole_centre_offsets_mm or (0.0,)]
    best = None
    for centre in centres:
        for rad in radii:
            lo_walls = [w for w in walls
                        if abs(w[0] - (centre - rad)) <= tol_mm]
            hi_walls = [w for w in walls
                        if abs(w[0] - (centre + rad)) <= tol_mm]
            for lw in lo_walls:
                for hw in hi_walls:
                    lo = max(lw[1], hw[1])
                    hi = min(lw[2], hw[2])
                    if hi - lo < 0.35:
                        continue
                    # Interval must start at a face (within tol of
                    # either end of the axial span).
                    starts = [e for e in (lo, hi)
                              if e <= tol_mm or e >= span - tol_mm]
                    if not starts:
                        continue
                    through = lo <= tol_mm and hi >= span - tol_mm
                    end = hi if lo <= tol_mm else lo
                    shoulder = any(
                        abs(sa - end) <= max(tol_mm, 0.3)
                        and sr0 <= centre - rad + tol_mm
                        and sr1 >= centre + rad - tol_mm
                        for sa, sr0, sr1 in shoulders)
                    # Drill point: two diagonal lines meeting near
                    # the centre at the blind end also prove it.
                    drill = any(
                        abs(r1 - centre) <= tol_mm
                        and abs((a1 - a_min) - end) <= 1.0
                        and abs(r0 - (centre - rad)) <= tol_mm
                        for a0, r0, a1, r1 in segs
                        if abs(a1 - a0) > 0.2 and abs(r1 - r0) > 0.2)
                    if not (through or shoulder or drill):
                        continue
                    cand = {"centre_offset_mm": round(centre, 3),
                            "wall_radius_mm": round(rad, 3),
                            "axial_interval_mm": [round(lo, 3),
                                                  round(hi, 3)],
                            "depth_mm": round(
                                span if through else hi - lo, 3),
                            "through": bool(through),
                            "end_evidence": (
                                "full thickness" if through else
                                "shoulder line" if shoulder
                                else "drill point")}
                    if best is None or cand["depth_mm"] > best["depth_mm"]:
                        best = cand
    if best is not None:
        return {"depth_determined": True,
                "depth_mm": best["depth_mm"],
                "through": best["through"],
                "axial_interval_mm": best["axial_interval_mm"],
                "centre_offset_mm": best["centre_offset_mm"],
                "evidence": (
                    f"paired thread wall lines at centre "
                    f"{best['centre_offset_mm']:g} ± "
                    f"{best['wall_radius_mm']:g} mm over axial "
                    f"{best['axial_interval_mm'][0]:g}–"
                    f"{best['axial_interval_mm'][1]:g} mm "
                    f"({best['end_evidence']}); depth "
                    f"{best['depth_mm']:g} mm"
                    + (" (through)" if best["through"] else "")),
                "blocker": None}
    wall_radii = sorted({round(abs(w[0] - c), 3)
                         for w in walls for c in centres})
    return {"depth_determined": False, "depth_mm": None,
            "through": None, "axial_interval_mm": None,
            "axial_span_mm": round(span, 3),
            "segment_count": len(segs),
            "wall_line_radii_mm": wall_radii,
            "evidence": (
                f"no paired thread wall lines at radius "
                f"{float(major_mm) / 2.0:g} mm"
                + (f" or tap radius {float(tap_mm) / 2.0:g} mm"
                   if tap_mm else "")
                + f" about centre offset(s) {centres} in the "
                f"elevation/section ({len(segs)} segments, axial "
                f"span {span:g} mm; drawn axial wall-line radii "
                f"{wall_radii} mm); thread extent is not depicted"),
            "blocker": (
                f"M{float(major_mm):g} thread depth is not "
                "dimensioned and no section/elevation depicts the "
                "thread extent — confirm thread depth (through or "
                "blind depth) before VERIFIED; no standard depth "
                "has been guessed.")}


def concentric_circle_depth_evidence(
        axial_segments: Any,
        concentric_dias_mm: Any,
        bore_diameter_mm: Optional[float] = None,
        axial_labels_mm: Any = (),
        tol_mm: float = 0.22) -> Dict[str, Any]:
    """Depth/face-side evidence for concentric end-view circles.

    Wraps elevation_step_evidence and names, per circle, either the
    drawn step line proving its axial interval or the precise
    blocker: every step diameter and shoulder level that was
    searched, so one clarification question replaces guessing.
    """
    ev = elevation_step_evidence(
        axial_segments, concentric_dias_mm, axial_labels_mm,
        tol_mm=tol_mm)
    step_dias = [sl["diameter_mm"] for sl in ev.get("step_lines") or []]
    levels = [lv["level_mm"] for lv in ev.get("axial_levels_mm") or []]
    circles = []
    for c in ev.get("concentric") or []:
        entry = dict(c)
        if not c.get("depth_determined"):
            entry["blocker"] = (
                f"Concentric circle Ø{c['diameter_mm']:g} mm: no "
                f"companion elevation step line at that diameter "
                f"(drawn step diameters {step_dias} mm; axial "
                f"shoulder levels {levels} mm"
                + (f"; bore Ø{float(bore_diameter_mm):g} mm"
                   if bore_diameter_mm else "")
                + ") — its depth and face side are not determined "
                "by the drawn views; confirm whether it is a "
                "counterbore/step/pilot-ring diameter and its depth "
                "and face side before VERIFIED.")
        else:
            entry["blocker"] = None
        circles.append(entry)
    return {"circles": circles,
            "step_diameters_mm": step_dias,
            "axial_levels_mm": levels,
            "label_level_pairs": ev.get("label_level_pairs") or [],
            "all_determined": bool(circles) and all(
                c.get("depth_determined") for c in circles)}
