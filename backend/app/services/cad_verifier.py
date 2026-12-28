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
    """Rasterize true orthographic 2D projection mask of the 3D solid (no perspective distortion!)."""
    import cv2

    mask = np.zeros((size, size), dtype=np.uint8)
    if verts.size == 0 or idxs.size == 0:
        return mask
    u = verts[:, ax_u]
    v = verts[:, ax_v]
    umin, umax = float(u.min()), float(u.max())
    vmin, vmax = float(v.min()), float(v.max())
    span = max(umax - umin, vmax - vmin, 1e-3)
    pad = size * 0.06
    scale = (size - 2.0 * pad) / span
    ox = (size - (umax - umin) * scale) / 2.0
    oy = (size - (vmax - vmin) * scale) / 2.0

    pu = np.round((u - umin) * scale + ox).astype(np.int32)
    pv = np.round((vmax - v) * scale + oy).astype(np.int32)
    pts = np.stack([pu, pv], axis=1)
    for tri in idxs:
        cv2.fillConvexPoly(mask, pts[tri], 255)
    return mask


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


def _compute_aligned_view_comparison(
    original_image_path: Optional[Path],
    view_bounds: Optional[Dict[str, Any]],
    cad_result: Dict[str, Any],
    proj_axes: Tuple[int, int] = (0, 2),
    canvas_size: int = 220,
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
                if _is_void_ring(gi, max_area_frac=0.88):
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
            if depth > 4 or not _is_void_ring(ci, max_area_frac=max_area_frac,
                                              allow_slot=allow_slot):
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
                if partitioned_face and not _is_circular_void_face(ci):
                    return
            cv2.drawContours(dm_raw, [cnts[ci] - np.array([[[bx, by]]])], -1, 0, thickness=-1)
            if allow_slot:
                cv2.drawContours(ring_void_mask,
                                 [cnts[ci] - np.array([[[bx, by]]])],
                                 -1, 255, thickness=-1)

        slot_void_mask = None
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
            # (b) extra depth-1 white interiors (bridged by centerlines/leaders).
            # Compact rings only: depth-1 rectangles are usually material
            # compartments partitioned by bore/step lines in an elevation
            # (flanged-bushing front), not enclosed window rings. Slot/
            # window punching applies to depth-2 rings inside the main
            # interior, where the ring is fully enclosed by material.
            for ci in direct_children:
                if ci != main_int_idx and ci not in _slot_void_set:
                    _punch_hole_or_descend(
                        ci, max_area_frac=0.65, allow_slot=False,
                        partitioned_face=partitioned_face)
            # (a) detached depth-2 closed hole/bore rings sitting strictly inside main_int_idx
            if main_int_idx not in _slot_void_set:
                for gi in _children_of(main_int_idx):
                    _punch_hole_or_descend(gi, max_area_frac=0.88)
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
        # Use the exact same float padding (6%) as `_project_silhouette_mask()` so thin-walled
        # brackets/channels align pixel-for-pixel instead of shifting by 4% (8 px) across scales!
        pad = canvas_size * 0.06
        usable = canvas_size - 2.0 * pad
        sd = usable / float(max(bw, bh))
        rw, rh = max(1, int(round(bw * sd))), max(1, int(round(bh * sd)))
        d_res = cv2.resize(dm_raw, (rw, rh), interpolation=cv2.INTER_NEAREST)
        canvas_d = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
        ox = (canvas_size - rw) // 2
        oy = (canvas_size - rh) // 2
        canvas_d[oy:oy + rh, ox:ox + rw] = d_res

        verts = np.array(cad_result["mesh"]["vertices"], dtype=np.float64).reshape(-1, 3)
        idxs = np.array(cad_result["mesh"]["indices"], dtype=np.int32).reshape(-1, 3)
        canvas_m0 = _project_silhouette_mask(verts, idxs, proj_axes[0], proj_axes[1], size=canvas_size)

        # Test 0°/90°/180°/270° rotation invariance to handle view orientation ambiguity fairly
        best_iou, best_rot, best_cov = -1.0, 0, 0.0
        edge_d = cv2.Canny(canvas_d, 60, 160)
        for rot_deg, rot_code in ((0, None), (90, cv2.ROTATE_90_CLOCKWISE), (180, cv2.ROTATE_180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)):
            cm = canvas_m0 if rot_code is None else cv2.rotate(canvas_m0, rot_code)
            inter = int(np.logical_and(canvas_d > 0, cm > 0).sum())
            union = int(np.logical_or(canvas_d > 0, cm > 0).sum())
            iou = (inter / float(union)) if union > 0 else 0.0
            if iou > best_iou:
                best_iou = iou
                best_rot = rot_deg
                edge_m = cv2.dilate(cv2.Canny(cm, 60, 160), np.ones((5, 5), np.uint8), iterations=1)
                denom = max(1, int((edge_d > 0).sum()))
                best_cov = float(np.logical_and(edge_d > 0, edge_m > 0).sum()) / float(denom) * 100.0

        out["available"] = True
        out["silhouette_iou"] = round(best_iou, 3)
        out["contour_coverage_pct"] = round(best_cov, 1)
        out["best_rotation_deg"] = best_rot
        # Aspect deviation must use the same orientation as the winning
        # IoU rotation: a side elevation drawn as a vertical strip
        # (best rotation 90°) has reciprocal h/w vs the model projection.
        # Comparing unrotated aspects marked IoU-0.93 strips WARN.
        # Threshold (15%) unchanged.
        if model_ar and draw_ar:
            eff_draw_ar = draw_ar if best_rot in (0, 180) else 1.0 / draw_ar
            out["effective_drawing_aspect_h_over_w"] = round(eff_draw_ar, 3)
            out["aspect_deviation_pct"] = round(
                abs(model_ar - eff_draw_ar) / eff_draw_ar * 100.0, 1
            )
        ar_ok = out["aspect_deviation_pct"] is not None and out["aspect_deviation_pct"] <= 15.0
        out["status"] = "PASS" if (best_iou >= 0.78 and ar_ok) else ("WARN" if best_iou >= 0.55 else "FAIL")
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

    front_cmp = _compute_aligned_view_comparison(original_image_path, vb.get("front"), cad_result, proj_axes=(0, 2))
    side_cmp = _compute_aligned_view_comparison(original_image_path, vb.get("side"), cad_result, proj_axes=(1, 2))
    top_cmp = _compute_aligned_view_comparison(original_image_path, vb.get("top"), cad_result, proj_axes=(0, 1))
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
    check_a_evidence = "front projection" if front_cmp["available"] else "front contour aspect"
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
