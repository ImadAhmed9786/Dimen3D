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
    except Exception:
        pass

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
) -> Dict[str, Any]:
    """Run all CHECK A–F verifications and render the 6-panel orthographic + section proof image."""
    integrity = run_solid_integrity_checks(part, cad_result)
    section = extract_section_slice(part, plane_name=section_plane, offset=section_offset)
    dim_check = check_explicit_dimensions(explicit_dims, cad_result, integrity)
    contour = compute_contour_comparison(original_image_path, front_view_bounds, cad_result)

    missing_list = list(missing_dimensions or [])

    # Strict honest status gate (Section 7): NEVER report VERIFIED just because solid is watertight!
    if integrity["status"] != "PASS" or dim_check["failed_count"] > 0:
        accuracy_status = "NEEDS_CORRECTION"
    elif critic_verdict == "VERIFIED" and section["status"] == "PASS" and not missing_list:
        accuracy_status = "VERIFIED"
    elif critic_verdict == "INSUFFICIENT_INFO" or (not explicit_dims and not critic_verdict):
        accuracy_status = "INSUFFICIENT_INFO"
    else:
        # Offline / unverified by visual critic OR critic requested corrections
        accuracy_status = "NEEDS_CORRECTION"

    render_verification_sheet(
        original_image_path=original_image_path,
        cad_result=cad_result,
        sec_info=section,
        out_path=out_image_path,
        title=title,
        status_label=accuracy_status,
        iteration=iteration,
    )

    # Strip raw numpy loop arrays before returning JSON-serializable report
    section_meta = {k: v for k, v in section.items() if k != "loops"}

    return {
        "accuracy_status": accuracy_status,
        "verification_image_path": str(out_image_path),
        "checks": {
            "CHECK_A_FRONT_PROJECTION": {
                "status": "PASS" if contour.get("aspect_deviation_pct") is not None and contour["aspect_deviation_pct"] <= 15 else "WARN",
                "model_extents_mm": [
                    round(float(cad_result["properties"]["bounding_box"]["size_x"]), 2),
                    round(float(cad_result["properties"]["bounding_box"]["size_z"]), 2),
                ],
                "contour_metrics": contour,
            },
            "CHECK_B_SIDE_PROJECTION": {
                "status": "INFO",
                "model_extents_mm": [
                    round(float(cad_result["properties"]["bounding_box"]["size_y"]), 2),
                    round(float(cad_result["properties"]["bounding_box"]["size_z"]), 2),
                ],
            },
            "CHECK_C_TOP_PROJECTION": {
                "status": "INFO",
                "model_extents_mm": [
                    round(float(cad_result["properties"]["bounding_box"]["size_x"]), 2),
                    round(float(cad_result["properties"]["bounding_box"]["size_y"]), 2),
                ],
            },
            "CHECK_D_SECTION_CUT": section_meta,
            "CHECK_E_DIMENSIONS": dim_check,
            "CHECK_F_SOLID_INTEGRITY": integrity,
        },
        "missing_dimensions": missing_list,
    }
