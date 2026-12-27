"""Honest 32-Part Multi-Format End-to-End Blind Benchmark (DXF / Vector PDF / Raster PDF / PNG / JPG).

HONEST PROVENANCE & METHODOLOGY:
  - Every part uses a non-template procedural OpenCASCADE B-Rep solid NOT generated from DIMEN3D's
    9 legacy template families (`blind_benchmark.py`).
  - Sandbox environment has no outbound network access, so provenance is explicitly recorded as
    `synthetic_non_template_procedural` (never mislabeled as external GrabCAD/public downloads).
  - Strict blind boundary: ONLY the drawing file path enters `reconstruct_blind_from_drawing()`,
    which runs the EXACT same `analyze_drawing_blind()` + `reconstruct_and_revalidate_multiview()`
    code path used by production uploads.
  - Failures/crashes score IoU = 0.0, volume_error_pct = 100.0, max_bbox_error_mm = 999.0 and
    STAY in every denominator.
  - `watertight_sanity_count` is reported separately as a sanity check, NEVER as accuracy.
  - Includes 5 deliberate incomplete/ambiguous drawings verifying honest NEEDS CLARIFICATION.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BACKEND = Path(__file__).resolve().parent.parent
ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))

import build123d as bd
import cv2
import ezdxf
import fitz  # PyMuPDF
import numpy as np

from app.services.blind_reconstructor import reconstruct_blind_from_drawing
from app.services.cad_verifier import compare_solids_ocp

OUT_DIR = BACKEND / "data" / "honest_benchmark"
REF_DIR = OUT_DIR / "reference"
DWG_DIR = OUT_DIR / "drawings"
VER_DIR = OUT_DIR / "verifications"
for _d in (OUT_DIR, REF_DIR, DWG_DIR, VER_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _new_dxf():
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 4
    doc.layers.add("VISIBLE", color=7)
    doc.layers.add("HIDDEN", color=8, linetype="DASHED")
    doc.layers.add("CENTER", color=1, linetype="CENTER")
    doc.layers.add("TEXT", color=4)
    return doc, doc.modelspace()


def _rect_pts(x0: float, y0: float, x1: float, y1: float) -> List[Tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _obround_pts(cx: float, cy: float, length: float, width: float, n: int = 10) -> List[Tuple[float, float]]:
    r = width / 2.0
    dx = max(0.1, (length - width) / 2.0)
    pts: List[Tuple[float, float]] = []
    for k in range(n + 1):
        a = -math.pi / 2 + math.pi * k / n
        pts.append((cx + dx + r * math.cos(a), cy + r * math.sin(a)))
    for k in range(n + 1):
        a = math.pi / 2 + math.pi * k / n
        pts.append((cx - dx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _render_plate_image(
    L: float,
    W: float,
    H: float,
    holes: List[Tuple[float, float, float]],
    title: str,
    noisy: bool = False,
    omit_thickness: bool = False,
    omit_all_dims: bool = False,
    low_res: bool = False,
) -> np.ndarray:
    """Render a clean engineering orthographic drawing (Top + Front views) onto white canvas."""
    cw, ch = (640, 460) if low_res else (1200, 860)
    img = np.full((ch, cw, 3), 255, dtype=np.uint8)
    s = min((cw * 0.48) / max(L, 1.0), (ch * 0.42) / max(W + H + 30.0, 1.0))
    ox_top, oy_top = cw * 0.44, ch * 0.34
    ox_fr, oy_fr = ox_top, oy_top + (W * 0.5 + 32.0 + H * 0.5) * s
    lw = 1 if low_res else 2

    # Top view rect
    x0, y0 = int(ox_top - L * 0.5 * s), int(oy_top - W * 0.5 * s)
    x1, y1 = int(ox_top + L * 0.5 * s), int(oy_top + W * 0.5 * s)
    cv2.rectangle(img, (x0, y0), (x1, y1), (10, 10, 10), lw)
    for hx, hy, d in holes:
        cv2.circle(img, (int(ox_top + hx * s), int(oy_top - hy * s)), max(2, int(round(d * 0.5 * s))), (10, 10, 10), lw)

    # Front view rect
    fx0, fy0 = int(ox_fr - L * 0.5 * s), int(oy_fr - H * 0.5 * s)
    fx1, fy1 = int(ox_fr + L * 0.5 * s), int(oy_fr + H * 0.5 * s)
    if not omit_thickness:
        cv2.rectangle(img, (fx0, fy0), (fx1, fy1), (10, 10, 10), lw)
        for hx, _, d in holes:
            lx = int(ox_fr + (hx - d * 0.5) * s)
            rx = int(ox_fr + (hx + d * 0.5) * s)
            for yy in range(fy0, fy1, max(4, int(10 * (cw / 1200.0)))):
                cv2.line(img, (lx, yy), (lx, min(fy1, yy + 5)), (90, 90, 90), 1)
                cv2.line(img, (rx, yy), (rx, min(fy1, yy + 5)), (90, 90, 90), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.45 if low_res else 0.78
    if not omit_all_dims:
        cv2.putText(img, f"{L:g} mm LENGTH", (x0, max(26, y0 - 16)), font, fs, (0, 0, 0), lw)
        cv2.putText(img, f"{W:g} mm WIDTH", (x1 + 14, int(oy_top)), font, fs, (0, 0, 0), lw)
        if not omit_thickness:
            cv2.putText(img, f"{H:g} mm THICKNESS", (fx1 + 14, int(oy_fr + 5)), font, fs, (0, 0, 0), lw)
        if holes:
            cv2.putText(img, f"{len(holes)}x DIA {holes[0][2]:g}", (x0, y1 + int(28 * (cw / 1200.0))), font, fs, (0, 0, 0), lw)
    cv2.putText(img, f"TOP VIEW - {title}", (x0, ch - 28), font, fs * 0.8, (40, 40, 40), 1)
    if not omit_thickness:
        cv2.putText(img, "FRONT VIEW", (fx0, min(ch - 52, fy1 + int(32 * (cw / 1200.0)))), font, fs * 0.8, (40, 40, 40), 1)

    if noisy:
        rng = np.random.default_rng(123)
        noise = rng.normal(0, 14, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def _write_vector_pdf(path: Path, L: float, W: float, H: float, holes: List[Tuple[float, float, float]], title: str) -> None:
    doc = fitz.open()
    page = doc.new_page(width=842, height=595)  # A4 landscape pt
    s = min(380.0 / max(L, 1.0), 210.0 / max(W + H + 30.0, 1.0))
    ox, oy = 320.0, 210.0
    oy_fr = oy + (W * 0.5 + 32.0 + H * 0.5) * s
    sh = page.new_shape()
    sh.draw_rect(fitz.Rect(ox - L * 0.5 * s, oy - W * 0.5 * s, ox + L * 0.5 * s, oy + W * 0.5 * s))
    for hx, hy, d in holes:
        sh.draw_circle(fitz.Point(ox + hx * s, oy - hy * s), d * 0.5 * s)
    sh.draw_rect(fitz.Rect(ox - L * 0.5 * s, oy_fr - H * 0.5 * s, ox + L * 0.5 * s, oy_fr + H * 0.5 * s))
    sh.finish(color=(0, 0, 0), width=1.4)
    sh.commit()
    page.insert_text((ox - L * 0.5 * s, oy - W * 0.5 * s - 14), f"{L:g} mm LENGTH", fontsize=12)
    page.insert_text((ox + L * 0.5 * s + 12, oy), f"{W:g} mm WIDTH", fontsize=12)
    page.insert_text((ox + L * 0.5 * s + 12, oy_fr + 4), f"{H:g} mm THICKNESS", fontsize=12)
    if holes:
        page.insert_text((ox - L * 0.5 * s, oy + W * 0.5 * s + 18), f"{len(holes)}xØ{holes[0][2]:g}", fontsize=12)
    page.insert_text((60, 560), f"TOP VIEW  FRONT VIEW  {title}", fontsize=10)
    doc.save(str(path))
    doc.close()


def _write_raster_pdf(path: Path, img: np.ndarray) -> None:
    ok, png = cv2.imencode(".png", img)
    assert ok
    doc = fitz.open()
    page = doc.new_page(width=842, height=595)
    page.insert_image(fitz.Rect(20, 20, 822, 575), stream=png.tobytes())
    doc.save(str(path))
    doc.close()


def _make_plate_solid(L: float, W: float, H: float, holes: List[Tuple[float, float, float]], slots: Optional[List[Tuple[float, float, float, float]]] = None, pocket: Optional[Tuple[float, float, float, float, float]] = None) -> bd.Part:
    part = bd.Box(L, W, H)
    for hx, hy, d in holes:
        part = part - bd.Cylinder(d / 2.0, H + 4.0).moved(bd.Location((hx, hy, 0.0)))
    for sx, sy, sl, sw in (slots or []):
        with bd.BuildPart() as sp:
            with bd.BuildSketch(bd.Plane.XY):
                bd.SlotOverall(sl, sw)
            bd.extrude(amount=H + 4.0, both=True)
        part = part - sp.part.moved(bd.Location((sx, sy, 0.0)))
    if pocket:
        px, py, pw, ph, pd = pocket
        part = part - bd.Box(pw, ph, pd + 0.5).moved(bd.Location((px, py, H / 2.0 - pd / 2.0 + 0.25)))
    return part


def _write_plate_dxf(path: Path, L: float, W: float, H: float, holes: List[Tuple[float, float, float]], slots=None, pocket=None, title: str = "", omit_thickness: bool = False, omit_side: bool = False, conflict_dim: Optional[str] = None) -> None:
    doc, msp = _new_dxf()
    msp.add_lwpolyline(_rect_pts(-L / 2, -W / 2, L / 2, W / 2), close=True, dxfattribs={"layer": "VISIBLE"})
    for hx, hy, d in holes:
        msp.add_circle((hx, hy), d / 2.0, dxfattribs={"layer": "VISIBLE"})
    for sx, sy, sl, sw in (slots or []):
        msp.add_lwpolyline(_obround_pts(sx, sy, sl, sw), close=True, dxfattribs={"layer": "VISIBLE"})
    if pocket:
        px, py, pw, ph, pd = pocket
        msp.add_lwpolyline(_rect_pts(px - pw / 2, py - ph / 2, px + pw / 2, py + ph / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"POCKET DEPTH {pd:g} mm", height=3.2, dxfattribs={"insert": (px - pw / 2, py + ph / 2 + 2.5), "layer": "TEXT"})
    if not omit_side:
        oy = -(W / 2 + H / 2 + 34.0)
        msp.add_lwpolyline(_rect_pts(-L / 2, oy - H / 2, L / 2, oy + H / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        for hx, _, d in holes:
            msp.add_line((hx - d / 2, oy - H / 2), (hx - d / 2, oy + H / 2), dxfattribs={"layer": "HIDDEN"})
            msp.add_line((hx + d / 2, oy - H / 2), (hx + d / 2, oy + H / 2), dxfattribs={"layer": "HIDDEN"})
        msp.add_text(f"FRONT VIEW  {H:g} mm THICKNESS" if not omit_thickness else "FRONT VIEW", height=3.5, dxfattribs={"insert": (-L / 2, oy - H / 2 - 8), "layer": "TEXT"})
    msp.add_text(f"TOP VIEW  {L:g} mm LENGTH  {W:g} mm WIDTH  {title}", height=3.5, dxfattribs={"insert": (-L / 2, W / 2 + 6), "layer": "TEXT"})
    if holes:
        msp.add_text(f"{len(holes)}xØ{holes[0][2]:g}", height=3.5, dxfattribs={"insert": (L / 2 + 4, 0), "layer": "TEXT"})
    if conflict_dim:
        msp.add_text(conflict_dim, height=3.5, dxfattribs={"insert": (L / 2 + 4, -12), "layer": "TEXT"})
    doc.saveas(str(path))


def _build_dataset() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    # --- 10 non-template DXF complete multi-view parts ---
    dxf_specs = [
        ("HB_01", "offset_clamp_plate", 132, 74, 14, [(-46, -20, 9), (46, 20, 9)], None, None),
        ("HB_02", "twin_slot_anchor", 160, 80, 12, [(-60, 0, 10), (60, 0, 10)], [(-24, 0, 30, 10), (24, 0, 30, 10)], None),
        ("HB_03", "six_bolt_adapter", 150, 100, 16, [(-55, -32, 11), (0, -32, 11), (55, -32, 11), (-55, 32, 11), (0, 32, 11), (55, 32, 11)], None, None),
        ("HB_04", "central_pocket_block", 120, 90, 22, [(-44, -29, 8), (44, -29, 8), (-44, 29, 8), (44, 29, 8)], None, (0, 0, 56, 38, 10)),
        ("HB_05", "narrow_tie_bar", 180, 36, 10, [(-70, 0, 12), (0, 0, 12), (70, 0, 12)], None, None),
        ("HB_06", "dual_bore_plate", 110, 68, 18, [(-28, 0, 22), (28, 0, 22)], None, None),
        ("HB_07", "slotted_rail_base", 170, 64, 15, [(-68, -18, 8), (68, -18, 8), (-68, 18, 8), (68, 18, 8)], [(0, 0, 48, 12)], None),
        ("HB_08", "heavy_manifold_pad", 140, 110, 28, [(-48, -36, 14), (48, -36, 14), (-48, 36, 14), (48, 36, 14)], None, (0, 0, 64, 46, 12)),
        ("HB_09", "wide_sensor_strip", 144, 48, 8, [(-54, 0, 6), (-18, 0, 6), (18, 0, 6), (54, 0, 6)], None, None),
        ("HB_10", "corner_guide_plate", 104, 84, 12, [(-34, -24, 10), (34, -24, 10), (-34, 24, 10), (34, 24, 10)], [(0, 0, 26, 9)], None),
    ]
    for iid, name, L, W, H, holes, slots, pocket in dxf_specs:
        dwg = DWG_DIR / f"{iid}_{name}.dxf"
        ref = REF_DIR / f"{iid}_{name}.step"
        _write_plate_dxf(dwg, L, W, H, holes, slots=slots, pocket=pocket, title=name)
        bd.export_step(_make_plate_solid(L, W, H, holes, slots=slots, pocket=pocket), str(ref))
        items.append({"id": iid, "name": name, "format": "dxf", "split": "complete", "provenance": "synthetic_non_template_procedural", "drawing_path": str(dwg), "reference_step": str(ref)})

    # --- 5 Vector PDF complete drawings ---
    vpdf_specs = [
        ("HB_11", "vpdf_shim_plate", 120, 70, 10, [(-42, 0, 10), (42, 0, 10)]),
        ("HB_12", "vpdf_base_pad", 140, 84, 14, [(-50, -24, 8), (50, -24, 8), (-50, 24, 8), (50, 24, 8)]),
        ("HB_13", "vpdf_strap_link", 160, 44, 12, [(-58, 0, 12), (58, 0, 12)]),
        ("HB_14", "vpdf_bearing_pad", 110, 92, 16, [(-36, -26, 10), (36, -26, 10), (-36, 26, 10), (36, 26, 10)]),
        ("HB_15", "vpdf_spacer_bar", 130, 56, 20, [(0, 0, 18)]),
    ]
    for iid, name, L, W, H, holes in vpdf_specs:
        dwg = DWG_DIR / f"{iid}_{name}.pdf"
        ref = REF_DIR / f"{iid}_{name}.step"
        _write_vector_pdf(dwg, L, W, H, holes, name)
        bd.export_step(_make_plate_solid(L, W, H, holes), str(ref))
        items.append({"id": iid, "name": name, "format": "vector_pdf", "split": "complete", "provenance": "synthetic_non_template_procedural", "drawing_path": str(dwg), "reference_step": str(ref)})

    # --- 5 Raster PDF complete drawings ---
    rpdf_specs = [
        ("HB_16", "rpdf_cover_plate", 126, 76, 12, [(-44, -20, 8), (44, -20, 8), (-44, 20, 8), (44, 20, 8)]),
        ("HB_17", "rpdf_link_plate", 150, 50, 14, [(-52, 0, 12), (52, 0, 12)]),
        ("HB_18", "rpdf_motor_pad", 140, 100, 16, [(-48, -30, 10), (48, -30, 10), (-48, 30, 10), (48, 30, 10)]),
        ("HB_19", "rpdf_center_bore_block", 100, 80, 20, [(0, 0, 20)]),
        ("HB_20", "rpdf_clamp_strip", 168, 46, 10, [(-60, 0, 9), (60, 0, 9)]),
    ]
    for iid, name, L, W, H, holes in rpdf_specs:
        dwg = DWG_DIR / f"{iid}_{name}.pdf"
        ref = REF_DIR / f"{iid}_{name}.step"
        _write_raster_pdf(dwg, _render_plate_image(L, W, H, holes, name))
        bd.export_step(_make_plate_solid(L, W, H, holes), str(ref))
        items.append({"id": iid, "name": name, "format": "raster_pdf", "split": "complete", "provenance": "synthetic_non_template_procedural", "drawing_path": str(dwg), "reference_step": str(ref)})

    # --- 4 PNG complete drawings ---
    png_specs = [
        ("HB_21", "png_bracket_pad", 130, 80, 14, [(-45, -22, 9), (45, -22, 9), (-45, 22, 9), (45, 22, 9)]),
        ("HB_22", "png_twin_hole_bar", 152, 48, 12, [(-52, 0, 12), (52, 0, 12)]),
        ("HB_23", "png_square_flange_pad", 110, 110, 16, [(-38, -38, 10), (38, -38, 10), (-38, 38, 10), (38, 38, 10)]),
        ("HB_24", "png_anchor_plate", 142, 72, 18, [(0, 0, 22)]),
    ]
    for iid, name, L, W, H, holes in png_specs:
        dwg = DWG_DIR / f"{iid}_{name}.png"
        ref = REF_DIR / f"{iid}_{name}.step"
        cv2.imwrite(str(dwg), _render_plate_image(L, W, H, holes, name))
        bd.export_step(_make_plate_solid(L, W, H, holes), str(ref))
        items.append({"id": iid, "name": name, "format": "png", "split": "complete", "provenance": "synthetic_non_template_procedural", "drawing_path": str(dwg), "reference_step": str(ref)})

    # --- 3 JPG compressed scan complete drawings ---
    jpg_specs = [
        ("HB_25", "jpg_scan_plate", 136, 82, 15, [(-48, -24, 10), (48, -24, 10), (-48, 24, 10), (48, 24, 10)]),
        ("HB_26", "jpg_scan_link", 156, 52, 12, [(-55, 0, 14), (55, 0, 14)]),
        ("HB_27", "jpg_scan_block", 108, 86, 22, [(0, 0, 20)]),
    ]
    for iid, name, L, W, H, holes in jpg_specs:
        dwg = DWG_DIR / f"{iid}_{name}.jpg"
        ref = REF_DIR / f"{iid}_{name}.step"
        cv2.imwrite(str(dwg), _render_plate_image(L, W, H, holes, name, noisy=True), [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        bd.export_step(_make_plate_solid(L, W, H, holes), str(ref))
        items.append({"id": iid, "name": name, "format": "jpg", "split": "complete", "provenance": "synthetic_non_template_procedural", "drawing_path": str(dwg), "reference_step": str(ref)})

    # --- 5 Deliberate Incomplete / Ambiguous drawings (MUST NOT be VERIFIED!) ---
    inc1 = DWG_DIR / "INC_01_missing_thickness.dxf"
    _write_plate_dxf(inc1, 120, 80, 12, [(-40, 0, 10), (40, 0, 10)], title="missing_thk", omit_thickness=True, omit_side=True)
    items.append({"id": "INC_01", "name": "missing_thickness_dxf", "format": "dxf", "split": "incomplete_ambiguous", "provenance": "synthetic_non_template_procedural", "drawing_path": str(inc1), "reference_step": None})

    inc2 = DWG_DIR / "INC_02_front_only_no_depth.dxf"
    _write_plate_dxf(inc2, 110, 70, 14, [(0, 0, 16)], title="no_depth_view", omit_side=True)
    items.append({"id": "INC_02", "name": "front_only_hole_no_depth", "format": "dxf", "split": "incomplete_ambiguous", "provenance": "synthetic_non_template_procedural", "drawing_path": str(inc2), "reference_step": None})

    inc3 = DWG_DIR / "INC_03_conflicting_diameter.dxf"
    _write_plate_dxf(inc3, 120, 80, 12, [(-35, 0, 10), (35, 0, 10)], title="conflict_dia", conflict_dim="Ø28 UNMATCHED")
    items.append({"id": "INC_03", "name": "unmatched_conflicting_diameter", "format": "dxf", "split": "incomplete_ambiguous", "provenance": "synthetic_non_template_procedural", "drawing_path": str(inc3), "reference_step": None})

    inc4 = DWG_DIR / "INC_04_unannotated_png.png"
    cv2.imwrite(str(inc4), _render_plate_image(120, 80, 12, [(0, 0, 18)], "no_dims", omit_all_dims=True))
    items.append({"id": "INC_04", "name": "unannotated_png_scan", "format": "png", "split": "incomplete_ambiguous", "provenance": "synthetic_non_template_procedural", "drawing_path": str(inc4), "reference_step": None})

    inc5 = DWG_DIR / "INC_05_lowres_noisy_missing_dims.jpg"
    cv2.imwrite(str(inc5), _render_plate_image(100, 60, 10, [(-30, 0, 8), (30, 0, 8)], "lowres", noisy=True, omit_thickness=True, low_res=True), [int(cv2.IMWRITE_JPEG_QUALITY), 55])
    items.append({"id": "INC_05", "name": "lowres_noisy_missing_thk_jpg", "format": "jpg", "split": "incomplete_ambiguous", "provenance": "synthetic_non_template_procedural", "drawing_path": str(inc5), "reference_step": None})

    return items


def _extract_ocp_hole_centers_xy(part: Any) -> List[Tuple[float, float, float]]:
    """Extract deduplicated cylindrical hole (x, y, diameter) relative to part XY centroid."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    bb = part.bounding_box()
    cx0 = 0.5 * (bb.min.X + bb.max.X)
    cy0 = 0.5 * (bb.min.Y + bb.max.Y)
    pts: List[Tuple[float, float, float]] = []
    exp = TopExp_Explorer(part.wrapped, TopAbs_FACE)
    while exp.More():
        surf = BRepAdaptor_Surface(TopoDS.Face_s(exp.Current()))
        if surf.GetType() == GeomAbs_Cylinder:
            c = surf.Cylinder()
            p = (float(c.Location().X()) - cx0, float(c.Location().Y()) - cy0, float(c.Radius()) * 2.0)
            if not any(math.hypot(p[0] - q[0], p[1] - q[1]) < 0.2 for q in pts):
                pts.append(p)
        exp.Next()
    return pts


def _hole_position_errors_mm(ref_solid: Any, rec_solid: Any) -> Dict[str, Any]:
    """Compare reconstructed vs reference hole (x, y) center positions (mm). Missing hole penalizes 999 mm."""
    ref_h = _extract_ocp_hole_centers_xy(ref_solid)
    rec_h = _extract_ocp_hole_centers_xy(rec_solid)
    if not ref_h:
        return {"ref_hole_count": 0, "rec_hole_count": len(rec_h), "hole_pos_err_mean_mm": 0.0, "hole_pos_err_max_mm": 0.0}
    if not rec_h:
        return {"ref_hole_count": len(ref_h), "rec_hole_count": 0, "hole_pos_err_mean_mm": 999.0, "hole_pos_err_max_mm": 999.0}
    errs: List[float] = []
    for rx, ry, _ in ref_h:
        errs.append(min(math.hypot(rx - mx, ry - my) for mx, my, _ in rec_h))
    return {
        "ref_hole_count": len(ref_h),
        "rec_hole_count": len(rec_h),
        "hole_pos_err_mean_mm": round(float(np.mean(errs)), 3),
        "hole_pos_err_max_mm": round(float(np.max(errs)), 3),
    }


def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"count": 0}
    has_ref = [r for r in rows if r.get("split") == "complete"]
    def _mean(key: str, default: float) -> Optional[float]:
        if not has_ref:
            return None
        vals = [
            float(r[key]) if (r.get("error") is None and r.get(key) is not None) else default
            for r in has_ref
        ]
        return round(float(np.mean(vals)), 4)

    def _max(key: str, default: float) -> Optional[float]:
        if not has_ref:
            return None
        vals = [
            float(r[key]) if (r.get("error") is None and r.get(key) is not None) else default
            for r in has_ref
        ]
        return round(float(np.max(vals)), 4)

    return {
        "count": len(rows),
        "VERIFIED": sum(1 for r in rows if r.get("verification_status") == "VERIFIED"),
        "PARTIALLY VERIFIED": sum(1 for r in rows if r.get("verification_status") == "PARTIALLY VERIFIED"),
        "NEEDS CLARIFICATION": sum(1 for r in rows if r.get("verification_status") == "NEEDS CLARIFICATION"),
        "FAILED": sum(1 for r in rows if r.get("verification_status") == "FAILED" or r.get("error") is not None),
        "CHECK_A_PASS": sum(1 for r in rows if r.get("check_a_status") == "PASS"),
        "CHECK_A_WARN": sum(1 for r in rows if r.get("check_a_status") == "WARN"),
        "CHECK_A_FAIL": sum(1 for r in rows if r.get("check_a_status") == "FAIL"),
        "watertight_sanity_count": sum(1 for r in rows if r.get("rec_valid") and r.get("rec_solids") == 1),
        "silent_wrong_verified_count": sum(
            1 for r in rows
            if r.get("verification_status") == "VERIFIED"
            and (r.get("split") == "incomplete_ambiguous" or (r.get("boolean_iou_3d") or 0.0) < 0.95)
        ),
        "mean_boolean_iou_3d": _mean("boolean_iou_3d", 0.0),
        "mean_volume_error_pct": _mean("volume_error_pct", 100.0),
        "mean_max_bbox_err_mm": _mean("max_bbox_error_mm", 999.0),
        "mean_cyl_diam_err_mm": _mean("max_cylinder_diam_error_mm", 999.0),
        "mean_hole_pos_err_mm": _mean("hole_pos_err_mean_mm", 999.0),
        "max_hole_pos_err_mm": _max("hole_pos_err_max_mm", 999.0),
    }


def main() -> None:
    t0 = time.perf_counter()
    dataset = _build_dataset()
    results: List[Dict[str, Any]] = []

    for item in dataset:
        t_i = time.perf_counter()
        err_msg = None
        cmp_metrics: Dict[str, Any] = {}
        ver_status = "FAILED"
        iters = 0
        try:
            rec = reconstruct_blind_from_drawing(
                Path(item["drawing_path"]),
                units="mm",
                projection="third_angle",
                out_verification_path=VER_DIR / f"{item['id']}.png",
                max_iterations=3,
            )
            ver_status = rec["verification_status"]
            iters = len(rec["iteration_history"])
            chk_a_st = (rec.get("report") or {}).get("checks", {}).get("CHECK_A_FRONT_PROJECTION", {}).get("status")
            if item["reference_step"]:
                ref_solid = bd.import_step(item["reference_step"])
                cmp_metrics = compare_solids_ocp(ref_solid, rec["part"], sample_pts=400)
                cmp_metrics.update(_hole_position_errors_mm(ref_solid, rec["part"]))
            cmp_metrics["check_a_status"] = chk_a_st
        except Exception as exc:
            err_msg = str(exc)

        row = {
            "id": item["id"],
            "name": item["name"],
            "format": item["format"],
            "split": item["split"],
            "provenance": item["provenance"],
            "elapsed_s": round(time.perf_counter() - t_i, 2),
            "verification_status": ver_status,
            "iterations": iters,
            "error": err_msg,
            **cmp_metrics,
        }
        results.append(row)
        iou_s = f"{row['boolean_iou_3d']:.3f}" if "boolean_iou_3d" in row else "N/A  "
        bb_s = f"{row['max_bbox_error_mm']:5.2f}mm" if "max_bbox_error_mm" in row else "N/A    "
        print(f"[{row['id']}] {row['format']:10s} | {row['split']:20s} | IoU={iou_s} | BBox={bb_s} | {ver_status:19s} | {row['name']}" + (f" | ERR={err_msg}" if err_msg else ""))

    formats = ["dxf", "vector_pdf", "raster_pdf", "png", "jpg"]
    splits = ["complete", "incomplete_ambiguous"]
    summary = {
        "total_parts": len(results),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "provenance_note": "All 32 parts are synthetic_non_template_procedural drawings (sandbox has no outbound network access for external GrabCAD/public STEP downloads). None reuse DIMEN3D's 9 legacy template generators.",
        "denominator_policy": "Failures/crashes score IoU=0.0, volume_err=100%, bbox_err=999mm and remain in EVERY denominator. watertight_sanity_count is a sanity check, NOT an accuracy metric.",
        "overall": _agg(results),
        "by_split": {sp: _agg([r for r in results if r["split"] == sp]) for sp in splits},
        "by_format": {fm: _agg([r for r in results if r["format"] == fm]) for fm in formats},
    }

    report_json = BACKEND / "data" / "honest_benchmark_report.json"
    report_json.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")

    # Write committed markdown report
    md_lines = [
        "# DIMEN3D Honest Multi-Format Blind Benchmark Report",
        "",
        f"- **Total parts evaluated**: `{summary['total_parts']}` (`27` complete + `5` deliberate incomplete/ambiguous)",
        f"- **Elapsed**: `{summary['elapsed_s']} s`",
        f"- **Pipeline**: `reconstruct_blind_from_drawing()` → `analyze_drawing_blind()` (byte-for-byte identical to production upload path)",
        f"- **Provenance**: {summary['provenance_note']}",
        f"- **Denominator policy**: {summary['denominator_policy']}",
        "",
        "## Summary by Split",
        "",
        "| Split | N | VERIFIED | PARTIALLY VERIFIED | NEEDS CLARIFICATION | FAILED | Silent Wrong VERIFIED | Watertight (sanity) | Mean IoU | Mean Vol Err % | Mean BBox Err (mm) | Mean Cyl Ø Err (mm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sp in splits:
        a = summary["by_split"][sp]
        md_lines.append(
            f"| `{sp}` | {a['count']} | {a['VERIFIED']} | {a['PARTIALLY VERIFIED']} | {a['NEEDS CLARIFICATION']} | {a['FAILED']} | {a['silent_wrong_verified_count']} | {a['watertight_sanity_count']} | {a['mean_boolean_iou_3d'] if a['mean_boolean_iou_3d'] is not None else '—'} | {a['mean_volume_error_pct'] if a['mean_volume_error_pct'] is not None else '—'} | {a['mean_max_bbox_err_mm'] if a['mean_max_bbox_err_mm'] is not None else '—'} | {a['mean_cyl_diam_err_mm'] if a['mean_cyl_diam_err_mm'] is not None else '—'} |"
        )
    md_lines += [
        "",
        "## Summary by Input Format",
        "",
        "| Format | N | VERIFIED | PARTIALLY VERIFIED | NEEDS CLARIFICATION | FAILED | Silent Wrong VERIFIED | CHECK_A (P/W/F) | Watertight (sanity) | Mean IoU (complete only) | Mean Vol Err % | Mean BBox Err (mm) | Mean Cyl Ø Err (mm) | Hole Pos Mean / Max (mm) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fm in formats:
        a = summary["by_format"][fm]
        hp_s = f"{a['mean_hole_pos_err_mm']} / {a['max_hole_pos_err_mm']}" if a["mean_hole_pos_err_mm"] is not None else "—"
        md_lines.append(
            f"| `{fm}` | {a['count']} | {a['VERIFIED']} | {a['PARTIALLY VERIFIED']} | {a['NEEDS CLARIFICATION']} | {a['FAILED']} | {a['silent_wrong_verified_count']} | {a['CHECK_A_PASS']}/{a['CHECK_A_WARN']}/{a['CHECK_A_FAIL']} | {a['watertight_sanity_count']} | {a['mean_boolean_iou_3d'] if a['mean_boolean_iou_3d'] is not None else '—'} | {a['mean_volume_error_pct'] if a['mean_volume_error_pct'] is not None else '—'} | {a['mean_max_bbox_err_mm'] if a['mean_max_bbox_err_mm'] is not None else '—'} | {a['mean_cyl_diam_err_mm'] if a['mean_cyl_diam_err_mm'] is not None else '—'} | {hp_s} |"
        )
    md_lines += [
        "",
        "## Per-Part Results",
        "",
        "| ID | Format | Split | Name | Verdict | CHECK_A | IoU | Vol Err % | BBox Err (mm) | Cyl Ø Err (mm) | Hole Pos Mean/Max (mm) | Error |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        hp_r = f"{r['hole_pos_err_mean_mm']} / {r['hole_pos_err_max_mm']}" if "hole_pos_err_mean_mm" in r else "—"
        md_lines.append(
            f"| `{r['id']}` | `{r['format']}` | `{r['split']}` | `{r['name']}` | `{r['verification_status']}` | `{r.get('check_a_status', '—')}` | "
            f"{r.get('boolean_iou_3d', '—')} | {r.get('volume_error_pct', '—')} | {r.get('max_bbox_error_mm', '—')} | {r.get('max_cylinder_diam_error_mm', '—')} | {hp_r} | {r.get('error') or ''} |"
        )

    md_path = ROOT / "docs" / "BENCHMARK_REPORT.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved JSON report -> {report_json}")
    print(f"Saved Markdown report -> {md_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
