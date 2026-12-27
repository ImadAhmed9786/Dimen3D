"""Universal Generalization Blind Benchmark (ZERO leakage, unseen geometries, misleading & noisy cases).

Evaluates across:
  1. Unseen vector DXF geometries (asymmetric L-bracket, curved cam lobe profile, offset pocket block,
     stepped collar with 6-bolt circle, 4-step solid shaft, hollow bearing housing)
  2. Deliberately misleading drawings (prismatic bracket with hole + diagonal rib; must NOT revolve!)
  3. Incomplete drawings (missing thickness -> NEEDS CLARIFICATION)
  4. Rendered clean raster PNGs (bold readable CAD text/strokes)
  5. Noisy low-contrast scanned PNG (speckled noise + faded ink -> safe fallback, never crashes/lies)
  6. Real uploaded drawings on disk (strict blind mode, NO hardcoded templates)

Ground-truth reference .step solids remain strictly in `reference/` and are opened ONLY AFTER
reconstruction finishes! Reports separate metrics by case, format, and family (never hides failures).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

import build123d as bd
import cv2
import ezdxf
import numpy as np

from app.services.blind_reconstructor import reconstruct_blind_from_drawing
from app.services.cad_verifier import compare_solids_ocp

OUT_DIR = BACKEND / "data" / "universal_benchmark"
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


def _rect(x0: float, y0: float, x1: float, y1: float) -> List[Tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _obround(cx: float, cy: float, length: float, width: float, n: int = 12) -> List[Tuple[float, float]]:
    r = width / 2.0
    dx = max(0.1, (length - width) / 2.0)
    pts = [(cx + dx + r * math.cos(-math.pi / 2 + math.pi * k / n), cy + r * math.sin(-math.pi / 2 + math.pi * k / n)) for k in range(n + 1)]
    pts += [(cx - dx + r * math.cos(math.pi / 2 + math.pi * k / n), cy + r * math.sin(math.pi / 2 + math.pi * k / n)) for k in range(n + 1)]
    return pts


def _cam_lobe_pts(n: int = 48) -> List[Tuple[float, float]]:
    pts = []
    for k in range(n):
        t = 2.0 * math.pi * k / n
        r = 32.0 + 12.0 * math.cos(t) + 5.0 * math.cos(2.0 * t)
        pts.append((round(r * math.cos(t), 3), round(r * math.sin(t), 3)))
    return pts


def _build_unseen_dxf_cases() -> List[Dict[str, Any]]:
    cases = []

    # 1. UNSEEN_ASYM_BRACKET: asymmetric stepped L-bracket with side offset mounting hole
    dxf = DWG_DIR / "UNSEEN_ASYM_BRACKET.dxf"
    ref_s = REF_DIR / "UNSEEN_ASYM_BRACKET.step"
    poly = [(0, 0), (110, 0), (110, 18), (42, 18), (42, 46), (22, 46), (22, 82), (0, 82)]
    depth = 38.0
    hx, hy, hr = 11.0, 64.0, 5.5
    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(*[(x - 55, z - 41) for x, z in poly], align=None)
            with bd.Locations((hx - 55, hy - 41)):
                bd.Circle(hr, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=depth / 2.0, both=True)
    bd.export_step(bp.part, str(ref_s))
    doc, msp = _new_dxf()
    msp.add_lwpolyline(poly, close=True, dxfattribs={"layer": "VISIBLE"})
    msp.add_circle((hx, hy), hr, dxfattribs={"layer": "VISIBLE"})
    msp.add_text("FRONT VIEW", height=4, dxfattribs={"insert": (0, -14), "layer": "TEXT"})
    msp.add_lwpolyline(_rect(0, 115, 110, 115 + depth), close=True, dxfattribs={"layer": "VISIBLE"})
    msp.add_text(f"TOP VIEW  {depth:g} mm THK", height=4, dxfattribs={"insert": (0, 102), "layer": "TEXT"})
    doc.saveas(str(dxf))
    cases.append({"id": "UNSEEN_ASYM_BRACKET", "family": "asymmetric_bracket", "features": ["non_rect_profile", "through_hole"], "format": "dxf", "path": dxf, "ref": ref_s})

    # 2. UNSEEN_CURVED_CAM: irregular organic curved lobe profile with central bore
    dxf = DWG_DIR / "UNSEEN_CURVED_CAM.dxf"
    ref_s = REF_DIR / "UNSEEN_CURVED_CAM.step"
    cam_pts = _cam_lobe_pts(48)
    xs = [p[0] for p in cam_pts]
    ys = [p[1] for p in cam_pts]
    cx_c, cy_c = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    depth_c = 22.0
    bore_r = 9.0
    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            bd.Polygon(*[(x - cx_c, y - cy_c) for x, y in cam_pts], align=None)
            with bd.Locations((-cx_c, -cy_c)):
                bd.Circle(bore_r, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=depth_c / 2.0, both=True)
    bd.export_step(bp.part, str(ref_s))
    doc, msp = _new_dxf()
    msp.add_lwpolyline(cam_pts, close=True, dxfattribs={"layer": "VISIBLE"})
    msp.add_circle((0, 0), bore_r, dxfattribs={"layer": "VISIBLE"})
    msp.add_text("FRONT VIEW  CAM PROFILE", height=4, dxfattribs={"insert": (-40, -52), "layer": "TEXT"})
    msp.add_lwpolyline(_rect(min(xs), 70, max(xs), 70 + depth_c), close=True, dxfattribs={"layer": "VISIBLE"})
    msp.add_text(f"TOP VIEW  {depth_c:g} mm THK", height=4, dxfattribs={"insert": (-35, 58), "layer": "TEXT"})
    doc.saveas(str(dxf))
    cases.append({"id": "UNSEEN_CURVED_CAM", "family": "curved_profile", "features": ["curved_contour", "central_bore"], "format": "dxf", "path": dxf, "ref": ref_s})

    # 3. UNSEEN_POCKET_BLOCK: asymmetric block with offset blind pocket, 2 different holes, and obround slot
    dxf = DWG_DIR / "UNSEEN_POCKET_BLOCK.dxf"
    ref_s = REF_DIR / "UNSEEN_POCKET_BLOCK.step"
    L, W, H = 130.0, 90.0, 26.0
    pk_x0, pk_y0, pk_x1, pk_y1, pk_dp = -50.0, -30.0, 10.0, 18.0, 10.0
    part = bd.Box(L, W, H)
    part -= bd.Box(pk_x1 - pk_x0, pk_y1 - pk_y0, pk_dp).moved(bd.Location((0.5 * (pk_x0 + pk_x1), 0.5 * (pk_y0 + pk_y1), H / 2.0 - pk_dp / 2.0)))
    part -= bd.Cylinder(6.0, H + 4).moved(bd.Location((42.0, -24.0, 0.0)))
    part -= bd.Cylinder(4.0, H + 4).moved(bd.Location((42.0, 24.0, 0.0)))
    with bd.BuildPart() as sp:
        with bd.BuildSketch(bd.Plane.XY):
            bd.SlotOverall(34.0, 11.0)
        bd.extrude(amount=H + 4, both=True)
    part -= sp.part.moved(bd.Location((0.0, 32.0, 0.0)))
    bd.export_step(part, str(ref_s))
    doc, msp = _new_dxf()
    msp.add_lwpolyline(_rect(-L / 2, -W / 2, L / 2, W / 2), close=True, dxfattribs={"layer": "VISIBLE"})
    msp.add_lwpolyline(_rect(pk_x0, pk_y0, pk_x1, pk_y1), close=True, dxfattribs={"layer": "VISIBLE"})
    msp.add_circle((42.0, -24.0), 6.0, dxfattribs={"layer": "VISIBLE"})
    msp.add_circle((42.0, 24.0), 4.0, dxfattribs={"layer": "VISIBLE"})
    msp.add_lwpolyline(_obround(0.0, 32.0, 34.0, 11.0), close=True, dxfattribs={"layer": "VISIBLE"})
    msp.add_text(f"TOP VIEW  {L:g}x{W:g}  POCKET {pk_dp:g} mm DEEP", height=4, dxfattribs={"insert": (-L / 2, -W / 2 - 14), "layer": "TEXT"})
    msp.add_lwpolyline(_rect(L / 2 + 45, -H / 2, L / 2 + 45 + W, H / 2), close=True, dxfattribs={"layer": "VISIBLE"})
    msp.add_text(f"SIDE VIEW  {H:g} mm THK", height=4, dxfattribs={"insert": (L / 2 + 45, -H / 2 - 14), "layer": "TEXT"})
    doc.saveas(str(dxf))
    cases.append({"id": "UNSEEN_POCKET_BLOCK", "family": "multi_feature_cavity", "features": ["pocket", "through_hole", "slot"], "format": "dxf", "path": dxf, "ref": ref_s})

    # 4. UNSEEN_STEPPED_COLLAR: hollow flange with 6-bolt circle
    dxf = DWG_DIR / "UNSEEN_STEPPED_COLLAR.dxf"
    ref_s = REF_DIR / "UNSEEN_STEPPED_COLLAR.step"
    od, boss_d, id_, f_thk, b_h, pcd, nb, bh = 148.0, 82.0, 56.0, 18.0, 22.0, 116.0, 6, 11.0
    part = bd.Cylinder(od / 2, f_thk, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    part += bd.Cylinder(boss_d / 2, b_h, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(bd.Location((0, 0, f_thk)))
    part -= bd.Cylinder(id_ / 2, f_thk + b_h + 6, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(bd.Location((0, 0, -3)))
    for k in range(nb):
        a = 2 * math.pi * k / nb
        part -= bd.Cylinder(bh / 2, f_thk + 6, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(bd.Location((pcd / 2 * math.cos(a), pcd / 2 * math.sin(a), -3)))
    bd.export_step(part, str(ref_s))
    doc, msp = _new_dxf()
    for d in (od, boss_d, id_):
        msp.add_circle((0, 0), d / 2, dxfattribs={"layer": "VISIBLE"})
    for k in range(nb):
        a = 2 * math.pi * k / nb
        msp.add_circle((pcd / 2 * math.cos(a), pcd / 2 * math.sin(a)), bh / 2, dxfattribs={"layer": "VISIBLE"})
    msp.add_text(f"FRONT VIEW  Ø{od:g} OD  Ø{id_:g} BORE", height=4, dxfattribs={"insert": (-55, -od / 2 - 14), "layer": "TEXT"})
    sx = od / 2 + 55
    msp.add_lwpolyline(_rect(sx, -od / 2, sx + f_thk, od / 2), close=True, dxfattribs={"layer": "VISIBLE"})
    msp.add_lwpolyline(_rect(sx + f_thk, -boss_d / 2, sx + f_thk + b_h, boss_d / 2), close=True, dxfattribs={"layer": "VISIBLE"})
    msp.add_line((sx, id_ / 2), (sx + f_thk + b_h, id_ / 2), dxfattribs={"layer": "HIDDEN"})
    msp.add_line((sx, -id_ / 2), (sx + f_thk + b_h, -id_ / 2), dxfattribs={"layer": "HIDDEN"})
    msp.add_text(f"SECTION A-A  {f_thk + b_h:g} mm LENGTH", height=4, dxfattribs={"insert": (sx, -od / 2 - 14), "layer": "TEXT"})
    doc.saveas(str(dxf))
    cases.append({"id": "UNSEEN_STEPPED_COLLAR", "family": "revolved_flange_section", "features": ["revolve", "central_bore", "bolt_circle"], "format": "dxf", "path": dxf, "ref": ref_s})

    # 5. UNSEEN_4STEP_SHAFT: solid 4-step shaft (zero internal bore)
    dxf = DWG_DIR / "UNSEEN_4STEP_SHAFT.dxf"
    ref_s = REF_DIR / "UNSEEN_4STEP_SHAFT.step"
    steps = [(24.0, 22.0), (42.0, 30.0), (56.0, 26.0), (28.0, 34.0)]
    poly_s = [(0, 0)]
    xc = 0.0
    for d, l in steps:
        poly_s.append((xc, d / 2))
        xc += l
        poly_s.append((xc, d / 2))
    poly_s.append((xc, 0))
    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Polygon(*poly_s, align=None)
        bd.revolve(axis=bd.Axis.X)
    bd.export_step(bp.part, str(ref_s))
    doc, msp = _new_dxf()
    for d, _ in steps:
        msp.add_circle((0, 0), d / 2, dxfattribs={"layer": "VISIBLE"})
    msp.add_text("FRONT VIEW", height=4, dxfattribs={"insert": (-22, -38), "layer": "TEXT"})
    sx = 70.0
    xc = sx
    for d, l in steps:
        msp.add_lwpolyline(_rect(xc, -d / 2, xc + l, d / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        xc += l
    msp.add_text(f"SIDE VIEW  Ø56 OD  {sum(l for _, l in steps):g} mm LENGTH", height=4, dxfattribs={"insert": (sx, -40), "layer": "TEXT"})
    doc.saveas(str(dxf))
    cases.append({"id": "UNSEEN_4STEP_SHAFT", "family": "stepped_shaft", "features": ["revolve", "stepped_od"], "format": "dxf", "path": dxf, "ref": ref_s})

    # 6. UNSEEN_INC_NO_THK: incomplete single top view -> MUST return NEEDS CLARIFICATION!
    dxf = DWG_DIR / "UNSEEN_INC_NO_THK.dxf"
    doc, msp = _new_dxf()
    msp.add_lwpolyline(_rect(-45, -25, 45, 25), close=True, dxfattribs={"layer": "VISIBLE"})
    msp.add_circle((0, 0), 8.0, dxfattribs={"layer": "VISIBLE"})
    msp.add_text("TOP VIEW  90 mm LENGTH  50 mm WIDTH", height=4, dxfattribs={"insert": (-45, -40), "layer": "TEXT"})
    doc.saveas(str(dxf))
    cases.append({"id": "UNSEEN_INC_NO_THK", "family": "incomplete_drawing", "features": ["missing_thickness"], "format": "dxf", "path": dxf, "ref": None, "expect_status": "NEEDS CLARIFICATION"})

    return cases


def _build_raster_and_misleading_cases() -> List[Dict[str, Any]]:
    cases = []

    # 7. MISLEAD_BRACKET_WITH_HOLE: bold prismatic bracket with diagonal rib & circular hole (MUST NOT revolve!)
    img = np.full((760, 1180, 3), 255, dtype=np.uint8)
    pts = np.array([[120, 520], [500, 520], [500, 400], [290, 400], [290, 210], [120, 210]], dtype=np.int32)
    cv2.polylines(img, [pts], isClosed=True, color=(0, 0, 0), thickness=4)
    cv2.line(img, (290, 250), (470, 400), (0, 0, 0), 3)  # diagonal rib cue (NOT hatching!)
    cv2.circle(img, (205, 290), 34, (0, 0, 0), 3)
    cv2.putText(img, "FRONT VIEW", (200, 575), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.rectangle(img, (690, 210), (830, 520), (0, 0, 0), 4)
    cv2.putText(img, "SIDE VIEW", (680, 575), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.putText(img, "110 mm LENGTH  38 mm THK", (160, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    p = DWG_DIR / "MISLEAD_BRACKET_WITH_HOLE.png"
    cv2.imwrite(str(p), img)
    cases.append({"id": "MISLEAD_BRACKET_WITH_HOLE", "family": "misleading_prismatic", "features": ["non_revolve_guard"], "format": "raster_clean", "path": p, "ref": None, "forbid_revolve": True})

    # 8. RASTER_NOISY_PLATE: speckled low-contrast scan missing thickness
    rng = np.random.default_rng(19)
    noisy = np.full((420, 620, 3), 232, dtype=np.uint8)
    noisy = np.clip(noisy.astype(np.int16) + rng.integers(-16, 16, noisy.shape, dtype=np.int16), 0, 255).astype(np.uint8)
    cv2.rectangle(noisy, (140, 110), (480, 310), (140, 140, 140), 2)
    cv2.circle(noisy, (200, 170), 18, (145, 145, 145), 2)
    cv2.circle(noisy, (420, 250), 18, (145, 145, 145), 2)
    p_n = DWG_DIR / "RASTER_NOISY_PLATE.png"
    cv2.imwrite(str(p_n), noisy)
    cases.append({"id": "RASTER_NOISY_PLATE", "family": "noisy_scan", "features": ["noise_resilience", "missing_thickness"], "format": "raster_noisy", "path": p_n, "ref": None, "expect_status": "NEEDS CLARIFICATION"})

    # 9. RASTER_CLEAN_FLANGE_HATCH: bold crisp 2-view hatched flange + readable callouts
    img_f = np.full((760, 1200, 3), 255, dtype=np.uint8)
    def _hatched_rect(x0, y0, x1, y1):
        cv2.rectangle(img_f, (x0, y0), (x1, y1), (0, 0, 0), 3)
        for d in range(-300, 600, 12):
            pts_l = [(px, y0 + (px - x0) - d) for px in range(x0, x1 + 1) if y0 <= y0 + (px - x0) - d <= y1]
            if len(pts_l) >= 2:
                cv2.line(img_f, pts_l[0], pts_l[-1], (30, 30, 30), 1)
    _hatched_rect(140, 210, 210, 285)
    _hatched_rect(210, 250, 420, 295)
    _hatched_rect(140, 435, 210, 510)
    _hatched_rect(210, 425, 420, 470)
    cv2.line(img_f, (105, 360), (455, 360), (110, 110, 110), 1)
    cv2.putText(img_f, "SECTION A-A", (200, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.circle(img_f, (870, 360), 150, (0, 0, 0), 3)
    cv2.circle(img_f, (870, 360), 110, (0, 0, 0), 2)
    cv2.circle(img_f, (870, 360), 65, (0, 0, 0), 3)
    cv2.putText(img_f, "FRONT VIEW", (770, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.putText(img_f, "DIA 150  DIA 65", (740, 565), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    p_rf = DWG_DIR / "RASTER_CLEAN_FLANGE_HATCH.png"
    cv2.imwrite(str(p_rf), img_f)
    cases.append({"id": "RASTER_CLEAN_FLANGE_HATCH", "family": "revolved_flange_section", "features": ["periodic_hatch", "revolve", "central_bore"], "format": "raster_clean", "path": p_rf, "ref": None})

    # 10 & 11: Real uploaded drawings on disk (strict blind!)
    for cid_name, fname in [
        ("REAL_bearing_housing_050383d9", "050383d9-b8a7-4ba7-b33c-cdd414229046.png"),
        ("REAL_studycadcam_bracket_13c00582", "13c00582-548c-46e2-b62b-959bfa98d331.jpg"),
    ]:
        rp = BACKEND / "data" / "uploads" / fname
        if rp.is_file():
            cases.append({
                "id": cid_name,
                "family": "real_uploaded",
                "features": ["real_scan"],
                "format": "raster_real",
                "path": rp,
                "ref": None,
                "forbid_revolve": (cid_name == "REAL_studycadcam_bracket_13c00582"),
            })
    return cases


def main() -> None:
    t0 = time.time()
    all_cases = _build_unseen_dxf_cases() + _build_raster_and_misleading_cases()
    results = []

    for c in all_cases:
        try:
            rec = reconstruct_blind_from_drawing(
                c["path"],
                out_verification_path=VER_DIR / f"{c['id']}.png",
                max_iterations=4,
            )
            ir = rec.get("drawing_ir") or {}
            ev = ir.get("evidence_gates") or {}
            strategy = ir.get("reconstruction_strategy", "unknown")
            revolved = bool((rec["spec"].get("feature_graph") or {}).get("revolve_segments")) or rec["spec"].get("part_type") in ("revolved_housing", "revolved_vessel", "revolved_shaft")
            entry: Dict[str, Any] = {
                "id": c["id"],
                "family": c["family"],
                "format": c["format"],
                "features": c["features"],
                "views_present": rec["views_present"],
                "dim_count": rec["report"].get("extracted_dimension_count"),
                "strategy": strategy,
                "revolve_justified": ev.get("is_revolve_justified"),
                "actually_revolved": revolved,
                "part_type": rec["spec"].get("part_type"),
                "solid_valid": rec["report"].get("is_valid_solid"),
                "verification_status": rec["verification_status"],
                "error_taxonomy": rec["report"].get("error_taxonomy", []),
                "missing_info": rec["missing_info"],
                "bbox_mm": [
                    round(rec["cad_result"]["properties"]["bounding_box"]["size_x"], 2),
                    round(rec["cad_result"]["properties"]["bounding_box"]["size_y"], 2),
                    round(rec["cad_result"]["properties"]["bounding_box"]["size_z"], 2),
                ],
            }
            if c.get("ref") and Path(c["ref"]).is_file():
                ref_s = bd.import_step(str(c["ref"]))
                cmp = compare_solids_ocp(ref_s, rec["part"], sample_pts=300)
                entry.update({
                    "ref_bbox_mm": cmp["ref_bbox_mm"],
                    "max_bbox_error_mm": cmp["max_bbox_error_mm"],
                    "volume_error_pct": cmp["volume_error_pct"],
                    "boolean_iou_3d": cmp["boolean_iou_3d"],
                    "mean_surface_dist_mm": cmp["mean_surface_dist_mm"],
                    "max_cylinder_diam_error_mm": cmp["max_cylinder_diam_error_mm"],
                })
            if c.get("forbid_revolve"):
                entry["revolve_guard_passed"] = not revolved
            if c.get("expect_status"):
                entry["expected_status_matched"] = (rec["verification_status"] == c["expect_status"])
            results.append(entry)
            extra = (
                f"IoU={entry['boolean_iou_3d']:.3f} VolErr={entry['volume_error_pct']:.2f}% Surf={entry['mean_surface_dist_mm']}mm"
                if "boolean_iou_3d" in entry
                else f"strat={strategy} rev={revolved} dims={entry['dim_count']}"
            )
            print(f"[{c['id']:34s}] {c['format']:12s} | {entry['verification_status']:19s} | {extra}")
        except Exception as exc:
            results.append({"id": c["id"], "family": c["family"], "format": c["format"], "error": str(exc)})
            print(f"[{c['id']:34s}] ERROR: {exc}")

    # Group honestly by format (never hide raster failures behind DXF averages!)
    by_format: Dict[str, Any] = {}
    for fmt in sorted({r["format"] for r in results}):
        grp = [r for r in results if r["format"] == fmt]
        with_ref = [r for r in grp if "boolean_iou_3d" in r]
        by_format[fmt] = {
            "count": len(grp),
            "valid_solids": sum(1 for r in grp if r.get("solid_valid")),
            "with_reference_step": len(with_ref),
            "mean_iou_3d": round(sum(r["boolean_iou_3d"] for r in with_ref) / len(with_ref), 4) if with_ref else None,
            "mean_vol_err_pct": round(sum(r["volume_error_pct"] for r in with_ref) / len(with_ref), 3) if with_ref else None,
            "statuses": {s: sum(1 for r in grp if r.get("verification_status") == s) for s in sorted({r.get("verification_status", "ERROR") for r in grp})},
        }

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "total_cases": len(results),
        "by_format": by_format,
        "results": results,
    }
    out_json = OUT_DIR / "universal_benchmark_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print("\n=== BY FORMAT ===")
    print(json.dumps(by_format, indent=2))
    print(f"\nSaved universal benchmark report to {out_json}")


if __name__ == "__main__":
    main()
