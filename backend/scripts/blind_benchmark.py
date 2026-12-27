"""End-to-End BLIND 2D-to-3D CAD Reconstruction Benchmark (DXF synthetic + denominator-safe aggregation).

NOTE ON HONEST SCOPE:
  - This script generates 27 synthetic DXF multi-view drawings across 9 mechanical families
    (development/validation/blind_test splits vary parameters within those 9 families — NOT unseen
    part families!). Use `honest_multiformat_benchmark.py` for multi-format non-template evaluation.
  - Only the drawing file path enters `reconstruct_blind_from_drawing()` (strict blind boundary).
  - Failures/crashes ALWAYS score IoU = 0.0, volume_error_pct = 100.0, bbox_err = 999.0 and STAY
    in every denominator. Watertightness is reported separately as a sanity check, NEVER accuracy.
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

OUT_DIR = BACKEND / "data" / "blind_benchmark"
REF_DIR = OUT_DIR / "reference"
DWG_DIR = OUT_DIR / "drawings"
OUT_VERIF = OUT_DIR / "verifications"
for _d in (OUT_DIR, REF_DIR, DWG_DIR, OUT_VERIF):
    _d.mkdir(parents=True, exist_ok=True)


def _new_dxf():
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 4
    doc.layers.add("VISIBLE", color=7)
    doc.layers.add("HIDDEN", color=8, linetype="DASHED")
    doc.layers.add("CENTER", color=1, linetype="CENTER")
    doc.layers.add("TEXT", color=4)
    return doc, doc.modelspace()


def _obround_pts(cx: float, cy: float, length: float, width: float, n_arc: int = 12) -> List[Tuple[float, float]]:
    r = width / 2.0
    dx = max(0.1, (length - width) / 2.0)
    pts = []
    for k in range(n_arc + 1):
        a = -math.pi / 2 + math.pi * k / n_arc
        pts.append((cx + dx + r * math.cos(a), cy + r * math.sin(a)))
    for k in range(n_arc + 1):
        a = math.pi / 2 + math.pi * k / n_arc
        pts.append((cx - dx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _rect_pts(x0: float, y0: float, x1: float, y1: float) -> List[Tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _make_sample(item_id: str, family: str, split: str, idx: int) -> Dict[str, Any]:
    """Generate (reference_solid, drawing_path) strictly decoupled on disk."""
    dxf_path = DWG_DIR / f"{item_id}_{family}.dxf"
    ref_step = REF_DIR / f"{item_id}_{family}.step"
    doc, msp = _new_dxf()
    ref_part = None
    expected_status_note = "complete_drawing"

    if family == "shaft":
        # Stepped 3-section shaft revolved along Y axis
        d1, l1 = 30 + idx * 4, 28 + idx * 6
        d2, l2 = 46 + idx * 6, 36 + idx * 6
        d3, l3 = 26 + idx * 4, 24 + idx * 4
        r1, r2, r3 = d1 / 2, d2 / 2, d3 / 2
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.XY):
                bd.Polygon(
                    (0, 0), (r1, 0), (r1, l1), (r2, l1), (r2, l1 + l2),
                    (r3, l1 + l2), (r3, l1 + l2 + l3), (0, l1 + l2 + l3),
                    align=None,
                )
            bd.revolve(axis=bd.Axis.Y)
        ref_part = bp.part
        # Front view (circles) at (0,0), Side view (stepped rects) at (d2 + 60, 0)
        for d in (d1, d2, d3):
            msp.add_circle((0, 0), radius=d / 2, dxfattribs={"layer": "VISIBLE"})
        msp.add_text("FRONT VIEW", height=4, dxfattribs={"insert": (-25, -r2 - 14), "layer": "TEXT"})
        sx = d2 + 65
        msp.add_lwpolyline(_rect_pts(sx, -r1, sx + l1, r1), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_lwpolyline(_rect_pts(sx + l1, -r2, sx + l1 + l2, r2), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_lwpolyline(_rect_pts(sx + l1 + l2, -r3, sx + l1 + l2 + l3, r3), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"SIDE VIEW  Ø{d2} OD  {l1+l2+l3} mm LENGTH", height=4, dxfattribs={"insert": (sx, -r2 - 14), "layer": "TEXT"})

    elif family == "flange":
        od, id_, thk = 100 + idx * 16, 40 + idx * 6, 14 + idx * 3
        boss_d, boss_h = id_ + 22, 16 + idx * 2
        n_bolts, pcd, bd_hole = 4 + idx * 2, od * 0.78, 8.0 + idx
        ref_part = bd.Cylinder(od / 2, thk, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        ref_part = ref_part + bd.Cylinder(boss_d / 2, boss_h, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(bd.Location((0, 0, thk)))
        ref_part = ref_part - bd.Cylinder(id_ / 2, thk + boss_h + 4, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(bd.Location((0, 0, -2)))
        for k in range(n_bolts):
            ang = 2 * math.pi * k / n_bolts
            ref_part = ref_part - bd.Cylinder(bd_hole / 2, thk + 4, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(
                bd.Location((pcd / 2 * math.cos(ang), pcd / 2 * math.sin(ang), -2))
            )
        # Rotate so axis along Y matches blind_reconstructor convention
        ref_part = ref_part.rotate(bd.Axis.X, -90)
        # Front view (circles + bolt circle)
        msp.add_circle((0, 0), od / 2, dxfattribs={"layer": "VISIBLE"})
        msp.add_circle((0, 0), boss_d / 2, dxfattribs={"layer": "VISIBLE"})
        msp.add_circle((0, 0), id_ / 2, dxfattribs={"layer": "VISIBLE"})
        for k in range(n_bolts):
            ang = 2 * math.pi * k / n_bolts
            msp.add_circle((pcd / 2 * math.cos(ang), pcd / 2 * math.sin(ang)), bd_hole / 2, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"FRONT VIEW  Ø{od} OD  Ø{id_} BORE", height=4, dxfattribs={"insert": (-od / 2, -od / 2 - 14), "layer": "TEXT"})
        # Section / Side view with hidden bore lines
        sx = od + 55
        msp.add_lwpolyline(_rect_pts(sx, -od / 2, sx + thk, od / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_lwpolyline(_rect_pts(sx + thk, -boss_d / 2, sx + thk + boss_h, boss_d / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_line((sx, id_ / 2), (sx + thk + boss_h, id_ / 2), dxfattribs={"layer": "HIDDEN"})
        msp.add_line((sx, -id_ / 2), (sx + thk + boss_h, -id_ / 2), dxfattribs={"layer": "HIDDEN"})
        msp.add_text(f"SECTION A-A  {thk+boss_h} mm LENGTH", height=4, dxfattribs={"insert": (sx, -od / 2 - 14), "layer": "TEXT"})

    elif family == "bearing_housing":
        od_fl, od_bar, id_mid, id_rear = 150 + idx * 14, 118 + idx * 10, 74 + idx * 6, 62 + idx * 6
        fl_t, bar_l = 16 + idx * 2, 62 + idx * 8
        total_l = fl_t + bar_l
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.XY):
                bd.Polygon(
                    (id_rear / 2, 0), (od_bar / 2, 0), (od_bar / 2, bar_l), (od_fl / 2, bar_l),
                    (od_fl / 2, total_l), (id_mid / 2, total_l), (id_mid / 2, 20), (id_rear / 2, 20),
                    align=None,
                )
            bd.revolve(axis=bd.Axis.Y)
        ref_part = bp.part
        # Front view
        for d in (od_fl, od_bar, id_mid, id_rear):
            msp.add_circle((0, 0), d / 2, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"FRONT VIEW  Ø{od_fl} OD  Ø{id_rear} BORE", height=4, dxfattribs={"insert": (-od_fl / 2, -od_fl / 2 - 14), "layer": "TEXT"})
        # Section A-A
        sx = od_fl + 55
        msp.add_lwpolyline(_rect_pts(sx, -od_bar / 2, sx + bar_l, od_bar / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_lwpolyline(_rect_pts(sx + bar_l, -od_fl / 2, sx + total_l, od_fl / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_line((sx, id_rear / 2), (sx + 20, id_rear / 2), dxfattribs={"layer": "HIDDEN"})
        msp.add_line((sx, -id_rear / 2), (sx + 20, -id_rear / 2), dxfattribs={"layer": "HIDDEN"})
        msp.add_line((sx + 20, id_mid / 2), (sx + total_l, id_mid / 2), dxfattribs={"layer": "HIDDEN"})
        msp.add_line((sx + 20, -id_mid / 2), (sx + total_l, -id_mid / 2), dxfattribs={"layer": "HIDDEN"})
        msp.add_text(f"SECTION A-A  {total_l} mm", height=4, dxfattribs={"insert": (sx, -od_fl / 2 - 14), "layer": "TEXT"})

    elif family == "l_bracket":
        L, W, H, T = 80 + idx * 14, 46 + idx * 8, 60 + idx * 10, 10 + idx * 2
        l_pts = [(0, 0), (L, 0), (L, T), (T, T), (T, H), (0, H)]
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.XZ):
                bd.Polygon(*l_pts, align=None)
            bd.extrude(amount=W)
        ref_part = bp.part
        msp.add_lwpolyline(l_pts, close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"FRONT VIEW  {L} mm LENGTH  {H} mm HEIGHT", height=4, dxfattribs={"insert": (0, -14), "layer": "TEXT"})
        sx = L + 55
        msp.add_lwpolyline(_rect_pts(sx, 0, sx + W, H), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"SIDE VIEW  {W} mm WIDTH", height=4, dxfattribs={"insert": (sx, -14), "layer": "TEXT"})

    elif family == "mounting_plate":
        L, W, H, D = 100 + idx * 20, 64 + idx * 12, 10 + idx * 4, 8 + idx * 2
        mx, my = 14.0, 12.0
        holes = [(-L / 2 + mx, -W / 2 + my), (L / 2 - mx, -W / 2 + my), (L / 2 - mx, W / 2 - my), (-L / 2 + mx, W / 2 - my)]
        ref_part = bd.Box(L, W, H)
        for hx, hy in holes:
            ref_part = ref_part - bd.Cylinder(D / 2, H + 4).moved(bd.Location((hx, hy, 0)))
        # Top view
        msp.add_lwpolyline(_rect_pts(-L / 2, -W / 2, L / 2, W / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        for hx, hy in holes:
            msp.add_circle((hx, hy), D / 2, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"TOP VIEW  {L} mm LENGTH  {W} mm WIDTH  4xØ{D}", height=4, dxfattribs={"insert": (-L / 2, -W / 2 - 14), "layer": "TEXT"})
        # Side view giving thickness
        sx = L / 2 + 55
        msp.add_lwpolyline(_rect_pts(sx, -H / 2, sx + W, H / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"SIDE VIEW  {H} mm THICKNESS", height=4, dxfattribs={"insert": (sx, -W / 2 - 14), "layer": "TEXT"})

    elif family == "stepped_component":
        L, W, H1, H2, SL = 90 + idx * 16, 52 + idx * 8, 16 + idx * 4, 18 + idx * 4, 38 + idx * 8
        prof = [(0, 0), (L, 0), (L, H1), (SL, H1), (SL, H1 + H2), (0, H1 + H2)]
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.XZ):
                bd.Polygon(*prof, align=None)
            bd.extrude(amount=W)
        ref_part = bp.part
        msp.add_lwpolyline(prof, close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"FRONT VIEW  {L} mm LENGTH  {H1+H2} mm HEIGHT", height=4, dxfattribs={"insert": (0, -14), "layer": "TEXT"})
        sx = L + 55
        msp.add_lwpolyline(_rect_pts(sx, 0, sx + W, H1 + H2), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"SIDE VIEW  {W} mm WIDTH", height=4, dxfattribs={"insert": (sx, -14), "layer": "TEXT"})

    elif family == "cavity_housing":
        L, W, H, wt = 100 + idx * 18, 72 + idx * 12, 34 + idx * 6, 6 + idx
        pd = H - wt
        ref_part = bd.Box(L, W, H, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        ref_part = ref_part - bd.Box(L - 2 * wt, W - 2 * wt, pd + 2, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(bd.Location((0, 0, wt)))
        # Top view (nested inner rectangle)
        msp.add_lwpolyline(_rect_pts(-L / 2, -W / 2, L / 2, W / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_lwpolyline(_rect_pts(-(L - 2 * wt) / 2, -(W - 2 * wt) / 2, (L - 2 * wt) / 2, (W - 2 * wt) / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"TOP VIEW  {L} mm LENGTH  {W} mm WIDTH  POCKET DEPTH {pd} mm  WALL {wt} mm", height=3.8, dxfattribs={"insert": (-L / 2, -W / 2 - 14), "layer": "TEXT"})
        # Side view
        sx = L / 2 + 55
        msp.add_lwpolyline(_rect_pts(sx, 0, sx + W, H), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"SIDE VIEW  {H} mm HEIGHT", height=4, dxfattribs={"insert": (sx, -14), "layer": "TEXT"})

    elif family == "holes_and_slots":
        L, W, H = 120 + idx * 16, 70 + idx * 10, 14 + idx * 2
        sl_len, sl_w = 36 + idx * 6, 12 + idx * 2
        hd = 10 + idx * 2
        holes = [(-L / 2 + 16, 0), (L / 2 - 16, 0)]
        ref_part = bd.Box(L, W, H)
        for hx, hy in holes:
            ref_part = ref_part - bd.Cylinder(hd / 2, H + 4).moved(bd.Location((hx, hy, 0)))
        with bd.BuildPart() as bp_s:
            with bd.BuildSketch(bd.Plane.XY):
                bd.SlotOverall(sl_len, sl_w)
            bd.extrude(amount=H + 4, both=True)
        ref_part = ref_part - bp_s.part
        msp.add_lwpolyline(_rect_pts(-L / 2, -W / 2, L / 2, W / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        for hx, hy in holes:
            msp.add_circle((hx, hy), hd / 2, dxfattribs={"layer": "VISIBLE"})
        msp.add_lwpolyline(_obround_pts(0, 0, sl_len, sl_w), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"TOP VIEW  {L} mm LENGTH  {W} mm WIDTH  SLOT {sl_len}x{sl_w}  2xØ{hd}", height=3.8, dxfattribs={"insert": (-L / 2, -W / 2 - 14), "layer": "TEXT"})
        sx = L / 2 + 55
        msp.add_lwpolyline(_rect_pts(sx, -H / 2, sx + W, H / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"SIDE VIEW  {H} mm THICKNESS", height=4, dxfattribs={"insert": (sx, -W / 2 - 14), "layer": "TEXT"})

    elif family == "multi_feature_part":
        # Complex plate combining 4 holes + slot + rectangular pocket!
        L, W, H = 140 + idx * 14, 90 + idx * 10, 18 + idx * 2
        hd, sl_len, sl_w = 10.0, 34.0, 12.0
        pw, ph, pd = 42.0, 30.0, 8.0
        holes = [(-L / 2 + 14, -W / 2 + 14), (L / 2 - 14, -W / 2 + 14), (L / 2 - 14, W / 2 - 14), (-L / 2 + 14, W / 2 - 14)]
        ref_part = bd.Box(L, W, H)
        for hx, hy in holes:
            ref_part = ref_part - bd.Cylinder(hd / 2, H + 4).moved(bd.Location((hx, hy, 0)))
        with bd.BuildPart() as bp_s:
            with bd.BuildSketch(bd.Plane.XY):
                with bd.Locations((-26, 0)):
                    bd.SlotOverall(sl_len, sl_w)
            bd.extrude(amount=H + 4, both=True)
        ref_part = ref_part - bp_s.part
        ref_part = ref_part - bd.Box(pw, ph, pd + 2).moved(bd.Location((28, 0, H / 2 - pd / 2 + 1)))
        msp.add_lwpolyline(_rect_pts(-L / 2, -W / 2, L / 2, W / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        for hx, hy in holes:
            msp.add_circle((hx, hy), hd / 2, dxfattribs={"layer": "VISIBLE"})
        msp.add_lwpolyline(_obround_pts(-26, 0, sl_len, sl_w), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_lwpolyline(_rect_pts(28 - pw / 2, -ph / 2, 28 + pw / 2, ph / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"TOP VIEW  {L} mm LENGTH  {W} mm WIDTH  POCKET DEPTH {pd} mm  4xØ{hd}", height=3.8, dxfattribs={"insert": (-L / 2, -W / 2 - 14), "layer": "TEXT"})
        sx = L / 2 + 55
        msp.add_lwpolyline(_rect_pts(sx, -H / 2, sx + W, H / 2), close=True, dxfattribs={"layer": "VISIBLE"})
        msp.add_text(f"SIDE VIEW  {H} mm THICKNESS", height=4, dxfattribs={"insert": (sx, -W / 2 - 14), "layer": "TEXT"})

    assert ref_part is not None
    bd.export_step(ref_part, str(ref_step))
    doc.saveas(str(dxf_path))
    return {
        "id": item_id,
        "family": family,
        "split": split,
        "drawing_path": str(dxf_path),
        "reference_step": str(ref_step),
        "note": expected_status_note,
    }


def _make_incomplete_missing_dim_sample() -> Dict[str, Any]:
    """Single-view plate with NO thickness/side view — MUST report NEEDS CLARIFICATION honestly!"""
    dxf_path = DWG_DIR / "INCOMPLETE_01_missing_thickness.dxf"
    doc, msp = _new_dxf()
    msp.add_lwpolyline(_rect_pts(-60, -40, 60, 40), close=True, dxfattribs={"layer": "VISIBLE"})
    msp.add_circle((0, 0), 12.0, dxfattribs={"layer": "VISIBLE"})
    msp.add_text("TOP VIEW  120 mm LENGTH  80 mm WIDTH", height=4, dxfattribs={"insert": (-60, -54), "layer": "TEXT"})
    doc.saveas(str(dxf_path))
    return {"id": "INC_01", "family": "incomplete_single_view", "split": "blind_test", "drawing_path": str(dxf_path)}


def main() -> None:
    t0 = time.perf_counter()
    families = [
        "shaft", "flange", "bearing_housing", "l_bracket", "mounting_plate",
        "stepped_component", "cavity_housing", "holes_and_slots", "multi_feature_part",
    ]
    splits = ["development", "validation", "blind_test"]

    dataset = []
    n = 0
    for fam in families:
        for idx, sp in enumerate(splits):
            n += 1
            dataset.append(_make_sample(f"BB_{n:02d}", fam, sp, idx))

    results: List[Dict[str, Any]] = []
    for item in dataset:
        # STRICT BLIND BOUNDARY: ONLY item["drawing_path"] enters reconstruct_blind_from_drawing!
        t_item = time.perf_counter()
        err_msg = None
        cmp_metrics: Dict[str, Any] = {}
        ver_status = "FAILED"
        iters = 0
        try:
            rec = reconstruct_blind_from_drawing(
                Path(item["drawing_path"]),
                units="mm",
                projection="third_angle",
                out_verification_path=OUT_VERIF / f"{item['id']}_{item['family']}.png",
                max_iterations=4,
            )
            ver_status = rec["verification_status"]
            iters = len(rec["iteration_history"])
            # Load HIDDEN reference STEP strictly for independent post-hoc evaluation!
            ref_solid = bd.import_step(item["reference_step"])
            cmp_metrics = compare_solids_ocp(ref_solid, rec["part"], sample_pts=600)
            # Export reconstructed solid & verify STEP round-trip
            rec_step = OUT_VERIF / f"{item['id']}_reconstructed.step"
            bd.export_step(rec["part"], str(rec_step))
            reopened = bd.import_step(str(rec_step))
            cmp_metrics["step_roundtrip_ok"] = bool(
                rec_step.stat().st_size > 100
                and abs(float(reopened.volume) - float(rec["part"].volume)) / max(float(rec["part"].volume), 1.0) < 0.002
            )
        except Exception as exc:
            err_msg = str(exc)

        row = {
            "id": item["id"],
            "family": item["family"],
            "split": item["split"],
            "format": Path(item["drawing_path"]).suffix.lstrip(".").lower(),
            "elapsed_s": round(time.perf_counter() - t_item, 2),
            "verification_status": ver_status,
            "iterations": iters,
            "error": err_msg,
            **cmp_metrics,
        }
        results.append(row)
        print(
            f"[{row['id']}] {row['family']:19s} | {row['split']:11s} | "
            f"IoU={row.get('boolean_iou_3d', 0):.3f} | VolErr={row.get('volume_error_pct', -1):6.2f}% | "
            f"BBoxErr={row.get('max_bbox_error_mm', -1):5.2f}mm | SurfMean={row.get('mean_surface_dist_mm', -1)}mm | "
            f"CylErr={row.get('max_cylinder_diam_error_mm', -1)}mm | {ver_status}"
            + (f" | ERR={err_msg}" if err_msg else "")
        )

    # Also test deliberate incomplete drawing -> MUST return NEEDS CLARIFICATION!
    inc = _make_incomplete_missing_dim_sample()
    inc_res = reconstruct_blind_from_drawing(
        Path(inc["drawing_path"]),
        out_verification_path=OUT_VERIF / "INC_01_verify.png",
        max_iterations=2,
    )
    incomplete_check = {
        "id": inc["id"],
        "verification_status": inc_res["verification_status"],
        "missing_info": inc_res["missing_info"],
        "honestly_flagged": inc_res["verification_status"] == "NEEDS CLARIFICATION",
    }
    print(f"[INC_01] incomplete_drawing -> {incomplete_check['verification_status']} | missing={incomplete_check['missing_info']}")

    # Aggregate per family, per split, and per format — FAILURES STAY IN EVERY DENOMINATOR (IoU = 0.0)!
    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"count": 0}
        ious = [float(r["boolean_iou_3d"]) if (r.get("error") is None and r.get("boolean_iou_3d") is not None) else 0.0 for r in rows]
        verrs = [float(r["volume_error_pct"]) if (r.get("error") is None and r.get("volume_error_pct") is not None) else 100.0 for r in rows]
        berrs = [float(r["max_bbox_error_mm"]) if (r.get("error") is None and r.get("max_bbox_error_mm") is not None) else 999.0 for r in rows]
        sdists = [float(r["mean_surface_dist_mm"]) if (r.get("error") is None and r.get("mean_surface_dist_mm") is not None) else 999.0 for r in rows]
        cerrs = [float(r["max_cylinder_diam_error_mm"]) if (r.get("error") is None and r.get("max_cylinder_diam_error_mm") is not None) else 999.0 for r in rows]
        return {
            "count": len(rows),
            "VERIFIED": sum(1 for r in rows if r.get("verification_status") == "VERIFIED"),
            "PARTIALLY VERIFIED": sum(1 for r in rows if r.get("verification_status") == "PARTIALLY VERIFIED"),
            "NEEDS CLARIFICATION": sum(1 for r in rows if r.get("verification_status") == "NEEDS CLARIFICATION"),
            "FAILED": sum(1 for r in rows if r.get("verification_status") == "FAILED" or r.get("error") is not None),
            "watertight_sanity_count": sum(1 for r in rows if r.get("rec_valid") and r.get("rec_solids") == 1),
            "step_roundtrip_ok": sum(1 for r in rows if r.get("step_roundtrip_ok")),
            "high_accuracy_iou_ge_095": sum(1 for x in ious if x >= 0.95),
            "mean_boolean_iou_3d": round(float(np.mean(ious)), 4),
            "mean_volume_error_pct": round(float(np.mean(verrs)), 2),
            "mean_max_bbox_err_mm": round(float(np.mean(berrs)), 2),
            "mean_surface_dist_mm": round(float(np.mean(sdists)), 3),
            "mean_cyl_diam_err_mm": round(float(np.mean(cerrs)), 3),
        }

    formats_seen = sorted({r.get("format", "dxf") for r in results})
    summary = {
        "total_drawings": len(results),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "note": "Failures score IoU=0.0, volume_err=100%, bbox_err=999mm and stay in every denominator. watertight_sanity_count is NOT an accuracy metric.",
        "overall": _agg(results),
        "by_split": {sp: _agg([r for r in results if r["split"] == sp]) for sp in splits},
        "by_format": {fm: _agg([r for r in results if r.get("format") == fm]) for fm in formats_seen},
        "by_family": {fam: _agg([r for r in results if r["family"] == fam]) for fam in families},
        "incomplete_drawing_check": incomplete_check,
    }

    out_json = OUT_DIR / "blind_benchmark_report.json"
    out_json.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    print("\n=== BLIND BENCHMARK SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved full report to {out_json}")


if __name__ == "__main__":
    main()
