"""CAD-Generation Smoke Test (50 parametric specs) — NOT a drawing reconstruction benchmark!

HONEST DISCLAIMER:
  This script passes the ground-truth `ParametricModelSpec` directly into `generate_cad_result()`.
  It verifies OpenCASCADE B-Rep generation, STEP round-trip, and basic DXF parsing of text labels.
  It does NOT test blind 2D-drawing-to-3D reconstruction accuracy.
  For honest end-to-end blind evaluation, run `backend/scripts/honest_multiformat_benchmark.py`.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import build123d as bd
import ezdxf

from app.schemas import ParametricModelSpec
from app.services.cad_engine import generate_cad_result, export_solid_file
from app.services.file_processor import parse_dxf_entities
from app.services.ocr_engine import extract_dimensions_from_texts

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "benchmark_50"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _make_dxf(path: Path, w: float, h: float, thickness: float, part_label: str, holes: List[tuple]) -> None:
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 4
    msp = doc.modelspace()
    msp.add_lwpolyline([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], close=True)
    for hx, hy, d in holes:
        msp.add_circle((hx, hy), radius=d / 2.0)
    msp.add_text(f"{w:g} mm LENGTH", height=3.5, dxfattribs={"insert": (-w / 4, -h / 2 - 8)})
    msp.add_text(f"{h:g} mm WIDTH", height=3.5, dxfattribs={"insert": (w / 2 + 4, 0)})
    msp.add_text(f"{thickness:g} mm THICKNESS", height=3.5, dxfattribs={"insert": (-w / 2, h / 2 + 6)})
    if holes:
        msp.add_text(f"{len(holes)}xØ{holes[0][2]:g}", height=3.5, dxfattribs={"insert": (0, h / 2 + 6)})
    msp.add_text(f"TOP VIEW - {part_label}", height=3.0, dxfattribs={"insert": (-w / 2, -h / 2 - 15)})
    doc.saveas(str(path))


def _build_specs() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    # 50 varied mechanical parts across 8 families
    idx = 0
    # 10 plates with holes
    for i in range(10):
        L, W, H, D = 80 + i * 10, 50 + i * 6, 6 + i * 2, 6 + (i % 4) * 2
        items.append({"id": f"BM_{idx+1:02d}", "family": "plate_with_holes", "spec": ParametricModelSpec(part_type="plate_with_holes", part_name=f"plate_{i}", length=L, width=W, height=H, hole_pattern_type="corners", hole_pattern_count=4, hole_pattern_diameter=D), "holes": [(-L/2+10, -W/2+10, D), (L/2-10, -W/2+10, D), (L/2-10, W/2-10, D), (-L/2+10, W/2-10, D)]})
        idx += 1
    # 8 flanges
    for i in range(8):
        OD, ID, H = 70 + i * 10, 22 + i * 4, 10 + i * 2
        items.append({"id": f"BM_{idx+1:02d}", "family": "cylinder_flange", "spec": ParametricModelSpec(part_type="cylinder_flange", part_name=f"flange_{i}", length=OD, width=OD, height=H, outer_diameter=OD, inner_diameter=ID, boss_diameter=ID + 16, boss_height=10 + i, hole_pattern_type="circular", hole_pattern_count=4 + (i % 3) * 2, hole_pattern_diameter=8, hole_pattern_pcd=OD * 0.72), "holes": [(0, 0, ID)]})
        idx += 1
    # 7 shafts
    for i in range(7):
        L, OD, SD = 80 + i * 15, 36 + i * 4, 24 + i * 2
        items.append({"id": f"BM_{idx+1:02d}", "family": "revolved_shaft", "spec": ParametricModelSpec(part_type="revolved_shaft", part_name=f"shaft_{i}", length=L, width=OD, height=OD, outer_diameter=OD, boss_diameter=SD, step_length=L * 0.42), "holes": []})
        idx += 1
    # 6 L-brackets
    for i in range(6):
        L, W, H, T = 70 + i * 10, 40 + i * 6, 55 + i * 8, 6 + i
        items.append({"id": f"BM_{idx+1:02d}", "family": "l_bracket", "spec": ParametricModelSpec(part_type="l_bracket", part_name=f"lbracket_{i}", length=L, width=W, height=H, wall_thickness=T), "holes": []})
        idx += 1
    # 5 stepped blocks
    for i in range(5):
        L, W, H = 75 + i * 12, 45 + i * 5, 16 + i * 4
        items.append({"id": f"BM_{idx+1:02d}", "family": "stepped_block", "spec": ParametricModelSpec(part_type="stepped_block", part_name=f"step_{i}", length=L, width=W, height=H, step_length=L * 0.45, step_height=H * 0.7), "holes": []})
        idx += 1
    # 5 enclosures
    for i in range(5):
        L, W, H, T = 80 + i * 15, 55 + i * 10, 35 + i * 6, 3 + (i % 3)
        items.append({"id": f"BM_{idx+1:02d}", "family": "enclosure_shell", "spec": ParametricModelSpec(part_type="enclosure_shell", part_name=f"shell_{i}", length=L, width=W, height=H, wall_thickness=T), "holes": []})
        idx += 1
    # 5 slotted rib brackets
    for i in range(5):
        c2c, r_o, r_i, H = 80 + i * 10, 28 + i * 2, 12 + i, 36 + i * 6
        items.append({"id": f"BM_{idx+1:02d}", "family": "slotted_rib_bracket", "spec": ParametricModelSpec(part_type="slotted_rib_bracket", part_name=f"slotbr_{i}", length=c2c + 2 * r_o, width=r_o + 60 + r_o * 0.7, height=H, slot_length=c2c, base_outer_radius=r_o, slot_inner_radius=r_i, boss_offset_y=60 + i * 5, boss_outer_radius=20 + i * 2, boss_hole_diameter=14 + i, boss_depth=H * 0.65, rib_depth=H * 0.42, fillet_radius=12), "holes": []})
        idx += 1
    # 4 flanged boss brackets
    for i in range(4):
        W, D, T, BH = 68 + i * 8, 32 + i * 4, 8 + i * 2, 54 + i * 6
        items.append({"id": f"BM_{idx+1:02d}", "family": "flanged_boss_bracket", "spec": ParametricModelSpec(part_type="flanged_boss_bracket", part_name=f"fboss_{i}", length=W, width=D, height=T, boss_offset_y=BH, outer_diameter=26 + i * 4, inner_diameter=10 + i * 2, boss_depth=12 + i, hole_pattern_pcd=W - 22, hole_pattern_diameter=10 + i, rib_depth=8 + i, fillet_radius=12), "holes": []})
        idx += 1

    # Deterministic stratified split: 30 dev / 10 val / 10 held-out test
    for i, it in enumerate(items):
        if i % 5 == 4:
            it["split"] = "held_out_test"
        elif i % 5 == 3:
            it["split"] = "validation"
        else:
            it["split"] = "development"
    return items


def main() -> None:
    items = _build_specs()
    assert len(items) == 50
    results = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for it in items:
            spec: ParametricModelSpec = it["spec"]
            dxf_path = tmp / f"{it['id']}.dxf"
            prev_name = f"{it['id']}_prev.png"
            _make_dxf(dxf_path, spec.length, spec.width, spec.height, it["family"], it["holes"])
            parsed = parse_dxf_entities(dxf_path, prev_name)
            dims = extract_dimensions_from_texts(parsed["texts"], default_unit="mm", source="explicit_vector")
            dim_kinds = {d["kind"] for d in dims}
            dim_ok = ("length" in dim_kinds) and ("width" in dim_kinds)

            solid_ok = False
            step_ok = False
            vol = 0.0
            vol_err = None
            err_msg = None
            try:
                part, res = generate_cad_result(spec)
                solid_ok = bool(res["properties"]["is_valid_solid"])
                vol = float(res["properties"]["volume_mm3"])
                sp = tmp / f"{it['id']}.step"
                export_solid_file(part, "step", sp)
                reopened = bd.import_step(str(sp))
                rvol = float(reopened.volume)
                vol_err = abs(rvol - vol) / max(vol, 1.0) * 100.0
                step_ok = bool(sp.stat().st_size > 100 and vol_err < 0.5)
            except Exception as exc:
                err_msg = str(exc)

            results.append({
                "id": it["id"],
                "family": it["family"],
                "split": it["split"],
                "dims_extracted": len(dims),
                "dim_extraction_ok": dim_ok,
                "solid_valid": solid_ok,
                "volume_mm3": round(vol, 1),
                "step_roundtrip_ok": step_ok,
                "step_vol_err_pct": round(vol_err, 5) if vol_err is not None else None,
                "error": err_msg,
            })

    summary = {"total": len(results), "by_split": {}}
    for sp in ("development", "validation", "held_out_test"):
        sub = [r for r in results if r["split"] == sp]
        summary["by_split"][sp] = {
            "count": len(sub),
            "dim_ok": sum(1 for r in sub if r["dim_extraction_ok"]),
            "solid_valid": sum(1 for r in sub if r["solid_valid"]),
            "step_roundtrip_ok": sum(1 for r in sub if r["step_roundtrip_ok"]),
        }

    report = {"summary": summary, "results": results}
    out_json = OUT_DIR / "benchmark_50_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))
    fails = [r for r in results if not (r["solid_valid"] and r["step_roundtrip_ok"] and r["dim_extraction_ok"])]
    print(f"Failures: {len(fails)}")
    for f in fails:
        print("  FAIL:", f)


if __name__ == "__main__":
    main()
