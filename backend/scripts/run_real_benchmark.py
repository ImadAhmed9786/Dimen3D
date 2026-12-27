"""Run the real-drawing benchmark (`benchmark/real/manifest.json`) through the ACTUAL HTTP upload API!

- NEVER calls internal reconstruction helpers directly: exercises
    POST /api/conversions/upload -> POST /api/conversions/{id}/analyze -> POST /api/conversions/{id}/reconstruct
- Optional `reference_step` enables true OpenCASCADE Boolean IoU / volume / bbox / cylinder Ø / hole-center checks.
- Denominator-safe reporting identical in shape to `docs/BENCHMARK_REPORT.md` plus per-part blockers & taxonomy.
- Skips template placeholder entries whose file does not exist and reports honestly when 0 real files are staged.
"""
from __future__ import annotations

import json
import math
import mimetypes
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent
ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))

from fastapi.testclient import TestClient

from app.database import init_db
from app.main import app
from app.services.cad_verifier import compare_solids_ocp
from app.services.export_engine import load_verified_brep

REAL_DIR = ROOT / "benchmark" / "real"
MANIFEST = REAL_DIR / "manifest.json"
OUT_JSON = REAL_DIR / "report.json"
OUT_MD = ROOT / "docs" / "REAL_BENCHMARK_REPORT.md"


def _extract_ocp_hole_centers_xy(part: Any) -> List[Tuple[float, float, float]]:
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    bb = part.bounding_box()
    cx0, cy0 = 0.5 * (bb.min.X + bb.max.X), 0.5 * (bb.min.Y + bb.max.Y)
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


def _hole_pos_errs(ref_solid: Any, rec_solid: Any) -> Dict[str, Any]:
    ref_h = _extract_ocp_hole_centers_xy(ref_solid)
    rec_h = _extract_ocp_hole_centers_xy(rec_solid)
    if not ref_h:
        return {"hole_pos_err_mean_mm": 0.0, "hole_pos_err_max_mm": 0.0}
    if not rec_h:
        return {"hole_pos_err_mean_mm": 999.0, "hole_pos_err_max_mm": 999.0}
    errs = [min(math.hypot(rx - mx, ry - my) for mx, my, _ in rec_h) for rx, ry, _ in ref_h]
    return {"hole_pos_err_mean_mm": round(float(np.mean(errs)), 3), "hole_pos_err_max_mm": round(float(np.max(errs)), 3)}


def _classify_blockers(report: Dict[str, Any], err_msg: Any) -> List[str]:
    tags: List[str] = []
    if err_msg:
        tags.append("PIPELINE_ERROR")
        return tags
    for m in report.get("missing_information") or []:
        ml = m.lower()
        if "scale calibration" in ml:
            tags.append("SCALE_CALIBRATION_RESIDUAL")
        elif "depth" in ml:
            tags.append("HOLE_DEPTH_UNCONFIRMED")
        elif "hatched" in ml or "section" in ml:
            tags.append("SECTION_VIEW_MISSING")
        elif "thickness" in ml or "height" in ml:
            tags.append("MISSING_THICKNESS")
        elif "disagrees" in ml:
            tags.append("CALLOUT_DISAGREEMENT")
        elif "detected" in ml and "hole" in ml:
            tags.append("HOLE_COUNT_MISMATCH")
        else:
            tags.append("MISSING_OR_AMBIGUOUS_INFO")
    if report.get("unconsumed_callouts"):
        tags.append("UNCONSUMED_CALLOUT")
    if report.get("orphan_features"):
        tags.append("ORPHAN_FEATURE")
    if report.get("failed_features"):
        tags.append("FAILED_BOOLEAN_FEATURE")
    if report.get("fallback_flags"):
        tags.append("FALLBACK_USED")
    chk_a = ((report.get("checks") or {}).get("CHECK_A_FRONT_PROJECTION") or {}).get("status")
    if chk_a in ("FAIL", "WARN"):
        tags.append(f"CHECK_A_{chk_a}")
    return sorted(set(tags))


def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"count": 0}
    has_ref = [r for r in rows if r.get("has_ref")]

    def _mean(key: str, default: float):
        if not has_ref:
            return None
        return round(float(np.mean([float(r[key]) if (r.get("error") is None and r.get(key) is not None) else default for r in has_ref])), 4)

    def _max(key: str, default: float):
        if not has_ref:
            return None
        return round(float(np.max([float(r[key]) if (r.get("error") is None and r.get(key) is not None) else default for r in has_ref])), 4)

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
            and r.get("has_ref")
            and (r.get("boolean_iou_3d") or 0.0) < 0.95
        ),
        "mean_boolean_iou_3d": _mean("boolean_iou_3d", 0.0),
        "mean_volume_error_pct": _mean("volume_error_pct", 100.0),
        "mean_max_bbox_err_mm": _mean("max_bbox_error_mm", 999.0),
        "mean_cyl_diam_err_mm": _mean("max_cylinder_diam_error_mm", 999.0),
        "mean_hole_pos_err_mm": _mean("hole_pos_err_mean_mm", 999.0),
        "max_hole_pos_err_mm": _max("hole_pos_err_max_mm", 999.0),
    }


def main() -> None:
    if not MANIFEST.is_file():
        print(f"Manifest not found: {MANIFEST}")
        sys.exit(1)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = manifest.get("drawings") or []
    active = [e for e in entries if (REAL_DIR / e["file"]).is_file()]

    if not active:
        msg = {
            "status": "NO_REAL_DRAWINGS_STAGED",
            "manifest": str(MANIFEST),
            "staged_count": 0,
            "network_note": manifest.get("network_status_note"),
            "instructions": manifest.get("instructions"),
        }
        OUT_JSON.write_text(json.dumps(msg, indent=2), encoding="utf-8")
        OUT_MD.write_text(
            "# DIMEN3D Real-Drawing Benchmark Report\n\n"
            "- **Status**: `NO_REAL_DRAWINGS_STAGED` (`0` real files currently present in `benchmark/real/drawings/`).\n"
            f"- **Why**: {manifest.get('network_status_note')}\n"
            "- **Next step**: Stage 15+ real drawings per [benchmark/real/README.md](file:///d:/Models/Dimen3D/benchmark/real/README.md), register provenance in `benchmark/real/manifest.json`, and run `backend/.venv/Scripts/python.exe backend/scripts/run_real_benchmark.py`.\n",
            encoding="utf-8",
        )
        print(json.dumps(msg, indent=2))
        return

    import build123d as bd

    init_db()
    client = TestClient(app)
    results: List[Dict[str, Any]] = []
    taxonomy_counter: Counter = Counter()
    t0 = time.perf_counter()

    for entry in active:
        fp = REAL_DIR / entry["file"]
        ref_rel = entry.get("reference_step")
        ref_path = (REAL_DIR / ref_rel) if ref_rel else None
        has_ref = bool(ref_path and ref_path.is_file())
        mime = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
        err_msg = None
        ver_status = "FAILED"
        chk_a_st = None
        rep: Dict[str, Any] = {}
        cmp_metrics: Dict[str, Any] = {}
        cid = None
        t_i = time.perf_counter()
        try:
            with fp.open("rb") as fh:
                r_up = client.post(
                    "/api/conversions/upload",
                    files={"file": (fp.name, fh, mime)},
                    data={"units": entry.get("units", "mm"), "projection": entry.get("projection", "third_angle")},
                )
            if r_up.status_code != 201:
                raise RuntimeError(f"upload HTTP {r_up.status_code}: {r_up.text[:200]}")
            cid = r_up.json()["id"]

            r_ana = client.post(f"/api/conversions/{cid}/analyze")
            if r_ana.status_code != 200:
                raise RuntimeError(f"analyze HTTP {r_ana.status_code}: {r_ana.text[:200]}")
            spec = r_ana.json().get("parameters")
            if not spec:
                raise RuntimeError("analyze returned empty parameters")

            r_rec = client.post(f"/api/conversions/{cid}/reconstruct", json={"parameters": spec})
            if r_rec.status_code != 200:
                raise RuntimeError(f"reconstruct HTTP {r_rec.status_code}: {r_rec.text[:200]}")
            rep = r_rec.json().get("report") or {}
            ver_status = str(rep.get("verification_status") or "FAILED")
            chk_a_st = ((rep.get("checks") or {}).get("CHECK_A_FRONT_PROJECTION") or {}).get("status")

            if has_ref and ref_path is not None:
                part = load_verified_brep(cid)
                if part is not None:
                    ref_solid = bd.import_step(str(ref_path))
                    cmp_metrics = compare_solids_ocp(ref_solid, part, sample_pts=400)
                    cmp_metrics.update(_hole_pos_errs(ref_solid, part))
                else:
                    cmp_metrics = {"boolean_iou_3d": 0.0, "volume_error_pct": 100.0, "max_bbox_error_mm": 999.0, "hole_pos_err_mean_mm": 999.0, "hole_pos_err_max_mm": 999.0}
        except Exception as exc:
            err_msg = str(exc)
        finally:
            if cid:
                client.delete(f"/api/conversions/{cid}")

        blockers = _classify_blockers(rep, err_msg) if ver_status != "VERIFIED" else []
        for b in blockers:
            taxonomy_counter[b] += 1

        results.append({
            "id": entry["id"],
            "file": entry["file"],
            "format": entry.get("format", fp.suffix.lstrip(".")),
            "part_type": entry.get("part_type", "other"),
            "has_section_or_gdt": bool(entry.get("has_section_or_gdt", False)),
            "source_url_or_ref": entry.get("source_url_or_ref"),
            "license": entry.get("license"),
            "has_ref": has_ref,
            "elapsed_s": round(time.perf_counter() - t_i, 2),
            "verification_status": ver_status,
            "check_a_status": chk_a_st,
            "blockers": blockers,
            "missing_information": (rep.get("missing_information") or [])[:10],
            "unconsumed_callouts_count": len(rep.get("unconsumed_callouts") or []),
            "error": err_msg,
            **cmp_metrics,
        })

    formats = sorted({r["format"] for r in results})
    summary = {
        "staged_count": len(results),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "overall": _agg(results),
        "by_format": {fm: _agg([r for r in results if r["format"] == fm]) for fm in formats},
        "blocker_taxonomy": dict(taxonomy_counter.most_common()),
    }
    OUT_JSON.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")

    lines = [
        "# DIMEN3D Real-Drawing Benchmark Report",
        "",
        f"- **Drawings evaluated (via HTTP upload API)**: `{summary['staged_count']}`",
        f"- **Elapsed**: `{summary['elapsed_s']} s`",
        "",
        "## Summary by Format",
        "",
        "| Format | N | VERIFIED | PARTIALLY VERIFIED | NEEDS CLARIFICATION | FAILED | Silent Wrong VERIFIED | CHECK_A (P/W/F) | Watertight (sanity) | Mean IoU | Mean Vol Err % | Mean BBox Err (mm) | Mean Cyl Ø Err (mm) | Hole Pos Mean / Max (mm) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fm in formats:
        a = summary["by_format"][fm]
        hp_s = f"{a['mean_hole_pos_err_mm']} / {a['max_hole_pos_err_mm']}" if a["mean_hole_pos_err_mm"] is not None else "—"
        lines.append(
            f"| `{fm}` | {a['count']} | {a['VERIFIED']} | {a['PARTIALLY VERIFIED']} | {a['NEEDS CLARIFICATION']} | {a['FAILED']} | {a['silent_wrong_verified_count']} | {a['CHECK_A_PASS']}/{a['CHECK_A_WARN']}/{a['CHECK_A_FAIL']} | {a['watertight_sanity_count']} | {a['mean_boolean_iou_3d'] if a['mean_boolean_iou_3d'] is not None else '—'} | {a['mean_volume_error_pct'] if a['mean_volume_error_pct'] is not None else '—'} | {a['mean_max_bbox_err_mm'] if a['mean_max_bbox_err_mm'] is not None else '—'} | {a['mean_cyl_diam_err_mm'] if a['mean_cyl_diam_err_mm'] is not None else '—'} | {hp_s} |"
        )
    lines += [
        "",
        "## Root-Cause Blocker Taxonomy",
        "",
        "| Root Cause | Parts |",
        "|---|---:|",
    ]
    for k, v in summary["blocker_taxonomy"].items():
        lines.append(f"| `{k}` | {v} |")
    lines += [
        "",
        "## Per-Part Results",
        "",
        "| ID | Format | Part Type | Verdict | CHECK_A | IoU | Hole Pos Mean/Max (mm) | Blockers | Error |",
        "|---|---|---|---|---|---:|---:|---|---|",
    ]
    for r in results:
        hp_r = f"{r['hole_pos_err_mean_mm']} / {r['hole_pos_err_max_mm']}" if "hole_pos_err_mean_mm" in r else "—"
        lines.append(
            f"| `{r['id']}` | `{r['format']}` | `{r['part_type']}` | `{r['verification_status']}` | `{r.get('check_a_status', '—')}` | "
            f"{r.get('boolean_iou_3d', '—')} | {hp_r} | {', '.join(r['blockers']) or '—'} | {r.get('error') or ''} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
