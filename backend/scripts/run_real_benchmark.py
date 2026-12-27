"""Run the real-drawing benchmark (`benchmark/real/manifest.json`) through the ACTUAL HTTP upload API!

- NEVER calls internal reconstruction helpers directly: exercises
    POST /api/conversions/upload -> POST /api/conversions/{id}/analyze -> POST /api/conversions/{id}/reconstruct
- Optional `reference_step` enables true OpenCASCADE Boolean IoU / volume / bbox / cylinder Ø checks.
- Failures stay in EVERY denominator (`IoU = 0.0`, `volume_err = 100%`, `bbox_err = 999 mm`).
- Skips template placeholder entries whose file does not exist and reports honestly when 0 real files are staged.
"""
from __future__ import annotations

import json
import mimetypes
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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


def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"count": 0}
    has_ref = [r for r in rows if r.get("has_ref")]

    def _mean(key: str, default: float):
        if not has_ref:
            return None
        vals = [
            float(r[key]) if (r.get("error") is None and r.get(key) is not None) else default
            for r in has_ref
        ]
        return round(float(np.mean(vals)), 4)

    return {
        "count": len(rows),
        "VERIFIED": sum(1 for r in rows if r.get("verification_status") == "VERIFIED"),
        "PARTIALLY VERIFIED": sum(1 for r in rows if r.get("verification_status") == "PARTIALLY VERIFIED"),
        "NEEDS CLARIFICATION": sum(1 for r in rows if r.get("verification_status") == "NEEDS CLARIFICATION"),
        "FAILED": sum(1 for r in rows if r.get("verification_status") == "FAILED" or r.get("error") is not None),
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
            "- **Next step**: Drop ≥15 real drawings into `benchmark/real/drawings/`, register their provenance in `benchmark/real/manifest.json`, and run `backend/.venv/Scripts/python.exe backend/scripts/run_real_benchmark.py`.\n",
            encoding="utf-8",
        )
        print(json.dumps(msg, indent=2))
        return

    import build123d as bd

    init_db()
    client = TestClient(app)
    results: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for entry in active:
        fp = REAL_DIR / entry["file"]
        ref_rel = entry.get("reference_step")
        ref_path = (REAL_DIR / ref_rel) if ref_rel else None
        has_ref = bool(ref_path and ref_path.is_file())
        mime = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
        err_msg = None
        ver_status = "FAILED"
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

            if has_ref and ref_path is not None:
                part = load_verified_brep(cid)
                if part is not None:
                    ref_solid = bd.import_step(str(ref_path))
                    cmp_metrics = compare_solids_ocp(ref_solid, part, sample_pts=400)
                else:
                    cmp_metrics = {"boolean_iou_3d": 0.0, "volume_error_pct": 100.0, "max_bbox_error_mm": 999.0}
        except Exception as exc:
            err_msg = str(exc)
        finally:
            if cid:
                client.delete(f"/api/conversions/{cid}")

        results.append({
            "id": entry["id"],
            "file": entry["file"],
            "format": entry.get("format", fp.suffix.lstrip(".")),
            "source_url_or_ref": entry.get("source_url_or_ref"),
            "license": entry.get("license"),
            "has_ref": has_ref,
            "elapsed_s": round(time.perf_counter() - t_i, 2),
            "verification_status": ver_status,
            "error": err_msg,
            **cmp_metrics,
        })

    formats = sorted({r["format"] for r in results})
    summary = {
        "staged_count": len(results),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "overall": _agg(results),
        "by_format": {fm: _agg([r for r in results if r["format"] == fm]) for fm in formats},
    }
    OUT_JSON.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")

    lines = [
        "# DIMEN3D Real-Drawing Benchmark Report",
        "",
        f"- **Drawings evaluated (via HTTP upload API)**: `{summary['staged_count']}`",
        f"- **Elapsed**: `{summary['elapsed_s']} s`",
        "",
        "| Format | N | VERIFIED | PARTIALLY VERIFIED | NEEDS CLARIFICATION | FAILED | Silent Wrong VERIFIED | Mean IoU | Mean Vol Err % | Mean BBox Err (mm) | Mean Cyl Ø Err (mm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fm in formats:
        a = summary["by_format"][fm]
        lines.append(
            f"| `{fm}` | {a['count']} | {a['VERIFIED']} | {a['PARTIALLY VERIFIED']} | {a['NEEDS CLARIFICATION']} | {a['FAILED']} | {a['silent_wrong_verified_count']} | {a['mean_boolean_iou_3d'] or '—'} | {a['mean_volume_error_pct'] or '—'} | {a['mean_max_bbox_err_mm'] or '—'} | {a['mean_cyl_diam_err_mm'] or '—'} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
