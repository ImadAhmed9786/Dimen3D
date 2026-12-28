"""Phase 9 held-out benchmark: automatic vs simulated engineer confirmation.

Automatic: upload -> analyze -> reconstruct.
Confirmed: additionally confirm units (mm) when prompted, select first
parametric variant / first detected part when those questions are raised
(simulated engineer; reported separately, never merged into automatic).
"""
from __future__ import annotations

import json
import mimetypes
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

HELD_DIR = ROOT / "benchmark" / "real" / "fair-heldout-drawings"
OUT_JSON = ROOT / "benchmark" / "fair-heldout" / "report.json"
OUT_MD = ROOT / "FAIR_HELDOUT_REPORT.md"


def _verdict(detail: dict) -> tuple[str, str | None, dict]:
    rep = detail.get("report") or {}
    status = str(rep.get("verification_status") or "FAILED")
    chk_a = ((rep.get("checks") or {}).get("CHECK_A_FRONT_PROJECTION") or {}).get("status")
    return status, chk_a, rep


def run_one(client, fp: Path) -> tuple[dict, dict]:
    mime = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
    cid = None
    try:
        with fp.open("rb") as fh:
            r = client.post("/api/conversions/upload",
                            files={"file": (fp.name, fh, mime)},
                            data={"units": "mm", "projection": "third_angle"})
        if r.status_code != 201:
            err = {"verdict": "FAILED", "error": f"upload HTTP {r.status_code}: {r.text[:200]}"}
            return err, dict(err)
        cid = r.json()["id"]
        r = client.post(f"/api/conversions/{cid}/analyze")
        if r.status_code != 200:
            err = {"verdict": "FAILED", "error": f"analyze HTTP {r.status_code}: {r.text[:200]}"}
            return err, dict(err)
        detail = r.json()
        analysis = detail.get("analysis") or {}
        unclass = len(analysis.get("unclassified_callouts") or [])
        spec = detail.get("parameters")
        if not spec:
            err = {"verdict": "FAILED", "unclassified": unclass,
                   "error": "analyze returned empty parameters"}
            return err, dict(err)
        r = client.post(f"/api/conversions/{cid}/reconstruct", json={"parameters": spec})
        if r.status_code != 200:
            auto = {"verdict": "FAILED", "unclassified": unclass,
                    "error": f"reconstruct HTTP {r.status_code}: {r.text[:200]}"}
        else:
            status, chk_a, rep = _verdict(r.json())
            auto = {"verdict": status, "check_a": chk_a, "unclassified": unclass,
                    "missing": (rep.get("missing_information") or [])[:6]}
        # Simulated engineer confirmation on same conversion.
        confirmations = []
        missing = " ".join(analysis.get("missing_info") or []).lower()
        if "units assumed" in missing or "units not stated" in missing:
            confirmations.append({"key": "units", "value": "mm"})
        parametric = analysis.get("parametric")
        if parametric and parametric.get("variants"):
            confirmations.append({"key": "variant", "value": parametric["variants"][0]["id"]})
        multipart = analysis.get("multipart")
        if multipart and multipart.get("parts"):
            confirmations.append({"key": "part", "value": multipart["parts"][0]["id"]})
        if not confirmations:
            return auto, dict(auto)
        r = client.post(f"/api/conversions/{cid}/confirm-clarifications",
                        json={"confirmations": confirmations, "rebuild_solid": True})
        if r.status_code != 200:
            return auto, {"verdict": "FAILED", "unclassified": unclass,
                          "error": f"confirm HTTP {r.status_code}: {r.text[:300]}"}
        status, chk_a, rep = _verdict(r.json())
        conf = {"verdict": status, "check_a": chk_a, "unclassified": unclass,
                "confirmations": [c["key"] for c in confirmations],
                "missing": (rep.get("missing_information") or [])[:6]}
        return auto, conf
    except Exception as exc:
        err = {"verdict": "FAILED", "error": f"{type(exc).__name__}: {exc}"}
        return err, dict(err)
    finally:
        if cid:
            try:
                client.delete(f"/api/conversions/{cid}")
            except Exception:
                pass


def main() -> None:
    from fastapi.testclient import TestClient
    from app.database import init_db
    from app.main import app

    manifest = json.loads((HELD_DIR / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest if isinstance(manifest, list) else manifest.get("drawings", [])
    init_db()
    client = TestClient(app)
    results = []
    t0 = time.perf_counter()
    for i, entry in enumerate(entries, 1):
        fp = HELD_DIR / entry["file"]
        auto, conf = run_one(client, fp)
        row = {"id": entry.get("id", f"FAIR_{i:02d}"), "file": entry["file"],
               "format": entry.get("format"), "part_type": entry.get("part_type"),
               "auto": auto, "confirmed": conf}
        results.append(row)
        print(f"{row['id']} auto={auto['verdict']} confirmed={conf['verdict']} "
              f"unclass={auto.get('unclassified')} err={auto.get('error') or conf.get('error') or ''}",
              flush=True)

    def agg(key):
        c = Counter(r[key]["verdict"] for r in results)
        return dict(c)

    summary = {"n": len(results), "elapsed_s": round(time.perf_counter() - t0, 1),
               "automatic": agg("auto"), "confirmed": agg("confirmed"),
               "failed_auto": sum(1 for r in results if r["auto"]["verdict"] == "FAILED"),
               "failed_confirmed": sum(1 for r in results if r["confirmed"]["verdict"] == "FAILED")}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"summary": summary, "results": results}, indent=2),
                        encoding="utf-8")
    lines = ["# DIMEN3D Fair Held-Out Benchmark Report (Phase 12 regression)", "",
             f"- Drawings: `{summary['n']}` via HTTP upload API",
             f"- Automatic: `{summary['automatic']}`",
             f"- Engineer-confirmed (simulated unit/variant/part): `{summary['confirmed']}`",
             "", "| ID | Format | Part Type | Auto | Confirmed | CHECK_A (conf) | Unclassified | Error |",
             "|---|---|---|---|---|---|---:|---|"]
    for r in results:
        lines.append(f"| `{r['id']}` | `{r['format']}` | `{r['part_type']}` | "
                     f"`{r['auto']['verdict']}` | `{r['confirmed']['verdict']}` | "
                     f"`{r['confirmed'].get('check_a') or '—'}` | "
                     f"{r['auto'].get('unclassified', '—')} | "
                     f"{r['auto'].get('error') or r['confirmed'].get('error') or ''} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
