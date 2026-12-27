# DIMEN3D Real-Drawing Benchmark Harness (`benchmark/real/`)

This directory holds **non-synthetic, real-world engineering drawings** (public CAD dataset sheets, textbook/ISO example drawings, or shop scans) used to validate DIMEN3D end-to-end through the **actual HTTP API upload pipeline** (`POST /api/conversions/upload` → `/analyze` → `/reconstruct`).

> **Honest Disclosure:** No synthetic parts are placed here. This harness was created in an offline sandbox without outbound network access to download external CAD datasets (e.g. GrabCAD, TraceParts, ISO samples). Drop real drawings into `benchmark/real/drawings/` (and optional reference `.step` solids into `benchmark/real/reference/`), add their provenance entries to [manifest.json](file:///d:/Models/Dimen3D/benchmark/real/manifest.json), and run:
>
> ```powershell
> cd d:\Models\Dimen3D\backend
> .\.venv\Scripts\python.exe scripts\run_real_benchmark.py
> ```

## Provenance Fields (`manifest.json`)
| Field | Required | Description |
|---|---|---|
| `id` | Yes | Unique identifier (e.g. `REAL_01`) |
| `file` | Yes | Path relative to `benchmark/real/` |
| `format` | Yes | `dxf`, `vector_pdf`, `raster_pdf`, `png`, `jpg`, `svg`, `dwg` |
| `units` | Yes | `mm` or `in` |
| `projection` | Yes | `third_angle` or `first_angle` |
| `source_url_or_ref` | Yes | Original URL, dataset name, textbook citation, or part number |
| `license` | Yes | Redistribution / usage license |
| `provenance_type` | Yes | `real_external_or_scanned` (never synthetic) |
| `reference_step` | Optional | Path relative to `benchmark/real/` for 3D Boolean IoU / volume / cylinder error |

The runner outputs:
- `benchmark/real/report.json`
- `docs/REAL_BENCHMARK_REPORT.md`

Failures and crashes stay in every denominator (`IoU = 0.0`, `volume_err = 100%`, `bbox_err = 999 mm`).
