# DIMEN3D Held-Out Benchmark Report (Phase 10)

- Drawings: `22` via HTTP upload API
- Automatic: `{'NEEDS CLARIFICATION': 22}`
- Engineer-confirmed (simulated unit/variant/part): `{'NEEDS CLARIFICATION': 22}`

| ID | Format | Part Type | Auto | Confirmed | CHECK_A (conf) | Unclassified | Error |
|---|---|---|---|---|---|---:|---|
| `HELD_01` | `vector_pdf` | `flat-bar mounting plate/bracket (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 94 |  |
| `HELD_02` | `vector_pdf` | `revolved handwheel/flange hub (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 16 |  |
| `HELD_03` | `vector_pdf` | `revolved lobed handwheel boss/flange (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 4 |  |
| `HELD_04` | `vector_pdf` | `spherical flange bearing housing 2/4-hole (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 11 |  |
| `HELD_05` | `vector_pdf` | `mini free-mount cylinder block housing (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 60 |  |
| `HELD_06` | `vector_pdf` | `guide cylinder housing/block (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 28 |  |
| `HELD_07` | `vector_pdf` | `roller plate, 4x threaded holes (inches)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 5 |  |
| `HELD_08` | `vector_pdf` | `flat/L/corner brackets detail sheet (inches)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 17 |  |
| `HELD_09` | `vector_pdf` | `straight bushing AS81934/1 (symbol dims + tolerance table)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `PASS` | 12 |  |
| `HELD_10` | `vector_pdf` | `flanged bushing AS81934/2 (symbol dims + tolerance table)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 27 |  |
| `HELD_11` | `vector_pdf` | `ASME B16.5 weld-neck flange NPS3 Class300` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 1 |  |
| `HELD_12` | `vector_pdf` | `fixed bridge bearing housing/plates/pin (dimension table)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 25 |  |
| `HELD_13` | `vector_pdf` | `SKF FSNL517 split plummer housing (symbol dims + numeric table)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `HELD_14` | `raster_pdf` | `plummer block detail set (base/cap/brasses/bolt/shaft)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `HELD_15` | `raster_pdf` | `unprotected flanged coupling details` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `HELD_16` | `raster_pdf` | `screw jack body/nut/cup/spindle details` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `HELD_17` | `raster_pdf` | `bushed bearing body + bush` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `HELD_18` | `raster_pdf` | `piston with pin and rings` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `HELD_19` | `raster_pdf` | `gib and cotter joint fork/eye ends` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `HELD_20` | `raster_pdf` | `protected flanged coupling details` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `HELD_21` | `raster_pdf` | `stuffing box body/gland/bush` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `HELD_22` | `raster_pdf` | `machine vice base plate + end plate + screw` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |

## Phase 10 notes

- Arrowhead detection v2 (filled+stroked triangles, merged-path subpaths, dot/tick terminators, opposite arrowheads sharing a tip both kept), bezier-circle view geometry, split-section merge, multi-page dimension-page selection, per-view scale calibration with outlier rejection and evidence rule (single dim cannot calibrate; diameter-leader/circle corroboration counts), extension/witness tracing, diagonal + symbol-number dims, raster view segmentation/pairing/per-view scale.
- Arrowhead counts page 0 before -> after: HELD_01 82->34, 02 3->21, 03 3->46, 04 0->0 (dim pages later), 05 0->0 (dim pages 8-11), 06 0->0 (dim pages 5-7), 07 0->24, 08 0->25, 09 0->18, 10 0->39, 11 16->16, 12 113->59, 13 0->0 (raster).
- Targets missed: 0/22 VERIFIED auto and confirmed (target >=1 auto, >=4 confirmed); 0 FAILED/crashes held. Closest: HELD_11 flange builds calibrated (residual 0.39%), blocked by unmodeled 37.5 deg weld bevel + CHECK_A section-vs-silhouette. HELD_09 CHECK_A PASS, scale views disagree. Catalog label glyphs (HELD_02/03), inch unit binding (HELD_04/08), wrong/partial table parse (HELD_01/06), raster view pairing not yet wired into verdict path (HELD_14-22) remain blockers.
- Seen set unregressed: 5/23 auto VERIFIED, Tier B 4/10 after unit confirmation, IoU 0.8288, 0 FAILED, 0 silent-wrong.
