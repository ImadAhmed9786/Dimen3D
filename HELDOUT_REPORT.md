# DIMEN3D Held-Out Benchmark Report (Phase 9)

- Drawings: `22` via HTTP upload API
- Automatic: `{'NEEDS CLARIFICATION': 22}`
- Engineer-confirmed (simulated unit/variant/part): `{'NEEDS CLARIFICATION': 22}`

| ID | Format | Part Type | Auto | Confirmed | CHECK_A (conf) | Unclassified | Error |
|---|---|---|---|---|---|---:|---|
| `HELD_01` | `vector_pdf` | `flat-bar mounting plate/bracket (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 38 |  |
| `HELD_02` | `vector_pdf` | `revolved handwheel/flange hub (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 16 |  |
| `HELD_03` | `vector_pdf` | `revolved lobed handwheel boss/flange (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 4 |  |
| `HELD_04` | `vector_pdf` | `spherical flange bearing housing 2/4-hole (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `HELD_05` | `vector_pdf` | `mini free-mount cylinder block housing (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `HELD_06` | `vector_pdf` | `guide cylinder housing/block (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `HELD_07` | `vector_pdf` | `roller plate, 4x threaded holes (inches)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `HELD_08` | `vector_pdf` | `flat/L/corner brackets detail sheet (inches)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 66 |  |
| `HELD_09` | `vector_pdf` | `straight bushing AS81934/1 (symbol dims + tolerance table)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `HELD_10` | `vector_pdf` | `flanged bushing AS81934/2 (symbol dims + tolerance table)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `HELD_11` | `vector_pdf` | `ASME B16.5 weld-neck flange NPS3 Class300` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 8 |  |
| `HELD_12` | `vector_pdf` | `fixed bridge bearing housing/plates/pin (dimension table)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 25 |  |
| `HELD_13` | `vector_pdf` | `SKF FSNL517 split plummer housing (symbol dims + numeric table)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `HELD_14` | `raster_pdf` | `plummer block detail set (base/cap/brasses/bolt/shaft)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `HELD_15` | `raster_pdf` | `unprotected flanged coupling details` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `HELD_16` | `raster_pdf` | `screw jack body/nut/cup/spindle details` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `HELD_17` | `raster_pdf` | `bushed bearing body + bush` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `HELD_18` | `raster_pdf` | `piston with pin and rings` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `HELD_19` | `raster_pdf` | `gib and cotter joint fork/eye ends` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `HELD_20` | `raster_pdf` | `protected flanged coupling details` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `HELD_21` | `raster_pdf` | `stuffing box body/gland/bush` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `HELD_22` | `raster_pdf` | `machine vice base plate + end plate + screw` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |

## Phase 9 before/after (Phase 8 raw -> Phase 9)

- Automatic: 0 VERIFIED / 20 NEEDS CLARIFICATION / 2 FAILED (HTTP 422) -> **0 VERIFIED / 22 NEEDS CLARIFICATION / 0 FAILED**. Crashes eliminated; suspect dimensions (25400 mm, 61010.8 mm) now named in NEEDS CLARIFICATION, never HTTP 422.
- Engineer-confirmed (simulated unit/variant/part): **0/22 VERIFIED** (target >=4/22 MISSED; automatic target >=1/22 MISSED).
- Unclassified annotations: HELD_01 108->38, HELD_02 219->16, HELD_03 119->4, HELD_11 35->8 (Phase 8 counts incl. table cells). Prose/table classification works; HELD_01 dense catalog page remains hardest.
- Why 0 VERIFIED: parametric sheets now raise structured variant questions and bind symbols on selection, but arrowhead/view detection on catalog sheets is too sparse (e.g. 3 arrowheads on one handwheel sheet, 0 on a bushing sheet) for scale calibration within +/-0.5%, so builders correctly refuse. Raster multi-part sheets raise part questions where detected; raster dimension lines are parsed/bound with confidence, but view pairing/scale still block VERIFIED.
- Safety: 0 silent-wrong, 0 false VERIFIED. Gates unchanged (feature_dim_graph/cad_verifier/hole_position_extractor diff vs 3142ce1 = 0 bytes; thresholds 0.25/0.05 untouched).
