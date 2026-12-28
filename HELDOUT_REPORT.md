# DIMEN3D Held-Out Benchmark Report (Phase 11)

- Drawings: `22` via HTTP upload API
- Automatic: `{'NEEDS CLARIFICATION': 22}`
- Engineer-confirmed (simulated unit/variant/part): `{'NEEDS CLARIFICATION': 22}`

| ID | Format | Part Type | Auto | Confirmed | CHECK_A (conf) | Unclassified | Error |
|---|---|---|---|---|---|---:|---|
| `HELD_01` | `vector_pdf` | `flat-bar mounting plate/bracket (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 16 |  |
| `HELD_02` | `vector_pdf` | `revolved handwheel/flange hub (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 16 |  |
| `HELD_03` | `vector_pdf` | `revolved lobed handwheel boss/flange (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 2 |  |
| `HELD_04` | `vector_pdf` | `spherical flange bearing housing 2/4-hole (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 11 |  |
| `HELD_05` | `vector_pdf` | `mini free-mount cylinder block housing (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 4 |  |
| `HELD_06` | `vector_pdf` | `guide cylinder housing/block (parametric)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 23 |  |
| `HELD_07` | `vector_pdf` | `roller plate, 4x threaded holes (inches)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 4 |  |
| `HELD_08` | `vector_pdf` | `flat/L/corner brackets detail sheet (inches)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 17 |  |
| `HELD_09` | `vector_pdf` | `straight bushing AS81934/1 (symbol dims + tolerance table)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `PASS` | 10 |  |
| `HELD_10` | `vector_pdf` | `flanged bushing AS81934/2 (symbol dims + tolerance table)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 24 |  |
| `HELD_11` | `vector_pdf` | `ASME B16.5 weld-neck flange NPS3 Class300` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `HELD_12` | `vector_pdf` | `fixed bridge bearing housing/plates/pin (dimension table)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 17 |  |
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

## Phase 11 (fix existing issues)

- Held-out: 0/22 VERIFIED auto, 0/22 confirmed, 22 NEEDS CLARIFICATION, 0 FAILED. Targets (>=1 auto, >=4 confirmed) missed.
- Unclassified: HELD_01 94->16, HELD_05 60->4, HELD_03 4->2, HELD_11 1->0, HELD_07 5->4.
- Built: unit_context (inch/dual binding, per-page, ambiguous -> clarification), glyph-label OCR bound to arrowhead spans, table/classification regression fix, raster verdict input + multi-part isolation wired into verdict, angle leaders + bevel/taper revolve segments.
- Seen: 5/23 auto VERIFIED, IoU 0.8288, 0 FAILED, 0 silent-wrong (identical to Phase 10).
- Full test suite: 132 passed end-to-end at Phase 11 start (Phase 10 loose end closed); Phase 11 adds 80 tests.
