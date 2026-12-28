# DIMEN3D Phase 8 — Held-Out Exam Report (Raw First Run)

- **HEAD commit used**: `5fc8422` (**zero code changes before raw run**)
- **Source**: `benchmark/real/heldout-drawings/` (untracked; 22 unseen drawings across manufacturer datasheets, standards, and university machine-drawing sheets)
- **Drawings evaluated (via HTTP upload API)**: `22` (`13` `vector_pdf` + `9` `raster_pdf`)
- **Reference STEPs available**: `0` (so 3D Boolean IoU and automated silent-wrong count against ground-truth CAD cannot be computed — reported as `—` / `N/A`, never guessed)
- **Elapsed**: `413.8 s`
- **Unit-confirmation prompts triggered**: `4/22`

## Overall Totals (Automatic vs After Simulated Unit Confirmation)

| Run Mode | N | VERIFIED | PARTIALLY VERIFIED | NEEDS CLARIFICATION | FAILED | Crashes | Silent-Wrong vs Ref | CHECK_A (P/W/F) | Watertight (sanity) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **Automatic** | 22 | 0 | 0 | 20 | 2 | 2 | N/A (no ref STEP) | 0/7/13 | 20 |
| **+ Simulated Unit Confirm** | 22 | 0 | 0 | 20 | 2 | 0 | N/A (no ref STEP) | 0/7/13 | 20 |

## Summary by Format (Automatic)

| Format | N | VERIFIED | PARTIALLY | NEEDS CLAR. | FAILED | Crashes | CHECK_A (P/W/F) | Watertight |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `raster_pdf` | 9 | 0 | 0 | 9 | 0 | 0 | 0/4/5 | 9 |
| `vector_pdf` | 13 | 0 | 0 | 11 | 2 | 2 | 0/3/8 | 11 |

## Summary by Format (After Simulated Unit Confirmation)

| Format | N | VERIFIED | PARTIALLY | NEEDS CLAR. | FAILED | Crashes | CHECK_A (P/W/F) | Watertight |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `raster_pdf` | 9 | 0 | 0 | 9 | 0 | 0 | 0/4/5 | 9 |
| `vector_pdf` | 13 | 0 | 0 | 11 | 2 | 0 | 0/3/8 | 11 |

## Root-Cause Blocker Taxonomy (Automatic Run)

| Root Cause | Parts |
|---|---:|
| `MISSING_OR_AMBIGUOUS_INFO` | 20 |
| `ORPHAN_FEATURE` | 18 |
| `UNCONSUMED_CALLOUT` | 15 |
| `MISSING_THICKNESS` | 14 |
| `CHECK_A_FAIL` | 13 |
| `SECTION_VIEW_MISSING` | 11 |
| `CHECK_A_WARN` | 7 |
| `HOLE_COUNT_MISMATCH` | 7 |
| `SCALE_CALIBRATION_RESIDUAL` | 7 |
| `FALLBACK_USED` | 2 |
| `PIPELINE_ERROR` | 2 |
| `CALLOUT_DISAGREEMENT` | 1 |

## Per-Part Results

| ID | Format | Part Type | Auto Verdict | + Unit Confirm | CHECK_A | IoU | Blockers (Auto) | Error / Built |
|---|---|---|---|---|---|---:|---|---|
| `HELD_01` | `vector_pdf` | flat-bar mounting plate/bracket (parametric) | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` (mm) | `FAIL` | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO | Unresolved CAD Drawing |
| `HELD_02` | `vector_pdf` | revolved handwheel/flange hub (parametric) | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` (mm) | `FAIL` | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, ORPHAN_FEATURE, UNCONSUMED_CALLOUT | Unresolved CAD Drawing |
| `HELD_03` | `vector_pdf` | revolved lobed handwheel boss/flange (parametric) | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` (mm) | `FAIL` | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, ORPHAN_FEATURE | Unresolved CAD Drawing |
| `HELD_04` | `vector_pdf` | spherical flange bearing housing 2/4-hole (parametric) | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `WARN` | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, SECTION_VIEW_MISSING | Reconstructed Part |
| `HELD_05` | `vector_pdf` | mini free-mount cylinder block housing (parametric) | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `FAIL` | — | CHECK_A_FAIL, FALLBACK_USED, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT | Reconstructed Part |
| `HELD_06` | `vector_pdf` | guide cylinder housing/block (parametric) | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `FAIL` | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT | Reconstructed Part |
| `HELD_07` | `vector_pdf` | roller plate, 4x threaded holes (inches) | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `WARN` | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT | Reconstructed Part |
| `HELD_08` | `vector_pdf` | flat/L/corner brackets detail sheet (inches) | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `FAIL` | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, ORPHAN_FEATURE | Assembly / Unresolved CAD Sheet |
| `HELD_09` | `vector_pdf` | straight bushing AS81934/1 (symbol dims + tolerance table) | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `WARN` | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT | Reconstructed Part |
| `HELD_10` | `vector_pdf` | flanged bushing AS81934/2 (symbol dims + tolerance table) | `FAILED` | `FAILED` *(no prompt)* | `—` | — | PIPELINE_ERROR | reconstruct HTTP 422: {"detail":[{"type":"less_than_equal","loc":["body","parameters","len |
| `HELD_11` | `vector_pdf` | ASME B16.5 weld-neck flange NPS3 Class300 | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `FAIL` | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, ORPHAN_FEATURE, UNCONSUMED_CALLOUT | Unresolved CAD Drawing |
| `HELD_12` | `vector_pdf` | fixed bridge bearing housing/plates/pin (dimension table) | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` (mm) | `FAIL` | — | CALLOUT_DISAGREEMENT, CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO | Unresolved CAD Drawing |
| `HELD_13` | `vector_pdf` | SKF FSNL517 split plummer housing (symbol dims + numeric table) | `FAILED` | `FAILED` *(no prompt)* | `—` | — | PIPELINE_ERROR | reconstruct HTTP 422: {"detail":[{"type":"less_than_equal","loc":["body","parameters","len |
| `HELD_14` | `raster_pdf` | plummer block detail set (base/cap/brasses/bolt/shaft) | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `FAIL` | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, UNCONSUMED_CALLOUT | Reconstructed Part |
| `HELD_15` | `raster_pdf` | unprotected flanged coupling details | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `WARN` | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, UNCONSUMED_CALLOUT | Reconstructed Part |
| `HELD_16` | `raster_pdf` | screw jack body/nut/cup/spindle details | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `FAIL` | — | CHECK_A_FAIL, FALLBACK_USED, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT | Reconstructed Part |
| `HELD_17` | `raster_pdf` | bushed bearing body + bush | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `WARN` | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, UNCONSUMED_CALLOUT | Reconstructed Part |
| `HELD_18` | `raster_pdf` | piston with pin and rings | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `WARN` | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT | Reconstructed Part |
| `HELD_19` | `raster_pdf` | gib and cotter joint fork/eye ends | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `WARN` | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT | Reconstructed Part |
| `HELD_20` | `raster_pdf` | protected flanged coupling details | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `FAIL` | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT | Reconstructed Part |
| `HELD_21` | `raster_pdf` | stuffing box body/gland/bush | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `FAIL` | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT | Reconstructed Part |
| `HELD_22` | `raster_pdf` | machine vice base plate + end plate + screw | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` *(no prompt)* | `FAIL` | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT | Reconstructed Part |

## Generalization Gap vs Seen Set (Phase 7 `5fc8422`)

| Cohort | N | VERIFIED (Auto) | VERIFIED (+ Unit Confirm) | CHECK_A PASS | Notes |
|---|---:|---:|---:|---:|---|
| Seen Tier A (`REAL_01..06`, `REAL_07`, `REAL_22`) | 8 | 5 (62.5%) | — (explicit units) | 6/8 | Iterated across Phases 4–7 |
| Seen Tier B (`REAL_08..17`) | 10 | 0 (0.0%) | 4 (40.0%) | 4/10 | Single-part clean CAD PDFs (`planex2d`) |
| **Held-Out (ALL)** | 22 | 0 (0.0%) | 0 (0.0%) | 0/22 | Zero code changes; unseen mfr/std/uni PDFs |
| **Held-Out (`vector_pdf` only)** | 13 | 0 | 0 | 0/13 | Multi-page catalogs, parametric tables, ASME/DOT/SKF |
| **Held-Out (`raster_pdf` only)** | 9 | 0 | 0 | 0/9 | Scanned university detail/assembly sheets |
