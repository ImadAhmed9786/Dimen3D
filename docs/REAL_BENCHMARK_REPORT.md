# DIMEN3D Real-Drawing Benchmark Report

- **Drawings evaluated (via HTTP upload API)**: `23`
- **Elapsed**: `327.7 s`

## Summary by Format

| Format | N | VERIFIED | PARTIALLY VERIFIED | NEEDS CLARIFICATION | FAILED | Silent Wrong VERIFIED | CHECK_A (P/W/F) | Watertight (sanity) | Mean IoU | Mean Vol Err % | Mean BBox Err (mm) | Mean Cyl Ø Err (mm) | Hole Pos Mean / Max (mm) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `jpg` | 1 | 0 | 0 | 1 | 0 | 0 | 0/1/0 | 0 | 0.0 | 100.0 | 24.0 | 24.0 | 15.043 / 51.614 |
| `png` | 2 | 0 | 0 | 2 | 0 | 0 | 0/0/2 | 0 | — | — | — | — | — |
| `raster_pdf` | 1 | 0 | 0 | 1 | 0 | 0 | 0/0/1 | 0 | — | — | — | — | — |
| `vector_pdf` | 19 | 0 | 0 | 19 | 0 | 0 | 0/11/8 | 0 | 0.0 | 100.0 | 28.8 | 18.0571 | 439.0389 / 999.0 |

## Root-Cause Blocker Taxonomy

| Root Cause | Parts |
|---|---:|
| `MISSING_THICKNESS` | 23 |
| `ORPHAN_FEATURE` | 23 |
| `UNCONSUMED_CALLOUT` | 21 |
| `SECTION_VIEW_MISSING` | 19 |
| `CHECK_A_WARN` | 12 |
| `HOLE_COUNT_MISMATCH` | 11 |
| `SCALE_CALIBRATION_RESIDUAL` | 11 |
| `CHECK_A_FAIL` | 11 |
| `FALLBACK_USED` | 10 |
| `MISSING_OR_AMBIGUOUS_INFO` | 9 |

## Per-Part Results

| ID | Format | Part Type | Verdict | CHECK_A | IoU | Hole Pos Mean/Max (mm) | Blockers | Error |
|---|---|---|---|---|---:|---:|---|---|
| `REAL_01` | `vector_pdf` | `flange plate, bolt pattern` | `NEEDS CLARIFICATION` | `WARN` | 0.0 | 999.0 / 999.0 | CHECK_A_WARN, FALLBACK_USED, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_02` | `vector_pdf` | `L-bracket, holes two faces` | `NEEDS CLARIFICATION` | `WARN` | 0.0 | 28.817 / 35.598 | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, UNCONSUMED_CALLOUT |  |
| `REAL_03` | `vector_pdf` | `stepped shaft with keyway (revolved)` | `NEEDS CLARIFICATION` | `FAIL` | 0.0 | 25.098 / 26.196 | CHECK_A_FAIL, FALLBACK_USED, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_04` | `vector_pdf` | `flanged bushing (revolved), concentricity note` | `NEEDS CLARIFICATION` | `FAIL` | 0.0 | 999.0 / 999.0 | CHECK_A_FAIL, FALLBACK_USED, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_05` | `vector_pdf` | `electronics enclosure, hole depth` | `NEEDS CLARIFICATION` | `FAIL` | 0.0 | 3.915 / 5.831 | CHECK_A_FAIL, HOLE_COUNT_MISMATCH, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, UNCONSUMED_CALLOUT |  |
| `REAL_06` | `vector_pdf` | `formed sheet-metal U-bracket` | `NEEDS CLARIFICATION` | `FAIL` | 0.0 | 18.442 / 32.811 | CHECK_A_FAIL, HOLE_COUNT_MISMATCH, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, UNCONSUMED_CALLOUT |  |
| `REAL_07` | `vector_pdf` | `welded bracket, weld symbols` | `NEEDS CLARIFICATION` | `FAIL` | 0.0 | 999.0 / 999.0 | CHECK_A_FAIL, HOLE_COUNT_MISMATCH, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, UNCONSUMED_CALLOUT |  |
| `REAL_08` | `vector_pdf` | `pillow block bearing housing (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, FALLBACK_USED, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_09` | `vector_pdf` | `angle bracket (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, FALLBACK_USED, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_10` | `vector_pdf` | `step block (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_11` | `vector_pdf` | `column base (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CHECK_A_WARN, FALLBACK_USED, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_12` | `vector_pdf` | `clevis (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_13` | `vector_pdf` | `stepped shaft (revolved) (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_14` | `vector_pdf` | `manifold block (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_15` | `vector_pdf` | `pipe flange (revolved) (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CHECK_A_WARN, FALLBACK_USED, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_16` | `vector_pdf` | `gear pump housing (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_17` | `vector_pdf` | `motor mount plate with holes (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, FALLBACK_USED, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_18` | `vector_pdf` | `LIGO IR sensor sub-assembly (real production drawing, ASME Y14.5, BOM)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_19` | `raster_pdf` | `crankshaft bearing mount (image-only PDF sheet, inches)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, FALLBACK_USED, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING |  |
| `REAL_20` | `vector_pdf` | `cylinder block (inches)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_21` | `png` | `pillow block — 200dpi raster render of planex2d sheet (derived)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_22` | `jpg` | `flange plate — 200dpi raster render of partwork sheet (derived)` | `NEEDS CLARIFICATION` | `WARN` | 0.0 | 15.043 / 51.614 | CHECK_A_WARN, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_23` | `png` | `bearing mount — 200dpi raster render (derived)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, FALLBACK_USED, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING |  |
