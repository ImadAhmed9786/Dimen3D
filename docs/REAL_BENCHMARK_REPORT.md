# DIMEN3D Real-Drawing Benchmark Report

- **Drawings evaluated (via HTTP upload API)**: `23`
- **Elapsed**: `144.7 s`

## Summary by Format

| Format | N | VERIFIED | PARTIALLY VERIFIED | NEEDS CLARIFICATION | FAILED | Silent Wrong VERIFIED | CHECK_A (P/W/F) | Watertight (sanity) | Mean IoU | Mean Vol Err % | Mean BBox Err (mm) | Mean Cyl Ø Err (mm) | Hole Pos Mean / Max (mm) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `jpg` | 1 | 0 | 0 | 1 | 0 | 0 | 0/1/0 | 1 | 0.6276 | 10.539 | 24.0 | 24.0 | 15.043 / 51.614 |
| `png` | 2 | 0 | 0 | 2 | 0 | 0 | 0/0/2 | 0 | — | — | — | — | — |
| `raster_pdf` | 1 | 0 | 0 | 1 | 0 | 0 | 0/0/1 | 0 | — | — | — | — | — |
| `vector_pdf` | 19 | 0 | 3 | 16 | 0 | 0 | 3/6/10 | 7 | 0.6486 | 17.0926 | 11.9303 | 8.0714 | 570.8571 / 999.0 |

## Root-Cause Blocker Taxonomy

| Root Cause | Parts |
|---|---:|
| `MISSING_OR_AMBIGUOUS_INFO` | 20 |
| `UNCONSUMED_CALLOUT` | 18 |
| `CHECK_A_FAIL` | 13 |
| `CHECK_A_WARN` | 7 |
| `ORPHAN_FEATURE` | 7 |
| `MISSING_THICKNESS` | 5 |
| `SECTION_VIEW_MISSING` | 5 |
| `CALLOUT_DISAGREEMENT` | 3 |
| `FALLBACK_USED` | 2 |
| `HOLE_COUNT_MISMATCH` | 1 |
| `SCALE_CALIBRATION_RESIDUAL` | 1 |

## Per-Part Results

| ID | Format | Part Type | Verdict | CHECK_A | IoU | Hole Pos Mean/Max (mm) | Blockers | Error |
|---|---|---|---|---|---:|---:|---|---|
| `REAL_01` | `vector_pdf` | `flange plate, bolt pattern` | `PARTIALLY VERIFIED` | `PASS` | 1.0 | 0.0 / 0.001 | — |  |
| `REAL_02` | `vector_pdf` | `L-bracket, holes two faces` | `NEEDS CLARIFICATION` | `WARN` | 0.8249 | 999.0 / 999.0 | CHECK_A_WARN, MISSING_OR_AMBIGUOUS_INFO, UNCONSUMED_CALLOUT |  |
| `REAL_03` | `vector_pdf` | `stepped shaft with keyway (revolved)` | `NEEDS CLARIFICATION` | `WARN` | 0.2656 | 999.0 / 999.0 | CHECK_A_WARN, MISSING_OR_AMBIGUOUS_INFO, UNCONSUMED_CALLOUT |  |
| `REAL_04` | `vector_pdf` | `flanged bushing (revolved), concentricity note` | `PARTIALLY VERIFIED` | `PASS` | 1.0 | 0.0 / 0.0 | — |  |
| `REAL_05` | `vector_pdf` | `electronics enclosure, hole depth` | `PARTIALLY VERIFIED` | `PASS` | 0.9805 | 0.0 / 0.0 | UNCONSUMED_CALLOUT |  |
| `REAL_06` | `vector_pdf` | `formed sheet-metal U-bracket` | `NEEDS CLARIFICATION` | `FAIL` | 0.4306 | 999.0 / 999.0 | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, UNCONSUMED_CALLOUT |  |
| `REAL_07` | `vector_pdf` | `welded bracket, weld symbols` | `NEEDS CLARIFICATION` | `FAIL` | 0.0388 | 999.0 / 999.0 | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, UNCONSUMED_CALLOUT |  |
| `REAL_08` | `vector_pdf` | `pillow block bearing housing (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, UNCONSUMED_CALLOUT |  |
| `REAL_09` | `vector_pdf` | `angle bracket (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, UNCONSUMED_CALLOUT |  |
| `REAL_10` | `vector_pdf` | `step block (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CALLOUT_DISAGREEMENT, CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, UNCONSUMED_CALLOUT |  |
| `REAL_11` | `vector_pdf` | `column base (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CHECK_A_WARN, MISSING_OR_AMBIGUOUS_INFO, UNCONSUMED_CALLOUT |  |
| `REAL_12` | `vector_pdf` | `clevis (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, UNCONSUMED_CALLOUT |  |
| `REAL_13` | `vector_pdf` | `stepped shaft (revolved) (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, UNCONSUMED_CALLOUT |  |
| `REAL_14` | `vector_pdf` | `manifold block (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, UNCONSUMED_CALLOUT |  |
| `REAL_15` | `vector_pdf` | `pipe flange (revolved) (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CHECK_A_WARN, MISSING_OR_AMBIGUOUS_INFO, ORPHAN_FEATURE, UNCONSUMED_CALLOUT |  |
| `REAL_16` | `vector_pdf` | `gear pump housing (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CALLOUT_DISAGREEMENT, CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, UNCONSUMED_CALLOUT |  |
| `REAL_17` | `vector_pdf` | `motor mount plate with holes (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CALLOUT_DISAGREEMENT, CHECK_A_WARN, MISSING_OR_AMBIGUOUS_INFO, UNCONSUMED_CALLOUT |  |
| `REAL_18` | `vector_pdf` | `LIGO IR sensor sub-assembly (real production drawing, ASME Y14.5, BOM)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, ORPHAN_FEATURE |  |
| `REAL_19` | `raster_pdf` | `crankshaft bearing mount (image-only PDF sheet, inches)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, FALLBACK_USED, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING |  |
| `REAL_20` | `vector_pdf` | `cylinder block (inches)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CHECK_A_WARN, HOLE_COUNT_MISMATCH, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SCALE_CALIBRATION_RESIDUAL, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_21` | `png` | `pillow block — 200dpi raster render of planex2d sheet (derived)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_22` | `jpg` | `flange plate — 200dpi raster render of partwork sheet (derived)` | `NEEDS CLARIFICATION` | `WARN` | 0.6276 | 15.043 / 51.614 | CHECK_A_WARN, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_23` | `png` | `bearing mount — 200dpi raster render (derived)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, FALLBACK_USED, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING |  |
