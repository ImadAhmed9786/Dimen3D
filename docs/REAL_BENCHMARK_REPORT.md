# DIMEN3D Real-Drawing Benchmark Report

- **Drawings evaluated (via HTTP upload API)**: `23`
- **Elapsed**: `194.7 s`

## Summary by Format

| Format | N | VERIFIED | PARTIALLY VERIFIED | NEEDS CLARIFICATION | FAILED | Silent Wrong VERIFIED | CHECK_A (P/W/F) | Watertight (sanity) | Mean IoU | Mean Vol Err % | Mean BBox Err (mm) | Mean Cyl Ø Err (mm) | Hole Pos Mean / Max (mm) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `jpg` | 1 | 0 | 0 | 1 | 0 | 0 | 0/0/1 | 1 | 0.0848 | 1079.169 | 90.0 | 24.0 | 9.114 / 59.397 |
| `png` | 2 | 0 | 0 | 2 | 0 | 0 | 0/0/2 | 0 | — | — | — | — | — |
| `raster_pdf` | 1 | 0 | 0 | 1 | 0 | 0 | 0/0/1 | 0 | — | — | — | — | — |
| `vector_pdf` | 19 | 5 | 0 | 14 | 0 | 0 | 10/2/7 | 7 | 0.8576 | 2.3894 | 6.8579 | 4.1429 | 148.9466 / 999.0 |

## Root-Cause Blocker Taxonomy

| Root Cause | Parts |
|---|---:|
| `MISSING_OR_AMBIGUOUS_INFO` | 17 |
| `CHECK_A_FAIL` | 11 |
| `UNCONSUMED_CALLOUT` | 10 |
| `MISSING_THICKNESS` | 7 |
| `ORPHAN_FEATURE` | 6 |
| `SECTION_VIEW_MISSING` | 3 |
| `CHECK_A_WARN` | 2 |
| `FALLBACK_USED` | 2 |
| `HOLE_DEPTH_UNCONFIRMED` | 1 |
| `SCALE_CALIBRATION_RESIDUAL` | 1 |

## Per-Part Results

| ID | Format | Part Type | Verdict | CHECK_A | IoU | Hole Pos Mean/Max (mm) | Blockers | Error |
|---|---|---|---|---|---:|---:|---|---|
| `REAL_01` | `vector_pdf` | `flange plate, bolt pattern` | `VERIFIED` | `PASS` | 1.0 | 0.0 / 0.0 | — |  |
| `REAL_02` | `vector_pdf` | `L-bracket, holes two faces` | `VERIFIED` | `PASS` | 0.9999 | 13.343 / 30.0 | — |  |
| `REAL_03` | `vector_pdf` | `stepped shaft with keyway (revolved)` | `NEEDS CLARIFICATION` | `FAIL` | 0.9848 | 21.294 / 22.589 | CHECK_A_FAIL, HOLE_DEPTH_UNCONFIRMED, UNCONSUMED_CALLOUT |  |
| `REAL_04` | `vector_pdf` | `flanged bushing (revolved), concentricity note` | `VERIFIED` | `PASS` | 0.9997 | 0.0 / 0.0 | — |  |
| `REAL_05` | `vector_pdf` | `electronics enclosure, hole depth` | `VERIFIED` | `PASS` | 0.9805 | 0.0 / 0.0 | — |  |
| `REAL_06` | `vector_pdf` | `formed sheet-metal U-bracket` | `VERIFIED` | `PASS` | 0.9994 | 8.989 / 22.472 | — |  |
| `REAL_07` | `vector_pdf` | `welded bracket, weld symbols` | `NEEDS CLARIFICATION` | `FAIL` | 0.0388 | 999.0 / 999.0 | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, UNCONSUMED_CALLOUT |  |
| `REAL_08` | `vector_pdf` | `pillow block bearing housing (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `PASS` | — | — | MISSING_OR_AMBIGUOUS_INFO |  |
| `REAL_09` | `vector_pdf` | `angle bracket (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, UNCONSUMED_CALLOUT |  |
| `REAL_10` | `vector_pdf` | `step block (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `PASS` | — | — | MISSING_OR_AMBIGUOUS_INFO |  |
| `REAL_11` | `vector_pdf` | `column base (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `PASS` | — | — | MISSING_OR_AMBIGUOUS_INFO |  |
| `REAL_12` | `vector_pdf` | `clevis (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `PASS` | — | — | MISSING_OR_AMBIGUOUS_INFO |  |
| `REAL_13` | `vector_pdf` | `stepped shaft (revolved) (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CHECK_A_WARN, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, UNCONSUMED_CALLOUT |  |
| `REAL_14` | `vector_pdf` | `manifold block (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, UNCONSUMED_CALLOUT |  |
| `REAL_15` | `vector_pdf` | `pipe flange (revolved) (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `PASS` | — | — | MISSING_OR_AMBIGUOUS_INFO |  |
| `REAL_16` | `vector_pdf` | `gear pump housing (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, SCALE_CALIBRATION_RESIDUAL, UNCONSUMED_CALLOUT |  |
| `REAL_17` | `vector_pdf` | `motor mount plate with holes (single sheet extracted from 54-page exercise set)` | `NEEDS CLARIFICATION` | `WARN` | — | — | CHECK_A_WARN, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, SECTION_VIEW_MISSING, UNCONSUMED_CALLOUT |  |
| `REAL_18` | `vector_pdf` | `LIGO IR sensor sub-assembly (real production drawing, ASME Y14.5, BOM)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, ORPHAN_FEATURE |  |
| `REAL_19` | `raster_pdf` | `crankshaft bearing mount (image-only PDF sheet, inches)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, FALLBACK_USED, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING |  |
| `REAL_20` | `vector_pdf` | `cylinder block (inches)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, ORPHAN_FEATURE, UNCONSUMED_CALLOUT |  |
| `REAL_21` | `png` | `pillow block — 200dpi raster render of planex2d sheet (derived)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, ORPHAN_FEATURE, UNCONSUMED_CALLOUT |  |
| `REAL_22` | `jpg` | `flange plate — 200dpi raster render of partwork sheet (derived)` | `NEEDS CLARIFICATION` | `FAIL` | 0.0848 | 9.114 / 59.397 | CHECK_A_FAIL, MISSING_OR_AMBIGUOUS_INFO, ORPHAN_FEATURE, UNCONSUMED_CALLOUT |  |
| `REAL_23` | `png` | `bearing mount — 200dpi raster render (derived)` | `NEEDS CLARIFICATION` | `FAIL` | — | — | CHECK_A_FAIL, FALLBACK_USED, MISSING_OR_AMBIGUOUS_INFO, MISSING_THICKNESS, ORPHAN_FEATURE, SECTION_VIEW_MISSING |  |
