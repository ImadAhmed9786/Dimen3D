# DIMEN3D Honest Multi-Format Blind Benchmark Report

- **Total parts evaluated**: `32` (`27` complete + `5` deliberate incomplete/ambiguous)
- **Elapsed**: `418.8 s`
- **Pipeline**: `reconstruct_blind_from_drawing()` → `analyze_drawing_blind()` (byte-for-byte identical to production upload path)
- **Provenance**: All 32 parts are synthetic_non_template_procedural drawings (sandbox has no outbound network access for external GrabCAD/public STEP downloads). None reuse DIMEN3D's 9 legacy template generators.
- **Denominator policy**: Failures/crashes score IoU=0.0, volume_err=100%, bbox_err=999mm and remain in EVERY denominator. watertight_sanity_count is a sanity check, NOT an accuracy metric.

## Summary by Split

| Split | N | VERIFIED | PARTIALLY VERIFIED | NEEDS CLARIFICATION | FAILED | Silent Wrong VERIFIED | Watertight (sanity) | Mean IoU | Mean Vol Err % | Mean BBox Err (mm) | Mean Cyl Ø Err (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `complete` | 27 | 22 | 2 | 3 | 0 | 0 | 27 | 0.9994 | 0.0149 | 0.0 | 0.0315 |
| `incomplete_ambiguous` | 5 | 0 | 0 | 5 | 0 | 0 | 0 | — | — | — | — |

## Summary by Input Format

| Format | N | VERIFIED | PARTIALLY VERIFIED | NEEDS CLARIFICATION | FAILED | Silent Wrong VERIFIED | CHECK_A (P/W/F) | Watertight (sanity) | Mean IoU (complete only) | Mean Vol Err % | Mean BBox Err (mm) | Mean Cyl Ø Err (mm) | Hole Pos Mean / Max (mm) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `dxf` | 13 | 7 | 1 | 5 | 0 | 0 | 11/2/0 | 10 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |
| `vector_pdf` | 5 | 4 | 1 | 0 | 0 | 0 | 5/0/0 | 5 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |
| `raster_pdf` | 5 | 4 | 0 | 1 | 0 | 0 | 5/0/0 | 5 | 0.9987 | 0.0806 | 0.0 | 0.17 | 0.143 / 0.238 |
| `png` | 5 | 4 | 0 | 1 | 0 | 0 | 4/1/0 | 4 | 0.9988 | 0.0 | 0.0 | 0.0 | 0.1963 / 0.284 |
| `jpg` | 4 | 3 | 0 | 1 | 0 | 0 | 3/1/0 | 3 | 0.9988 | 0.0 | 0.0 | 0.0 | 0.1943 / 0.274 |

## Per-Part Results

| ID | Format | Split | Name | Verdict | CHECK_A | IoU | Vol Err % | BBox Err (mm) | Cyl Ø Err (mm) | Hole Pos Mean/Max (mm) | Error |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| `HB_01` | `dxf` | `complete` | `offset_clamp_plate` | `VERIFIED` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_02` | `dxf` | `complete` | `twin_slot_anchor` | `NEEDS CLARIFICATION` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_03` | `dxf` | `complete` | `six_bolt_adapter` | `NEEDS CLARIFICATION` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_04` | `dxf` | `complete` | `central_pocket_block` | `PARTIALLY VERIFIED` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_05` | `dxf` | `complete` | `narrow_tie_bar` | `VERIFIED` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_06` | `dxf` | `complete` | `dual_bore_plate` | `VERIFIED` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_07` | `dxf` | `complete` | `slotted_rail_base` | `VERIFIED` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_08` | `dxf` | `complete` | `heavy_manifold_pad` | `VERIFIED` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_09` | `dxf` | `complete` | `wide_sensor_strip` | `VERIFIED` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_10` | `dxf` | `complete` | `corner_guide_plate` | `VERIFIED` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_11` | `vector_pdf` | `complete` | `vpdf_shim_plate` | `VERIFIED` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_12` | `vector_pdf` | `complete` | `vpdf_base_pad` | `VERIFIED` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_13` | `vector_pdf` | `complete` | `vpdf_strap_link` | `PARTIALLY VERIFIED` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_14` | `vector_pdf` | `complete` | `vpdf_bearing_pad` | `VERIFIED` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_15` | `vector_pdf` | `complete` | `vpdf_spacer_bar` | `VERIFIED` | `PASS` | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 |  |
| `HB_16` | `raster_pdf` | `complete` | `rpdf_cover_plate` | `VERIFIED` | `PASS` | 0.9996 | 0.0 | 0.0 | 0.0 | 0.057 / 0.071 |  |
| `HB_17` | `raster_pdf` | `complete` | `rpdf_link_plate` | `VERIFIED` | `PASS` | 0.9993 | 0.0 | 0.0 | 0.0 | 0.102 / 0.135 |  |
| `HB_18` | `raster_pdf` | `complete` | `rpdf_motor_pad` | `NEEDS CLARIFICATION` | `PASS` | 0.996 | 0.403 | 0.0 | 0.85 | 0.235 / 0.238 |  |
| `HB_19` | `raster_pdf` | `complete` | `rpdf_center_bore_block` | `VERIFIED` | `PASS` | 0.9989 | 0.0 | 0.0 | 0.0 | 0.209 / 0.209 |  |
| `HB_20` | `raster_pdf` | `complete` | `rpdf_clamp_strip` | `VERIFIED` | `PASS` | 0.9995 | 0.0 | 0.0 | 0.0 | 0.112 / 0.16 |  |
| `HB_21` | `png` | `complete` | `png_bracket_pad` | `VERIFIED` | `PASS` | 0.9986 | 0.0 | 0.0 | 0.0 | 0.202 / 0.224 |  |
| `HB_22` | `png` | `complete` | `png_twin_hole_bar` | `VERIFIED` | `PASS` | 0.9991 | 0.0 | 0.0 | 0.0 | 0.136 / 0.254 |  |
| `HB_23` | `png` | `complete` | `png_square_flange_pad` | `VERIFIED` | `PASS` | 0.9981 | 0.0 | 0.0 | 0.0 | 0.278 / 0.284 |  |
| `HB_24` | `png` | `complete` | `png_anchor_plate` | `VERIFIED` | `PASS` | 0.9992 | 0.0 | 0.0 | 0.0 | 0.169 / 0.169 |  |
| `HB_25` | `jpg` | `complete` | `jpg_scan_plate` | `VERIFIED` | `PASS` | 0.9987 | 0.0 | 0.0 | 0.0 | 0.174 / 0.176 |  |
| `HB_26` | `jpg` | `complete` | `jpg_scan_link` | `VERIFIED` | `PASS` | 0.999 | 0.0 | 0.0 | 0.0 | 0.135 / 0.249 |  |
| `HB_27` | `jpg` | `complete` | `jpg_scan_block` | `VERIFIED` | `PASS` | 0.9988 | 0.0 | 0.0 | 0.0 | 0.274 / 0.274 |  |
| `INC_01` | `dxf` | `incomplete_ambiguous` | `missing_thickness_dxf` | `NEEDS CLARIFICATION` | `WARN` | — | — | — | — | — |  |
| `INC_02` | `dxf` | `incomplete_ambiguous` | `front_only_hole_no_depth` | `NEEDS CLARIFICATION` | `WARN` | — | — | — | — | — |  |
| `INC_03` | `dxf` | `incomplete_ambiguous` | `unmatched_conflicting_diameter` | `NEEDS CLARIFICATION` | `PASS` | — | — | — | — | — |  |
| `INC_04` | `png` | `incomplete_ambiguous` | `unannotated_png_scan` | `NEEDS CLARIFICATION` | `WARN` | — | — | — | — | — |  |
| `INC_05` | `jpg` | `incomplete_ambiguous` | `lowres_noisy_missing_thk_jpg` | `NEEDS CLARIFICATION` | `WARN` | — | — | — | — | — |  |
