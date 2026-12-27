# DIMEN3D Honest Multi-Format Blind Benchmark Report

- **Total parts evaluated**: `32` (`27` complete + `5` deliberate incomplete/ambiguous)
- **Elapsed**: `181.0 s`
- **Pipeline**: `reconstruct_blind_from_drawing()` → `analyze_drawing_blind()` (byte-for-byte identical to production upload path)
- **Provenance**: All 32 parts are synthetic_non_template_procedural drawings (sandbox has no outbound network access for external GrabCAD/public STEP downloads). None reuse DIMEN3D's 9 legacy template generators.
- **Denominator policy**: Failures/crashes score IoU=0.0, volume_err=100%, bbox_err=999mm and remain in EVERY denominator. watertight_sanity_count is a sanity check, NOT an accuracy metric.

## Summary by Split

| Split | N | VERIFIED | PARTIALLY VERIFIED | NEEDS CLARIFICATION | FAILED | Silent Wrong VERIFIED | Watertight (sanity) | Mean IoU | Mean Vol Err % | Mean BBox Err (mm) | Mean Cyl Ø Err (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `complete` | 27 | 0 | 5 | 21 | 1 | 0 | 26 | 0.9505 | 2.1579 | 0.0 | 1.1111 |
| `incomplete_ambiguous` | 5 | 0 | 0 | 5 | 0 | 0 | 0 | — | — | — | — |

## Summary by Input Format

| Format | N | VERIFIED | PARTIALLY VERIFIED | NEEDS CLARIFICATION | FAILED | Silent Wrong VERIFIED | Watertight (sanity) | Mean IoU (complete only) | Mean Vol Err % | Mean BBox Err (mm) | Mean Cyl Ø Err (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dxf` | 13 | 0 | 5 | 8 | 0 | 0 | 10 | 1.0 | 0.0 | 0.0 | 0.0 |
| `vector_pdf` | 5 | 0 | 0 | 4 | 1 | 0 | 4 | 0.9178 | 3.2174 | 0.0 | 0.0 |
| `raster_pdf` | 5 | 0 | 0 | 5 | 0 | 0 | 5 | 0.9169 | 3.4094 | 0.0 | 0.0 |
| `png` | 5 | 0 | 0 | 5 | 0 | 0 | 4 | 0.9166 | 3.696 | 0.0 | 0.0 |
| `jpg` | 4 | 0 | 0 | 4 | 0 | 0 | 3 | 0.9414 | 3.4483 | 0.0 | 10.0 |

## Per-Part Results

| ID | Format | Split | Name | Verdict | IoU | Vol Err % | BBox Err (mm) | Cyl Ø Err (mm) | Error |
|---|---|---|---|---|---:|---:|---:|---:|---|
| `HB_01` | `dxf` | `complete` | `offset_clamp_plate` | `PARTIALLY VERIFIED` | 1.0 | 0.0 | 0.0 | 0.0 |  |
| `HB_02` | `dxf` | `complete` | `twin_slot_anchor` | `PARTIALLY VERIFIED` | 1.0 | 0.0 | 0.0 | 0.0 |  |
| `HB_03` | `dxf` | `complete` | `six_bolt_adapter` | `NEEDS CLARIFICATION` | 1.0 | 0.0 | 0.0 | 0.0 |  |
| `HB_04` | `dxf` | `complete` | `central_pocket_block` | `NEEDS CLARIFICATION` | 1.0 | 0.0 | 0.0 | 0.0 |  |
| `HB_05` | `dxf` | `complete` | `narrow_tie_bar` | `PARTIALLY VERIFIED` | 1.0 | 0.0 | 0.0 | 0.0 |  |
| `HB_06` | `dxf` | `complete` | `dual_bore_plate` | `PARTIALLY VERIFIED` | 1.0 | 0.0 | 0.0 | 0.0 |  |
| `HB_07` | `dxf` | `complete` | `slotted_rail_base` | `NEEDS CLARIFICATION` | 1.0 | 0.0 | 0.0 | 0.0 |  |
| `HB_08` | `dxf` | `complete` | `heavy_manifold_pad` | `NEEDS CLARIFICATION` | 1.0 | 0.0 | 0.0 | 0.0 |  |
| `HB_09` | `dxf` | `complete` | `wide_sensor_strip` | `PARTIALLY VERIFIED` | 1.0 | 0.0 | 0.0 | 0.0 |  |
| `HB_10` | `dxf` | `complete` | `corner_guide_plate` | `NEEDS CLARIFICATION` | 1.0 | 0.0 | 0.0 | 0.0 |  |
| `HB_11` | `vector_pdf` | `complete` | `vpdf_shim_plate` | `NEEDS CLARIFICATION` | 0.9439 | 1.906 | 0.0 | 0.0 |  |
| `HB_12` | `vector_pdf` | `complete` | `vpdf_base_pad` | `NEEDS CLARIFICATION` | 0.9658 | 0.0 | 0.0 | 0.0 |  |
| `HB_13` | `vector_pdf` | `complete` | `vpdf_strap_link` | `NEEDS CLARIFICATION` | 0.9036 | 3.32 | 0.0 | 0.0 |  |
| `HB_14` | `vector_pdf` | `complete` | `vpdf_bearing_pad` | `NEEDS CLARIFICATION` | 0.9504 | 0.0 | 0.0 | 0.0 |  |
| `HB_15` | `vector_pdf` | `complete` | `vpdf_spacer_bar` | `FAILED` | 0.8253 | 10.861 | 0.0 | 0.0 |  |
| `HB_16` | `raster_pdf` | `complete` | `rpdf_cover_plate` | `NEEDS CLARIFICATION` | 0.958 | 0.0 | 0.0 | 0.0 |  |
| `HB_17` | `raster_pdf` | `complete` | `rpdf_link_plate` | `NEEDS CLARIFICATION` | 0.9095 | 3.11 | 0.0 | 0.0 |  |
| `HB_18` | `raster_pdf` | `complete` | `rpdf_motor_pad` | `NEEDS CLARIFICATION` | 0.9626 | 0.0 | 0.0 | 0.0 |  |
| `HB_19` | `raster_pdf` | `complete` | `rpdf_center_bore_block` | `NEEDS CLARIFICATION` | 0.8037 | 12.263 | 0.0 | 0.0 |  |
| `HB_20` | `raster_pdf` | `complete` | `rpdf_clamp_strip` | `NEEDS CLARIFICATION` | 0.9506 | 1.674 | 0.0 | 0.0 |  |
| `HB_21` | `png` | `complete` | `png_bracket_pad` | `NEEDS CLARIFICATION` | 0.9512 | 0.0 | 0.0 | 0.0 |  |
| `HB_22` | `png` | `complete` | `png_twin_hole_bar` | `NEEDS CLARIFICATION` | 0.907 | 3.199 | 0.0 | 0.0 |  |
| `HB_23` | `png` | `complete` | `png_square_flange_pad` | `NEEDS CLARIFICATION` | 0.9943 | 0.0 | 0.0 | 0.0 |  |
| `HB_24` | `png` | `complete` | `png_anchor_plate` | `NEEDS CLARIFICATION` | 0.8141 | 11.585 | 0.0 | 0.0 |  |
| `HB_25` | `jpg` | `complete` | `jpg_scan_plate` | `NEEDS CLARIFICATION` | 0.9718 | 2.899 | 0.0 | 10.0 |  |
| `HB_26` | `jpg` | `complete` | `jpg_scan_link` | `NEEDS CLARIFICATION` | 0.8861 | 3.945 | 0.0 | 0.0 |  |
| `HB_27` | `jpg` | `complete` | `jpg_scan_block` | `NEEDS CLARIFICATION` | 0.9662 | 3.501 | 0.0 | 20.0 |  |
| `INC_01` | `dxf` | `incomplete_ambiguous` | `missing_thickness_dxf` | `NEEDS CLARIFICATION` | — | — | — | — |  |
| `INC_02` | `dxf` | `incomplete_ambiguous` | `front_only_hole_no_depth` | `NEEDS CLARIFICATION` | — | — | — | — |  |
| `INC_03` | `dxf` | `incomplete_ambiguous` | `unmatched_conflicting_diameter` | `NEEDS CLARIFICATION` | — | — | — | — |  |
| `INC_04` | `png` | `incomplete_ambiguous` | `unannotated_png_scan` | `NEEDS CLARIFICATION` | — | — | — | — |  |
| `INC_05` | `jpg` | `incomplete_ambiguous` | `lowres_noisy_missing_thk_jpg` | `NEEDS CLARIFICATION` | — | — | — | — |  |
