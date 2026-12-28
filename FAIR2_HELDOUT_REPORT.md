# DIMEN3D Fair2 Held-Out Raw Exam Report

## Verdict
20 single-part numeric vector PDFs from never-used sources (Edmund Optics 6, Pololu 3, AutomationDirect 4, Oriental Motor 4, Keyence 3; Newport stage sheet excluded pre-run as assembly interface; Oriental/Keyence are single-part catalog sections cropped/redacted, noted in manifest). Raw first run on Phase 12/13 code (remote ca717f6), zero code changes/tuning, HTTP upload API.
**Automatic: 0/20 VERIFIED, 20 NEEDS CLARIFICATION, 0 FAILED. After simulated unit confirmation: 1/20 VERIFIED (FAIR2_08 Pololu hub), 19 NEEDS, 0 FAILED, 0 PARTIALLY.**
CHECK_A (confirmed): 2 PASS / 4 WARN / 14 FAIL. Unclassified: 44 total across 16/20 sheets (max 8).
0 silent-wrong: the sole VERIFIED passed all gates incl CHECK_A PASS; no false VERIFIED evidence (no reference STEP, so IoU unavailable — verdicts only).
Comparison: fair1 raw 0/18 auto+confirmed; fair2 raw 0/20 auto, 1/20 confirmed — barely better. Fair1 final 10/18 was substantially source/layout adaptation, NOT general core. **Core does not yet generalize; not pilot-ready. Phase 14 needed.**
Blocker taxonomy (sheets affected, overlapping, from confirmed missing-info): unclassified annotation blocking 16/20; profile could not be closed / not determined 11/20; thickness/step not determined 11/20; companion elevation not thin plate 7/20; scale calibration fail 4/20; thread/tapped depth not modeled/dimensioned 2/20; no elevation/section segmented 4/20; envelope/length not tagged 2/20.
Top fix classes: (1) generic profile/view segmentation for turned/optics adapters + catalog-crop sheets (profile closure, elevation pairing — dominant); (2) annotation classification completeness (titles/dates/thread specs like 1"-32, X2/X4, t=2.0 still blocking); (3) thickness/envelope tagging + scale calibration on dual-unit catalog dims, and thread-depth modeling/clarification consolidation.
Caveats: several sheets genuinely under-dimension radii/thread depths (noted in manifest) so 20/20 VERIFIED was never reachable; but CHECK_A FAIL on 14/20 shows geometry building, not just missing dims, is the gap. Drawings untracked, pack in workspace fair2-heldout-drawings.zip.


- Drawings: `20` via HTTP upload API
- Automatic: `{'NEEDS CLARIFICATION': 20}`
- Engineer-confirmed (simulated unit/variant/part): `{'NEEDS CLARIFICATION': 19, 'VERIFIED': 1}`

| ID | Format | Part Type | Auto | Confirmed | CHECK_A (conf) | Unclassified | Error |
|---|---|---|---|---|---|---:|---|
| `FAIR2_01` | `vector PDF` | `hub/adapter (25.4mm dia adapter for square tip/tilt optic mount, DWG 85713)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 1 |  |
| `FAIR2_02` | `vector PDF` | `bracket/adapter (1in offset, 1in OD mount, 45deg mounting adapter, DWG 59001)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 1 |  |
| `FAIR2_03` | `vector PDF` | `flange (M27 male to C-mount female flange, DWG 14668)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 3 |  |
| `FAIR2_04` | `vector PDF` | `flange/mount (25.4mm side flange direct mount, DWG 36414)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 2 |  |
| `FAIR2_05` | `vector PDF` | `collar/adapter (E-series S-mount adapter, DWG 18282)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 3 |  |
| `FAIR2_06` | `vector PDF` | `ring/adapter (M30.5x0.5 to T-mount step-up adapter, DWG 12482)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 2 |  |
| `FAIR2_07` | `vector PDF` | `bracket (Pololu 2258 steel L-bracket for NEMA 23 stepper)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 2 |  |
| `FAIR2_08` | `vector PDF` | `hub (Pololu 1993 universal aluminum mounting hub, 0.25in shaft, 4-40 holes)` | `NEEDS CLARIFICATION` | `VERIFIED` | `PASS` | 0 |  |
| `FAIR2_09` | `vector PDF` | `bracket (Pololu 2676 stamped aluminum 25D gearmotor bracket)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 4 |  |
| `FAIR2_10` | `vector PDF` | `bracket (AutomationDirect 166381 inside corner bracket, 40x40mm)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 1 |  |
| `FAIR2_11` | `vector PDF` | `flanged housing/bushing (AutomationDirect SFP12 PBC Simplicity plain bearing, square flange)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 1 |  |
| `FAIR2_12` | `vector PDF` | `flange plate (AutomationDirect W0950120002 Metal Work flange mount plate)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `PASS` | 1 |  |
| `FAIR2_13` | `vector PDF` | `flange plate (AutomationDirect HDM-1207 Peninsular flange mount plate, 3.25in bore)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 2 |  |
| `FAIR2_14` | `vector PDF` | `bracket/housing (Oriental Motor SOL0U04 motor mounting bracket, 42mm frame)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 8 |  |
| `FAIR2_15` | `vector PDF` | `bracket/housing (Oriental Motor SOL6M8 motor mounting bracket, 104mm frame)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 5 |  |
| `FAIR2_16` | `vector PDF` | `plate (Oriental Motor SOT6 torque arm)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `FAIR2_17` | `vector PDF` | `hub/coupling (Oriental Motor MCL20 flexible coupling)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `FAIR2_18` | `vector PDF` | `bracket (Keyence OP-87408 standard mounting bracket, SUS316L t=2.0)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 5 |  |
| `FAIR2_19` | `vector PDF` | `bracket (Keyence OP-87410 robust mounting bracket, SUS316L t=3.0)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `FAIR2_20` | `vector PDF` | `plate (Keyence OP-84219 / R-2L reflector plate)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 3 |  |