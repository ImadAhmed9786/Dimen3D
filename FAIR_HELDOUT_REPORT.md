# DIMEN3D Fair Held-Out Exam Report (Phase 11 code, raw first run)

- Drawings: `18` via HTTP upload API
- Automatic: `{'NEEDS CLARIFICATION': 18}`
- Engineer-confirmed (simulated unit/variant/part): `{'NEEDS CLARIFICATION': 18}`

| ID | Format | Part Type | Auto | Confirmed | CHECK_A (conf) | Unclassified | Error |
|---|---|---|---|---|---|---:|---|
| `FAIR_01` | `vector_pdf` | `bracket (large rotational angle bracket, AP90RL/M)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `FAIR_02` | `vector_pdf` | `bracket (slim right-angle bracket, AB90CV/M)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `FAIR_03` | `vector_pdf` | `plate (MT-series base plate, MT401/M)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `FAIR_04` | `vector_pdf` | `plate (mounting base, BA2/M)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `FAIR_05` | `vector_pdf` | `plate/bracket (catch plate, Essentra 012A2E)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 17 |  |
| `FAIR_06` | `vector_pdf` | `flanged_bushing` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `FAIR_07` | `vector_pdf` | `flanged_bushing` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `FAIR_08` | `vector_pdf` | `flanged_key_hub` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 19 |  |
| `FAIR_09` | `vector_pdf` | `flanged_hex_hub` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 31 |  |
| `FAIR_10` | `vector_pdf` | `hex_shaft_insert_hub` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `PASS` | 12 |  |
| `FAIR_11` | `vector_pdf` | `hex_shaft_coupler_hub` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 17 |  |
| `FAIR_12` | `vector_pdf` | `shaft_collar` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 13 |  |
| `FAIR_13` | `vector_pdf` | `mount/end plate (machined plate, holes + thread callouts)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `FAIR_14` | `vector_pdf` | `gusset/frame connector mount plate (triangular cutout, R100/R111 radii)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `FAIR_15` | `vector_pdf` | `cover plate (flat cover with rectangular window)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `FAIR_16` | `vector_pdf` | `housing/enclosure cover (bent sheet metal, vent slots, sections)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 35 |  |
| `FAIR_17` | `vector_pdf` | `block/cage plate, bearing-seat-like (square plate, central SM1 threaded bore, 4 rod holes)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `FAIR_18` | `vector_pdf` | `clevis/fork joint (turned stem + fork, cross hole)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 27 |  |

## Exam protocol

- 18 single-part numeric vector PDFs, sources never used before (Thorlabs, Essentra, AndyMark, WCP, REV Robotics, LulzBot). No reference STEP, so no IoU.
- Raw first run on unmodified Phase 11 code (remote main b3246bb), HTTP upload API, zero tuning. Simulated engineer confirmation (unit/variant/part when prompted) reported separately; only FAIR_12 prompted (units).
- CHECK_A: PASS 1 (FAIR_10), WARN 2 (FAIR_15/18), FAIL 15. Unclassified total 171 across 8 sheets; 10 sheets zero unclassified yet still NEEDS.

## Blocker taxonomy (sheets affected, overlapping)

- thickness/height not tagged: 10/18
- envelope/length not tagged: 9/18
- scale calibration fail: 8/18
- vector sheet routed to raster multi-part isolation: 8/18
- unclassified annotations blocking: 8/18
- section view demanded: 4/18
- hole count mismatch: 2/18
- complex multi-view confirmation: 2/18

## Verdict

Core does NOT yet generalize: 0/18 VERIFIED vs seen Tier A 5/8 auto. Safety held (0 FAILED, 0 silent-wrong, all clean NEEDS CLARIFICATION).
Dominant failure is not classification (10 sheets zero unclassified) but envelope/thickness tagging + view/scale routing: vector sheets with isometric renders are falling into raster multi-part isolation, and scale calibration residuals are 93-98% (sx/sy mismatch = wrong view/envelope pairing).
Closest: FAIR_10 CHECK_A PASS blocked only by 12 unclassified dual-unit dims; FAIR_15/18 CHECK_A WARN.

## Phase 12 ranked fixes

1. Vector-vs-raster routing: sheets with extractable vector views must never enter raster multi-part isolation because an isometric render image is present.
2. Envelope/thickness tagging from dimension-line spans (primary length + thickness explicitly bound) on Thorlabs/LulzBot/AndyMark styles.
3. View pairing/scale: sx/sy consistency check to reject wrong envelope pairing early; per-view calibration on these styles.
4. Dual-unit dim classification (inch[mm] pairs are one dim, not unclassified) — unlocks FAIR_10-class sheets.
5. Hole-count reconciliation (iso-view holes counted in top view).
Not pilot-ready until fair-set VERIFIED rate is meaningfully above zero; re-run this exact set raw after Phase 12 (it is now a seen regression set, so a second fresh fair set will be needed for the next generalization claim).
