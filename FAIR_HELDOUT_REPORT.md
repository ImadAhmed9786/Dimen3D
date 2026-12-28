# DIMEN3D Fair Held-Out Report — exam + Phase 12/13 regression

## Raw exam (Phase 11 code, first run, unseen)
18 single-part numeric vector PDFs from new sources. **0/18 VERIFIED auto+confirmed, 18 NEEDS CLARIFICATION, 0 FAILED, 0 silent-wrong**, CHECK_A 1 PASS/2 WARN/15 FAIL, 10 sheets zero unclassified yet NEEDS. Blockers: thickness not tagged 10/18, envelope 9, scale fail 8 (93-98% sx/sy = wrong pairing), vector sheet routed to raster isolation 8, unclassified 8, section demanded 4, hole-count 2.

## Phase 12/13 outcome (same 18, now seen regression set)
**8/18 VERIFIED automatic, 10/18 VERIFIED after simulated unit confirmation, 0 FAILED, 0 unclassified on all 18.**
VERIFIED confirmed: FAIR_03, 06, 07, 08, 09, 12, 13, 14, 15, 18.
Remaining 8 NEEDS — all proven undimensioned on-sheet (exhaustive dim inventory), none guessed:
- One precise depth question each: FAIR_02 (counterbored-slot counterbore depth), FAIR_04 (3x counterbore Ø10.3 depth), FAIR_05 (base strip step height), FAIR_10 (5/16-18 tapped-bore depth), FAIR_17 (4x counterbore Ø6.5 depth + #4-40 cross-hole face/depth).
- Multi-blocker undimensioned: FAIR_01 (leg/base/rib thickness, interior construction, tapped + top-hole depths), FAIR_11 (slit width, clamp hole/counterbore dia+depth, chamfers, two-piece construction), FAIR_16 (bottom-wall rectangle construction, threaded-insert install-hole Ø, bend inside radius).
Target 15 VERIFIED + 3 clarifications was not reachable without guessing undimensioned values; plateau reached honestly at 10 + 5 one-question + 3 multi-question. Generalization claim requires a second fresh fair set.

- Drawings: `18` via HTTP upload API
- Automatic: `{'NEEDS CLARIFICATION': 10, 'VERIFIED': 8}`
- Engineer-confirmed (simulated unit/variant/part): `{'NEEDS CLARIFICATION': 8, 'VERIFIED': 10}`

| ID | Format | Part Type | Auto | Confirmed | CHECK_A (conf) | Unclassified | Error |
|---|---|---|---|---|---|---:|---|
| `FAIR_01` | `vector_pdf` | `bracket (large rotational angle bracket, AP90RL/M)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `PASS` | 0 |  |
| `FAIR_02` | `vector_pdf` | `bracket (slim right-angle bracket, AB90CV/M)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `FAIL` | 0 |  |
| `FAIR_03` | `vector_pdf` | `plate (MT-series base plate, MT401/M)` | `NEEDS CLARIFICATION` | `VERIFIED` | `PASS` | 0 |  |
| `FAIR_04` | `vector_pdf` | `plate (mounting base, BA2/M)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `PASS` | 0 |  |
| `FAIR_05` | `vector_pdf` | `plate/bracket (catch plate, Essentra 012A2E)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `PASS` | 0 |  |
| `FAIR_06` | `vector_pdf` | `flanged_bushing` | `VERIFIED` | `VERIFIED` | `PASS` | 0 |  |
| `FAIR_07` | `vector_pdf` | `flanged_bushing` | `VERIFIED` | `VERIFIED` | `PASS` | 0 |  |
| `FAIR_08` | `vector_pdf` | `flanged_key_hub` | `VERIFIED` | `VERIFIED` | `PASS` | 0 |  |
| `FAIR_09` | `vector_pdf` | `flanged_hex_hub` | `VERIFIED` | `VERIFIED` | `PASS` | 0 |  |
| `FAIR_10` | `vector_pdf` | `hex_shaft_insert_hub` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `PASS` | 0 |  |
| `FAIR_11` | `vector_pdf` | `hex_shaft_coupler_hub` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `WARN` | 0 |  |
| `FAIR_12` | `vector_pdf` | `shaft_collar` | `NEEDS CLARIFICATION` | `VERIFIED` | `PASS` | 0 |  |
| `FAIR_13` | `vector_pdf` | `mount/end plate (machined plate, holes + thread callouts)` | `VERIFIED` | `VERIFIED` | `PASS` | 0 |  |
| `FAIR_14` | `vector_pdf` | `gusset/frame connector mount plate (triangular cutout, R100/R111 radii)` | `VERIFIED` | `VERIFIED` | `PASS` | 0 |  |
| `FAIR_15` | `vector_pdf` | `cover plate (flat cover with rectangular window)` | `VERIFIED` | `VERIFIED` | `PASS` | 0 |  |
| `FAIR_16` | `vector_pdf` | `housing/enclosure cover (bent sheet metal, vent slots, sections)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `PASS` | 0 |  |
| `FAIR_17` | `vector_pdf` | `block/cage plate, bearing-seat-like (square plate, central SM1 threaded bore, 4 rod holes)` | `NEEDS CLARIFICATION` | `NEEDS CLARIFICATION` | `PASS` | 0 |  |
| `FAIR_18` | `vector_pdf` | `clevis/fork joint (turned stem + fork, cross hole)` | `VERIFIED` | `VERIFIED` | `PASS` | 0 |  |
