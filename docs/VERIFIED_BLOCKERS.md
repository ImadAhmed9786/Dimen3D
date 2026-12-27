# DIMEN3D Phase 2 — Step 1: Root-Cause Audit of Why `VERIFIED = 0 / 27`

Read-only diagnostic run against `HEAD` `410141f` (identical to `origin/main`) using the unified `reconstruct_blind_from_drawing()` → `analyze_drawing_blind()` pipeline across all **27 complete parts** from `backend/data/honest_benchmark_report.json`. **No fix code was written before this report.**

---

## 1. Root-Cause Blocker Taxonomy (N = 27 Complete Parts)

| # | Root Cause | Parts Affected | Exact Mechanism & Code Location |
|---|---|---:|---|
| **RC-1** | **`critic_verdict` always `None` outside Gemini LLM loop** | **27 / 27** (`100%`) | `cad_verifier.py:1019` requires `critic_verdict == "VERIFIED"` to set `accuracy_status = "VERIFIED"`. Both `conversions.py:467` and `validation_engine.py:403` (`reconstruct_and_revalidate_multiview`) always pass `critic_verdict=None`. The **only** caller that ever passes `critic_verdict="VERIFIED"` is `ai_cad_coder.py:555` (Gemini Vision LLM). |
| **RC-2** | **`_norm_role()` misclassifies `"THICKNESS"` as `"wall_thickness"`** | **27 / 27** (`100%`) | `feature_dim_graph.py:34` builds `txt = f"{label} {kind}".lower()` and checks `if "wall" in txt: return "wall_thickness"`. Because `ocr_engine.py` sets `kind="wall_thickness"`, **every** plate thickness label (`"14 mm THICKNESS"`) matches `"wall"` in `kind`, leaving it unconsumed on 25 parts and generating a false `Low-confidence wall_thickness` ambiguity against `pocket_2` (`score=0.600 > 0.25`) on `HB_04` and `HB_08`. |
| **RC-3** | **Raster/PDF missing view pairing & hole-feature seeding** | **17 / 17** non-DXF (`HB_11..HB_27`) | `15/17` (`HB_11..HB_24`, `HB_26`) emit `"Height / thickness (3rd dimension) requires explicit confirmation."` and `"Missing Top and Side orthographic projections..."` even when both views + thickness callout exist. `2/17` (`HB_25`, `HB_27` JPG) take the `multiview_feature_graph` branch (`No hatched sectional view detected...`, **`rec_d=[]` — 0 holes cut!**). `17/17` leave diameter callouts (`"4xDIA8"`, `"2xØ10"`) unconsumed because `seed_feats` has no hole nodes to bind. |
| **RC-4** | **`CHECK_A_FRONT_PROJECTION` silhouette mismatch / missing DXF view bounds** | **26 / 27** (`15 FAIL`, `11 WARN`) | On DXF (`HB_01..HB_10`), `view_bounds_map` is empty (`A=WARN`). On PDF/PNG/JPG (`HB_11..HB_24`, `HB_26`), `Front silhouette IoU` is `0.155–0.376` (`< 0.62` threshold) because view cropping pairs the Top-view outline against the Front X-Z projection (`A=FAIL`). `HB_25` is `WARN`; only `HB_27` is `PASS`. |
| **RC-5** | **Quantity-pattern callouts (`4xØ10`, `6xØ11`) tie on individual holes** | **5 / 10** DXF (`HB_03, 04, 07, 08, 10`) | `build_feature_dim_graph()` does not interpret quantity prefixes (`Nx`) as shared group callouts. When two symmetric holes share equal distance from the text label, it triggers `"Ambiguous diameter ... matches both 'hole_a' and 'hole_b'"` and leaves the callout unconsumed. (The other 5 DXF parts only escaped this tie by label distance luck.) |
| **RC-6** | **Duplicate bare-number `"unknown"` tokens in `vector_pdf`** | **5 / 5** `vector_pdf` (`HB_11..HB_15`) | Every `vector_pdf` yields 3 extra bare-number unconsumed callouts (e.g. `'120'`, `'70'`, `'10'`) with `kind='unknown'` alongside the labeled callout strings (`"120 mm LENGTH"`), adding 15 spurious unconsumed entries. |
| **RC-7** | **`POCKET DEPTH` misclassified as `hole_depth`** | **2 / 2** pocket DXF (`HB_04, HB_08`) | `ocr_engine.py` classifies `"POCKET DEPTH 10 mm"` / `"12 mm"` as `kind="hole_depth"` instead of `"pocket_depth"`, causing `"Unassigned — no candidate feature for role 'hole_depth'"`. |
| **RC-8** | **Disconnected multi-body solid (`CHECK_F_SOLID_INTEGRITY = FAIL`)** | **1 / 27** (`HB_15` `vector_pdf`) | Only `FAILED` part in the entire set: `"Disconnected geometry detected: 5 separate solid bodies (expected 1 connected part)."` (Also reflected in `error_taxonomy` as `EXTRA_GEOMETRY / critical`.) |

- **`orphan_features` count across all 27 parts**: **0**.
- **`CHECK_D_SECTION_CUT` = `PASS`**: **27 / 27**.
- **`CHECK_E_DIMENSIONS` = `PASS` (0 failed / 0 unverified)**: **27 / 27**.
- **`CHECK_F_SOLID_INTEGRITY` = `PASS`**: **26 / 27** (`HB_15` only failure).

---

## 2. Exact Diagnosis of the `critic_verdict` Architecture Bug

Every reference to `critic_verdict` in the repository:

| Location | Value Passed | Purpose |
|---|---|---|
| `backend/app/services/cad_verifier.py:911, 1019` | `Optional[str] = None` | Gate: `elif critic_verdict == "VERIFIED" and section["status"] == "PASS" and not missing_list:` |
| `backend/app/routers/conversions.py:467` | **`None`** (always) | Production non-AI reconstruction path |
| `backend/app/services/validation_engine.py:403` | **`None`** (always) | Offline & DXF reconstruction/revalidation loop (`reconstruct_and_revalidate_multiview`) |
| `backend/app/services/ai_cad_coder.py:509` | `None` | Pre-critic pass inside Gemini Auto-Build |
| `backend/app/services/ai_cad_coder.py:555` | `verdict` (from Gemini) | **ONLY caller that can ever pass `"VERIFIED"`** |

**When the critic runs & what it receives**:
- Runs **only** inside `generate_and_verify_cad_script()` (`ai_cad_coder.py:409`), which requires a live `GEMINI_API_KEY` and is invoked only when the user clicks AI Auto-Build.
- Receives: `IMAGE 1` (original drawing PNG), `IMAGE 2` (6-panel CAD verification PNG), the current `build123d` Python script, and `verification` JSON checks.
- Returns JSON `{verdict, discrepancies, missing_dimensions, assumptions, fix_plan}`.

**Why offline / deterministic DXF runs can never reach `VERIFIED`**:
- `reconstruct_blind_from_drawing()` (and normal customer uploads via `_run_reconstruct()`) run deterministically without an LLM and always pass `critic_verdict=None`.
- Consequently, even a **100% exact vector DXF reconstruction** (`IoU = 1.000`, `0.00 mm` bbox error, `0.00 mm` cylinder error, valid single solid, 0 ambiguities, 0 missing info, 0 failed checks) stops at **`PARTIALLY VERIFIED`**.
- **Required architectural fix (Step 2)**: Add a **deterministic vector/projection verifier** verdict for exact-geometry inputs (when `source_type == "vector_dxf"`, all Checks A–F PASS, 0 `unconsumed_callouts`, 0 `orphan_features`, 0 `ambiguities`, 0 `missing_information`, 0 `fallback_flags`, 0 `failed_features`, and all explicit dimensions matched within `±0.1 mm`) — **without** loosening any threshold or bypassing any check.

---

## 3. Per-Part Blocker Table (All 27 Complete Benchmark Parts)

| ID | Format | Name | Verdict | A | D | E | F | Ref Ø → Rec Ø (mm) | Missing Information | Ambiguities | Unconsumed Callouts | Discrepancies |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `HB_01` | `dxf` | `offset_clamp_plate` | `PARTIALLY VERIFIED` | WARN | PASS | PASS | PASS | `[9.0]` → `[9.0]` | *(none)* | *(none)* | `'FRONT VIEW  14 mm THICKNESS'` (`wall_thickness`) | *(none)* |
| `HB_02` | `dxf` | `twin_slot_anchor` | `PARTIALLY VERIFIED` | WARN | PASS | PASS | PASS | `[10.0]` → `[10.0]` | *(none)* | *(none)* | `'FRONT VIEW  12 mm THICKNESS'` (`wall_thickness`) | *(none)* |
| `HB_03` | `dxf` | `six_bolt_adapter` | `NEEDS CLARIFICATION` | WARN | PASS | PASS | PASS | `[11.0]` → `[11.0]` | Ambiguous Ø11 (`hole_3` vs `hole_6`, score `0.200`) | Ambiguous Ø11 (`hole_3` vs `hole_6`) | `'FRONT VIEW  16 mm THICKNESS'` (`wall_thickness`); `'6xØ11'` (`diameter`) | *(none)* |
| `HB_04` | `dxf` | `central_pocket_block` | `NEEDS CLARIFICATION` | WARN | PASS | PASS | PASS | `[8.0]` → `[8.0]` | Low-conf `wall_thickness` 22 vs `pocket_2` (`0.600`); Ambiguous Ø8 (`hole_2` vs `hole_4`, `0.176`) | Same 2 items | `'POCKET DEPTH 10 mm'` (`hole_depth`); `'FRONT VIEW  22 mm THICKNESS'` (`wall_thickness`); `'4xØ8'` (`diameter`) | *(none)* |
| `HB_05` | `dxf` | `narrow_tie_bar` | `PARTIALLY VERIFIED` | WARN | PASS | PASS | PASS | `[12.0]` → `[12.0]` | *(none)* | *(none)* | `'FRONT VIEW  10 mm THICKNESS'` (`wall_thickness`) | *(none)* |
| `HB_06` | `dxf` | `dual_bore_plate` | `PARTIALLY VERIFIED` | WARN | PASS | PASS | PASS | `[22.0]` → `[22.0]` | *(none)* | *(none)* | `'FRONT VIEW  18 mm THICKNESS'` (`wall_thickness`) | *(none)* |
| `HB_07` | `dxf` | `slotted_rail_base` | `NEEDS CLARIFICATION` | WARN | PASS | PASS | PASS | `[12.0, 8.0]` → `[12.0, 8.0]` | Ambiguous Ø8 (`hole_2` vs `hole_4`, `0.138`) | Ambiguous Ø8 (`hole_2` vs `hole_4`) | `'FRONT VIEW  15 mm THICKNESS'` (`wall_thickness`); `'4xØ8'` (`diameter`) | *(none)* |
| `HB_08` | `dxf` | `heavy_manifold_pad` | `NEEDS CLARIFICATION` | WARN | PASS | PASS | PASS | `[14.0]` → `[14.0]` | Low-conf `wall_thickness` 28 vs `pocket_2` (`0.600`); Ambiguous Ø14 (`hole_2` vs `hole_4`, `0.222`) | Same 2 items | `'POCKET DEPTH 12 mm'` (`hole_depth`); `'FRONT VIEW  28 mm THICKNESS'` (`wall_thickness`); `'4xØ14'` (`diameter`) | *(none)* |
| `HB_09` | `dxf` | `wide_sensor_strip` | `PARTIALLY VERIFIED` | WARN | PASS | PASS | PASS | `[6.0]` → `[6.0]` | *(none)* | *(none)* | `'FRONT VIEW  8 mm THICKNESS'` (`wall_thickness`) | *(none)* |
| `HB_10` | `dxf` | `corner_guide_plate` | `NEEDS CLARIFICATION` | WARN | PASS | PASS | PASS | `[10.0, 9.0]` → `[10.0, 9.0]` | Ambiguous Ø10 (`hole_2` vs `hole_4`, `0.163`) | Ambiguous Ø10 (`hole_2` vs `hole_4`) | `'FRONT VIEW  12 mm THICKNESS'` (`wall_thickness`); `'4xØ10'` (`diameter`) | *(none)* |
| `HB_11` | `vector_pdf` | `vpdf_shim_plate` | `NEEDS CLARIFICATION` | FAIL | PASS | PASS | PASS | `[10.0]` → `[10.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | `'120','70','10'` (`unknown`); `'2xØ10'` (`diameter`); `'10 mmTHICKNESS'` (`wall_thickness`) | *(none)* |
| `HB_12` | `vector_pdf` | `vpdf_base_pad` | `NEEDS CLARIFICATION` | FAIL | PASS | PASS | PASS | `[8.0]` → `[8.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | 3 bare nums (`unknown`); `'4xØ8'` (`diameter`); `THICKNESS` (`wall_thickness`) | *(none)* |
| `HB_13` | `vector_pdf` | `vpdf_strap_link` | `NEEDS CLARIFICATION` | FAIL | PASS | PASS | PASS | `[12.0]` → `[12.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | 3 bare nums (`unknown`); `'2xØ12'` (`diameter`); `THICKNESS` (`wall_thickness`) | *(none)* |
| `HB_14` | `vector_pdf` | `vpdf_bearing_pad` | `NEEDS CLARIFICATION` | FAIL | PASS | PASS | PASS | `[10.0]` → `[10.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | 3 bare nums (`unknown`); `'4xØ10'` (`diameter`); `THICKNESS` (`wall_thickness`) | *(none)* |
| `HB_15` | `vector_pdf` | `vpdf_spacer_bar` | **`FAILED`** | FAIL | PASS | PASS | **FAIL** | `[18.0]` → `[18.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | `'130','56','20'` (`unknown`); `'1xØ18'` (`diameter`); `'20mmTHICKNESS'` (`wall_thickness`) | Disconnected: **5 separate solid bodies** |
| `HB_16` | `raster_pdf` | `rpdf_cover_plate` | `NEEDS CLARIFICATION` | FAIL | PASS | PASS | PASS | `[8.0]` → `[8.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | `'4xDIA8'` (`diameter`); `'12mmTHICKNESS'` (`wall_thickness`) | *(none)* |
| `HB_17` | `raster_pdf` | `rpdf_link_plate` | `NEEDS CLARIFICATION` | FAIL | PASS | PASS | PASS | `[12.0]` → `[12.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | `'2xDIA12'` (`diameter`); `THICKNESS` (`wall_thickness`) | *(none)* |
| `HB_18` | `raster_pdf` | `rpdf_motor_pad` | `NEEDS CLARIFICATION` | FAIL | PASS | PASS | PASS | `[10.0]` → `[10.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | `'4xDIA10'` (`diameter`); `THICKNESS` (`wall_thickness`) | *(none)* |
| `HB_19` | `raster_pdf` | `rpdf_center_bore_block` | `NEEDS CLARIFICATION` | FAIL | PASS | PASS | PASS | `[20.0]` → `[20.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | `'1xDIA20'` (`diameter`); `THICKNESS` (`wall_thickness`) | *(none)* |
| `HB_20` | `raster_pdf` | `rpdf_clamp_strip` | `NEEDS CLARIFICATION` | FAIL | PASS | PASS | PASS | `[9.0]` → `[9.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | `'2xDIA9'` (`diameter`); `THICKNESS` (`wall_thickness`) | *(none)* |
| `HB_21` | `png` | `png_bracket_pad` | `NEEDS CLARIFICATION` | FAIL | PASS | PASS | PASS | `[9.0]` → `[9.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | `'4xDIA9'` (`diameter`); `'14mmTHICKNESS'` (`wall_thickness`) | *(none)* |
| `HB_22` | `png` | `png_twin_hole_bar` | `NEEDS CLARIFICATION` | FAIL | PASS | PASS | PASS | `[12.0]` → `[12.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | `'2xDIA12'` (`diameter`); `THICKNESS` (`wall_thickness`) | *(none)* |
| `HB_23` | `png` | `png_square_flange_pad` | `NEEDS CLARIFICATION` | FAIL | PASS | PASS | PASS | `[10.0]` → `[10.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | `'4xDIA10'` (`diameter`); `THICKNESS` (`wall_thickness`) | *(none)* |
| `HB_24` | `png` | `png_anchor_plate` | `NEEDS CLARIFICATION` | FAIL | PASS | PASS | PASS | `[22.0]` → `[22.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | `'1xDIA22'` (`diameter`); `THICKNESS` (`wall_thickness`) | *(none)* |
| `HB_25` | `jpg` | `jpg_scan_plate` | `NEEDS CLARIFICATION` | WARN | PASS | PASS | PASS | `[10.0]` → **`[]`** | No hatched section view; bolt-circle PCD unconfirmed | *(none)* | `'4xDIA10'` (`diameter`); `'15mm THICKNESS'` (`wall_thickness`) | *(none)* |
| `HB_26` | `jpg` | `jpg_scan_link` | `NEEDS CLARIFICATION` | FAIL | PASS | PASS | PASS | `[14.0]` → `[14.0]` | Missing 3rd dim + missing Top/Side views | *(none)* | `'2xDIA14'` (`diameter`); `THICKNESS` (`wall_thickness`) | *(none)* |
| `HB_27` | `jpg` | `jpg_scan_block` | `NEEDS CLARIFICATION` | PASS | PASS | PASS | PASS | `[20.0]` → **`[]`** | No hatched section view; Front `796 px` vs Top `286 px` (64% diff) | View pairing 64% diff | `'1xDIA20'` (`diameter`); `'22mm THICKNESS'` (`wall_thickness`) | *(none)* |

*Also recorded in `CHECK_A`/taxonomy across non-DXF parts: `PROJECTION_MISMATCH` (`Front silhouette IoU 0.155–0.376`) and 2× `WRONG_ORIENTATION` (`Top projection best aligns after 90° rotation`).*

---

## 4. Exact Root-Cause Fix Plan for Phase 2 (Zero Gate Weakening)

1. **Step 2 (DXF `VERIFIED` rate target ≥8/10)**:
   - Fix **RC-2**: classify `"THICKNESS"` on raw `label` cleanly (stop `"wall"` inside `kind="wall_thickness"` from overriding plate `thickness`).
   - Fix **RC-7**: check `"pocket"` / `"recess"` before `"depth"` in `ocr_engine.py` / `_norm_role()` so `"POCKET DEPTH"` binds cleanly to `pocket_depth`.
   - Fix **RC-5**: parse `Nx` quantity prefixes (e.g., `4xØ10`, `6xØ11`) in `build_feature_dim_graph()` so a shared callout binds to the matching equal-diameter hole group instead of falsely tying two holes (only when the group count matches `N` and diameters match within `MATCH_SCORE_THRESHOLD`!).
   - Fix **RC-1**: add deterministic verification path in `cad_verifier.py` for exact-geometry DXF inputs when ALL Checks A–F pass, 0 `unconsumed_callouts`, 0 `orphan_features`, 0 `ambiguities`, 0 `missing_information`, 0 `failed_features`, 0 `fallback_flags`, and explicit dims verified within `±0.1 mm`.
   - Populate `view_bounds_map` cleanly for DXF projections (RC-4 DXF `WARN` → `PASS`).
2. **Step 3 (Raster/PDF hole extraction target ≤0.5 mm Ø err, ≥80% exact hole count)**:
   - Fix **RC-6**: deduplicate bare numeric vector PDF tokens when already captured by a labeled callout string.
   - Fix **RC-3 / RC-4 / RC-8**: improve multi-view rectangle/circle view pairing (fix Top/Front swap and `HB_25`/`HB_27` JPG misrouting + `HB_15` disconnected 5-body solid), seed detected raster holes into `seed_feats`, and cross-check callout count & Ø against detected circles (`±0.1 mm` → `NEEDS CLARIFICATION` on mismatch).
3. **Step 4 (Engineer Gate UX)**: enrich `MissingDimensionPanel` with candidate values, view/callout evidence, one-click confirm/correct, `engineer_confirmed` traceability flag, and measure median clicks in a test.
4. **Step 5 (`benchmark/real/` harness)**: create `benchmark/real/` manifest + upload-endpoint runner (and report exact network restriction plainly since sandbox has no outbound access for downloading external drawings).
