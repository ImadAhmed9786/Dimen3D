"""Phase 13 worker Z: clarification consolidation.

When undimensioned feature depth is the sole blocker class, missing_info
must ask ONE precise question naming the feature and its missing depth
(bound-callout echoes of the same feature fold in; a units confirmation
stays separate). Any distinct blocker class leaves the list untouched.
Strings below are the verbatim FAIR_02/04/10/17 blockers.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.multiview_engine import consolidate_depth_clarifications as cons

FAIR02 = ["Counterbored slot modeled 6.742×32.156 mm through with counterbore "
          "width 13.519 mm from nested geometry — counterbore depth not "
          "determined by callout or companion elevation; confirm depth "
          "before VERIFIED."]
FAIR04 = ["3 identical counterbore(s) Ø10.3 mm around hole Ø6.7 mm — "
          "counterbore depth not determined by callout or companion "
          "elevation; confirm depth before VERIFIED."]
FAIR10 = [
    "Thread 5/16-18 depiction circle(s) Ø6.523, Ø7.033 mm in the end view "
    "assigned as tap/minor depiction — tapped bore depth/axial extent not "
    "dimensioned in the elevation; confirm thread depth before VERIFIED.",
    "Bound dimension '5/16-18 UNC' (thread_callout, 7.9375 mm) is not "
    "modeled within ±0.1 mm — confirm/model this feature before VERIFIED.",
    "Bound dimension '7.94' (dual_unit_dimension, 7.94 mm) is not modeled "
    "within ±0.1 mm — confirm/model this feature before VERIFIED.",
]
FAIR17 = [
    "Units assumed mm — confirm? (mm evidence 7.8 vs in 2; engineer "
    "confirmation required for VERIFIED.)",
    "4 identical counterbore(s) Ø6.5 mm around hole Ø6 mm — counterbore "
    "depth not determined by callout or companion elevation; confirm depth "
    "before VERIFIED.",
    "side view companion circle(s) Ø2.842, Ø3.352 mm at (4.43035, 10.0453) "
    "mm not assigned — thread #4-40 depiction (major Ø2.8448 mm); cross-hole "
    "face/depth not determined by the generic plate builder.",
    "side view companion circle(s) Ø2.842, Ø3.354 mm at (4.43035, 32.7024) "
    "mm not assigned — thread #4-40 depiction (major Ø2.8448 mm); cross-hole "
    "face/depth not determined by the generic plate builder.",
    "Bound dimension '#4-40 LOCKING SET SCREW' (thread_callout, thread "
    "callout) is not modeled within ±0.1 mm — confirm/model this feature "
    "before VERIFIED.",
    "Bound dimension '0.050in' (explicit_unit_dimension, 1.27 mm) is not "
    "modeled within ±0.1 mm — confirm/model this feature before VERIFIED.",
    "Bound dimension '[1.3mm] HEX' (hex_callout, 1.3 mm) is not modeled "
    "within ±0.1 mm — confirm/model this feature before VERIFIED.",
    "Bound dimension 'THREADED 30mm' (thread_callout, 30 mm) is not modeled "
    "within ±0.1 mm — confirm/model this feature before VERIFIED.",
]


def test_fair02_single_slot_depth_question():
    out = cons(FAIR02)
    assert len(out) == 1
    assert out[0].startswith("One clarification needed — what is the depth")
    assert "Counterbored slot" in out[0]
    assert "counterbore width 13.519 mm" in out[0]
    assert "counterbore depth not determined" in out[0]
    assert out[0].count("?") == 1


def test_fair04_single_counterbore_depth_question():
    out = cons(FAIR04)
    assert len(out) == 1
    assert "3 identical counterbore" in out[0]
    assert "Ø10.3 mm" in out[0] and "Ø6.7 mm" in out[0]
    assert "counterbore depth not determined" in out[0]
    assert out[0].count("?") == 1


def test_fair10_thread_depth_echoes_fold_into_one_question():
    out = cons(FAIR10)
    assert len(out) == 1
    q = out[0]
    assert "5/16-18" in q and "tapped-bore depth" in q
    assert "Ø6.523" in q and "Ø7.033" in q
    # Echoes are named, not silently dropped.
    assert "'5/16-18 UNC'" in q and "'7.94'" in q
    assert q.count("?") == 1


def test_fair17_units_separate_one_depth_question():
    out = cons(FAIR17)
    assert len(out) == 2
    assert out[0].startswith("Units assumed")
    q = out[1]
    assert "4 identical counterbore" in q and "Ø6.5 mm" in q
    assert "2× #4-40 cross-hole(s)" in q
    assert "(4.43035, 10.0453) mm" in q and "(4.43035, 32.7024) mm" in q
    for echo in ("#4-40 LOCKING SET SCREW", "0.050in", "[1.3mm] HEX",
                 "THREADED 30mm"):
        assert echo in q
    assert q.count("?") == 1
    # Engineer thickness/units confirmation filters must not swallow it.
    assert "thickness" not in q.lower() and "units assumed" not in q.lower()


def test_distinct_blocker_class_not_consolidated():
    # FAIR_05-style: profile/holes blockers are not a depth-only sheet.
    items = [
        "Generic plate: top view outer profile could not be closed from "
        "segmented geometry — profile not determined.",
        FAIR04[0],
    ]
    assert cons(items) == items


def test_unrelated_bound_echo_not_folded_into_counterbore():
    items = FAIR04 + [
        "Bound dimension 'R5' (radius_callout, 5 mm) is not modeled within "
        "±0.1 mm — confirm/model this feature before VERIFIED."]
    assert cons(items) == items


def test_no_depth_blocker_unchanged():
    items = ["Units assumed mm — confirm?",
             "Bound dimension 'M6' (thread_callout, 6 mm) is not modeled "
             "within ±0.1 mm — confirm/model this feature before VERIFIED."]
    assert cons(items) == items
    assert cons([]) == []


# --- Phase 13 worker AD: FAIR_05 strip + FAIR_16 multi-page -------------

FAIR05 = ["Section-step plate base region has paired edge lines at 3.63, "
          "9.31 mm from the short ends running from the step face to the "
          "outer edge; the step/pocket depth behind those edges is not "
          "dimensioned and the section plane lies within the strip, so "
          "that underside step is not modeled — confirm its depth before "
          "VERIFIED."]


def test_fair05_strip_single_precise_depth_question():
    out = cons(FAIR05)
    assert len(out) == 1
    q = out[0]
    assert q.startswith("One clarification needed — what is the step "
                        "height/depth")
    assert "3.63, 9.31 mm" in q
    assert "section plane lies within the strip" in q
    assert "adjacent face level" in q
    assert q.count("?") == 1


def test_fair05_strip_with_distinct_blocker_not_consolidated():
    items = FAIR05 + ["Units assumed mm — confirm?"]
    out = cons(items)
    assert len(out) == 2 and out[0].startswith("Units assumed")


def _repo_file(rel):
    p = Path(__file__).resolve().parents[2] / rel
    return p if p.is_file() else None


def test_sheet_identity_and_bogus_top_strip():
    from app.services.blind_reconstructor import (
        _drop_bogus_top_strip, _sheet_identity)
    assert _sheet_identity("SCALE 1 OF 2 SHEET") == (1, 2)
    assert _sheet_identity("20210328 2of 2") == (2, 2)
    assert _sheet_identity("1 of 5") == (1, 5)
    assert _sheet_identity("no numbering") is None
    # Ordinate-label strip: top extents match neither front nor side width.
    vb = {"front": {"x": 0, "y": 0, "w": 425.0, "h": 493.0},
          "side": {"x": 0, "y": 0, "w": 167.0, "h": 489.0},
          "top": {"x": 0, "y": 0, "w": 391.0, "h": 60.0}}
    kept, dropped = _drop_bogus_top_strip(vb)
    assert "top" not in kept and dropped["extent_mismatch_rel"] > 0.4
    # True plan view (front width x side width) is kept.
    vb["top"] = {"x": 0, "y": 0, "w": 425.0, "h": 167.0}
    kept, dropped = _drop_bogus_top_strip(vb)
    assert "top" in kept and dropped is None


def test_multiview_usable_views_drops_top_strip():
    from app.services.multiview_engine import _usable_views
    views = [
        {"view_type": "front", "bounds": {"x": 0, "y": 100, "w": 425, "h": 493}},
        {"view_type": "side", "bounds": {"x": 500, "y": 100, "w": 167, "h": 489}},
        {"view_type": "top", "bounds": {"x": 0, "y": 0, "w": 391, "h": 60}},
    ]
    usable = _usable_views(views, {"image_height_px": 800})
    assert [v["view_type"] for v in usable] == ["front", "side"]


def test_fair16_continuation_sheet_merged_with_provenance():
    import pytest
    p = _repo_file("benchmark/real/fair-heldout-drawings/drawings/"
                   "FAIR_16_lulzbot_electronics-case-mini_PP-FP0056.pdf")
    if p is None:
        pytest.skip("FAIR_16 drawing not staged")
    from app.services.blind_reconstructor import _ingest_continuation_pages
    res = _ingest_continuation_pages(p, 0, [])
    assert res["merged_pages"] == [1]
    assert len(res["added_dims"]) >= 40
    assert all(d["page_index"] == 1 and d["source_page"] == 2
               for d in res["added_dims"])
    labels = {v["label"] for v in res["views"]}
    assert {"SECTION A-A", "SECTION B-B", "SECTION C-C"} <= labels
    assert all(v["view_type"] == "section" for v in res["views"])
    unclass = {c["text"] for c in res["unclassified_callouts"]}
    assert "2X FEX-M3 Inserts" in unclass and "6.30" in unclass
    assert all(c["page_index"] == 1 for c in res["unclassified_callouts"])


def test_fair18_inch_twin_sheet_not_merged():
    import pytest
    p = _repo_file("benchmark/real/fair-heldout-drawings/drawings/"
                   "FAIR_18_essentra_clevis-joint-4x16-m4_20210328.pdf")
    if p is None:
        pytest.skip("FAIR_18 drawing not staged")
    from app.services.blind_reconstructor import _ingest_continuation_pages
    res = _ingest_continuation_pages(p, 0, [])
    assert res["merged_pages"] == []
    page2 = [e for e in res["pages"] if e["page"] == 1][0]
    assert page2["decision"] == "not_merged"
    assert "duplicate" in page2["reason"]


def test_catalog_spec_pages_not_merged():
    import pytest
    p = _repo_file("benchmark/real/heldout-drawings/drawings/"
                   "std_skf_fsnl517_plummer_housing.pdf")
    if p is None:
        pytest.skip("SKF catalog not staged")
    from app.services.blind_reconstructor import _ingest_continuation_pages
    res = _ingest_continuation_pages(p, 0, [])
    assert res["merged_pages"] == []
    assert res["added_dims"] == []


# --- Phase 13: FAIR_16 housing continuation-section reconciliation ----

def test_snap_to_dims_single_datum_offset():
    from app.services.blind_reconstructor import _snap_to_dims
    assert _snap_to_dims([19.86, 93.53, 167.39],
                         [22.25, 96.0, 169.75, 184.45])[1] == [22.25, 96.0, 169.75]
    # No single offset snaps both -> refuse (never guess positions).
    assert _snap_to_dims([10.0, 50.0], [12.0, 60.0]) is None
    assert _snap_to_dims([], [1.0]) is None


def test_insert_callout_pattern_generic():
    from app.services.blind_reconstructor import _INSERT_RE
    m = _INSERT_RE.search("2X FEX-M3 Inserts")
    assert m and m.group(1) == "2" and m.group(3) == "3"
    m = _INSERT_RE.search("FH-M3-10ZI Insert")
    assert m and m.group(1) is None and m.group(2) == "FH-M3-10ZI"
    assert _INSERT_RE.search("SEAM WELD 4X EDGES") is None


def test_fair16_housing_sections_reconciled():
    import pytest
    p = _repo_file("benchmark/real/fair-heldout-drawings/drawings/"
                   "FAIR_16_lulzbot_electronics-case-mini_PP-FP0056.pdf")
    if p is None:
        pytest.skip("FAIR_16 drawing not staged")
    from app.services.blind_reconstructor import (
        _ingest_continuation_pages, _reconcile_housing_sections)
    ingest = _ingest_continuation_pages(p, 0, [])
    panel_xz = [(-93.427, 11.062), (66.769, -43.615), (66.769, -114.849),
                (-93.427, 91.094), (-4.768, -114.849), (26.576, 91.094),
                (96.013, 64.787), (-4.768, -43.615), (26.576, 11.062)]
    ops = [{"id": f"panel_hole_{i}", "op_type": "extrude_cut",
            "sketch_plane": {"origin": [x, -3.032, z], "normal": [0, 1, 0]},
            "entities": [{"id": f"panel_hole_{i}_c", "kind": "circle",
                          "cx": 0.0, "cy": 0.0, "r": 1.641}],
            "params": {"depth": 4.032}}
           for i, (x, z) in enumerate(panel_xz, 1)]
    for end, cy in (("bottom", 127.984), ("top", -127.984)):
        ops.append({"id": f"tab_{end}", "op_type": "extrude_boss",
                    "sketch_plane": {"origin": [0, 62.968, 0],
                                     "normal": [0, 1, 0]},
                    "entities": [{"id": f"tab_{end}_e", "kind": "rect",
                                  "cx": -15.036, "cy": cy, "w": 171.602,
                                  "h": 2.032}],
                    "params": {"depth": 20.0}})
    spec = {"length": 222.0, "width": 85.0, "height": 2.032,
            "operations": ops,
            "feature_graph": {"source": "vector_pdf_sheet_metal_housing",
                              "total_height_mm": 258.0,
                              "total_depth_mm": 85.0, "wall_depth_mm": 65.0,
                              "stock_thickness_mm": 2.032}}
    fdg = {"features": [{"id": "outer_envelope", "params": {}},
                        {"id": "tab_top", "params": {}},
                        {"id": "tab_bottom", "params": {}}]}
    missing = [
        "Sheet-metal housing wall features beyond the ingested front+side "
        "views are not determined — confirm wall features before VERIFIED.",
        "Sheet-metal housing bend inside radius is not dimensioned in the "
        "ingested views — confirm bend radius before VERIFIED.",
        "Continuation sheet page(s) 2 ingested with provenance; features "
        "dimensioned only there have not been reconciled against the "
        "modeled solid — confirm/model them before VERIFIED.",
    ]
    extra = {"unclassified_callouts": [
                 {"text": "2X FEX-M3 Inserts"}, {"text": "2.25"},
                 {"text": "6.30", "occurrences": 3}],
             "bound_callouts": [], "multi_page": {}}
    rec = _reconcile_housing_sections(p, 0, ingest, spec, fdg, missing, extra)
    assert rec is not None
    modeled = " | ".join(rec["modeled"])
    for frag in ("8 panel holes", "Ø6.3 countersink",
                 "3 top flange-tab holes", "3 bottom flange-tab holes",
                 "12 top-wall vent slots", "top-wall rectangular cutout",
                 "bottom-wall rectangular cutout", "Ø6 thru hole at "
                 "x=161.5 mm, depth 56.6 mm", "R8 front corners"):
        assert frag in modeled, frag
    # Remaining blockers are precise and exhaustive: grille ambiguity,
    # insert install-hole diameter, bend radius. Nothing generic left.
    assert len(missing) == 3
    assert "rectangular feature x=66.7–97" in missing[0]
    assert "FEX-M3" in missing[1] and "FH-M3-10ZI" in missing[1]
    assert "install-hole diameter" in missing[1]
    assert "bend inside radius is not dimensioned anywhere" in missing[2]
    # All three previously unclassified items classified with evidence.
    assert extra["unclassified_callouts"] == []
    kinds = {c["kind"] for c in extra["bound_callouts"]}
    assert {"threaded_insert", "countersink_diameter",
            "ordinate_dimension"} <= kinds
    op_ids = {o["id"] for o in spec["operations"]}
    assert {"top_tab_hole_1", "bottom_tab_hole_3", "top_vent_slot_12",
            "top_rect_cutout_1", "bottom_hole_d6",
            "tab_top_corner_left_r8"} <= op_ids
    tab = next(o for o in spec["operations"] if o["id"] == "tab_top")
    assert tab["entities"][0]["w"] == 187.5
    # Countersunk panel holes corrected to thru radius; insert hole kept.
    radii = {o["id"]: o["entities"][0]["r"] for o in spec["operations"]
             if o["id"].startswith("panel_hole_") and o["entities"]}
    assert radii["panel_hole_1"] == 1.7 and radii["panel_hole_7"] == 1.641
