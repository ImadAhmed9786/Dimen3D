"""Phase 12 round 2 worker G — vector reconstructor gates + bound callouts.

Bound dimensions are forwarded and reconciled against modeled spec
dims within +/-0.1 mm (matched = consumed with provenance, unmatched =
blocking missing_info, never silently ignored); dual-unit scale
consumed from the wrong side is corrected on bound-partner evidence;
bare numeric dims bind by explicit unit + common-scale geometry when
arrowheads are absent; the generic complex-geometry gate is replaced
by specific undetermined-geometry reasons.  Synthetic fixtures plus
the FAIR/REAL sheets when present.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas import ParametricModelSpec
from app.services.vector_pdf_reconstructor import (
    _bind_unarrowed_dimensions,
    _correct_dual_unit_scale,
    _dedupe_bound_callouts,
    _reconcile_bound_callouts,
    _undetermined_geometry_reasons,
    reconstruct_cad_vector_pdf,
)

REPO = Path(__file__).resolve().parents[2]
FAIR = REPO / "benchmark" / "real" / "fair-heldout-drawings" / "drawings"
REAL = REPO / "benchmark" / "real" / "real-drawings" / "real-drawings" / "drawings"


def _spec(**kw):
    base = dict(part_type="plate_with_holes", length=100.0, width=60.0, height=10.0)
    base.update(kw)
    return ParametricModelSpec(**base)


# ---- bound reconciliation ----------------------------------------------

def test_bound_matched_consumed_unmatched_blocks():
    bound = [
        {"text": "100", "texts": ["100"], "kind": "dual_unit_dimension", "value_mm": 100.05},
        {"text": "37.5", "texts": ["37.5"], "kind": "dual_unit_dimension", "value_mm": 37.5},
    ]
    annotated, blocking = _reconcile_bound_callouts(bound, _spec(), [])
    assert annotated[0]["consumed"] is True
    assert annotated[0]["matched_to"] == "spec.length"
    assert annotated[1]["consumed"] is False
    assert len(blocking) == 1 and "37.5" in blocking[0]


def test_bound_default_spec_fields_do_not_false_consume():
    # ParametricModelSpec defaults outer_diameter=80 / inner_diameter=30;
    # a plate builder never set them, so bound 80/30 must still block.
    bound = [{"text": "80", "texts": ["80"], "kind": "explicit_unit_dimension",
              "value_mm": 80.0}]
    annotated, blocking = _reconcile_bound_callouts(bound, _spec(), [])
    assert annotated[0]["consumed"] is False and blocking


def test_bound_thread_and_fit_without_nominal_block():
    bound = [
        {"text": "M8x1.25", "texts": ["M8x1.25"], "kind": "thread_callout"},
        {"text": "H9", "texts": ["H9"], "kind": "fit_callout", "fit": "H9"},
    ]
    annotated, blocking = _reconcile_bound_callouts(bound, _spec(), [])
    assert [b["consumed"] for b in annotated] == [False, False]
    assert len(blocking) == 2


def test_bound_quantity_hole_count_mismatch_blocks():
    spec = _spec(holes=[{"id": "hole_1", "x": 0.0, "y": 0.0, "diameter": 6.0}])
    feats = [{"id": "hole_1", "feature_type": "through_hole",
              "params": {"diameter_mm": 6.0}}]
    bound = [{"text": "4X 6.0", "texts": ["4X 6.0"], "kind": "quantity_dimension",
              "value_mm": 6.0, "quantity": 4}]
    annotated, blocking = _reconcile_bound_callouts(bound, spec, feats)
    assert annotated[0]["consumed"] is False
    assert annotated[0]["quantity_mismatch"] == {"required": 4, "modeled": 1}
    assert blocking


def test_bound_limit_dimension_inside_limits_consumed():
    bound = [{"text": "10.02", "texts": ["10.02", "9.98"], "kind": "limit_dimension",
              "value_mm": 10.02, "limit_min": 9.98, "limit_max": 10.02, "unit": "mm"}]
    annotated, blocking = _reconcile_bound_callouts(bound, _spec(), [])
    assert annotated[0]["consumed"] is True and not blocking  # spec.height=10


def test_dedupe_dual_pair_tokens_but_keeps_distinct_same_text():
    bound = [
        {"text": "13.72", "texts": ["13.72", ".540"], "kind": "dual_unit_dimension",
         "value_mm": 13.716, "bbox": [0, 0, 10, 10]},
        {"text": ".540", "texts": ["13.72", ".540"], "kind": "dual_unit_dimension",
         "value_mm": 13.716, "bbox": [0, 20, 10, 30]},
        {"text": "8 ±0.5", "kind": "tolerance_dimension", "value_mm": 8.0,
         "bbox": [0, 0, 10, 10]},
        {"text": "8 ±0.5", "kind": "tolerance_dimension", "value_mm": 8.0,
         "bbox": [100, 0, 110, 10]},
    ]
    out = _dedupe_bound_callouts(bound)
    assert len(out) == 3


# ---- dual-unit scale correction -----------------------------------------

def test_dual_unit_scale_correction_requires_bound_evidence():
    parsed = {
        "unit_used": "in", "mm_per_pt": 5.973,
        "linear_dims": [
            {"raw_text": "88.77", "value_raw": 88.77, "value_mm": 88.77 * 25.4},
            {"raw_text": "76.20", "value_raw": 76.20, "value_mm": 76.20 * 25.4},
        ],
        "leader_callouts": [], "issues": [],
    }
    bound = [{"kind": "dual_unit_dimension", "value_mm": 88.773},
             {"kind": "dual_unit_dimension", "value_mm": 76.2}]
    corr = _correct_dual_unit_scale(parsed, bound)
    assert corr and corr["corrected_dims"] == 2
    assert parsed["mm_per_pt"] == pytest.approx(5.973 / 25.4)
    assert parsed["linear_dims"][0]["value_mm"] == pytest.approx(88.77)
    # No bound partners -> no correction.
    parsed2 = {"unit_used": "in", "mm_per_pt": 5.973,
               "linear_dims": [dict(d) for d in parsed["linear_dims"]],
               "leader_callouts": [], "issues": []}
    for d in parsed2["linear_dims"]:
        d["value_mm"] = d["value_raw"] * 25.4
    assert _correct_dual_unit_scale(parsed2, []) is None


# ---- unarrowed dimension binding ----------------------------------------

def _bushing_sheet():
    # Circular side view (concentric circles) + axial front view, pt units
    # at 288 pt/inch: flange OD .437, body OD .3125, bore .1875,
    # total length .500, flange thickness .0625 (all inches).
    def circle(d):
        return {"cx": 223.0, "cy": 162.0, "diameter": d, "radius": d / 2}
    return {"views": [
        {"view_type": "side", "bbox": [160, 99, 286, 225], "w": 126.0, "h": 126.0,
         "cx": 223.0, "cy": 162.0, "circles": [circle(126), circle(90), circle(54)],
         "segs": []},
        {"view_type": "front", "bbox": [470, 99, 614, 225], "w": 144.0, "h": 126.0,
         "cx": 542.0, "cy": 162.0, "circles": [],
         "segs": [(470, 99, 488, 99), (488, 99, 488, 225), (470, 225, 488, 225)]},
    ]}


def test_unarrowed_binding_common_scale():
    parsed = {"unit_used": "in", "unit_explicit": True, "scale_calibrated": False,
              "mm_per_pt": None, "linear_dims": [], "leader_callouts": [],
              "remaining_callouts": [{"text": t} for t in
                                     (".1875", ".437", ".3125", ".0625", ".500")]}
    classified = {"unclassified_callouts": [{"text": t} for t in
                                            (".1875", ".437", ".3125", ".0625", ".500")]}
    res = _bind_unarrowed_dimensions(_bushing_sheet(), parsed, classified, [])
    assert res and res["matched"] == 5
    assert parsed["scale_calibrated"] is True
    assert parsed["mm_per_pt"] == pytest.approx(25.4 / 288, rel=0.01)
    assert classified["unclassified_callouts"] == []
    assert len(res["new_bound"]) == 5


def test_unarrowed_binding_refuses_without_explicit_unit():
    parsed = {"unit_used": "in", "unit_explicit": False, "scale_calibrated": False,
              "mm_per_pt": None, "linear_dims": [], "leader_callouts": [],
              "remaining_callouts": [{"text": t} for t in (".1875", ".437", ".3125")]}
    assert _bind_unarrowed_dimensions(_bushing_sheet(), parsed,
                                      {"unclassified_callouts": []}, []) is None


# ---- undetermined reasons ------------------------------------------------

def test_undetermined_reasons_are_specific():
    views = [{"view_type": "top", "bbox": [0, 0, 100, 80], "w": 100, "h": 80,
              "cx": 50, "cy": 40, "circles": [], "segs": []}]
    reasons = _undetermined_geometry_reasons(
        views, {"linear_dims": [1], "leader_callouts": []}, 0.1, True)
    joined = " ".join(reasons)
    assert "Only one segmented view" in joined
    assert "Complex multi-view" not in joined


# ---- integration on benchmark sheets (when present) ----------------------

def _fair(prefix):
    hits = sorted(FAIR.glob(prefix + "*.pdf"))
    if not hits:
        pytest.skip(f"{prefix} sheet not present")
    return hits[0]


def test_fair06_unarrowed_bushing_builds_all_bound_consumed():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_06"), prep={})
    assert res is not None and res["spec"] is not None
    assert res["missing_info"] == []
    assert res["spec"].outer_diameter == pytest.approx(11.1, abs=0.1)
    # Circular side view + axial-horizontal front elevation is an
    # X-axis revolve on the drawing: length is the axial extent.
    assert res["spec"].length == pytest.approx(12.7, abs=0.1)
    assert res["spec"].height == pytest.approx(11.1, abs=0.1)
    assert res["spec"].feature_graph["revolve_axis"] == "X"
    assert res["bound_callouts"]
    assert all(b["consumed"] for b in res["bound_callouts"])


def test_fair10_dual_scale_corrected_and_unmodeled_bound_blocks():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_10"), prep={})
    assert res is not None and res["spec"] is not None
    # Envelope at true mm scale, not 25.4x; axial-horizontal drawing
    # orients the revolve to X (length=axial, height=diameter).
    assert res["spec"].length == pytest.approx(88.77, abs=0.5)
    assert res["spec"].height == pytest.approx(15.875, abs=0.1)
    unmatched = [b for b in res["bound_callouts"] if not b["consumed"]]
    assert unmatched and res["missing_info"]
    assert any("Bound dimension" in m for m in res["missing_info"])


def test_fair05_18_specific_reasons_no_generic_gate():
    # FAIR_05: section-step plate builder (Phase 13 worker AA) models
    # the determined solid; only the undimensioned underside strip
    # step blocks VERIFIED, with a specific reason and no generic
    # gate.  FAIR_18: vertical clevis builder (Phase 13) models it
    # fully, bound dims consumed.
    res = reconstruct_cad_vector_pdf(_fair("FAIR_05"), prep={})
    assert res is not None and res["spec"] is not None
    joined = " ".join(res["missing_info"])
    assert "Complex multi-view geometry requires" not in joined
    assert "No feature builder matched" not in joined
    assert "underside step is not modeled" in joined
    res18 = reconstruct_cad_vector_pdf(_fair("FAIR_18"), prep={})
    assert res18["spec"] is not None
    assert res18["missing_info"] == []
    assert res18["bound_callouts"]
    assert all(b["consumed"] for b in res18["bound_callouts"])


@pytest.mark.parametrize("name", [
    "partwork_flange-plate-drawing.pdf",       # REAL_01
    "partwork_formed-u-bracket-drawing.pdf",   # REAL_06
])
def test_real_verified_sheets_unchanged(name):
    path = REAL / name
    if not path.exists():
        pytest.skip("REAL sheet not present")
    res = reconstruct_cad_vector_pdf(path, prep={})
    assert res is not None and res["spec"] is not None
    assert res["missing_info"] == []
    assert res["bound_callouts"] == []


# ---- generic plate/bracket profile builder (round 3 worker I) ----------

from app.services.vector_pdf_reconstructor import _try_build_generic_plate_bracket


def _synth_view(w, h, edges, circles=()):
    """View dict in pt coords (mm_per_pt=1); edges/circles in mm, y up."""
    return {
        "bbox": [0.0, 0.0, float(w), float(h)], "w": float(w), "h": float(h),
        "cx": w / 2.0, "cy": h / 2.0,
        "segs": [(x1, h - y1, x2, h - y2) for x1, y1, x2, y2 in edges],
        "circles": [{"cx": float(cx), "cy": h - float(cy),
                     "diameter": float(d), "radius": float(d) / 2.0}
                    for cx, cy, d in circles],
    }


def _rect_edges(w, h):
    return [(0, 0, w, 0), (w, 0, w, h), (w, h, 0, h), (0, h, 0, 0)]


def _parsed(linear=(), leaders=(), remaining=()):
    return {"linear_dims": list(linear), "leader_callouts": list(leaders),
            "remaining_callouts": [{"text": t} for t in remaining],
            "scale_residual_rel": 0.001}


def test_generic_rect_plate_holes_and_slot():
    top = _synth_view(80, 50, _rect_edges(80, 50) + [
        (37, 15, 37, 35), (43, 15, 43, 35), (37, 15, 43, 15), (37, 35, 43, 35)],
        circles=[(10, 10, 6), (70, 10, 6), (10, 40, 6), (70, 40, 6)])
    front = _synth_view(80, 6, _rect_edges(80, 6))
    parsed = _parsed(leaders=[{"kind": "diameter", "raw_text": "4X Ø6 THRU",
                                "value_mm": 6.0, "quantity": 4,
                                "view_type": "top", "thru": True}])
    missing = []
    built = _try_build_generic_plate_bracket(
        {"top": top, "front": front}, parsed, 1.0, "third_angle", missing)
    assert built is not None and missing == []
    spec, feats = built
    assert spec.part_type == "plate_with_holes"
    assert (spec.length, spec.width, spec.height) == (80.0, 50.0, 6.0)
    assert len(spec.holes) == 4
    assert all(h.diameter == 6.0 for h in spec.holes)
    # Closed slot loop is cut as its exact extracted polygon.
    assert [o.id for o in spec.operations] == ["cutout_1"]
    slot_feat = next(f for f in feats if f["id"] == "cutout_1")
    assert slot_feat["params"]["length_mm"] == 20.0
    assert slot_feat["params"]["width_mm"] == 6.0


def test_generic_notched_profile_plate_solid():
    poly = [(0, 0), (80, 0), (80, 30), (50, 30), (50, 50), (0, 50)]
    edges = [(poly[i][0], poly[i][1], poly[(i + 1) % 6][0], poly[(i + 1) % 6][1])
             for i in range(6)]
    top = _synth_view(80, 50, edges, circles=[(20, 25, 8)])
    side = _synth_view(6, 50, _rect_edges(6, 50))
    missing = []
    built = _try_build_generic_plate_bracket(
        {"top": top, "side": side}, _parsed(), 1.0, "third_angle", missing)
    assert built is not None and missing == []
    spec, _ = built
    assert spec.part_type == "custom_profile"
    assert len(spec.profile_polygon) == 6
    assert spec.height == 6.0  # extrusion thickness
    # Plate convention: footprint X-Y, thickness Z, holes along Z.
    assert spec.feature_graph["profile_plane"] == "XY"
    # Face holes are XY; a modeled edge cross-hole is XZ/YZ by design.
    assert all(o.sketch_plane.plane == "XY" for o in spec.operations
               if not o.id.startswith("blind_cross_hole"))
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    bb = part.bounding_box()
    assert (round(bb.size.X, 2), round(bb.size.Y, 2), round(bb.size.Z, 2)) \
        == (80.0, 50.0, 6.0)
    assert part.volume == pytest.approx(3400 * 6 - 3.14159 * 16 * 6, rel=0.01)


def test_generic_plate_no_thickness_refuses_specific():
    top = _synth_view(80, 50, _rect_edges(80, 50), circles=[(40, 25, 13)])
    parsed = _parsed(linear=[
        {"raw_text": "80", "value_mm": 80.0, "axis": "H", "view_type": "top"},
        {"raw_text": "50", "value_mm": 50.0, "axis": "V", "view_type": "top"},
        {"raw_text": "10", "value_mm": 10.0, "axis": "V", "view_type": "top"},
    ])
    missing = []
    built = _try_build_generic_plate_bracket(
        {"top": top}, parsed, 1.0, "third_angle", missing)
    # Phase 14: builds at a 1.0 mm placeholder instead of refusing,
    # but the thickness blocker still bars VERIFIED (never silent).
    assert built is not None
    assert built[0].height == pytest.approx(1.0)
    assert any("Plate thickness not determined" in m for m in missing)


def test_generic_plate_stock_dim_thickness():
    top = _synth_view(80, 50, _rect_edges(80, 50), circles=[(40, 25, 6)])
    parsed = _parsed(linear=[
        {"raw_text": "80", "value_mm": 80.0, "axis": "H", "view_type": "top"},
        {"raw_text": "50", "value_mm": 50.0, "axis": "V", "view_type": "top"},
        {"raw_text": "4.763", "value_mm": 4.763, "axis": "H", "view_type": "top"},
    ])
    missing = []
    built = _try_build_generic_plate_bracket(
        {"top": top}, parsed, 1.0, "third_angle", missing)
    assert built is not None
    assert built[0].height == pytest.approx(4.763)


def test_generic_l_bracket_two_leg_solid():
    poly = [(0, 0), (60, 0), (60, 50), (54, 50), (54, 6), (0, 6)]
    edges = [(poly[i][0], poly[i][1], poly[(i + 1) % 6][0], poly[(i + 1) % 6][1])
             for i in range(6)]
    side = _synth_view(60, 50, edges)
    top = _synth_view(60, 30, _rect_edges(60, 30), circles=[(20, 15, 6)])
    front = _synth_view(30, 50, _rect_edges(30, 50), circles=[(15, 35, 6)])
    missing = []
    built = _try_build_generic_plate_bracket(
        {"side": side, "top": top, "front": front}, _parsed(), 1.0,
        "third_angle", missing)
    assert built is not None
    spec, _ = built
    assert spec.part_type == "custom_profile"
    assert (spec.length, spec.width, spec.height) == (60.0, 50.0, 30.0)
    assert len(spec.operations) == 2
    assert any("bend" in m.lower() for m in missing)  # sharp inner corner
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    bb = part.bounding_box()
    # Drawing-axis orientation: X/Y permuted, same extents/volume.
    assert (round(bb.size.X, 2), round(bb.size.Y, 2), round(bb.size.Z, 2)) \
        == (30.0, 60.0, 50.0)
    assert part.volume == pytest.approx(624 * 30 - 2 * 3.14159 * 9 * 6, rel=0.01)


def test_generic_concentric_counterbore_blocks():
    top = _synth_view(80, 50, _rect_edges(80, 50),
                      circles=[(40, 25, 6), (40, 25, 10)])
    front = _synth_view(80, 8, _rect_edges(80, 8))
    missing = []
    built = _try_build_generic_plate_bracket(
        {"top": top, "front": front}, _parsed(), 1.0, "third_angle", missing)
    assert built is not None
    assert built[0].holes[0].diameter == 6.0
    assert any("counterbore" in m for m in missing)


def test_bound_hole_callout_not_consumed_by_fillet():
    bound = [{"text": "6X 4.0 THRU", "texts": ["6X 4.0 THRU"],
              "kind": "hole_callout", "value_mm": 4.0, "quantity": 6}]
    annotated, blocking = _reconcile_bound_callouts(
        bound, _spec(fillet_radius=4.0), [])
    assert annotated[0]["consumed"] is False and blocking


def test_fair02_generic_l_bracket_builds_blocked():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_02"), prep={})
    assert res["spec"] is not None
    assert res["spec"].part_name.startswith("L-Bracket (50.8")
    assert res["spec"].feature_graph["bend_fillets"]["inner_radius"] \
        == pytest.approx(6.35, abs=0.1)
    joined = " ".join(res["missing_info"])
    assert "Counterbored slot modeled" in joined
    assert "counterbore depth not determined" in joined
    assert all(b["consumed"] for b in res["bound_callouts"])


def test_fair03_profile_view_segmented_builds():
    # Phase 12 round4 segmentation: annotation-weight geometry now segments
    # top/front views, so a spec builds (was: no profile view segmented).
    res = reconstruct_cad_vector_pdf(_fair("FAIR_03"), prep={})
    assert res["spec"] is not None


def test_fair04_generic_plate_slots_counterbores():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_04"), prep={})
    spec = res["spec"]
    assert spec is not None and spec.part_type == "plate_with_holes"
    assert (spec.length, spec.height) == (75.0, 10.0)
    assert len(spec.holes) == 3
    assert [o.id for o in spec.operations] == \
        ["slot_1", "slot_2", "step_recess_1"]
    # Three identical counterbores group into one depth blocker; the
    # separate clearance-slot callout is not a counterbored slot.
    assert sum("counterbore" in m.lower() for m in res["missing_info"]) == 1
    assert "3 identical counterbore" in res["missing_info"][0]


def test_fair13_profile_plate_holes_bound_consumed():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_13"), prep={})
    spec = res["spec"]
    assert spec is not None and spec.part_type == "custom_profile"
    assert spec.height == pytest.approx(4.763, abs=0.01)
    assert len(spec.operations) == 15  # 13 segmenter + 2 recovered M2 centres
    assert len(spec.profile_holes) == 2  # slot loops cut as exact polygons
    # Diameter leaders reconcile in the builder (missing empty);
    # bound callouts are the thread/chamfer records.
    assert res["missing_info"] == []
    assert all(b["consumed"] for b in res["bound_callouts"])
    # Round 4: 4X M3 thread consumed by modeled Ø3 major-diameter
    # holes; 8X R5 fillet consumed by extracted arc chains.
    # Round 6: 2X M2 thread consumed by recovered Ø2 tessellated holes.
    thread_bounds = [b for b in res["bound_callouts"]
                     if b["kind"] == "thread_callout"]
    assert thread_bounds and all(b["consumed"] for b in thread_bounds)
    assert not any("Fillet" in m for m in res["missing_info"])


def test_fair14_gusset_profile_cutout_bound_consumed():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_14"), prep={})
    spec = res["spec"]
    assert spec is not None and spec.part_type == "custom_profile"
    assert spec.height == pytest.approx(4.763, abs=0.01)
    assert len(spec.operations) == 4
    assert len(spec.profile_holes) == 1  # interior cutout loop
    assert res["bound_callouts"]
    assert all(b["consumed"] for b in res["bound_callouts"])
    # Round 4: R100/R111 arc chains match within ±0.1 mm and the
    # Ø5.5 callout matching four identical holes is not ambiguous.
    assert res["missing_info"] == []
    assert res["fdg"]["ambiguities"] == []
    # Quantity group binds all four identical holes directly.
    linked = [f for f in res["fdg"]["features"]
              if any("5.5" in str(a.get("raw_text"))
                     for a in f["associated_dimensions"])]
    assert len(linked) == 4


def test_fair15_side_strip_segmented_builds():
    # Phase 12 round4 segmentation: edge-on side strip now segmented, so
    # thickness evidence exists and a spec builds.
    res = reconstruct_cad_vector_pdf(_fair("FAIR_15"), prep={})
    assert res["spec"] is not None


def test_fair17_cage_plate_octagon_not_detail_boss():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_17"), prep={})
    spec = res["spec"]
    assert spec is not None and spec.part_type == "custom_profile"
    assert (spec.length, spec.width, spec.height) == (40.6, 40.6, 8.9)
    assert len(spec.profile_polygon) == 8  # chamfered corners kept exact
    assert len(spec.operations) == 6  # centre bore + 4 corner holes + M4 cross-hole
    joined = " ".join(res["missing_info"])
    assert "identical counterbore" in joined and "companion" in joined
    assert any(not b["consumed"] for b in res["bound_callouts"])


@pytest.mark.parametrize("name,part_type", [
    ("partwork_flange-plate-drawing.pdf", "plate_with_holes"),      # REAL_01
    ("partwork_flanged-bushing-drawing.pdf", "multiview_feature_graph"),  # REAL_02
    ("partwork_formed-u-bracket-drawing.pdf", "custom_profile"),    # REAL_06
])
def test_real010206_unchanged_generic(name, part_type):
    path = REAL / name
    if not path.exists():
        pytest.skip("REAL sheet not present")
    res = reconstruct_cad_vector_pdf(path, prep={})
    assert res is not None and res["spec"] is not None
    assert res["spec"].part_type == part_type
    assert res["missing_info"] == []


# ---- builder exactness (round 4 worker K) --------------------------------

from app.services.vector_pdf_reconstructor import (
    _arc_chain_radius_deviation,
    _parse_thread_callout,
    _polygon_arc_chains,
    _resolve_identical_hole_ambiguities,
)


def test_arc_chain_radius_measurement():
    import math
    chain = [(10.0 * math.cos(a), 10.0 * math.sin(a))
             for a in [i * 0.2 for i in range(8)]]
    assert _arc_chain_radius_deviation(chain, 10.0) <= 0.01
    assert _arc_chain_radius_deviation(chain, 11.0) > 0.1
    # Chamfer (single diagonal) is not an arc chain.
    assert _polygon_arc_chains([(0, 0), (80, 0), (80, 40), (70, 50),
                                (0, 50)]) == []


def test_counterbore_depth_from_companion_step_solid():
    top = _synth_view(80, 50, _rect_edges(80, 50),
                      circles=[(40, 25, 6), (40, 25, 10)])
    # Front elevation: counterbore floor segment span Ø10 centred on
    # the hole at level 3 mm from the bottom of an 8 mm plate.
    front = _synth_view(80, 8, _rect_edges(80, 8) + [(35, 3, 45, 3)])
    missing = []
    built = _try_build_generic_plate_bracket(
        {"top": top, "front": front}, _parsed(), 1.0, "third_angle", missing)
    assert built is not None and missing == []
    spec, feats = built
    cb = next(f for f in feats if f["feature_type"] == "counterbore")
    assert cb["params"]["diameter_mm"] == 10.0
    assert cb["params"]["depth_mm"] == pytest.approx(5.0)
    assert "counterbore_1" in [o.id for o in spec.operations]
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    assert part.volume == pytest.approx(
        80 * 50 * 8 - 3.14159 * 9 * 8 - 3.14159 * (25 - 9) * 5, rel=0.01)


def test_counterbore_depth_from_callout_and_no_evidence_blocks():
    top = _synth_view(80, 50, _rect_edges(80, 50),
                      circles=[(40, 25, 6), (40, 25, 10)])
    front = _synth_view(80, 8, _rect_edges(80, 8))
    missing = []
    built = _try_build_generic_plate_bracket(
        {"top": top, "front": front},
        _parsed(remaining=["COUNTERBORE 5 DEEP"]), 1.0, "third_angle",
        missing)
    assert built is not None and missing == []
    cb = next(f for f in built[1] if f["feature_type"] == "counterbore")
    assert cb["params"]["depth_mm"] == 5.0
    # A depth callout that does not name the counterbore is not evidence.
    missing2 = []
    built2 = _try_build_generic_plate_bracket(
        {"top": top, "front": front},
        _parsed(remaining=["5.0 DEEP"]), 1.0, "third_angle", missing2)
    assert built2 is not None
    assert any("counterbore" in m for m in missing2)


def _hole_feats(dias):
    return [{"id": f"hole_{i + 1}", "feature_type": "through_hole",
             "params": {"diameter_mm": d}} for i, d in enumerate(dias)]


def test_bound_annotation_callouts_no_value_consumed():
    bound = [
        {"text": "CL", "kind": "centerline_callout"},
        {"text": "3 PLACES", "kind": "places_callout", "quantity": 3},
        {"text": "TYP", "kind": "descriptor_callout"},
        {"text": "3 PLACES", "kind": "places_callout", "quantity": 3,
         "value_mm": 3.0},
    ]
    annotated, blocking = _reconcile_bound_callouts(bound, _spec(), [])
    assert [b["consumed"] for b in annotated] == [True, True, True, False]
    assert len(blocking) == 1  # valued places callout still reconciles


def test_bound_thread_bore_major_and_tap_drill():
    assert _parse_thread_callout({"text": "5/16-18 UNC"})["tap_drill_mm"] \
        == pytest.approx(6.527, abs=0.01)
    spec = _spec()
    bound = [{"text": "M6 x 1.0 TAPPED THRU", "kind": "thread_callout",
              "value_mm": 6.0, "descriptor": "TAPPED THRU"}]
    annotated, blocking = _reconcile_bound_callouts(
        bound, spec, _hole_feats([5.0, 5.0]))
    assert annotated[0]["consumed"] is True and not blocking
    assert annotated[0]["matched_to"] == "thread_bore:tap_drill_diameter"
    assert "not modeled" in annotated[0]["note"]
    assert spec.feature_graph["thread_callouts_not_modeled"]
    # Quantity: 4X M3 needs four matching bores.
    bound_q = [{"text": "4X M3 X 0.5 THRU", "kind": "thread_callout"}]
    ann3, blk3 = _reconcile_bound_callouts(bound_q, _spec(), _hole_feats([3.0] * 3))
    assert ann3[0]["consumed"] is False and blk3
    ann4, blk4 = _reconcile_bound_callouts(bound_q, _spec(), _hole_feats([3.0] * 4))
    assert ann4[0]["consumed"] is True and not blk4
    # Bore matching neither major nor tap drill blocks (FAIR_10 class).
    bound_in = [{"text": "5/16-18 UNC", "kind": "thread_callout"},
                {"text": "7.94", "kind": "dual_unit_dimension",
                 "value_mm": 7.94}]
    ann, blk = _reconcile_bound_callouts(bound_in, _spec(), _hole_feats([4.04]))
    assert [b["consumed"] for b in ann] == [False, False] and len(blk) == 2
    ann, blk = _reconcile_bound_callouts(bound_in, _spec(), _hole_feats([6.523]))
    assert [b["consumed"] for b in ann] == [True, True] and not blk


def test_bound_hardware_descriptor_clearance():
    bound = [{"text": "M6 [1/4-20] CAP SCREW", "kind": "thread_callout",
              "value_mm": 6.0, "descriptor": "CAP SCREW"}]
    ann, blk = _reconcile_bound_callouts(bound, _spec(), _hole_feats([6.734]))
    assert ann[0]["consumed"] is True and not blk
    ann, blk = _reconcile_bound_callouts(bound, _spec(), _hole_feats([5.0]))
    assert ann[0]["consumed"] is False and blk


def test_bound_hex_and_depth_not_coincidental():
    bound = [
        {"text": "[60mm] HEX", "kind": "hex_callout", "value_mm": 60.0},
        {"text": "10 DEEP", "kind": "depth_callout", "value_mm": 10.0},
    ]
    ann, blk = _reconcile_bound_callouts(bound, _spec(), [])
    assert [b["consumed"] for b in ann] == [False, False] and len(blk) == 2
    feats = [{"id": "counterbore_1", "feature_type": "counterbore",
              "params": {"diameter_mm": 10.0, "depth_mm": 5.0,
                         "counterbore_depth_mm": 5.0}}]
    ann, blk = _reconcile_bound_callouts(
        [{"text": "5 DEEP", "kind": "depth_callout", "value_mm": 5.0}],
        _spec(), feats)
    assert ann[0]["consumed"] is True and not blk


def test_identical_hole_ambiguity_resolved_only_when_matching():
    fdg = {
        "features": [{"id": "hole_1", "feature_type": "through_hole",
                      "params": {"diameter_mm": 5.5},
                      "associated_dimensions": []},
                     {"id": "hole_2", "feature_type": "through_hole",
                      "params": {"diameter_mm": 5.5},
                      "associated_dimensions": []}],
        "unassigned_dimensions": [{
            "dim_id": "lc_1", "role": "diameter", "value_mm": 5.5,
            "raw_text": "Ø5.5", "candidates": [
                {"feature_id": "hole_1", "feature_type": "through_hole",
                 "feature_value_mm": 5.5},
                {"feature_id": "hole_2", "feature_type": "through_hole",
                 "feature_value_mm": 5.5}]}],
        "ambiguities": ["Ambiguous diameter 5.5 mm callout matches both "
                        "'hole_1' (score=0.000) and 'hole_2' (score=0.000)."],
        "summary": {},
    }
    _resolve_identical_hole_ambiguities(fdg)
    assert fdg["ambiguities"] == [] and fdg["unassigned_dimensions"] == []
    assert all(f["associated_dimensions"] for f in fdg["features"])
    # Non-matching candidates stay ambiguous.
    fdg["unassigned_dimensions"] = [{
        "dim_id": "lc_2", "role": "diameter", "value_mm": 0.24,
        "candidates": [
            {"feature_id": "hole_1", "feature_type": "through_hole",
             "feature_value_mm": 5.5},
            {"feature_id": "hole_2", "feature_type": "through_hole",
             "feature_value_mm": 5.5}]}]
    fdg["ambiguities"] = ["Ambiguous diameter 0.24 mm callout matches both "
                          "'hole_1' (score=0.960) and 'hole_2' (score=0.960)."]
    _resolve_identical_hole_ambiguities(fdg)
    assert fdg["ambiguities"] and fdg["unassigned_dimensions"]


def test_identical_step_ambiguity_resolved_only_when_matching():
    # Drawn-Ø leader dimensioning a stepped hub whose two end steps
    # share the exact outer diameter: the tie is not missing
    # information (same rule as identical holes). A different-diameter
    # step in the tie, or a quantity prefix that does not equal the
    # identical-step count, stays ambiguous and blocking.
    def fdg(raw, dias, scores=None):
        scores = scores or [0.0 if d == 13.716 else 0.14 for d in dias]
        return {
            "features": [{"id": f"step_{i + 1}",
                          "feature_type": "stepped_segment",
                          "params": {"outer_diameter_mm": d},
                          "associated_dimensions": []}
                         for i, d in enumerate(dias)],
            "unassigned_dimensions": [{
                "dim_id": "lc_1", "role": "diameter", "value_mm": 13.716,
                "raw_text": raw, "candidates": [
                    {"feature_id": f"step_{i + 1}",
                     "feature_type": "stepped_segment",
                     "feature_value_mm": d, "score": s}
                    for i, (d, s) in enumerate(zip(dias, scores))]}],
            "ambiguities": ["Ambiguous diameter 13.716 mm callout matches "
                            "both 'step_1' (score=0.000) and 'step_3' "
                            "(score=0.000)."],
            "summary": {},
        }
    f = fdg(".540", [13.716, 15.876, 13.716])
    _resolve_identical_hole_ambiguities(f)
    assert f["ambiguities"] == [] and f["unassigned_dimensions"] == []
    assert f["features"][0]["associated_dimensions"]
    assert f["features"][2]["associated_dimensions"]
    assert not f["features"][1]["associated_dimensions"]
    # Quantity prefix must equal the identical-step count.
    f2 = fdg("3X .540", [13.716, 15.876, 13.716])
    _resolve_identical_hole_ambiguities(f2)
    assert f2["ambiguities"] and f2["unassigned_dimensions"]
    # A tied candidate that is not an identical step stays ambiguous.
    f3 = fdg(".540", [13.716, 13.9, 13.716], scores=[0.0, 0.01, 0.0])
    _resolve_identical_hole_ambiguities(f3)
    assert f3["ambiguities"] and f3["unassigned_dimensions"]


def test_fair02_04_annotation_thread_descriptor_consumed():
    res2 = reconstruct_cad_vector_pdf(_fair("FAIR_02"), prep={})
    by_kind = {}
    for b in res2["bound_callouts"]:
        by_kind.setdefault(b["kind"], []).append(b["consumed"])
    assert all(by_kind["centerline_callout"])
    assert all(by_kind["places_callout"])
    tapped = [b for b in res2["bound_callouts"]
              if "TAPPED" in str(b.get("text"))]
    assert tapped and tapped[0]["consumed"] is True
    assert any("Counterbored slot" in m for m in res2["missing_info"])
    res4 = reconstruct_cad_vector_pdf(_fair("FAIR_04"), prep={})
    assert all(b["consumed"] for b in res4["bound_callouts"])
    assert sum("counterbore" in m.lower()
               for m in res4["missing_info"]) == 1


def test_fair10_17_hex_thread_depth_still_block():
    res10 = reconstruct_cad_vector_pdf(_fair("FAIR_10"), prep={})
    joined10 = " ".join(res10["missing_info"])
    # Round 7: hex prism modeled; concentric circles assigned as
    # thread depiction / flange chamfer edge; thread depth blocks.
    assert "Hexagon profile" not in joined10
    assert "Concentric circle" not in joined10
    assert "thread depth" in joined10
    assert any(not b["consumed"] for b in res10["bound_callouts"])
    res17 = reconstruct_cad_vector_pdf(_fair("FAIR_17"), prep={})
    ann = [b for b in res17["bound_callouts"]
           if b["kind"] in ("centerline_callout", "places_callout")]
    assert ann and all(b["consumed"] for b in ann)
    blocked_kinds = {b["kind"] for b in res17["bound_callouts"]
                     if not b["consumed"]}
    # Phase 13: M4 cross-hole modeled at its explicit 5.7 mm depth, so
    # the depth callout is consumed; set-screw hex/thread (accessory,
    # depth undimensioned) still block.
    assert {"hex_callout", "thread_callout"} <= blocked_kinds
    assert "depth_callout" not in blocked_kinds


# ---- plate orientation vs verifier (round 5 worker N) -------------------
#
# Generic profile plates are X-Y footprint / Z thickness (matching
# plate_with_holes) so CHECK_C sees the plate face and CHECK_E hole
# cylinders align with the Z feature orientation.  The default
# custom_profile plane stays X-Z for front-silhouette profiles
# (L/U brackets, pillow block, clevis, stepped block, blind/AI).

from app.services.vector_pdf_reconstructor import (
    _build_pdf_view_bounds_map,
    _orient_revolve_to_drawing_axis,
)


def test_xy_profile_plate_holes_cutout_and_bend_fillet_solid():
    spec = ParametricModelSpec(
        part_type="custom_profile", length=80.0, width=50.0, height=6.0,
        profile_polygon=[[-40, -25], [40, -25], [40, 25], [-40, 25]],
        profile_holes=[[[-10, -5], [10, -5], [10, 5], [-10, 5]]],
        operations=[{
            "id": "hole_1", "name": "Hole Ø8 mm", "op_type": "extrude_cut",
            "sketch_plane": {"kind": "plane", "plane": "XY", "offset": 5.0,
                             "origin": [0, 0, 5.0], "normal": [0, 0, 1],
                             "x_dir": [1, 0, 0]},
            "entities": [{"id": "hole_1_c", "kind": "circle",
                          "cx": 25.0, "cy": 0.0, "r": 4.0}],
            "constraints": [],
            "params": {"depth": 10.0, "direction": "-", "both": False},
        }],
        feature_graph={
            "source": "vector_pdf_generic_plate", "profile_plane": "XY",
            "bend_fillets": {"inner_radius": 0.0, "outer_radius": 5.0,
                             "inner_pts": [],
                             "outer_pts": [[-40, -25], [40, -25],
                                           [40, 25], [-40, 25]]},
        },
    )
    from app.services.cad_engine import build_solid_part
    part, log = build_solid_part(spec)
    bb = part.bounding_box()
    assert (round(bb.size.X, 2), round(bb.size.Y, 2), round(bb.size.Z, 2)) \
        == (80.0, 50.0, 6.0)
    assert round(bb.min.Z, 2) == -3.0  # centred like plate_with_holes
    assert any(e["id"] == "bend_fillet_outer" for e in log)
    # Rect plate minus corner fillets, rectangular cutout, Ø8 hole.
    expected = (80 * 50 - 4 * (25 - 3.14159 * 25 / 4)
                - 20 * 10 - 3.14159 * 16) * 6
    assert part.volume == pytest.approx(expected, rel=0.01)


def test_default_custom_profile_stays_front_xz():
    # No profile_plane marker: front silhouette extruded along Y
    # (L-bracket class) must not rotate into a plate.
    spec = ParametricModelSpec(
        part_type="custom_profile", length=60.0, width=50.0, height=30.0,
        profile_polygon=[[-30, -25], [30, -25], [30, 25], [24, 25],
                         [24, -19], [-30, -19]],
    )
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    bb = part.bounding_box()
    assert (round(bb.size.X, 2), round(bb.size.Y, 2), round(bb.size.Z, 2)) \
        == (60.0, 30.0, 50.0)
    assert round(bb.max.Y, 2) == 0.0  # Plane.XZ extrudes along -Y


def test_revolve_x_axis_bolt_pattern_solid():
    spec = ParametricModelSpec(
        part_type="multiview_feature_graph", length=20.0, width=60.0,
        height=60.0, outer_diameter=60.0, inner_diameter=20.0,
        feature_graph={
            "source": "vector_pdf_flange", "revolve_axis": "X",
            "revolve_segments": [
                {"x0": 0.0, "x1": 20.0, "r_in": 10.0, "r_out": 30.0}],
            "bolt_patterns": [{"count": 4, "pcd_mm": 44.0,
                               "hole_diameter_mm": 6.0, "phase_deg": 0.0}],
        },
    )
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    bb = part.bounding_box()
    assert (round(bb.size.X, 2), round(bb.size.Y, 2), round(bb.size.Z, 2)) \
        == (20.0, 60.0, 60.0)
    expected = 3.14159 * (900 - 100 - 4 * 9) * 20
    assert part.volume == pytest.approx(expected, rel=0.01)


def test_orient_revolve_only_for_circular_side_transposed_variant():
    def _revolve_spec():
        return ParametricModelSpec(
            part_type="multiview_feature_graph", length=11.1, width=11.1,
            height=12.7,
            feature_graph={"revolve_axis": "Z", "revolve_segments": []})

    feats = [{"id": "outer_envelope", "feature_type": "outer_envelope",
              "orientation": [0.0, 0.0, 1.0],
              "params": {"length_mm": 11.1, "width_mm": 11.1,
                         "height_mm": 12.7}},
             {"id": "bolt_hole_1", "feature_type": "through_hole",
              "orientation": [0.0, 0.0, 1.0], "position_mm": [3.0, 4.0, 0.0],
              "params": {"diameter_mm": 3.0}}]
    spec = _revolve_spec()
    assert _orient_revolve_to_drawing_axis(
        spec, feats, "circular_side_as_top+front_transposed") is True
    assert (spec.length, spec.width, spec.height) == (12.7, 11.1, 11.1)
    assert spec.feature_graph["revolve_axis"] == "X"
    assert feats[0]["params"]["length_mm"] == 12.7
    assert feats[1]["orientation"] == [1.0, 0.0, 0.0]
    assert feats[1]["position_mm"] == [0.0, 3.0, 4.0]
    # Primary top-circular sheets keep the Z axis untouched.
    spec2 = _revolve_spec()
    assert _orient_revolve_to_drawing_axis(spec2, [], "primary") is False
    assert spec2.feature_graph["revolve_axis"] == "Z"
    assert spec2.height == 12.7


def test_view_bounds_pad_contains_outer_stroke():
    sheet = {"page_width_pt": 500.0,
             "views": [{"view_type": "top", "bbox": [100.0, 50.0, 300.0, 250.0]}]}
    vb = _build_pdf_view_bounds_map(
        sheet, {"preview_width_px": 1000.0}, zoom=2.0)
    assert vb["top"] == {"x": 197.0, "y": 97.0, "w": 406.0, "h": 406.0}


def test_fair14_profile_plate_xy_solid_and_hole_axis():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_14"), prep={})
    spec = res["spec"]
    assert spec.feature_graph["profile_plane"] == "XY"
    # Face holes are XY; a modeled edge cross-hole is XZ/YZ by design.
    assert all(o.sketch_plane.plane == "XY" for o in spec.operations
               if not o.id.startswith("blind_cross_hole"))
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    bb = part.bounding_box()
    # Footprint square in X-Y, 4.763 thickness in Z (was Y before).
    # Nominal 70.0 now exact (was 69.99 from drawn scale).
    assert (round(bb.size.X, 2), round(bb.size.Y, 2), round(bb.size.Z, 2)) \
        == (70.0, 70.0, 4.76)
    # Hole cylinders axis-aligned with Z feature orientation (CHECK_E).
    from app.services.feature_dim_graph import _extract_ocp_cylinders
    cyls = [c for c in _extract_ocp_cylinders(part)
            if abs(c["diameter"] - 5.5) <= 0.1]
    assert len(cyls) == 4
    assert all(abs(float(c["axis"][2])) > 0.9 for c in cyls)


@pytest.mark.parametrize("prefix", ["FAIR_13", "FAIR_17"])
def test_fair1317_profile_plates_xy_ops(prefix):
    res = reconstruct_cad_vector_pdf(_fair(prefix), prep={})
    spec = res["spec"]
    assert spec is not None and spec.part_type == "custom_profile"
    assert spec.feature_graph["profile_plane"] == "XY"
    assert spec.operations
    # Face holes are XY; a modeled edge cross-hole is XZ/YZ by design.
    assert all(o.sketch_plane.plane == "XY" for o in spec.operations
               if not o.id.startswith("blind_cross_hole"))
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    bb = part.bounding_box()
    assert round(bb.size.X, 2) == pytest.approx(spec.length, abs=0.05)
    assert round(bb.size.Y, 2) == pytest.approx(spec.width, abs=0.05)
    assert round(bb.size.Z, 2) == pytest.approx(spec.height, abs=0.05)


# ---- close-sheet builder blockers (round 6 worker Q) ---------------------
#
# Tessellated small circles recovered from chords with leader/thread
# evidence; identical-hole ambiguity resolves on tied candidates only;
# thread bores at major/tap/depiction with quantity; counterbored
# open wing slots modeled with dual depth callout; concentric
# edge/thread depiction circles assigned with evidence; companion
# circles consumed as projections or blocked specifically.

def _chord_circle(cx, cy, d, n=16):
    import math
    pts = [(cx + d / 2 * math.cos(2 * math.pi * i / n),
            cy + d / 2 * math.sin(2 * math.pi * i / n)) for i in range(n)]
    return [(pts[i][0], pts[i][1], pts[(i + 1) % n][0],
             pts[(i + 1) % n][1]) for i in range(n)]


def test_tessellated_holes_recovered_with_leader_evidence():
    edges = _rect_edges(80, 50) + _chord_circle(20, 25, 4) \
        + _chord_circle(60, 25, 4)
    top = _synth_view(80, 50, edges)  # no segmenter circles at all
    front = _synth_view(80, 6, _rect_edges(80, 6))
    parsed = _parsed(leaders=[{"kind": "diameter",
                               "raw_text": "2X Ø4 THRU", "value_mm": 4.0,
                               "quantity": 2, "view_type": "side",
                               "thru": True}])
    missing = []
    built = _try_build_generic_plate_bracket(
        {"top": top, "front": front}, parsed, 1.0, "third_angle", missing)
    assert built is not None and missing == []
    assert sorted(h.diameter for h in built[0].holes) == [4.0, 4.0]
    # Without leader/thread evidence a recovered centre is not cut.
    missing2 = []
    built2 = _try_build_generic_plate_bracket(
        {"top": top, "front": front}, _parsed(), 1.0, "third_angle",
        missing2)
    assert built2 is not None and built2[0].holes == []


def test_companion_projection_circles_consumed():
    top = _synth_view(80, 50, _rect_edges(80, 50),
                      circles=[(20, 25, 6), (60, 25, 6)])
    front = _synth_view(80, 8, _rect_edges(80, 8),
                        circles=[(20, 4, 6), (60, 4, 6)])
    missing = []
    built = _try_build_generic_plate_bracket(
        {"top": top, "front": front}, _parsed(), 1.0, "third_angle",
        missing)
    assert built is not None and missing == []
    # Offset companion circle is a cross-hole: blocks specifically.
    front2 = _synth_view(80, 8, _rect_edges(80, 8),
                         circles=[(40, 4, 6)])
    missing2 = []
    built2 = _try_build_generic_plate_bracket(
        {"top": top, "front": front2}, _parsed(), 1.0, "third_angle",
        missing2)
    assert built2 is not None
    assert any("companion" in m and "Ø6" in m for m in missing2)


def test_identical_ambiguity_runners_up_and_quantity():
    def fdg(raw, dias):
        return {
            "features": [{"id": f"hole_{i + 1}",
                          "feature_type": "through_hole",
                          "params": {"diameter_mm": d},
                          "associated_dimensions": []}
                         for i, d in enumerate(dias)],
            "unassigned_dimensions": [{
                "dim_id": "lc_1", "role": "diameter", "value_mm": 6.0,
                "raw_text": raw, "candidates": [
                    {"feature_id": f"hole_{i + 1}",
                     "feature_type": "through_hole",
                     "feature_value_mm": d,
                     "score": 0.0 if d == 6.0 else 0.33}
                    for i, d in enumerate(dias)]}],
            "ambiguities": ["Ambiguous diameter 6 mm callout matches "
                            "both 'hole_1' (score=0.000) and 'hole_2' "
                            "(score=0.000)."],
            "summary": {},
        }
    f = fdg("3X 6.00 THRU", [6.0, 6.0, 6.0, 4.0, 4.0])
    _resolve_identical_hole_ambiguities(f)
    assert f["ambiguities"] == [] and f["unassigned_dimensions"] == []
    # Quantity prefix must equal the identical-hole count.
    f2 = fdg("4X 6.00 THRU", [6.0, 6.0, 6.0, 4.0])
    _resolve_identical_hole_ambiguities(f2)
    assert f2["ambiguities"] and f2["unassigned_dimensions"]


def test_thread_depiction_bore_and_inch_precision_bound():
    bound = [{"text": "4X M6 x 1.0 MOUNTING THRU HOLE",
              "kind": "thread_callout", "value_mm": 6.0}]
    ann, blk = _reconcile_bound_callouts(
        bound, _spec(), _hole_feats([5.5] * 4))
    assert ann[0]["consumed"] is True and not blk
    assert ann[0]["matched_to"] == "thread_bore:depiction_diameter"
    ann3, blk3 = _reconcile_bound_callouts(
        bound, _spec(), _hole_feats([5.5] * 3))
    assert ann3[0]["consumed"] is False and blk3
    # 2-decimal inch label: rounding interval ±0.127 mm.
    spec = _spec(holes=[{"id": "hole_1", "x": -12.5, "y": 0.0,
                         "diameter": 5.0},
                        {"id": "hole_2", "x": 12.5, "y": 0.0,
                         "diameter": 5.0}])
    ann, blk = _reconcile_bound_callouts(
        [{"text": "CL 0.98in", "kind": "centerline_callout",
          "value_mm": 24.892, "nominal": 0.98, "unit": "in"}],
        spec, [])
    assert ann[0]["consumed"] is True and not blk


def test_fair03_stepped_wing_counterbored_slots():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_03"), prep={})
    spec = res["spec"]
    assert spec is not None
    assert (spec.length, spec.width) == (108.0, 61.0)
    assert spec.feature_graph["total_height_mm"] == pytest.approx(10.2)
    slot_ops = [o.id for o in spec.operations if o.id.startswith("slot_")]
    assert len(slot_ops) == 8  # 4 slots + 4 counterbore slots
    assert all(b["consumed"] for b in res["bound_callouts"])
    # Dual-unit scale evidence proves units; nothing remains, so
    # this sheet is an automatic VERIFIED candidate.
    assert res["missing_info"] == []
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    bb = part.bounding_box()
    assert (round(bb.size.X, 2), round(bb.size.Y, 2),
            round(bb.size.Z, 2)) == (108.0, 61.0, 10.2)


def test_fair07_concentric_edge_circles_and_wall_bound():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_07"), prep={})
    assert res["missing_info"] == []
    assert all(b["consumed"] for b in res["bound_callouts"])
    edge = res["spec"].feature_graph[
        "concentric_edge_circles_assigned_mm"]
    assert len(edge) == 3


def test_fair13_15_close_sheet_missing_empty():
    res13 = reconstruct_cad_vector_pdf(_fair("FAIR_13"), prep={})
    assert res13["missing_info"] == []
    assert res13["fdg"]["ambiguities"] == []
    res15 = reconstruct_cad_vector_pdf(_fair("FAIR_15"), prep={})
    assert res15["missing_info"] == []
    # Round 7: 6X 4.0 THRU (no Ø symbol) binds all six identical
    # holes; no ambiguous-diameter residue.
    assert res15["fdg"]["ambiguities"] == []
    assert res15["fdg"]["unassigned_dimensions"] == []
    dias = sorted(h.diameter for h in res15["spec"].holes)
    assert dias == [4.0] * 6 + [13.0]


def test_fair17_rod_holes_assigned_companion_specific():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_17"), prep={})
    spec = res["spec"]
    rod = [o for o in spec.operations
           if o.entities and o.entities[0].r == 3.0]
    assert len(rod) == 4  # 4X Ø6 rod holes, both faces recovered
    joined = " ".join(res["missing_info"])
    assert "specifies 4×" not in joined
    assert "Ø26.78" not in joined  # SM1 thread depiction assigned
    assert "thread #4-40 depiction" in joined
    assert "thread M4x0.7 depiction" not in joined  # cross-hole modeled
    assert res["fdg"]["ambiguities"] == []


# ---- remaining builder blockers (round 7 worker S) ----------------------
#
# Identical-hole ambiguity resolves in the FDG itself (every path,
# >5 identical holes, bare "6X 4.0" quantity); nested counterbored
# slots model through-slot + counterbore width from geometry with
# depth only from callout evidence; hex prism segment trimmed from
# the truncation cylinder; collar as single-body revolve with radial
# set-screw hole; counterbore depth grouped/specific when the
# drawing carries no depth evidence (never invented).

from app.services.feature_dim_graph import build_feature_dim_graph
from app.services.vector_pdf_reconstructor import _nested_counterbored_slots


def _fdg_holes(dias):
    return [{"id": f"hole_{i + 1}", "feature_type": "through_hole",
             "params": {"diameter_mm": d}} for i, d in enumerate(dias)]


def test_fdg_identical_holes_bare_quantity_and_tie():
    dims = [{"id": "lc_1", "label": "6X 4.0 THRU", "kind": "diameter",
             "value": 4.0, "unit": "mm", "raw_text": "6X 4.0 THRU",
             "source": "vector_leader", "quantity": 6}]
    fdg = build_feature_dim_graph(_fdg_holes([4.0] * 6 + [13.0]), dims)
    assert fdg["ambiguities"] == [] and fdg["unassigned_dimensions"] == []
    assert sum(1 for f in fdg["features"] if f["associated_dimensions"]) == 6
    # No quantity prefix: six-way tie resolves in the graph itself.
    dims2 = [dict(dims[0], label="Ø4.0 THRU", raw_text="Ø4.0 THRU",
                  quantity=1)]
    fdg2 = build_feature_dim_graph(_fdg_holes([4.0] * 6), dims2)
    assert fdg2["ambiguities"] == [] and fdg2["unassigned_dimensions"] == []
    assert fdg2.get("resolved_ambiguities")
    # Quantity mismatch stays blocking.
    dims3 = [dict(dims[0], label="4X 4.0 THRU", raw_text="4X 4.0 THRU",
                  quantity=4)]
    fdg3 = build_feature_dim_graph(_fdg_holes([4.0] * 6), dims3)
    assert fdg3["ambiguities"] and fdg3["unassigned_dimensions"]
    # Different-diameter holes are not identical-group members.
    fdg4 = build_feature_dim_graph(
        _fdg_holes([4.0] * 4 + [3.0] * 4),
        [dict(dims[0], label="4X 4.0 THRU", raw_text="4X 4.0 THRU",
              quantity=4)])
    assert fdg4["ambiguities"] == []


def _nested_slot_plate(remaining):
    edges = _rect_edges(80, 50) + [
        (37, 15, 37, 35), (43, 15, 43, 35),      # through slot w6
        (34, 15, 34, 35), (46, 15, 46, 35)]      # counterbore w12
    top = _synth_view(80, 50, edges)
    front = _synth_view(80, 8, _rect_edges(80, 8))
    missing = []
    built = _try_build_generic_plate_bracket(
        {"top": top, "front": front}, _parsed(remaining=remaining),
        1.0, "third_angle", missing)
    return built, missing


def test_nested_counterbored_slot_depth_from_callout():
    built, missing = _nested_slot_plate(["COUNTERBORED SLOT 3 DEEP"])
    assert built is not None and missing == []
    spec, feats = built
    assert [o.id for o in spec.operations] == ["slot_1", "slot_1_counterbore"]
    cb = next(f for f in feats if f["feature_type"] == "counterbore_slot")
    assert cb["params"]["width_mm"] == 12.0
    assert cb["params"]["counterbore_depth_mm"] == 3.0
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    # Slot centre void; counterbore shoulder void above depth 3
    # (z from +1 to +4), solid below it beside the through slot.
    import build123d as bd
    assert not part.is_inside(bd.Vector(0, 0, 0))
    assert not part.is_inside(bd.Vector(4.5, 0, 2.5))
    assert part.is_inside(bd.Vector(4.5, 0, -2.5))


def test_nested_counterbored_slot_no_depth_blocks_specific():
    built, missing = _nested_slot_plate(["COUNTERBORED SLOT"])
    assert built is not None
    assert [o.id for o in built[0].operations] == ["slot_1"]
    assert len(missing) == 1 and "counterbore depth not determined" in missing[0]
    assert "width 12 mm" in missing[0]
    # No counterbore-slot callout: nested lines are not a slot.
    built2, _missing2 = _nested_slot_plate(["CLEARANCE SLOT"])
    assert built2 is not None
    assert not any(o.id.endswith("counterbore")
                   for o in built2[0].operations)


def test_fair02_counterbored_slot_leg_assignment():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_02"), prep={})
    spec = res["spec"]
    ops = {o.id: o for o in spec.operations}
    slot = ops["front_slot_1"]
    # Drawing-axis orientation rotated the solid: slot XZ, tapped
    # holes XY (was XY/YZ); leg assignment and volume unchanged.
    assert slot.sketch_plane.plane == "XZ"
    assert slot.entities[0].width == pytest.approx(6.742, abs=0.01)
    assert slot.entities[0].length == pytest.approx(32.156, abs=0.01)
    assert all(ops[f"top_hole_{i}"].sketch_plane.plane == "XY"
               for i in (1, 2, 3))
    assert len(res["missing_info"]) == 1
    assert "counterbore width 13.519 mm" in res["missing_info"][0]
    assert all(b["consumed"] for b in res["bound_callouts"])


def test_fair04_step_recess_and_grouped_counterbore():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_04"), prep={})
    assert len(res["missing_info"]) == 1
    assert "3 identical counterbore" in res["missing_info"][0]
    assert all(b["consumed"] for b in res["bound_callouts"])
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(res["spec"])
    assert len(part.solids()) == 1
    import build123d as bd
    # Underside central recess: void just above the bottom face in
    # the central strip, solid in the wing at the same level.
    assert not part.is_inside(bd.Vector(0, 20, -4.85))
    assert part.is_inside(bd.Vector(-30, 20, -4.85))


def test_fair10_hex_prism_solid():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_10"), prep={})
    spec = res["spec"]
    assert spec.feature_graph["revolve_axis"] == "X"
    assert spec.feature_graph["hex_prism"]["across_flats_mm"] == 12.7
    assert len([o for o in spec.operations
                if o.id.startswith("hex_flat")]) == 12
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    bb = part.bounding_box()
    assert (round(bb.size.X, 2), round(bb.size.Y, 2),
            round(bb.size.Z, 2)) == (88.78, 15.88, 15.88)
    assert len(part.solids()) == 1
    import build123d as bd
    assert part.is_inside(bd.Vector(0, 6.0, 0))       # inside hex flat
    assert not part.is_inside(bd.Vector(0, 6.8, 0))   # beyond flat 6.35
    assert part.is_inside(bd.Vector(-32.6, 7.6, 0))   # flange ring
    assert not part.is_inside(bd.Vector(0, 0, 0))     # central bore
    joined = " ".join(res["missing_info"])
    assert "Concentric circle" not in joined
    assert "thread depth" in joined


def test_fair12_collar_single_body_revolve():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_12"), prep={})
    spec = res["spec"]
    assert spec.part_type == "multiview_feature_graph"
    assert spec.feature_graph["revolve_axis"] == "Y"
    assert (round(spec.length, 1), spec.width, round(spec.height, 1)) \
        == (13.0, 8.0, 13.0)
    assert [o.id for o in spec.operations] == ["radial_hole_1"]
    # Only the unit-confirmation question remains.
    assert len(res["missing_info"]) == 1
    assert "Units assumed" in res["missing_info"][0]
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    assert len(part.solids()) == 1
    bb = part.bounding_box()
    assert (round(bb.size.X, 1), round(bb.size.Z, 1)) == (13.0, 13.0)
    import build123d as bd
    assert part.is_inside(bd.Vector(5, 0, 0))         # collar wall
    assert not part.is_inside(bd.Vector(0, 0, 0))     # Ø6 bore
    assert not part.is_inside(bd.Vector(0, 0, 5))     # set-screw hole
    assert part.is_inside(bd.Vector(0, 0, -5))        # opposite wall


# ---- Phase 13 worker U: flanged hubs, vertical clevis, cross-hole ----

def test_fair08_flanged_hub_keyway_solid():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_08"), prep={})
    assert res["spec"] is not None and res["missing_info"] == []
    assert all(b["consumed"] for b in res["bound_callouts"])
    spec = res["spec"]
    assert spec.feature_graph["revolve_axis"] == "X"
    assert (spec.length, spec.width, spec.height) == (25.4, 57.15, 57.15)
    assert spec.feature_graph["keyway"]["width_mm"] == pytest.approx(2.489, abs=0.1)
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    bb = part.bounding_box()
    assert (round(bb.size.X, 2), round(bb.size.Y, 2),
            round(bb.size.Z, 2)) == (25.4, 57.15, 57.15)
    assert len(part.solids()) == 1 and part.is_valid()
    import build123d as bd
    assert not part.is_inside(bd.Vector(0, 0, 0))        # Ø9.6 bore
    assert not part.is_inside(bd.Vector(-9.5, 23.81, 0))  # bolt hole on PCD
    assert part.is_inside(bd.Vector(-9.5, 20.0, 0))     # flange material


def test_fair09_lobed_flange_hex_hub_solid():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_09"), prep={})
    assert res["spec"] is not None and res["missing_info"] == []
    assert all(b["consumed"] for b in res["bound_callouts"])
    spec = res["spec"]
    assert spec.feature_graph["hex_bore"]["across_flats_mm"] == \
        pytest.approx(12.852, abs=0.01)
    assert any(o.id == "flange_profile" for o in spec.operations)
    assert sum(1 for o in spec.operations
               if o.id.startswith("bolt_hole")) == 6
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    bb = part.bounding_box()
    assert round(bb.size.X, 2) == 25.4
    assert len(part.solids()) == 1 and part.is_valid()
    import build123d as bd
    assert not part.is_inside(bd.Vector(-6.0, 0, 0))    # hex bore
    assert part.is_inside(bd.Vector(-6.0, 0, 9.0))      # boss wall
    assert not part.is_inside(bd.Vector(7.4, 23.81, 0))  # bolt hole


def test_fair18_vertical_clevis_solid():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_18"), prep={})
    spec = res["spec"]
    assert spec is not None and res["missing_info"] == []
    assert (spec.length, spec.width, spec.height) == (8.0, 8.0, 29.0)
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    bb = part.bounding_box()
    assert (round(bb.size.X, 2), round(bb.size.Y, 2),
            round(bb.size.Z, 2)) == (8.0, 8.0, 29.0)
    assert len(part.solids()) == 1 and part.is_valid()
    import build123d as bd
    assert not part.is_inside(bd.Vector(0, 0, 10.0))    # fork slot void
    assert part.is_inside(bd.Vector(0, 3.0, 12.5))      # ear material
    assert not part.is_inside(bd.Vector(0, 3.0, 9.5))   # cross-pin hole
    assert not part.is_inside(bd.Vector(0, 0, -12.0))   # M4 blind bore
    assert part.is_inside(bd.Vector(3.0, 0, -12.0))     # stem wall


def test_fair17_m4_cross_hole_modeled_counterbore_still_blocks():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_17"), prep={})
    joined = " ".join(res["missing_info"])
    assert "M4x0.7 depiction" not in joined      # cross-hole modeled
    assert "Ø1.585" not in joined                # ID mark assigned
    assert "counterbore depth not determined" in joined
    assert "#4-40" in joined                     # set-screw depth unknown
    cross = [f for f in res["fdg"]["features"]
             if f["id"].startswith("blind_cross_hole")]
    assert len(cross) == 1
    assert cross[0]["params"]["diameter_mm"] == 4.0
    assert cross[0]["params"]["depth_mm"] == 5.7
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(res["spec"])
    import build123d as bd
    # Front-edge M4 hole: void 3 mm inside the front edge at centre x.
    assert not part.is_inside(bd.Vector(0, -20.3 + 3.0, 0))
    assert part.is_inside(bd.Vector(8.0, -20.3 + 8.0, 0))  # beyond blind depth


def test_fair02_04_counterbore_depth_genuinely_undetermined():
    # No counterbore floor segment in the companion elevation and no
    # depth callout on either sheet: depth must keep blocking, never
    # an invented standard depth.
    for prefix in ("FAIR_02", "FAIR_04"):
        res = reconstruct_cad_vector_pdf(_fair(prefix), prep={})
        assert res["spec"] is not None
        assert any("counterbore depth not determined" in m
                   for m in res["missing_info"])


def test_fair10_hex_band_lengths_no_suspect_zero():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_10"), prep={})
    hex_info = res["spec"].feature_graph["hex_prism"]
    assert "axial_bands_mm" not in hex_info
    assert all(v > 0 for v in hex_info["axial_band_lengths_mm"])
    assert any("thread depth" in m for m in res["missing_info"])


# ---- Phase 13 worker Y: gusset bracket + hex coupler ---------------------

def test_fair01_gusset_bracket_modeled_undimensioned_named():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_01"), prep={})
    spec = res["spec"]
    assert spec is not None
    assert spec.feature_graph["source"] == "vector_pdf_gusset_bracket"
    assert (spec.length, spec.width, spec.height) == (127.0, 86.4, 177.8)
    # Every bound callout reconciles (M6 thread bores, Ø6.7 clearance
    # holes/slots); what remains blocking is genuinely undimensioned.
    assert res["bound_callouts"]
    assert all(b["consumed"] for b in res["bound_callouts"])
    joined = " ".join(res["missing_info"])
    for phrase in ("vertical-leg thickness", "base thickness",
                   "side-rib thickness", "Tapped-hole depth",
                   "top-face hole", "Interior construction"):
        assert phrase in joined
    from app.services.cad_engine import build_solid_part
    part, log = build_solid_part(spec)
    assert not [entry for entry in log if entry.get("status") == "failed"]
    bb = part.bounding_box()
    assert (round(bb.size.X, 2), round(bb.size.Y, 2),
            round(bb.size.Z, 2)) == (127.0, 86.4, 177.8)
    assert len(part.solids()) == 1 and part.is_valid()
    import build123d as bd
    # Front leg slot void (x = 38.5 from left, mid-height, in leg strip).
    assert not part.is_inside(bd.Vector(38.5 - 63.5, -43.2 + 15.0, 0.0))
    # Rib material at the side face, low on the slant.
    assert part.is_inside(bd.Vector(-63.5 + 4.0, -43.2 + 25.0, -88.9 + 60.0))
    # Open space in front of the leg, above the base, between ribs.
    assert not part.is_inside(bd.Vector(0.0, 20.0, 40.0))
    # Base straight-slot void.
    assert not part.is_inside(bd.Vector(26.0 - 63.5, 0.0, -88.9 + 15.0))


def test_fair11_hex_coupler_modeled_clamp_holes_not_guessed():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_11"), prep={})
    spec = res["spec"]
    assert spec is not None
    assert spec.feature_graph["source"] == "vector_pdf_hex_coupler"
    assert spec.length == pytest.approx(25.4, abs=0.1)
    assert spec.width == pytest.approx(38.1, abs=0.1)
    assert spec.height == pytest.approx(22.327, abs=0.1)
    assert spec.feature_graph["hex_bore"]["across_flats_mm"] == \
        pytest.approx(12.827, abs=0.1)
    # Ø4.20 clearance bound dim consumed; the #4-40 screw callouts
    # stay unmatched because clamp-hole diameters/depths are not
    # dimensioned and must not be guessed.
    unmatched = [b for b in res["bound_callouts"] if not b["consumed"]]
    assert unmatched
    assert all("#4-40" in str(b.get("text")) for b in unmatched)
    joined = " ".join(res["missing_info"])
    for phrase in ("slit width", "clamp-screw hole/counterbore",
                   "two clamp halves"):
        assert phrase in joined
    from app.services.cad_engine import build_solid_part
    part, log = build_solid_part(spec)
    assert not [entry for entry in log if entry.get("status") == "failed"]
    bb = part.bounding_box()
    assert round(bb.size.Y, 2) == 38.1
    assert round(bb.size.Z, 2) == pytest.approx(22.33, abs=0.05)
    # Full-length slits separate the two clamp halves.
    assert len(part.solids()) == 2 and part.is_valid()
    import build123d as bd
    assert not part.is_inside(bd.Vector(0.0, 0.0, 0.0))      # hex bore
    assert part.is_inside(bd.Vector(0.0, 0.0, 9.0))         # top wall
    assert not part.is_inside(bd.Vector(10.0, 0.0, 0.0))     # slit void
    # Radial clearance hole through the top wall (axial 9.53 from end).
    assert not part.is_inside(bd.Vector(0.0, 9.513 - 19.05, 9.0))


# ---- section-step plate + sheet-metal housing (Phase 13 worker AA) -----

from app.services.vector_pdf_reconstructor import _snap_standard_radius


def test_snap_standard_radius_only_within_tenth():
    assert _snap_standard_radius(10.02) == (10.0, True)
    assert _snap_standard_radius(4.97) == (5.0, True)
    assert _snap_standard_radius(3.0) == (3.0, True)
    value, snapped = _snap_standard_radius(6.8)
    assert not snapped and value == pytest.approx(6.8)


def test_fair05_section_step_plate_builds_counterbored():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_05"), prep={})
    spec = res["spec"]
    assert spec is not None
    assert spec.feature_graph["source"] == "vector_pdf_section_step_plate"
    # Plan 40x55, base 9.5, total height 28 from Section X-X.
    assert (spec.length, spec.width, spec.height) == (40.0, 55.0, 9.5)
    assert spec.feature_graph["total_height_mm"] == 28.0
    assert spec.feature_graph["step_face_mm"] == pytest.approx(20.0, abs=0.1)
    # Geometry-measured radii snapped to standard values (within 0.1).
    assert spec.feature_graph["radii_mm"] == {
        "outer": 10.0, "step": 3.0, "notch": 5.0}
    op_ids = [op.id for op in spec.operations]
    assert op_ids == ["step_pad", "hole_1", "hole_1_counterbore",
                      "hole_2", "hole_2_counterbore"]
    assert res["bound_callouts"]
    assert all(b["consumed"] for b in res["bound_callouts"])
    # Only the undimensioned underside strip step blocks VERIFIED.
    assert len(res["missing_info"]) == 1
    assert "3.63, 9.31" in res["missing_info"][0]
    from app.services.cad_engine import build_solid_part
    part, log = build_solid_part(spec)
    assert not [e for e in log if e.get("status") == "failed"]
    bb = part.bounding_box()
    assert [round(v, 2) for v in (bb.size.X, bb.size.Y, bb.size.Z)] == \
        [40.0, 55.0, 28.0]
    assert len(part.solids()) == 1 and part.is_valid()
    import build123d as bd
    # Pad arm solid, notch void, counterbore void at the base face.
    assert part.is_inside(bd.Vector(-15.0, 20.0, 10.0))
    assert not part.is_inside(bd.Vector(-12.0, 0.0, 10.0))
    assert not part.is_inside(bd.Vector(-10.0, 20.0, -4.0))


def test_fair16_sheet_metal_housing_shell_specific_needs():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_16"), prep={})
    spec = res["spec"]
    assert spec is not None
    assert spec.feature_graph["source"] == "vector_pdf_sheet_metal_housing"
    # 222 wide x 85 deep (65 wall + 20 tab) x 258 high, 12AWG stock.
    assert (spec.length, spec.width) == (222.0, 85.0)
    assert spec.height == pytest.approx(2.032, abs=0.001)
    assert spec.feature_graph["total_height_mm"] == 258.0
    assert spec.feature_graph["wall_depth_mm"] == 65.0
    op_ids = [op.id for op in spec.operations]
    assert sum(i.startswith("vent_slot_") for i in op_ids) == 16
    assert sum(i.startswith("panel_hole_") for i in op_ids) >= 1
    assert {"wall_left", "wall_right", "wall_top", "wall_bottom",
            "tab_top", "tab_bottom"} <= set(op_ids)
    # 16X 4.0 vent-slot bound dimension consumed by the modeled slots.
    assert res["bound_callouts"]
    assert all(b["consumed"] for b in res["bound_callouts"])
    # Page-2 section features (inserts/countersinks/tab holes) and
    # bend radius are flagged specifically, never guessed.
    joined = " ".join(res["missing_info"])
    assert "threaded inserts" in joined
    assert "bend inside radius" in joined
    assert "No feature builder matched" not in joined
    from app.services.cad_engine import build_solid_part
    part, log = build_solid_part(spec)
    assert not [e for e in log if e.get("status") == "failed"]
    bb = part.bounding_box()
    assert [round(v, 2) for v in (bb.size.X, bb.size.Y, bb.size.Z)] == \
        [222.0, 85.0, 258.0]
    assert len(part.solids()) == 1 and part.is_valid()
    import build123d as bd
    # Back panel solid, open cavity void, tab solid beyond wall front.
    assert part.is_inside(bd.Vector(-100.0, -1.0, 0.0))
    assert not part.is_inside(bd.Vector(0.0, 40.0, 0.0))
    assert part.is_inside(bd.Vector(-50.0, 75.0, 128.0))
