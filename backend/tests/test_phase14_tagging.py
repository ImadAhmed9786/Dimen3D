"""Phase 14 worker D: thickness/envelope tagging + thread-depth question.

Generic only: dual-unit/leader candidates, stock t= descriptors,
diameter+elevation extent cross-check, bound-span largest-on-axis,
thread/chamfer one-question consolidation. Gates unchanged: ambiguous
evidence stays a clarification, nothing is guessed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.blind_reconstructor import (
    _consume_stock_descriptor_annotations)
from app.services.multiview_engine import (
    analyze_multiview, consolidate_thread_chamfer_clarifications as cons_tc)


def _geom(views, texts=None):
    return {"source_type": "pdf",
            "texts": [{"text": t, "x": 0, "y": 0} for t in (texts or [])],
            "circles": [],
            "counts": {"lines": 100, "hidden_lines": 0, "section_lines": 0},
            "bbox": None, "view_regions": [],
            "detected_views_hint": views,
            "image_width_px": 1600, "image_height_px": 1200}


def _view(vt, x, y, w, h):
    return {"view_type": vt, "detection_source": "layout_region",
            "bounds": {"x": x, "y": y, "w": w, "h": h}, "confidence": 0.8}


def _dim(value, kind="unknown", unit="mm", raw=None, **extra):
    d = {"kind": kind, "value": value, "unit": unit,
         "raw_text": raw if raw is not None else f"{value:g}",
         "confidence": 0.95}
    d.update(extra)
    return d


# --- dual-unit / leader candidates -------------------------------------

def test_dual_unit_leader_dims_tag_envelope():
    # Leader-only dual-unit dims: largest corroborated -> length,
    # aspect-consistent -> width. Diameter leader never seeds envelope.
    views = [_view("top", 100, 100, 596, 500)]
    dims = [
        _dim(119.2, kind="dual_unit_dimension", raw="119.2 (4.69)",
             source="vector_leader"),
        _dim(100, kind="dual_unit_dimension", raw="100±0.2",
             source="vector_leader"),
        _dim(68.5, kind="dual_unit_dimension", raw="68.5/(2.70)",
             source="vector_leader"),
        _dim(8.5, kind="diameter", raw="4×Ø8.5 THRU", source="vector_leader"),
    ]
    mv = analyze_multiview(_geom(views), dims)
    tags = mv["envelope_tagging"]["tags"]
    assert tags["length"]["value_mm"] == 119.2
    assert tags["width"]["value_mm"] == 100
    assert 8.5 not in mv["envelope_tagging"]["candidates_mm"]


def test_dual_unit_inch_first_label_not_rejected_as_misparse():
    views = [_view("top", 100, 100, 610, 470)]
    dims = [_dim(60.96, kind="dual_unit_dimension", raw='2.4"/61'),
            _dim(47, kind="dual_unit_dimension", raw='47/1.85"'),
            _dim(14, kind="dual_unit_dimension", raw='14/.55"')]
    mv = analyze_multiview(_geom(views), dims)
    assert mv["envelope_tagging"]["candidates_mm"][0] == 60.96
    assert mv["envelope_tagging"]["tags"]["length"]["value_mm"] == 60.96


def test_feature_callout_kinds_never_seed_envelope():
    views = [_view("top", 100, 100, 600, 400)]
    dims = [_dim(120), _dim(80),
            _dim(30, kind="dual_unit_dimension", raw="Ø30 THRU"),
            _dim(25, kind="explicit_unit_dimension", raw="R25mm")]
    mv = analyze_multiview(_geom(views), dims)
    cands = mv["envelope_tagging"]["candidates_mm"]
    assert 30 not in cands and 25 not in cands


# --- stock thickness descriptor ----------------------------------------

def test_stock_descriptor_tags_plate_height():
    # Flat plate face + t= descriptor, no companion elevation.
    views = [_view("top", 100, 100, 600, 400)]
    dims = [_dim(120, kind="length"), _dim(80, kind="width")]
    mv = analyze_multiview(_geom(views, texts=["SUS316L", "t = 2.0 0.08\""]),
                           dims)
    tags = mv["envelope_tagging"]["tags"]
    assert tags["height"]["value_mm"] == 2.0
    assert "stock_thickness_descriptor" in tags["height"]["provenance"]
    assert mv["suggested_parameters"]["wall_thickness"] == 2.0
    assert not any("thickness" in m.lower() and "not" in m.lower()
                   for m in mv["missing_info"])


def test_stock_descriptor_not_equated_with_bent_height():
    # Bent bracket: stock t=3 tagged, overall height stays a precise
    # clarification (never silently height=3, never 'thickness missing').
    views = [_view("front", 100, 100, 395, 300),
             _view("side", 600, 100, 180, 300)]
    dims = [_dim(79), _dim(3.11, unit="in", raw='3.11"'),
            _dim(43), _dim(1.69, unit="in", raw='1.69"'),
            _dim(21)]
    mv = analyze_multiview(_geom(views, texts=["SUS316L t=3.0 0.12\""]), dims)
    env = mv["envelope_tagging"]
    assert env["stock_thickness"]["value_mm"] == 3.0
    assert env["tags"]["height"] is None or \
        env["tags"]["height"]["value_mm"] != 3.0
    assert mv["suggested_parameters"]["wall_thickness"] == 3.0
    assert any("stock thickness 3 mm is tagged" in m
               for m in mv["missing_info"])
    assert not any(m == "Part thickness / height not explicitly tagged."
                   for m in mv["missing_info"])


def test_conflicting_stock_descriptors_stay_ambiguous():
    views = [_view("top", 100, 100, 600, 400)]
    dims = [_dim(120, kind="length"), _dim(80, kind="width")]
    mv = analyze_multiview(_geom(views, texts=["t = 2.0", "t = 3.0"]), dims)
    env = mv["envelope_tagging"]
    assert env["stock_thickness"] is None
    assert env["tags"]["height"] is None
    assert any("conflicting" in a for a in env["ambiguous"])


def test_stock_consumed_from_unclassified_aggregate():
    missing = ["5 unclassified annotation(s) require engineer review: "
               "'1.14\" (R)', 't = 2.0', '0.71\" 8° 3°'."]
    out, stock = _consume_stock_descriptor_annotations(missing)
    assert stock == 2.0
    assert out == ["2 unclassified annotation(s) require engineer review: "
                   "'1.14\" (R)', '0.71\" 8° 3°'."]
    # Sole entry: item dropped entirely. Conflicts: untouched.
    out, stock = _consume_stock_descriptor_annotations(
        ["1 unclassified annotation(s) require engineer review: 't=3.0'."])
    assert out == [] and stock == 3.0
    conflict = ["2 unclassified annotation(s) require engineer review: "
                "'t = 2.0', 't = 3.0'."]
    out, stock = _consume_stock_descriptor_annotations(conflict)
    assert out == conflict and stock is None


# --- diameter + elevation extent cross-check ----------------------------

def test_coupling_od_and_axial_length_crosschecked():
    # Square end view 56.6px, aligned side elevation 82.2x56.6px,
    # Ø20 descriptor, axial candidate 29 (ratio 1.45 both ways).
    # Largest candidate is >2.5x the next: without the cross-check it
    # stayed seeded/untagged.
    views = [_view("top", 87, 167, 56.6, 56.6),
             _view("side", 321, 167, 82.2, 56.6)]
    dims = [_dim(29), _dim(10), _dim(8), _dim(5),
            _dim(2.5, kind="thread", raw="2×M2.5")]
    mv = analyze_multiview(_geom(views, texts=["ϕ20", "(ϕ0.79)", "ϕd1"]),
                           dims)
    tags = mv["envelope_tagging"]["tags"]
    assert tags["length"]["value_mm"] == 29
    assert tags["width"]["value_mm"] == 20
    assert tags["height"]["value_mm"] == 20
    assert "diameter_plus_elevation" in tags["length"]["provenance"]
    assert not any("seeded" in m or "not explicitly tagged" in m
                   for m in mv["missing_info"])


def test_hole_diameter_does_not_tag_round_envelope():
    # Square plate + hole Ø: extent ratio does not match any
    # axial/diameter pair uniquely -> no round-envelope tag.
    views = [_view("top", 100, 100, 400, 400),
             _view("front", 100, 600, 400, 60)]
    dims = [_dim(80), _dim(50), _dim(30)]
    mv = analyze_multiview(_geom(views, texts=["4×Ø8.5 THRU"]), dims)
    tags = mv["envelope_tagging"]["tags"]
    assert tags["width"] is None or tags["width"]["value_mm"] != 8.5
    assert mv["envelope_tagging"]["diameter_evidence"] == []


# --- bound-span largest-on-axis -----------------------------------------

def test_bound_span_largest_on_axis_tags_despite_inflated_extent():
    # Section view bounds inflated by annotations: envelope span is
    # 85% of extent, but it is the largest bound span on that axis and
    # a scale inlier -> tags. Spacing span on same axis does not.
    views = [_view("section", 100, 100, 700, 300),
             _view("top", 100, 500, 700, 400)]
    dims = [
        _dim(120, span_px=600, axis="H", view_type="section"),  # 86% extent
        _dim(60, span_px=300, axis="H", view_type="section"),
        _dim(80, span_px=400, axis="V", view_type="top"),
        _dim(12, span_px=60, axis="V", view_type="section"),
    ]
    mv = analyze_multiview(_geom(views), dims)
    tags = mv["envelope_tagging"]["tags"]
    assert tags["length"]["value_mm"] == 120
    assert tags["length"]["provenance"] == "bound_span_vs_view_extent"
    assert tags["width"]["value_mm"] == 80


def test_bound_dim_view_resolved_by_tips():
    views = [_view("top", 100, 100, 600, 400),
             _view("side", 900, 100, 60, 400)]
    dims = [
        _dim(120, span_px=600, axis="H", tip1=[100, 80], tip2=[700, 80]),
        _dim(80, span_px=400, axis="V", tip1=[80, 100], tip2=[80, 500]),
        _dim(12, span_px=60, axis="H", tip1=[900, 80], tip2=[960, 80]),
    ]
    mv = analyze_multiview(_geom(views), dims)
    tags = mv["envelope_tagging"]["tags"]
    assert tags["length"]["value_mm"] == 120
    assert tags["height"]["value_mm"] == 12


# --- thread / chamfer one question ---------------------------------------

def test_thread_and_chamfer_fold_into_one_question():
    items = [
        "1 unclassified annotation(s) require engineer review: 'ADAPTER'.",
        "Chamfer callout '2X 120°' not modeled by the generic plate "
        "builder — confirm edge treatment.",
        "Bound dimension '3X M3 x 0.5' (thread_callout, 3 mm) is not "
        "modeled within ±0.1 mm — confirm/model this feature before VERIFIED.",
    ]
    out = cons_tc(items)
    assert len(out) == 2
    assert out[0] == items[0]  # distinct blocker preserved verbatim
    q = out[1]
    assert q.startswith("One clarification needed")
    assert "3X M3 x 0.5" in q and "thread depth" in q
    assert "2X 120°" in q and "chamfer size" in q
    assert q.count("?") == 1


def test_thread_depth_question_dedupes_and_preserves_others():
    echo = ("Bound dimension '1/4-20' (thread_callout, 6.35 mm) is not "
            "modeled within ±0.1 mm — confirm/model this feature before "
            "VERIFIED.")
    items = ["Units assumed mm — confirm?", echo, echo,
             "Concentric circle(s) Ø11.699 mm are not assigned."]
    out = cons_tc(items)
    assert len(out) == 3
    assert out[0].startswith("Units assumed")
    assert out[2].startswith("Concentric")
    assert out[1].count("1/4-20") == 1
    assert "THRU" in out[1]


def test_no_thread_chamfer_unchanged():
    items = ["Bound dimension 'R5' (radius_callout, 5 mm) is not modeled "
             "within ±0.1 mm — confirm/model this feature before VERIFIED."]
    assert cons_tc(items) == items
    assert cons_tc([]) == []
