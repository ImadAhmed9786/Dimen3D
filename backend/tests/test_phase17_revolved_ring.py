"""Phase 17 worker B — pure revolved ring/hub builder.

Synthetic bound-callout fixtures only (no drawing files, no part
names): buildable stepped profiles, one-question refusals for every
ambiguity/ordering/confidence failure, segment-level verification,
and one end-to-end build through cad_engine's multiview builder.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.revolved_ring_engine import (
    build_revolved_ring,
    verify_segments,
)


def dia(role, value, conf=0.95, raw=None, datum=None):
    return {"role": role, "value_mm": value, "confidence": conf,
            "raw_text": raw if raw is not None else f"Ø{value:g}",
            "datum": datum}


def ax(role, value, conf=0.95, raw=None, datum=None):
    return {"role": role, "value_mm": value, "confidence": conf,
            "raw_text": raw if raw is not None else f"{value:g}",
            "datum": datum}


def payload(diameters, axials, circles=None, section=True):
    if circles is None:
        circles = len(diameters)
    return {"diameters": diameters, "axials": axials,
            "evidence": {"concentric_circles": circles,
                         "section_view": section}}


def simple_ring():
    return payload(
        [dia("outer", 60), dia("bore", 40)],
        [ax("height", 20)])


def stepped_ring():
    """Counterbore from top + depth-limited bore + opening remainder
    + internal groove: the full generic class in one synthetic part.
    x=0 bottom: opening Ø46 [0,7], bore Ø52 [7,26] with groove
    Ø54.5 width 2.2 at 15 from bottom, counterbore Ø55 [26,30]."""
    return payload(
        [dia("outer", 70), dia("bore", 52), dia("counterbore", 55),
         dia("opening", 46), dia("groove", 54.5)],
        [ax("height", 30),
         ax("bore_depth", 23, datum="top"),
         ax("counterbore_depth", 4, datum="top"),
         ax("groove_width", 2.2),
         ax("groove_position", 15, datum="bottom")])


def assert_refusal(result, reason_code, *question_fragments):
    assert result["status"] == "needs_clarification", result
    assert result["reason_code"] == reason_code, result
    assert result["question"].endswith("?"), result
    for fragment in question_fragments:
        assert fragment in result["question"], result


# ---------------------------------------------------------------- build

def test_simple_ring_builds_single_segment():
    r = build_revolved_ring(simple_ring())
    assert r["status"] == "buildable", r
    fg = r["feature_graph"]
    assert fg["source"] == "revolved_ring_section"
    assert fg["revolve_axis"] == "Z"
    assert fg["revolve_segments"] == [
        {"x0": 0.0, "x1": 20.0, "r_in": 20.0, "r_out": 30.0}]
    assert r["envelope"] == {"outer_diameter_mm": 60.0, "height_mm": 20.0}
    assert r["feature_count"] == 2
    assert r["segment_count"] == 1
    assert {b["role"] for b in r["bound_dimensions"]} == {
        "outer", "bore", "height"}
    assert all(c["status"] == "pass" for c in r["checks"])


def test_counterbore_stepped_ring():
    r = build_revolved_ring(payload(
        [dia("outer", 80), dia("bore", 50), dia("counterbore", 62)],
        [ax("height", 25), ax("counterbore_depth", 6, datum="bottom")]))
    assert r["status"] == "buildable", r
    assert r["feature_graph"]["revolve_segments"] == [
        {"x0": 0.0, "x1": 6.0, "r_in": 31.0, "r_out": 40.0},
        {"x0": 6.0, "x1": 25.0, "r_in": 25.0, "r_out": 40.0}]
    assert r["feature_count"] == 3
    assert all(c["status"] == "pass" for c in r["checks"])


def test_opening_remainder_depth_is_derived_not_invented():
    r = build_revolved_ring(payload(
        [dia("outer", 70), dia("bore", 52), dia("opening", 46)],
        [ax("height", 30), ax("bore_depth", 23, datum="top")]))
    assert r["status"] == "buildable", r
    assert r["feature_graph"]["revolve_segments"] == [
        {"x0": 0.0, "x1": 7.0, "r_in": 23.0, "r_out": 35.0},
        {"x0": 7.0, "x1": 30.0, "r_in": 26.0, "r_out": 35.0}]
    assert r["derived_dimensions"] == [
        {"role": "opening_depth", "value_mm": 7.0,
         "derivation": "height - bore_depth"}]
    # Derived depth is NOT passed off as a bound dimension.
    assert "opening_depth" not in {b["role"]
                                   for b in r["bound_dimensions"]}


def test_opening_step_into_through_bore():
    r = build_revolved_ring(payload(
        [dia("outer", 70), dia("bore", 52), dia("opening", 46)],
        [ax("height", 30), ax("opening_depth", 7, datum="bottom")]))
    assert r["status"] == "buildable", r
    segs = r["feature_graph"]["revolve_segments"]
    assert [(s["x0"], s["x1"], s["r_in"]) for s in segs] == [
        (0.0, 7.0, 23.0), (7.0, 30.0, 26.0)]


def test_groove_modeled_as_wider_inner_segment():
    r = build_revolved_ring(payload(
        [dia("outer", 60), dia("bore", 40), dia("groove", 44)],
        [ax("height", 20), ax("groove_width", 3),
         ax("groove_position", 8, datum="bottom")]))
    assert r["status"] == "buildable", r
    segs = r["feature_graph"]["revolve_segments"]
    assert [(s["x0"], s["x1"], s["r_in"]) for s in segs] == [
        (0.0, 8.0, 20.0), (8.0, 11.0, 22.0), (11.0, 20.0, 20.0)]
    assert r["feature_count"] == 3


def test_groove_position_from_top_datum_converts():
    r = build_revolved_ring(payload(
        [dia("outer", 60), dia("bore", 40), dia("groove", 44)],
        [ax("height", 20), ax("groove_width", 3),
         ax("groove_position", 9, datum="top")]))
    assert r["status"] == "buildable", r
    segs = r["feature_graph"]["revolve_segments"]
    # 9 from top to nearest edge => groove spans x=[8,11] from bottom.
    assert (segs[1]["x0"], segs[1]["x1"], segs[1]["r_in"]) == (8.0, 11.0, 22.0)
    assert all(c["status"] == "pass" for c in r["checks"])


def test_full_stepped_ring_with_groove_builds():
    r = build_revolved_ring(stepped_ring())
    assert r["status"] == "buildable", r
    segs = r["feature_graph"]["revolve_segments"]
    assert [(s["x0"], s["x1"], s["r_in"], s["r_out"]) for s in segs] == [
        (0.0, 7.0, 23.0, 35.0),
        (7.0, 15.0, 26.0, 35.0),
        (15.0, 17.2, 27.25, 35.0),
        (17.2, 26.0, 26.0, 35.0),
        (26.0, 30.0, 27.5, 35.0)]
    assert r["feature_count"] == 5
    assert r["envelope"] == {"outer_diameter_mm": 70.0, "height_mm": 30.0}
    assert all(c["status"] == "pass" for c in r["checks"]), r["checks"]
    # Every supplied explicit dimension is bound/consumed.
    assert len(r["bound_dimensions"]) == 10


def test_stepped_ring_builds_valid_solid_via_cad_engine():
    from app.schemas import ParametricModelSpec
    from app.services.cad_engine import build_solid_part

    r = build_revolved_ring(stepped_ring())
    assert r["status"] == "buildable", r
    spec = ParametricModelSpec(feature_graph=r["feature_graph"],
                               **r["spec_hint"])
    part, log = build_solid_part(spec)
    assert part.is_valid()
    assert len(list(part.solids())) == 1
    assert any(f["type"] == "revolve" for f in log)
    bb = part.bounding_box().size
    assert abs(bb.X - 70.0) < 0.1
    assert abs(bb.Y - 70.0) < 0.1
    assert abs(bb.Z - 30.0) < 0.1
    # Analytic volume of the stepped profile.
    expected = math.pi * sum(
        (s["r_out"] ** 2 - s["r_in"] ** 2) * (s["x1"] - s["x0"])
        for s in r["feature_graph"]["revolve_segments"])
    assert abs(part.volume - expected) / expected < 0.001


# -------------------------------------------------------------- refusals

def test_refuses_missing_height():
    r = build_revolved_ring(payload(
        [dia("outer", 60), dia("bore", 40)], []))
    assert_refusal(r, "missing_dimension", "height")


def test_refuses_bore_not_smaller_than_outer():
    r = build_revolved_ring(payload(
        [dia("outer", 40), dia("bore", 52)], [ax("height", 20)]))
    assert_refusal(r, "ordering_violation", "bore", "outer")


def test_refuses_duplicate_role_never_picks():
    r = build_revolved_ring(payload(
        [dia("outer", 60), dia("bore", 40), dia("bore", 42)],
        [ax("height", 20)]))
    assert_refusal(r, "duplicate_role", "bore")
    assert len(r["offending"]) == 2


def test_refuses_low_confidence_and_missing_confidence():
    r = build_revolved_ring(payload(
        [dia("outer", 60), dia("bore", 40, conf=0.79)],
        [ax("height", 20)]))
    assert_refusal(r, "low_confidence", "0.80")
    bad = simple_ring()
    del bad["axials"][0]["confidence"]
    r = build_revolved_ring(bad)
    assert_refusal(r, "low_confidence", "height")


def test_refuses_unconsumed_unknown_diameter_role():
    r = build_revolved_ring(payload(
        [dia("outer", 60), dia("bore", 40), dia("boss", 48)],
        [ax("height", 20)]))
    assert_refusal(r, "unconsumed_dimension", "boss")
    assert r["unconsumed"] == ["Ø48"]


def test_refuses_unconsumed_axial_without_its_diameter():
    r = build_revolved_ring(payload(
        [dia("outer", 60), dia("bore", 40)],
        [ax("height", 20), ax("groove_width", 2.2)]))
    assert_refusal(r, "unconsumed_dimension", "groove")


def test_refuses_counterbore_without_depth():
    r = build_revolved_ring(payload(
        [dia("outer", 70), dia("bore", 52), dia("counterbore", 55)],
        [ax("height", 30)]))
    assert_refusal(r, "missing_dimension", "counterbore", "depth")


def test_refuses_depth_without_datum():
    r = build_revolved_ring(payload(
        [dia("outer", 70), dia("bore", 52), dia("counterbore", 55)],
        [ax("height", 30), ax("counterbore_depth", 4)]))
    assert_refusal(r, "missing_datum", "top face or the bottom face")


def test_refuses_groove_without_diameter_or_datum():
    # Width + position bound, groove diameter not: unconsumed axials.
    r = build_revolved_ring(payload(
        [dia("outer", 70), dia("bore", 52)],
        [ax("height", 30), ax("groove_width", 2.2),
         ax("groove_position", 15, datum="bottom")]))
    assert_refusal(r, "unconsumed_dimension", "groove")
    # Diameter + width bound, position datum missing.
    r = build_revolved_ring(payload(
        [dia("outer", 70), dia("bore", 52), dia("groove", 54.5)],
        [ax("height", 30), ax("groove_width", 2.2),
         ax("groove_position", 15)]))
    assert_refusal(r, "missing_datum", "groove_position")


def test_refuses_bore_depth_leaving_unexplained_span():
    r = build_revolved_ring(payload(
        [dia("outer", 70), dia("bore", 52)],
        [ax("height", 30), ax("bore_depth", 23, datum="top")]))
    assert_refusal(r, "missing_dimension", "7", "remaining")


def test_refuses_opening_without_any_depth():
    r = build_revolved_ring(payload(
        [dia("outer", 70), dia("bore", 52), dia("opening", 46)],
        [ax("height", 30)]))
    assert_refusal(r, "missing_dimension", "opening", "how deep")


def test_refuses_bore_and_opening_depths_not_tiling_height():
    r = build_revolved_ring(payload(
        [dia("outer", 70), dia("bore", 52), dia("opening", 46)],
        [ax("height", 30), ax("bore_depth", 23, datum="top"),
         ax("opening_depth", 5, datum="bottom")]))
    assert_refusal(r, "ordering_violation", "do not add up")


def test_refuses_counterbore_not_between_bore_and_outer():
    for cb in (52, 70, 75):
        r = build_revolved_ring(payload(
            [dia("outer", 70), dia("bore", 52), dia("counterbore", cb)],
            [ax("height", 30), ax("counterbore_depth", 4, datum="top")]))
        assert_refusal(r, "ordering_violation", "counterbore")


def test_refuses_depth_exceeding_height():
    r = build_revolved_ring(payload(
        [dia("outer", 70), dia("bore", 52), dia("counterbore", 55)],
        [ax("height", 30), ax("counterbore_depth", 34, datum="top")]))
    assert_refusal(r, "ordering_violation", "exceeds the overall height")


def test_refuses_groove_crossing_step_or_reaching_face():
    # Groove span [5, 7.2] crosses the opening/bore step at x=7.
    p = stepped_ring()
    for item in p["axials"]:
        if item["role"] == "groove_position":
            item["value_mm"] = 5
    assert_refusal(build_revolved_ring(p), "ordering_violation", "groove")
    # Groove at the face is not an internal groove.
    r = build_revolved_ring(payload(
        [dia("outer", 60), dia("bore", 40), dia("groove", 44)],
        [ax("height", 20), ax("groove_width", 3),
         ax("groove_position", 0.5, datum="bottom")]))
    # span [0.5, 3.5] is inside the bore but within tol of the face
    # region boundary check is strict-inside: host requires
    # seg.x0 + tol < span.x0, 0.5 > 0.1 so this builds; use 0 instead.
    assert r["status"] == "buildable", r
    r = build_revolved_ring(payload(
        [dia("outer", 60), dia("bore", 40), dia("groove", 44)],
        [ax("height", 20), ax("groove_width", 3),
         ax("groove_position", 17, datum="bottom")]))
    assert_refusal(r, "ordering_violation", "groove")


def test_refuses_extra_concentric_circle():
    r = build_revolved_ring(payload(
        [dia("outer", 60), dia("bore", 40)], [ax("height", 20)],
        circles=3))
    assert_refusal(r, "unexplained_circle", "3 concentric circles")


def test_refuses_without_revolved_evidence():
    r = build_revolved_ring(payload(
        [dia("outer", 60), dia("bore", 40)], [ax("height", 20)],
        circles=1, section=False))
    assert_refusal(r, "insufficient_evidence", "axisymmetric")
    # Same dims with a section view, or 2 circles, do build.
    assert build_revolved_ring(payload(
        [dia("outer", 60), dia("bore", 40)], [ax("height", 20)],
        circles=0, section=True))["status"] == "buildable"
    assert build_revolved_ring(payload(
        [dia("outer", 60), dia("bore", 40)], [ax("height", 20)],
        circles=2, section=False))["status"] == "buildable"


def test_refuses_sliver_segment_that_builder_would_drop():
    r = build_revolved_ring(payload(
        [dia("outer", 80), dia("bore", 50), dia("counterbore", 62)],
        [ax("height", 25), ax("counterbore_depth", 0.04, datum="top")]))
    assert_refusal(r, "segment_too_thin", "dropped silently")


def test_refuses_malformed_payloads_without_raising():
    for bad in (None, [], "ring", {"diameters": "x"},
                {"diameters": [42], "axials": [], "evidence": {}},
                payload([dia("outer", -60), dia("bore", 40)],
                        [ax("height", 20)])):
        r = build_revolved_ring(bad)
        assert r["status"] == "needs_clarification", (bad, r)
        assert r["question"].endswith("?")


# ----------------------------------------------------------- verification

def test_verify_segments_detects_tampered_geometry():
    r = build_revolved_ring(stepped_ring())
    assert r["status"] == "buildable", r
    segs = [dict(s) for s in r["feature_graph"]["revolve_segments"]]
    segs[1]["r_in"] = 25.0  # bore Ø52 modeled as Ø50
    checks = verify_segments(segs, r["bound_dimensions"])
    # Ø52 still exists in another segment, so the failure must come
    # from the unexplained Ø50 segment diameter, not bore absence.
    unexplained = [c for c in checks
                   if c["name"] == "all_segment_diameters_bound"]
    assert unexplained and unexplained[0]["status"] == "fail"
    assert any(c["status"] == "fail" for c in checks)


def test_verify_segments_reports_each_bound_dimension():
    r = build_revolved_ring(stepped_ring())
    checks = verify_segments(r["feature_graph"]["revolve_segments"],
                             r["bound_dimensions"])
    bound_roles = {b["role"] for b in r["bound_dimensions"]}
    checked_roles = {c["role"] for c in checks}
    assert bound_roles <= checked_roles
    for c in checks:
        assert c["status"] == "pass", c
        assert c["tolerance_mm"] == 0.1
        if c["delta_mm"] is not None:
            assert c["delta_mm"] <= 0.1
