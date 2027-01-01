"""Phase 19: diameter/fit evidence routing + section labeling.

Synthetic/programmatic fixtures only.  Routing must feed the ring
candidate under the same gates (section + >=3 diameters), never
mutate originals, and never route ambiguous patterns.
"""
from app.services.blind_reconstructor import _revolved_ring_candidate
from app.services.diameter_evidence import (
    parse_diameter_callout, route_diameter_evidence,
    section_view_evidence)


def test_parse_fit_and_glyph_callouts():
    assert parse_diameter_callout("175 h7")["value"] == 175.0
    assert parse_diameter_callout("101 H7")["fit"] == "H7"
    assert parse_diameter_callout("Ø52H7")["value"] == 52.0
    assert parse_diameter_callout("6 h8 - 0.018")["value"] == 6.0
    assert parse_diameter_callout("Ø70-0.1")["value"] == 70.0
    assert parse_diameter_callout("ø 25.5")["value"] == 25.5


def test_parse_rejects_ambiguous():
    for txt in ("25", "25 - 0.025", "H8 + 0.018", "M12", "R5",
                "6X 160", "25 mm", "94 PITCH CIRCLE DIAMETER", ""):
        assert parse_diameter_callout(txt) is None, txt


def test_route_bound_fit_callouts():
    dims = [{"kind": "height", "value": 20.0, "raw_text": "20",
             "confidence": 0.98}]
    bound = [
        {"text": "175 h7", "kind": "fit_dimension", "value_mm": 175.0,
         "diameter_mm": 175.0, "fit": "h7", "consumed": False},
        {"text": "101 H7", "kind": "fit_dimension", "value_mm": 101.0,
         "diameter_mm": 101.0, "fit": "H7", "consumed": False},
        {"text": "28", "kind": "diameter_dimension", "value_mm": 28.0,
         "diameter_mm": 28.0, "quantity": 1, "consumed": False},
        # consumed + pattern + fragment must not route
        {"text": "50", "kind": "diameter_dimension", "value_mm": 50.0,
         "diameter_mm": 50.0, "consumed": True},
        {"text": "4X 9", "kind": "diameter_dimension", "value_mm": 9.0,
         "diameter_mm": 9.0, "quantity": 4, "consumed": False},
        {"text": "9", "kind": "dimension_fragment", "value_mm": 9.0,
         "consumed": False},
    ]
    evidence, record = route_diameter_evidence(dims, bound, [])
    dias = sorted(d["value"] for d in evidence
                  if d["kind"] == "diameter")
    assert dias == [28.0, 101.0, 175.0]
    assert len(record) == 3
    assert dims[0]["kind"] == "height"  # originals untouched


def test_route_dim_raw_fit_and_unclassified():
    dims = [{"kind": "length", "value": 52.0, "raw_text": "Ø52H7",
             "confidence": 0.98},
            {"kind": "length", "value": 999.0, "raw_text": "Ø52H7",
             "confidence": 0.98}]  # value disagrees: ambiguous
    unclass = [{"text": "70 h6"}, {"text": "25 - 0.025"}]
    evidence, record = route_diameter_evidence(dims, [], unclass)
    dias = sorted(d["value"] for d in evidence
                  if d["kind"] == "diameter")
    assert dias == [52.0, 70.0]


def test_ring_candidate_fires_on_routed_evidence():
    # Extractable-text pattern: fit callouts bound, axial dims plain.
    dims = [{"kind": "height", "value": v, "raw_text": str(v),
             "confidence": 0.98} for v in (30.0, 23.0, 15.0)]
    bound = [{"text": t, "kind": "fit_dimension", "value_mm": v,
              "diameter_mm": v, "fit": f, "consumed": False}
             for t, v, f in (("70 h6", 70.0, "h6"),
                             ("52 H7", 52.0, "H7"),
                             ("46 H8", 46.0, "H8"))]
    assert _revolved_ring_candidate(dims, ["section"]) is None
    evidence, _ = route_diameter_evidence(dims, bound, [])
    cand = _revolved_ring_candidate(evidence, ["section"])
    assert cand is not None
    # Ordering fallback has datum=None: builder asks, never guesses.
    assert cand["status"] == "needs_clarification"


def test_ring_candidate_still_needs_section_and_three():
    bound = [{"text": t, "kind": "fit_dimension", "value_mm": v,
              "diameter_mm": v, "consumed": False}
             for t, v in (("70 h6", 70.0), ("52 H7", 52.0))]
    evidence, _ = route_diameter_evidence([], bound, [])
    assert _revolved_ring_candidate(evidence, ["section"]) is None
    bound.append({"text": "46 H8", "kind": "fit_dimension",
                  "value_mm": 46.0, "diameter_mm": 46.0,
                  "consumed": False})
    evidence, _ = route_diameter_evidence([], bound, [])
    assert _revolved_ring_candidate(evidence, ["front"]) is None


def test_limit_dim_routing_needs_section_and_fit_context():
    unclass = [{"text": "25 - 0.025"}, {"text": "H8 + 0.018"}]
    ev, _ = route_diameter_evidence([], [], unclass,
                                    has_section_view=False)
    assert not [d for d in ev if d["kind"] == "diameter"]
    ev, rec = route_diameter_evidence([], [], unclass,
                                      has_section_view=True)
    assert [d["value"] for d in ev if d["kind"] == "diameter"] == [25.0]
    # No fit context: limit dim alone stays ambiguous.
    ev, _ = route_diameter_evidence(
        [], [], [{"text": "25 - 0.025"}], has_section_view=True)
    assert not [d for d in ev if d["kind"] == "diameter"]


def test_section_labeling_half_section_and_dedupe():
    views, bounds, record = section_view_evidence(
        ["front"], {"front": {"x": 0, "y": 0, "w": 10, "h": 5}},
        ["Single front elevation read as a half-section: confirm"],
        [])
    assert views == ["front", "section"]
    assert bounds["section"] == bounds["front"]

    views, bounds, _ = section_view_evidence(
        ["detail", "side", "front", "top"] + ["detail"] * 9,
        {"front": {"x": 0, "y": 0, "w": 10, "h": 5}}, [], [])
    assert views == ["detail", "side", "front", "top"]

    views, bounds, _ = section_view_evidence(
        ["top", "front", "section", "section"],
        {"front": {"x": 1, "y": 2, "w": 10, "h": 5}}, [], [])
    assert views == ["top", "front", "section"]
    assert bounds["section"]["x"] == 1


def test_section_labeling_marker_requires_single_elevation():
    views, _, _ = section_view_evidence(
        ["front"], {"front": {"x": 0, "y": 0, "w": 10, "h": 5}},
        [], ["SECTION A-A"])
    assert "section" in views
    views, _, _ = section_view_evidence(
        ["front", "side"], {}, [], ["SECTION A-A"])
    assert "section" not in views  # ambiguous which elevation
    views, _, _ = section_view_evidence(["front"], {}, [], ["DETAIL B"])
    assert "section" not in views
