"""Phase 14 round4 worker L — catalog bracket/plate builders.

Thin-stroke hole/slot recovery (catalog exports draw outlines thin),
exact L-bracket legs/thickness with R-callout bend evidence,
multi-bend sheet profile extrusion with flange wings, single-view
plate with precise thickness question, 45° angled face on a revolved
adapter, and section-elevation step/thread depth evidence.
Individual fair sheets when present; gates unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.vector_pdf_reconstructor import (  # noqa: E402
    _profile_slice_intervals,
    _reconcile_bound_callouts,
    _section_bore_steps,
    reconstruct_cad_vector_pdf,
)

REPO = Path(__file__).resolve().parents[2]
FAIR2 = REPO / "benchmark" / "real" / "fair2-heldout-drawings" / "drawings"
FAIR1 = REPO / "benchmark" / "real" / "fair-heldout-drawings" / "drawings"
PREP = {"preview_width_px": 1584, "preview_height_px": 1224}

_CACHE: dict = {}


def _sheet(folder: Path, name: str):
    fp = folder / name
    if not fp.exists():
        pytest.skip(f"{name} not present")
    if name not in _CACHE:
        _CACHE[name] = reconstruct_cad_vector_pdf(fp, prep=PREP)
    return _CACHE[name]


def test_profile_slice_intervals():
    poly = [(0, 0), (20, 0), (20, 3), (10, 3), (10, 30), (0, 30)]
    assert _profile_slice_intervals(poly, 0, 5) == [(0.0, 30.0)]
    assert _profile_slice_intervals(poly, 0, 15) == [(0.0, 3.0)]
    assert _profile_slice_intervals(poly, 1, 10) == [(0.0, 10.0)]


def test_stock_callout_consumed_only_by_thickness():
    bound = [{"text": "t = 2.0", "kind": "stock_callout"}]
    feats = [{"id": "outer_envelope", "feature_type": "outer_envelope",
              "params": {"thickness_mm": 2.0, "length_mm": 29.0}}]
    annotated, blocking = _reconcile_bound_callouts(bound, None, feats)
    assert annotated[0]["consumed"] is True and blocking == []
    feats[0]["params"] = {"length_mm": 2.0}
    annotated, blocking = _reconcile_bound_callouts(bound, None, feats)
    assert annotated[0]["consumed"] is False and blocking


def test_section_bore_steps_depth_from_walls_and_floor():
    # Elevation 19 wide (thickness) x 42 tall; bore walls at
    # centre 25.4 ± 11.75 spanning x 0.3..2.0, floor at x=2.0.
    segs_pt = []
    def seg(x1, y1, x2, y2):  # mm -> pt at 1 mm/pt, y down from 42
        segs_pt.append((x1, 42 - y1, x2, 42 - y2))
    seg(0.3, 13.65, 2.0, 13.65)
    seg(0.3, 37.15, 2.0, 37.15)
    seg(2.0, 12.0, 2.0, 13.65)
    seg(2.0, 37.15, 2.0, 38.8)
    view = {"bbox": [0, 0, 19, 42], "w": 19, "h": 42, "segs": segs_pt}
    steps = _section_bore_steps(
        {"cx": 26.8, "cy": 25.4}, "top", {"section": view}, 1.0, 19.0,
        [23.5], profile_length=53.5, profile_width=42.0)
    assert len(steps) == 1
    assert steps[0]["depth_mm"] == pytest.approx(2.0, abs=0.05)
    # No floor segment -> no evidence.
    view["segs"] = segs_pt[:2]
    assert _section_bore_steps(
        {"cx": 26.8, "cy": 25.4}, "top", {"section": view}, 1.0, 19.0,
        [23.5], profile_length=53.5, profile_width=42.0) == []


def test_fair2_18_l_bracket_exact_bend_and_bound():
    r = _sheet(FAIR2, "FAIR2_C05.pdf")
    fg = r["spec"].feature_graph
    assert fg["source"] == "vector_pdf_generic_l_bracket"
    assert fg["envelope_mm"] == pytest.approx([29.0, 16.5, 46.5], abs=0.05)
    assert fg["thickness_mm"] == 2.0
    assert not any("Bend radius" in m for m in r["missing_info"])
    bound = {b["text"]: b for b in r["bound_callouts"]}
    for text in ("2", "4", "t = 2.0", "3.5"):
        assert bound[text]["consumed"] is True, text
    # Arc-slot position dims remain honestly blocking.
    assert bound["25.4"]["consumed"] is False
    assert r["missing_info"]


def test_fair2_19_bent_profile_bracket_builds():
    r = _sheet(FAIR2, "FAIR2_C06.pdf")
    spec = r["spec"]
    assert spec is not None
    fg = spec.feature_graph
    assert fg["source"] == "vector_pdf_bent_profile_bracket"
    assert fg["envelope_mm"] == pytest.approx([43.0, 40.9, 79.0], abs=0.05)
    assert fg["thickness_mm"] == 3.0
    ids = [op.id for op in spec.operations]
    assert sum(i.startswith("front_hole_") for i in ids) == 2
    assert sum(i.startswith("top_slot_") for i in ids) == 2
    assert sum(i.startswith("flange_wing_") for i in ids) >= 2
    bound = {b["text"]: b for b in r["bound_callouts"]}
    assert bound["3.5"]["consumed"] is True
    assert bound["30"]["consumed"] is True
    # Only the merged arc-slot fragment remains unclassified.
    assert [u["text"] for u in r["unclassified_callouts"]] == ["6.4 (R) 6.8"]
    assert r["missing_info"]


def test_fair2_20_single_view_plate_thickness_question():
    r = _sheet(FAIR2, "FAIR2_C07.pdf")
    spec = r["spec"]
    assert spec is not None
    assert (spec.length, spec.width) == (51.2, 61.0)
    assert spec.feature_graph["thickness_undetermined"] is True
    ids = [op.id for op in spec.operations]
    assert ids == ["hole_1", "hole_2"]
    assert any("Plate thickness not determined" in m
               and "confirm plate thickness" in m
               for m in r["missing_info"])
    bound = {b["text"]: b for b in r["bound_callouts"]}
    assert bound["40"]["consumed"] is True  # hole spacing
    assert bound["25.6"]["consumed"] is True  # centre position


def test_fair2_02_angled_face_and_chamfer_circle():
    r = _sheet(FAIR2, "FAIR2_A02.pdf")
    fg = r["spec"].feature_graph
    assert fg["angled_face"]["angle_deg"] == 45.0
    assert fg["angled_face"]["plane_offset_mm"] == pytest.approx(5.95, abs=0.1)
    assert 11.699 in fg["concentric_edge_circles_assigned_mm"]
    assert [op.id for op in r["spec"].operations] == ["angled_face_cut"]
    assert not any("Angle callout" in m for m in r["missing_info"])
    assert not any("Concentric circle" in m for m in r["missing_info"])


def test_fair2_04_step_and_thread_depth_determined():
    r = _sheet(FAIR2, "FAIR2_A04.pdf")
    text = " ".join(r["missing_info"])
    assert "step depth 2.011 mm" in text
    assert "which plate face it opens on is not determined" in text
    assert "bore segment 16.001 mm deep" in text
    assert "confirm thread form and face side" in text


@pytest.mark.parametrize("name", [
    "FAIR_06_fairb01_am0089_flanged_oillite_bushing.pdf",
    "FAIR_13_lulzbot_x-end-plate_PP-FP0031.pdf",
    "FAIR_14_lulzbot_frame-connector-gusset_v2.0.pdf",
    "FAIR_17_thorlabs_cage-plate_CP02-M.pdf",
])
def test_fair1_spot_checks(name):
    r = _sheet(FAIR1, name)
    assert r["spec"] is not None
