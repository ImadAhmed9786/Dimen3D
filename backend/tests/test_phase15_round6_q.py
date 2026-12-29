"""Phase 15 round 6 worker Q — fair1 regression restore (FAIR_03/18).

Two generic Phase 15 round-1 regressions, both fixed in
vector_pdf_reconstructor only:

1. Dual-unit scale correction counted same-sheet bound dims (fit /
   quantity / tolerance nominals, now carrying value_mm) as dual-unit
   partner evidence.  On a correctly parsed mm sheet whose fit and
   quantity nominals match its linear labels, that "corrected" the
   scale by 25.4x (clevis Ø8x29 became a 203x736 plate).  Only
   genuine dual-unit partners count now: dual_unit_dimension records
   or explicit-unit/depth records stated in the other unit.

2. Stepped wing plate: profile extraction now returns the full
   footprint (with slot notches) instead of the raised boss face, and
   generic-plate thickness evidences the front-extent total instead
   of the base level, so the builder's boss-profile/base-thickness
   gates rejected it and a flat plate was built without the
   counterbored slots.  The builder now also accepts the footprint
   profile when boss edge lines span the top view at the front
   elevation's boss span, and derives base/total from the elevation
   levels (caller thickness must match one of them).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.vector_pdf_reconstructor import (
    _correct_dual_unit_scale,
    _try_build_stepped_wing_plate,
    reconstruct_cad_vector_pdf,
)

REPO = Path(__file__).resolve().parents[2]
FAIR = REPO / "benchmark" / "real" / "fair-heldout-drawings" / "drawings"


def _fair(prefix):
    hits = sorted(FAIR.glob(prefix + "*.pdf"))
    if not hits:
        pytest.skip(f"{prefix} sheet not present")
    return hits[0]


# ---- dual-unit scale correction evidence -------------------------------

def _parsed(unit, raws, mm_per_pt=0.12):
    return {
        "unit_used": unit, "mm_per_pt": mm_per_pt,
        "linear_dims": [
            {"raw_text": str(r), "value_raw": r,
             "value_mm": r * 25.4 if unit == "in" else r}
            for r in raws],
        "leader_callouts": [], "issues": [],
    }


def test_mm_sheet_fit_quantity_nominals_do_not_trigger_correction():
    # Correctly parsed mm sheet: fit/quantity bound nominals equal the
    # linear labels — that is agreement, not a unit swap.
    parsed = _parsed("mm", [8.0, 4.0, 4.0, 16.0, 24.0, 29.0, 0.5, 8.0, 6.0])
    bound = [
        {"kind": "quantity_dimension", "value_mm": 16.0,
         "nominal": 16.0, "unit": "mm"},
        {"kind": "fit_dimension", "value_mm": 8.0,
         "nominal": 8.0, "unit": "mm"},
        {"kind": "fit_callout"},
        {"kind": "fit_dimension", "value_mm": 4.0,
         "nominal": 4.0, "unit": "mm"},
        {"kind": "tolerance_dimension", "value_mm": 8.0,
         "nominal": 8.0, "unit": "mm"},
    ]
    assert _correct_dual_unit_scale(parsed, bound) is None
    assert parsed["mm_per_pt"] == pytest.approx(0.12)
    assert parsed["unit_used"] == "mm"


def test_same_unit_explicit_partners_do_not_trigger_correction():
    parsed = _parsed("mm", [50.0, 30.0])
    bound = [
        {"kind": "explicit_unit_dimension", "value_mm": 50.0,
         "nominal": 50.0, "unit": "mm"},
        {"kind": "explicit_unit_dimension", "value_mm": 30.0,
         "nominal": 30.0, "unit": "mm"},
    ]
    assert _correct_dual_unit_scale(parsed, bound) is None


def test_explicit_inch_partners_correct_mm_misparse():
    # Labels are really inches (2, 3) but were consumed as mm; the
    # bound explicit-inch partners prove it.
    parsed = _parsed("mm", [2.0, 3.0])
    bound = [
        {"kind": "explicit_unit_dimension", "value_mm": 50.8,
         "nominal": 2.0, "unit": "in"},
        {"kind": "depth_callout", "value_mm": 76.2,
         "nominal": 3.0, "unit": "in"},
    ]
    corr = _correct_dual_unit_scale(parsed, bound)
    assert corr and corr["from_unit"] == "mm"
    assert parsed["unit_used"] == "in"
    assert parsed["mm_per_pt"] == pytest.approx(0.12 * 25.4)
    assert [d["value_mm"] for d in parsed["linear_dims"]] == \
        pytest.approx([50.8, 76.2])


def test_explicit_mm_partners_correct_inch_misparse():
    # Labels are really mm (50, 30) but were consumed as inches.
    parsed = _parsed("in", [50.0, 30.0], mm_per_pt=3.0)
    bound = [
        {"kind": "explicit_unit_dimension", "value_mm": 50.0,
         "nominal": 50.0, "unit": "mm"},
        {"kind": "explicit_unit_dimension", "value_mm": 30.0,
         "nominal": 30.0, "unit": "mm"},
    ]
    corr = _correct_dual_unit_scale(parsed, bound)
    assert corr and corr["from_unit"] == "in"
    assert parsed["unit_used"] == "mm"
    assert parsed["mm_per_pt"] == pytest.approx(3.0 / 25.4)
    assert [d["value_mm"] for d in parsed["linear_dims"]] == \
        pytest.approx([50.0, 30.0])


# ---- stepped wing plate, footprint-profile shape -----------------------
#
# Synthetic geometry (mm_per_pt = 1): footprint 120x70, raised boss
# x 25..95 spanning the width, base 6 / total 12, counterbored open
# slots in both wings (inner width 7, counterbore width 14) at
# cy 20 and 50, DEEP depth callout 3.0mm.

def _front_view():
    # Stepped elevation outline, PDF coords (y down): bbox 120x12,
    # boss top at y=0, wing level y=6, bottom y=12.
    pts = [(0, 12), (120, 12), (120, 6), (95, 6), (95, 0), (25, 0),
           (25, 6), (0, 6)]
    segs = [(pts[i][0], pts[i][1], pts[(i + 1) % len(pts)][0],
             pts[(i + 1) % len(pts)][1]) for i in range(len(pts))]
    return {"view_type": "front", "bbox": [0, 0, 120, 12],
            "w": 120.0, "h": 12.0, "segs": segs, "circles": []}


def _wing_raw_segs(boss_edges=True):
    segs = []
    if boss_edges:
        segs += [(25.0, 0.0, 25.0, 70.0), (95.0, 0.0, 95.0, 70.0)]
    for cy in (20.0, 50.0):
        for dy in (-7.0, -3.5, 3.5, 7.0):  # counterbore + slot walls
            segs.append((0.0, cy + dy, 18.0, cy + dy))
            segs.append((102.0, cy + dy, 120.0, cy + dy))
    return segs


def _stepped_inputs(profile, base_thickness):
    view = {"view_type": "top", "bbox": [0, 0, 120, 70],
            "w": 120.0, "h": 70.0, "segs": [], "circles": []}
    views = {"top": view, "front": _front_view()}
    parsed = {
        "linear_dims": [{"value_mm": v} for v in (120.0, 70.0, 12.0, 6.0)],
        "remaining_callouts": [
            {"text": "COUNTERBORED SLOT"}, {"text": "3.0mm"},
            {"text": "[0.12in] DEEP"}],
    }
    holes = [{"cx": 60.0 - profile["origin"][0], "cy": 35.0,
              "diameter": 5.0, "dias": [5.0]}]
    return view, views, parsed, holes, base_thickness


def test_stepped_wing_footprint_profile_total_thickness():
    profile = {"origin": (0.0, 0.0), "length": 120.0, "width": 70.0,
               "polygon": [(0, 0), (120, 0), (120, 70), (0, 70)],
               "raw_segs": _wing_raw_segs()}
    # Caller thickness evidences the total (front extent), not base.
    view, views, parsed, holes, _ = _stepped_inputs(profile, 12.0)
    built = _try_build_stepped_wing_plate(
        view, profile, holes, views, parsed, 1.0, "third_angle",
        12.0, [])
    assert built is not None
    (spec, _meta), _notes = built
    assert (spec.length, spec.width, spec.height) == (120.0, 70.0, 6.0)
    assert spec.feature_graph["total_height_mm"] == pytest.approx(12.0)
    slot_ops = [o.id for o in spec.operations if o.id.startswith("slot_")]
    assert len(slot_ops) == 8  # 4 slots + 4 counterbore slots


def test_stepped_wing_boss_profile_base_thickness_still_builds():
    profile = {"origin": (25.0, 0.0), "length": 70.0, "width": 70.0,
               "polygon": [(0, 0), (70, 0), (70, 70), (0, 70)],
               "raw_segs": _wing_raw_segs()}
    view, views, parsed, holes, _ = _stepped_inputs(profile, 6.0)
    built = _try_build_stepped_wing_plate(
        view, profile, holes, views, parsed, 1.0, "third_angle",
        6.0, [])
    assert built is not None
    (spec, _meta), _notes = built
    assert (spec.length, spec.width, spec.height) == (120.0, 70.0, 6.0)
    assert spec.feature_graph["total_height_mm"] == pytest.approx(12.0)


def test_stepped_wing_footprint_without_boss_edges_rejected():
    profile = {"origin": (0.0, 0.0), "length": 120.0, "width": 70.0,
               "polygon": [(0, 0), (120, 0), (120, 70), (0, 70)],
               "raw_segs": _wing_raw_segs(boss_edges=False)}
    view, views, parsed, holes, _ = _stepped_inputs(profile, 12.0)
    assert _try_build_stepped_wing_plate(
        view, profile, holes, views, parsed, 1.0, "third_angle",
        12.0, []) is None


def test_stepped_wing_unrelated_thickness_rejected():
    profile = {"origin": (0.0, 0.0), "length": 120.0, "width": 70.0,
               "polygon": [(0, 0), (120, 0), (120, 70), (0, 70)],
               "raw_segs": _wing_raw_segs()}
    view, views, parsed, holes, _ = _stepped_inputs(profile, 9.0)
    assert _try_build_stepped_wing_plate(
        view, profile, holes, views, parsed, 1.0, "third_angle",
        9.0, []) is None


# ---- real sheets ---------------------------------------------------------

def test_fair03_stepped_wing_restored():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_03"), prep={})
    spec = res["spec"]
    assert spec is not None
    assert (spec.length, spec.width) == (108.0, 61.0)
    assert spec.feature_graph["total_height_mm"] == pytest.approx(10.2)
    assert spec.height == pytest.approx(5.1)
    slot_ops = [o.id for o in spec.operations if o.id.startswith("slot_")]
    assert len(slot_ops) == 8
    assert res["missing_info"] == []
    assert all(b["consumed"] for b in res["bound_callouts"])
    assert res["sheet_summary"]["dual_unit_correction"] is None


def test_fair18_clevis_scale_not_inflated():
    res = reconstruct_cad_vector_pdf(_fair("FAIR_18"), prep={})
    spec = res["spec"]
    assert spec is not None
    assert (spec.length, spec.width, spec.height) == (8.0, 8.0, 29.0)
    assert res["missing_info"] == []
    assert all(b["consumed"] for b in res["bound_callouts"])
    assert res["sheet_summary"]["dual_unit_correction"] is None
