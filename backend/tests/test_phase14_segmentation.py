"""Phase 14 worker C: profile/view segmentation + elevation pairing.

Generic mechanisms under test (no per-part/vendor hacks):
- dash-pattern classification (center/phantom = annotation, hidden =
  geometry) and center-stroke stripping from view profiles;
- profile gap bridging that only closes where endpoints truly meet
  (snap / collinear dash merge / collinear leaf bridge, no invented
  corners, no arc-tessellation collapse);
- catalog-crop handling: off-page neighbour geometry/text clipped,
  item-weighted stroke threshold (annotation curves cannot outvote
  geometry), scale-aware substantive-view bar, Otsu pollution guard;
- closed projection-aligned views never merge as "section halves";
- dual-unit stacked/slash dimension pairing (mm primary) and
  primary-unit resolution when units are not explicit;
- hatch/section + isometric-vs-plan evidence fields.
"""
from pathlib import Path

import pytest

from app.services.profile_extractor import bridge_profile_gaps
from app.services.sheet_segmenter import (
    _dash_kind,
    _dual_unit_dims,
    segment_pdf_sheet,
)

REPO = Path(__file__).resolve().parents[2]
FAIR2 = REPO / "benchmark" / "real" / "fair2-heldout-drawings" / "drawings"


def _fair2(name):
    p = FAIR2 / name
    if not p.exists():
        pytest.skip(f"{name} not present")
    return segment_pdf_sheet(p)


def _by_type(sheet):
    out = {}
    for v in sheet["views"]:
        out.setdefault(v["view_type"], []).append(v)
    return out


# ---- dash classification -------------------------------------------------

def test_dash_kind_center_hidden_solid():
    assert _dash_kind("[ 17.111 .85555 .85555 .85555 ] 0") == "center"
    assert _dash_kind("[ 8.1 1.62 1.62 1.62 ] 0") == "center"
    assert _dash_kind("[ 36.004 18.002 ] 0") == "center"
    assert _dash_kind("[ 3.6 1.8 ] -.23") == "hidden"
    assert _dash_kind("[ 1.425 .712 ] 0") == "hidden"
    assert _dash_kind("[] 0") == "solid"
    assert _dash_kind(None) == "solid"


# ---- profile gap bridging --------------------------------------------------

def test_bridge_collinear_dash_gap_closes_rectangle():
    # Rectangle whose top edge is a dashed stroke (two items, 0.9 pt gap).
    segs = [(0, 0, 100, 0), (100, 0, 100, 50), (100, 50, 55, 50),
            (54.1, 50, 0, 50), (0, 50, 0, 0)]
    out, counts = bridge_profile_gaps(segs, 100, 50)
    assert counts["collinear_merged"] >= 1
    assert any(abs(s[1] - 50) < 0.01 and abs(s[3] - 50) < 0.01
               and abs(abs(s[2] - s[0]) - 100) < 0.01 for s in out)


def test_bridge_never_invents_corner():
    # Open corner: leaves are perpendicular, gap must stay open.
    segs = [(0, 0, 100, 0), (100, 0, 100, 40), (90, 50, 0, 50),
            (0, 50, 0, 0)]
    out, counts = bridge_profile_gaps(segs, 100, 50)
    assert counts["bridged"] == 0
    assert len(out) == 4


def test_bridge_snap_only_within_tolerance():
    segs = [(0, 0, 50, 0), (50.1, 0.1, 50.1, 50), (50.1, 50, 0, 50),
            (0, 50, 0, 0)]
    out, counts = bridge_profile_gaps(segs, 50, 50)
    assert counts["snapped"] >= 1
    # Far-apart endpoints are not snapped together.
    segs2 = [(0, 0, 50, 0), (54, 0, 54, 50), (54, 50, 0, 50), (0, 50, 0, 0)]
    _, counts2 = bridge_profile_gaps(segs2, 54, 50)
    assert counts2["snapped"] == 0


def test_bridge_does_not_collapse_arc_tessellation():
    import math
    # Dense tessellated circle: chaining snap must not collapse it.
    pts = [(50 + 40 * math.cos(2 * math.pi * i / 72),
            50 + 40 * math.sin(2 * math.pi * i / 72)) for i in range(72)]
    segs = [(pts[i][0], pts[i][1], pts[(i + 1) % 72][0],
             pts[(i + 1) % 72][1]) for i in range(72)]
    out, _ = bridge_profile_gaps(segs, 100, 100)
    xs = [s[0] for s in out] + [s[2] for s in out]
    assert max(xs) - min(xs) > 75.0
    assert len(out) >= 60


# ---- dual-unit dimensions --------------------------------------------------

def test_dual_unit_slash_and_stacked():
    words = [(0, 0, 30, 10, '47/1.85"'), (0, 20, 30, 30, '2.4"/61'),
             (0, 40, 20, 50, "25.4"), (22, 40, 42, 50, '1.00"'),
             (0, 60, 20, 70, "68.5"), (0, 71, 24, 81, "(2.70)")]
    dims = _dual_unit_dims(words)
    by_mm = {d["mm"]: d for d in dims}
    assert by_mm[47.0]["primary"] == "mm"
    assert by_mm[61.0]["primary"] == "in"
    assert by_mm[25.4]["inch"] == pytest.approx(1.0)
    assert by_mm[68.5]["inch"] == pytest.approx(2.70)


def test_dual_unit_rejects_unmarked_coincidence():
    # Plain neighbouring numbers with ratio ~25.4 but no inch mark or
    # parentheses are not dual dims.
    words = [(0, 0, 20, 10, "50.8"), (22, 0, 32, 10, "2")]
    assert _dual_unit_dims(words) == []
    # Inconsistent values never pair even with a mark.
    words = [(0, 0, 20, 10, "50"), (22, 0, 42, 10, '1.00"')]
    assert _dual_unit_dims(words) == []


# ---- catalog-crop sheets (fair2 C-series layouts) --------------------------

def test_catalog_crop_three_views_mm_primary():
    # Small crop, few thick outlines vs hundreds of thin dims: the
    # annotation class must not become "geometry" (one merged blob),
    # off-page neighbour views must not appear, mm is primary.
    sheet = _fair2("FAIR2_C05.pdf")
    by = _by_type(sheet)
    assert {"front", "side", "top"} <= set(by)
    assert sheet["units"] == "mm" and sheet["units_explicit"]
    assert len(sheet["dual_unit_dims"]) >= 8
    assert all(d["primary"] == "mm" for d in sheet["dual_unit_dims"])
    front, side, top = by["front"][0], by["side"][0], by["top"][0]
    assert abs(front["h"] - side["h"]) <= 0.08 * front["h"]
    assert abs(top["w"] - front["w"]) <= 0.08 * top["w"]
    for v in sheet["views"]:
        assert v["bbox"][2] <= sheet["page_width_pt"] + 2
        assert v["bbox"][3] <= sheet["page_height_pt"] + 2


def test_closed_aligned_views_not_merged_as_section_halves():
    # Front + side of a bent bracket: equal height, side by side, each
    # a closed profile. They are two views, not one section.
    sheet = _fair2("FAIR2_C06.pdf")
    by = _by_type(sheet)
    assert {"front", "side", "top"} <= set(by)
    assert "section" not in by
    assert abs(by["front"][0]["h"] - by["side"][0]["h"]) <= 1.0
    assert sheet["units"] == "mm"


def test_diagonal_plan_profile_not_isometric():
    # Torque-arm style plan: long diagonal edges + circles + aligned
    # edge-on strip. Plan evidence must win over diagonal fraction.
    sheet = _fair2("FAIR2_C03.pdf")
    by = _by_type(sheet)
    top = by["top"][0]
    assert top["diag_length_frac"] >= 0.4
    assert top["plan_profile_likely"] is True
    assert top["isometric_suspect"] is False
    assert top["best_pair_score"] >= 0.9
    side = by["side"][0]
    assert side["is_elevation"] is True
    assert abs(side["h"] - top["h"]) <= 0.08 * top["h"]


def test_section_view_is_elevation_companion():
    # Explicit section aligned with the circular face view is the
    # elevation evidence (thickness/steps), hatched.
    sheet = _fair2("FAIR2_A03.pdf")
    by = _by_type(sheet)
    section = by["section"][0]
    assert section["has_hatching"] is True
    assert section["is_elevation"] is True
    assert section["best_pair_score"] >= 0.9


def test_single_view_plate_units_mm():
    sheet = _fair2("FAIR2_C07.pdf")
    assert sheet["units"] == "mm" and sheet["units_explicit"]
    assert len(sheet["dual_unit_dims"]) >= 5
    assert len(sheet["views"]) == 1
