"""Phase 14 round3 worker I — drawing-axis orientation + YZ plates.

Builders construct in a canonical local frame; the labeled views may
be rotated relative to it (front = L elevation, plate face = side,
cast wall face = top).  These tests pin the generic axis-permutation
reorientation so CHECK_A/B/C compare each labeled crop with the
projection that actually depicts it, the YZ/XZ profile-plane plate
hook, cast-bracket base slots + wall threaded holes, and the
end-view coupling path.  Individual fair sheets when present.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.vector_pdf_reconstructor import (  # noqa: E402
    _axis_signs,
    _build_pdf_view_bounds_map,
    _choose_axis_perm,
    _profile_plane_frame,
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


def _det(perm, signs):
    m = [[0.0] * 3 for _ in range(3)]
    for local, drawing in enumerate(perm):
        m[drawing][local] = float(signs[local])
    return round(
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def test_axis_perm_matches_labeled_views():
    # Bent bracket local (width, leg_h, leg_v): horizontal leg face
    # labeled top, vertical leg face side, elevation front.
    perm = _choose_axis_perm(
        [("top", (0, 1)), ("side", (0, 2)), ("front", (1, 2))],
        prefer_up_axis=2)
    assert perm == (1, 0, 2)  # width->Y, leg_h->X, leg_v->Z
    # Corner bracket local (leg_a, width, leg_b), L profile side.
    perm = _choose_axis_perm(
        [("side", (0, 2)), ("front", (1, 2)), ("top", (0, 1))],
        prefer_up_axis=2)
    assert perm == (1, 0, 2)
    # Identity when labels already match the canonical frame.
    perm = _choose_axis_perm(
        [("front", (0, 2)), ("side", (1, 2)), ("top", (0, 1))],
        prefer_up_axis=2)
    assert perm == (0, 1, 2)


def test_axis_signs_always_proper_rotation():
    for perm in itertools.permutations(range(3)):
        for desired in ({0: 1}, {0: -1, 1: 1}, {1: -1, 2: -1}, {}):
            signs = _axis_signs(perm, desired)
            assert _det(perm, signs) == 1
            for axis, sign in desired.items():
                assert signs[axis] == sign


def test_profile_plane_frame_yz_and_xz():
    # Plate face (u, v) = local (0, 1) on drawing YZ, normal on X.
    plane, uv, _ = _profile_plane_frame(
        (1, 2, 0), (1, 1, 1), (0, 1), (0.0, 0.0, 0.0), 6.35,
        centred_normal=True)
    assert plane == "YZ" and uv == (0, 1)
    # Bent bracket base (width, leg_h) after width->Y, leg_h->X swap.
    plane, uv, _ = _profile_plane_frame(
        (1, 0, 2), (1, 1, 1), (0, 1), (0.0, 0.0, 0.0), 3.0,
        centred_normal=False)
    assert plane == "XY" and uv == (1, 0)


def test_section_does_not_hijack_front_crop():
    sheet = {"page_width_pt": 792.0, "views": [
        {"view_type": "side", "bbox": [10, 10, 100, 100], "w": 90, "h": 90},
        {"view_type": "section", "bbox": [200, 10, 290, 100],
         "w": 90, "h": 90},
        {"view_type": "front", "bbox": [150, 10, 170, 100],
         "w": 20, "h": 90},
    ]}
    vb = _build_pdf_view_bounds_map(sheet, PREP)
    assert vb["front"]["w"] < 60  # the real 20pt front strip
    # No real front view: section still stands in.
    sheet["views"] = sheet["views"][:2]
    vb = _build_pdf_view_bounds_map(sheet, PREP)
    assert vb["front"]["w"] > 150


@pytest.mark.parametrize("name,env", [
    ("FAIR2_B01.pdf", [68.0, 65.0, 68.0]),
    ("FAIR2_B03.pdf", [52.0, 25.0, 27.0]),
])
def test_bent_bracket_front_is_l_elevation(name, env):
    r = _sheet(FAIR2, name)
    fg = r["spec"].feature_graph
    assert fg["source"] == "vector_pdf_bent_sheet_bracket"
    assert fg["envelope_mm"] == pytest.approx(env, abs=0.05)
    # Only the units confirmation blocks; geometry is fully modeled.
    assert len(r["missing_info"]) == 1
    assert "Units assumed" in r["missing_info"][0]


def test_corner_bracket_profile_on_side():
    r = _sheet(FAIR2, "FAIR2_B04.pdf")
    fg = r["spec"].feature_graph
    assert fg["profile_plane"] == "YZ"
    assert fg["profile_view"] == "side"
    assert fg["envelope_mm"] == pytest.approx([36.0, 40.0, 40.0], abs=0.05)
    assert len(r["missing_info"]) == 1
    assert "Units assumed" in r["missing_info"][0]


@pytest.mark.parametrize("name", ["FAIR2_A01.pdf", "FAIR2_B07.pdf"])
def test_side_face_plate_uses_yz_profile_plane(name):
    r = _sheet(FAIR2, name)
    fg = r["spec"].feature_graph
    assert fg["source"] == "vector_pdf_generic_plate"
    assert fg["profile_plane"] == "YZ"
    assert fg["profile_view"] == "side"
    assert r["missing_info"]  # precise thread/counterbore questions


@pytest.mark.parametrize("name,env,diag", [
    ("FAIR2_C01.pdf", [88.0, 62.0, 40.0], "48±0.3"),
    ("FAIR2_C02.pdf", [160.0, 125.5, 80.0], "120±0.3"),
])
def test_cast_bracket_slots_and_thread_holes(name, env, diag):
    r = _sheet(FAIR2, name)
    fg = r["spec"].feature_graph
    assert fg["source"] == "vector_pdf_cast_motor_bracket"
    assert fg["envelope_mm"] == pytest.approx(env, abs=0.05)
    ids = [op.id for op in r["spec"].operations]
    assert sum(i.startswith("base_slot_") for i in ids) == 4
    assert sum(i.startswith("thread_hole_") for i in ids) == 4
    bound = {b["text"]: b for b in r["bound_callouts"]}
    assert bound[diag]["consumed"] is True
    assert any("confirm threaded depth" in m
               for m in r["missing_info"])


def test_coupling_end_view_builds_with_precise_questions():
    r = _sheet(FAIR2, "FAIR2_C04.pdf")
    spec = r["spec"]
    assert spec.feature_graph["source"] == "vector_pdf_turned_adapter"
    assert spec.feature_graph["revolve_axis"] == "Z"
    assert (spec.length, spec.width, spec.height) == (20.0, 20.0, 29.0)
    assert spec.inner_diameter == 5.0
    text = " ".join(r["missing_info"])
    assert "d1/d2 variant" in text
    assert "Hexagonal socket 10" in text
    assert "M2.5" in text


@pytest.mark.parametrize("name", [
    "FAIR_06_fairb01_am0089_flanged_oillite_bushing.pdf",
    "FAIR_13_lulzbot_x-end-plate_PP-FP0031.pdf",
    "FAIR_14_lulzbot_frame-connector-gusset_v2.0.pdf",
])
def test_fair1_spot_checks_unblocked(name):
    r = _sheet(FAIR1, name)
    assert r["missing_info"] == []
