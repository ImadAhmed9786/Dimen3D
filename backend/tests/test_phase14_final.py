"""Phase 14 final worker M — plan-profile plate integrity + bound dims.

FAIR2_16 torque arm: front face (not top/XY), 5 modeled face holes
in spec.holes + operations at exact dimensioned spacings/diameters.
Bound dims on 18/19/14/15 consume only on a modeled
feature/extent/position match within ±0.1 mm / stated tolerance
band; unmodeled arc-slot/step positions keep blocking.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.vector_pdf_reconstructor import (  # noqa: E402
    _apply_bound_hole_spacings,
    _modeled_dim_values,
    _view_role_variants,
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


def _unconsumed(r):
    return {b["text"] for b in r["bound_callouts"] if not b.get("consumed")}


def _consumed(r):
    return {b["text"] for b in r["bound_callouts"] if b.get("consumed")}


# --- unit: bound hole-spacing solver -------------------------------------

_POLY = [(0.0, 0.0), (80.0, 0.0), (80.0, 140.0), (0.0, 140.0)]


def test_spacing_solver_unique_groups_exact():
    holes = [{"cx": 10.0, "cy": 10.0}, {"cx": 10.0, "cy": 110.3},
             {"cx": 58.2, "cy": 60.0}]
    bound = [
        {"kind": "tolerance_dimension", "text": "100±0.2",
         "value_mm": 100.0, "tolerance": 0.2},
        {"kind": "tolerance_dimension", "text": "48±0.2",
         "value_mm": 48.0, "tolerance": 0.2},
    ]
    notes: list = []
    applied = _apply_bound_hole_spacings(holes, bound, _POLY, notes)
    assert {a["text"] for a in applied} == {"100±0.2", "48±0.2"}
    assert holes[1]["cy"] - holes[0]["cy"] == pytest.approx(100.0, abs=0.01)
    assert holes[2]["cx"] - holes[0]["cx"] == pytest.approx(48.0, abs=0.01)
    assert notes == []


def test_spacing_solver_ambiguous_outside_band_blocks():
    # Two distinct y spacings both near 50, drawn outside ±0.2 band:
    # precise question, positions untouched (never guessed).
    holes = [{"cx": 10.0, "cy": 10.0}, {"cx": 20.0, "cy": 60.45},
             {"cx": 30.0, "cy": 110.75}]
    bound = [{"kind": "tolerance_dimension", "text": "50±0.2",
              "value_mm": 50.0, "tolerance": 0.2}]
    notes: list = []
    applied = _apply_bound_hole_spacings(holes, bound, _POLY, notes)
    assert applied == []
    assert [h["cy"] for h in holes] == [10.0, 60.45, 110.75]
    assert any("50±0.2" in n and "confirm which hole pair" in n
               for n in notes)


def test_view_role_tall_face_beside_side_strip_is_front():
    views = [
        {"view_type": "top", "bbox": [140.0, 10.0, 190.0, 95.0],
         "w": 50.0, "h": 85.0},
        {"view_type": "side", "bbox": [45.0, 10.0, 48.0, 95.0],
         "w": 3.0, "h": 85.0},
    ]
    primary = _view_role_variants(views, 1.4)[0][1]
    assert "front" in primary and "top" not in primary
    assert primary["front"]["relabeled_from"] == "top"
    # Stacked (true top above front-height strip) does not relabel.
    views[1] = {"view_type": "side", "bbox": [140.0, 110.0, 143.0, 195.0],
                "w": 3.0, "h": 85.0}
    primary = _view_role_variants(views, 1.4)[0][1]
    assert "top" in primary and "front" not in primary


def test_modeled_values_world_spacing_and_profile_level():
    from app.schemas import ParametricModelSpec
    spec = ParametricModelSpec(
        part_type="custom_profile", length=80.0, width=40.0, height=8.0,
        profile_polygon=[[0, 0], [80, 0], [80, 39], [40, 40], [0, 40]],
        operations=[
            {"id": "slot_1", "name": "Slot 1", "op_type": "extrude_cut",
             "sketch_plane": {"kind": "face", "plane": "XZ", "offset": 0,
                              "origin": [10, 1, -6], "normal": [0, 1, 0],
                              "x_dir": [1, 0, 0]},
             "entities": [{"id": "s1", "kind": "slot", "cx": 0, "cy": 0,
                           "length": 7.4, "width": 4.4}],
             "params": {"depth": 10}},
            {"id": "slot_2", "name": "Slot 2", "op_type": "extrude_cut",
             "sketch_plane": {"kind": "face", "plane": "XZ", "offset": 0,
                              "origin": [58, 1, 14], "normal": [0, 1, 0],
                              "x_dir": [1, 0, 0]},
             "entities": [{"id": "s2", "kind": "slot", "cx": 0, "cy": 0,
                           "length": 7.4, "width": 4.4}],
             "params": {"depth": 10}},
        ])
    vals, _ = _modeled_dim_values(spec, [])
    by_label = {}
    for v, label in vals:
        by_label.setdefault(label, []).append(v)
    # World centre spacings (sketch origins carry the centres).
    assert 48.0 in by_label["operation_world_centre_spacing_x"]
    assert 20.0 in by_label["operation_world_centre_spacing_z"]
    # Profile vertex level 1 mm below the top edge.
    assert 1.0 in by_label["profile.v_level_from_max"]
    # No frame-dependent absolute world coordinates.
    assert not any("world_" in label and "spacing" not in label
                   for label in by_label)


# --- fair2 sheets ----------------------------------------------------------

def test_fair2_16_torque_arm_front_face_holes_dimensioned():
    r = _sheet(FAIR2, "FAIR2_C03.pdf")
    spec = r["spec"]
    assert spec is not None
    fg = spec.feature_graph
    assert fg["profile_plane"] == "XZ"
    assert fg["profile_view"] == "front"
    assert (spec.length, spec.width, spec.height) == (68.5, 119.2, 4.0)
    # All 5 drawn face holes modeled, in spec.holes and as cut ops.
    assert len(spec.holes) == 5
    assert sorted(h.diameter for h in spec.holes) == [8.5, 8.5, 8.5, 8.5, 10.5]
    hole_ops = [op for op in spec.operations if op.id.startswith("hole_")]
    assert len(hole_ops) == 5
    assert all(op.sketch_plane.plane == "XZ" for op in hole_ops)
    # Dimensioned spacings exact (drawn 47.82/50.544/100.284).
    small = sorted((h for h in spec.holes if h.diameter == 8.5),
                   key=lambda h: h.y)
    big = next(h for h in spec.holes if h.diameter == 10.5)
    assert big.x - small[0].x == pytest.approx(47.6, abs=0.01)
    assert small[-1].y - small[0].y == pytest.approx(100.0, abs=0.01)
    assert small[-1].y - big.y == pytest.approx(50.4, abs=0.01)
    # Column 9.6 mm from the left edge (within ±0.1).
    assert small[0].x + spec.length / 2.0 == pytest.approx(9.6, abs=0.1)
    assert {d["text"] for d in fg["hole_spacing_dimensions"]} == {
        "47.6±0.2", "50.4±0.2", "100±0.2"}
    assert r["missing_info"] == []
    assert _unconsumed(r) == set()


def test_fair2_18_arc_slot_dims_keep_blocking():
    r = _sheet(FAIR2, "FAIR2_C05.pdf")
    # Front arc slots are not modeled: their position dims block.
    assert {"25.4", "18.8", "30.2", "7.75", "5"} <= _unconsumed(r)
    # 16.3 matches a modeled L-profile level within ±0.1.
    assert "16.3" in _consumed(r)
    assert r["missing_info"]


def test_fair2_19_unmodeled_dims_keep_blocking():
    r = _sheet(FAIR2, "FAIR2_C06.pdf")
    assert {"3.3", "7.3", "13", "78"} <= _unconsumed(r)
    assert r["missing_info"]


def test_fair2_14_step_consumed_9_blocks():
    r = _sheet(FAIR2, "FAIR2_C01.pdf")
    assert "1" in _consumed(r)       # modeled profile step level
    assert "9" in _unconsumed(r)     # no modeled 9 mm extent/position
    assert r["missing_info"]


def test_fair2_15_step_consumed_11_blocks():
    r = _sheet(FAIR2, "FAIR2_C02.pdf")
    assert "1.5" in _consumed(r)     # modeled profile step level
    assert "11" in _unconsumed(r)    # modeled level is 11.162, >±0.1
    assert r["missing_info"]


@pytest.mark.parametrize("name", [
    "FAIR_06_fairb01_am0089_flanged_oillite_bushing.pdf",
    "FAIR_13_lulzbot_x-end-plate_PP-FP0031.pdf",
    "FAIR_14_lulzbot_frame-connector-gusset_v2.0.pdf",
    "FAIR_17_thorlabs_cage-plate_CP02-M.pdf",
])
def test_fair1_spot_checks(name):
    r = _sheet(FAIR1, name)
    assert r["spec"] is not None
