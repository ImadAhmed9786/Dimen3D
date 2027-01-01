"""Phase 27: hub keyway depth convention, radial setscrew holes,
split slot — synthetic varied fixtures (generic, no vendor names)."""
import math

import pytest

from app.schemas import ParametricModelSpec
from app.services.cad_engine import build_solid_part, tessellate_solid
from app.services.feature_dim_graph import verify_feature_dim_graph
from app.services.vector_pdf_reconstructor import (
    _reconcile_bound_callouts, hub_keyway_top_radius)


def test_keyway_depth_conventions():
    # Bore 31.75, keyway 6.35 x 3.175: chord floor sits below the
    # centreline floor; T = floor + bore radius.
    chord = hub_keyway_top_radius(31.75, 6.35, 3.175, "chord")
    centre = hub_keyway_top_radius(31.75, 6.35, 3.175, "centreline")
    assert abs(chord - 18.729) < 0.001
    assert abs(centre - 19.05) < 1e-9
    assert abs((centre + 31.75 / 2) - (31.75 + 3.175)) < 1e-9
    # Varied size: bore 50, 14 x 5.5.
    assert abs(hub_keyway_top_radius(50, 14, 5.5, "centreline")
               - 30.5) < 1e-9
    assert hub_keyway_top_radius(50, 14, 5.5, "chord") < 30.5


def _hub_spec(axis="X", bore=40.0, od=72.0, length=64.0, kw_w=10.0,
              kw_d=3.8, kw_angle=90.0, ss_d=8.0):
    top = hub_keyway_top_radius(bore, kw_w, kw_d, "chord")
    dims = (length, od, od) if axis == "X" else (od, od, length)
    spec = ParametricModelSpec(
        part_type="multiview_feature_graph",
        length=dims[0], width=dims[1], height=dims[2],
        outer_diameter=od, inner_diameter=bore,
        feature_graph={
            "revolve_axis": axis,
            "revolve_segments": [
                {"x0": 0.0, "x1": length, "r_out": od / 2,
                 "r_in": bore / 2}],
            "hub_keyway_cuts": [{
                "width_mm": kw_w, "depth_mm": kw_d,
                "depth_convention": "chord", "top_radius_mm": top,
                "bore_diameter_mm": bore, "t_mm": top + bore / 2,
                "axial_lo_mm": 0.0, "axial_hi_mm": length,
                "angle_deg": kw_angle}],
            "radial_hole_cuts": [
                {"diameter_mm": ss_d, "axial_mm": length * 0.25,
                 "angle_deg": kw_angle, "bore_diameter_mm": bore,
                 "outer_radius_mm": od / 2, "kind": "setscrew"},
                {"diameter_mm": ss_d, "axial_mm": length * 0.75,
                 "angle_deg": kw_angle - 180.0,
                 "bore_diameter_mm": bore,
                 "outer_radius_mm": od / 2, "kind": "setscrew"}],
        })
    feats = [
        {"id": "keyway_1", "feature_type": "hub_keyway",
         "position_mm": _slot_pos(axis, length, bore, top, kw_angle),
         "orientation": [1, 0, 0] if axis == "X" else [0, 0, 1],
         "explicit_or_inferred": "explicit",
         "params": {"width_mm": kw_w, "depth_mm": kw_d,
                    "top_radius_mm": top, "angle_deg": kw_angle}},
    ]
    for i, (ax, ang) in enumerate(
            [(length * 0.25, kw_angle),
             (length * 0.75, kw_angle - 180.0)]):
        feats.append({
            "id": f"setscrew_{i + 1}",
            "feature_type": "setscrew_hole",
            "position_mm": ([ax - length / 2, 0, 0] if axis == "X"
                            else [0, 0, ax - length / 2]),
            "orientation": _radial_dir(axis, ang),
            "explicit_or_inferred": "explicit",
            "params": {"diameter_mm": ss_d, "axial_mm": ax,
                       "angle_deg": ang}})
    return spec, feats, top


def _radial_dir(axis, ang_deg):
    a = math.radians(ang_deg)
    if axis == "X":
        return [0.0, math.cos(a), math.sin(a)]
    return [math.cos(a), math.sin(a), 0.0]


def _slot_pos(axis, length, bore, top, ang_deg):
    r_mid = (bore / 2 + top) / 2
    d = _radial_dir(axis, ang_deg)
    if axis == "X":
        return [0.0, r_mid * d[1], r_mid * d[2]]
    return [r_mid * d[0], r_mid * d[1], 0.0]


@pytest.mark.parametrize("axis,kw_angle,bore,od,length,kw_w,kw_d,ss_d", [
    ("X", 90.0, 40.0, 72.0, 64.0, 10.0, 3.8, 8.0),
    ("X", -90.0, 25.0, 50.0, 45.0, 8.0, 3.3, 6.0),
    ("Z", 0.0, 30.0, 58.0, 38.0, 8.0, 3.3, 5.0),
    ("Z", 135.0, 55.0, 95.0, 70.0, 16.0, 6.0, 10.0),
])
def test_hub_keyway_setscrew_build_and_fdg(
        axis, kw_angle, bore, od, length, kw_w, kw_d, ss_d):
    spec, feats, top = _hub_spec(axis, bore, od, length, kw_w, kw_d,
                                 kw_angle, ss_d)
    part, log = build_solid_part(spec)
    assert part.is_valid()
    assert len(part.solids()) == 1
    types = [f["type"] for f in log]
    assert "keyway" in types and types.count("setscrew_hole") == 2
    tess = tessellate_solid(part)
    fdg = {"features": [dict(f, associated_dimensions=[])
                        for f in feats]}
    res = verify_feature_dim_graph(
        part, {"properties": tess["properties"]}, fdg)
    assert res["failed_count"] == 0, res["checks"]
    assert res["passed_count"] >= 6  # kw width+floor, 2x ss dia+pos
    assert all(c["delta_mm"] <= 0.1 for c in res["checks"])
    # Void probes: keyway slot and setscrew holes are empty, the
    # wall opposite the keyway stays solid.
    import build123d as bd
    pos = feats[0]["position_mm"]
    assert not part.is_inside(bd.Vector(*pos))
    d = _radial_dir(axis, kw_angle)
    r_wall = (bore / 2 + od / 2) / 2
    opp = ([0.0, -r_wall * d[1], -r_wall * d[2]] if axis == "X"
           else [-r_wall * d[0], -r_wall * d[1], 0.0])
    # Opposite wall has the second setscrew at 3/4 length only.
    assert part.is_inside(bd.Vector(*opp))


def _bound_feats(kw_depth=3.175, ss_count=2):
    feats = [{"id": "keyway_1", "feature_type": "hub_keyway",
              "params": {"width_mm": 6.35, "depth_mm": kw_depth,
                         "depth_convention": "chord", "t_mm": 34.604}}]
    feats += [{"id": f"setscrew_{i + 1}",
               "feature_type": "setscrew_hole",
               "params": {"diameter_mm": 9.525}}
              for i in range(ss_count)]
    return feats


def test_keyway_setscrew_consumption_exact():
    bound = [
        {"text": "1/4 X 1/8 KEYWAY", "kind": "keyway_callout",
         "value_mm": 6.35, "width_mm": 6.35, "depth_mm": 3.175},
        {"text": "TWO, 3/8 - 16 SETSCREW", "kind": "setscrew_callout",
         "value_mm": 9.525, "quantity": 2},
    ]
    spec = ParametricModelSpec(part_type="multiview_feature_graph",
                               length=100, width=60, height=60)
    annotated, blocking = _reconcile_bound_callouts(
        bound, spec, _bound_feats())
    assert all(a["consumed"] for a in annotated), annotated
    assert not blocking


def test_keyway_depth_mismatch_not_consumed():
    bound = [{"text": "1/4 X 1/8 KEYWAY", "kind": "keyway_callout",
              "value_mm": 6.35, "width_mm": 6.35, "depth_mm": 3.175}]
    spec = ParametricModelSpec(part_type="multiview_feature_graph",
                               length=100, width=60, height=60)
    annotated, blocking = _reconcile_bound_callouts(
        bound, spec, _bound_feats(kw_depth=2.0))
    assert annotated[0]["consumed"] is False
    assert blocking


def test_setscrew_count_mismatch_not_consumed():
    bound = [{"text": "TWO, 3/8 - 16 SETSCREW",
              "kind": "setscrew_callout", "value_mm": 9.525,
              "quantity": 2}]
    spec = ParametricModelSpec(part_type="multiview_feature_graph",
                               length=100, width=60, height=60)
    annotated, blocking = _reconcile_bound_callouts(
        bound, spec, _bound_feats(ss_count=1))
    assert annotated[0]["consumed"] is False
    assert annotated[0].get("quantity_mismatch") == {
        "required": 2, "modeled": 1}
    assert blocking
