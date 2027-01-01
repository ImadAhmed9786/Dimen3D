"""Phase 27: tapered split bushing builder, taper callout,
precise NEEDS parameters (synthetic varied fixtures)."""
import pytest

from app.schemas import ParametricModelSpec
from app.services.callout_classifier import classify_remaining_callouts
from app.services.cad_engine import build_solid_part, tessellate_solid
from app.services.feature_dim_graph import verify_feature_dim_graph
from app.services.industrial_parts_engine import (
    build_tapered_split_bushing_spec, tapered_bushing_params)
from app.services.vector_pdf_reconstructor import (
    _reconcile_bound_callouts)


def test_taper_params_varied():
    p = tapered_bushing_params(38.1, 57.15, 25.4, 1.6783 / 12)
    assert abs(p["diameter_end_mm"] - (57.15 - 1.6783 / 12 * 25.4)) < 0.01
    assert abs(p["taper_angle_deg"] - 7.97) < 0.05
    p2 = tapered_bushing_params(20, 40, 30, 1 / 12, large_end="end")
    assert p2["diameter_start_mm"] < p2["diameter_end_mm"] == 40
    with pytest.raises(ValueError):
        tapered_bushing_params(38, 40, 100, 0.14)  # wall consumed


@pytest.mark.parametrize("kw", [
    dict(bore_d=38.1, od_large_d=57.15, length=25.4,
         taper_rate=1.6783 / 12, keyway_width=9.525,
         keyway_depth=4.7625, split_width=3.0),
    dict(bore_d=20.0, od_large_d=42.0, length=30.0,
         taper_rate=1 / 12, large_end="end", keyway_width=6.0,
         keyway_depth=2.8, keyway_angle_deg=0.0, split_width=2.0,
         split_angle_deg=180.0),
    dict(bore_d=50.0, od_large_d=95.0, length=45.0,
         taper_rate=0.10, flange_d=120.0, flange_t=12.0,
         keyway_width=14.0, keyway_depth=5.5, split_width=4.0,
         screw_holes=[(9.0, 52.0, 45.0), (9.0, 52.0, 135.0),
                      (9.0, 52.0, 225.0), (9.0, 52.0, 315.0)]),
])
def test_tapered_split_bushing_build_fdg(kw):
    spec, feats = build_tapered_split_bushing_spec(**kw)
    part, log = build_solid_part(spec)
    assert part.is_valid()
    assert len(part.solids()) == 1
    types = [f["type"] for f in log]
    assert "keyway" in types and "split_slot" in types
    tess = tessellate_solid(part)
    fdg = {"features": [dict(f, associated_dimensions=[])
                        for f in feats]}
    res = verify_feature_dim_graph(
        part, {"properties": tess["properties"]}, fdg)
    assert res["failed_count"] == 0, res["checks"]
    assert all(c["delta_mm"] <= 0.1 for c in res["checks"]), \
        res["checks"]
    # Split slot is a through-wall void; wall opposite stays solid
    # (away from screw holes / keyway).
    import build123d as bd
    split = next(f for f in feats
                 if f["feature_type"] == "split_slot")
    assert not part.is_inside(bd.Vector(*split["position_mm"]))


def test_taper_callout_classification():
    res = classify_remaining_callouts(
        [{"text": 'Barrel Taper: 1.6783" per ft'},
         {"text": "Taper 1:12"},
         {"text": "taper 3/4 in/ft"}], unit_context="in")
    out = res.get("bound_callouts") or []
    kinds = [o.get("kind") for o in out]
    assert kinds == ["taper_callout"] * 3, out
    assert abs(out[0]["taper_rate"] - 1.6783 / 12) < 1e-5
    assert abs(out[1]["taper_rate"] - 1 / 12) < 1e-5
    assert abs(out[2]["taper_rate"] - 0.75 / 12) < 1e-5


def test_taper_reconcile_consumption():
    bound = [{"text": 'Barrel Taper: 1.6783" per ft',
              "kind": "taper_callout", "value_mm": None,
              "taper_rate": 1.6783 / 12, "value_deg": 7.97}]
    spec = ParametricModelSpec(part_type="multiview_feature_graph",
                               length=25.4, width=57.15, height=57.15)
    feats = [{"id": "tapered_barrel", "feature_type": "tapered_outer",
              "params": {"taper_rate": 1.6783 / 12,
                         "diameter_start_mm": 57.15,
                         "diameter_end_mm": 53.6}}]
    annotated, blocking = _reconcile_bound_callouts(bound, spec, feats)
    assert annotated[0]["consumed"] is True
    assert not blocking
    # Wrong rate / no tapered feature: stays blocking.
    annotated, blocking = _reconcile_bound_callouts(bound, spec, [])
    assert annotated[0]["consumed"] is False
    assert blocking
