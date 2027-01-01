"""Phase 27: corner-arc diameter leaders, parametric bearing-seat
symbol binding (synthetic varied fixtures)."""
import pytest

from app.schemas import ParametricModelSpec
from app.services.cad_engine import build_solid_part, tessellate_solid
from app.services.cad_verifier import match_diameter_leader
from app.services.feature_dim_graph import (
    build_feature_dim_graph, verify_feature_dim_graph)
from app.services.parametric_table import bind_symbols_to_depiction
from app.services.vector_pdf_reconstructor import (
    _reconcile_bound_callouts)


@pytest.mark.parametrize("length,width,thick,radius,count", [
    (77.27, 61.39, 12.7, 20.22, 4),
    (100.0, 60.0, 10.0, 8.0, 4),
    (140.0, 90.0, 15.0, 25.0, 4),
])
def test_corner_arc_plate_build_fdg(length, width, thick, radius,
                                   count):
    spec = ParametricModelSpec(
        part_type="plate_with_holes", length=length, width=width,
        height=thick, fillet_radius=radius,
        hole_pattern_type="none", hole_pattern_count=0)
    part, log = build_solid_part(spec)
    assert part.is_valid()
    feats = [{"id": "corner_arcs", "feature_type": "corner_arc",
              "position_mm": [0, 0, 0], "orientation": [0, 0, 1],
              "explicit_or_inferred": "explicit",
              "params": {"diameter_mm": 2 * radius,
                         "radius_mm": radius, "count": count},
              "associated_dimensions": []}]
    tess = tessellate_solid(part)
    res = verify_feature_dim_graph(
        part, {"properties": tess["properties"]},
        {"features": feats})
    assert res["failed_count"] == 0, res["checks"]
    assert all(c["delta_mm"] <= 0.1 for c in res["checks"])


def test_corner_arc_leader_match_and_reconcile():
    m = match_diameter_leader(
        40.44, circle_diameters_mm=[6.63], quantity=4,
        corner_arc_diameters_mm=[40.44])
    assert m["kind"] == "corner_arc"
    assert abs(m["corner_radius_mm"] - 20.22) < 1e-9
    # Quantity 1 never binds as corner arc.
    assert match_diameter_leader(
        40.44, quantity=1,
        corner_arc_diameters_mm=[40.44]) is None
    bound = [{"text": "4X Ø1.59", "kind": "diameter_dimension",
              "value_mm": 40.44, "quantity": 4}]
    spec = ParametricModelSpec(part_type="plate_with_holes",
                               length=77.27, width=61.39, height=12.7)
    feats = [{"id": "corner_arcs", "feature_type": "corner_arc",
              "params": {"diameter_mm": 40.44, "count": 4}}]
    annotated, blocking = _reconcile_bound_callouts(bound, spec, feats)
    assert annotated[0]["consumed"] is True
    assert not blocking
    # Count short / no feature: blocking.
    feats[0]["params"]["count"] = 2
    annotated, blocking = _reconcile_bound_callouts(bound, spec, feats)
    assert annotated[0]["consumed"] is False
    assert blocking


def test_corner_arc_fdg_quantity_binding():
    feats = [{"id": "corner_arcs", "feature_type": "corner_arc",
              "position_mm": [0, 0, 0], "orientation": [0, 0, 1],
              "source_view": "top",
              "explicit_or_inferred": "explicit",
              "params": {"diameter_mm": 40.44, "count": 4}}]
    dims = [{"id": "d1", "kind": "diameter", "role": "diameter",
             "value_mm": 40.44, "raw_text": "4X Ø1.59",
             "explicit": True, "view_type": "top"}]
    graph = build_feature_dim_graph(feats, dims, views_present=["top"])
    assert not graph["unassigned_dimensions"], graph
    assert not graph["ambiguities"], graph


def test_bind_symbols_to_depiction_unique_only():
    row = {"L": 108.0, "J": 83.0, "A2": 18.0, "A1": 13.0,
           "A": 30.0, "N": 12.0, "A0": 40.2, "B": 38.1, "S": 15.9}
    out = bind_symbols_to_depiction(
        row, measured_diameters_mm=[62.0, 38.0],
        measured_axial_mm=[30.1, 13.0],
        already_bound={"L", "J", "N", "A1"})
    # B matches the Ø38 depiction circle; A matches axial 30.1.
    assert out["bound"]["B"]["role"] == \
        "bearing_seat_or_hub_diameter"
    assert out["bound"]["A"]["role"] == "hub_height_or_seat_depth"
    assert set(out["unbound"]) == {"A2", "A0", "S"}
    # Ambiguous: two symbols claim one measurement -> neither binds.
    out2 = bind_symbols_to_depiction(
        {"X": 40.0, "Y": 40.4}, measured_diameters_mm=[40.2])
    assert out2["bound"] == {}
    assert set(out2["unbound"]) == {"X", "Y"}
    # No depiction evidence: nothing binds by symbol name.
    out3 = bind_symbols_to_depiction(row)
    assert out3["bound"] == {}
