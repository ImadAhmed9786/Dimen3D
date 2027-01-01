"""Phase 23: generic parallel-keyway modeling in the stepped-shaft
class -- callout + ordinate end/centre/floor/width-edge evidence,
varied sizes/positions, ambiguous depth/datum/end-shape asks."""
from app.services.turned_shaft_engine import (
    bind_shaft_datums, build_turned_shaft, parse_keyway_callout)

_VB = {"front": {"x": -60, "y": 40, "w": 1320, "h": 320}}


def _geometry(segs, keyway_walls=None):
    """Horizontal stepped shaft, axis y=200, scale 10 px/mm.
    segs: [(x0_mm, x1_mm, dia_mm)]; keyway_walls: (lo, hi, width)."""
    lines = []

    def h(x1, x2, y):
        lines.append({"x1": x1, "y1": y, "x2": x2, "y2": y,
                      "length": abs(x2 - x1), "line_type": ""})

    def v(x, y1, y2):
        lines.append({"x1": x, "y1": y1, "x2": x, "y2": y2,
                      "length": abs(y2 - y1), "line_type": ""})

    for x1, x2, d in segs:
        h(x1 * 10, x2 * 10, 200 - d * 5)
        h(x1 * 10, x2 * 10, 200 + d * 5)
    xs = sorted({s[0] for s in segs} | {s[1] for s in segs})
    for x in xs:
        v(x * 10, 110, 290)
    if keyway_walls:
        lo, hi, w = keyway_walls
        h(lo * 10, hi * 10, 200 - w * 5)
        h(lo * 10, hi * 10, 200 + w * 5)
    total = max(s[1] for s in segs) * 10
    lines.append({"x1": -50, "y1": 200, "x2": total + 50, "y2": 200,
                  "length": total + 100, "line_type": "center"})
    return {"lines": lines, "circles": [], "texts": []}


def _ord(values, axis="H"):
    return [{"kind": "length" if axis == "H" else "height",
             "value": float(v), "raw_text": f"{v:g}",
             "confidence": 0.92, "axis": axis,
             "ordinate_position_mm": float(v),
             "source": "ordinate_dimension"} for v in values]


def _dias(values):
    return [{"kind": "diameter", "value": float(v),
             "raw_text": f"Ø{v:g}", "confidence": 0.97}
            for v in values]


def _keyway(raw):
    return {"kind": "keyway", "value": None, "raw_text": raw,
            "confidence": 0.95}


# Ø20x30 + Ø32x50 + Ø20x30, keyway 10x36 depth 5 on the Ø32 step
# at 37..73 (centres 42/68), radial floor 27, width edges 11/21.
_SEGS_A = [(0, 30, 20), (30, 80, 32), (80, 110, 20)]


def _dims_a(keyway_raw="KEYWAY 10 × 36, DEPTH 5", radial=(11, 21, 27, 32),
            axial=(30, 37, 42, 68, 73, 80, 110)):
    return (_ord(axial) + _ord(radial, axis="V")
            + _dias((20, 32, 20)) + [_keyway(keyway_raw)])


def test_parse_keyway_forms():
    assert parse_keyway_callout("KEYWAY 8 × 30, DEPTH 4") == {
        "raw_text": "KEYWAY 8 × 30, DEPTH 4", "width_mm": 8.0,
        "length_mm": 30.0, "depth_mm": 4.0}
    p = parse_keyway_callout("key seat 6 wide x 45 long, 3.5 deep")
    assert (p["width_mm"], p["length_mm"], p["depth_mm"]) == \
        (6.0, 45.0, 3.5)
    p = parse_keyway_callout("KEYWAY 12 WIDE")
    assert p["width_mm"] == 12.0 and p["depth_mm"] is None


def test_keyway_bound_rounded_with_radial_evidence():
    res = bind_shaft_datums(_dims_a(), _geometry(_SEGS_A), _VB)
    assert res["status"] == "bound", res.get("question")
    kw = res["payload"]["keyways"][0]
    assert (kw["width_mm"], kw["length_mm"], kw["depth_mm"]) == \
        (10.0, 36.0, 5.0)
    assert (kw["axial_lo_mm"], kw["axial_hi_mm"],
            kw["end_type"]) == (37.0, 73.0, "rounded")
    consumed = {c["raw_text"] for c in kw["consumed"]}
    assert {"37", "42", "68", "73", "11", "21", "27"} <= consumed
    built = build_turned_shaft(res["payload"])
    assert built["status"] == "buildable"
    assert built["feature_graph"]["keyway_cuts"][0][
        "host_diameter_mm"] == 32.0
    raws = {b["raw_text"] for b in built["bound_dimensions"]}
    assert "KEYWAY 10 × 36, DEPTH 5" in raws and "27" in raws


def test_keyway_depth_from_floor_ordinate_only():
    res = bind_shaft_datums(
        _dims_a(keyway_raw="KEYWAY 10 × 36"), _geometry(_SEGS_A), _VB)
    assert res["status"] == "bound", res.get("question")
    assert res["payload"]["keyways"][0]["depth_mm"] == 5.0


def test_keyway_missing_depth_and_floor_asks():
    res = bind_shaft_datums(
        _dims_a(keyway_raw="KEYWAY 10 × 36", radial=(11, 21, 32)),
        _geometry(_SEGS_A), _VB)
    assert res["status"] == "ambiguous"
    assert "depth" in res["question"]


def test_keyway_ambiguous_end_datum_asks():
    # Two ordinate pairs at length 36, no centres: datum ambiguous.
    dims = _dims_a(axial=(30, 37, 41, 73, 77, 80, 110))
    dims = [d for d in dims if d["raw_text"] not in ("42", "68")]
    res = bind_shaft_datums(dims, _geometry(_SEGS_A), _VB)
    assert res["status"] == "ambiguous"
    assert "which pair" in res["question"]


def test_keyway_unproven_end_shape_asks():
    dims = _dims_a(axial=(30, 37, 73, 80, 110))
    res = bind_shaft_datums(dims, _geometry(_SEGS_A), _VB)
    assert res["status"] == "ambiguous"
    assert "end shape" in res["question"]


def test_keyway_square_ends_from_wall_span():
    # Ø25x40 + Ø40x60; keyway 12x40 depth 5 at 50..90, walls span
    # the full length (square), no centre ordinates.
    segs = [(0, 40, 25), (40, 100, 40)]
    dims = (_ord((40, 50, 90, 100)) + _ord((14, 26, 35, 40), "V")
            + _dias((25, 40)) + [_keyway("KEYWAY 12 × 40, DEPTH 5")])
    res = bind_shaft_datums(
        dims, _geometry(segs, keyway_walls=(50, 90, 12)), _VB)
    assert res["status"] == "bound", res.get("question")
    kw = res["payload"]["keyways"][0]
    assert kw["end_type"] == "square"
    assert (kw["axial_lo_mm"], kw["axial_hi_mm"]) == (50.0, 90.0)


def test_keyway_open_at_face():
    # Keyway open at the lo face: inner end ordinate 28 = length,
    # centre 24 proves rounded inner end.  Ø30x60 + Ø22x40.
    segs = [(0, 60, 30), (60, 100, 22)]
    dims = (_ord((24, 28, 60, 100)) + _ord((11, 19, 26, 30), "V")
            + _dias((30, 22)) + [_keyway("KEYWAY 8 × 28, DEPTH 4")])
    res = bind_shaft_datums(dims, _geometry(segs), _VB)
    assert res["status"] == "bound", res.get("question")
    kw = res["payload"]["keyways"][0]
    assert kw["end_type"] == "open_rounded"
    assert (kw["axial_lo_mm"], kw["axial_hi_mm"]) == (0.0, 28.0)


def test_keyway_crossing_shoulder_asks():
    dims = _dims_a(axial=(20, 30, 56, 80, 110))
    dims = [d for d in dims
            if d["raw_text"] not in ("37", "42", "68", "73")]
    res = bind_shaft_datums(dims, _geometry(_SEGS_A), _VB)
    assert res["status"] == "ambiguous"
    assert "shoulder" in res["question"] or "end shape" in \
        res["question"]


def test_builder_refuses_oversize_keyway():
    payload = {
        "segments": [
            {"diameter_mm": 20, "length_mm": 30, "confidence": 0.97,
             "raw_text": "Ø20", "length_raw_text": "30"},
            {"diameter_mm": 32, "length_mm": 50, "confidence": 0.97,
             "raw_text": "Ø32", "length_raw_text": "50"}],
        "total_length": {"value_mm": 80, "confidence": 0.92,
                         "raw_text": "80"},
        "evidence": {"section_view": True},
        "keyways": [{"width_mm": 34, "length_mm": 36, "depth_mm": 5,
                     "axial_lo_mm": 37, "axial_hi_mm": 73,
                     "end_type": "rounded",
                     "raw_text": "KEYWAY 34 × 36, DEPTH 5",
                     "confidence": 0.95}],
        "unmodeled_callouts": []}
    res = build_turned_shaft(payload)
    assert res["status"] == "needs_clarification"
    assert "does not fit" in res["question"]


def test_cad_keyway_cut_volume_and_bbox():
    from app.schemas import ParametricModelSpec
    from app.services.cad_engine import build_solid_part
    spec = ParametricModelSpec(
        part_type="multiview_feature_graph", length=32, width=110,
        height=32,
        feature_graph={
            "source": "turned_shaft_section", "revolve_axis": "Z",
            "revolve_segments": [
                {"x0": 0, "x1": 30, "r_in": 0, "r_out": 10},
                {"x0": 30, "x1": 80, "r_in": 0, "r_out": 16},
                {"x0": 80, "x1": 110, "r_in": 0, "r_out": 10}],
            "keyway_cuts": [{
                "width_mm": 10, "length_mm": 36, "depth_mm": 5,
                "axial_lo_mm": 37, "axial_hi_mm": 73,
                "host_diameter_mm": 32, "end_type": "rounded",
                "raw_text": "KEYWAY 10 × 36, DEPTH 5"}]})
    part, _log = build_solid_part(spec)
    bb = part.bounding_box()
    assert abs(bb.size.Z - 110) < 0.11
    assert abs(bb.size.X - 32) < 0.11
    # Slot removes material: volume below the plain stepped shaft.
    import math
    plain = math.pi * (10 ** 2 * 60 + 16 ** 2 * 50)
    assert part.volume < plain - 500
    assert len(part.solids()) == 1


def test_decimal_comma_dimension_tokens():
    from app.services.unit_context import (
        parse_dimension_token, parse_dual_dimension)
    tok = parse_dimension_token("[139,7]")
    assert tok["value"] == 139.7 and tok["bracketed"]
    assert parse_dimension_token("0,125")["value"] == 0.125
    # Thousands separator ambiguity never parses.
    assert parse_dimension_token("1,000") is None
    dual = parse_dual_dimension("5,5 [0.22]")
    assert dual is not None and dual["value_mm"] == 5.5
