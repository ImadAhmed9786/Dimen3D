"""Phase 21: annotation tail, pattern/chamfer reconciliation, BOM."""
from app.services.bom_extraction import (
    assess_assembly_sheet, extract_bom_rows)
from app.services.callout_classifier import classify_remaining_callouts


def _bound(text, unit="mm", **kw):
    res = classify_remaining_callouts([{"text": text, **kw}],
                                      unit_context=unit)
    return res


def _kind(text, unit="mm"):
    res = _bound(text, unit)
    b = res.get("bound_callouts") or []
    return b[0] if b else None


def test_fit_fragment_no_nominal_invented():
    b = _kind("H8 + 0.018")
    assert b["kind"] == "fit_fragment"
    assert b["nominal"] is None and b["value_mm"] is None
    assert b["fit"] == "H8" and b["deviations"] == [0.018]
    assert "what nominal" in b["reason"]


def test_fit_nominal_with_deviation():
    b = _kind("6 h8 - 0.018")
    assert b["kind"] == "fit_dimension" and b["nominal"] == 6
    assert b["deviations"] == [-0.018] and b["value_mm"] == 6


def test_nominal_one_sided_deviation():
    b = _kind("25 - 0.025")
    assert b["kind"] == "tolerance_dimension" and b["nominal"] == 25
    assert b["deviations"] == [-0.025]


def test_fit_fragment_spatial_nominal_binding():
    res = classify_remaining_callouts(
        [{"text": "Ø25", "bbox": [0, 0, 20, 10]},
         {"text": "H8 +0.018", "bbox": [24, 0, 70, 10]}],
        unit_context="mm")
    b = res["bound_callouts"]
    assert len(b) == 1 and b[0]["kind"] == "fit_dimension"
    assert b[0]["nominal"] == 25 and b[0]["diameter_mm"] == 25
    assert not res["unclassified_callouts"]


def test_fit_fragment_rival_nominals_stay_unbound():
    res = classify_remaining_callouts(
        [{"text": "Ø25", "bbox": [0, 0, 20, 10]},
         {"text": "H8 +0.018", "bbox": [24, 0, 70, 10]},
         {"text": "Ø30", "bbox": [74, 0, 94, 10]}],
        unit_context="mm")
    kinds = [b["kind"] for b in res["bound_callouts"]]
    assert "fit_fragment" in kinds


def test_pcd_prose():
    for text, val in [("94 PITCH CIRCLE DIAMETER", 94),
                      ("160 PCD", 160), ("160 ON PCD", 160),
                      ("Ø160 P.C.D.", 160)]:
        b = _kind(text)
        assert b["kind"] == "pcd_dimension" and b["value_mm"] == val, text


def test_equally_spaced_patterns():
    b = _kind("6X 160 EQUALLY SPACED")
    assert b["kind"] == "pattern_callout" and b["quantity"] == 6
    assert b["value_mm"] is None  # role not guessed
    assert b["pattern_value_mm"] == 160
    b = _kind("4 HOLES Ø10 EQUALLY SPACED ON 160 PCD")
    assert b["quantity"] == 4 and b["pcd_mm"] == 160
    assert b["hole_diameter_mm"] == 10
    b = _kind("120° EQS")
    assert b["quantity"] == 3 and b["value_deg"] == 120
    b = _kind("EQS")
    assert b["kind"] == "pattern_callout" and b["quantity"] is None


def test_quantity_dash_and_radius_leaders():
    b = _kind("4-Ø10")
    assert b["quantity"] == 4 and b["diameter_mm"] == 10
    b = _kind("4x R5")
    assert b["quantity"] == 4 and b["radius_mm"] == 5
    b = _kind("2-PLACES")
    assert b["kind"] == "places_callout" and b["quantity"] == 2


def test_inch_fractions():
    assert _kind('1/2"')["value_mm"] == 12.7
    assert abs(_kind('1 1/2"')["value_mm"] - 38.1) < 1e-9
    assert abs(_kind("3/8 in")["value_mm"] - 9.525) < 1e-9
    # Bare fraction on a metric sheet stays blocking.
    res = _bound("1/2", "mm")
    assert res["unclassified_callouts"]


def test_thread_tail_shapes():
    b = _kind("M10x1.5-6H")
    assert b["kind"] == "thread_callout" and b["thread_class"] == "6H"
    b = _kind("6x M8 TAP")
    assert b["quantity"] == 6 and b["nominal"] == 8
    b = _kind("3 x #0-80,")
    assert b["kind"] == "thread_callout" and b["quantity"] == 3


def test_chamfer_and_edge_break_bound_not_dropped():
    for text, leg in [("C2", 2), ("2x C1", 1), ("CHAMFER 1x45°", 1),
                      ("2x 45°x1 CHAMFER", 1),
                      ("BREAK ALL SHARP EDGES 0.5 MAX", 0.5),
                      ("ALL CHAMFERS 1x45° UNLESS OTHERWISE SPECIFIED", 1)]:
        b = _kind(text)
        assert b["kind"] == "chamfer_callout", text
        assert b["nominal"] == leg, text


def test_min_limit_dimension():
    b = _kind("0.50 min.")
    assert b["kind"] == "limit_dimension" and b["limit_min"] == 0.5


def test_bare_numbers_still_block():
    # Phase 22: "Q.A" is a title-block approval-row label, proven
    # non-geometric (see test_phase22); bare numbers still block.
    for text in ["28", "0.81"]:
        assert _bound(text)["unclassified_callouts"], text


def _spec(**kw):
    from app.schemas import ParametricModelSpec
    base = {"part_type": "plate_with_holes", "length": 160.0,
            "width": 160.0, "height": 10.0}
    base.update(kw)
    return ParametricModelSpec(**base)


def test_pattern_reconcile_requires_bolt_pattern():
    from app.services.vector_pdf_reconstructor import (
        _reconcile_bound_callouts)
    rec = {"text": "6X 160 EQUALLY SPACED", "kind": "pattern_callout",
           "quantity": 6, "pattern_value_mm": 160.0, "value_mm": None}
    # Envelope coincidence (160 plate) must NOT consume it.
    ann, blocking = _reconcile_bound_callouts([dict(rec)], _spec(), [])
    assert not ann[0]["consumed"] and blocking
    spec = _spec(feature_graph={"bolt_patterns": [
        {"count": 6, "pcd_mm": 160.0, "hole_diameter_mm": 10.0}]})
    ann, blocking = _reconcile_bound_callouts([dict(rec)], spec, [])
    assert ann[0]["consumed"] and not blocking


def test_pcd_and_chamfer_reconcile_kind_specific():
    from app.services.vector_pdf_reconstructor import (
        _reconcile_bound_callouts)
    pcd = {"text": "160 PCD", "kind": "pcd_dimension",
           "value_mm": 160.0}
    ann, _ = _reconcile_bound_callouts([dict(pcd)], _spec(), [])
    assert not ann[0]["consumed"]  # 160 envelope is not a PCD
    cham = {"text": "C10", "kind": "chamfer_callout", "value_mm": 10.0}
    ann, _ = _reconcile_bound_callouts([dict(cham)], _spec(), [])
    assert not ann[0]["consumed"]  # 10 thickness is not a chamfer
    ann, _ = _reconcile_bound_callouts(
        [dict(cham)], _spec(chamfer_size=10.0), [])
    assert ann[0]["consumed"]


def test_fit_fragment_never_consumed():
    from app.services.vector_pdf_reconstructor import (
        _reconcile_bound_callouts)
    rec = {"text": "H8 +0.018", "kind": "fit_fragment",
           "value_mm": None, "nominal": None}
    ann, blocking = _reconcile_bound_callouts([dict(rec)], _spec(), [])
    assert not ann[0]["consumed"] and blocking


BOM_LINES = [
    "Item Internal Part Name Rev Quantity",
    "1 Base Plate A 1",
    "2 M5 x 30mm Screw 10",
    "3 Bearing - 6204-2RS B 2",
    "4 Side Wall 4339-11 2",
]


def test_bom_extraction_rows():
    rows = extract_bom_rows(BOM_LINES)
    assert [r["item"] for r in rows] == [1, 2, 3, 4]
    assert rows[0]["quantity"] == 1 and rows[0]["revision"] == "A"
    assert rows[1]["quantity"] == 10
    assert rows[3]["drawing_no"] == "4339-11"


def test_bom_requires_header():
    assert extract_bom_rows(["1 Remove all burrs", "2 Break edges",
                             "3 Paint black"]) == []


def test_assembly_routing_and_detail_part_negative():
    a = assess_assembly_sheet(BOM_LINES + ["Pre-Assembled Frame"])
    assert a and len(a["bom_rows"]) == 4
    assert "which item" in a["question"]
    a = assess_assembly_sheet(
        ["Drawer Weldment", "#70", "#71", "#72", "#73",
         "ALL CONNECTIONS ARE WELDED"])
    assert a and a["bom_rows"] == []
    # Single detail part with a weld note does not route.
    assert assess_assembly_sheet(
        ["Mounting Plate", "Ø10", "100", "WELD NOTE: FILLET 3"]) is None
    assert assess_assembly_sheet(
        ["Shaft", "Ø25 h6", "120", "2x C1"]) is None


def test_keyway_groove_tip_circle_gdt_standard():
    assert _kind("KEYWAY 8 × 30, DEPTH 4")["kind"] == "keyway_callout"
    assert _kind("RING GROOVE Ø17 × 1.3 (DIN 471)")["kind"] == \
        "groove_callout"
    b = _kind("45 TIP CIRCLE DIAMETER")
    assert b["kind"] == "diameter_dimension" and b["value_mm"] == 45
    res = _bound("0.03 A-B")
    assert not res["unclassified_callouts"]
    res = _bound("DIN 3967")
    assert not res["unclassified_callouts"]
