"""Phase 29: generic annotation kinds + catalog-number guards.

Synthetic varied fixtures only. Bound kinds must stay blocking
until modeled (reconcile), non-geometric kinds are shapes that
cannot be a part dimension.
"""
import pytest

from app.services.callout_classifier import classify_remaining_callouts
from app.services.dimension_sanity import sanitize_dims


def _classify(text, unit="mm"):
    return classify_remaining_callouts(
        [{"text": text, "bbox": [0, 0, 10, 10]}], unit_context=unit)


@pytest.mark.parametrize("text,qty,val", [
    ("(4X) 5.50", 4, 5.50), ("(6x) 3.2", 6, 3.2),
    ("(2X) Ø8.0", 2, 8.0), ("(12X) .201", 12, 0.201),
])
def test_parenthesized_quantity_bound(text, qty, val):
    res = _classify(text)
    assert not res["unclassified_callouts"]
    bound = res["bound_callouts"][0]
    assert bound["kind"] == "quantity_dimension"
    assert bound["quantity"] == qty
    assert bound["nominal"] == pytest.approx(val)


@pytest.mark.parametrize("text", ["4-40 THREAD", "4-40", "#6-32",
                                  "8-32 UNC", "10-24"])
def test_gauge_thread_bound(text):
    res = _classify(text)
    assert not res["unclassified_callouts"]
    assert res["bound_callouts"][0]["kind"] == "thread_callout"


@pytest.mark.parametrize("text", ["4-41", "20-40", "4-40-2"])
def test_nonstandard_gauge_stays_blocking(text):
    assert _classify(text)["unclassified_callouts"]


@pytest.mark.parametrize("text,cat", [
    ("+.0000/", "tolerance_block"),
    ("-.0002 +/- .010", "tolerance_block"),
    ("+/- .010", "tolerance_block"),
    ("Self Alignment +/- 2 Degrees", "tolerance_block"),
    ("signal gray RAL 7004", "catalog_meta"),
    ("RAL 9010", "catalog_meta"),
    ("®", "catalog_meta"),
    ("Maker AG, R123456789 (2020-03)", "catalog_meta"),
    ("1234567", "catalog_meta"),
    ("1 5/16 5 1/2 3 7/8 4 3/8 1 1/2", "spec_table_text"),
    ('Diameters from 0.0625 to 1.250"', "spec_table_text"),
    ("▶ For cable routing profile 60x120", "marketing_copy"),
])
def test_non_geometric_kinds(text, cat):
    res = _classify(text)
    assert not res["unclassified_callouts"], res
    assert res["non_geometric_callouts"][0]["category"] == cat


@pytest.mark.parametrize("text,sym,val", [
    ("1,5", None, 1.5), ("120,6", None, 120.6),
])
def test_symbolic_and_decimal_comma_bound(text, sym, val):
    res = _classify(text)
    assert not res["unclassified_callouts"]
    bound = res["bound_callouts"][0]
    assert bound["kind"] == ("symbolic_dimension" if sym
                             else "explicit_unit_dimension")
    assert bound["value_mm"] == pytest.approx(val)
    if sym:
        assert bound["symbol"] == sym


@pytest.mark.parametrize("text", ["R5", "Ø10", "20", "5.50",
                                  "D=5.7", "10-20"])
def test_plain_dimensions_stay_blocking_standalone(text):
    # No binding evidence standalone: never silently classified away.
    assert _classify(text)["unclassified_callouts"]


def test_catalog_dims_dropped_without_suspect():
    dims = [
        {"value": 999001518.0, "raw_text": "R123456789"},
        {"value": 1234567.0, "raw_text": "1234567"},
        {"value": 50.0, "raw_text": "50"},
        {"value": 99999.0, "raw_text": "99999"},
    ]
    clean, suspects = sanitize_dims(dims)
    assert [d["value"] for d in clean] == [50.0]
    # 5-digit implausible value still a blocking suspect.
    assert len(suspects) == 1 and suspects[0]["value"] == 99999.0


from app.services.parametric_table import bind_variant


def _det(tables):
    return {"symbols": tables[0]["symbols"],
            "variants": tables[0]["variants"],
            "unit": tables[0].get("unit", "unknown"),
            "fit_classes": {}, "tables": tables}


def test_bind_variant_merges_tables_and_flags_conflict():
    det = _det([
        {"symbols": ["K", "T"], "unit": "unknown", "variants": [
            {"id": "V1", "label": "V1", "values": {"K": 25.0, "T": 8.0}}]},
        {"symbols": ["A", "C"], "unit": "mm", "variants": [
            {"id": "V1", "label": "V1", "values": {"A": 8.0, "C": 45.7}}]},
        {"symbols": ["C", "W"], "unit": "unknown", "variants": [
            {"id": "V1", "label": "V1", "values": {"C": 2.0, "W": 99.0}}]},
    ])
    bound = bind_variant(det, "V1", units_hint="in")
    assert bound["values"]["K"] == 25.0  # mm-sized: no 25.4x guess
    assert bound["values"]["A"] == 8.0
    assert "C" not in bound["values"]
    assert bound["ambiguous_symbols"] == ["C"]


def test_bind_variant_dual_row_inch_and_fill():
    det = _det([{"symbols": ["H", "J", "L", "A"], "unit": "unknown",
                 "variants": [
                     {"id": "V1", "label": "V1",
                      "values": {"A": 0.71875, "E": 1.0, "N": 0.3125}},
                     {"id": "V1M", "label": "V1M",
                      "values": {"H": 81.0, "J": 63.5, "L": 56.0,
                                 "A": 18.0, "E": 25.5, "N": 8.0}},
                 ]}])
    bound = bind_variant(det, "V1")
    assert bound["values"]["A"] == pytest.approx(0.71875 * 25.4, abs=1e-3)
    assert bound["values"]["H"] == 81.0
    assert bound["values"]["L"] == 56.0


def test_bind_variant_inch_hint_only_when_inch_sized():
    det = _det([{"symbols": ["A", "B", "D"], "unit": "unknown",
                 "variants": [{"id": "Q", "label": "Q", "values":
                               {"A": 0.35, "B": 1.63, "D": 2.5}}]}])
    assert bind_variant(det, "Q", units_hint="in")["values"]["D"] == \
        pytest.approx(63.5, abs=1e-3)
    assert bind_variant(det, "Q")["values"]["D"] == 2.5
    det_mm = _det([{"symbols": ["A", "B"], "unit": "unknown",
                    "variants": [{"id": "Q", "label": "Q", "values":
                                  {"A": 33.34, "B": 98.4}}]}])
    assert bind_variant(det_mm, "Q", units_hint="in")["values"]["B"] == 98.4


from app.services.vector_pdf_reconstructor import (
    _counterbore_depth_evidence)


def _cb_parsed(pair, leader=True):
    return {
        "unit_used": "in",
        "remaining_callouts": [
            {"text": t, "bbox": b} for t, b in pair],
        "leader_callouts": ([{
            "kind": "diameter", "value_mm": 13.462,
            "bbox": [100, 80, 200, 100]}] if leader else []),
    }


def test_glyph_split_counterbore_depth():
    hole = {"dias": [13.462, 20.6], "cx": 0.0, "cy": 0.0}
    parsed = _cb_parsed([("0.81", [110, 105, 140, 125]),
                         ("0.63", [160, 105, 190, 125])])
    ev = _counterbore_depth_evidence(
        hole, "top", {}, parsed, 0.1, 38.1)
    assert ev is not None and ev[0] == pytest.approx(0.63 * 25.4, abs=1e-3)


@pytest.mark.parametrize("pair,leader", [
    # diameter token does not match concentric circle
    ([("0.90", [110, 105, 140, 125]), ("0.63", [160, 105, 190, 125])], True),
    # no through-hole leader nearby
    ([("0.81", [110, 105, 140, 125]), ("0.63", [160, 105, 190, 125])], False),
    # depth exceeds thickness
    ([("0.81", [110, 105, 140, 125]), ("1.63", [160, 105, 190, 125])], True),
    # pair not on one baseline
    ([("0.81", [110, 105, 140, 125]), ("0.63", [160, 205, 190, 225])], True),
])
def test_glyph_split_counterbore_rejects_weak(pair, leader):
    hole = {"dias": [13.462, 20.6], "cx": 0.0, "cy": 0.0}
    assert _counterbore_depth_evidence(
        hole, "top", {}, _cb_parsed(pair, leader), 0.1, 38.1) is None


from app.services.unit_context import detect_unit_context


def test_decimal_comma_labels_are_metric_evidence():
    ctx = detect_unit_context(["120,6", "9,3", "Ø12,5", "80"])
    assert ctx["unit"] == "mm"
    # A lone comma label is not decisive.
    assert detect_unit_context(["1,5"])["unit"] is None


from app.services.evidence_guard import assess_classification_evidence


@pytest.mark.parametrize("text,cls", [
    ("PILLOW BLOCK BEARING UNIT", "pillow_block"),
    ("SQUARE FLANGE BEARING", "flange_unit"),
    ("QD BUSHING BORE KEYWAY", "hub_bushing"),
    ("PRECISION SHAFT", "shaft"),
    ("FOOT MOUNT BRACKET", "bracket"),
])
def test_placeholder_catalog_class_recognized(text, cls):
    g = assess_classification_evidence(
        {"raw_texts": [text], "view_count": 2}, [],
        {"part_type": "plate_with_holes", "length": 100.0,
         "width": 60.0, "height": 12.0, "holes": []})
    assert g["weak"] is True
    assert g["metrics"]["recognized_class"] == cls
    assert g["metrics"]["seeded_placeholder"] is True
    assert cls.replace("_", " ") in g["question"]


def test_real_plate_envelope_not_placeholder_routed():
    g = assess_classification_evidence(
        {"raw_texts": ["MOUNTING PLATE"], "view_count": 3}, [],
        {"part_type": "plate_with_holes", "length": 584.2,
         "width": 406.4, "height": 38.1,
         "holes": [{"diameter": 13.5}]})
    assert g["metrics"]["seeded_placeholder"] is False
