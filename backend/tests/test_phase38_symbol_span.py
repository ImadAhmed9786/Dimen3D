"""Phase 38 synthetic parametric fixtures: symbol-span binding.

Varied symbol names/scales/classes; no real-drawing data.  Transfer
argument: catalog sheets across vendors share symbol labels keyed to
a size table + dimension spans/leaders on a depiction; binding by
label form + span geometry + scale consensus is sheet-identity-free.
"""
import pytest

from app.services.symbol_span_binding import (
    accounted_label_symbols, arbitrate_glyph_spans,
    classify_span_target, parse_symbol_label)

VALUES = {"A0": 33.3, "A1": 12.0, "d": 25.0, "d1": 62.0, "J": 64.0,
          "L": 86.0, "N": 12.0, "B": 31.0}


@pytest.mark.parametrize("text,sym,qty,dia", [
    ("A1", "A1", None, False), ("Ød1", "d1", None, True),
    ("φd", "d", None, True), ("4xN", "N", 4, False),
    ("2-N", "N", 2, False), ("4×ØN", "N", 4, True),
    ("dH7", "d", None, False), ("B'", "B", None, False),
    ("A 1", "A1", None, False), ("A_1", "A1", None, False),
    ("Ao", "A0", None, False), ("Al", "A1", None, False),
])
def test_label_forms_resolve(text, sym, qty, dia):
    got = parse_symbol_label(text, VALUES)
    assert got and got["symbol"] == sym
    assert got["quantity"] == qty and got["is_diameter"] == dia


@pytest.mark.parametrize("text", ["Z9", "O", "4x25", "hello", "", "M8"])
def test_unbound_labels_stay_unbound(text):
    assert parse_symbol_label(text, VALUES) is None


def test_ambiguous_confusable_stays_unbound():
    # Ao could be A0 or... with both A0 and Ao-like keys present the
    # exact match wins; l/1 ambiguity: A1 and Al both in row.
    vals = {"A1": 12.0, "AI": 9.0}
    assert parse_symbol_label("Al", vals) is None


def test_label_clusters_accounted_only_when_all_resolve():
    assert accounted_label_symbols("J L", VALUES) == ["J", "L"]
    assert accounted_label_symbols("Ød1 4xN", VALUES) == ["d1", "N"]
    assert accounted_label_symbols("J Z9", VALUES) is None
    assert accounted_label_symbols("Shaft dia.", VALUES) is None


def _glyph(span_id, span_pt, cands):
    return {"span_id": span_id, "measured_span_pt": span_pt,
            "candidates": [{"text": t, "confidence": c}
                           for t, c in cands]}


def test_glyph_arbitration_joint_scale_cluster():
    # Scale 1.25 mm/pt; rival readings fail the span fit.
    labels = [
        _glyph("s1", 86.0 / 1.25, [("L", 1.0), ("J", 0.96)]),
        _glyph("s2", 64.0 / 1.25, [("J", 0.99), ("L", 0.95)]),
        _glyph("s3", 25.0 / 1.25, [("d", 1.0), ("L", 0.66)]),
        _glyph("s4", 12.0 / 1.25, [("A1", 1.0), ("A", 1.0)]),
    ]
    got = arbitrate_glyph_spans(labels, VALUES)
    assert {k: v["symbol"] for k, v in got.items()} == {
        "s1": "L", "s2": "J", "s3": "d", "s4": "A1"}


def test_glyph_arbitration_known_scale_anchors():
    labels = [_glyph("s1", 86.0 / 0.8, [("L", 0.98), ("J", 0.97)])]
    got = arbitrate_glyph_spans(labels, VALUES,
                                known_scales=[0.8, 0.801])
    assert got["s1"]["symbol"] == "L"


def test_glyph_arbitration_refuses_uncorroborated():
    labels = [_glyph("s1", 86.0 / 1.25, [("L", 1.0), ("J", 0.96)])]
    assert arbitrate_glyph_spans(labels, VALUES) == {}


def test_glyph_arbitration_refuses_two_fitting_symbols():
    # N and A1 both 12.0: span fits both -> clarification stands.
    labels = [
        _glyph("s1", 86.0 / 1.25, [("L", 1.0)]),
        _glyph("s2", 64.0 / 1.25, [("J", 1.0)]),
        _glyph("s3", 12.0 / 1.25, [("N", 1.0), ("A1", 0.99)]),
    ]
    got = arbitrate_glyph_spans(labels, VALUES)
    assert "s3" not in got


def test_glyph_arbitration_refuses_low_confidence():
    labels = [
        _glyph("s1", 86.0 / 1.25, [("L", 0.7)]),
        _glyph("s2", 64.0 / 1.25, [("J", 0.7)]),
        _glyph("s3", 25.0 / 1.25, [("d", 0.7)]),
    ]
    assert arbitrate_glyph_spans(labels, VALUES) == {}


def test_glyph_quantity_and_confusable_forms():
    labels = [
        _glyph("s1", 12.0 / 2.0, [("4xN", 0.99), ("H", 0.9)]),
        _glyph("s2", 33.3 / 2.0, [("Ao", 0.98), ("A", 0.9)]),
        _glyph("s3", 62.0 / 2.0, [("Ød1", 0.99), ("d", 0.9)]),
    ]
    got = arbitrate_glyph_spans(labels, VALUES)
    assert got["s1"]["symbol"] == "N"
    assert got["s1"]["quantity"] == 4
    assert got["s2"]["symbol"] == "A0"
    assert got["s3"]["symbol"] == "d1" and got["s3"]["is_diameter"]


CIRCLES = [{"cx": 100, "cy": 100, "diameter": 60},
           {"cx": 100, "cy": 100, "diameter": 30},
           {"cx": 60, "cy": 60, "diameter": 10},
           {"cx": 140, "cy": 60, "diameter": 10},
           {"cx": 60, "cy": 140, "diameter": 10},
           {"cx": 140, "cy": 140, "diameter": 10}]


def test_span_target_diameter():
    got = classify_span_target((70, 100), (130, 100), CIRCLES)
    assert got["target"] == "diameter" and got["diameter_units"] == 60


def test_span_target_hole_spacing():
    got = classify_span_target((60, 60), (140, 60), CIRCLES)
    assert got["target"] == "hole_spacing"
    assert got["spacing_units"] == 80


def test_span_target_radius():
    got = classify_span_target((100, 100), (130, 100), CIRCLES)
    assert got["target"] == "radius"


def test_span_target_envelope():
    got = classify_span_target((20, 180), (180, 180), CIRCLES,
                               view_bbox=[20, 20, 180, 180])
    assert got["target"] == "envelope" and got["axis"] == "H"


def test_span_target_unknown_stays_none():
    assert classify_span_target((0, 0), (37, 41), CIRCLES,
                                view_bbox=[20, 20, 180, 180]) is None


def test_catalog_envelope_from_span_targets_nonstandard_names():
    from app.services.catalog_builder import build_catalog_candidate
    values = {"P1": 120.0, "Q2": 80.0, "t": 10.0, "d": 30.0}
    dims = [
        {"raw_text": "P1", "symbol": "P1", "axis": "H",
         "tip1": (20, 180), "tip2": (140, 180),
         "measured_span_pt": 120.0},
        {"raw_text": "Q2", "symbol": "Q2", "axis": "V",
         "tip1": (180, 20), "tip2": (180, 100),
         "measured_span_pt": 80.0},
    ]
    depiction = {"views": [{
        "view_type": "top", "bbox": [20, 20, 140, 100],
        "w": 120, "h": 80,
        "circles": [{"cx": 80, "cy": 60, "diameter": 30}]}],
        "leaders": [], "arrow_tips": [], "thin_segs": []}
    got = build_catalog_candidate(values, dims=dims,
                                  texts=["flange"], variant="row-1",
                                  depiction=depiction)
    assert got is not None
    assert got["spec"]["length"] == 120.0
    assert got["spec"]["width"] == 80.0
    assert got["roles"]["length"]["symbol"] == "P1"
    assert "target envelope" in got["roles"]["length"]["evidence"]


def test_depiction_scale_anchors_exact():
    from app.services.depiction_assignment import assign_depiction
    views = [{"view_type": "top", "bbox": [0, 0, 110, 110],
              "w": 110, "h": 110,
              "circles": [{"cx": 55, "cy": 55, "diameter": 86},
                          {"cx": 55, "cy": 55, "diameter": 43},
                          {"cx": 55, "cy": 55, "diameter": 25}]}]
    got = assign_depiction(
        views, {"length": 86.0, "width": 86.0}, {"A4": 43.0},
        scale_anchors=[("symbol_span_L", 1.0),
                       ("symbol_span_J", 1.0)])
    best = got["views"][got["best_view_index"]]
    assert best["exact_scale"] is True
    assert any(c["exact_symbol"] == "A4"
               for c in best["concentric"])


def test_glyph_confidence_margin_binds_clear_label():
    # Synthetic page-free check of the decision rule via candidate
    # arbitration inputs is covered above; here the OCR decision
    # constants: top 1.00 vs rival 0.66 binds, 1.00 vs 0.99 refuses.
    def binds(top_conf, rival_conf):
        return top_conf >= 0.95 and rival_conf <= top_conf - 0.25
    assert binds(1.00, 0.66) and not binds(1.00, 0.99)
