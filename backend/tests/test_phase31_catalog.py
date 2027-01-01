"""Phase 31: catalog-class builders, symbol binding, glyph confusables."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.catalog_builder import build_catalog_candidate
from app.services.parametric_table import bind_variant, resolve_symbol


def test_resolve_symbol_confusables_unique_only():
    vals = {"A0": 40.2, "A1": 13.0, "L": 108.0}
    assert resolve_symbol("Ao", vals) == "A0"
    assert resolve_symbol("Al", vals) == "A1"
    assert resolve_symbol("A1", vals) == "A1"
    assert resolve_symbol("Zz", vals) is None
    # Ambiguous normalization binds neither.
    assert resolve_symbol("Ao", {"A0": 1.0, "AO": 2.0}) is None


def test_bind_variant_dual_row_mm_under_inch_header():
    det = {"symbols": ["L", "J", "A"], "unit": "in", "fit_classes": {},
           "variants": [
               {"id": "V1", "label": "V1",
                "values": {"L": 101.6, "J": 73.0, "A": 58.7}},
               {"id": "row-2", "label": "inch",
                "values": {"L": 4.0, "J": 2.875, "A": 2.3125}}],
           "tables": []}
    det["tables"] = [{"symbols": det["symbols"], "unit": "in",
                      "fit_classes": {}, "variants": det["variants"]}]
    bound = bind_variant(det, "V1", units_hint="in")
    assert bound["values"]["L"] == 101.6  # not converted twice
    bound2 = bind_variant(det, "row-2", units_hint="in")
    assert abs(bound2["values"]["L"] - 101.6) < 0.01


def test_square_flange_unit_builder():
    vals = {"L": 108.0, "J": 83.0, "A2": 18.0, "A1": 13.0, "A": 30.0,
            "N": 12.0, "A0": 40.2, "B": 38.1, "S": 15.9}
    dims = [{"raw_text": "A0", "kind": "diameter", "value": 40.2},
            {"raw_text": "L", "kind": "length", "axis": "H",
             "view_type": "top", "value": 108.0}]
    cand = build_catalog_candidate(
        vals, dims=dims, texts=["Square flange unit", "4-N"],
        variant="V05")
    assert cand is not None
    spec = cand["spec"]
    assert (spec["length"], spec["width"], spec["height"]) == (108.0, 108.0, 13.0)
    assert len(spec["holes"]) == 4
    assert all(h["diameter"] == 12.0 for h in spec["holes"])
    assert {abs(h["x"]) for h in spec["holes"]} == {41.5}
    # Boss from total height A minus flange thickness A1.
    assert spec["operations"] and spec["operations"][0]["params"]["depth"] == 17.0
    assert set(cand["remaining_symbols"]) == {"A2"}  # B/S assembly (Phase 32)
    assert "A2=18" in cand["question"]


def test_oval_two_bolt_flange_builder_varied():
    vals = {"a": 140.0, "b": 80.0, "e": 100.0, "g": 14.0, "s": 13.0,
            "Z": 40.0, "Bi": 30.0}
    cand = build_catalog_candidate(
        vals, texts=["Two-bolt flange units"], variant="V2")
    spec = cand["spec"]
    assert (spec["length"], spec["width"], spec["height"]) == (140.0, 80.0, 14.0)
    assert len(spec["holes"]) == 2
    assert {h["x"] for h in spec["holes"]} == {-50.0, 50.0}
    assert set(cand["remaining_symbols"]) == {"Z"}  # Bi assembly (Phase 32)


def test_linear_block_builder():
    vals = {"H": 28.0, "W": 34.0, "B": 26.0, "C": 26.0, "L": 61.4,
            "L1": 39.4, "N": 9.5, "T": 6.0}
    cand = build_catalog_candidate(
        vals, texts=["Linear guideway block", "4-Mxl"], variant="B15")
    spec = cand["spec"]
    assert spec["part_type"] == "block"
    assert (spec["length"], spec["width"], spec["height"]) == (61.4, 34.0, 28.0)
    # No hole-diameter symbol bound (M thread not in row): no holes
    # guessed, spacing symbols remain blocking.
    assert spec["holes"] == []
    assert "C" in cand["remaining_symbols"]


def test_block_hole_pattern_two_spacings():
    vals = {"H": 30.0, "W": 44.0, "B": 32.0, "C": 36.0, "L": 77.5,
            "N": 6.0}
    cand = build_catalog_candidate(
        vals, texts=["block", "4-N"], variant="B20")
    spec = cand["spec"]
    assert len(spec["holes"]) == 4
    assert {abs(h["x"]) for h in spec["holes"]} == {18.0}
    assert {abs(h["y"]) for h in spec["holes"]} == {16.0}
    assert cand["remaining_symbols"] == []
    assert cand["question"] is None


def test_hub_builder():
    vals = {"D": 76.2, "P": 73.025, "L": 25.4, "T": 3.58}
    cand = build_catalog_candidate(
        vals, texts=["Weld-on hub"], variant="H1")
    spec = cand["spec"]
    assert spec["part_type"] == "cylinder_flange"
    assert spec["outer_diameter"] == 76.2 and spec["height"] == 25.4
    assert set(cand["remaining_symbols"]) == {"P", "T"}


def test_angle_bracket_builder():
    vals = {"A": 55.0, "B": 71.5, "C": 30.0, "t": 1.5}
    cand = build_catalog_candidate(
        vals, texts=["Angle bracket"], variant="E55")
    spec = cand["spec"]
    assert spec["part_type"] == "l_bracket"
    assert (spec["length"], spec["width"], spec["height"]) == (55.0, 30.0, 71.5)
    assert spec["wall_thickness"] == 1.5
    assert cand["remaining_symbols"] == []


def test_pillow_block_envelope_and_bore():
    vals = {"L": 150.0, "W": 60.0, "H": 80.0, "J": 120.0, "N": 14.0,
            "d": 40.0, "h": 42.0}
    cand = build_catalog_candidate(
        vals, texts=["Pillow block bearing unit", "2-N"], variant="P40")
    spec = cand["spec"]
    assert spec["part_type"] == "block"
    assert (spec["length"], spec["width"], spec["height"]) == (150.0, 60.0, 80.0)
    dias = sorted(h["diameter"] for h in spec["holes"])
    assert dias == [14.0, 14.0, 40.0]
    assert cand["remaining_symbols"] == []  # h center-height datum (Phase 32)


def test_ambiguous_or_incomplete_row_no_build():
    # No envelope symbol pair: placeholder stands.
    assert build_catalog_candidate(
        {"X": 10.0, "Y": 20.0, "Z": 30.0}, texts=["flange"]) is None
    # Spacing outside envelope: holes unbind, envelope still binds.
    vals = {"L": 80.0, "J": 95.0, "A1": 10.0, "N": 12.0}
    cand = build_catalog_candidate(vals, texts=["flange unit", "4-N"])
    assert cand["spec"]["holes"] == []
    assert "J" in cand["remaining_symbols"]


def test_catalog_spec_builds_solid():
    from app.schemas import ParametricModelSpec
    from app.services.cad_engine import build_solid_part as build_solid
    vals = {"L": 108.0, "J": 83.0, "A1": 13.0, "A": 30.0, "N": 12.0,
            "A0": 40.2}
    dims = [{"raw_text": "A0", "kind": "diameter", "value": 40.2}]
    cand = build_catalog_candidate(
        vals, dims=dims, texts=["Square flange unit", "4-N"])
    spec = ParametricModelSpec(**cand["spec"])
    part, log = build_solid(spec)
    assert part is not None and part.volume > 0
    assert not [e for e in log if e.get("status") == "failed"]


def test_duplicate_symbol_outlier_folds_only_with_inlier_twin():
    from app.services.dim_line_parser import _fold_duplicate_symbol_outliers
    dims = [
        {"raw_text": "g", "value_mm": 11.11, "axis": "V",
         "scale_outlier": False, "callout_delta_mm": 0.05,
         "crosscheck_tol_mm": 0.1, "measured_mm": 11.06},
        {"raw_text": "g", "value_mm": 11.11, "axis": "V",
         "scale_outlier": True, "callout_delta_mm": 10.31,
         "crosscheck_tol_mm": 0.1, "measured_mm": 21.42},
        {"raw_text": "Z", "value_mm": 33.07, "axis": "V",
         "scale_outlier": True, "callout_delta_mm": 4.8,
         "crosscheck_tol_mm": 0.1, "measured_mm": 28.27},
    ]
    issues = [
        "Label-span mismatch (scale outlier) in view 'side': label "
        "'g' = 11.11 mm but its paired span measures 21.42 mm (x)",
        "Label-span mismatch (scale outlier) in view 'side': label "
        "'Z' = 33.07 mm but its paired span measures 28.27 mm (x)",
    ]
    out = _fold_duplicate_symbol_outliers(dims, issues)
    assert len(out) == 1 and "'Z'" in out[0]
    assert dims[1].get("duplicate_depiction") is True


def test_bind_variant_geometry_table_wins_over_load_subtable():
    geo = {"symbols": ["L", "A", "J", "N", "A1", "A0"], "unit": "mm",
           "fit_classes": {},
           "variants": [{"id": "V1", "label": "V1", "values": {
               "L": 86.0, "A": 25.5, "J": 64.0, "N": 12.0,
               "A1": 12.0, "A0": 33.3, "Cr": 12800.0}}]}
    load = {"symbols": ["A0", "L"], "unit": "unknown", "fit_classes": {},
            "variants": [{"id": "V1", "label": "V1",
                          "values": {"A0": 31.0, "L": 6600.0}}]}
    det = {"symbols": geo["symbols"], "unit": "mm", "fit_classes": {},
           "variants": geo["variants"], "tables": [geo, load]}
    bound = bind_variant(det, "V1", units_hint="mm")
    assert bound["values"]["L"] == 86.0
    assert bound["values"]["A0"] == 33.3
    assert "Cr" not in bound["values"]
    assert bound["non_geometric_symbols"] == ["Cr"]
    assert bound["ambiguous_symbols"] == []


def test_mixed_fraction_cells_and_round_flange():
    from app.services.parametric_table import numeric_value
    assert numeric_value("1-3/32") == 1.09375
    assert numeric_value("15~32") is None
    vals = {"L": 27.78, "M": 88.9, "N": 8.73, "R": 36.51}
    dims = [{"raw_text": "M", "kind": "length", "axis": "H",
             "view_type": "front", "value": 88.9},
            {"raw_text": "L", "kind": "height", "axis": "V",
             "view_type": "side", "value": 27.78}]
    cand = build_catalog_candidate(
        vals, dims=dims, texts=["One piece flange"], variant="F05")
    spec = cand["spec"]
    assert spec["part_type"] == "cylinder_flange"
    assert spec["outer_diameter"] == 88.9
    assert spec["boss_diameter"] == 36.51
    assert abs(spec["boss_height"] - 19.05) < 0.01
    assert "bore/thread" in cand["question"]
    # Without span evidence the shape does not bind.
    assert build_catalog_candidate(
        vals, texts=["One piece flange"]) is None
