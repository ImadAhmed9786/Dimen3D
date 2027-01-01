"""Phase 25: catalog annotation roles, table-cell guard, parametric ids."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.callout_classifier import classify_remaining_callouts
from app.services.ocr_engine import extract_dimensions_from_texts
from app.services.blind_reconstructor import (
    _guard_table_cell_dims, _guard_catalog_number_dims)
from app.services.parametric_table import bind_variant
from app.services.feature_dim_graph import build_feature_dim_graph


def _classify(texts):
    return classify_remaining_callouts([{"text": t} for t in texts])


def test_setscrew_and_keyway_bound_not_unclassified():
    r = _classify(["TWO, 3/8 - 16 SETSCREW", "1/4 X 1/8 KEYWAY"])
    assert r["unclassified_callouts"] == []
    kinds = {b["kind"]: b for b in r["bound_callouts"]}
    assert kinds["setscrew_callout"]["quantity"] == 2
    assert abs(kinds["setscrew_callout"]["value_mm"] - 9.525) < 0.01
    assert abs(kinds["keyway_callout"]["width_mm"] - 6.35) < 0.01
    assert abs(kinds["keyway_callout"]["depth_mm"] - 3.175) < 0.01


def test_catalog_annotation_roles():
    texts = ['1/2" Thickness', 'Hole, 1 1/8"', '6" Dia.', ".468 typ.",
             ".343 r.", ".203 dia. (2) req’d", "15018-2", "45 ˚",
             "+0.0005”", "Upto 1”", "10 ga. Plate", "EE NPT (2)",
             'J=F/2', '"L"', "40, 60, 90", "5 UT 25%", "Page 50",
             "1 Model", "Backer Ring 3", '3/8" x 2" Slots',
             'Height 5"', "SeismicMount PR 6144", "4 Specifications",
             "Pressure 20°", "(less than 187HB)", "1mm=0.03937inch",
             "mm", "Thread, 8\"", 'Plate, 6" Dia. (Typ.)',
             "1 Base diameter d1", "2 Thread d2"]
    r = _classify(texts)
    assert r["unclassified_callouts"] == [], r["unclassified_callouts"]


def test_parametric_symbol_context_bound():
    # Symbol labels + size-table evidence (bound symbol relation).
    r = _classify(["W", "W2", "H1", "(W1)", "h k", "2×N", "J=F/2"])
    assert r["unclassified_callouts"] == []
    assert all(b["kind"] == "parametric_symbol"
               for b in r["bound_callouts"])


def test_fraction_and_decimal_extraction():
    def vals(t):
        return [(d["value"], d["unit"])
                for d in extract_dimensions_from_texts([{"text": t}])]
    assert vals('1/2"') == [(0.5, "in")]
    assert vals('1 1/2"') == [(1.5, "in")]
    assert vals("3/8 X 3/16") == [(0.375, "in"), (0.1875, "in")]
    # Bare decimals are decimals, never thousands.
    assert vals("2.250") == [(2.25, "mm")]
    assert vals("0.626") == []
    # Explicit metric thousands still converts.
    assert vals("1.298mm") == [(1298.0, "mm")]


def _grid_texts():
    texts = []
    for row in range(6):
        for col, val in enumerate(
                ["108", "83", "18", "13", "30", "M10"]):
            texts.append({"text": val, "x": 100.0 + col * 60,
                          "y": 300.0 + row * 36})
    texts.append({"text": "25", "x": 40.0, "y": 100.0})
    return texts


def test_table_cell_dims_guarded():
    texts = _grid_texts()
    dims = extract_dimensions_from_texts(texts, default_unit="mm")
    guarded = _guard_table_cell_dims(dims, texts)
    assert "108" in guarded and "M10" in guarded
    by_raw = {d["raw_text"]: d for d in dims}
    assert by_raw["108"]["confidence"] <= 0.40
    assert by_raw["25"]["confidence"] > 0.40


def test_zone_and_catalog_numbers_guarded():
    texts = []
    for i, letter in enumerate("ABCD"):
        texts.append({"text": letter, "x": 10.0, "y": 50.0 + i * 100})
        texts.append({"text": letter, "x": 900.0, "y": 50.0 + i * 100})
    for n in "123456":
        texts.append({"text": n, "x": 100.0 + int(n) * 100, "y": 10.0})
        texts.append({"text": n, "x": 100.0 + int(n) * 100, "y": 700.0})
    texts += [{"text": "3100", "x": 100.0, "y": 400.0},
              {"text": "Sprocket", "x": 160.0, "y": 400.0},
              {"text": "Drive", "x": 240.0, "y": 400.0}]
    dims = extract_dimensions_from_texts(texts, default_unit="mm")
    guarded = _guard_catalog_number_dims(dims, texts)
    assert "3" in guarded and "3100" in guarded


def test_variant_id_renaming_and_binding():
    detection = {
        "symbols": ["L", "J"], "unit": "mm", "fit_classes": {},
        "variants": [
            {"id": "row-1", "label": "Row 1 (PR; L=108, J=83)",
             "values": {"L": 108.0, "J": 83.0}}],
        "tables": []}
    bound = bind_variant(detection, "row-1")
    assert bound["values"] == {"L": 108.0, "J": 83.0}
    assert all(d["kind"] == "parametric_symbol"
               for d in bound["dimensions"])


def test_parametric_value_consumption_unique_match():
    feats = [{"id": "env", "feature_type": "outer_envelope",
              "params": {"length_mm": 108.0, "width_mm": 83.0,
                         "height_mm": 30.0}}]
    dims = [
        {"kind": "parametric_symbol", "symbol": "L", "label": "L",
         "value": 108.0, "unit": "mm", "raw_text": "L=108",
         "source": "engineer_confirmed", "confidence": 1.0},
        {"kind": "parametric_symbol", "symbol": "N", "label": "N",
         "value": 12.0, "unit": "mm", "raw_text": "N=12",
         "source": "engineer_confirmed", "confidence": 1.0}]
    g = build_feature_dim_graph(feats, dims)
    assert len(g["unassigned_dimensions"]) == 1
    assert g["unassigned_dimensions"][0]["raw_text"] == "N=12"
    assert len(g["features"][0]["associated_dimensions"]) == 1
