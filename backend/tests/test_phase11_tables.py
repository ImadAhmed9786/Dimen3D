"""Phase 11 worker C: table-parse completeness / classification regression.

HELD_01 Misumi unclassified regressed 38->94 in Phase 10 because view
segmentation stopped excluding the catalog charts and dense-table
exclusion never triggered there; the classifier also ignored
excluded_boxes. HELD_05 SMC CUJ prose/part-code drowning, HELD_06 SMC
MLGC garbled variant codes, HELD_12 Ohio DOT glyph fragments.
Dimensional tokens must stay blocking throughout.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.callout_classifier import classify_remaining_callouts
from app.services.parametric_table import (
    detect_parametric_sheet,
    is_range_or_list_cell,
    symbol_of,
)


def _classify(texts, boxes=None):
    res = classify_remaining_callouts(
        [{"text": t, "bbox": None} for t in texts], boxes)
    non_geo = {x["text"]: x["category"] for x in res["non_geometric_callouts"]}
    unclassified = [x["text"] for x in res["unclassified_callouts"]]
    return non_geo, unclassified


def test_catalog_codes_and_fragments_classify():
    samples = {
        "KJS02-M3": "catalog_meta",          # thread tail of a part code
        "hexagon KJS04-M3": "catalog_meta",  # descriptor + code merged cell
        "Male KJH23-M5": "catalog_meta",
        "fitting M-5AU-3&4&6": "catalog_meta",
        "CLM2": "catalog_meta",              # model/series code
        "CQ2": "catalog_meta",
        "H7NF": "catalog_meta",
        "WELDING, OR A709": "catalog_meta",
        "D-\ue06d": "catalog_meta",          # glyph placeholder in model pattern
        "-\u0058\ue06d": "catalog_meta",
        "SEE NOTE 2.": "general_note",
        "PER C&MS 711.21": "general_note",
        "1978, 1979, 1980, AND 1981": "catalog_meta",
        "Specific Product Precautions 4": "prose_heading",
        "(mm)": "spec_table_text",
        "(kg)": "spec_table_text",
        "—": "spec_table_cell",
        "-Z": "catalog_meta",
        "OF": "prose_note",
        '"': "glyph_symbol",
        "3-wire (PNP)": "spec_table_text",
        "100 V or less A90V": "spec_table_text",
        "Nil 2 pcs.": "spec_table_text",
        "O.D. x I.D.": "spec_table_text",
        "CC=Specify 1mm Increment": "prose_note",
        "E1≤CC≤50": "spec_table_text",
        "4-Hole specification": "prose_heading",
        "HRCZA - SSB - A80 - B60 - T6 - L60": "catalog_meta",
        "- M6": "catalog_meta",
        "2 -1725": "catalog_meta",
    }
    non_geo, unclassified = _classify(list(samples))
    assert unclassified == [], unclassified
    for text, category in samples.items():
        assert non_geo[text] == category, (text, non_geo.get(text))


def test_dimensional_tokens_still_block():
    # Phase 12: explicit-unit / fit / quantity / angle tokens classify as
    # BOUND dimensions (reconciled downstream; unmatched bound dims block).
    bound = ["±0.1", "100 mm", "1 \"", "2\"", "4xØ10", "36h7", "H7", "10°"]
    dimensional = [
        "36", "125", "651", "10-20", "C \"",
        "Ø10", "øT", "R5", "H7/g6", "dH7", "D1",
        "E10", "L=120", "100 x 60", "D +0.2", "4-C2",
        "2 x O through", "4 x øAK hole", "3\" MIN. CLEARANCE",
        "M8x1.25 pilot hole depth", "The shaft diameter is 36 mm",
        "Weight 2.5 kg", "premium D1 flange", "N", "BZ", "AP∗", "CU",
    ]
    non_geo, unclassified = _classify(dimensional + bound)
    assert set(unclassified) == set(dimensional), non_geo
    assert all(t in non_geo for t in bound), non_geo


def test_sentence_mentioning_symbol_is_prose():
    non_geo, unclassified = _classify([
        "When SS and B16, T19 not selectable with this combination fitted",
    ])
    assert unclassified == []
    assert list(non_geo.values()) == ["prose_note"]


def _cell(text, x, y, w=26.0, h=7.0):
    return {"text": text, "bbox": [x, y, x + w, y + h]}


def test_dense_table_grid_cells_classify_but_protected_dims_block():
    entries = []
    # 5 rows x 4 cols of variant/spec cells (ranges, lists, bare numbers).
    rows = [
        ["15~32", "9, 10", "6", "SS"],
        ["38~65", "12", "16, 19", "SU"],
        ["75~100", "9, 10", "12", "SS"],
        ["125", "16, 19", "6", "SU"],
        ["30~50", "12", "9, 10", "SS"],
    ]
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            entries.append(_cell(text, 400 + c * 60, 200 + r * 14))
    # Protected dimensional callouts inside the same grid area stay blocking.
    entries.append(_cell("Ø10", 400, 200 + 5 * 14))
    entries.append(_cell("100 mm", 460, 200 + 5 * 14))
    # Isolated dimension label far from the grid stays blocking.
    entries.append(_cell("42", 60, 60))
    res = classify_remaining_callouts(entries)
    unclassified = [x["text"] for x in res["unclassified_callouts"]]
    assert sorted(unclassified) == ["100 mm", "42", "Ø10"], unclassified
    cats = {x["category"] for x in res["non_geometric_callouts"]}
    # Single digits may already be zone_grid by the Phase 4 rule.
    assert cats <= {"spec_table_cell", "zone_grid"}, cats
    assert "spec_table_cell" in cats


def test_sparse_drawing_labels_do_not_form_table():
    # Symbol labels scattered on a drawing: no dense data grid.
    entries = [
        _cell(t, 40 + (i % 4) * 90, 100 + (i // 4) * 55, w=14)
        for i, t in enumerate(
            ["N", "BZ", "Q", "GR", "GL", "AL", "I", "X", "AJ", "AG", "WH", "AM"])
    ]
    res = classify_remaining_callouts(entries)
    assert len(res["unclassified_callouts"]) == len(entries)


def test_excluded_boxes_honoured():
    entries = [
        _cell("15~32", 410, 210),
        _cell("Ø10", 470, 210),
        _cell("42", 60, 60),
    ]
    boxes = [{"kind": "dense_table", "bbox": [400, 200, 560, 260]}]
    res = classify_remaining_callouts(entries, boxes)
    non_geo = {x["text"]: x["category"] for x in res["non_geometric_callouts"]}
    assert non_geo == {"15~32": "spec_table_cell", "Ø10": "spec_table_cell"}
    assert [x["text"] for x in res["unclassified_callouts"]] == ["42"]
    # Non-table excluded regions never swallow a protected dimension.
    boxes = [{"kind": "general_notes", "bbox": [400, 200, 560, 260]}]
    res = classify_remaining_callouts(entries, boxes)
    assert "Ø10" in [x["text"] for x in res["unclassified_callouts"]]


def _el(text, x, y):
    return {"text": text, "bbox": [x - 8, y - 4, x + 8, y + 4]}


def test_range_list_rows_accepted_as_variants_without_binding():
    els = []
    els += [_el("Code", 60, 100), _el("A", 200, 100),
            _el("B", 280, 100), _el("T", 360, 100)]
    els += [_el("P1", 60, 120), _el("25", 200, 120),
            _el("15~32", 280, 120), _el("9,10", 360, 120)]
    els += [_el("P2", 60, 140), _el("38", 200, 140),
            _el("38~65", 280, 140), _el("12", 360, 140)]
    els += [_el("P3", 60, 160), _el("50", 200, 160),
            _el("75~100", 280, 160), _el("16,19", 360, 160)]
    det = detect_parametric_sheet(els)
    assert det is not None
    assert [v["id"] for v in det["variants"]] == ["P1", "P2", "P3"]
    # Ranges/lists recorded, never bound as a single value.
    assert det["variants"][0]["values"] == {"A": 25.0}
    assert det["variants"][0]["non_binding_cells"] == {"B": "15~32", "T": "9,10"}
    assert det["variants"][1]["values"] == {"A": 38.0, "T": 12.0}


def test_footnote_and_greek_symbols():
    assert symbol_of("AP∗") == "AP"
    assert symbol_of("U∗1") == "U"
    assert symbol_of("Wθ") == "Wθ"
    assert symbol_of("θ") == "θ"
    assert is_range_or_list_cell("15~32")
    assert is_range_or_list_cell("9,10")
    assert not is_range_or_list_cell("25")
    assert not is_range_or_list_cell("M8")
