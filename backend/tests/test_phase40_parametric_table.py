"""Phase 40 synthetic parametric fixtures: table detection + envelope roles.

Varied generic layouts (decimal-comma, unit suffix/rows/above-header,
prime symbols, OCR numerals, ruled grid, outline OCR words) and
nonstandard envelope names bound by span axis + value relations.
No real-drawing data. Transfer argument: catalog sheets across
vendors share these table conventions; detection is by layout/unit/
span evidence, never sheet identity. Ambiguous forms stay unbound.
"""
import pytest

from app.services.catalog_builder import build_catalog_candidate
from app.services.parametric_table import (
    bind_variant, detect_parametric_sheet, detect_table_grid_regions,
    numeric_cell, symbol_of)
from app.services.symbol_span_binding import parse_symbol_label


def els(rows):
    out = []
    for y, cells in rows:
        for x, t in cells:
            out.append({"text": t,
                        "bbox": [x, y, x + max(8, len(t) * 6), y + 10]})
    return out


def table(rows, **kw):
    return detect_parametric_sheet(els(rows), **kw)


BASE = [(0, [(0, "Part"), (100, "L"), (200, "W"), (300, "H")]),
        (20, [(0, "P1"), (100, "100"), (200, "80"), (300, "20")]),
        (40, [(0, "P2"), (100, "120"), (200, "90"), (300, "25")])]


def test_decimal_comma_table():
    rows = [(0, [(0, "Part"), (100, "L"), (200, "W"), (300, "H")]),
            (20, [(0, "P1"), (100, "100,5"), (200, "80,0"),
                  (300, "20,5")]),
            (40, [(0, "P2"), (100, "120,5"), (200, "90,0"),
                  (300, "25,5")])]
    det = table(rows)
    assert det and bind_variant(det, "P1")["values"] == {
        "L": 100.5, "W": 80.0, "H": 20.5}


def test_list_cells_never_decimal_comma():
    # "9,10" hole-size lists with dot decimals elsewhere: no proof.
    assert numeric_cell("9,10") == (None, None)
    rows = [(0, [(0, "Part"), (100, "L"), (200, "W"), (300, "N")]),
            (20, [(0, "P1"), (100, "100.5"), (200, "80.0"),
                  (300, "9,10")]),
            (40, [(0, "P2"), (100, "120.5"), (200, "90.0"),
                  (300, "11,13")])]
    det = table(rows)
    assert det
    vals = bind_variant(det, "P1")["values"]
    assert vals["L"] == 100.5 and "N" not in vals


def test_unit_suffix_cells_mm_and_inch():
    rows = [(0, [(0, "Part"), (100, "L"), (200, "W"), (300, "H")]),
            (20, [(0, "P1"), (100, "100mm"), (200, "80mm"),
                  (300, "20mm")]),
            (40, [(0, "P2"), (100, "120mm"), (200, "90mm"),
                  (300, "25mm")])]
    det = table(rows)
    assert det["unit"] == "mm"
    assert bind_variant(det, "P1")["values"]["L"] == 100.0
    rows2 = [(0, [(0, "Part"), (100, "L"), (200, "W"), (300, "H")]),
             (20, [(0, "P1"), (100, '4"'), (200, '3"'), (300, '1"')]),
             (40, [(0, "P2"), (100, '5"'), (200, '4"'),
                   (300, '1.5"')])]
    det2 = table(rows2)
    assert det2["unit"] == "in"
    assert bind_variant(det2, "P1")["values"] == {
        "L": 101.6, "W": 76.2, "H": 25.4}


def test_mixed_suffix_converts_once():
    rows = [(0, [(0, "Part"), (100, "L"), (200, "W"), (300, "H")]),
            (20, [(0, "P1"), (100, "100mm"), (200, '3"'),
                  (300, "20mm")]),
            (40, [(0, "P2"), (100, "120mm"), (200, '4"'),
                  (300, "25mm")])]
    det = table(rows)
    assert det["unit"] == "mm"
    assert bind_variant(det, "P1")["values"]["W"] == 76.2


def test_per_row_unit_rows_merge_validated():
    rows = [(0, [(0, "Part"), (60, "Unit"), (140, "L"), (220, "W"),
                 (300, "H")]),
            (20, [(0, "P1"), (60, "mm"), (140, "100"), (220, "80"),
                  (300, "20")]),
            (40, [(0, "P1"), (60, "in"), (140, "3.94"), (220, "3.15"),
                  (300, "0.79")]),
            (60, [(0, "P2"), (60, "mm"), (140, "120"), (220, "90"),
                  (300, "25")]),
            (80, [(0, "P2"), (60, "in"), (140, "4.72"), (220, "3.54"),
                  (300, "0.98")])]
    det = table(rows)
    assert [v["id"] for v in det["variants"]] == ["P1", "P2"]
    assert bind_variant(det, "P1")["values"] == {
        "L": 100.0, "W": 80.0, "H": 20.0}


def test_unvalidated_inch_row_binds_converted_not_mm():
    rows = [(0, [(0, "Part"), (60, "Unit"), (140, "L"), (220, "W"),
                 (300, "H")]),
            (20, [(0, "P1"), (60, "mm"), (140, "100"), (220, "80"),
                  (300, "20")]),
            (40, [(0, "P1"), (60, "in"), (140, "9"), (220, "8"),
                  (300, "7")]),
            (60, [(0, "P2"), (60, "mm"), (140, "120"), (220, "90"),
                  (300, "25")])]
    det = table(rows)
    ids = [v["id"] for v in det["variants"]]
    assert "P1-in" in ids
    assert bind_variant(det, "P1-in")["values"]["L"] == 228.6


def test_unit_row_above_header():
    rows = [(0, [(100, "in"), (200, "in"), (300, "in")]),
            (20, [(0, "Part"), (100, "L"), (200, "W"), (300, "H")]),
            (40, [(0, "P1"), (100, "4"), (200, "3"), (300, "1")]),
            (60, [(0, "P2"), (100, "5"), (200, "4"), (300, "1.5")])]
    det = table(rows)
    assert det["unit"] == "in"
    assert bind_variant(det, "P1")["values"]["L"] == 101.6


def test_prose_in_above_header_is_not_unit():
    rows = [(0, [(0, "Dimensions"), (80, "in"), (110, "table")])] + [
        (y + 20, cells) for y, cells in BASE]
    det = table(rows)
    assert det["unit"] == "unknown"


def test_prime_and_dia_headers():
    rows = [(0, [(0, "Part"), (100, "ØD"), (200, "B'"), (300, "t")]),
            (20, [(0, "P1"), (100, "100"), (200, "80"), (300, "12")]),
            (40, [(0, "P2"), (100, "120"), (200, "95"), (300, "15")])]
    det = table(rows)
    assert det["symbols"] == ["D", "B'", "t"]
    assert symbol_of("B'") == "B'"
    # Prime column resolves exactly; bare B does not steal it.
    assert parse_symbol_label("B'", {"B'": 80.0})["symbol"] == "B'"
    assert parse_symbol_label("B'", {"B": 80.0})["symbol"] == "B"


def test_ocr_confusable_numerals():
    rows = [(0, [(0, "Part"), (100, "L"), (200, "W"), (300, "H")]),
            (20, [(0, "P1"), (100, "l00"), (200, "8O"), (300, "2O")]),
            (40, [(0, "P2"), (100, "120"), (200, "90"), (300, "25")])]
    det = table(rows)
    assert bind_variant(det, "P1")["values"] == {
        "L": 100.0, "W": 80.0, "H": 20.0}
    assert numeric_cell("IO") == (None, None)  # no true digit


def _grid_lines():
    lines = []
    for y in (0, 20, 40, 60):
        lines.append((40, y, 460, y))
    for x in (40, 160, 260, 360, 460):
        lines.append((x, 0, x, 60))
    return lines


def test_grid_region_detection_and_column_assignment():
    regions = detect_table_grid_regions(_grid_lines())
    assert len(regions) == 1 and regions[0]["cells"] == 12
    # Right-aligned values far from header centres: nearest-centre
    # alone would misassign; grid intervals assign by column.
    rows = [(5, [(50, "Part"), (170, "L"), (270, "W"), (370, "H")]),
            (25, [(50, "P1"), (240, "100"), (340, "80"), (440, "20")]),
            (45, [(50, "P2"), (240, "120"), (340, "90"), (440, "25")])]
    det = table(rows, grid_lines=_grid_lines())
    assert det and bind_variant(det, "P1")["values"] == {
        "L": 100.0, "W": 80.0, "H": 20.0}
    assert any("grid" in n for n in det["evidence"]["notes"])


def test_grid_rejects_drawing_geometry():
    lines = [(0, 0, 300, 0), (0, 50, 200, 50), (10, 90, 400, 90),
             (0, 0, 0, 90), (150, 0, 150, 40), (300, 20, 300, 90)]
    assert detect_table_grid_regions(lines) == []


def test_outline_ocr_words_detect_table():
    # OCR-sourced words (outline sheet) with confidences.
    elements = els(BASE)
    for e in elements:
        e["confidence"] = 0.92
        e["source"] = "ocr_outline"
    det = detect_parametric_sheet(elements, grid_lines=_grid_lines())
    assert det and bind_variant(det, "P2")["values"]["L"] == 120.0


def _dims(*specs):
    return [{"symbol": s, "axis": a, "view_type": v}
            for s, a, v in specs]


def test_span_axis_envelope_nonstandard_names():
    cand = build_catalog_candidate(
        {"X": 100, "Y": 80, "T": 12, "J": 60, "N": 9},
        dims=_dims(("X", "H", "top"), ("Y", "V", "top")),
        texts=["4xN"], variant="P1")
    assert cand and cand["spec"]["length"] == 100
    assert cand["spec"]["width"] == 80
    assert cand["spec"]["height"] == 12
    assert cand["remaining_symbols"] == []
    assert len(cand["spec"]["holes"]) == 4


def test_span_axis_envelope_thickness_by_front_span():
    cand = build_catalog_candidate(
        {"P": 100, "Q": 80, "R": 12, "J": 60, "N": 9},
        dims=_dims(("P", "H", "top"), ("Q", "V", "top"),
                   ("R", "V", "front")),
        texts=["4xN"], variant="P1")
    assert cand and cand["roles"]["thickness"]["symbol"] == "R"


def test_span_axis_envelope_refuses_ambiguous():
    # Two H-axis symbols: no unique envelope.
    cand = build_catalog_candidate(
        {"P": 100, "Q": 80, "R": 12, "J": 60, "N": 9},
        dims=_dims(("P", "H", "top"), ("J", "H", "top"),
                   ("Q", "V", "top"), ("R", "V", "front")),
        texts=["4xN"], variant="P1")
    assert cand is None
    # Larger unexplained symbol than the span envelope: refuse.
    cand = build_catalog_candidate(
        {"P": 100, "Q": 80, "R": 12, "J": 160, "N": 9},
        dims=_dims(("P", "H", "top"), ("Q", "V", "top"),
                   ("R", "V", "front")),
        texts=["4xN"], variant="P1")
    assert cand is None
    # No span evidence at all: names alone never bind.
    cand = build_catalog_candidate(
        {"P": 100, "Q": 80, "R": 12}, dims=[], texts=[],
        variant="P1")
    assert cand is None


def test_xyz_triple_needs_quantity():
    vals = {"X": 100, "Y": 80, "Z": 12, "J": 60, "N": 9}
    cand = build_catalog_candidate(vals, dims=[], texts=["4xN"],
                                   variant="P1")
    assert cand and cand["spec"]["height"] == 12
    assert build_catalog_candidate(vals, dims=[], texts=[],
                                   variant="P1") is None


def test_hole_spacing_span_target_name_free():
    # Spacing symbol "K" (not a standard spacing name) binds via its
    # hole-spacing span target geometry.
    dims = _dims(("L", "H", "top"), ("W", "V", "top"))
    dims.append({"symbol": "K", "axis": "H", "view_type": "top",
                 "tip1": [60, 60], "tip2": [140, 60]})
    circles = [{"cx": 60, "cy": 60, "diameter": 10},
               {"cx": 140, "cy": 60, "diameter": 10},
               {"cx": 60, "cy": 140, "diameter": 10},
               {"cx": 140, "cy": 140, "diameter": 10}]
    cand = build_catalog_candidate(
        {"L": 100, "W": 80, "t": 12, "K": 60, "N": 9},
        dims=dims, texts=["4xN"], variant="P1",
        depiction={"views": [{"view_type": "top",
                              "bbox": [0, 0, 200, 200],
                              "circles": circles}]})
    assert cand and cand["roles"]["hole_spacing"]["symbol"] == "K"
    assert cand["remaining_symbols"] == []
