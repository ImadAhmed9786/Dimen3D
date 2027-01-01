"""Phase 22: geometry assignment — frame grid, ordinate chains,
diameter-to-step assignment margin, shaft groove/keyway binding,
title-block sheet-size/approval filtering, OCR-word BOM."""
from app.services.bom_extraction import (
    assess_assembly_sheet, lines_from_ocr_words)
from app.services.callout_classifier import classify_remaining_callouts
from app.services.geometry_assignment import (
    assign_diameters_to_steps, detect_ordinate_chains,
    frame_grid_indexes, profile_closure_metrics, view_pairing_score)
from app.services.turned_shaft_engine import bind_shaft_datums


def _words(specs):
    return [(x, y, x + 10, y + 10, t) for x, y, t in specs]


def test_frame_grid_mirrored_sequence_only():
    specs = []
    for i, n in enumerate("12345678"):
        specs.append((100 + i * 140, 15, n))
        specs.append((100 + i * 140, 815, n))
    for i, ch in enumerate("ABCDEF"):
        specs.append((15, 90 + i * 130, ch))
        specs.append((1165, 90 + i * 130, ch))
    specs.append((500, 400, "25"))   # real dimension, centre sheet
    specs.append((600, 400, "3"))    # lone repeat, no mirror pair
    words = _words(specs)
    frame = frame_grid_indexes(words)
    texts = [words[i][4] for i in frame]
    assert texts.count("3") == 2          # frame 3s, not centre 3
    assert "25" not in texts
    assert len(frame) == 28


def test_ordinate_chain_affine_with_outlier_and_secondary():
    # Datum 0 + positions, label x affine in value; a stray '6'
    # on the same baseline is an outlier, not a veto.  Secondary
    # row (keyway edges) shares datum/scale.
    specs = [(135 + 4.25 * v, 575, str(v))
             for v in (0, 15, 25, 40, 45, 75, 80, 95, 120)]
    specs.append((410, 575, "6"))
    specs += [(135 + 4.25 * v, 85, str(v)) for v in (45, 49, 71, 75)]
    specs += [(100, 546 - 4.25 * v, str(v)) for v in (0, 11, 19, 30)]
    chains = detect_ordinate_chains(_words(specs))
    by_axis = {c["axis"]: [p["value"] for p in c["positions"]]
               for c in chains}
    assert by_axis["H"] == [0, 15, 25, 40, 45, 45, 49, 71, 75, 75,
                            80, 95, 120]
    assert by_axis["V"] == [0, 11, 19, 30]


def test_ordinate_table_column_rejected():
    # Constant row spacing, arbitrary values, no affine relation.
    specs = [(100, 100 + i * 20, str(v))
             for i, v in enumerate((0, 3, 17, 42, 9, 88))]
    assert detect_ordinate_chains(_words(specs)) == []


def test_assignment_symmetric_identical_not_ambiguous():
    spans = [{"dia_mm": d} for d in (18.0, 24.0, 30.0, 24.0, 18.0)]
    dias = [{"value": v, "raw_text": f"Ø{v}"}
            for v in (18, 24, 30, 24, 18)]
    res = assign_diameters_to_steps(spans, dias)
    assert res["status"] == "bound" and res["surplus"] == []


def test_assignment_rival_within_margin_asks():
    spans = [{"dia_mm": 20.4}, {"dia_mm": 20.6}]
    dias = [{"value": 20, "raw_text": "Ø20"},
            {"value": 21, "raw_text": "Ø21"}]
    res = assign_diameters_to_steps(spans, dias)
    assert res["status"] == "ambiguous"
    assert "which diameter belongs to which step" in res["question"]


def test_assignment_surplus_named():
    spans = [{"dia_mm": 18.0}, {"dia_mm": 24.0}]
    dias = [{"value": v, "raw_text": f"Ø{v}"} for v in (18, 24, 17)]
    res = assign_diameters_to_steps(spans, dias)
    assert res["status"] == "bound" and res["surplus"] == ["Ø17"]


def test_title_approval_and_sheet_size():
    res = classify_remaining_callouts(
        [{"text": "Q.A", "bbox": [30, 782, 41, 790]},
         {"text": "A4", "bbox": [555, 783, 570, 798]},
         {"text": "DWG NO.", "bbox": [312, 783, 339, 791]},
         {"text": "SHEET 1 OF 1", "bbox": [460, 817, 493, 825]}],
        unit_context="in")
    assert res["unclassified_callouts"] == []
    cats = {e["text"]: e["category"]
            for e in res["non_geometric_callouts"]}
    assert cats["Q.A"] == "title_block"
    assert cats["A4"] == "title_block"


def test_sheet_size_alone_stays_blocking():
    res = classify_remaining_callouts([{"text": "A4"}],
                                      unit_context="mm")
    assert [u["text"] for u in res["unclassified_callouts"]] == ["A4"]


def _shaft_geometry(keyway_walls=True):
    # Horizontal stepped shaft, axis y=200, scale 10 px/mm:
    # Ø18x25 + Ø24x15 + Ø30x40 + Ø24x15 + Ø18x25, groove Ø17
    # at 15..16.3 inside first step, keyway walls width 8.
    lines = []

    def h(x1, x2, y):
        lines.append({"x1": x1, "y1": y, "x2": x2, "y2": y,
                      "length": abs(x2 - x1), "line_type": ""})

    def v(x, y1, y2):
        lines.append({"x1": x, "y1": y1, "x2": x, "y2": y2,
                      "length": abs(y2 - y1), "line_type": ""})

    segs = [(0, 150, 18), (163, 250, 18), (250, 400, 24),
            (400, 800, 30), (800, 950, 24), (950, 1200, 18),
            (150, 163, 17)]
    for x1, x2, d in segs:
        h(x1, x2, 200 - d * 5)
        h(x1, x2, 200 + d * 5)
    for x in (0, 250, 400, 800, 950, 1200):
        v(x, 110, 290)
    if keyway_walls:
        h(480, 700, 160)
        h(480, 700, 240)  # keyway walls (width 8 mm)
    lines.append({"x1": -50, "y1": 200, "x2": 1250, "y2": 200,
                  "length": 1300, "line_type": "center"})
    return {"lines": lines, "circles": [], "texts": []}


def _shaft_dims(keyway=True):
    dims = []
    for v in (15, 25, 40, 45, 75, 80, 95, 120):
        dims.append({"kind": "length", "value": float(v),
                     "raw_text": str(v), "confidence": 0.92,
                     "axis": "H", "ordinate_position_mm": float(v),
                     "source": "ordinate_dimension"})
    for v in (30, 24, 24, 17, 18, 18):
        dims.append({"kind": "diameter", "value": float(v),
                     "raw_text": f"Ø{v}", "confidence": 0.97})
    dims.append({"kind": "groove", "value": 17.0,
                 "raw_text": "RING GROOVE Ø17 × 1.3 (DIN 471)",
                 "confidence": 0.95})
    if keyway:
        dims.append({"kind": "keyway", "value": 8.0,
                     "raw_text": "KEYWAY 8 × 30, DEPTH 4",
                     "confidence": 0.95})
    return dims


_VB = {"front": {"x": -60, "y": 40, "w": 1320, "h": 320}}


def test_shaft_bound_groove_keyway_question():
    # Phase 23: the keyway is now modeled (ends 45/75 ordinate
    # pair = length 30, wall span proves rounded ends), so the
    # Phase 22 precise question becomes a bound payload.
    res = bind_shaft_datums(_shaft_dims(), _shaft_geometry(), _VB)
    assert res["status"] == "bound", res.get("question")
    kw = res["payload"]["keyways"][0]
    assert (kw["width_mm"], kw["length_mm"], kw["depth_mm"]) == \
        (8.0, 30.0, 4.0)
    assert (kw["axial_lo_mm"], kw["axial_hi_mm"]) == (45.0, 75.0)
    assert kw["end_type"] == "rounded"


def test_shaft_bound_without_keyway():
    dims = [d for d in _shaft_dims(keyway=False)
            if d["raw_text"] not in ("45", "75")]
    res = bind_shaft_datums(dims, _shaft_geometry(keyway_walls=False), _VB)
    assert res["status"] == "bound", res.get("question")
    segs = res["payload"]["segments"]
    assert [(s["diameter_mm"], s["length_mm"]) for s in segs] == [
        (18, 15), (17, 1.3), (18, 8.7), (24, 15), (30, 40),
        (24, 15), (18, 25)]


def test_view_pairing_and_profile_metrics():
    views = [{"view_type": "front", "w": 500, "h": 200},
             {"view_type": "top", "w": 505, "h": 180},
             {"view_type": "side", "w": 180, "h": 400}]
    score = view_pairing_score(views)
    assert score["total"] == 2 and score["agreeing"] == 1
    m = profile_closure_metrics(
        ["Generic plate: top view outer profile could not be "
         "closed from segmented geometry — profile not determined."],
        "NEEDS CLARIFICATION")
    assert m["profile_not_closed"] and m["blockers"] == 1


def test_ocr_word_bom_path():
    # OCR detections (text + bbox + confidence) for an outline-text
    # assembly sheet: header + rows must extract like extractable.
    dets = []
    rows = ["ITEM DESCRIPTION QTY",
            "1 BASE PLATE 1",
            "2 SIDE WALL 2",
            "3 TOP COVER 1",
            "4 BOLT M8 8"]
    for i, row in enumerate(rows):
        x = 100
        for tok in row.split():
            dets.append({"text": tok, "confidence": 0.93,
                         "bbox_px": {"x": x, "y": 100 + i * 30,
                                     "w": 60, "h": 16}})
            x += 90
    lines = lines_from_ocr_words(dets)
    asm = assess_assembly_sheet(lines)
    assert asm is not None and len(asm["bom_rows"]) == 4
    assert asm["bom_rows"][1]["description"] == "SIDE WALL"
    assert asm["bom_rows"][1]["quantity"] == 2


def test_ocr_word_bom_low_confidence_header_rejected():
    dets = [{"text": t, "confidence": 0.4,
             "bbox_px": {"x": 100 + i * 90, "y": 100, "w": 60,
                         "h": 16}}
            for i, t in enumerate(["ITEM", "DESCRIPTION", "QTY"])]
    assert lines_from_ocr_words(dets) == []
