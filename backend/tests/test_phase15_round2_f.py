"""Phase 15 round 2 worker F: scale pairing round 2.

Generic mechanisms, gates unchanged (±0.5% scale, ±0.1 mm + printed
rounding cross-check), never guess:
  - dimension-line segment support: a cross-pair with no dimension
    line joining its tips loses assignment to the true segment
    (chain/overall iso dims, slot width vs next-view flange arrow);
    chain segments beat multi-segment spans with the same midpoint;
  - non-span numeric labels never pair: surface-finish Ra values
    beside/repeated with their texture symbol, dual-unit thread-
    major readings stacked on the thread callout, diameter values
    under OUTSIDE DIAMETER / ID descriptor headings;
  - value-first diameter labels ('12 Dia h6', fullwidth text folded
    by NFKC, decimal fragments re-glued) pair across extension lines
    or emit diameter leaders;
  - single linear dim corroborated by an OUTSIDE DIAMETER leader
    matching the square view extent (independent geometry+label);
    a single dimension alone still never calibrates;
  - systematic same-delta label-span offsets are named as drawn-
    geometry offset, dims stay flagged, no span invented;
  - competing scale cluster must exceed half the consensus strength
    to block calibration;
  - confirmed variant symbol values (table A/B/C) match unlabeled
    arrow spans only as a >=2-symbol common-scale cluster.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.dim_line_parser import parse_vector_pdf_dimensions
from app.services.sheet_segmenter import _detect_units

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"
FAIR2 = REPO / "benchmark" / "real" / "fair2-heldout-drawings" / "drawings"


def _word(cx, cy, text, h=8.0):
    w = max(10.0, len(text) * 5.0)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, text)


def _h_dim(x1, x2, y, text):
    arrows = [{"tip": [x1, y], "dir": [-1.0, 0.0], "len_pt": 8.0},
              {"tip": [x2, y], "dir": [1.0, 0.0], "len_pt": 8.0}]
    return arrows, _word((x1 + x2) / 2, y, text)


def _sheet(arrows, words, views=None, **kw):
    sheet = {"arrowheads": arrows, "words": words,
             "views": views or [], "excluded_boxes": [],
             "units": "mm", "units_explicit": True, "thin_segs": []}
    sheet.update(kw)
    return sheet


FRONT = {"view_type": "front", "bbox": [0.0, 0.0, 220.0, 220.0],
         "w": 220.0, "h": 220.0, "cx": 110.0, "cy": 110.0, "circles": []}


def _dims_by_text(res):
    out = {}
    for d in res["linear_dims"]:
        out.setdefault(d["raw_text"], []).append(d)
    return out


def _filler_segs(n=40):
    # Segment evidence present on the sheet (annotation layer kept).
    return [(300.0 + i, 300.0, 300.0 + i, 320.0) for i in range(n)]


# --- dimension-line support -------------------------------------------

def test_cross_pair_without_dim_line_loses_to_true_segment():
    # Scale 0.5. Slot width '6' true span y=100..112 at x=30 (label
    # below the lower tip); a flange arrow at y=160 on the same x
    # forms a longer cross-pair whose midpoint sits near the label.
    arrows, words = [], []
    for args in [(20, 120, 20, "50"), (20, 100, 50, "40")]:
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    arrows += [
        {"tip": [30.0, 100.0], "dir": [0.0, 1.0], "len_pt": 5.0},
        {"tip": [30.0, 112.0], "dir": [0.0, -1.0], "len_pt": 5.0},
        {"tip": [30.0, 160.0], "dir": [0.0, 1.0], "len_pt": 5.0},
        {"tip": [30.0, 168.0], "dir": [0.0, -1.0], "len_pt": 5.0},
    ]
    words.append(_word(24, 124, "6"))
    words.append(_word(24, 180, "4"))
    segs = _filler_segs() + [
        (20.0, 20.0, 120.0, 20.0), (20.0, 50.0, 100.0, 50.0),
        (30.0, 92.0, 30.0, 130.0),   # slot dim line + label leader
        (30.0, 160.0, 30.0, 168.0),  # flange dim line
    ]
    res = parse_vector_pdf_dimensions(
        _sheet(arrows, words, [FRONT], thin_segs=segs))
    dims = _dims_by_text(res)
    assert dims["6"][0]["measured_span_pt"] == pytest.approx(12.0)
    assert dims["6"][0]["scale_outlier"] is False
    assert res["scale_calibrated"] is True


def test_chain_segment_beats_multi_segment_span():
    # Chain 20+40+40 along one line (scale 0.5): the middle '40'
    # label is centred on both its segment and the 3-segment span.
    arrows, words = [], []
    pts = [20.0, 60.0, 140.0, 220.0]  # 20,40,40 mm at 0.5 mm/pt
    arrows.append({"tip": [pts[0], 30.0], "dir": [-1.0, 0.0],
                   "len_pt": 5.0})
    for x in pts[1:-1]:
        arrows.append({"tip": [x, 30.0], "dir": [1.0, 0.0],
                       "len_pt": 5.0})
        arrows.append({"tip": [x, 30.0], "dir": [-1.0, 0.0],
                       "len_pt": 5.0})
    arrows.append({"tip": [pts[-1], 30.0], "dir": [1.0, 0.0],
                   "len_pt": 5.0})
    words = [_word(40, 22, "20"), _word(100, 22, "40"),
             _word(180, 22, "40")]
    segs = _filler_segs() + [(20.0, 30.0, 220.0, 30.0)]
    res = parse_vector_pdf_dimensions(
        _sheet(arrows, words, [FRONT], thin_segs=segs))
    spans = sorted(d["measured_span_pt"] for d in res["linear_dims"])
    assert spans == pytest.approx([40.0, 80.0, 80.0])
    assert not any(d["scale_outlier"] for d in res["linear_dims"])
    assert res["scale_calibrated"] is True
    assert res["mm_per_pt"] == pytest.approx(0.5)


def test_no_segment_evidence_keeps_legacy_pairing():
    arrows, words = [], []
    for args in [(20, 120, 30, "50"), (20, 100, 70, "40")]:
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    assert res["scale_calibrated"] is True
    assert res["mm_per_pt"] == pytest.approx(0.5)


# --- non-span labels ----------------------------------------------------

def test_surface_finish_value_never_pairs():
    arrows, words = [], []
    for args in [(20, 120, 30, "50"), (20, 100, 70, "40")]:
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    # Diagonal leader arrows near a bare '0.8' with 'G' beside it,
    # plus a merged '0.8 G' repeat elsewhere on the sheet.
    arrows += [
        {"tip": [150.0, 150.0], "dir": [-0.7, 0.7], "len_pt": 5.0},
        {"tip": [162.0, 138.0], "dir": [0.7, -0.7], "len_pt": 5.0},
    ]
    words += [_word(170, 130, "0.8"), _word(182, 130, "G"),
              _word(60, 180, "0.8"), _word(72, 180, "G")]
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    assert "0.8" not in _dims_by_text(res)
    assert res["scale_calibrated"] is True
    assert any(c.get("bound_evidence", {}).get("kind")
               == "surface_finish"
               for c in res["remaining_callouts"])


def test_lone_ra_value_without_symbol_stays_dimension():
    arrows, words = [], []
    for args in [(20, 120, 30, "50"), (20, 100, 70, "40"),
                 (20, 26.4, 110, "3.2")]:
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    assert "3.2" in _dims_by_text(res)


def test_thread_major_dual_reading_never_pairs():
    # Inch-primary dual sheet: '[6.35]' over '1/4-20 UNC' is the mm
    # reading of the thread major; the hex across-flats span below
    # belongs to the '.375 HEX' dual label.
    arrows, words = [], []
    for args in [(20, 209, 30, "2.625"), (20, 254, 70, "3.250")]:
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    # Hex span: 27 pt vertical at x=30, y=120..147 (9.525 mm).
    arrows += [
        {"tip": [30.0, 120.0], "dir": [0.0, 1.0], "len_pt": 5.0},
        {"tip": [30.0, 147.0], "dir": [0.0, -1.0], "len_pt": 5.0},
    ]
    words += [
        _word(70, 95, "[9.53]"), _word(70, 108, ".375"),
        _word(70, 121, "HEX"),
        _word(70, 160, "6.35"), _word(70, 173, "1/4-20"),
        _word(105, 173, "UNC"),
    ]
    sheet = _sheet(arrows, words, [FRONT], units="in",
                   units_explicit=True,
                   unit_context={"dual": True, "unit": "in",
                                 "secondary_unit": "mm"})
    res = parse_vector_pdf_dimensions(sheet)
    dims = _dims_by_text(res)
    assert "6.35" not in dims
    assert not any(d["scale_outlier"] for d in res["linear_dims"])
    remaining = {c["text"]: c for c in res["remaining_callouts"]}
    assert remaining["6.35"]["bound_evidence"]["kind"] == \
        "dual_unit_dimension"


# --- diameter labels / single-dim corroboration -------------------------

def test_dia_suffix_fullwidth_pairs_and_leader():
    # '12 Dia h6' across extension lines + '15' height calibrate;
    # '8.5 Dia' (fullwidth, decimal split) emits a diameter leader.
    arrows = [
        {"tip": [50.0, 40.0], "dir": [-1.0, 0.0], "len_pt": 5.0},
        {"tip": [84.0, 40.0], "dir": [1.0, 0.0], "len_pt": 5.0},
        {"tip": [120.0, 60.0], "dir": [0.0, -1.0], "len_pt": 5.0},
        {"tip": [120.0, 102.5], "dir": [0.0, 1.0], "len_pt": 5.0},
    ]
    words = [
        (48.0, 28.0, 60.0, 38.0, "１２"),
        (62.0, 30.0, 74.0, 38.0, "Dia"),
        (76.0, 28.0, 86.0, 38.0, "h６"),
        (44.0, 42.0, 56.0, 52.0, "８．"),
        (52.0, 42.0, 60.0, 52.0, "５"),
        (62.0, 44.0, 74.0, 52.0, "Dia"),
        _word(112, 81, "15"),
    ]
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    dims = _dims_by_text(res)
    assert dims["12 Dia h6"][0]["measured_span_pt"] == \
        pytest.approx(34.0)
    assert dims["12 Dia h6"][0]["diameter_label"] is True
    assert dims["12 Dia h6"][0]["fit_class"] == "h6"
    assert res["scale_calibrated"] is True
    leaders = [lc for lc in res["leader_callouts"]
               if lc["kind"] == "diameter"]
    assert any(lc["value_mm"] == pytest.approx(8.5) for lc in leaders)


def test_single_dim_od_extent_corroboration():
    # One width dim (1.500 in over 54 pt) + OUTSIDE DIAMETER leader
    # matching the square view extent at the same scale.
    arrows = [
        {"tip": [240.0, 60.0], "dir": [-1.0, 0.0], "len_pt": 5.0},
        {"tip": [294.0, 60.0], "dir": [1.0, 0.0], "len_pt": 5.0},
    ]
    words = [_word(315, 60, "1.500"), _word(315, 74, "WIDTH"),
             _word(80, 30, "OUTSIDE"), _word(125, 30, "DIAMETER"),
             _word(125, 46, "4.480"),
             _word(50, 190, "ID"), _word(55, 206, "2.500")]
    view = {"view_type": "front", "bbox": [40.0, 70.0, 201.3, 231.3],
            "w": 161.3, "h": 161.3, "cx": 120.0, "cy": 150.0,
            "circles": []}
    sheet = _sheet(arrows, words, [view], units="in",
                   units_explicit=True,
                   thin_segs=_filler_segs()
                   + [(240.0, 60.0, 330.0, 60.0)])
    res = parse_vector_pdf_dimensions(sheet)
    assert res["scale_calibrated"] is True
    assert res["mm_per_pt"] == pytest.approx(38.1 / 54.0, rel=0.005)
    leaders = {lc["raw_text"]: lc for lc in res["leader_callouts"]
               if lc["kind"] == "diameter"}
    assert leaders["4.480"]["value_mm"] == pytest.approx(4.48 * 25.4)
    assert leaders["2.500"]["value_mm"] == pytest.approx(2.5 * 25.4)


def test_single_dim_alone_still_never_calibrates():
    arrows, w = _h_dim(20, 74, 30, "1.500")
    sheet = _sheet(arrows, [w], [FRONT], units="in",
                   units_explicit=True)
    res = parse_vector_pdf_dimensions(sheet)
    assert res["scale_calibrated"] is False


def test_english_metric_unit_declarations():
    assert _detect_units("ALL DIMENSIONS ARE IN ENGLISH") == \
        ("in", True)
    assert _detect_units("ALL DIMENSIONS ARE IN METRIC") == \
        ("mm", True)
    assert _detect_units("no declaration here") == (None, False)


# --- systematic offset / competing cluster ------------------------------

def test_systematic_offset_named_dims_stay_flagged():
    # Consensus scale 0.5 (50/100, 40/80, 30/60); three interior
    # dims each drawn exactly 2 mm short of their labels.
    arrows, words = [], []
    for args in [(20, 120, 20, "50"), (20, 100, 45, "40"),
                 (20, 80, 70, "30"), (20, 60, 82, "20"),
                 (20, 46, 95, "15"),    # span 26 pt = 13 mm
                 (20, 37, 120, "10.5"),  # span 17 pt = 8.5 mm
                 (20, 56, 145, "20")]:   # span 36 pt = 18 mm
        a, w = _h_dim(*args)
        arrows += a
        words.append(w)
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    assert res["scale_calibrated"] is True
    outliers = [d for d in res["linear_dims"] if d["scale_outlier"]]
    assert len(outliers) == 3
    assert any("Systematic label-span offset" in i
               and "2.00 mm short" in i for i in res["issues"])


def test_confirmed_variant_symbol_spans_calibrate():
    # Table A/B/C glyph labels: unlabeled arrow spans only. Without
    # a confirmed variant nothing matches; with symbol_values, >=2
    # symbols at one common scale emit and calibrate.
    arrows = [
        {"tip": [20.0, 20.0], "dir": [0.0, -1.0], "len_pt": 5.0},
        {"tip": [20.0, 120.0], "dir": [0.0, 1.0], "len_pt": 5.0},
        {"tip": [60.0, 20.0], "dir": [-1.0, 0.0], "len_pt": 5.0},
        {"tip": [140.0, 20.0], "dir": [1.0, 0.0], "len_pt": 5.0},
        {"tip": [60.0, 60.0], "dir": [-1.0, 0.0], "len_pt": 5.0},
        {"tip": [76.0, 60.0], "dir": [1.0, 0.0], "len_pt": 5.0},
    ]
    sheet = _sheet(arrows, [], [FRONT])
    res = parse_vector_pdf_dimensions(sheet)
    assert res["linear_dims"] == []
    assert res["scale_calibrated"] is False
    res = parse_vector_pdf_dimensions(
        sheet, symbol_values={"A": 50.0, "B": 40.0, "C": 8.0})
    assert {d["symbol"] for d in res["linear_dims"]} == \
        {"A", "B", "C"}
    assert res["scale_calibrated"] is True
    assert res["mm_per_pt"] == pytest.approx(0.5)


# --- fair3 probes ---------------------------------------------------------

def _fair3_parse(name):
    path = FAIR3 / name
    if not path.is_file():
        pytest.skip(f"{name} absent")
    from app.services.sheet_segmenter import segment_pdf_sheet
    sheet = segment_pdf_sheet(path)
    return sheet, parse_vector_pdf_dimensions(sheet, pdf_path=path)


def test_fair3_03_chain_overall_pairing():
    _s, res = _fair3_parse("FAIR3_B01.pdf")
    assert res["scale_calibrated"] is True
    dims = _dims_by_text(res)
    # Chain 20+40+40+40 and overall 160 on their true spans.
    assert dims["20"][0]["measured_span_pt"] == pytest.approx(
        12.21, abs=0.05)
    assert sorted(d["measured_span_pt"] for d in dims["40"]) == \
        pytest.approx([23.32, 23.34, 23.34, 23.34], abs=0.05)
    assert max(d["measured_span_pt"] for d in dims["160"]) == \
        pytest.approx(93.89, abs=0.05)
    # Remaining outliers are genuinely off-scale catalog geometry.
    outlier_texts = sorted(d["raw_text"] for d in res["linear_dims"]
                           if d["scale_outlier"])
    assert outlier_texts == ["160", "20", "24", "7.5", "80"]


def test_fair3_13_surface_finish_and_systematic_offset():
    _s, res = _fair3_parse("FAIR3_D03.pdf")
    assert res["scale_calibrated"] is True
    assert "0.8" not in _dims_by_text(res)
    assert any("Systematic label-span offset" in i
               and "2.00 mm short" in i for i in res["issues"])


def test_fair3_14_slot_width_pairs():
    _s, res = _fair3_parse("FAIR3_D04.pdf")
    dims = _dims_by_text(res)
    assert dims["6"][0]["measured_span_pt"] == pytest.approx(
        13.35, abs=0.05)
    assert dims["3.5"][0]["measured_span_pt"] == pytest.approx(
        7.79, abs=0.05)
    assert not any(d["scale_outlier"] for d in res["linear_dims"])
    assert res["scale_calibrated"] is True


def test_fair3_08_thread_major_hex_pairs():
    _s, res = _fair3_parse("FAIR3_C04.pdf")
    assert "6.35" not in _dims_by_text(res)
    assert not any(d["scale_outlier"] for d in res["linear_dims"])
    assert res["scale_calibrated"] is True
    assert res["issues"] == []


def test_fair3_17_dia_labels_calibrate():
    _s, res = _fair3_parse("FAIR3_D07.pdf")
    dims = _dims_by_text(res)
    assert dims["12 Dia h6"][0]["measured_span_pt"] == \
        pytest.approx(34.02, abs=0.05)
    assert res["scale_calibrated"] is True
    assert res["mm_per_pt"] == pytest.approx(0.35278, rel=0.005)
    leaders = [lc for lc in res["leader_callouts"]
               if lc["kind"] == "diameter"]
    assert any(lc["value_mm"] == pytest.approx(8.5) for lc in leaders)
