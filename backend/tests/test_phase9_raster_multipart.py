"""Phase 9 Steps 4+5 — multi-part sheet detection + raster dimension parsing.

Synthetic fixtures only (no held-out drawings): text fixtures for the
multi-part detector, and a PIL-drawn rectangle + dimension line with filled
arrowheads for the raster parser.  The raster test runs with or without cv2
(numpy run-length fallback); it is skipped only if PIL/numpy are absent.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.multipart_sheet import detect_multipart_sheet, select_part
from app.services.raster_dim_parser import calibrate_scale, parse_raster_dimensions


def _el(text, x, y, w=120, h=16):
    return {"text": text, "bbox": [x, y, x + w, y + h]}


# --------------------------------------------------------------------------
# Step 4: multi-part detection
# --------------------------------------------------------------------------
def test_numbered_detail_labels_detected():
    els = [
        _el("1. BODY", 80, 60), _el("2. COVER PLATE", 480, 60),
        _el("3. SHAFT", 80, 420), _el("FRONT VIEW", 80, 100),
        _el("ALL DIMENSIONS IN MM", 80, 760),
    ]
    det = detect_multipart_sheet(els)
    assert det is not None
    assert [p["label"] for p in det["parts"]] == ["BODY", "COVER PLATE", "SHAFT"]
    assert [p["id"] for p in det["parts"]] == ["1", "2", "3"]
    assert det["confidence"] >= 0.7
    # No view regions supplied -> isolation unknown -> must say so.
    assert det["low_confidence"] is True
    assert all(p["bbox"] is None for p in det["parts"])
    assert select_part(det, "2")["label"] == "COVER PLATE"
    assert select_part(det, 3)["label"] == "SHAFT"


def test_numbered_labels_with_view_regions_isolated():
    els = [_el("1. BODY", 80, 60), _el("2. COVER", 480, 60)]
    regions = [{"bbox": [40, 40, 400, 380]}, {"bbox": [440, 40, 800, 380]}]
    det = detect_multipart_sheet(els, view_regions=regions,
                                 page_size=(840, 600))
    assert det is not None and det["low_confidence"] is False
    assert det["parts"][0]["bbox"] == [40, 40, 400, 380]
    assert det["parts"][1]["bbox"] == [440, 40, 800, 380]


def test_parts_list_table_detected():
    els = [
        _el("PARTS LIST", 600, 500),
        _el("PART NAME", 600, 525),
        _el("1 BODY 1 CAST IRON", 600, 550, w=220),
        _el("2 COVER PLATE 1 MILD STEEL", 600, 575, w=220),
        _el("3 SHAFT 1 EN8", 600, 600, w=220),
        _el("FRONT VIEW", 80, 80),
    ]
    det = detect_multipart_sheet(els)
    assert det is not None
    labels = [p["label"] for p in det["parts"]]
    assert labels == ["BODY", "COVER PLATE", "SHAFT"]


def test_single_part_sheet_returns_none():
    els = [
        _el("FLANGE COUPLING", 80, 60, h=24),
        _el("FRONT VIEW", 80, 120), _el("TOP VIEW", 480, 120),
        _el("SECTION A-A", 80, 420), _el("ALL DIMENSIONS IN MM", 80, 760),
        _el("1. REMOVE ALL BURRS AND SHARP EDGES", 80, 700, w=320),
    ]
    assert detect_multipart_sheet(els) is None


def test_distinct_titles_low_confidence_without_separation():
    els = [_el("BASE PLATE", 80, 60, h=22), _el("BEARING CAP", 90, 95, h=22),
           _el("some note text here", 80, 300), _el("more notes", 80, 330)]
    det = detect_multipart_sheet(els)
    assert det is not None
    assert {p["label"] for p in det["parts"]} == {"BASE PLATE", "BEARING CAP"}
    assert det["low_confidence"] is True


def test_select_part_unknown_raises():
    det = detect_multipart_sheet([_el("1. BODY", 0, 0), _el("2. COVER", 300, 0)])
    with pytest.raises(ValueError):
        select_part(det, "9")
    with pytest.raises(ValueError):
        select_part(None, "1")


def test_duplicate_labels_distinct_numbers_not_merged():
    els = [_el("1. PLATE", 0, 0), _el("2. PLATE", 300, 0),
           _el("1. PLATE", 0, 0)]  # OCR duplicate of part 1
    det = detect_multipart_sheet(els)
    assert det is not None and len(det["parts"]) == 2


# --------------------------------------------------------------------------
# Step 5: raster dimension parsing
# --------------------------------------------------------------------------
def _synthetic_raster(tmp_path):
    """800x600 sheet: rectangle 100,100-500,300 (400x200 px), horizontal
    dimension line at y=360 spanning x=100..500 with filled arrowheads,
    extension lines, and a vertical dimension line at x=560, y=100..300."""
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")
    img = Image.new("L", (800, 600), 255)
    d = ImageDraw.Draw(img)
    d.rectangle([100, 100, 500, 300], outline=0, width=3)
    # extension lines
    d.line([100, 312, 100, 378], fill=0, width=1)
    d.line([500, 312, 500, 378], fill=0, width=1)
    # horizontal dimension line + arrowheads (tips at x=100 and x=500)
    d.line([100, 360, 500, 360], fill=0, width=2)
    d.polygon([(100, 360), (124, 352), (124, 368)], fill=0)
    d.polygon([(500, 360), (476, 352), (476, 368)], fill=0)
    # vertical dimension line + arrowheads (tips at y=100 and y=300)
    d.line([560, 100, 560, 300], fill=0, width=2)
    d.polygon([(560, 100), (552, 124), (568, 124)], fill=0)
    d.polygon([(560, 300), (552, 276), (568, 276)], fill=0)
    path = tmp_path / "synthetic_raster.png"
    img.save(path)
    return path


def test_raster_dimension_line_and_token_binding(tmp_path):
    pytest.importorskip("numpy")
    path = _synthetic_raster(tmp_path)
    tokens = [
        {"text": "400", "bbox": [272, 332, 328, 352]},   # above H dim line
        {"text": "200", "bbox": [578, 190, 622, 210]},   # right of V dim line
        {"text": "FRONT VIEW", "bbox": [100, 40, 220, 60]},  # non-numeric
        {"text": "99999", "bbox": [100, 500, 180, 520]},  # implausible
        {"text": "75", "bbox": [60, 520, 100, 540]},      # no line nearby
    ]
    result = parse_raster_dimensions(path, tokens)
    assert result["lines_detected"] >= 2, result["evidence"]
    assert result["arrowheads_detected"] >= 2, result["evidence"]
    by_value = {d["value_mm_or_raw"]: d for d in result["dimensions"]}
    assert 400.0 in by_value and 200.0 in by_value, result
    assert by_value[400.0]["orientation"] == "horizontal"
    assert by_value[400.0]["line_bbox"][1] == pytest.approx(360, abs=4)
    assert by_value[400.0]["span_px"] == pytest.approx(400, abs=6)
    assert by_value[400.0]["low_confidence"] is False
    assert by_value[200.0]["orientation"] == "vertical"
    # Implausible + unbindable tokens are reported, never force-bound.
    unbound_texts = {t["text"] for t in result["unbound_tokens"]}
    assert unbound_texts == {"99999", "75"}


def test_raster_array_input_and_missing_file():
    np = pytest.importorskip("numpy")
    blank = np.full((200, 300), 255, dtype=np.uint8)
    result = parse_raster_dimensions(
        blank, [{"text": "50", "bbox": [10, 10, 50, 30]}])
    assert result["dimensions"] == []
    assert result["unbound_tokens"][0]["text"] == "50"
    missing = parse_raster_dimensions("/nonexistent/sheet.png", [])
    assert missing["dimensions"] == [] and missing["evidence"]


def test_calibrate_scale_consistent_and_flagged():
    dims = [
        {"value_mm_or_raw": 400.0, "span_px": 400.0, "kind": "linear"},
        {"value_mm_or_raw": 200.0, "span_px": 200.0, "kind": "linear"},
        {"value_mm_or_raw": 50.0, "span_px": 30.0, "kind": "diameter"},
    ]
    cal = calibrate_scale(dims, envelope_px=(800, 600))
    assert cal["mm_per_px"] == pytest.approx(1.0)
    assert cal["residual"] == pytest.approx(0.0)
    assert cal["flagged"] is False and cal["consistent"] is True
    assert cal["envelope_mm_estimate"] == pytest.approx(800.0)

    bad = calibrate_scale([
        {"value_mm_or_raw": 400.0, "span_px": 400.0},
        {"value_mm_or_raw": 200.0, "span_px": 180.0},  # 11% off
    ])
    assert bad["flagged"] is True and bad["residual"] > 0.005

    none = calibrate_scale([], envelope_px=(800, 600))
    assert none["mm_per_px"] is None and none["flagged"] is True
