"""Phase 10 — raster view segmentation, dimension pairing, per-view scale.

Synthetic fixtures only (no held-out drawings): a hand-built ink sheet with
two separated view rectangles, a nested feature, a border frame, a notes
text block and a title block; pairing/scale tests feed bound-dimension
dicts directly (no OCR needed); one PIL integration test checks the
additive keys on ``parse_raster_dimensions`` without breaking Phase 9 keys.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.raster_dim_parser import (
    pair_dimensions_to_views,
    parse_raster_dimensions,
    per_view_scale,
    segment_raster_views,
)


def _synthetic_ink():
    """1000x700 ink sheet.

    Border frame (10,10)-(989,689); view A (80,80)-(380,300) with a nested
    feature rectangle; view B (560,80)-(900,300); notes text block of
    glyph-sized blocks bottom-left; title block (620,520)-(960,650) with
    table rules and glyph blocks bottom-right.
    """
    np = pytest.importorskip("numpy")
    ink = np.zeros((700, 1000), dtype=bool)

    def rect(x0, y0, x1, y1, w=3):
        ink[y0:y0 + w, x0:x1 + 1] = True
        ink[y1 - w + 1:y1 + 1, x0:x1 + 1] = True
        ink[y0:y1 + 1, x0:x0 + w] = True
        ink[y0:y1 + 1, x1 - w + 1:x1 + 1] = True

    rect(10, 10, 989, 689, w=2)          # sheet frame
    rect(80, 80, 380, 300)               # view A
    rect(170, 140, 290, 240, w=2)        # nested feature inside A
    rect(560, 80, 900, 300)              # view B
    for r in range(4):                   # notes: glyph-sized blocks
        for c in range(18):
            x, y = 80 + c * 24, 520 + r * 26
            ink[y:y + 14, x:x + 11] = True
    rect(620, 520, 960, 650, w=2)        # title block + table rules
    ink[563:565, 620:961] = True
    ink[606:608, 620:961] = True
    for yy in (530, 573, 616):           # title-block glyph blocks
        for c in range(12):
            x = 640 + c * 26
            ink[yy:yy + 14, x:x + 11] = True
    return ink


def _dim(text, value, span, line_bbox, **kw):
    dim = {"text": text, "value_mm_or_raw": float(value),
           "span_px": float(span), "kind": "linear",
           "low_confidence": False, "line_bbox": line_bbox}
    dim.update(kw)
    return dim


# --------------------------------------------------------------------------
# segmentation
# --------------------------------------------------------------------------
def test_segment_two_views_excluding_frame_text_and_title():
    views = segment_raster_views(_synthetic_ink())
    assert len(views) == 2, views
    a, b = views
    assert a["view_index"] == 0 and b["view_index"] == 1
    assert a["bbox"] == [80, 80, 380, 300]       # nested feature merged in
    assert b["bbox"] == [560, 80, 900, 300]
    assert (a["cx"], a["cy"]) == (230.0, 190.0)
    assert (b["cx"], b["cy"]) == (730.0, 190.0)
    for v in views:
        assert 0.01 < v["ink_density"] < 0.30
        assert v["confidence"] > 0.6 and v["low_confidence"] is False
        assert v["long_line_fraction"] > 0.8


def test_segment_gray_array_and_blank():
    np = pytest.importorskip("numpy")
    ink = _synthetic_ink()
    gray = np.where(ink, 0, 255).astype(np.uint8)   # image form, dark=ink
    assert len(segment_raster_views(gray)) == 2
    assert segment_raster_views(np.zeros((200, 300), dtype=bool)) == []
    assert segment_raster_views(np.full((200, 300), 255, dtype=np.uint8)) == []


# --------------------------------------------------------------------------
# pairing + per-view scale
# --------------------------------------------------------------------------
def test_pairing_and_distinct_per_view_scales():
    views = segment_raster_views(_synthetic_ink())
    dims = [
        _dim("150", 150, 300, [80, 340, 380, 340]),    # below A: 0.5 mm/px
        _dim("100", 100, 200, [420, 80, 420, 280]),    # right of A
        _dim("85", 85, 340, [560, 340, 900, 340]),     # below B: 0.25 mm/px
        _dim("55", 55, 220, [940, 80, 940, 300]),      # right of B
    ]
    pairing = pair_dimensions_to_views(dims, views)
    assert [p["view_index"] for p in pairing] == [0, 0, 1, 1]
    assert all(p["low_confidence"] is False for p in pairing)
    assert all(p["distance_px"] == pytest.approx(40.0) for p in pairing)

    scales = per_view_scale(dims, views, pairing)
    assert [s["view_index"] for s in scales] == [0, 1]
    assert scales[0]["mm_per_px"] == pytest.approx(0.5)
    assert scales[1]["mm_per_px"] == pytest.approx(0.25)
    for s in scales:
        assert s["residual"] == pytest.approx(0.0)
        assert s["n_used"] == 2 and s["consistent"] is True
        assert s["low_confidence"] is False


def test_pairing_ambiguous_far_and_no_views():
    views = segment_raster_views(_synthetic_ink())
    midway = [_dim("10", 10, 20, [460, 180, 480, 180])]  # between A and B
    pairing = pair_dimensions_to_views(midway, views)
    assert pairing[0]["view_index"] in (0, 1)      # nearest still reported
    assert pairing[0]["low_confidence"] is True    # but never as certain
    assert "equidistant" in pairing[0]["reason"]

    no_views = pair_dimensions_to_views(midway, [])
    assert no_views[0]["view_index"] is None
    assert no_views[0]["low_confidence"] is True
    assert per_view_scale(midway, []) == []


def test_per_view_scale_residual_gate_and_single_dim():
    views = segment_raster_views(_synthetic_ink())[:1]
    disagree = [
        _dim("150", 150, 300, [80, 340, 380, 340]),    # 0.50 mm/px
        _dim("106", 106, 200, [420, 80, 420, 280]),    # 0.53 mm/px (6% off)
    ]
    scale = per_view_scale(disagree, views)[0]
    assert scale["residual"] > 0.005
    assert scale["low_confidence"] is True and scale["consistent"] is False

    single = per_view_scale(disagree[:1], views)[0]
    assert single["mm_per_px"] == pytest.approx(0.5)
    assert single["n_used"] == 1
    assert single["low_confidence"] is True and single["consistent"] is False

    none = per_view_scale([], views)[0]
    assert none["mm_per_px"] is None and none["low_confidence"] is True


def test_per_view_scale_outlier_rejection_and_exclusions():
    views = segment_raster_views(_synthetic_ink())[:1]
    dims = [
        _dim("150", 150, 300, [80, 340, 380, 340]),    # 0.50
        _dim("100", 100, 200, [420, 80, 420, 280]),    # 0.50
        _dim("50", 50, 100, [80, 40, 180, 40]),        # 0.50, above A
        _dim("65", 65, 100, [230, 40, 330, 40]),       # 0.65 gross outlier
        _dim("Ø40", 40, 80, [170, 190, 250, 190], kind="diameter"),
        _dim("999", 999, 10, [80, 340, 380, 340], low_confidence=True),
    ]
    scale = per_view_scale(dims, views)[0]
    assert scale["n"] == 4                          # diameter + low-conf out
    assert scale["n_rejected_outliers"] == 1
    assert scale["rejected_candidates"] == [pytest.approx(0.65)]
    assert scale["mm_per_px"] == pytest.approx(0.5)
    assert scale["residual"] == pytest.approx(0.0)
    assert scale["residual_all_pct"] > 0.5          # disagreement on record
    # Outlier had to be rejected: honest flag, not a silent clean scale.
    assert scale["low_confidence"] is True and scale["consistent"] is False
    assert any("excluded 2" in e for e in scale["evidence"])


# --------------------------------------------------------------------------
# integration: additive keys on parse_raster_dimensions
# --------------------------------------------------------------------------
def test_parse_returns_views_pairing_and_per_view_scale(tmp_path):
    pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")
    img = Image.new("L", (800, 600), 255)
    d = ImageDraw.Draw(img)
    d.rectangle([100, 100, 500, 300], outline=0, width=3)
    d.line([100, 312, 100, 378], fill=0, width=1)
    d.line([500, 312, 500, 378], fill=0, width=1)
    d.line([100, 360, 500, 360], fill=0, width=2)
    d.polygon([(100, 360), (124, 352), (124, 368)], fill=0)
    d.polygon([(500, 360), (476, 352), (476, 368)], fill=0)
    d.line([560, 100, 560, 300], fill=0, width=2)
    d.polygon([(560, 100), (552, 124), (568, 124)], fill=0)
    d.polygon([(560, 300), (552, 276), (568, 276)], fill=0)
    path = tmp_path / "sheet.png"
    img.save(path)

    tokens = [{"text": "400", "bbox": [272, 332, 328, 352]},
              {"text": "200", "bbox": [578, 190, 622, 210]}]
    result = parse_raster_dimensions(path, tokens)
    # Phase 9 keys unchanged.
    for key in ("dimensions", "lines_detected", "arrowheads_detected",
                "lines", "arrowheads", "unbound_tokens", "evidence"):
        assert key in result
    assert {dim["value_mm_or_raw"] for dim in result["dimensions"]} == {400.0, 200.0}
    # Phase 10 additive keys.
    assert len(result["views"]) >= 1, result["evidence"]
    assert len(result["view_pairing"]) == len(result["dimensions"])
    assert len(result["per_view_scale"]) == len(result["views"])
    assert all(dim["view_index"] == 0 for dim in result["dimensions"])
    scale = result["per_view_scale"][0]
    assert scale["mm_per_px"] == pytest.approx(1.0, abs=0.03)
    assert scale["n_used"] >= 1

    missing = parse_raster_dimensions("/nonexistent/sheet.png", [])
    assert missing["views"] == [] and missing["view_pairing"] == []
    assert missing["per_view_scale"] == []
