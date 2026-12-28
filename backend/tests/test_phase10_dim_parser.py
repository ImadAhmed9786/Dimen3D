"""Phase 10 dim_line_parser: per-view scale, outlier rejection, diagonal dims,
extension tracing, offset / symbol-number labels. Synthetic in-memory sheets only."""
import math

import pytest

from app.services.dim_line_parser import parse_vector_pdf_dimensions


def _word(cx, cy, text, h=8.0):
    w = max(10.0, len(text) * 5.0)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, text)


def _h_dim(x1, x2, y, text, text_cx=None, text_h=8.0):
    """Outward H dim; returns (arrows, word)."""
    arrows = [
        {"tip": [x1, y], "dir": [-1.0, 0.0], "len_pt": 8.0},
        {"tip": [x2, y], "dir": [1.0, 0.0], "len_pt": 8.0},
    ]
    return arrows, _word(text_cx if text_cx is not None else (x1 + x2) / 2, y, text, h=text_h)


def _sheet(arrows, words, views=None, thin_segs=None):
    return {
        "arrowheads": arrows,
        "words": words,
        "views": views or [],
        "excluded_boxes": [],
        "units": "mm",
        "units_explicit": True,
        "thin_segs": thin_segs or [],
    }


FRONT = {"view_type": "front", "bbox": [0.0, 0.0, 220.0, 220.0], "circles": []}
DETAIL = {"view_type": "detail", "bbox": [320.0, 0.0, 420.0, 120.0], "circles": []}


def test_per_view_scales_differing():
    arrows, words = [], []
    # front scale 0.5 mm/pt, detail scale 1.0 mm/pt (enlarged detail)
    for args in [(20, 120, 30, "50"), (20, 100, 70, "40")]:
        a, w = _h_dim(*args); arrows += a; words.append(w)
    for args in [(330, 380, 30, "50"), (330, 370, 70, "40")]:
        a, w = _h_dim(*args); arrows += a; words.append(w)
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT, DETAIL]))
    assert len(res["linear_dims"]) == 4
    assert res["per_view_scale"]["front"]["mm_per_pt"] == pytest.approx(0.5)
    assert res["per_view_scale"]["detail"]["mm_per_pt"] == pytest.approx(1.0)
    assert res["per_view_scale"]["front"]["calibrated"] is True
    assert res["per_view_scale"]["detail"]["calibrated"] is True
    assert res["per_view_scale"]["front"]["n_dims"] == 2
    # top-level = largest (front) view; differing detail scale does not block
    assert res["mm_per_pt"] == pytest.approx(0.5)
    assert res["primary_view_type"] == "front"
    assert res["scale_calibrated"] is True
    assert res["scale_residual_rel"] <= 0.005
    assert all(d["callout_delta_mm"] <= 0.1 for d in res["linear_dims"])
    assert not any("outlier" in i or "disagrees" in i for i in res["issues"])


def test_outlier_rejection_keeps_dim_and_calibrates():
    arrows, words = [], []
    # three dims at 0.5 mm/pt + one misread (60 over 100 pt -> 0.6)
    for args in [(20, 120, 30, "50"), (20, 100, 70, "40"),
                 (20, 80, 110, "30"), (20, 120, 150, "60")]:
        a, w = _h_dim(*args); arrows += a; words.append(w)
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    assert len(res["linear_dims"]) == 4  # outlier not dropped
    outliers = [d for d in res["linear_dims"] if d["scale_outlier"]]
    assert len(outliers) == 1 and outliers[0]["raw_text"] == "60"
    assert res["per_view_scale"]["front"]["n_outliers"] == 1
    assert res["per_view_scale"]["front"]["calibrated"] is True
    assert res["mm_per_pt"] == pytest.approx(0.5)
    assert res["scale_calibrated"] is True
    assert any("scale outlier" in i and "60" in i for i in res["issues"])


def test_split_view_no_majority_not_calibrated():
    arrows, words = [], []
    # ratios 0.49 / 0.50 / 0.51: no strict-majority inlier set within +-0.5%
    for args in [(20, 120, 30, "49"), (20, 120, 70, "50"), (20, 120, 110, "51")]:
        a, w = _h_dim(*args); arrows += a; words.append(w)
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    assert res["per_view_scale"]["front"]["calibrated"] is False
    assert res["scale_calibrated"] is False


def test_two_dim_contradiction_blocks_global():
    arrows, words = [], []
    for args in [(20, 120, 30, "50"), (20, 100, 70, "40")]:  # front 0.5
        a, w = _h_dim(*args); arrows += a; words.append(w)
    for args in [(330, 380, 30, "50"), (330, 370, 70, "44")]:  # detail 1.0 vs 1.1
        a, w = _h_dim(*args); arrows += a; words.append(w)
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT, DETAIL]))
    assert res["per_view_scale"]["front"]["calibrated"] is True
    assert res["per_view_scale"]["detail"]["calibrated"] is False
    assert res["scale_calibrated"] is False


def test_diagonal_dim_with_offset_text():
    # tips (20,20)-(80,100): span 100, axis (0.6,0.8); text 40% of span past midpoint
    arrows = [
        {"tip": [20.0, 20.0], "dir": [-0.6, -0.8], "len_pt": 8.0},
        {"tip": [80.0, 100.0], "dir": [0.6, 0.8], "len_pt": 8.0},
    ]
    mx, my = 50.0, 60.0
    words = [_word(mx + 0.4 * 100 * 0.6, my + 0.4 * 100 * 0.8, "50")]
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    assert len(res["linear_dims"]) == 1
    d = res["linear_dims"][0]
    assert d["axis"] == "D"
    assert d["measured_span_pt"] == pytest.approx(100.0)
    assert d["value_mm"] == pytest.approx(50.0)
    assert res["mm_per_pt"] == pytest.approx(0.5)
    # Single dimension cannot calibrate a sheet (Phase 10 evidence rule).
    assert res["scale_calibrated"] is False


def test_text_offset_along_span_and_large_text_perp():
    arrows, words = [], []
    # span 200, label at 40% of span from midpoint (near one end)
    a, w = _h_dim(20, 220, 30, "100", text_cx=110 + 80)
    arrows += a; words.append(w)
    # large text (h=15) centered 20 pt off the line: perp gate scales with height
    a, _ = _h_dim(20, 120, 90, "50")
    arrows += a
    words.append(_word(70, 90 - 20, "50", h=15.0))
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    assert sorted(d["value_mm"] for d in res["linear_dims"]) == [50.0, 100.0]
    assert res["scale_calibrated"] is True


def test_symbol_number_labels_without_symbol_values():
    arrows, words = [], []
    a, w = _h_dim(20, 120, 30, "26.9")  # replaced below by merged tf + 26.9
    arrows += a
    words += [_word(62, 30, "tf"), _word(80, 30, "26.9")]
    a, _ = _h_dim(20, 230, 80, "210")
    arrows += a
    words += [_word(112, 80, "O"), _word(132, 80, "210")]
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [FRONT]))
    by_sym = {d["symbol"]: d for d in res["linear_dims"]}
    assert by_sym["tf"]["value_mm"] == pytest.approx(26.9)
    assert by_sym["tf"]["raw_text"] == "tf 26.9"
    assert by_sym["O"]["value_mm"] == pytest.approx(210.0)


def test_extension_tracing_and_bound_to_circle_center():
    view = {"view_type": "front", "bbox": [40.0, 60.0, 160.0, 130.0],
            "circles": [{"cx": 50.0, "cy": 120.0, "radius": 10.0, "diameter": 20.0}]}
    arrows, w = _h_dim(50, 150, 50, "50")
    thin = [(50.0, 48.0, 50.0, 120.0), (150.0, 48.0, 150.0, 125.0),
            (50.0, 50.0, 150.0, 50.0)]  # dim line itself must not count
    res = parse_vector_pdf_dimensions(_sheet(arrows, [w], [view], thin))
    d = res["linear_dims"][0]
    assert d["extension_traced"] == {"tip1": True, "tip2": True}
    assert d["bound_to"]["kind"] == "circle_center"
    assert d["bound_to"]["tip"] == "tip1"
    assert d["bound_to"]["circle"]["cx"] == 50.0


def test_extension_absent_is_false_not_missing():
    arrows, w = _h_dim(50, 150, 50, "50")
    res = parse_vector_pdf_dimensions(_sheet(arrows, [w], [FRONT]))
    d = res["linear_dims"][0]
    assert d["extension_traced"] == {"tip1": False, "tip2": False}
    assert "bound_to" not in d


def test_tick_and_dot_terminators_tolerated():
    arrows = [
        {"tip": [20.0, 30.0], "dir": [-1.0, 0.0], "kind": "tick"},
        {"tip": [120.0, 30.0], "dir": [1.0, 0.0], "kind": "tick"},
        {"tip": [70.0, 90.0], "dir": [0.0, 0.0], "kind": "dot"},  # directionless: skipped
        {"tip": [70.0, 120.0], "kind": "dot"},  # no dir/len_pt at all
    ]
    res = parse_vector_pdf_dimensions(_sheet(arrows, [_word(70, 30, "50")], [FRONT]))
    assert len(res["linear_dims"]) == 1
    assert res["linear_dims"][0]["value_mm"] == pytest.approx(50.0)


def test_duplicate_detail_views_get_separate_scales():
    d1 = {"view_type": "detail", "bbox": [320.0, 0.0, 420.0, 120.0], "circles": []}
    d2 = {"view_type": "detail", "bbox": [320.0, 200.0, 420.0, 320.0], "circles": []}
    arrows, words = [], []
    a, w = _h_dim(330, 380, 30, "50"); arrows += a; words.append(w)   # 1.0 mm/pt
    a, w = _h_dim(330, 380, 230, "25"); arrows += a; words.append(w)  # 0.5 mm/pt
    res = parse_vector_pdf_dimensions(_sheet(arrows, words, [d1, d2]))
    scales = sorted(e["mm_per_pt"] for e in res["per_view_scale"].values())
    assert scales == [pytest.approx(0.5), pytest.approx(1.0)]
    assert len(res["per_view_scale"]) == 2
    # One dim per detail view at differing scales: no corroborating pair,
    # so the sheet scale is not calibrated (Phase 10 evidence rule).
    assert res["scale_calibrated"] is False
    assert math.isfinite(res["mm_per_pt"])
