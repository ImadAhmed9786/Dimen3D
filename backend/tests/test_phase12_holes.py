"""Phase 12 worker D: hole-count reconciliation.

Concentric circles (counterbore/spotface/thread/pitch) and exact duplicates at
one center count as ONE hole feature; the quantity cross-check compares
distinct centers to the callout and still reports genuine mismatches.
The ±0.5% scale gate and ±0.1 mm position cross-check are untouched.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.services.hole_position_extractor import (
    _cluster_hole_circles,
    extract_plate_holes_and_views,
)

# 120x80 mm plate at 3 px/mm; Top rect 360x240 px centered at (280, 220).
TOP_RECT = {"x": 100.0, "y": 100.0, "w": 360.0, "h": 240.0, "cx": 280.0, "cy": 220.0}
CENTERS = [(190.0, 160.0), (370.0, 160.0), (190.0, 280.0), (370.0, 280.0)]  # (±30, ±20) mm


def _circle(cx, cy, d):
    return {"cx": cx, "cy": cy, "radius": d / 2.0, "diameter": d, "source": "vector"}


def _extract(circles, expected_d=10.0, expected_count=4, length=120.0, callouts=None):
    return extract_plate_holes_and_views(
        Path("/nonexistent/preview.png"), length, 80.0, 12.0,
        expected_d, expected_count,
        pdf_vector_rects=[TOP_RECT], pdf_vector_circles=circles,
        callout_positions=callouts,
    )


def test_concentric_counterbore_and_duplicates_count_once():
    circles = []
    for cx, cy in CENTERS:
        circles += [_circle(cx, cy, 30.0), _circle(cx, cy, 54.0), _circle(cx, cy, 30.0)]
    r = _extract(circles)  # 12 circles, 4 distinct centers, callout 4x
    assert r["raw_circle_count"] == 12
    assert r["distinct_hole_centers"] == 4
    assert len(r["holes"]) == 4
    assert not any("hole(s) inside Top view" in i for i in r["issues"]), r["issues"]
    for h in r["holes"]:
        assert h["diameter"] == 10.0  # callout diameter, not the counterbore
        assert h["concentric_diameters_mm"] == [10.0, 18.0]
        assert h["circle_count"] == 3


def test_genuine_mismatch_never_suppressed():
    # 5 distinct centers (each with a counterbore circle) vs callout 4x.
    circles = []
    for cx, cy in CENTERS + [(280.0, 220.0)]:
        circles += [_circle(cx, cy, 30.0), _circle(cx, cy, 54.0)]
    r = _extract(circles)
    assert len(r["holes"]) == 5
    msg = [i for i in r["issues"] if "hole(s) inside Top view" in i]
    assert len(msg) == 1
    assert "Detected 5 hole(s)" in msg[0] and "4×" in msg[0]
    assert "10 circle(s) clustered into 5 distinct center(s)" in msg[0]


def test_distinct_close_holes_not_merged():
    circles = [_circle(260.0, 220.0, 30.0), _circle(300.0, 220.0, 30.0)]
    r = _extract(circles, expected_count=2)
    assert len(r["holes"]) == 2
    assert not r["issues"], r["issues"]


def test_envelope_and_outside_circles_excluded():
    circles = [_circle(cx, cy, 30.0) for cx, cy in CENTERS[:2]]
    circles.append(_circle(280.0, 220.0, 240.0))   # envelope-sized outer boundary
    circles.append(_circle(110.0, 220.0, 120.0))   # center inside, mostly outside view
    r = _extract(circles, expected_count=2)
    assert r["excluded_circle_count"] == 2
    assert len(r["holes"]) == 2
    assert not any("hole(s) inside Top view" in i for i in r["issues"]), r["issues"]


def test_cluster_representative_diameter_selection():
    circles = [_circle(0.0, 0.0, 30.0), _circle(0.0, 0.0, 54.0)]
    assert _cluster_hole_circles(circles)[0]["diameter"] == 30.0          # smallest = through hole
    assert _cluster_hole_circles(circles, expected_diameter_px=54.0)[0]["diameter"] == 54.0
    assert _cluster_hole_circles(circles)[0]["concentric_diameters_px"] == [30.0, 54.0]


def test_raster_counterbore_counts_once(tmp_path):
    img = np.full((800, 1200, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (400, 200), (760, 440), (0, 0, 0), 2)      # 120x80 mm at 3 px/mm
    for cx in (490, 670):
        cv2.circle(img, (cx, 320), 27, (0, 0, 0), 2)              # Ø18 counterbore
        cv2.circle(img, (cx, 320), 15, (0, 0, 0), 2)              # Ø10 through
    cv2.rectangle(img, (400, 520), (760, 556), (0, 0, 0), 2)      # front view
    p = tmp_path / "cbore.png"
    cv2.imwrite(str(p), img)
    r = extract_plate_holes_and_views(p, 120.0, 80.0, 12.0, None, 2)
    assert len(r["holes"]) == 2, r
    assert not any("hole(s) inside Top view" in i for i in r["issues"]), r["issues"]
    for h in r["holes"]:
        assert len(h["concentric_diameters_mm"]) == 2
        assert abs(h["concentric_diameters_mm"][0] - 10.0) < 1.0
        assert abs(h["concentric_diameters_mm"][1] - 18.0) < 1.0


def test_scale_and_position_gates_unchanged():
    circles = [_circle(cx, cy, 30.0) for cx, cy in CENTERS]
    bad_scale = _extract(circles, length=125.0)  # residual > 0.5%
    assert bad_scale["calibrated"] is False
    assert any("residual" in i.lower() for i in bad_scale["issues"])
    # Callout position > 0.1 mm from measured center still flagged.
    r = _extract(circles, callouts=[{"x": 31.5, "y": 20.0}])
    assert any("disagrees with" in i and "0.1 mm" in i for i in r["issues"]), r["issues"]


@pytest.mark.parametrize("fname,length,width,distinct", [
    ("FAIR_01_thorlabs_ap90rl_m.pdf", 2014.0, 177.8, 20),
    ("FAIR_04_thorlabs_ba2_m.pdf", 2014.0, 75.0, 5),
])
def test_fair_genuine_mismatch_still_reported(fname, length, width, distinct):
    """FAIR_01/04 circles are all distinct centers: clustering must not hide
    the mismatch against the (upstream-parsed) 4x callout."""
    pdf = Path(__file__).resolve().parents[2] / "benchmark/real/fair-heldout-drawings/drawings" / fname
    if not pdf.exists():
        pytest.skip("fair held-out drawings not present")
    from app.services.file_processor import process_pdf

    prep = process_pdf(pdf, f"phase12_{fname}.png")
    r = extract_plate_holes_and_views(
        Path(prep["preview_path"]), length, width, 10.0, 6.7, 4,
        pdf_vector_rects=prep["pdf_vector_rects"] or None,
        pdf_vector_circles=prep["pdf_vector_circles"] or None,
    )
    assert r["distinct_hole_centers"] == distinct
    assert any(f"Detected {distinct} hole(s)" in i and "4×" in i for i in r["issues"]), r["issues"]
