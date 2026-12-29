"""Phase 15 round3 worker K: builders/segmentation evidence.

Generic mechanisms (no per-part/vendor hacks):
- ruled catalog panels/banners/table frames enclosing prose or a
  thin-stroke pictorial are sheet furniture, not views, and never
  claim front/top/side;
- isometric exclusion requires diagonal-stroke evidence -- an H/V
  rectangular elevation in the upper right is orthographic;
- embedded raster line drawings (sparse ink on white; photographs
  rejected by mid-grey shading) surface as view evidence, promoted
  into views only when vector strokes yield no substantive view,
  demoting logo/lettering strips;
- section scale seeds ignore identifier tokens (ZIP/phone) and
  decimal-shift misparses, and unverified fallback scale uses
  corroborated (repeated) values only;
- a page/layout bounds box containing every other view is not a
  front view, and mounting foot/ribs are modeled only on explicit
  height/text evidence, never invented from proportions.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.sheet_segmenter import _is_panel_frame_cluster
from app.services.section_geometry import correlate_orthographic_extents

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"


def _rect_view(x0, y0, x1, y1, segs=None, circles=()):
    if segs is None:
        segs = [(x0, y0, x1, y0), (x1, y0, x1, y1),
                (x1, y1, x0, y1), (x0, y1, x0, y0)]
    return {"bbox": [x0, y0, x1, y1], "w": x1 - x0, "h": y1 - y0,
            "cx": 0.5 * (x0 + x1), "cy": 0.5 * (y0 + y1),
            "segs": segs, "circles": list(circles)}


def _word(x, y, text):
    return (x, y, x + 30.0, y + 8.0, text)


# ---- panel frames ----------------------------------------------------------

def test_banner_frame_with_prose_is_furniture():
    v = _rect_view(40, 34, 380, 57,
                   segs=[(40, 34, 380, 34), (380, 34, 380, 57),
                         (380, 57, 40, 57), (40, 57, 40, 34),
                         (165, 34, 165, 57)])
    words = [_word(80, 40, "PART"), _word(180, 40, "LOCATING"),
             _word(250, 40, "BUSHING")]
    assert _is_panel_frame_cluster(v, words, [])


def test_assembly_panel_with_pictorial_is_furniture():
    v = _rect_view(40, 275, 201, 488)
    thin = [(60 + (i % 7) * 15, 300 + (i // 7) * 20,
             72 + (i % 7) * 15, 300 + (i // 7) * 20)
            for i in range(35)]
    thin += [(60 + (i % 7) * 15, 310 + (i // 7) * 20,
              60 + (i % 7) * 15, 322 + (i // 7) * 20)
             for i in range(35)]
    assert _is_panel_frame_cluster(v, [], thin)


def test_hatched_section_outline_is_not_furniture():
    v = _rect_view(100, 100, 220, 180)
    thin = [(105 + i * 4, 170, 125 + i * 4, 150) for i in range(28)]
    assert not _is_panel_frame_cluster(v, [], thin)


def test_plain_plate_outline_is_not_furniture():
    v = _rect_view(100, 100, 260, 190)
    assert not _is_panel_frame_cluster(v, [], [])


def test_rect_elevation_with_bore_lines_is_not_furniture():
    # Turned-part side elevation: perimeter plus interior bore lines.
    segs = [(250, 125, 284, 125), (284, 125, 284, 167),
            (284, 167, 250, 167), (250, 167, 250, 125),
            (255, 125, 255, 167), (279, 125, 279, 167)]
    v = _rect_view(250, 125, 284, 167, segs=segs)
    assert not _is_panel_frame_cluster(v, [], [])


def test_table_grid_with_prose_is_furniture():
    segs = [(280, 214, 380, 214), (280, 225, 380, 225),
            (280, 234, 380, 234), (280, 214, 280, 234),
            (343, 214, 343, 234), (380, 214, 380, 234)]
    v = _rect_view(280, 214, 380, 234, segs=segs)
    words = [_word(295, 216, "Body"), _word(350, 216, "Magnet")]
    assert _is_panel_frame_cluster(v, words, [])


# ---- ortho correlation -----------------------------------------------------

def test_page_bounds_containing_all_views_dropped():
    views = [
        {"view_type": "front",
         "bounds": {"x": 30, "y": 155, "w": 1132, "h": 1407}},
        {"view_type": "section",
         "bounds": {"x": 30, "y": 42, "w": 324, "h": 393}},
        {"view_type": "isometric",
         "bounds": {"x": 828, "y": 197, "w": 161, "h": 223}},
    ]
    # section centre is outside the 'front' box here; move front to
    # truly contain both, as a whole-page layout region does.
    views[0]["bounds"] = {"x": 0, "y": 0, "w": 1190, "h": 1680}
    corr = correlate_orthographic_extents(views, [])
    assert "front" not in corr["views_with_bounds"]
    assert corr["h_over_w"] is None


def test_real_front_view_kept():
    views = [
        {"view_type": "front",
         "bounds": {"x": 100, "y": 100, "w": 300, "h": 320}},
        {"view_type": "side",
         "bounds": {"x": 450, "y": 100, "w": 150, "h": 320}},
        {"view_type": "top",
         "bounds": {"x": 100, "y": 470, "w": 300, "h": 150}},
    ]
    corr = correlate_orthographic_extents(views, [])
    assert "front" in corr["views_with_bounds"]
    assert corr["h_over_w"] == pytest.approx(320 / 300, abs=0.01)


def test_section_scale_seed_ignores_identifiers(tmp_path):
    import cv2
    import numpy as np
    from app.services.section_geometry import extract_section_profile
    img = np.full((300, 420), 255, np.uint8)
    cv2.rectangle(img, (60, 60), (360, 240), 0, 3)
    cv2.rectangle(img, (60, 110), (360, 190), 0, 2)
    for x in range(70, 350, 14):
        cv2.line(img, (x, 238), (x + 30, 208), 0, 1)
        cv2.line(img, (x, 62), (x + 30, 92), 0, 1)
    path = tmp_path / "section.png"
    cv2.imwrite(str(path), img)
    dims = [{"value": v, "unit": "mm", "kind": "unknown",
             "raw_text": r, "confidence": 0.9}
            for v, r in [(54, "54mm"), (54, "54"), (30, "30mm"),
                         (30, "30"), (15, "15mm"), (15, "15"),
                         (1752, "01752"), (1590, "1.590"),
                         (912, "912")]]
    prof = extract_section_profile(
        path, {"x": 0, "y": 0, "w": 420, "h": 300}, dims,
        has_circular_companion=True)
    assert prof is not None
    assert prof["scale_verified"] is False
    # Seeded by corroborated 54 mm, never the 1752 ZIP token.
    assert prof["outer_diameter_mm"] < 100.0
    assert prof["total_length_mm"] <= 60.0


# ---- fair3 subset ----------------------------------------------------------

def _sheet(name):
    path = FAIR3 / name
    if not path.exists():
        pytest.skip("fair3 drawings not present")
    from app.services.sheet_segmenter import segment_pdf_sheet
    return segment_pdf_sheet(path)


def test_fair3_17_single_front_elevation():
    s = _sheet("FAIR3_D07.pdf")
    assert [v["view_type"] for v in s["views"]] == ["front"]
    v = s["views"][0]
    assert v["bbox"] == pytest.approx([250.4, 125.0, 284.4, 167.5],
                                       abs=1.0)
    assert any(e["kind"] == "panel_frame"
               for e in s["excluded_boxes"])


def test_fair3_14_top_front_side_only():
    s = _sheet("FAIR3_D04.pdf")
    assert [v["view_type"] for v in s["views"]] == \
        ["top", "front", "side"]
    top, front, side = s["views"]
    assert top["circular_face"]["diameter_pt"] == \
        pytest.approx(44.51, abs=0.1)
    assert front["is_elevation"] and side["is_elevation"]
    dias = sorted(round(c["diameter"], 1) for c in top["circles"])
    assert dias == [5.3, 5.3, 35.6, 44.5]


def test_fair3_16_raster_line_art_view_promoted():
    s = _sheet("FAIR3_D06.pdf")
    assert len(s["views"]) == 1
    v = s["views"][0]
    assert v["classification_source"] == "raster_line_art"
    assert v["view_type"] == "detail"  # ortho ink, not isometric
    assert v["bbox"] == pytest.approx([19.7, 133.5, 179.7, 213.5],
                                       abs=1.0)
    assert v["hv_ink_frac"] > v["iso_axis_ink_frac"]


def test_fair3_18_iso_raster_view_logo_demoted():
    s = _sheet("FAIR3_D08.pdf")
    by_type = {v["view_type"]: v for v in s["views"]}
    assert "front" not in by_type and "top" not in by_type
    iso = by_type["isometric"]
    assert iso["classification_source"] == "raster_line_art"
    assert iso["bbox"] == pytest.approx([253.5, 238.2, 361.8, 337.1],
                                         abs=1.0)
    # Photo images on the same sheet are not line-art views.
    assert len(s["raster_image_views"]) == 1
