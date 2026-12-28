"""Phase 12 worker B: envelope/thickness tagging, view pairing/scale
consistency, and section-demand logic in multiview_engine."""
from __future__ import annotations

from app.services.multiview_engine import analyze_multiview


def _geom(views, texts=None, counts=None):
    return {
        "source_type": "pdf",
        "texts": texts or [],
        "circles": [],
        "counts": counts or {"lines": 100, "hidden_lines": 0, "section_lines": 0},
        "bbox": None,
        "view_regions": [],
        "detected_views_hint": views,
        "image_width_px": 1600,
        "image_height_px": 1200,
    }


def _view(vt, x, y, w, h):
    return {"view_type": vt, "detection_source": "layout_region",
            "bounds": {"x": x, "y": y, "w": w, "h": h}, "confidence": 0.8}


def _dim(value, kind="unknown", unit="mm", raw=None, **extra):
    d = {"kind": kind, "value": value, "unit": unit,
         "raw_text": raw if raw is not None else f"{value:g}{unit}",
         "confidence": 0.95}
    d.update(extra)
    return d


def test_bound_span_tags_envelope_and_thickness():
    # Top view 600x400 px at 0.2 mm/px -> 120x80; side minor span -> 12 thick.
    views = [_view("top", 100, 100, 600, 400), _view("side", 800, 100, 60, 400)]
    dims = [
        _dim(120, span_px=600, axis="H", view_type="top"),
        _dim(80, span_px=400, axis="V", view_type="top"),
        _dim(50, span_px=250, axis="H", view_type="top"),   # spacing, not envelope
        _dim(12, span_px=60, axis="H", view_type="side"),   # side minor -> thickness
    ]
    mv = analyze_multiview(_geom(views), dims)
    tags = mv["envelope_tagging"]["tags"]
    assert tags["length"]["value_mm"] == 120
    assert tags["length"]["provenance"] == "bound_span_vs_view_extent"
    assert tags["width"]["value_mm"] == 80
    assert tags["height"]["value_mm"] == 12
    assert mv["envelope_tagging"]["scale"]["calibrated"] is True
    assert mv["envelope_tagging"]["scale"]["residual_rel"] <= 0.005
    sp = mv["suggested_parameters"]
    assert (sp["length"], sp["width"], sp["height"]) == (120, 80, 12)
    assert not any("not explicitly tagged" in m for m in mv["missing_info"])


def test_bound_span_scale_mismatch_rejected_not_calibrated():
    views = [_view("top", 100, 100, 600, 400)]
    dims = [
        _dim(120, span_px=600, axis="H", view_type="top"),   # 0.2 mm/px
        _dim(80, span_px=400, axis="V", view_type="top"),    # 0.2 mm/px
        _dim(30, span_px=300, axis="H", view_type="top"),    # 0.1 mm/px: mismatched
    ]
    mv = analyze_multiview(_geom(views), dims)
    assert any("mismatched pairing" in a for a in mv["envelope_tagging"]["ambiguous"])


def test_year_and_dual_unit_do_not_seed_envelope():
    views = [_view("top", 100, 100, 750, 750)]
    dims = [
        _dim(75), _dim(2.95, unit="in", raw="2.95in"),
        _dim(50), _dim(1.97, unit="in", raw="1.97in"),
        _dim(2014, raw="2014"),  # title-block year
    ]
    mv = analyze_multiview(_geom(views), dims)
    sp = mv["suggested_parameters"]
    assert sp["length"] == 75
    assert mv["envelope_tagging"]["candidates_mm"][0] == 75
    assert any("year" in r["reason"] for r in mv["envelope_tagging"]["rejected_candidates"])
    # Square plate: width tagged by aspect consistency, not the 50 spacing.
    assert mv["envelope_tagging"]["tags"]["width"]["value_mm"] == 75


def test_lone_outlier_rejected_and_ambiguous_width_not_calibrated():
    views = [_view("top", 100, 100, 868, 913)]
    dims = [
        _dim(40.6), _dim(1.6, unit="in", raw="1.60in"),
        _dim(30), _dim(1.18, unit="in", raw="1.18in"),
        _dim(50, unit="in", raw="0.050in"),  # misparse -> 1270 mm outlier
    ]
    mv = analyze_multiview(_geom(views), dims)
    assert mv["suggested_parameters"]["length"] == 40.6
    assert 1270.0 not in mv["envelope_tagging"]["candidates_mm"]


def test_ambiguous_width_stays_clarification_and_assumed():
    # Aspect fits two candidates almost equally -> no tag, width assumed so
    # downstream never calibrates on the ambiguous pairing.
    views = [_view("top", 100, 100, 600, 500)]
    dims = [_dim(120), _dim(4.72, unit="in", raw="4.72in"),
            _dim(100), _dim(3.94, unit="in", raw="3.94in"),
            _dim(98), _dim(3.86, unit="in", raw="3.86in")]
    mv = analyze_multiview(_geom(views), dims)
    tags = mv["envelope_tagging"]["tags"]
    assert tags["length"]["value_mm"] == 120
    assert tags["width"] is None
    assert any("width" in a for a in mv["envelope_tagging"]["ambiguous"])
    assert any("could not be tagged unambiguously" in m and "'width'" in m
               for m in mv["missing_info"])


def test_projection_alignment_pairing_and_title_strip_excluded():
    views = [_view("top", 100, 100, 600, 400),
             _view("front", 110, 600, 580, 60),          # aligned under top
             _view("front", 900, 1020, 580, 175)]        # title strip
    dims = [_dim(120, kind="length"), _dim(80, kind="width"),
            _dim(12, kind="thickness")]
    mv = analyze_multiview(_geom(views), dims)
    usable = mv["envelope_tagging"]["usable_views"]
    assert len(usable) == 2
    assert any(p["alignment"] == "vertical" and p["shared_axis"] == "width"
               for p in mv["envelope_tagging"]["view_pairing"])


def test_no_section_demanded_when_dims_complete_through_holes():
    views = [_view("top", 100, 100, 600, 400), _view("front", 100, 600, 600, 60)]
    dims = [_dim(120, kind="length"), _dim(80, kind="width"),
            _dim(12, kind="thickness"),
            _dim(6, kind="diameter", raw="4xØ6 THRU", notes="Count: 4")]
    mv = analyze_multiview(_geom(views), dims)
    assert not any("sectional view" in m for m in mv["missing_info"])


def test_section_demanded_for_undetermined_internal_feature(tmp_path):
    # Image-backed multiview path: blind cavity indicated, dims incomplete.
    import cv2
    import numpy as np
    img = np.full((900, 1400, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (700, 500), (0, 0, 0), 3)
    cv2.rectangle(img, (100, 600), (700, 660), (0, 0, 0), 3)
    p = tmp_path / "sheet.png"
    cv2.imwrite(str(p), img)
    views = [_view("top", 100, 100, 600, 400), _view("front", 100, 600, 600, 60)]
    texts = [{"text": "BLIND CAVITY", "x": 200, "y": 200}]
    dims = [_dim(120), _dim(80)]
    mv = analyze_multiview(_geom(views, texts=texts), dims, image_path=p)
    assert any("sectional view" in m for m in mv["missing_info"])


def test_no_section_demanded_image_path_dims_complete(tmp_path):
    import cv2
    import numpy as np
    img = np.full((900, 1400, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (700, 500), (0, 0, 0), 3)
    cv2.rectangle(img, (100, 600), (700, 660), (0, 0, 0), 3)
    p = tmp_path / "sheet.png"
    cv2.imwrite(str(p), img)
    views = [_view("top", 100, 100, 600, 400), _view("front", 100, 600, 600, 60)]
    dims = [_dim(120, kind="length"), _dim(80, kind="width"),
            _dim(12, kind="thickness"),
            _dim(6, kind="diameter", raw="4xØ6 THRU", notes="Count: 4")]
    mv = analyze_multiview(_geom(views), dims, image_path=p)
    assert not any("sectional view" in m for m in mv["missing_info"])
