"""Phase 11 worker D — raster verdict-wiring prep + bevel/section.

Raster: pipeline-shaped OCR tokens (bbox_px dicts / x-y centres / OCR
confidence) must bind (they were all unbound before), ambiguous readings
flag low-confidence, mega-views are honest, part regions + verdict input
package per-view dims/scales with strict usable flags.
Section: bevel/taper extraction (polyline, edges+hatching, staircase,
explicit-angle-only), bevel-aware silhouette, threshold-free residuals.
Synthetic fixtures only; HELD_11/HELD_14-22 numbers are in the report.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.raster_dim_parser import (
    isolate_part_regions,
    parse_raster_dimensions,
    raster_verdict_input,
    segment_raster_views,
)
from app.services.section_geometry import (
    compare_silhouette_extents,
    expected_section_silhouette,
    extract_bevel_features,
)


def _sheet_png(tmp_path):
    """Two separated views with dimension lines + arrowheads (800x600)."""
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")
    img = Image.new("L", (1000, 700), 255)
    d = ImageDraw.Draw(img)
    d.rectangle([80, 80, 380, 300], outline=0, width=3)     # view A
    d.rectangle([560, 80, 900, 300], outline=0, width=3)    # view B
    d.line([80, 360, 380, 360], fill=0, width=2)            # dim under A
    d.polygon([(80, 360), (104, 352), (104, 368)], fill=0)
    d.polygon([(380, 360), (356, 352), (356, 368)], fill=0)
    d.line([560, 360, 900, 360], fill=0, width=2)           # dim under B
    d.polygon([(560, 360), (584, 352), (584, 368)], fill=0)
    d.polygon([(900, 360), (876, 352), (876, 368)], fill=0)
    d.line([420, 80, 420, 300], fill=0, width=2)            # dim right of A
    d.polygon([(420, 80), (412, 104), (428, 104)], fill=0)
    d.polygon([(420, 300), (412, 276), (428, 276)], fill=0)
    d.line([940, 80, 940, 300], fill=0, width=2)            # dim right of B
    d.polygon([(940, 80), (932, 104), (948, 104)], fill=0)
    d.polygon([(940, 300), (932, 276), (948, 276)], fill=0)
    path = tmp_path / "sheet.png"
    img.save(path)
    return path


# --------------------------------------------------------------------------
# raster token ingestion (the pipeline-shape bug)
# --------------------------------------------------------------------------
def test_pipeline_ocr_token_shapes_bind(tmp_path):
    path = _sheet_png(tmp_path)
    tokens = [
        # RapidOCR/Tesseract shape: bbox_px dict + confidence.
        {"text": "150", "x": 230, "y": 340, "confidence": 0.95,
         "bbox_px": {"x": 205, "y": 330, "w": 50, "h": 20}},
        {"text": "110", "x": 445, "y": 190, "confidence": 0.93,
         "bbox_px": {"x": 425, "y": 180, "w": 44, "h": 20}},
        {"text": "85", "x": 730, "y": 340, "confidence": 0.96,
         "bbox_px": {"x": 710, "y": 330, "w": 40, "h": 20}},
        # Centre-only shape (vector words / angled OCR passes).
        {"text": "55", "x": 965, "y": 190, "confidence": 0.9},
    ]
    result = parse_raster_dimensions(path, tokens)
    assert len(result["dimensions"]) == 4, result["evidence"]
    assert result["unbound_tokens"] == []
    by_text = {d["text"]: d for d in result["dimensions"]}
    assert by_text["150"]["bbox_source"] == "bbox_px"
    assert by_text["150"]["ocr_confidence"] == pytest.approx(0.95)
    assert by_text["55"]["bbox_source"] == "center_only"
    assert by_text["55"]["low_confidence"] is True  # centre-only discounted
    assert any("centre-only" in r
               for r in by_text["55"]["low_confidence_reasons"])
    # Per-view pairing + scales: A at 0.5 mm/px, B at 0.25 mm/px.
    assert by_text["150"]["view_index"] == 0
    assert by_text["85"]["view_index"] == 1
    scales = {s["view_index"]: s for s in result["per_view_scale"]}
    assert scales[0]["mm_per_px"] == pytest.approx(0.5, abs=0.02)
    assert scales[0]["consistent"] is True
    assert scales[0]["used_dimension_indices"]
    verdict = result["verdict_input"]
    assert verdict["sheet"]["n_views"] == 2
    assert verdict["views"][0]["usable_for_verdict"] is True
    assert verdict["views"][0]["n_usable_dimensions"] == 2


def test_token_kinds_and_ambiguity_flags(tmp_path):
    path = _sheet_png(tmp_path)
    tokens = [
        {"text": "37.5°", "bbox_px": {"x": 205, "y": 330, "w": 50, "h": 20},
         "confidence": 0.95},
        {"text": "040", "bbox_px": {"x": 425, "y": 180, "w": 44, "h": 20},
         "confidence": 0.92},                      # Ø40 misread
        {"text": "2HOLES10.5",
         "bbox_px": {"x": 710, "y": 330, "w": 40, "h": 20},
         "confidence": 0.98},
        {"text": "M10x1.5", "bbox_px": {"x": 710, "y": 390, "w": 60, "h": 20},
         "confidence": 0.9},
        {"text": "36h7", "bbox_px": {"x": 205, "y": 390, "w": 50, "h": 20},
         "confidence": 0.9},
        {"text": "700-9", "bbox_px": {"x": 425, "y": 390, "w": 50, "h": 20},
         "confidence": 0.9},                       # OCR fusion
    ]
    result = parse_raster_dimensions(path, tokens)
    by_text = {d["text"]: d for d in result["dimensions"]}
    assert by_text["37.5°"]["kind"] == "angle"
    assert by_text["37.5°"]["unit"] == "deg"
    assert by_text["040"]["kind"] == "diameter"
    assert by_text["040"]["value_mm_or_raw"] == 40.0
    assert by_text["040"]["ambiguous"] is True
    assert by_text["040"]["low_confidence"] is True
    assert by_text["2HOLES10.5"]["kind"] == "diameter"
    assert by_text["2HOLES10.5"]["quantity"] == 2
    assert by_text["2HOLES10.5"]["value_mm_or_raw"] == pytest.approx(10.5)
    assert by_text["M10x1.5"]["kind"] == "thread"
    assert by_text["M10x1.5"]["pitch"] == pytest.approx(1.5)
    assert by_text["36h7"]["kind"] == "linear"
    assert by_text["36h7"]["fit"] == "h7"
    assert by_text["700-9"]["ambiguous"] is True
    assert by_text["700-9"]["low_confidence"] is True
    # Angle/thread/ambiguous dims never enter a per-view scale.
    for scale in result["per_view_scale"]:
        used = set(scale["used_dimension_indices"])
        for idx, dim in enumerate(result["dimensions"]):
            if dim["kind"] in ("angle", "thread") or dim["ambiguous"]:
                assert idx not in used


def test_duplicate_tokens_and_conflicting_values(tmp_path):
    path = _sheet_png(tmp_path)
    tokens = [
        {"text": "150", "bbox_px": {"x": 205, "y": 330, "w": 50, "h": 20},
         "confidence": 0.80},
        {"text": "150", "bbox_px": {"x": 207, "y": 331, "w": 50, "h": 20},
         "confidence": 0.97},                      # duplicate, kept
        {"text": "999", "bbox_px": {"x": 205, "y": 330, "w": 50, "h": 20},
         "confidence": 0.9},                       # same line, conflict
    ]
    result = parse_raster_dimensions(path, tokens)
    assert len(result["dimensions"]) == 2, result["evidence"]
    assert all(d["low_confidence"] for d in result["dimensions"])
    assert any("conflicting values" in r for d in result["dimensions"]
               for r in d["low_confidence_reasons"])
    assert any("duplicate" in e for e in result["evidence"])


# --------------------------------------------------------------------------
# mega-view honesty + part isolation + verdict packaging
# --------------------------------------------------------------------------
def test_mega_view_flagged_not_confident():
    np = pytest.importorskip("numpy")
    ink = np.zeros((1685, 1192), dtype=bool)
    # Dense geometry spanning most of the sheet, bridged into one cluster.
    for x0 in range(150, 1000, 120):
        ink[300:1300, x0:x0 + 4] = True
    for y0 in range(300, 1300, 120):
        ink[y0:y0 + 4, 150:1050] = True
    views = segment_raster_views(ink)
    assert len(views) == 1
    assert views[0]["possibly_multi_part_merged"] is True
    assert views[0]["low_confidence"] is True
    assert views[0]["confidence"] <= 0.50
    regions = isolate_part_regions(views)
    assert len(regions) == 1 and regions[0]["low_confidence"] is True
    verdict = raster_verdict_input(
        {"dimensions": [], "views": views, "view_pairing": [],
         "per_view_scale": [], "unbound_tokens": []})
    assert verdict["verdict_ready"] is False
    assert verdict["sheet"]["multi_part_suspected"] is True
    assert any("not isolated" in r for r in verdict["clarification_reasons"])


def test_part_regions_group_nearby_views():
    def view(i, bbox):
        return {"view_index": i, "bbox": bbox, "confidence": 0.85,
                "low_confidence": False,
                "possibly_multi_part_merged": False,
                "segmentation_method": "ink_cluster"}
    views = [view(0, [0, 0, 300, 200]), view(1, [0, 260, 300, 460]),
             view(2, [900, 0, 1200, 200]), view(3, [900, 260, 1200, 460])]
    regions = isolate_part_regions(views)
    assert len(regions) == 2
    assert regions[0]["view_indices"] == [0, 1]
    assert regions[1]["view_indices"] == [2, 3]
    assert all(r["low_confidence"] is False for r in regions)


def test_verdict_input_strict_usable_flags():
    views = [{"view_index": 0, "bbox": [0, 0, 400, 300], "confidence": 0.9,
              "low_confidence": False, "possibly_multi_part_merged": False,
              "segmentation_method": "ink_cluster"}]
    dims = [
        {"text": "200", "value_mm_or_raw": 200.0, "kind": "linear",
         "span_px": 400.0, "confidence": 0.95, "low_confidence": False,
         "line_bbox": [0, 320, 400, 320]},
        {"text": "100", "value_mm_or_raw": 100.0, "kind": "linear",
         "span_px": 200.0, "confidence": 0.95, "low_confidence": False,
         "line_bbox": [420, 0, 420, 200]},
        {"text": "260", "value_mm_or_raw": 260.0, "kind": "linear",
         "span_px": 120.0, "confidence": 0.9, "low_confidence": False,
         "line_bbox": [0, 340, 120, 340]},   # Ø60 misread: scale outlier
    ]
    verdict = raster_verdict_input(
        {"dimensions": dims, "views": views, "unbound_tokens": []})
    entry = verdict["views"][0]
    usable = {d["text"]: d["usable_for_verdict"]
              for d in entry["dimensions"]}
    assert usable == {"200": True, "100": True, "260": False}
    outlier = [d for d in entry["dimensions"] if d["text"] == "260"][0]
    assert any("implied scale deviates" in r for r in outlier["reasons"])


# --------------------------------------------------------------------------
# bevel / taper / silhouette
# --------------------------------------------------------------------------
_FLANGE_SEGS = [
    {"x0": 0.0, "x1": 26.9, "r_in": 38.95, "r_out": 105.0},
    {"x0": 26.9, "x1": 69.0, "r_in": 38.95, "r_out": 58.5},
    {"x0": 69.0, "x1": 78.0, "r_in": 38.95, "r_out": 44.45},
]
_ANGLE_DIMS = [
    {"value": 37.5, "kind": "angle", "unit": "deg", "text": "37.5°"},
    {"value": 1.6, "kind": "linear", "text": "root face 1.6"},
]


def test_bevel_from_polyline_with_taper():
    points = [(0, 105), (26.9, 105), (26.9, 58.5), (68.9, 44.6),
              (74.9, 44.6), (77.9, 40.7)]
    res = extract_bevel_features(points, _ANGLE_DIMS)
    assert len(res["bevels"]) == 1 and len(res["tapers"]) == 1
    bevel = res["bevels"][0]
    assert bevel["angle_from_face_deg"] == pytest.approx(37.5, abs=0.5)
    assert bevel["angle_from_axis_deg"] == pytest.approx(52.5, abs=0.5)
    assert bevel["angle_convention"] == "from_face"
    assert bevel["angle_residual_deg"] < 0.5
    assert bevel["axial_length_mm"] == pytest.approx(3.0, abs=0.1)
    assert bevel["radial_depth_mm"] == pytest.approx(3.9, abs=0.1)
    assert bevel["root_face_mm"] == pytest.approx(1.6)
    assert bevel["low_confidence"] is False
    assert bevel["builder_hint"]["op"] == "revolve_profile_bevel"
    taper = res["tapers"][0]
    assert taper["angle_from_axis_deg"] == pytest.approx(18.7, abs=0.5)


def test_bevel_from_edges_excludes_hatching_and_leaders():
    edges = [
        (26.9, 58.8, 68.9, 44.6),     # hub taper
        (74.9, 44.6, 77.9, 40.7),     # weld bevel
        (73.3, 46.6, 59.8, 64.3),     # angle leader line (off boundary)
    ]
    # 45° section hatching inside the flange.
    for i in range(8):
        edges.append((float(i * 3), 45.0, float(i * 3 + 20), 65.0))
    res = extract_bevel_features(
        {"segments": _FLANGE_SEGS, "edges": edges}, _ANGLE_DIMS)
    assert len(res["bevels"]) == 1, res["evidence"]
    assert res["bevels"][0]["angle_from_face_deg"] == pytest.approx(
        37.5, abs=0.5)
    assert len(res["tapers"]) == 1
    assert any("hatch" in e or "off-boundary" in e
               for e in res["evidence"])


def test_bevel_explicit_angle_only_and_none():
    res = extract_bevel_features({"segments": _FLANGE_SEGS}, _ANGLE_DIMS)
    assert len(res["bevels"]) == 1
    bevel = res["bevels"][0]
    assert bevel["source"] == "explicit_angle_only"
    assert bevel["low_confidence"] is True
    # wall 44.45-38.95=5.5, root 1.6 -> radial 3.9, axial 3.9*tan(37.5)
    assert bevel["radial_depth_mm"] == pytest.approx(3.9, abs=0.01)
    assert bevel["axial_length_mm"] == pytest.approx(
        3.9 * math.tan(math.radians(37.5)), abs=0.01)

    none = extract_bevel_features({"segments": _FLANGE_SEGS}, [])
    assert none["features"] == [] and none["low_confidence"] is True


def test_bevel_staircase_low_confidence():
    stair = [{"x0": float(i * 2), "x1": float(i * 2 + 2), "r_in": 10.0,
              "r_out": 30.0 - i * 1.53} for i in range(6)]
    stair.append({"x0": 12.0, "x1": 40.0, "r_in": 10.0, "r_out": 30.0})
    res = extract_bevel_features(stair, [])
    assert len(res["features"]) == 1
    assert res["features"][0]["source"] == "stepped_profile_staircase"
    assert res["features"][0]["low_confidence"] is True


def test_silhouette_bevel_aware_and_residuals():
    points = [(0, 105), (26.9, 105), (26.9, 58.5), (68.9, 44.6),
              (74.9, 44.6), (77.9, 40.7)]
    bevels = extract_bevel_features(points, _ANGLE_DIMS)["bevels"]
    sil = expected_section_silhouette({"segments": _FLANGE_SEGS}, bevels)
    env = sil["envelope"]
    assert env["outer_diameter_mm"] == pytest.approx(210.0)
    assert env["bore_diameter_mm"] == pytest.approx(77.9)
    # End diameter is the bevel root diameter (~81.4), not hub OD 88.9.
    assert env["end_diameters_mm"]["x_max"] == pytest.approx(81.4, abs=0.5)
    assert sil["view_extents"]["section"]["height_mm"] == pytest.approx(210.0)
    assert sil["view_extents"]["face"] == {"width_mm": 210.0,
                                           "height_mm": 210.0}
    cmp = compare_silhouette_extents(
        sil, {"section": {"width_mm": 78.0, "height_mm": 210.0},
              "face": {"width_mm": 210.0, "height_mm": 210.0}})
    assert cmp["max_abs_residual_pct"] < 0.5
    assert cmp["within_tol"] is None      # no threshold imposed here
    cmp_tol = compare_silhouette_extents(
        sil, {"section": {"width_mm": 78.0, "height_mm": 210.0}},
        tol_pct=0.1)
    assert cmp_tol["within_tol"] in (True, False)

    empty = expected_section_silhouette(None)
    assert empty["envelope"] is None and empty["low_confidence"] is True
