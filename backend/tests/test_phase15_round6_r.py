"""Phase 15 round 6 worker R.

Generic, gates unchanged, never guess:
- FAIR3_12 mounting plate: the edge-on side elevation (full-span
  top/bottom edges split into collinear halves at the bore
  centreline) was exiled as a lettering/panel strip, so no
  front elevation segmented and no solid built.  Collinear chained
  coverage now proves a real edge; the plate builds at Ø230x25.
- FAIR3_16 collar: front end view (OD54 H, flats50 V) + thin side
  companion (W15 H) both tagged "height" and conflicted, leaving
  height an untagged placeholder.  End-view axial envelope tags
  length=OD, width=cross-section, height=axial width; spec-table
  M6/split blockers surface; no invented corner holes.
- FAIR3_18 variant plate: variant-selection + undimensioned hole
  pattern is the sole blocker; parametric/multi-part/scale/
  variant-entry echoes fold away.
- FAIR3_02 ball bracket: detail-labelled elevation companion
  stacked with the top view supplies the CHECK_A front crop.
  (Model height datum -- 0.645in is plate-top to ball-top, not
  overall -- is the vector builder's fix; see worker report.)
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.blind_reconstructor import (
    _detail_elevation_front_bounds)
from app.services.multiview_engine import (
    _tag_envelope, consolidate_variant_table_clarifications)
from app.services.sheet_segmenter import (
    _is_panel_frame_cluster, segment_pdf_sheet)

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"


# --- segmenter: split full-span edge is not lettering ----------------

def _strip_view(segs, w=114.0, h=12.4):
    return {"bbox": [216.0, 275.4, 216.0 + w, 275.4 + h],
            "w": w, "h": h, "segs": segs, "circles": []}


def test_panel_frame_split_plate_elevation_not_lettering():
    # Top/bottom edges split at the centreline x=272.9: longest
    # segment 56.4 < w/2, but chained coverage is the full width.
    segs = [
        (216.5, 275.4, 272.9, 275.4), (272.9, 275.4, 329.3, 275.4),
        (216.5, 287.8, 272.9, 287.8), (272.9, 287.8, 329.3, 287.8),
        (216.0, 275.9, 216.0, 287.3), (329.8, 275.9, 329.8, 287.3),
    ]
    assert _is_panel_frame_cluster(_strip_view(segs), [], []) is False


def test_panel_frame_lettering_strip_still_furniture():
    # Glyph fragments: no collinear line covers the strip width.
    segs = []
    for i in range(14):
        x = 220.0 + i * 8.0
        segs += [(x, 278.0, x + 4.0, 278.0), (x, 285.0, x + 3.0, 285.0),
                 (x, 278.0, x, 285.0)]
    assert _is_panel_frame_cluster(_strip_view(segs), [], []) is True


# --- multiview: end-view axial envelope tagging ----------------------

def _bound_dim(raw, value, axis, view_type, span):
    return {"kind": "unknown", "value": value, "unit": "mm",
            "raw_text": raw, "confidence": 0.98,
            "span_px": span, "axis": axis, "view_type": view_type}


def test_end_view_axial_envelope_tags_height():
    views = [
        {"view_type": "front",
         "bounds": {"x": 120.0, "y": 296.0, "w": 96.0, "h": 91.5}},
        {"view_type": "side",
         "bounds": {"x": 300.0, "y": 304.0, "w": 29.0, "h": 85.4}},
    ]
    dims = [
        _bound_dim("Outer Diameter (OD) 54 mm", 54.0, "H", "front",
                   96.0),
        _bound_dim("Distance Across Flats (F) 50 mm", 50.0, "V",
                   "front", 91.5),
        _bound_dim("Width (W) 15 mm", 15.0, "H", "side", 29.0),
    ]
    env = _tag_envelope(views, dims, {}, "mm")
    tags = env["tags"]
    assert tags["length"]["value_mm"] == 54.0
    assert tags["width"]["value_mm"] == 50.0
    assert tags["height"]["value_mm"] == 15.0
    assert tags["height"]["provenance"] == \
        "end_view_axial_width_envelope"
    assert not any("conflicting tags" in a for a in env["ambiguous"])


def test_end_view_requires_diameter_evidence():
    # Same geometry without the OD descriptor: front-V vs side-H
    # height conflict stays untagged (never guessed).
    views = [
        {"view_type": "front",
         "bounds": {"x": 120.0, "y": 296.0, "w": 96.0, "h": 91.5}},
        {"view_type": "side",
         "bounds": {"x": 300.0, "y": 304.0, "w": 29.0, "h": 85.4}},
    ]
    dims = [
        _bound_dim("54", 54.0, "H", "front", 96.0),
        _bound_dim("50", 50.0, "V", "front", 91.5),
        _bound_dim("15", 15.0, "H", "side", 29.0),
    ]
    env = _tag_envelope(views, dims, {}, "mm")
    assert env["tags"]["height"] is None


# --- variant-table clarification consolidation -----------------------

_VARIANT = ("Variant table keyed to raster isometric dimension "
            "letters A/B/C: RCP4002 (4”): A=4.163 x B=4 x C=0.72 in "
            "(envelope 105.74 x 101.6 x 18.288 mm). Select a variant "
            "to bind the envelope. Hole pattern visible in the "
            "raster isometric view is undimensioned.")


def test_variant_table_echoes_fold_to_sole_blocker():
    items = [
        _VARIANT,
        "Parametric drawing: dimensions are symbols (a, A, B, C) "
        "keyed to a size table. Select a variant row to bind "
        "dimensions: vise, row-2.",
        "Multi-part detail sheet detected (part isolation "
        "confidence low). Select which part to reconstruct: "
        "Station, Station.",
        "Dimension-line scale could not be calibrated within "
        "±0.5% — confirm dimensions manually.",
        "6 distinct bound dimension(s) not modeled (no solid "
        "built; 8 table/variant entries): '4” RCP4002 4.163' "
        "(105.74 mm). Confirm which variant/feature each "
        "dimensions before VERIFIED.",
    ]
    assert consolidate_variant_table_clarifications(items) == [_VARIANT]


def test_variant_consolidation_preserves_distinct_blockers():
    items = [_VARIANT, "Units assumed mm — confirm?",
             "Groove depth not dimensioned in any view."]
    assert consolidate_variant_table_clarifications(items) == items
    # No variant item: nothing folds.
    items2 = ["Dimension-line scale could not be calibrated "
              "within ±0.5% — confirm dimensions manually."]
    assert consolidate_variant_table_clarifications(items2) == items2


# --- detail elevation front bounds -----------------------------------

def _view(vt, bbox, nsegs=60, source="projection_alignment"):
    x0, y0, x1, y1 = bbox
    segs = [(x0 + i, y0 + 5.0, x0 + i + 30.0, y0 + 5.0)
            for i in range(nsegs)]
    return {"view_type": vt, "bbox": list(bbox), "w": x1 - x0,
            "h": y1 - y0, "segs": segs, "circles": [],
            "classification_source": source}


def test_detail_elevation_supplies_front_bounds():
    views = [_view("top", [111.0, 82.0, 507.0, 325.0]),
             _view("detail", [217.0, 388.0, 577.0, 514.0])]
    b = _detail_elevation_front_bounds(views, {"top": {}}, 2.0)
    assert b is not None
    assert b["w"] == pytest.approx(360.0 * 2.0 + 6.0)
    assert b["h"] == pytest.approx(126.0 * 2.0 + 6.0)
    # Front already present / explicit detail label: no supplement.
    assert _detail_elevation_front_bounds(
        views, {"top": {}, "front": {}}, 2.0) is None
    views[1]["classification_source"] = "explicit_label"
    assert _detail_elevation_front_bounds(
        views, {"top": {}}, 2.0) is None


def test_detail_elevation_ambiguous_or_unstacked_rejected():
    top = _view("top", [111.0, 82.0, 507.0, 325.0])
    side_detail = _view("detail", [560.0, 82.0, 880.0, 210.0])
    assert _detail_elevation_front_bounds(
        [top, side_detail], {"top": {}}, 2.0) is None
    d1 = _view("detail", [217.0, 388.0, 577.0, 514.0])
    d2 = _view("detail", [217.0, 540.0, 577.0, 640.0])
    assert _detail_elevation_front_bounds(
        [top, d1, d2], {"top": {}}, 2.0) is None


# --- real sheets ------------------------------------------------------

def _sheet(name):
    path = FAIR3 / name
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    return segment_pdf_sheet(path)


def test_fair3_12_side_elevation_segmented_as_front():
    sheet = _sheet("FAIR3_D02.pdf")
    by_type = {v["view_type"]: v for v in sheet["views"]}
    assert "top" in by_type and "front" in by_type
    front = by_type["front"]
    # Edge-on plate strip: width = top diameter extent, thin height
    # (25 mm at the sheet scale), stacked below the top view.
    assert front["w"] == pytest.approx(by_type["top"]["w"], abs=2.0)
    assert front["h"] < 0.2 * front["w"]
    assert front["bbox"][1] > by_type["top"]["bbox"][3]


def test_fair3_02_detail_elevation_front_candidate():
    sheet = _sheet("FAIR3_A07.pdf")
    vb = {v["view_type"]: {} for v in sheet["views"]
          if v["view_type"] in ("top", "front", "side")}
    assert "front" not in vb
    assert _detail_elevation_front_bounds(
        sheet["views"], vb, 2.0) is not None


def _analyze(name):
    path = FAIR3 / name
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    from app.services.blind_reconstructor import analyze_drawing_blind
    return analyze_drawing_blind(
        drawing_path=path, file_extension=".pdf",
        conversion_id=f"r6r_{path.stem}", units="mm",
        projection="third_angle", page_index=0, fast_ocr=False)


def test_fair3_16_collar_envelope_and_precise_blockers():
    ana = _analyze("FAIR3_D06.pdf")
    params = ana["suggested_params"]
    assert (params["length"], params["width"], params["height"]) \
        == (54.0, 50.0, 15.0)
    assert params["_envelope_tags"]["height"] == \
        "end_view_axial_width_envelope"
    # No invented corner-hole pattern on the end view.
    assert params["hole_pattern_count"] == 0
    missing = ana["missing_info"]
    assert not any("height" in m.lower() and "placeholder" in m
                   for m in missing)
    assert not any("Top-view envelope" in m for m in missing)
    assert any("M6" in m and "not dimensioned" in m for m in missing)
    assert any("Two-piece" in m for m in missing)


def test_fair3_18_variant_selection_sole_blocker():
    ana = _analyze("FAIR3_D08.pdf")
    missing = ana["missing_info"]
    assert len(missing) == 1, missing
    assert "Select a variant" in missing[0]
    assert "undimensioned" in missing[0]
