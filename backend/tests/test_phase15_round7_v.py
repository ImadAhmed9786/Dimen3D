"""Phase 15 round 7 worker V.

Generic mechanisms, gates unchanged, never guess:
- FAIR3_16 collar: spec-table split/clamp/mounting evidence modeled
  at thread major diameter with precise remaining questions;
  low-contrast raster silhouette crops are invalid CHECK_A
  evidence (WARN, not FAIL).
- FAIR3_03 angle bracket: small candidates assigned by dimension
  axis (vertical = leg thickness, width-axis = gusset), isometric
  crop is not a front projection, systematic scale-outlier
  question narrows to unmodeled labels.
- FAIR3_13 V-block: column-paired V-notch section + plan view
  builds the primary size as disclosed placeholder; symbolic
  workpiece diameter / mating cap screw are not part geometry;
  other-size views are not projections of the modeled size.
- FAIR3_18: hole pattern remains undimensioned (envelope only).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.cad_engine import build_solid_part
from app.services.vector_pdf_reconstructor import (
    reconstruct_cad_vector_pdf,
)

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"


def _run(name, **kw):
    path = FAIR3 / name
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    return reconstruct_cad_vector_pdf(path, prep={}, **kw)


def _bbox(spec):
    part, log = build_solid_part(spec)
    assert all(e.get("status") in ("ok", "fallback") for e in log), log
    bb = part.bounding_box()
    return part, (bb.size.X, bb.size.Y, bb.size.Z)


# --- FAIR3_03 isometric angle bracket --------------------------------

def test_angle_bracket_axis_assignment_and_scale_narrowing():
    r = _run("FAIR3_B01.pdf")
    spec = r["spec"]
    assert (spec.length, spec.width, spec.height) == \
        pytest.approx((160.0, 160.0, 80.0), abs=0.1)
    assert spec.feature_graph["thickness_axis_evidence"] == \
        {"V": [7.5], "D": [24.0]}
    # Isometric crop is not a front projection.
    assert "front" not in r["view_bounds_map"]
    missing = " ".join(r["missing_info"])
    assert "vertical dimension(s) 7.5" in missing
    assert "width-axis dimension(s) 24" in missing
    assert "second leg's hole pattern" in missing
    # Systematic cluster narrowed: envelope/margin labels modeled,
    # only the two unassigned small labels remain in question.
    assert "Systematic label-span offset" not in missing
    assert "Scale-outlier dimension(s) with no modeled feature" \
        in missing
    assert "'7.5'" in missing and "'24'" in missing
    assert "[20.0, 80.0, 160.0]" in missing


# --- FAIR3_13 V-block -------------------------------------------------

def test_v_block_column_paired_profile():
    r = _run("FAIR3_D03.pdf")
    spec = r["spec"]
    assert spec.feature_graph["source"] == "vector_pdf_v_block"
    _part, size = _bbox(spec)
    assert size == pytest.approx((45.0, 45.0, 40.0), abs=0.1)
    holes = [o for o in spec.operations if o.id.startswith("hole_")]
    cbs = [o for o in spec.operations
           if o.id.startswith("counterbore_")]
    assert len(holes) == 4 and len(cbs) == 4
    assert spec.feature_graph["counterbore_floor_mm"] == 15.0
    assert spec.feature_graph["recess_diameters_mm"] == \
        pytest.approx([12.0, 15.961], abs=0.01)
    # Other-size column views are not projections of this size.
    assert set(r["view_bounds_map"]) <= {"front", "top"}
    missing = " ".join(r["missing_info"])
    assert "Two V-block sizes" in missing
    assert "25×45×32" in missing
    assert "locating recess" in missing
    assert "φA" not in missing
    assert "M8" not in missing
    assert "counterbore depth not determined" not in missing
    assert "Systematic label-span offset" not in missing
    assert "'13'" in missing and "'8.5'" in missing
    assert r["fdg"].get("ambiguities") == []


def test_v_notch_section_evidence_synthetic():
    from app.services.vector_pdf_reconstructor import (
        _v_notch_section_evidence)
    # 45x40 section at 1 pt/mm: lands 2.5, flanks to slot x21-24,
    # slot floor y18 (drawing coords y down, bbox height 40).
    def seg(x1, y1, x2, y2):  # mm, y up -> pt, y down
        return (x1, 40 - y1, x2, 40 - y2)
    view = {"view_type": "front", "bbox": [0, 0, 45, 40],
            "w": 45.0, "h": 40.0, "segs": [
                seg(0, 0, 45, 0), seg(0, 0, 0, 40),
                seg(45, 0, 45, 40), seg(0, 40, 2.5, 40),
                seg(42.5, 40, 45, 40),
                seg(2.5, 40, 21, 21.5), seg(42.5, 40, 24, 21.5),
                seg(21, 21.5, 21, 18), seg(24, 21.5, 24, 18),
                seg(21, 18, 24, 18)]}
    ev = _v_notch_section_evidence(view, 1.0)
    assert ev is not None
    assert ev["land_mm"] == pytest.approx(2.5, abs=0.1)
    assert ev["apex_y_mm"] == pytest.approx(20.0, abs=0.1)


# --- FAIR3_16 collar (synthetic spec evidence) ------------------------

def test_collar_spec_evidence_ops_and_questions():
    from app.schemas import ParametricModelSpec
    from app.services.blind_reconstructor import (
        _collar_precise_questions)
    from app.services.multiview_engine import _infer_parameters
    envelope = {
        "tags": {
            "length": {"value_mm": 54.0,
                       "provenance": "end_view_diameter_envelope"},
            "width": {"value_mm": 50.0,
                      "provenance": "end_view_cross_section_envelope"},
            "height": {"value_mm": 15.0,
                       "provenance": "end_view_axial_width_envelope"},
        },
        "candidates_mm": [65.0, 54.0, 50.0, 30.0, 15.0],
        "rejected_roles": [],
        "diameter_evidence": [{
            "value_mm": 54.0,
            "raw_text": "Outer Diameter (OD) 54 mm"}],
    }
    texts = [
        {"text": "two-piece shaft collar with OD flats and tapped "
                 "holes for mounting"},
        {"text": "Threaded Mounting Hole M6"},
        {"text": "Forged Clamp Screw M6 x 18"},
        {"text": "Screw Location (R) 21.49 mm"},
        {"text": "Number of Screws 2 ea"},
        {"text": "Recommended Gap 1.590 in"},
        {"text": "Bore (B) 30 mm"},
    ]
    params = _infer_parameters(
        {"circles": [], "texts": texts}, [], "mm", "third_angle",
        envelope=envelope)
    assert params["feature_graph"]["source"] == \
        "end_view_collar_flats"
    ev = params["feature_graph"]["collar"]["spec_evidence"]
    assert ev["screw_location_r_mm"] == 21.49
    assert ev["clamp_screw"] == {"major_mm": 6.0, "length_mm": 18.0}
    assert ev["mounting_thread_major_mm"] == 6.0
    op_ids = [o["id"] for o in params["operations"]]
    assert op_ids.count("clamp_hole_1") == 1
    assert "clamp_hole_2" in op_ids
    assert "mounting_hole_1" in op_ids
    assert "mounting_hole_2" in op_ids
    spec = ParametricModelSpec(
        **{k: v for k, v in params.items() if not k.startswith("_")})
    _part, size = _bbox(spec)
    assert size == pytest.approx((54.0, 15.0, 50.0), abs=0.1)
    qs = _collar_precise_questions(params)
    joined = " ".join(qs)
    assert "±21.49" in joined
    assert "unit-inconsistent" in joined
    assert "one centred on each flat" in joined
    assert "tapped depth" in joined


def test_invalid_silhouette_crop_dropped(tmp_path):
    import cv2
    import numpy as np
    from app.services.blind_reconstructor import (
        _drop_invalid_silhouette_crops)
    # Light-gray outer square + solid-black interior bars: Otsu
    # keeps only the bars (union spans width, ~half height).
    img = np.full((200, 200), 255, np.uint8)
    cv2.rectangle(img, (20, 20), (180, 180), 190, 2)
    cv2.rectangle(img, (25, 80), (55, 130), 0, -1)
    cv2.rectangle(img, (145, 80), (175, 130), 0, -1)
    # Valid crop: solid outline square.
    cv2.rectangle(img, (20, 185), (60, 198), 0, 2)
    path = tmp_path / "preview.png"
    cv2.imwrite(str(path), img)
    vb = {"front": {"x": 20, "y": 20, "w": 160, "h": 160},
          "section": {"x": 0, "y": 0, "w": 200, "h": 200}}
    kept, dropped = _drop_invalid_silhouette_crops(vb, path)
    assert "front" in dropped
    assert "section" in dropped  # contains the front crop + blob
    assert kept == {}


# --- FAIR3_18 undimensioned hole pattern ------------------------------

def test_raster_variant_holes_stay_undimensioned():
    auto = _run("FAIR3_D08.pdf")
    assert auto["spec"] is None
    missing = " ".join(auto["missing_info"]).lower()
    assert "hole pattern" in missing
    assert "undimensioned" in missing
    from app.services.parametric_table import bind_variant
    bound = bind_variant(auto["parametric"], "RCP4002")
    conf = _run("FAIR3_D08.pdf", selected_variant="RCP4002",
                symbol_values=bound["values"])
    assert conf["spec"] is not None
    assert conf["spec"].operations == []  # no guessed holes
    assert "undimensioned" in " ".join(conf["missing_info"]).lower()
