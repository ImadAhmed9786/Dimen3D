"""Phase 26: part-number extraction guard, keyway/setscrew consumption
honesty, bound-bore hub geometry (generic, no vendor names)."""
from app.services.ocr_engine import extract_dimensions_from_texts
from app.services.vector_pdf_reconstructor import _reconcile_bound_callouts
from app.schemas import ParametricModelSpec


def _texts(*ts):
    return [{"text": t, "confidence": 0.95} for t in ts]


def test_part_number_embedded_size_not_a_dimension():
    dims = extract_dimensions_from_texts(_texts(
        "ABC-4BF-TRB-35MM", "XYZ05-013D1", "35", "M10"))
    raws = [d["raw_text"] for d in dims]
    assert "ABC-4BF-TRB-35MM" not in raws
    assert "XYZ05-013D1" not in raws
    assert "35" in raws  # bare table value still extracts


def test_thread_fraction_not_suppressed_by_part_number_guard():
    dims = extract_dimensions_from_texts(_texts('1/2"'))
    assert dims and abs(dims[0]["value"] - 0.5) < 1e-9


def _spec_with_segment():
    return ParametricModelSpec(
        part_type="multiview_feature_graph", length=104.775, width=63.5,
        height=63.5,
        feature_graph={"revolve_axis": "X", "revolve_segments": [
            {"x0": 0.0, "x1": 9.525, "r_out": 28.575, "r_in": 15.875}]})


def test_setscrew_not_consumed_by_coincidental_segment_length():
    bound = [{"text": "TWO, 3/8 - 16 SETSCREW", "kind": "setscrew_callout",
              "value_mm": 9.525, "quantity": 2}]
    feats = [{"id": "step_1", "feature_type": "stepped_segment",
              "params": {"outer_diameter_mm": 57.15, "length_mm": 9.525,
                         "axial_length_mm": 9.525}}]
    annotated, blocking = _reconcile_bound_callouts(
        bound, _spec_with_segment(), feats)
    assert annotated[0]["consumed"] is False
    assert blocking


def test_keyway_not_consumed_by_coincidental_value():
    bound = [{"text": "1/4 X 1/8 KEYWAY", "kind": "keyway_callout",
              "value_mm": 6.35, "width_mm": 6.35, "depth_mm": 3.175}]
    feats = [{"id": "step_1", "feature_type": "stepped_segment",
              "params": {"outer_diameter_mm": 57.15, "length_mm": 6.35,
                         "axial_length_mm": 6.35}}]
    annotated, blocking = _reconcile_bound_callouts(
        bound, _spec_with_segment(), feats)
    assert annotated[0]["consumed"] is False
    assert blocking
