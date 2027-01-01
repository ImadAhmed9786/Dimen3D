"""Phase 46: linear dimension-to-feature assignment, duplicate /
identical-feature resolution, profile corner closure, fresh-layout
prose roles. Synthetic fixtures, varied values; gates unchanged."""
import pytest

from app.services.callout_classifier import classify_remaining_callouts
from app.services.feature_dim_graph import build_feature_dim_graph
from app.services.profile_extractor import bridge_profile_gaps


def _feat(fid, ftype, view="front", **params):
    return {"id": fid, "feature_type": ftype, "source_view": view,
            "params": params}


def _dim(value, raw=None, kind="unknown", **kw):
    d = {"id": kw.pop("id", f"d{value}"), "value": float(value),
         "unit": "mm", "kind": kind,
         "raw_text": raw if raw is not None else str(value),
         "source": "vector_dim_line", "confidence": 0.95}
    d.update(kw)
    return d


def _unassigned(fdg):
    return fdg["unassigned_dimensions"]


# --- linear assignment -------------------------------------------------
@pytest.mark.parametrize("value,axis,key", [
    (137.5, "H", "length_mm"), (42.0, "V", "thickness_mm"),
    (88.25, "H", "spacing_mm"), (19.0, "V", "height_mm")])
def test_span_witnessed_linear_binds_unique_param(value, axis, key):
    feats = [_feat("env", "outer_envelope", **{key: value}),
             _feat("hole_1", "through_hole", diameter_mm=9.0)]
    fdg = build_feature_dim_graph(
        feats, [_dim(value, axis=axis, view_type="front",
                     measured_span_pt=50.0)])
    assert _unassigned(fdg) == []
    assert feats[0]["id"] == "env"


def test_linear_without_span_evidence_refused():
    feats = [_feat("env", "outer_envelope", length_mm=137.5)]
    fdg = build_feature_dim_graph(feats, [_dim(
        137.5, source="explicit_ocr")])
    assert len(_unassigned(fdg)) == 1
    assert "no dimension-line span evidence" in _unassigned(fdg)[0]["note"]


def test_linear_ambiguous_across_features_refused():
    feats = [_feat("env", "outer_envelope", length_mm=80.0),
             _feat("slot_1", "slot", length_mm=80.0)]
    fdg = build_feature_dim_graph(feats, [_dim(
        80.0, axis="H", view_type="front", measured_span_pt=40.0)])
    assert len(_unassigned(fdg)) == 1
    assert len(_unassigned(fdg)[0]["candidates"]) == 2


def test_linear_view_scoping_disambiguates():
    feats = [_feat("env", "outer_envelope", view="front",
                   length_mm=80.0),
             _feat("slot_1", "slot", view="top", length_mm=80.0)]
    fdg = build_feature_dim_graph(feats, [_dim(
        80.0, axis="H", view_type="top", measured_span_pt=40.0)])
    assert _unassigned(fdg) == []


def test_linear_never_binds_diameter_param():
    # A bare 25 label is not a diameter callout (no Ø symbol).
    feats = [_feat("hole_1", "through_hole", diameter_mm=25.0)]
    fdg = build_feature_dim_graph(feats, [_dim(
        25.0, axis="H", view_type="front", measured_span_pt=30.0)])
    assert len(_unassigned(fdg)) == 1


def test_linear_axis_mismatch_refused():
    feats = [_feat("env", "outer_envelope", thickness_mm=12.0)]
    fdg = build_feature_dim_graph(feats, [_dim(
        12.0, axis="H", view_type="front", measured_span_pt=30.0)])
    assert len(_unassigned(fdg)) == 1


def test_square_envelope_same_feature_binds():
    feats = [_feat("env", "outer_envelope", length_mm=64.0,
                   width_mm=64.0)]
    fdg = build_feature_dim_graph(feats, [_dim(
        64.0, axis="H", view_type="front", measured_span_pt=30.0)])
    assert _unassigned(fdg) == []


# --- thread / duplicate / identical ------------------------------------
def test_thread_binds_unique_exact_hole():
    feats = [_feat("hole_1", "blind_hole", diameter_mm=14.0),
             _feat("hole_2", "through_hole", diameter_mm=6.5)]
    fdg = build_feature_dim_graph(feats, [_dim(
        14.0, raw="M14", kind="thread")])
    assert _unassigned(fdg) == []


def test_thread_two_exact_holes_refused():
    feats = [_feat("hole_1", "blind_hole", diameter_mm=14.0),
             _feat("hole_2", "blind_hole", diameter_mm=14.0)]
    fdg = build_feature_dim_graph(feats, [_dim(
        14.0, raw="M14", kind="thread")])
    assert len(_unassigned(fdg)) == 1


def test_verbatim_repeat_corroborates_linked_feature():
    feats = [_feat("bore", "central_bore", diameter_mm=73.0)]
    dims = [_dim(73.0, raw="Ø73", kind="diameter", id="a"),
            _dim(73.0, raw="Ø73", kind="diameter", id="b")]
    fdg = build_feature_dim_graph(feats, dims)
    # First links by score; the repeat must not stay unconsumed.
    assert _unassigned(fdg) == []


def test_identical_chamfer_tie_resolved():
    feats = [_feat("ch_1", "chamfer", size_mm=2.5),
             _feat("ch_2", "chamfer", size_mm=2.5)]
    fdg = build_feature_dim_graph(feats, [_dim(
        2.5, raw="2.5 x 45°", kind="chamfer")])
    assert _unassigned(fdg) == []
    assert fdg["ambiguities"] == []


def test_mixed_type_tie_stays_ambiguous():
    feats = [_feat("ch_1", "chamfer", size_mm=2.5),
             _feat("fil_1", "fillet", radius_mm=2.5)]
    # fillet role candidates are fillets only; chamfer ties with a
    # second chamfer of a different size must stay refused.
    feats.append(_feat("ch_2", "chamfer", size_mm=4.0))
    fdg = build_feature_dim_graph(feats, [_dim(
        3.1, raw="3.1 x 45°", kind="chamfer")])
    assert len(_unassigned(fdg)) == 1


# --- profile corner closure --------------------------------------------
def _rect_missing_corner(w=120.0, h=70.0, gap=3.0):
    # Bottom edge stops gap short of (w,0); right edge starts gap above.
    return [(0.0, 0.0, w - gap, 0.0), (w, gap, w, h),
            (w, h, 0.0, h), (0.0, h, 0.0, 0.0)]


@pytest.mark.parametrize("w,h,gap", [(120.0, 70.0, 3.0),
                                     (85.0, 140.0, 2.0),
                                     (200.0, 55.0, 4.5)])
def test_perpendicular_corner_closed(w, h, gap):
    out, counts = bridge_profile_gaps(
        _rect_missing_corner(w, h, gap), w, h)
    assert counts["corner_closed"] == 1
    pts = {(round(s[0], 2), round(s[1], 2)) for s in out} | {
        (round(s[2], 2), round(s[3], 2)) for s in out}
    assert (w, 0.0) in pts


def test_long_corner_extension_refused():
    out, counts = bridge_profile_gaps(
        _rect_missing_corner(120.0, 70.0, gap=25.0), 120.0, 70.0)
    assert counts.get("corner_closed", 0) == 0


def test_parallel_leaves_not_corner_closed():
    segs = [(0.0, 0.0, 50.0, 0.0), (55.0, 10.0, 120.0, 10.0)]
    _out, counts = bridge_profile_gaps(segs, 120.0, 70.0)
    assert counts.get("corner_closed", 0) == 0


def test_backward_extension_refused():
    # Leaves point away from each other's lines: no forward corner.
    segs = [(0.0, 0.0, 60.0, 0.0), (57.0, 3.0, 57.0, 40.0)]
    _out, counts = bridge_profile_gaps(segs, 120.0, 70.0)
    assert counts.get("corner_closed", 0) == 0


# --- fresh-layout prose roles ------------------------------------------
def _classify(texts):
    return classify_remaining_callouts(
        [{"text": t, "bbox": [i * 200, 0, i * 200 + 80, 10]}
         for i, t in enumerate(texts)])


@pytest.mark.parametrize("text,kind", [
    ("6 × M8, depth 14", "thread_callout"),
    ("4x M6 DEPTH 9", "thread_callout"),
    ("M10 FIXING", "thread_callout"),
    ("K7: flange width 92.5", "symbol_dimension"),
    ("K7/K12: first/last hole position 31.5", "symbol_dimension"),
    ("1.50 ±0.10 7.50 max.", "tolerance_dimension"),
    ("20 - 0,2", "tolerance_dimension"),
    ("5 slots for", "dimension_fragment"),
    ("in 4 sectors", "dimension_fragment"),
    ("CUT FROM 3mm PLATE", "descriptor_dimension"),
])
def test_phase46_bound_roles(text, kind):
    r = _classify([text])
    assert not r["unclassified_callouts"], text
    assert r["bound_callouts"][0]["kind"] == kind


@pytest.mark.parametrize("text,cat", [
    ("Centres*7", "spec_table_text"),
    ("Datum Mark*4", "spec_table_text"),
    ("L*6", "spec_table_text"),
    ("03/11/2025 09:41:07", "revision_table"),
    ("K4: Spacing of fixing holes", "spec_table_text"),
    ("C100: Dynamic load capacity (N)", "spec_table_text"),
    ("Assembly height H / clearance H2", "spec_table_text"),
    ("Block body length L1", "spec_table_text"),
    ("15-A 15-B 15-C", "catalog_meta"),
    ("QRS 24 – 68", "catalog_meta"),
    ("QRS 24 – 68 Flange", "catalog_meta"),
    ("AB Size 20", "catalog_meta"),
    ("Plugs x 4", "catalog_meta"),
    ("CUT FROM #15", "material_note"),
    ("QRS / 11-2 GB / 2", "catalog_meta"),
])
def test_phase46_nongeometric_roles(text, cat):
    r = _classify([text])
    assert not r["unclassified_callouts"], text
    cats = [b.get("category")
            for b in r.get("non_geometric_callouts") or []]
    assert cat in cats


@pytest.mark.parametrize("text", [".823", "45", "B 40", "33 / 7", "L"])
def test_phase46_refusals_stay_unclassified(text):
    r = _classify([text])
    assert [u["text"] for u in r["unclassified_callouts"]] == [text]
