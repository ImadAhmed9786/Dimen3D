"""Phase 15 round2 worker G: thread/hole/hex modeling.

Generic mechanisms under test (no per-part/vendor hacks):
- P-pitch metric thread parsing (M24-P1.5 / M40-P1.5) in the
  vector path: major/pitch/tap designation, depiction assignment;
- gauge fastener hole callouts ('#8 SCREW', '#10/#8 CLEARANCE',
  '5/32 RIVET', '#8 THRU 6x') consumed only by modeled THRU holes
  clearing the fastener nominal (blind holes / wrong sizes block);
- hex outer prism / hex bore modeled as actual prism cuts when
  across-flats matches a band diameter and the band extent is
  determined, else a precise blocker;
- threaded blind hole assignment from an end-view tap circle plus
  an explicit depth dimension stacked under the callout (depth
  never guessed);
- counterbore/step depth from a rotated companion elevation
  (floor segment, or symmetric step levels with dimensioned web
  thickness).
"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas import ParametricModelSpec
from app.services.vector_pdf_reconstructor import (
    _counterbore_depth_evidence,
    _gauge_hole_callout,
    _hexagon_in_view,
    _parse_thread_callout,
    _reconcile_bound_callouts,
    _thread_designations,
    reconstruct_cad_vector_pdf,
)

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"


# ---- P-pitch thread parsing ----------------------------------------------

@pytest.mark.parametrize("text,major,pitch,tap", [
    ("M24-P1.5", 24.0, 1.5, 22.5),
    ("M40-P1.5 1.969", 40.0, 1.5, 38.5),
    ("M7x1 TO FIT HEATBREAK", 7.0, 1.0, 6.0),
    ("M12P1.25", 12.0, 1.25, 10.75),
])
def test_p_pitch_thread_parsing(text, major, pitch, tap):
    pt = _parse_thread_callout({"text": text, "value_mm": major})
    assert pt["major_mm"] == major
    assert pt["pitch_mm"] == pitch
    assert pt["tap_drill_mm"] == tap
    assert pt["designation"] == f"M{major:g}x{pitch:g}"


def test_p_pitch_in_thread_designations():
    found = _thread_designations([], ("M24-P1.5", "M40-P1.5"))
    assert (24.0, 22.5, "M24x1.5") in found
    assert (40.0, 38.5, "M40x1.5") in found


def test_gauge_screw_is_not_a_thread():
    # No TPI: '#8 SCREW' is a hole for the gauge screw, not a tap.
    assert _parse_thread_callout(
        {"text": "#8 SCREW", "value_mm": 4.1656}) is None
    gauge = _gauge_hole_callout({"text": "#8 SCREW", "gauge": 8,
                                 "descriptor": "SCREW"})
    assert gauge["nominal_mm"] == pytest.approx(4.1656, abs=0.001)
    assert _gauge_hole_callout({"text": "5/32 RIVET"})["nominal_mm"] \
        == pytest.approx(3.9688, abs=0.001)
    assert _gauge_hole_callout({"text": "#8-32 UNC"}) is None


# ---- gauge hole reconciliation -------------------------------------------

def _plate_spec(hole_dias, depth=None):
    return ParametricModelSpec(
        part_type="custom_profile", part_name="plate", units="mm",
        length=60.0, width=40.0, height=3.0,
        holes=[{"id": f"hole_{i + 1}", "label": "hole",
                "x": -20.0 + 8.0 * i, "y": 0.0, "diameter": d,
                "depth": depth, "count": 1}
               for i, d in enumerate(hole_dias)],
        operations=[], feature_graph={"source": "test"})


def _bound(text, kind="hole_callout", **kw):
    return {"text": text, "kind": kind, **kw}


def test_clearance_rivet_consumed_by_thru_holes():
    spec = _plate_spec([4.14, 4.14] + [4.978] * 6)
    bound = [_bound("#10 CLEARANCE", gauge=10, descriptor="CLEARANCE"),
             _bound("#8 CLEARANCE", gauge=8, descriptor="CLEARANCE"),
             _bound("5/32 RIVET", descriptor="RIVET")]
    annotated, blocking = _reconcile_bound_callouts(bound, spec, [])
    assert blocking == []
    assert all(b["consumed"] for b in annotated)
    assert annotated[0]["gauge_hole"]["modeled_count"] == 6
    assert annotated[1]["gauge_hole"]["modeled_count"] == 2


def test_gauge_hole_quantity_and_blind_block():
    # Quantity stated but not enough holes in the clearance band.
    spec = _plate_spec([4.31, 4.31])
    annotated, blocking = _reconcile_bound_callouts(
        [_bound("#8 THRU 6x", gauge=8, descriptor="THRU",
                quantity=6)], spec, [])
    assert blocking and not annotated[0]["consumed"]
    # Blind holes never consume a clearance callout (depth guess).
    spec = _plate_spec([4.31] * 6, depth=2.0)
    annotated, blocking = _reconcile_bound_callouts(
        [_bound("#8 THRU 6x", gauge=8, descriptor="THRU",
                quantity=6)], spec, [])
    assert blocking and not annotated[0]["consumed"]
    # Holes far above the clearance band do not consume it either.
    spec = _plate_spec([6.5] * 6)
    annotated, blocking = _reconcile_bound_callouts(
        [_bound("#8 CLEARANCE", gauge=8, descriptor="CLEARANCE")],
        spec, [])
    assert blocking and not annotated[0]["consumed"]


def test_screw_gauge_consumed_by_plate_holes():
    spec = _plate_spec([4.166] * 13)
    annotated, blocking = _reconcile_bound_callouts(
        [_bound("#8 SCREW", kind="thread_callout", gauge=8,
                descriptor="SCREW", value_mm=4.1656)], spec, [])
    assert blocking == []
    assert annotated[0]["gauge_hole"]["modeled_count"] == 13


# ---- counterbore depth from companion elevation --------------------------

def _view(w, h, segs, view_type="side"):
    return {"bbox": [0.0, 0.0, float(w), float(h)], "w": float(w),
            "h": float(h), "cx": w / 2.0, "cy": h / 2.0,
            "view_type": view_type,
            "segs": [(x1, h - y1, x2, h - y2) for x1, y1, x2, y2 in segs],
            "circles": []}


def test_counterbore_depth_rotated_floor_segment():
    # Thickness horizontal (view width 12), vertical floor segment
    # spanning the counterbore diameter at level x=3, centred on
    # the hole shared coordinate y=20.
    side = _view(12, 40, [(3, 17.5, 3, 22.5)])
    hole = {"cx": 20.0, "cy": 20.0, "dias": [4.3, 5.0]}
    found = _counterbore_depth_evidence(
        hole, "top", {"side": side}, {"linear_dims": []}, 1.0, 12.0)
    assert found is not None and found[0] == 3.0


def test_counterbore_depth_symmetric_step_levels():
    # Disc faces at x=3.175/9.525 in a 12.7-thick companion
    # elevation, web thickness 6.35 dimensioned: step depth
    # 3.175 from each face.
    segs = [(3.175, 0, 3.175, 55), (9.525, 0, 9.525, 55),
            (0, 0, 12.7, 0), (0, 55, 12.7, 55)]
    side = _view(12.7, 55, segs)
    hole = {"cx": 27.9, "cy": 4.1, "dias": [4.31, 4.91]}
    parsed = {"linear_dims": [{"value_mm": 6.35}],
              "_bound_callouts": []}
    found = _counterbore_depth_evidence(
        hole, "top", {"side": side}, parsed, 1.0, 12.7)
    assert found is not None
    assert found[0] == pytest.approx(3.175, abs=0.01)
    # Without the dimensioned web thickness the depth is not
    # determined and keeps blocking.
    assert _counterbore_depth_evidence(
        hole, "top", {"side": side},
        {"linear_dims": [], "_bound_callouts": []}, 1.0, 12.7) is None


def test_hexagon_flats_and_orientation():
    # Flat-top hexagon, across flats 10, centred in a 40x40 view:
    # flat normals vertical (90 deg mod 60 = 30).
    r = 10.0 / math.sqrt(3.0)
    pts = [(20 + r * math.cos(math.radians(60 * k)),
            20 + r * math.sin(math.radians(60 * k))) for k in range(6)]
    edges = [(pts[i][0], pts[i][1], pts[(i + 1) % 6][0],
              pts[(i + 1) % 6][1]) for i in range(6)]
    view = _view(40, 40, edges, view_type="top")
    found = _hexagon_in_view(view, 1.0, (20.0, 20.0), 40.0)
    assert found is not None
    assert found[0] == pytest.approx(10.0, abs=0.2)
    assert found[1] == pytest.approx(30.0, abs=2.0)


# ---- fair3 subset ----------------------------------------------------------

def _fair3(fname):
    path = FAIR3 / fname
    if not path.exists():
        pytest.skip("fair3 drawings not present")
    return reconstruct_cad_vector_pdf(
        path, {"preview_width_px": 1584, "preview_height_px": 1224})


def test_fair3_05_gusset_screw_holes_thru_plate():
    # '#8 SCREW 13x' leader to holes in a 2.286 mm flat plate:
    # depiction shows thru holes, modeled honestly, no depth guess.
    r = _fair3("FAIR3_C01.pdf")
    assert r["spec"] is not None
    assert len(r["spec"].holes) == 13
    assert all(h.depth is None for h in r["spec"].holes)
    assert r["missing_info"] == []
    screw = [b for b in r["bound_callouts"] if b["text"] == "#8 SCREW"]
    assert screw and screw[0]["consumed"]


def test_fair3_07_clearance_rivet_consumed():
    r = _fair3("FAIR3_C03.pdf")
    for text in ("#10 CLEARANCE", "#8 CLEARANCE", "5/32 RIVET"):
        rec = [b for b in r["bound_callouts"] if b["text"] == text]
        assert rec and rec[0]["consumed"], text
    assert not any("CLEARANCE" in m or "RIVET" in m
                   for m in r["missing_info"])


def test_fair3_06_counterbore_depth_and_thru_consumed():
    r = _fair3("FAIR3_C02.pdf")
    assert not any("counterbore(s) Ø4.9" in m
                   for m in r["missing_info"])
    thru = [b for b in r["bound_callouts"] if "#8 THRU" in b["text"]]
    assert thru and thru[0]["consumed"]
    cb_ops = [o for o in r["spec"].operations
              if o.id.startswith("counterbore_")]
    assert len(cb_ops) == 6
    # Still honestly blocked by the centre step circles.
    assert r["missing_info"]


def test_fair3_08_hex_prisms_and_threads_modeled():
    r = _fair3("FAIR3_C04.pdf")
    spec = r["spec"]
    hexes = spec.feature_graph["hex_prisms"]
    assert [(round(h["across_flats_mm"], 2),
             round(h["truncation_diameter_mm"], 2)) for h in hexes] \
        == [(9.53, 10.24), (12.75, 13.74)]
    assert len([o for o in spec.operations
                if o.id.startswith("hex_flat")]) == 12
    thread_ops = [o for o in spec.operations
                  if o.id.startswith("thread_hole")]
    assert len(thread_ops) == 2
    for text in ("1/4-20 UNC", "5/16-18 UNC"):
        rec = [b for b in r["bound_callouts"] if b["text"] == text]
        assert rec and rec[0]["consumed"], text
    assert r["missing_info"] == []


def test_fair3_09_m7_thread_precise_question():
    r = _fair3("FAIR3_C05.pdf")
    assert any("Thread M7x1" in m and "tap Ø6" in m
               and "no depth has been guessed" in m
               for m in r["missing_info"])
    assert r["spec"].feature_graph["thread_unmodeled_questions"] \
        == ["M7x1"]


def test_fair3_15_p_pitch_threads_assigned_depth_blocks():
    r = _fair3("FAIR3_D05.pdf")
    assert r["spec"].feature_graph["thread_unmodeled_questions"] \
        == ["M24x1.5", "M40x1.5"]
    assert any("Thread M24x1.5" in m and "tap Ø22.5" in m
               for m in r["missing_info"])
    assert any("Thread M40x1.5" in m and "tap Ø38.5" in m
               for m in r["missing_info"])
    # No duplicate generic bound blocker for the same callouts.
    assert not any("Bound dimension 'M24" in m
                   or "Bound dimension 'M40" in m
                   for m in r["missing_info"])
