"""Phase 14 worker B — generic turned/ring adapter builder.

Axisymmetric stepped ring/flange/adapter from end-view concentric
circles + axial elevation/section step lines; every concentric
circle assigned to bore/step/thread-depiction/chamfer-edge or one
precise clarification; thread/chamfer callouts modeled-or-question;
companion-elevation-not-thin-plate routes to a stepped solid with a
precise step question instead of dead-ending.  Synthetic fixtures
plus individual fair2 sheets when present (no full benchmark).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas import ParametricModelSpec
from app.services.vector_pdf_reconstructor import (
    _parse_thread_callout,
    _reconcile_bound_callouts,
    _try_build_generic_plate_bracket,
    _try_build_turned_adapter,
    reconstruct_cad_vector_pdf,
)

REPO = Path(__file__).resolve().parents[2]
FAIR2 = REPO / "benchmark" / "real" / "fair2-heldout-drawings" / "drawings"


def _view(w, h, edges, circles=()):
    """View dict in pt coords (mm_per_pt=1); edges/circles y-up mm."""
    return {
        "bbox": [0.0, 0.0, float(w), float(h)], "w": float(w), "h": float(h),
        "cx": w / 2.0, "cy": h / 2.0,
        "segs": [(x1, h - y1, x2, h - y2) for x1, y1, x2, y2 in edges],
        "circles": [{"cx": float(cx), "cy": h - float(cy),
                     "diameter": float(d), "radius": float(d) / 2.0}
                    for cx, cy, d in circles],
    }


def _rect(w, h):
    return [(0, 0, w, 0), (w, 0, w, h), (w, h, 0, h), (0, h, 0, 0)]


def _parsed(linear=(), leaders=(), remaining=(), bound=()):
    return {"linear_dims": list(linear), "leader_callouts": list(leaders),
            "remaining_callouts": [{"text": t} for t in remaining],
            "_bound_callouts": list(bound),
            "scale_residual_rel": 0.001}


def _ring_views():
    """Ø40 flange (5 thick) + Ø30 boss, Ø16 bore, counterbore Ø24
    to depth 5; end view top, axial-horizontal section as front."""
    top = _view(40, 40, _rect(40, 40),
                circles=[(20, 20, 40), (20, 20, 24), (20, 20, 16)])
    # Elevation 12 axial x 40 dia; step lines at r=20/15 outer,
    # r=12 (x0-5) / r=8 (x5-12) inner.
    edges = [
        (0, 0, 5, 0), (5, 5, 12, 5),          # outer bottom (y=20-r)
        (0, 40, 5, 40), (5, 35, 12, 35),      # outer top
        (0, 8, 5, 8), (5, 12, 12, 12),        # inner bottom
        (0, 32, 5, 32), (5, 28, 12, 28),      # inner top
        (0, 0, 0, 8), (0, 32, 0, 40),         # left face
        (5, 0, 5, 5), (5, 35, 5, 40),         # flange shoulder
        (5, 8, 5, 12), (5, 28, 5, 32),        # counterbore floor
        (12, 5, 12, 12), (12, 28, 12, 35),    # right face
    ]
    front = _view(12, 40, edges)
    return {"top": top, "front": front}


def test_turned_ring_from_end_view_and_section():
    missing = []
    built = _try_build_turned_adapter(
        _ring_views(),
        _parsed(leaders=[
            {"kind": "diameter", "raw_text": "Ø40", "value_mm": 40.0,
             "quantity": 1, "view_type": "top"},
            {"kind": "diameter", "raw_text": "Ø16", "value_mm": 16.0,
             "quantity": 1, "view_type": "top"}]),
        1.0, "third_angle", missing)
    assert built is not None and missing == []
    spec, feats = built
    segs = spec.feature_graph["revolve_segments"]
    assert [(s["x0"], s["x1"], 2 * s["r_out"], 2 * s["r_in"])
            for s in segs] == [(0.0, 5.0, 40.0, 24.0),
                               (5.0, 12.0, 30.0, 16.0)]
    assert spec.feature_graph["revolve_axis"] == "Z"
    assert (spec.length, spec.width, spec.height) == (40.0, 40.0, 12.0)
    assigned = spec.feature_graph["concentric_circles_assigned_mm"]
    assert set(assigned) == {"16", "24", "40"}


def test_turned_unassigned_circle_blocks_precisely():
    views = _ring_views()
    views["top"]["circles"].append(
        {"cx": 20.0, "cy": 20.0, "diameter": 20.0, "radius": 10.0})
    missing = []
    built = _try_build_turned_adapter(views, _parsed(), 1.0,
                                      "third_angle", missing)
    assert built is not None
    assert len(missing) == 1
    assert "Ø20" in missing[0] and "counterbore/step" in missing[0] \
        and "depth" in missing[0]


def test_turned_external_thread_band_consumed():
    views = _ring_views()
    bound = [{"text": "M30 x 1.0", "kind": "thread_callout",
              "value_mm": 30.0}]
    missing = []
    built = _try_build_turned_adapter(
        views, _parsed(bound=bound), 1.0, "third_angle", missing)
    assert built is not None and missing == []
    spec, feats = built
    annotated, blocking = _reconcile_bound_callouts(bound, spec, feats)
    assert annotated[0]["consumed"] is True and not blocking
    assert annotated[0]["matched_to"] == \
        "thread_external:depiction_diameter"
    assert "not modeled" in annotated[0]["note"]


def test_turned_unmatched_thread_one_precise_question():
    views = _ring_views()
    bound = [{"text": "3X M3 x 0.5", "kind": "thread_callout",
              "value_mm": 3.0, "quantity": 3}]
    missing = []
    built = _try_build_turned_adapter(
        views, _parsed(bound=bound), 1.0, "third_angle", missing)
    assert built is not None
    assert len(missing) == 1 and "M3x0.5" in missing[0]
    spec, feats = built
    _annotated, blocking = _reconcile_bound_callouts(bound, spec, feats)
    assert blocking == []  # no second generic blocker


def test_square_flange_bushing_with_bolt_pattern():
    # Square 60x60 flange (9 thick) + Ø44 hub to axial 52, Ø19 bore,
    # 4x Ø5.6 bolt holes on a square pattern; face top, elev side.
    bolts = [(30 + dx, 30 + dy, 5.6) for dx in (-22, 22) for dy in (-22, 22)]
    top = _view(60, 60, _rect(60, 60),
                circles=[(30, 30, 19), (30, 30, 76)] + bolts)
    edges = [
        (0, 0, 9, 0), (9, 8, 52, 8), (0, 60, 9, 60), (9, 52, 52, 52),
        (0, 0, 0, 60), (9, 0, 9, 8), (9, 52, 9, 60),
        (52, 8, 52, 52),
    ]
    side = _view(52, 60, edges)
    missing = []
    built = _try_build_turned_adapter(
        {"top": top, "side": side},
        _parsed(leaders=[{"kind": "diameter", "raw_text": "4X Ø5.6",
                          "value_mm": 5.6, "quantity": 4,
                          "view_type": "top"}]),
        1.0, "third_angle", missing)
    assert built is not None and missing == []
    spec, feats = built
    assert spec.feature_graph["spurious_circles_ignored_mm"] == [76.0]
    assert sum(1 for f in feats if f["feature_type"] == "through_hole") == 4
    assert any(op.id == "flange_profile" for op in spec.operations)
    # Solid builds with square flange + hub + bore void.
    from app.services.cad_engine import build_solid_part
    part, _log = build_solid_part(spec)
    bb = part.bounding_box()
    assert bb.size.X == pytest.approx(60.0, abs=0.6)
    assert bb.size.Z == pytest.approx(52.0, abs=0.6)


def test_thread_callout_inch_tpi_forms():
    pt = _parse_thread_callout({"text": '1.035" x 40TPI'})
    assert pt["major_mm"] == pytest.approx(26.289, abs=0.01)
    assert pt["tap_drill_mm"] == pytest.approx(25.654, abs=0.01)
    pt = _parse_thread_callout({"text": '1"-32'})
    assert pt["major_mm"] == pytest.approx(25.4)
    assert pt["pitch_mm"] == pytest.approx(0.7938, abs=0.001)


def test_plate_stepped_companion_not_dead_end():
    # Arch-ish face 60x40 with bore; companion elevation 19 thick
    # (47% of face minor) dimensioned 19 -> stepped solid + question.
    top = _view(60, 40, _rect(60, 40), circles=[(30, 20, 22)])
    side = _view(19, 40, _rect(19, 40) + [(0, 6, 19, 6)])
    missing = []
    built = _try_build_generic_plate_bracket(
        {"top": top, "side": side},
        _parsed(linear=[{"raw_text": "19.00", "value_mm": 19.0,
                         "axis": "H", "view_type": "side"}]),
        1.0, "third_angle", missing)
    assert built is not None
    assert built[0].height == 19.0
    assert any("step/protrusion geometry" in m for m in missing)


def test_plate_radial_thread_spacing_one_question():
    top = _view(29, 32.5, _rect(29, 32.5), circles=[(14.5, 17.5, 25.4)])
    front = _view(6.35, 32.5, _rect(6.35, 32.5))
    bound = [{"text": "3X M3 x 0.5", "kind": "thread_callout",
              "value_mm": 3.0, "quantity": 3}]
    missing = []
    built = _try_build_generic_plate_bracket(
        {"side": top, "front": front},
        _parsed(leaders=[{"kind": "chamfer", "raw_text": "2X 120°",
                          "value_mm": 2.0, "quantity": 1,
                          "view_type": "side", "angle_deg": 120.0}],
                bound=bound),
        1.0, "third_angle", missing)
    assert built is not None
    assert len(missing) == 1
    assert "3x thread M3x0.5 at 120° angular spacing" in missing[0]
    _ann, blocking = _reconcile_bound_callouts(bound, built[0], built[1])
    assert blocking == []


# ---- individual fair2 sheets (pipeline functions, not benchmark) ---

@pytest.mark.parametrize("fname", ["FAIR2_A03.pdf", "FAIR2_A05.pdf",
                                   "FAIR2_A06.pdf"])
def test_fair2_turned_adapters_build_clean(fname):
    path = FAIR2 / fname
    if not path.exists():
        pytest.skip("fair2 drawings not present")
    r = reconstruct_cad_vector_pdf(
        path, {"preview_width_px": 1584, "preview_height_px": 1224})
    assert r["spec"] is not None
    assert r["spec"].feature_graph["source"] == "vector_pdf_turned_adapter"
    assert r["missing_info"] == []
    assert all(b["consumed"] for b in r["bound_callouts"])


def test_fair2_flanged_bushing_builds_with_precise_questions():
    path = FAIR2 / "FAIR2_B05.pdf"
    if not path.exists():
        pytest.skip("fair2 drawings not present")
    r = reconstruct_cad_vector_pdf(
        path, {"preview_width_px": 1584, "preview_height_px": 1224})
    assert r["spec"] is not None
    joined = " ".join(r["missing_info"])
    assert "Ø20.375" in joined and "counterbore" in joined
    assert "recess" in joined


@pytest.mark.parametrize("fname,needle", [
    ("FAIR2_A01.pdf", "120° angular spacing"),
    # Angled face now modeled (45 deg callout + section diagonals);
    # remaining precise blocker is the unclassified '10.40'.
    ("FAIR2_A02.pdf", "unclassified annotation"),
    ("FAIR2_A04.pdf", "step/protrusion"),
    # Hex-socket depiction now identified; that is the precise
    # question (step/protrusion wording retired).
    ("FAIR2_B07.pdf", "hex-socket"),
])
def test_fair2_precise_clarifications(fname, needle):
    path = FAIR2 / fname
    if not path.exists():
        pytest.skip("fair2 drawings not present")
    r = reconstruct_cad_vector_pdf(
        path, {"preview_width_px": 1584, "preview_height_px": 1224})
    assert r["spec"] is not None
    assert any(needle in m for m in r["missing_info"])
