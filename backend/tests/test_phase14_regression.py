"""Phase 14 regression worker O — builder routing vs 84aba00.

The permissive turned adapter preempted stronger-evidence builders:
FAIR_10 hex insert -> 15.85 cube (coupling fallback), FAIR_17 cage
plate -> Ø41 coupling revolve, REAL_01 flange plate -> turned
PARTIALLY, REAL_10 step block -> no builder (truncated top view).
Fixes: specific builders dispatch before the turned adapter; turned
rejects polygonal faces, non-concentric face holes, contradicting
longer axial elevations, and square-flange plates with no hub band;
hex-prism edge-line evidence accepts truncation-chord vertices;
stepped block recovers hole positions from ortho edge alignment.
Fair2 turned wins (03/05/06/11/17) must keep building as turned.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.vector_pdf_reconstructor import (
    _build_pdf_view_bounds_map,
    _polygonal_face_evidence,
    _try_build_stepped_block,
    _try_build_turned_adapter,
    reconstruct_cad_vector_pdf,
)

REPO = Path(__file__).resolve().parents[2]
FAIR1 = REPO / "benchmark" / "real" / "fair-heldout-drawings" / "drawings"
FAIR2 = REPO / "benchmark" / "real" / "fair2-heldout-drawings" / "drawings"
REAL = REPO / "benchmark" / "real" / "real-drawings" / "real-drawings" / "drawings"


def _view(w, h, edges, circles=(), bbox=None):
    """View dict in pt coords (mm_per_pt=1); edges/circles y-up mm."""
    x0, y0 = (bbox[0], bbox[1]) if bbox else (0.0, 0.0)
    return {
        "bbox": bbox or [0.0, 0.0, float(w), float(h)],
        "w": float(w), "h": float(h),
        "cx": x0 + w / 2.0, "cy": y0 + h / 2.0,
        "segs": [(x0 + x1, y0 + h - y1, x0 + x2, y0 + h - y2)
                 for x1, y1, x2, y2 in edges],
        "circles": [{"cx": x0 + float(cx), "cy": y0 + h - float(cy),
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


# --- synthetic turned-adapter guards -----------------------------------

def test_square_flange_plate_without_hub_is_not_turned():
    # Square 60x60 face, centre bore, 4 bolt holes, elevation only
    # the 9 mm flange thickness: a flange plate, not an adapter.
    bolts = [(30 + dx, 30 + dy, 5.6) for dx in (-22, 22) for dy in (-22, 22)]
    top = _view(60, 60, _rect(60, 60),
                circles=[(30, 30, 19), (30, 30, 40)] + bolts)
    side = _view(9, 60, _rect(9, 60))
    missing = []
    built = _try_build_turned_adapter(
        {"top": top, "side": side}, _parsed(), 1.0, "third_angle", missing)
    assert built is None


def test_octagon_face_is_polygonal_evidence():
    c = 40.6
    k = 2.2
    pts = [(k, 0), (c - k, 0), (c, k), (c, c - k),
           (c - k, c), (k, c), (0, c - k), (0, k)]
    edges = [(pts[i][0], pts[i][1], pts[(i + 1) % 8][0],
              pts[(i + 1) % 8][1]) for i in range(8)]
    face = _view(c, c, edges, circles=[(c / 2, c / 2, 26.0)])
    assert _polygonal_face_evidence(face, 1.0, c) is True
    # Plain square flange and rounded-corner (many-vertex) faces are not.
    square = _view(60, 60, _rect(60, 60), circles=[(30, 30, 19)])
    assert _polygonal_face_evidence(square, 1.0, 60.0) is False


def test_stepped_block_truncated_top_recovers_hole_x():
    # Front L-profile 80x40 (step at x=35, h=20); top plan segmented
    # truncated to 72.5 wide sharing the front right edge; holes at
    # plan x=12 must land at hx=-28, not centre-relative -31.75.
    front = _view(80, 40, [
        (0, 0, 80, 0), (80, 0, 80, 40), (80, 40, 35, 40),
        (35, 40, 35, 20), (35, 20, 0, 20), (0, 20, 0, 0)],
        bbox=[100.0, 100.0, 180.0, 140.0])
    top = _view(72.5, 50, _rect(72.5, 50),
                circles=[(4.5, 12, 9), (4.5, 38, 9)],
                bbox=[107.5, 200.0, 180.0, 250.0])
    side = _view(50, 40, _rect(50, 40), circles=[(25, 30, 8)],
                 bbox=[300.0, 100.0, 350.0, 140.0])
    missing = []
    built = _try_build_stepped_block(
        {"front": front, "top": top, "side": side},
        _parsed(), 1.0, "third_angle", missing)
    assert built is not None
    spec, feats = built
    holes = [f for f in feats if f["id"].startswith("top_hole")]
    assert [h["position_mm"][0] for h in holes] == [-28.0, -28.0]
    # A top view sharing no edge with the front still refuses.
    top_off = _view(72.5, 50, _rect(72.5, 50),
                    circles=[(4.5, 12, 9)],
                    bbox=[103.0, 200.0, 175.5, 250.0])
    assert _try_build_stepped_block(
        {"front": front, "top": top_off, "side": side},
        _parsed(), 1.0, "third_angle", []) is None


def test_view_bounds_expand_truncated_aligned_top():
    sheet = {"page_width_pt": 612.0, "views": [
        {"view_type": "front", "bbox": [100.0, 100.0, 180.0, 140.0],
         "w": 80.0, "h": 40.0},
        {"view_type": "top", "bbox": [107.5, 200.0, 180.0, 250.0],
         "w": 72.5, "h": 50.0},
        {"view_type": "side", "bbox": [300.0, 100.0, 350.0, 140.0],
         "w": 50.0, "h": 40.0},
    ]}
    vb = _build_pdf_view_bounds_map(
        sheet, {"preview_width_px": 1224}, zoom=2.0)
    assert vb["top"]["x"] == vb["front"]["x"]
    assert vb["top"]["w"] == vb["front"]["w"]


# --- integration on benchmark sheets (when present) --------------------

def _sheet(folder, name):
    hits = sorted(folder.glob(name))
    if not hits:
        pytest.skip(f"{name} not present")
    return reconstruct_cad_vector_pdf(hits[0], prep={})


def test_fair10_hex_insert_routes_to_revolved_hex_prism():
    r = _sheet(FAIR1, "FAIR_10*.pdf")
    spec = r["spec"]
    assert spec is not None
    assert spec.feature_graph["source"] == "vector_pdf_revolved"
    assert spec.length == pytest.approx(88.77, abs=0.5)
    assert spec.feature_graph["hex_prism"]["across_flats_mm"] == 12.7
    assert len([o for o in spec.operations
                if o.id.startswith("hex_flat")]) == 12
    assert "Hexagon profile" not in " ".join(r["missing_info"])


def test_fair17_cage_plate_routes_to_generic_plate():
    r = _sheet(FAIR1, "FAIR_17*.pdf")
    spec = r["spec"]
    assert spec is not None and spec.part_type == "custom_profile"
    assert (spec.length, spec.width, spec.height) == (40.6, 40.6, 8.9)
    # 24 vertices: octagon corners plus the symmetric edge-notch
    # steps are kept exact (extents above are the dimensioned
    # 40.6 x 40.6), not simplified away to the 8 corner points.
    assert len(spec.profile_polygon) == 24
    assert len(spec.operations) == 6


def test_real01_flange_plate_routes_to_plate_with_holes():
    r = _sheet(REAL, "partwork_flange-plate-drawing.pdf")
    spec = r["spec"]
    assert spec is not None and spec.part_type == "plate_with_holes"
    assert r["missing_info"] == [] and r["bound_callouts"] == []


def test_real10_step_block_builds():
    r = _sheet(REAL, "planex2d_step-block.pdf")
    spec = r["spec"]
    assert spec is not None and spec.part_type == "custom_profile"
    assert spec.length == pytest.approx(80.0, abs=0.1)
    assert {o.id for o in spec.operations} >= {
        "top_hole_1", "top_hole_2", "side_hole_1"}


@pytest.mark.parametrize("fname", [
    "FAIR2_A03.pdf",   # 03 turned flange
    "FAIR2_A05.pdf",   # 05 turned collar
    "FAIR2_A06.pdf",   # 06 turned ring
    "FAIR2_B05.pdf",   # 11 square-flange bushing (hub band present)
    "FAIR2_C04.pdf",   # 17 coupling fallback
])
def test_fair2_turned_wins_still_build_turned(fname):
    r = _sheet(FAIR2, fname)
    assert r["spec"] is not None
    assert r["spec"].feature_graph["source"] == "vector_pdf_turned_adapter"
