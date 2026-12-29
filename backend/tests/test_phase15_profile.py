"""Phase 15 worker C: profile closure + view segmentation + builders.

Generic mechanisms under test (no per-part/vendor hacks):
- short arc-tessellation chords are kept so fillet/notch arcs close
  the outer profile, and endpoint snap clustering has a bounded
  cluster diameter (no chaining collapse of dense arc coordinates);
- a round face whose boundary is a circle extracts as a circular
  outer profile (outer circle is not assigned as a hole);
- constant cross-section extrusion from three ortho views, or a
  single cross-section plus explicit stock length text (blocking
  cut-length confirmation);
- turned part from a single axial elevation (incl. half-section)
  or a detail/section stepped profile (scale relationship blocks);
- long turned parts (axial > 4x diameter) and hex bore detection
  in the turned adapter; arc-window fillet counting at any chord
  density.
"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.profile_extractor import bridge_profile_gaps
from app.services.vector_pdf_reconstructor import (
    _arc_windows_matching,
    _extract_view_profile,
    _hexagon_flats_in_view,
    _try_build_extrusion_profile,
    _try_build_single_elevation_turned,
    reconstruct_cad_vector_pdf,
)

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"


def _view(w, h, edges, circles=(), view_type="front"):
    """View dict in pt coords (mm_per_pt=1); edges/circles y-up mm."""
    return {
        "bbox": [0.0, 0.0, float(w), float(h)], "w": float(w),
        "h": float(h), "cx": w / 2.0, "cy": h / 2.0,
        "view_type": view_type,
        "segs": [(x1, h - y1, x2, h - y2) for x1, y1, x2, y2 in edges],
        "circles": [{"cx": float(cx), "cy": h - float(cy),
                     "diameter": float(d), "radius": float(d) / 2.0}
                    for cx, cy, d in circles],
    }


def _rect(w, h, x0=0.0, y0=0.0):
    return [(x0, y0, x0 + w, y0), (x0 + w, y0, x0 + w, y0 + h),
            (x0 + w, y0 + h, x0, y0 + h), (x0, y0 + h, x0, y0)]


def _parsed(linear=(), leaders=(), remaining=(), bound=()):
    return {"linear_dims": list(linear), "leader_callouts": list(leaders),
            "remaining_callouts": [{"text": t} for t in remaining],
            "_bound_callouts": list(bound), "_thin_segs": [],
            "scale_residual_rel": 0.001}


# ---- profile closure -------------------------------------------------------

def test_short_arc_chords_close_notched_profile():
    # Plate outline with a semicircular notch whose arc is exported
    # as ~0.5 mm chords: dropping them leaves an unclosable gap.
    edges = [(0, 0, 60, 0), (60, 0, 60, 40), (60, 40, 34, 40)]
    cx, cy, r = 30.0, 40.0, 4.0
    pts = [(cx + r * math.cos(math.pi * i / 24.0),
            cy - r * math.sin(math.pi * i / 24.0)) for i in range(25)]
    edges += [(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
              for i in range(24)]
    edges += [(26, 40, 0, 40), (0, 40, 0, 0)]
    prof = _extract_view_profile(_view(60, 40, edges), 1.0)
    assert prof is not None
    assert prof["length"] == pytest.approx(60.0, abs=0.35)
    assert prof["width"] == pytest.approx(40.0, abs=0.35)
    # Notch depth is in the polygon (min y on the top edge region).
    assert min(y for x, y in prof["polygon"] if 26 < x < 34) \
        == pytest.approx(36.0, abs=0.6)


def test_circular_outer_profile_disc():
    edges = []
    for i in range(48):
        a0, a1 = 2 * math.pi * i / 48.0, 2 * math.pi * (i + 1) / 48.0
        edges.append((20 + 20 * math.cos(a0), 20 + 20 * math.sin(a0),
                      20 + 20 * math.cos(a1), 20 + 20 * math.sin(a1)))
    view = _view(40, 40, edges, circles=[(20, 20, 40), (20, 20, 10)],
                 view_type="top")
    prof = _extract_view_profile(view, 1.0)
    assert prof is not None and prof.get("circular")
    assert prof["diameter"] == pytest.approx(40.0, abs=0.1)


def test_square_flange_big_bore_not_circular_profile():
    view = _view(40, 40, _rect(40, 40), circles=[(20, 20, 30)],
                 view_type="top")
    prof = _extract_view_profile(view, 1.0)
    assert prof is not None and not prof.get("circular")
    assert prof["length"] == pytest.approx(40.0, abs=0.35)


def test_hexagon_flats_detection():
    edges = []
    r = 10.0 / math.sqrt(3.0)  # across flats 10 -> apothem 5
    pts = [(20 + r * math.cos(math.pi / 6 + i * math.pi / 3),
            20 + r * math.sin(math.pi / 6 + i * math.pi / 3))
           for i in range(6)]
    edges = [(pts[i][0], pts[i][1], pts[(i + 1) % 6][0],
              pts[(i + 1) % 6][1]) for i in range(6)]
    view = _view(40, 40, edges, view_type="top")
    assert _hexagon_flats_in_view(view, 1.0, (20.0, 20.0), 40.0) \
        == pytest.approx(10.0, abs=0.2)


def test_arc_windows_any_chord_density():
    # Two R2 semicircular scallops tessellated finely (0.35 mm chords).
    pts = [(0.0, 0.0)]
    for cx in (4.0, 12.0):
        for i in range(1, 19):
            a = math.pi - math.pi * i / 18.0
            pts.append((cx + 2.0 * math.cos(a), 2.0 * math.sin(a)))
        pts.append((cx + 4.0, 0.0))
    pts += [(20.0, 0.0), (20.0, 6.0), (0.0, 6.0)]
    assert _arc_windows_matching(pts, 2.0, 2) >= 2
    assert _arc_windows_matching(pts, 3.5, 1) == 0


# ---- extrusion builder -----------------------------------------------------

def _extrusion_views():
    # Cross-section 20x16 with a stepped notch, in side view;
    # companions 60 long with interior lines at profile levels.
    prof_edges = [(0, 0, 20, 0), (20, 0, 20, 16), (20, 16, 16, 16),
                  (16, 16, 16, 12), (16, 12, 12, 12), (12, 12, 12, 8),
                  (12, 8, 8, 8), (8, 8, 8, 16), (8, 16, 4, 16),
                  (4, 16, 4, 4), (4, 4, 0, 4), (0, 4, 0, 0)]
    side = _view(20, 16, prof_edges, view_type="side")
    # front: 60 x 16, interior lines at v levels 8
    front = _view(60, 16, _rect(60, 16) + [(0, 8, 60, 8), (0, 12, 60, 12)],
                  view_type="front")
    # top: 60 x 20, interior lines at u levels 8/12
    top = _view(60, 20, _rect(60, 20) + [(0, 8, 60, 8), (0, 12, 60, 12),
                                          (0, 16, 60, 16)],
                view_type="top")
    return {"side": side, "front": front, "top": top}


def test_extrusion_three_views():
    missing = []
    built = _try_build_extrusion_profile(
        _extrusion_views(), _parsed(), 1.0, "third_angle", missing)
    assert built is not None
    spec, _feats = built
    assert spec.feature_graph["source"] == "vector_pdf_extrusion_profile"
    assert spec.height == pytest.approx(60.0, abs=0.1)
    assert (spec.length, spec.width) == (20.0, 16.0)


def test_extrusion_single_view_stock_length_blocks():
    views = {"top": _extrusion_views()["side"]}
    views["top"] = {**views["top"], "view_type": "top"}
    missing = []
    built = _try_build_extrusion_profile(
        views, _parsed(remaining=["1 pce., length 2000 mm"]),
        1.0, "third_angle", missing)
    assert built is not None
    assert built[0].height == 2000.0
    assert any("cut part length" in m for m in missing)


def test_extrusion_single_view_no_length_no_build():
    views = {"top": {**_extrusion_views()["side"], "view_type": "top"}}
    assert _try_build_extrusion_profile(
        views, _parsed(), 1.0, "third_angle", []) is None


# ---- single-elevation turned builder ---------------------------------------

def _turned_view():
    # Axial horizontal, centreline y=25, steps r=25/18/12, bore r=6.
    edges = [
        (0, 0, 30, 0), (30, 7, 70, 7), (70, 13, 100, 13),
        (0, 50, 30, 50), (30, 43, 70, 43), (70, 37, 100, 37),
        (0, 0, 0, 50), (30, 0, 30, 7), (30, 43, 30, 50),
        (70, 7, 70, 13), (70, 37, 70, 43), (100, 13, 100, 37),
        (0, 19, 100, 19), (0, 31, 100, 31),  # bore walls r=6
        (0, 25, 100, 25),  # centreline
    ]
    return {"front": _view(100, 50, edges)}


def test_single_elevation_turned_steps_and_bore():
    missing = []
    built = _try_build_single_elevation_turned(
        _turned_view(), _parsed(), 1.0, "third_angle", missing)
    assert built is not None
    spec, _feats = built
    segs = spec.feature_graph["revolve_segments"]
    assert [s["r_out"] for s in segs] == [25.0, 18.0, 12.0]
    assert all(s["r_in"] == 6.0 for s in segs)
    assert spec.outer_diameter == 50.0


def test_single_elevation_no_centreline_no_build():
    views = _turned_view()
    views["front"]["segs"] = [
        s for s in views["front"]["segs"]
        if abs(s[1] - 25.0) > 0.4 or abs(s[3] - 25.0) > 0.4]
    assert _try_build_single_elevation_turned(
        views, _parsed(), 1.0, "third_angle", []) is None


# ---- fair3 subset (when present) -------------------------------------------

@pytest.mark.parametrize("fname,source,blocker_expected", [
    ("FAIR3_A03.pdf", "vector_pdf_extrusion_profile", True),
    ("FAIR3_B02.pdf", "vector_pdf_extrusion_profile", True),
    # Blockers genuinely removed (round3/4): gusset plate, hex
    # hub and detail-section heatsink now build clean.
    ("FAIR3_C01.pdf", "vector_pdf_generic_plate", False),
    ("FAIR3_C04.pdf", "vector_pdf_turned_adapter", False),
    ("FAIR3_C05.pdf", "vector_pdf_single_elevation_turned", False),
    ("FAIR3_D05.pdf", "vector_pdf_single_elevation_turned", True),
])
def test_fair3_profile_blockers_now_build(fname, source,
                                         blocker_expected):
    path = FAIR3 / fname
    if not path.exists():
        pytest.skip("fair3 drawings not present")
    r = reconstruct_cad_vector_pdf(
        path, {"preview_width_px": 1584, "preview_height_px": 1224})
    assert r is not None and r["spec"] is not None
    assert r["spec"].feature_graph["source"] == source
    # Never silently wrong: sheets whose blocker evidence remains
    # still carry a precise blocker; clean sheets carry none.
    assert bool(r["missing_info"]) == blocker_expected


def test_fair3_gusset_profile_closes():
    path = FAIR3 / "FAIR3_C01.pdf"
    if not path.exists():
        pytest.skip("fair3 drawings not present")
    r = reconstruct_cad_vector_pdf(
        path, {"preview_width_px": 1584, "preview_height_px": 1224})
    assert not any("could not be closed" in m
                   for m in r["missing_info"])
    assert r["spec"].height == pytest.approx(2.286, abs=0.05)


def test_bridge_profile_gaps_keeps_arc_chain():
    # Dense arc chords must not snap-collapse to their centroid.
    pts = [(30 + 10 * math.cos(math.pi * i / 20.0),
            10 * math.sin(math.pi * i / 20.0)) for i in range(21)]
    segs = [(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
            for i in range(20)]
    out, _counts = bridge_profile_gaps(segs, 60.0, 40.0)
    xs = [s[0] for s in out] + [s[2] for s in out]
    assert max(xs) - min(xs) > 18.0
