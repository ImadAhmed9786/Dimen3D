"""Phase 15 round 4 vector integration.

Generic mechanisms, gates unchanged, never guess:
- extrusion companion lines classified (profile/centreline
  explained, dimensioned notch modeled as open slot, groove pairs
  detected-but-blocking with precise evidence);
- plate stock thickness from thickness_evidence (2.032 / 3.175),
  interior segment diagnosis naming the edge-on strip face;
- ball-post plate and bent face-profile builders;
- detail section scale factor 1 + M7 thread band chain +
  labelled counterbore depth;
- cone bore taper modeled from diagonal wall, angle reconciled
  via match_taper_angle;
- flanged/slotted bushing and lone-rectangle turned tube;
- collar OD/ID leaders matched via recover_profile_circles
  wiring in _assign_profile_circles.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.cad_engine import build_solid_part
from app.services.vector_pdf_reconstructor import (
    _generic_plate_thickness,
    reconstruct_cad_vector_pdf,
)

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"


def _run(name):
    path = FAIR3 / name
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    return reconstruct_cad_vector_pdf(path, prep={})


def _bbox(spec):
    part, log = build_solid_part(spec)
    bb = part.bounding_box()
    assert all(entry.get("status") == "ok" for entry in log), log
    return [round(bb.size.X, 2), round(bb.size.Y, 2),
            round(bb.size.Z, 2)]


def test_stock_thickness_evidence_beats_stepped_companion():
    parsed = {
        "leader_callouts": [], "linear_dims": [],
        "remaining_callouts": [], "_bound_callouts": [],
        "thickness_evidence": [{
            "kind": "bent_strip_line_pairs", "value_mm": 3.175,
            "raw_text": "3.175", "pair_count": 4}],
    }
    profile = {"length": 63.5, "width": 64.95}
    t, evidence = _generic_plate_thickness(
        "top", profile, {}, parsed, 0.35, [63.5, 64.95])
    assert t == pytest.approx(3.175)
    assert "stock thickness evidence" in evidence


def test_fair3_01_extrusion_slot_modeled_groove_blocks():
    r = _run("FAIR3_A03.pdf")
    assert r["spec"].feature_graph["source"] == \
        "vector_pdf_extrusion_profile"
    ops = {op.id: op for op in r["spec"].operations}
    assert "base_slot_1" in ops
    assert ops["base_slot_1"].entities[0].width == pytest.approx(5.5)
    missing = " ".join(r["missing_info"])
    assert "Groove/hidden feature" in missing
    assert "companion-elevation interior lines do not match" \
        not in missing
    assert _bbox(r["spec"]) == [40.0, 18.0, 16.0]


def test_fair3_02_ball_post_plate():
    r = _run("FAIR3_A07.pdf")
    assert r["spec"].feature_graph["source"] == \
        "vector_pdf_ball_post_plate"
    assert r["spec"].height == pytest.approx(2.032)
    assert r["missing_info"] == []
    assert _bbox(r["spec"]) == [57.15, 36.84, 16.38]


def test_fair3_07_bent_face_profile_stock():
    r = _run("FAIR3_C03.pdf")
    assert r["spec"].feature_graph["source"] == \
        "vector_pdf_bent_face_profile"
    assert r["spec"].feature_graph["thickness_mm"] == \
        pytest.approx(3.175)
    assert r["missing_info"] == []
    size = _bbox(r["spec"])
    assert size[0] == pytest.approx(63.5, abs=0.1)
    assert size[1] == pytest.approx(25.4, abs=0.1)
    assert size[2] == pytest.approx(64.95, abs=0.1)


def test_fair3_09_detail_scale_thread_counterbore():
    r = _run("FAIR3_C05.pdf")
    assert r["spec"].feature_graph["source"] == \
        "vector_pdf_single_elevation_turned"
    assert r["missing_info"] == []
    assert [b for b in r["bound_callouts"] if not b.get("consumed")] == []


def test_fair3_15_cone_bore_taper_angle_consumed():
    r = _run("FAIR3_D05.pdf")
    missing = " ".join(r["missing_info"])
    assert "Angle callout" not in missing
    segs = r["spec"].feature_graph["revolve_segments"]
    assert any("r_in0" in s and "r_in1" in s for s in segs)


def test_fair3_14_flanged_slotted_bushing():
    r = _run("FAIR3_D04.pdf")
    assert r["spec"].feature_graph["source"] == \
        "vector_pdf_flanged_slotted_bushing"
    assert r["spec"].outer_diameter == pytest.approx(20.0)
    assert r["spec"].height == pytest.approx(14.0)
    assert _bbox(r["spec"]) == [20.0, 20.0, 14.0]
    # Only units + tolerance callouts remain; no builder refusal.
    assert not any("No feature builder" in m
                   for m in r["missing_info"])


def test_fair3_17_lone_rect_turned():
    r = _run("FAIR3_D07.pdf")
    assert r["spec"].feature_graph["source"] == \
        "vector_pdf_lone_rect_turned"
    assert r["spec"].outer_diameter == pytest.approx(12.0)
    assert r["spec"].inner_diameter == pytest.approx(8.5)
    assert r["spec"].height == pytest.approx(15.0)
    assert _bbox(r["spec"]) == [12.0, 12.0, 15.0]


def test_fair3_11_collar_id_od_leaders_matched():
    r = _run("FAIR3_D01.pdf")
    missing = " ".join(r["missing_info"])
    assert "Diameter leader" not in missing
    assert "interior edge segment" not in missing
    holes = [op for op in r["spec"].operations
             if op.op_type == "extrude_cut"]
    assert any(abs(op.entities[0].r - 31.75) <= 0.1 for op in holes)
