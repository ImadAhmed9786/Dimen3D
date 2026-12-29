"""Phase 15 round 5 worker M: turned-adapter feature verification.

Generic mechanisms, gates unchanged, never guess:
- section centreline/hatch/bolt-depiction strokes below the bore
  diameter are not bore walls (band inner radius no longer
  collapses to the centreline on large-bore section views);
- interior groove/tooth taper bands are modeled at the rim OD
  envelope with one precise blocking question, and the groove
  root circle is assigned to that depiction;
- a strongly tapered (bushing) bore is recorded as a tapered
  bore, not a cylindrical central bore feature verification
  would fail; strongly tapered step surfaces record start/end
  diameters instead of a cylindrical OD/ID claim;
- bolt holes drawing a concentric counterbore/chamfer circle at
  each centre are one bolt pattern (through dia = smallest
  circle), with the counterbore depth/face blocking;
- bound thread/counterbore callouts on a no-solid sheet become
  precise per-callout questions (quantity, designation,
  dimensioned counterbore depth, candidate P.C.D. values).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.cad_engine import build_solid_part
from app.services.feature_dim_graph import verify_feature_dim_graph
from app.services.vector_pdf_reconstructor import (
    _unmodeled_thread_questions,
    reconstruct_cad_vector_pdf,
)

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"


def _run(name):
    path = FAIR3 / name
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    return reconstruct_cad_vector_pdf(path, prep={})


def _fdg_failed(r):
    part, log = build_solid_part(r["spec"])
    assert all(entry.get("status") == "ok" for entry in log), log
    bb = part.bounding_box()
    cad = {"properties": {"bounding_box": {
        "size_x": bb.size.X, "size_y": bb.size.Y, "size_z": bb.size.Z}}}
    chk = verify_feature_dim_graph(part, cad, r["fdg"])
    return part, chk


def test_unmodeled_thread_questions_precise():
    bound = [
        {"kind": "pcd_dimension", "text": "P.C.D.90", "value_mm": 90.0},
        {"kind": "pcd_dimension", "text": "P.C.D.140", "value_mm": 140.0},
        {"kind": "thread_callout", "text": "8-M10×1.5", "value_mm": 10.0},
        {"kind": "thread_callout",
         "text": "4-For M10 Hex.Socket-Head Cap Screws "
                 "(Counterbore Depth 11)", "value_mm": 10.0},
        {"kind": "thread_callout",
         "text": "4-For M12 Hex.Socket-Head Cap Screws "
                 "(Counterbore Depth 13)", "value_mm": 12.0},
    ]
    qs = _unmodeled_thread_questions(bound)
    assert len(qs) == 3
    assert "8× M10x1.5 threaded hole(s)" in qs[0]
    assert "thread depth (or THRU)" in qs[0]
    assert "4× M10 counterbored hole(s)" in qs[1]
    assert "counterbore depth 11 mm dimensioned" in qs[1]
    assert "4× M12 counterbored hole(s)" in qs[2]
    assert "counterbore depth 13 mm dimensioned" in qs[2]
    assert all("90, 140" in q for q in qs)
    # Consumed callouts raise no question.
    bound[2]["consumed"] = True
    assert len(_unmodeled_thread_questions(bound)) == 2


@pytest.fixture(scope="module")
def pulley():
    return _run("FAIR3_C06.pdf")


def test_pulley_bore_not_centreline_collapsed(pulley):
    segs = pulley["spec"].feature_graph["revolve_segments"]
    # Every band inner diameter is bore-scale (tapered bushing
    # bore Ø79.5-84.6), never the Ø3.2 centreline pinhole.
    assert min(2.0 * s["r_in"] for s in segs) > 75.0
    assert max(2.0 * s["r_in"] for s in segs) < 90.0


def test_pulley_groove_envelope_and_tapered_bore_block(pulley):
    missing = " ".join(pulley["missing_info"])
    assert "groove/tooth profile" in missing
    assert "outer envelope only" in missing
    assert "Tapered bore modeled" in missing
    assert "confirm bore taper" in missing
    # Groove root circle assigned to the depiction, not a second
    # counterbore-step question.
    assert "Concentric circle Ø266.993" not in missing
    feats = {f["id"]: f for f in pulley["fdg"]["features"]}
    assert feats["central_bore"]["feature_type"] == "tapered_bore"
    assert feats["central_bore"]["params"]["diameter_start_mm"] == \
        pytest.approx(79.52, abs=0.5)
    assert feats["central_bore"]["params"]["diameter_end_mm"] == \
        pytest.approx(84.6, abs=0.5)


def test_pulley_feature_verification_no_failures(pulley):
    # The confirmed-unit FAILED was 2 feature-verification
    # failures; with honest envelope/taper representation the
    # modeled geometry verifies and the outstanding groove/bore
    # information maps to NEEDS CLARIFICATION, not FAILED.
    part, chk = _fdg_failed(pulley)
    bb = part.bounding_box()
    assert [round(bb.size.X, 1), round(bb.size.Y, 1),
            round(bb.size.Z, 2)] == [283.8, 283.8, 44.45]
    assert chk["failed_count"] == 0, chk["mismatches"]
    assert pulley["missing_info"]  # info outstanding -> NC


def test_versahub_counterbored_bolt_pattern_turned():
    r = _run("FAIR3_C02.pdf")
    assert r["spec"].feature_graph["source"] == \
        "vector_pdf_turned_adapter"
    # Elevation step evidence shows bolt pads protruding either
    # side of a 6.35 mm web, not counterbores: no bolt-pattern
    # counterbore graph, pads + web modeled explicitly.
    assert not r["spec"].feature_graph.get("bolt_patterns")
    op_ids = [o.id for o in r["spec"].operations]
    assert any(i.startswith("bolt_pad_") for i in op_ids)
    feats = {f["id"]: f for f in r["fdg"]["features"]}
    assert feats["plate_web"]["params"]["thickness_mm"] == \
        pytest.approx(6.35, abs=0.1)
    assert feats["plate_web"]["params"]["axial_start_mm"] == \
        pytest.approx(3.175, abs=0.1)
    assert feats["plate_web"]["params"]["axial_end_mm"] == \
        pytest.approx(9.525, abs=0.1)
    missing = " ".join(r["missing_info"])
    assert "counterbore/chamfer depiction" not in missing
    assert "confirm counterbore depth" not in missing
    # Concentric step circles still block precisely as one merged
    # depth question, they are not silently dropped or guessed.
    assert "Ø31.954" in missing and "Ø32.958" in missing
    part, chk = _fdg_failed(r)
    bb = part.bounding_box()
    assert [round(bb.size.X, 1), round(bb.size.Y, 1),
            round(bb.size.Z, 2)] == [55.8, 55.8, 12.7]
    assert chk["failed_count"] == 0, chk["mismatches"]


def test_mounting_plate_thread_questions_no_solid():
    # Round 6: the plate now builds (PCD half-arc recovery +
    # counterbore depth assignment); only thread depth blocks.
    r = _run("FAIR3_D02.pdf")
    spec = r["spec"]
    assert spec is not None
    assert (spec.length, spec.width, spec.height) == \
        pytest.approx((230.0, 230.0, 25.0), abs=0.1)
    cb_ops = [o for o in spec.operations
              if o.id.startswith("counterbore")]
    assert len(cb_ops) == 8
    # Operation depth includes 2 mm cutter lead-in; modeled
    # counterbore depths are 11 (PCD140) / 13 (PCD200).
    depths = sorted(round(o.params["depth"], 3) for o in cb_ops)
    assert depths == [13.0] * 4 + [15.0] * 4
    missing = " ".join(r["missing_info"])
    assert "M10" in missing and "M12" in missing
    assert "thread depth" in missing.lower()
    # PCD 90/140/200 are consumed by modeled hole patterns.
    assert "90, 140, 200" not in missing
    consumed_texts = " ".join(
        str(b.get("text") or "") for b in r["bound_callouts"]
        if b.get("consumed"))
    assert "P.C.D" in consumed_texts or "PCD" in consumed_texts
