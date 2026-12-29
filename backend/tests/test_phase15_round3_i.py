"""Phase 15 round3 worker I: fair2 regression fix.

Generic mechanisms under test (no per-part/vendor hacks, gates
unchanged):
- an end-view tap-circle thread whose depiction band is modeled
  with a known extent (through the part, or confined by solid /
  a step the thread cannot enter, with inner elevation lines
  covering the extent) must not re-block as unknown-depth blind;
  a blind thread with no such depiction extent still blocks;
- a printed ± tolerance dropped during classification is
  re-attached to its bound dimension only on exact text+bbox
  evidence (never from the bracketed dual-unit partner), and
  reconciliation matches a modeled value inside the stated
  tolerance; untoleranced dims keep the ±0.1 mm gate;
- axial/interval endpoint coordinates (axial_start_mm=0 at the
  part face) are not dimensions and are not sanity suspects,
  while true dimensions at/below zero and implausibly huge
  coordinates still are.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas import ParametricModelSpec
from app.services.dimension_sanity import sanitize_suggested_params
from app.services.vector_pdf_reconstructor import (
    _reattach_bound_tolerances,
    _reconcile_bound_callouts,
    reconstruct_cad_vector_pdf,
)

REPO = Path(__file__).resolve().parents[2]
FAIR2 = REPO / "benchmark" / "real" / "fair2-heldout-drawings" / "drawings"
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"


def _run(base: Path, name: str):
    path = base / name
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    return reconstruct_cad_vector_pdf(path, prep={})


def _assert_clean(r):
    assert r is not None and r["spec"] is not None
    assert r["missing_info"] == []
    assert [b for b in r["bound_callouts"] if not b.get("consumed")] == []
    assert r["unclassified_callouts"] == []
    _, suspects, _ = sanitize_suggested_params(r["spec"].model_dump())
    assert suspects == []


# ---- fair2 regression subset + fair3 controls -------------------------

def test_fair2_03_flange_thread_depiction_extent_not_reblocked():
    # 1"-32 internal thread: depiction bore from the start end
    # confined by the step to the smaller through bore.
    r = _run(FAIR2, "FAIR2_A03.pdf")
    _assert_clean(r)
    assert not (r["spec"].feature_graph or {}).get(
        "thread_unmodeled_questions")


def test_fair2_05_collar_thread_thru_depiction_not_reblocked():
    # M12x0.5 in a collar: tap depiction bore through the part.
    r = _run(FAIR2, "FAIR2_A05.pdf")
    _assert_clean(r)
    assert not (r["spec"].feature_graph or {}).get(
        "thread_unmodeled_questions")


def test_fair2_16_torque_arm_toleranced_dim_modeled():
    # Bound dual-unit '100' is printed 100±0.2; modeled hole
    # spacing sits inside the stated tolerance.
    r = _run(FAIR2, "FAIR2_C03.pdf")
    _assert_clean(r)
    rec = [b for b in r["bound_callouts"] if b["text"] == "100"]
    assert rec and rec[0]["consumed"]
    assert rec[0].get("tolerance") == 0.2


def test_fair3_05_gusset_still_clean():
    _assert_clean(_run(FAIR3, "FAIR3_C01.pdf"))


def test_fair3_08_hex_insert_no_false_suspect():
    # Hex prism axial_start_mm=0 is a coordinate, not a suspect
    # dimension; blind threads keep their explicit depth modeling.
    r = _run(FAIR3, "FAIR3_C04.pdf")
    _assert_clean(r)
    hexes = (r["spec"].feature_graph or {}).get("hex_prisms") or []
    assert hexes and hexes[0]["axial_start_mm"] == 0.0
    thread_ops = [o for o in r["spec"].operations
                  if o.id.startswith("thread_hole")]
    assert len(thread_ops) == 2


def test_fair3_blind_thread_depth_still_blocks():
    # M7x1 with no determined depth: precise question, no guess.
    r = _run(FAIR3, "FAIR3_C05.pdf")
    assert any("Thread M7x1" in m for m in r["missing_info"])


# ---- tolerance re-attachment / reconciliation -------------------------

def test_reattach_tolerance_exact_evidence_only():
    bound = [
        {"text": "100", "bbox": [10.0, 10.0, 20.0, 18.0],
         "kind": "dual_unit_dimension", "value_mm": 100.0, "unit": "mm"},
        {"text": "50", "bbox": [30.0, 10.0, 40.0, 18.0],
         "kind": "dual_unit_dimension", "value_mm": 50.0, "unit": "mm"},
    ]
    remaining = [
        {"text": "100", "bbox": [10.0, 10.0, 20.0, 18.0],
         "tolerance": {"plus": 0.2, "minus": 0.2, "text": "100±0.2"}},
        # Bracketed inch partner: different text/bbox, must not attach.
        {"text": "(1.969±0.008)", "bbox": [30.0, 20.0, 40.0, 28.0],
         "tolerance": {"plus": 0.008, "minus": 0.008,
                       "text": "1.969±0.008"}},
    ]
    out = _reattach_bound_tolerances(bound, remaining)
    assert out[0]["tolerance"] == 0.2
    assert "tolerance" not in out[1]


def test_reattach_asymmetric_tolerance_becomes_limits():
    bound = [{"text": "100", "bbox": [0.0, 0.0, 5.0, 5.0],
              "kind": "dual_unit_dimension", "value_mm": 100.0,
              "unit": "mm"}]
    remaining = [{"text": "100", "bbox": [0.0, 0.0, 5.0, 5.0],
                  "tolerance": {"plus": 0.3, "minus": 0.1,
                                "text": "100+0.3/-0.1"}}]
    out = _reattach_bound_tolerances(bound, remaining)
    assert out[0]["limit_min"] == 99.9
    assert out[0]["limit_max"] == 100.3


def _reconcile_one(rec, length=100.109):
    spec = ParametricModelSpec(length=length, width=50.0, height=4.0)
    annotated, blocking = _reconcile_bound_callouts([rec], spec, [])
    return annotated[0], blocking


def test_toleranced_dim_matches_inside_stated_band_only():
    base = {"text": "100", "kind": "dual_unit_dimension",
            "value_mm": 100.0, "unit": "mm"}
    # 100.109 is outside the ±0.1 gate but inside printed 100±0.2.
    rec, blocking = _reconcile_one({**base, "tolerance": 0.2})
    assert rec["consumed"] and blocking == []
    rec, blocking = _reconcile_one(
        {**base, "tolerance": {"plus": 0.2, "minus": 0.2}})
    assert rec["consumed"] and blocking == []
    rec, blocking = _reconcile_one({**base, "text": "100±0.2"})
    assert rec["consumed"] and blocking == []
    # No tolerance printed: the ±0.1 mm gate is unchanged.
    rec, blocking = _reconcile_one(dict(base))
    assert not rec["consumed"] and blocking
    # Outside the stated band still blocks.
    rec, blocking = _reconcile_one({**base, "tolerance": 0.2},
                                   length=100.5)
    assert not rec["consumed"] and blocking


# ---- dimension sanity: endpoints are coordinates ----------------------

def test_axial_endpoints_are_not_suspect_dimensions():
    params = {
        "length": 82.55, "width": 17.6, "height": 17.6,
        "feature_graph": {"hex_prisms": [
            {"across_flats_mm": 9.525, "axial_start_mm": 0.0,
             "axial_end_mm": 66.675},
            {"across_flats_mm": 12.75, "axial_start_mm": -5.0,
             "axial_end_mm": 0.0},
        ]},
    }
    clean, suspects, missing = sanitize_suggested_params(params)
    assert suspects == [] and missing == []
    hexes = clean["feature_graph"]["hex_prisms"]
    assert hexes[0]["axial_start_mm"] == 0.0  # not placeholder-substituted
    assert hexes[1]["axial_start_mm"] == -5.0


def test_true_dimensions_and_huge_coordinates_still_suspect():
    params = {
        "length": 0.0, "width": 50.0, "height": 4.0,
        "feature_graph": {"hex_prisms": [
            {"across_flats_mm": 0.0, "axial_start_mm": 99999.0,
             "axial_end_mm": 10.0},
        ]},
    }
    _, suspects, _ = sanitize_suggested_params(params)
    keys = {s["key"] for s in suspects}
    assert "length" in keys
    assert any(k.endswith("across_flats_mm") for k in keys)
    assert any(k.endswith("axial_start_mm") for k in keys)
