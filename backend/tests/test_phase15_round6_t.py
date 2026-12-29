"""Phase 15 round 6 worker T: integration wiring.

Generic mechanisms, gates unchanged, never guess:
- ball-post datum (plate-top to ball-top, not overall);
- mounting-plate PCD half-arc recovery + counterbore depths;
- end-view collar disc/flats/bore;
- confirmed raster-variant envelope plate;
- turned-adapter bolt pads + plate web;
- flanged-bushing recess floor;
- isometric angle-bracket L envelope;
- spurious-circle rejection + symbolic variant question;
- split-collar ring from OD/ID/axial leaders + pin/screw specs;
- sheet-segmentation cache for dense tessellated sheets.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.cad_engine import build_solid_part
from app.services.vector_pdf_reconstructor import (
    _segment_pdf_sheet_cached,
    _try_build_split_collar_ring,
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


# --- FAIR3_02 ball-post datum -----------------------------------------

def test_ball_post_datum_plate_top_to_ball_top():
    r = _run("FAIR3_A07.pdf")
    spec = r["spec"]
    assert spec is not None
    assert spec.feature_graph["total_height_mm"] == \
        pytest.approx(18.415, abs=0.1)
    feats = {f["id"]: f for f in r["fdg"]["features"]}
    post = next(f for f in feats.values()
                if "post_height_mm" in (f.get("params") or {}))
    assert post["params"]["post_height_mm"] == \
        pytest.approx(16.383, abs=0.1)
    assert r["missing_info"] == []


# --- FAIR3_12 mounting plate ------------------------------------------

def test_mounting_plate_pcd_counterbores():
    r = _run("FAIR3_D02.pdf")
    spec = r["spec"]
    assert (spec.length, spec.width, spec.height) == \
        pytest.approx((230.0, 230.0, 25.0), abs=0.1)
    cb = [o for o in spec.operations if o.id.startswith("counterbore")]
    assert len(cb) == 8
    # Operation depth includes the 2 mm cutter lead-in above the
    # face; modeled counterbore depths are 11 (PCD140) / 13 (PCD200).
    assert sorted(round(o.params["depth"], 3) for o in cb) == \
        [13.0] * 4 + [15.0] * 4
    missing = " ".join(r["missing_info"])
    assert "M10" in missing and "M12" in missing
    assert "thread depth" in missing.lower()
    assert "P.C.D" not in missing


# --- FAIR3_06 turned adapter bolt pads --------------------------------

def test_turned_adapter_bolt_pads_and_web():
    r = _run("FAIR3_C02.pdf")
    assert not r["spec"].feature_graph.get("bolt_patterns")
    assert any(o.id.startswith("bolt_pad_")
               for o in r["spec"].operations)
    feats = {f["id"]: f for f in r["fdg"]["features"]}
    assert feats["plate_web"]["params"]["thickness_mm"] == \
        pytest.approx(6.35, abs=0.1)
    missing = " ".join(r["missing_info"])
    assert "Ø31.954" in missing and "Ø32.958" in missing


# --- FAIR3_14 recess floor --------------------------------------------

def test_flanged_bushing_recess_floor():
    r = _run("FAIR3_D04.pdf")
    spec = r["spec"]
    assert spec is not None
    segs = spec.feature_graph["revolve_segments"]
    # Solid floor band below the counterbore recess: r_in == 0.
    assert any(s["r_in"] == 0.0 and s["r_out"] > 9.0 for s in segs)
    part, size = _bbox(spec)
    assert size == pytest.approx((20.0, 20.0, 14.0), abs=0.2)


# --- FAIR3_03 isometric angle bracket ---------------------------------

def test_isometric_angle_bracket_envelope():
    r = _run("FAIR3_B01.pdf")
    spec = r["spec"]
    assert (spec.length, spec.width, spec.height) == \
        pytest.approx((160.0, 160.0, 80.0), abs=0.1)
    holes = [o for o in spec.operations if o.id.startswith("hole_")]
    assert len(holes) == 8
    missing = " ".join(r["missing_info"]).lower()
    assert "thickness" in missing
    assert "gusset" in missing or "second" in missing


# --- FAIR3_13 spurious circles / symbolic variant ---------------------

def test_spurious_circle_rejected_symbolic_variant():
    r = _run("FAIR3_D03.pdf")
    missing = " ".join(r["missing_info"])
    assert "62.937" not in missing
    assert "φA" in missing or "symbolic" in missing.lower()
    assert "variant" in missing.lower()


# --- FAIR3_18 confirmed variant envelope ------------------------------

def test_raster_variant_envelope_confirmed_only():
    auto = _run("FAIR3_D08.pdf")
    assert auto["spec"] is None  # no guessed variant
    variants = [v["id"] for v in auto["parametric"]["variants"]]
    assert variants == ["RCP4002", "RCP6002", "RCP8002"]
    from app.services.parametric_table import bind_variant
    bound = bind_variant(auto["parametric"], "RCP4002")
    conf = _run("FAIR3_D08.pdf", selected_variant="RCP4002",
                symbol_values=bound["values"])
    spec = conf["spec"]
    assert spec is not None
    assert (spec.length, spec.width, spec.height) == \
        pytest.approx((105.74, 101.6, 18.288), abs=0.1)
    assert spec.feature_graph["source"] == "raster_variant_envelope"
    missing = " ".join(conf["missing_info"]).lower()
    assert "hole pattern" in missing
    assert "undimensioned" in missing


# --- FAIR3_16 collar (synthetic envelope evidence) --------------------

def test_end_view_collar_disc_flats_bore():
    from app.schemas import ParametricModelSpec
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
    params = _infer_parameters(
        {"circles": [], "texts": []}, [], "mm", "third_angle",
        envelope=envelope)
    assert params["feature_graph"]["source"] == "end_view_collar_flats"
    assert params["outer_diameter"] == 54.0
    assert params["inner_diameter"] == 30.0
    assert params["hole_pattern_count"] == 0
    spec = ParametricModelSpec(
        **{k: v for k, v in params.items() if not k.startswith("_")})
    _part, size = _bbox(spec)
    assert size == pytest.approx((54.0, 15.0, 50.0), abs=0.1)


# --- FAIR3_11 split collar (synthetic leaders/specs) ------------------

def test_split_collar_ring_pin_screw_specs():
    views = {
        "front": {"view_type": "front", "w": 161.28, "h": 161.22,
                  "bbox": [0, 0, 161.28, 161.22], "segs": [],
                  "circles": []},
        "side": {"view_type": "side", "w": 54.0, "h": 161.28,
                 "bbox": [200, 0, 254, 161.28], "segs": [],
                 "circles": []},
    }
    parsed = {
        "leader_callouts": [
            {"kind": "diameter", "value_mm": 113.792,
             "descriptor": "OUTSIDE DIAMETER"},
            {"kind": "diameter", "value_mm": 63.5,
             "descriptor": "ID"},
        ],
        "linear_dims": [
            {"view_type": "side", "axis": "H", "value_mm": 38.1}],
        "pin_specs": [{
            "text": "6 MM DIA. X 5/16 LG.", "diameter_mm": 6.0,
            "length_mm": 7.9375, "depth_determined": True}],
        "screw_thread_specs": [{
            "text": "3/8-24UNF-2B", "designation": "3/8-24UNF-2B",
            "major_mm": 9.525, "pitch_mm": 1.0583, "internal": True,
            "depth_mm": None}],
    }
    missing = []
    built = _try_build_split_collar_ring(
        views, parsed, 38.1 / 54.0, "third_angle", missing)
    assert built is not None
    spec, feats = built
    assert spec.outer_diameter == pytest.approx(113.792, abs=0.1)
    assert spec.inner_diameter == pytest.approx(63.5, abs=0.1)
    assert spec.width == pytest.approx(38.1, abs=0.1)
    _part, size = _bbox(spec)
    assert size == pytest.approx((113.792, 38.1, 113.792), abs=0.1)
    joined = " ".join(missing)
    assert "7.9375" in joined and "pin" in joined.lower()
    assert "3/8-24UNF-2B" in joined
    assert "thread depth" in joined.lower()


def test_segmentation_cache_hits(tmp_path, monkeypatch):
    import app.services.vector_pdf_reconstructor as vpr
    calls = []

    def fake_segment(path, page_index=0):
        calls.append((str(path), page_index))
        return {"views": [], "n": len(calls)}

    monkeypatch.setattr(vpr, "_segment_pdf_sheet_uncached", fake_segment)
    vpr._SEGMENT_CACHE.clear()
    pdf = tmp_path / "sheet.pdf"
    pdf.write_bytes(b"%PDF-fake")
    first = _segment_pdf_sheet_cached(pdf)
    first["views"].append("mutated")
    second = _segment_pdf_sheet_cached(pdf)
    assert len(calls) == 1
    assert second == {"views": [], "n": 1}  # deep copy, unmutated


def test_step_evidence_storage_sanitized():
    from app.services.vector_pdf_reconstructor import (
        _sanitize_step_evidence)
    ev = {"axial_levels_mm": [{"level_mm": 0.0}, {"level_mm": 3.175}],
          "label_level_pairs": [{"level_lo_mm": 0.0,
                                 "level_hi_mm": 9.525,
                                 "protrusion_lo_mm": 0.032,
                                 "label_mm": 6.35}],
          "bolt_pad": {"axial_intervals_mm": [[0.0, 3.175]],
                       "protrusion_mm": 3.175}}
    out = _sanitize_step_evidence(ev)
    text = str(out)
    assert "0.0" not in text and "0.032" not in text
    assert out["label_level_pairs"][0]["label_mm"] == 6.35
    assert out["bolt_pad"]["protrusion_mm"] == 3.175
