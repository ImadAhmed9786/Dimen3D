"""Phase 14 round 2 worker F: classification r2 + scale calibration binding.

Generic only, gates unchanged: toleranced/thread/symbolic callouts bind
with values preserved; bare numbers and two-letter tokens stay
unclassified in the classifier (context binding in blind_reconstructor
needs arrow-span / stacked-label proof); dual-unit consensus calibrates
scale only with extent evidence and a unique winner; projection
re-pairing only when the first pairing fails the +-0.5% gate.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.callout_classifier import classify_remaining_callouts
from app.services.multiview_engine import (
    analyze_multiview, calibrate_dual_unit_scale)

REPO = Path(__file__).resolve().parents[2]
FAIR2 = REPO / "benchmark" / "real" / "fair2-heldout-drawings" / "drawings"


def _classify(texts, unit="mm", boxes=None):
    res = classify_remaining_callouts(
        [{"text": t, "bbox": b} for t, b in
         zip(texts, boxes or [None] * len(texts))], unit_context=unit)
    bound = {x["text"]: x for x in res.get("bound_callouts") or []}
    unclassified = [x["text"] for x in res["unclassified_callouts"]]
    return bound, unclassified


# --- classification r2 ---------------------------------------------------

def test_toleranced_dim_binds_geometric_value():
    bound, unclassified = _classify(["48±0.3"])
    assert unclassified == []
    assert bound["48±0.3"]["kind"] == "tolerance_dimension"
    assert bound["48±0.3"]["value_mm"] == 48.0
    assert bound["48±0.3"]["tolerance"] == 0.3


def test_toleranced_dim_not_demoted_by_dense_grid():
    # Stacked dual labels form an aligned grid mimicking a table; a
    # nominal+-tolerance statement must stay bound, while a plain
    # explicit-unit spec value in the same grid still demotes/blocks.
    entries, boxes = [], []
    rows = [["15~32", "9, 10", "6", "SS"], ["38~65", "12", "16, 19", "SU"],
            ["75~100", "9, 10", "12", "SS"], ["125", "16, 19", "6", "SU"],
            ["30~50", "12", "9, 10", "SS"]]
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            entries.append(text)
            boxes.append([400 + c * 60, 200 + r * 14,
                          426 + c * 60, 207 + r * 14])
    entries += ["48±0.3", "100 mm"]
    boxes += [[400, 270, 426, 277], [460, 270, 486, 277]]
    bound, unclassified = _classify(entries, boxes=boxes)
    assert bound["48±0.3"]["value_mm"] == 48.0
    assert "100 mm" in unclassified


def test_numbered_gauge_thread_binds():
    bound, unclassified = _classify(["4×No.4-40UNC", "No.6-32 UNC"])
    assert unclassified == []
    t = bound["4×No.4-40UNC"]
    assert t["kind"] == "thread_callout" and t["quantity"] == 4
    assert t["tpi"] == 40
    assert abs(t["major_mm"] - (0.060 + 0.013 * 4) * 25.4) < 1e-9


def test_qty_metric_thread_without_pitch_binds():
    bound, unclassified = _classify(["2×M2.5", "2×M3"])
    assert unclassified == []
    assert bound["2×M2.5"]["kind"] == "thread_callout"
    assert bound["2×M2.5"]["value_mm"] == 2.5
    assert bound["2×M2.5"]["quantity"] == 2
    assert bound["2×M3"]["value_mm"] == 3.0


def test_dual_unilateral_tolerance_binds():
    bound, unclassified = _classify(
        ["+ 0.018 + 0.0007", "+ 0.022 + 0.0009", "+ 0.5 + 0.5"])
    assert bound["+ 0.018 + 0.0007"]["kind"] == "tolerance_callout"
    assert bound["+ 0.018 + 0.0007"]["upper_mm"] == 0.018
    assert bound["+ 0.018 + 0.0007"]["lower_mm"] == 0.0
    assert bound["+ 0.022 + 0.0009"]["tolerance_mm"] == 0.022
    # Non-25.4 ratio pair stays blocking.
    assert unclassified == ["+ 0.5 + 0.5"]


def test_symbolic_diameter_and_header_bind():
    bound, unclassified = _classify(
        ["Shaft Hole Diameter [ϕd1, ϕd2]", "ϕd2"])
    assert unclassified == []
    assert bound["Shaft Hole Diameter [ϕd1, ϕd2]"]["symbols"] == ["d1", "d2"]
    assert bound["ϕd2"]["kind"] == "symbolic_dimension"
    assert bound["ϕd2"]["symbol"] == "d2"
    assert bound["ϕd2"]["value_mm"] is None  # variant-keyed, never guessed


def test_hexagonal_socket_descriptor_binds():
    bound, unclassified = _classify(["Hexagonal Socket 10"])
    assert unclassified == []
    assert bound["Hexagonal Socket 10"]["kind"] == "hex_callout"
    assert bound["Hexagonal Socket 10"]["value_mm"] == 10.0


def test_bare_number_and_two_letter_stay_blocking_in_classifier():
    # CA / 10.40 need sheet context (blind post-pass), not string rules.
    _, unclassified = _classify(["CA", "10.40"])
    assert sorted(unclassified) == ["10.40", "CA"]


# --- dual-unit scale calibration -----------------------------------------

def _dual(*vals):
    return [{"mm": v, "inch": round(v / 25.4, 2), "primary": "mm"}
            for v in vals]


def test_dual_scale_calibrates_from_envelope_consensus():
    # Views at 1.2 mm/pt: top 35.8x34, front 33.7x65.7, side 34x65.7.
    views = [
        {"view_type": "top", "w": 35.8, "h": 34.0, "segs": []},
        {"view_type": "front", "w": 33.7, "h": 65.7, "segs": []},
        {"view_type": "side", "w": 34.0, "h": 65.7, "segs": []},
    ]
    r = calibrate_dual_unit_scale(views, _dual(79, 43, 40.9, 30, 16.5))
    assert r["calibrated"] and abs(r["mm_per_unit"] - 1.202) < 0.005
    assert r["residual_rel"] <= 0.005
    env = {(e["view_type"], e["axis"]): e["value_mm"] for e in r["envelope"]}
    assert env[("front", "V")] == 79 and env[("top", "H")] == 43


def test_dual_scale_refuses_without_extent_evidence():
    views = [{"view_type": "top", "w": 28.0, "h": 28.0, "segs": [
        (0, 0, 20, 0), (0, 10, 20, 10), (0, 20, 20, 20)]}]
    r = calibrate_dual_unit_scale(views, _dual(10, 20, 30))
    assert not r["calibrated"]


def test_dual_scale_refuses_too_few_values():
    views = [{"view_type": "front", "w": 43.5, "h": 51.9, "segs": []}]
    r = calibrate_dual_unit_scale(views, _dual(51.2, 61))
    assert not r["calibrated"]


# --- multiview: leader envelope + re-pairing ------------------------------

def _geom(views, **extra):
    g = {"source_type": "pdf", "texts": [], "circles": [],
         "counts": {"lines": 100, "hidden_lines": 0, "section_lines": 0},
         "bbox": None, "view_regions": [], "detected_views_hint": views,
         "image_width_px": 1600, "image_height_px": 1200}
    g.update(extra)
    return g


def _view(vt, x, y, w, h):
    return {"view_type": vt, "detection_source": "layout_region",
            "bounds": {"x": x, "y": y, "w": w, "h": h}, "confidence": 0.8}


def _dim(value, kind="unknown", raw=None, **extra):
    d = {"kind": kind, "value": value, "unit": "mm",
         "raw_text": raw if raw is not None else f"{value:g}",
         "confidence": 0.95}
    d.update(extra)
    return d


def test_leader_dual_envelope_tags_roles():
    # Plate 68.5 x 119.2 x 4: leader/dual dims only, no spans.
    views = [_view("top", 100, 100, 47.7, 84.2),
             _view("side", 20, 100, 2.8, 84.2)]
    # _usable_views drops w<=20; use px-scale views instead.
    views = [_view("top", 200, 100, 477, 830),
             _view("side", 100, 100, 28, 830)]
    dims = [_dim(119.2, kind="dual_unit_dimension", raw="119.2 (4.69)",
                 source="vector_leader"),
            _dim(68.5, kind="dual_unit_dimension", raw="68.5/(2.70)",
                 source="vector_leader"),
            _dim(100, kind="dual_unit_dimension", raw="100±0.2",
                 source="vector_leader"),
            _dim(4, kind="dual_unit_dimension", raw="4/(0.16)",
                 source="vector_leader")]
    dual = [{"mm": v, "inch": round(v / 25.4, 3), "primary": "mm"}
            for v in (119.2, 68.5, 100, 50.4, 4)]
    mv = analyze_multiview(_geom(views, dual_unit_dims=dual), dims)
    env = mv["envelope_tagging"]
    assert env["dual_unit_calibration"]["calibrated"]
    assert env["scale"]["calibrated"]
    assert env["scale"]["basis"] == "dual_unit_dims_consensus"
    tags = env["tags"]
    assert tags["length"]["value_mm"] in (68.5, 119.2)
    assert {tags["length"]["value_mm"], tags["width"]["value_mm"]} == {
        68.5, 119.2}


def test_projection_repairing_when_largest_is_height():
    # Bracket: top 35.8x34, front/side ~34x65.7 (pt x10 px);
    # envelope 43 x 40.9 x 79 -- largest candidate is the height.
    views = [_view("top", 100, 40, 358, 340),
             _view("front", 100, 500, 337, 657),
             _view("side", 600, 500, 340, 657)]
    dims = [_dim(79, kind="dual_unit_dimension", raw="79/3.11\""),
            _dim(43, kind="dual_unit_dimension", raw="43/1.69\""),
            _dim(40.9, kind="dual_unit_dimension", raw="40.9/1.61\""),
            _dim(38), _dim(30), _dim(16.5)]
    mv = analyze_multiview(_geom(views), dims)
    env = mv["envelope_tagging"]
    tags = env["tags"]
    assert tags["length"]["value_mm"] == 43
    assert tags["width"]["value_mm"] == 40.9
    assert tags["height"]["value_mm"] == 79
    assert env["scale"]["calibrated"]
    assert env["scale"]["residual_rel"] <= 0.005


# --- individual fair2 sheets (context binding + scale) --------------------

def _blind(fname):
    from app.services.blind_reconstructor import analyze_drawing_blind
    path = FAIR2 / fname
    if not path.exists():
        pytest.skip("fair2 drawings not present")
    return analyze_drawing_blind(path, ".pdf", f"probe-{fname}")


@pytest.mark.parametrize("fname", ["FAIR2_C01.pdf", "FAIR2_C04.pdf",
                                   "FAIR2_A02.pdf", "FAIR2_A04.pdf"])
def test_fair2_unclassified_resolved_by_binding(fname):
    r = _blind(fname)
    ap = r.get("analysis_payload") or {}
    assert ap.get("unclassified_callouts") in (None, []), \
        ap.get("unclassified_callouts")


@pytest.mark.parametrize("fname", ["FAIR2_C05.pdf", "FAIR2_C07.pdf"])
def test_fair2_dual_scale_bound_not_generic_blocker(fname):
    r = _blind(fname)
    ap = r.get("analysis_payload") or {}
    assert ap.get("scale_calibrated") is True
    assert not any("scale could not be calibrated" in m.lower()
                   for m in r["missing_info"])
    assert any("dual-unit" in m.lower() for m in r["missing_info"])


def test_fair2_c03_leader_envelope_bound():
    # Torque-arm plate: leader/dual dims dimension the 68.5 x 119.2
    # envelope; scale calibrated, no generic scale blocker.
    r = _blind("FAIR2_C03.pdf")
    ap = r.get("analysis_payload") or {}
    assert ap.get("scale_calibrated") is True
    assert ap.get("unclassified_callouts") in (None, [])
    sp = r.get("suggested_params") or {}
    assert abs(sp["length"] - 68.5) < 1.0
    assert abs(sp["width"] - 119.2) < 1.0


def test_fair2_c06_repaired_pairing_no_sx_sy_blocker():
    r = _blind("FAIR2_C06.pdf")
    joined = " ".join(r["missing_info"]).lower()
    assert "21.6" not in joined
    env = ((r.get("analysis_payload") or {}).get("envelope_tagging") or {})
    if env:
        assert env["scale"]["calibrated"]
