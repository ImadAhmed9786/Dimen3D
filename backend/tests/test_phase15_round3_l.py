"""Phase 15 round 3 worker L.

Generic mechanisms:
- systematic scale-outlier consolidation: one clarification, dims
  stay flagged (catalog not-to-scale);
- bent-strip / edge-on strip stock thickness evidence from long
  parallel line pairs separated by a labelled value;
- companion-elevation interior line classification vs section
  levels (profile/mirror/centreline explained; dimensioned notch
  and groove pairs detected-but-blocking);
- interior segment diagnosis (parallel face line offset = label);
- taper angle matching (explicit slopes + staircase fits, half /
  included conventions), reference-range consumption proof,
  thread band candidates;
- spec-table value consumption with pi*pitch-dia/grooves = pitch
  arithmetic proof; precise bound/angle/fragment blockers.
"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.blind_reconstructor import (
    _consume_spec_table_bound, _precise_bound_blockers)
from app.services.cad_verifier import (
    classify_companion_interior_lines, interior_segment_diagnosis,
    match_taper_angle, reference_range_evidence,
    thread_band_candidates)
from app.services.dim_line_parser import parse_vector_pdf_dimensions
from app.services.sheet_segmenter import segment_pdf_sheet

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"


def _fair3_parse(name):
    path = FAIR3 / name
    if not path.is_file():
        pytest.skip(f"{name} absent")
    return parse_vector_pdf_dimensions(
        segment_pdf_sheet(path), pdf_path=path)


# --- companion interior lines -------------------------------------------

def test_companion_lines_levels_centreline_notch_groove():
    lines = [
        # wall face centreline (face 2.09-3.92, mirrored in 18 minor)
        {"level": 15.0, "span": 40.0, "major_extent": 40.0},
        # profile level 3.92 mirrored: 18-0.07-3.92 = 14.01
        {"level": 14.01, "span": 40.0, "major_extent": 40.0},
        # notch edge: gap 5.5 = label, level 11.1 from far edge
        {"level": 6.9, "span": 34.5, "major_extent": 40.0,
         "intervals": [(0.0, 17.25), (22.75, 40.0)]},
        # groove pair about rib face centre 8.355+0.145 = 8.5
        {"level": 8.13, "span": 40.0, "major_extent": 40.0},
        {"level": 8.87, "span": 40.0, "major_extent": 40.0},
        {"level": 5.0, "span": 40.0, "major_extent": 40.0},
    ]
    res = classify_companion_interior_lines(
        lines, [0, 0.51, 1.49, 2.09, 3.92, 4.28, 17.86], 18.0,
        inset=0.07, label_values=[11.1, 5.5, 16, 40, 2],
        face_spans=[(2.09, 3.92), (4.42, 12.29)])
    kinds = [e["kind"] for e in res["explained"]]
    assert kinds == ["face_centreline", "profile_level"]
    detected = {d["kind"] for d in res["detected_unmodeled"]}
    assert detected == {"dimensioned_notch_edge", "groove_pair"}
    notch = next(d for d in res["detected_unmodeled"]
                 if d["kind"] == "dimensioned_notch_edge")
    assert notch["gap_label_mm"] == 5.5
    assert notch["edge_label_mm"] == 11.1
    assert [u["level"] for u in res["unexplained"]] == [5.0]


def test_interior_segment_parallel_face_line_diagnosis():
    poly = [(0, 0), (65, 0), (65, 27), (30, 27), (30, 20), (0, 20)]
    diag = interior_segment_diagnosis(
        (3.6, 2.03, 60.7, 2.03), poly, label_values=[2.032, 5.08])
    assert diag["kind"] == "parallel_face_line"
    assert diag["offset_mm"] == pytest.approx(2.03)
    assert diag["label_mm"] == 2.032
    assert diag["span_fraction"] > 0.8
    # Collinear boundary segment is not an interior face line.
    assert interior_segment_diagnosis(
        (0, 0, 65, 0), poly, label_values=[2.032]) is None


# --- taper / reference / thread ------------------------------------------

def test_taper_angle_included_and_staircase():
    slope = math.tan(math.radians(8.0))  # 16 deg included
    segs = [{"x0": 0, "x1": 20, "r_in": 10,
             "r_in0": 10.0, "r_in1": 10.0 + 20 * slope}]
    res = match_taper_angle(segs, 16.0)
    assert res["matched"]
    assert res["matched"][0]["convention"] == "included_angle"
    # Staircase cone: step radii on the same slope.
    steps = [{"x0": 5 * i, "x1": 5 * i + 5,
              "r_in": 10.0 + slope * (5 * i + 2.5)}
             for i in range(4)]
    res2 = match_taper_angle(steps, 16.0)
    assert any(m["kind"] == "r_in_staircase" for m in res2["matched"])
    # No match stays honest with nearest named.
    res3 = match_taper_angle(segs, 30.0)
    assert not res3["matched"] and res3["nearest"] is not None


def test_reference_range_requires_governing_and_modeled_span():
    ok = reference_range_evidence(43, 50, [47.0], [46.95, 20.0])
    assert ok["consumed"] and ok["governing_mm"] == 47.0
    no = reference_range_evidence(43, 50, [47.0], [48.07, 20.0])
    assert not no["consumed"]
    assert no["nearest_modeled_span_mm"] == 48.07
    assert not reference_range_evidence(43, 50, [20.0], [47.0])["consumed"]


def test_thread_band_candidates_tap_pilot():
    segs = [{"x0": 0, "x1": 15.1, "r_in": 3.0},
            {"x0": 15.1, "x1": 42.7, "r_in": 6.0},
            {"x0": 42.7, "x1": 50, "r_in": 0.0}]
    hits = thread_band_candidates(segs, 7.0, 6.0)
    assert len(hits) == 1
    assert hits[0]["bore_diameter_mm"] == 6.0
    assert hits[0]["axial_length_mm"] == pytest.approx(15.1)
    assert thread_band_candidates(segs, 24.0, 22.5) == []


# --- spec-table consumption / precise blockers ---------------------------

def test_spec_table_pitch_consumption_with_arithmetic_proof():
    path = FAIR3 / "FAIR3_C06.pdf"
    if not path.is_file():
        pytest.skip("fair3 absent")
    out = {
        "bound_callouts": [
            {"text": "8MM", "value_mm": 8.0, "consumed": False},
            {"text": "11.229", "value_mm": 11.229 * 25.4,
             "consumed": False},
            {"text": "11.175", "value_mm": 11.175 * 25.4,
             "consumed": False},
        ],
        "missing_info": [
            "Bound dimension '8MM' (explicit_unit_dimension, 8 mm) "
            "is not modeled within ±0.1 mm — confirm/model this "
            "feature before VERIFIED.",
            "Bound dimension '11.229' (limit_dimension, 285.217 mm) "
            "is not modeled within ±0.1 mm — confirm/model this "
            "feature before VERIFIED.",
        ],
        "meta": {},
    }
    _consume_spec_table_bound(
        out, path, 0, {"envelope_mm": [283.859, 283.845, 44.45]})
    assert all(b["consumed"] for b in out["bound_callouts"])
    assert out["missing_info"] == []
    labels = {v["label"] for v in out["meta"]["spec_table_values"]}
    assert labels == {"belt pitch", "pitch diameter",
                      "outside diameter"}


def test_spec_table_virtual_value_without_proof_not_consumed():
    path = FAIR3 / "FAIR3_C06.pdf"
    if not path.is_file():
        pytest.skip("fair3 absent")
    out = {"bound_callouts": [
               {"text": "11.229", "value_mm": 999.0,
                "consumed": False}],
           "missing_info": ["Bound dimension '11.229' x"],
           "meta": {}}
    _consume_spec_table_bound(out, path, 0, {"envelope_mm": []})
    assert not out["bound_callouts"][0]["consumed"]
    assert out["missing_info"]


def test_precise_angle_and_reference_blockers():
    out = {"bound_callouts": [{"text": "(43-50)", "consumed": False}],
           "missing_info": [
               "Angle callout '16°' (16°) does not match a modeled "
               "taper in the single front elevation — confirm "
               "angled feature geometry before VERIFIED.",
               "Bound dimension '(43-50)' (reference_dimension, "
               "reference dimension) is not modeled within "
               "±0.1 mm — confirm/model this feature before "
               "VERIFIED."],
           "meta": {}}
    segs = [{"x0": 0, "x1": 29.938, "r_in": 19.849,
             "r_out0": 22.389, "r_out1": 24.309},
            {"x0": 29.938, "x1": 48.072, "r_in": 12.157}]
    _precise_bound_blockers(out, {"revolve_segments": segs,
                                  "dim_values_mm": [47.0, 100.0]})
    assert any("nearest modeled taper" in m
               for m in out["missing_info"])
    assert any("Reference dimension '(43-50)' not consumed" in m
               and "47" in m for m in out["missing_info"])
    assert not out["bound_callouts"][0]["consumed"]


# --- fair3 probes: consolidation + thickness evidence --------------------

@pytest.mark.parametrize("name", ["FAIR3_B01.pdf", "FAIR3_D03.pdf"])
def test_fair3_catalog_outliers_one_question(name):
    res = _fair3_parse(name)
    outliers = [d for d in res["linear_dims"] if d["scale_outlier"]]
    assert len(outliers) >= 5
    systematic = [i for i in res["issues"]
                  if "Systematic label-span offset" in i]
    assert len(systematic) == 1
    assert "one question" in systematic[0]
    # No per-dimension outlier questions remain.
    assert not any(i.startswith("Label-span mismatch")
                   for i in res["issues"])
    for d in outliers:
        assert f"'{d['raw_text']}'" in systematic[0]


def test_fair3_07_bent_strip_thickness_evidence():
    res = _fair3_parse("FAIR3_C03.pdf")
    thk = [t for t in res["thickness_evidence"]
           if t["kind"] == "bent_strip_line_pairs"]
    assert len(thk) == 1
    assert thk[0]["value_mm"] == pytest.approx(3.175, abs=0.01)
    assert thk[0]["pair_count"] >= 2


def test_fair3_02_edge_on_strip_thickness_evidence():
    res = _fair3_parse("FAIR3_A07.pdf")
    thk = [t for t in res["thickness_evidence"]
           if t["kind"] == "bent_strip_line_pairs"]
    assert len(thk) == 1
    assert thk[0]["value_mm"] == pytest.approx(2.032, abs=0.01)


def test_fair3_09_detail_scale_evidence_factor_one():
    res = _fair3_parse("FAIR3_C05.pdf")
    ev = res.get("detail_scale_evidence") or []
    assert any(e["label"] == "A-A" and e["ratio"] == 2.0
               and e["sheet_ratio"] == 2.0
               and e["relative_factor"] == 1.0 for e in ev)
    # Fin pitch/thickness pairs are not stock thickness evidence.
    assert not any(t["kind"] == "bent_strip_line_pairs"
                   for t in res["thickness_evidence"])
