"""Tests for Universal DrawingIR, strict revolve evidence gates, periodic parallel hatching,
compound multi-dimension OCR extraction, and engineering error taxonomy.
"""
from __future__ import annotations

import cv2
import numpy as np

from app.services.drawing_ir import (
    classify_error_taxonomy,
    decide_reconstruction_strategy,
    evaluate_revolve_evidence,
)
from app.services.ocr_engine import extract_dimensions_from_texts
from app.services.section_geometry import _has_periodic_parallel_hatch, extract_section_profile


def test_periodic_parallel_hatch_rejects_single_diagonal_edge(tmp_path):
    # Single 45° diagonal rib/isometric edge -> NOT section hatching!
    img_edge = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(img_edge, (40, 120), (260, 260), 255, 3)
    cv2.line(img_edge, (40, 120), (180, 40), 255, 3)
    cv2.line(img_edge, (180, 40), (260, 120), 255, 3)
    is_per, runs, _ = _has_periodic_parallel_hatch(img_edge)
    assert is_per is False

    # True ANSI 45° parallel section hatching -> DETECTED!
    img_hatch = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(img_hatch, (40, 40), (260, 260), 255, 3)
    for d in range(-260, 300, 14):
        pts = [(x, 40 + (x - 40) - d) for x in range(40, 261) if 40 <= 40 + (x - 40) - d <= 260]
        if len(pts) >= 2:
            cv2.line(img_hatch, pts[0], pts[-1], 255, 2)
    is_per_h, runs_h, _ = _has_periodic_parallel_hatch(img_hatch)
    assert is_per_h is True
    assert runs_h >= 4


def test_asymmetric_bracket_rejected_from_revolve(tmp_path):
    # Draw asymmetric L-bracket with diagonal rib and a circular hole (NO hatch, NO circular companion!)
    img = np.full((400, 500, 3), 255, dtype=np.uint8)
    pts = np.array([[80, 320], [380, 320], [380, 220], [200, 220], [200, 90], [80, 90]], dtype=np.int32)
    cv2.polylines(img, [pts], isClosed=True, color=(0, 0, 0), thickness=3)
    cv2.circle(img, (140, 150), 22, (0, 0, 0), 2)
    p = tmp_path / "asym_bracket.png"
    cv2.imwrite(str(p), img)

    sec = extract_section_profile(
        p,
        section_bounds={"x": 40, "y": 40, "w": 400, "h": 320},
        explicit_dims=[{"value": 100.0, "kind": "length", "unit": "mm", "confidence": 0.9}],
        has_circular_companion=False,
    )
    assert sec is None

    ev = evaluate_revolve_evidence(
        has_circular_view=False,
        has_companion_view=True,
        has_true_periodic_hatch=False,
        symmetry_score=0.45,
    )
    assert ev["is_revolve_justified"] is False
    strat = decide_reconstruction_strategy(
        evidence=ev,
        has_non_rect_profile=True,
        has_depth_constraint=True,
        has_prismatic_envelope=True,
        missing_info=[],
    )
    assert strat["strategy"] == "extruded_profile"


def test_compound_annotation_extracts_all_dimensions():
    texts = [
        {"text": "FRONT VIEW  Ø132 OD  Ø52 BORE", "confidence": 0.95},
        {"text": "SIDE VIEW  Ø58 OD  120 mm LENGTH", "confidence": 0.95},
        {"text": "2xR8  C1.5  45°", "confidence": 0.92},
    ]
    dims = extract_dimensions_from_texts(texts, default_unit="mm", source="explicit_vector")
    diam_vals = sorted(d["value"] for d in dims if d["kind"] == "diameter")
    assert 52.0 in diam_vals and 132.0 in diam_vals and 58.0 in diam_vals
    assert any(d["kind"] == "length" and d["value"] == 120.0 for d in dims)
    assert any(d["kind"] == "fillet_radius" and d["value"] == 8.0 for d in dims)
    assert any(d["kind"] == "chamfer" and d["value"] == 1.5 for d in dims)
    assert any(d["kind"] == "angle" and d["value"] == 45.0 for d in dims)


def test_error_taxonomy_catches_wrong_feature_type_and_missing_cavity():
    ir = {
        "evidence_gates": {"is_revolve_justified": False},
        "features": [{"feature_type": "central_bore"}],
    }
    checks = {
        "CHECK_F_SOLID_INTEGRITY": {"solid_count": 2, "is_valid_solid": True, "brep_check_valid": True},
        "CHECK_D_SECTION_CUT": {"status": "PASS", "has_internal_cavity": False},
        "CHECK_B_SIDE_PROJECTION": {"available": True, "silhouette_iou": 0.72, "best_rotation_deg": 90},
        "CHECK_C_TOP_PROJECTION": {"available": True, "silhouette_iou": 0.42, "best_rotation_deg": 0},
    }
    fv = {"mismatches": [{"code": "HOLE_POSITION_ERROR", "severity": "major", "message": "Hole displaced"}]}
    cats = {e["category"] for e in classify_error_taxonomy(checks, fv, ir, rec_part_type="revolved_housing")}
    assert "EXTRA_GEOMETRY" in cats
    assert "WRONG_FEATURE_TYPE" in cats
    assert "WRONG_INTERNAL_PROFILE" in cats
    assert "WRONG_ORIENTATION" in cats
    assert "PROJECTION_MISMATCH" in cats
    assert "WRONG_POSITION" in cats
