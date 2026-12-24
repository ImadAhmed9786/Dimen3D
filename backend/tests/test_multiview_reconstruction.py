"""Tests for general-purpose multi-view reconstruction, section-view extraction, geometric Chamfer
edge deviation, discrepancy-driven repair loop, and anti-silhouette guard.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.schemas import ParametricModelSpec
from app.services.cad_engine import build_solid_part, tessellate_solid
from app.services.multiview_engine import analyze_multiview
from app.services.section_geometry import extract_section_profile
from app.services.validation_engine import (
    compute_geometric_edge_deviation,
    reconstruct_and_revalidate_multiview,
)


def _draw_synthetic_section_housing_sheet(out_path: Path) -> None:
    """Create a synthetic, previously unseen 2-view drawing: Section A-A (hatched) + Front circular view."""
    img = np.full((760, 1200, 3), 255, dtype=np.uint8)

    # Left: Hatched SECTION A-A of a stepped flanged cylinder (outer flange, barrel, stepped bore)
    # Centerline at y=360, axial span x=140..460
    def draw_hatched_rect(x0, y0, x1, y1):
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 0), 3)
        for d in range(-300, 600, 12):
            pts = []
            for px in range(x0, x1 + 1):
                py = y0 + (px - x0) - d
                if y0 <= py <= y1:
                    pts.append((px, py))
            if len(pts) >= 2:
                cv2.line(img, pts[0], pts[-1], (40, 40, 40), 1)

    # Top wall half (symmetrical about y=360)
    draw_hatched_rect(140, 220, 210, 290)  # front flange top (r_out=140, r_in=70)
    draw_hatched_rect(210, 250, 460, 305)  # main barrel top (r_out=110, r_in=55)
    # Bottom wall half
    draw_hatched_rect(140, 430, 210, 500)
    draw_hatched_rect(210, 415, 460, 470)
    cv2.line(img, (110, 360), (490, 360), (120, 120, 120), 1)
    cv2.putText(img, "SECTION A-A", (230, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    # Right: Front circular view centered at (860, 360)
    cv2.circle(img, (860, 360), 140, (0, 0, 0), 3)
    cv2.circle(img, (860, 360), 110, (0, 0, 0), 2)
    cv2.circle(img, (860, 360), 55, (0, 0, 0), 3)
    for k in range(4):
        ang = np.deg2rad(45 + k * 90)
        hx = int(round(860 + 125 * np.cos(ang)))
        hy = int(round(360 + 125 * np.sin(ang)))
        cv2.circle(img, (hx, hy), 11, (0, 0, 0), 2)
    cv2.putText(img, "FRONT VIEW", (770, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    cv2.imwrite(str(out_path), img)


def test_section_profile_extraction_and_feature_graph_build(tmp_path: Path):
    sheet = tmp_path / "unseen_flange.png"
    _draw_synthetic_section_housing_sheet(sheet)

    dims = [
        {"value": 140.0, "kind": "diameter", "unit": "mm", "confidence": 0.95, "label": "Flange OD Ø140"},
        {"value": 110.0, "kind": "diameter", "unit": "mm", "confidence": 0.92, "label": "Barrel OD Ø110"},
        {"value": 55.0, "kind": "diameter", "unit": "mm", "confidence": 0.92, "label": "Bore Ø55"},
    ]
    sec = extract_section_profile(
        sheet,
        section_bounds={"x": 110, "y": 200, "w": 390, "h": 330},
        explicit_dims=dims,
    )
    assert sec is not None
    assert sec["use_hatch"] is True
    assert sec["has_internal_bore"] is True
    assert sec["scale_verified"] is True
    assert sec["outer_diameter_mm"] == 140.0
    assert len(sec["segments"]) >= 2

    # Build genuine revolved solid strictly from extracted feature_graph (no hardcoded drawing!)
    spec = ParametricModelSpec(
        part_type="multiview_feature_graph",
        part_name="Unseen Stepped Flange",
        length=140.0,
        width=sec["total_length_mm"],
        height=140.0,
        outer_diameter=140.0,
        inner_diameter=55.0,
        feature_graph={"revolve_segments": sec["segments"]},
    )
    part, log = build_solid_part(spec)
    assert part.is_valid()
    assert len(list(part.solids())) == 1
    assert any(f["type"] == "revolve" for f in log)
    assert abs(part.bounding_box().size.X - 140.0) < 0.5


def test_multiview_blocks_custom_profile_fallback_and_runs_repair_loop(tmp_path: Path):
    sheet = tmp_path / "unseen_multiview.png"
    _draw_synthetic_section_housing_sheet(sheet)

    fake_geom = {
        "source_type": "raster",
        "counts": {"lines": 220, "hidden_lines": 50, "section_lines": 18, "circles": 7},
        "circles": [
            {"cx": 860, "cy": 360, "radius": 140, "diameter": 280},
            {"cx": 860, "cy": 360, "radius": 55, "diameter": 110},
        ],
        "texts": [{"text": "SECTION A-A"}, {"text": "FRONT VIEW"}],
        "detected_views_hint": [
            {"view_type": "section", "detection_source": "layout_region", "bounds": {"x": 110, "y": 200, "w": 390, "h": 330}, "confidence": 0.8},
            {"view_type": "front", "detection_source": "layout_region", "bounds": {"x": 700, "y": 200, "w": 320, "h": 320}, "confidence": 0.8},
        ],
        "bbox": {"min_x": 700, "min_y": 200, "max_x": 1020, "max_y": 520, "width": 320, "height": 320},
    }
    dims = [
        {"value": 140.0, "kind": "diameter", "unit": "mm", "confidence": 0.95, "label": "OD Ø140"},
        {"value": 60.0, "kind": "diameter", "unit": "mm", "confidence": 0.92, "label": "Bore Ø60"},
    ]
    mv = analyze_multiview(fake_geom, dims, projection="first_angle", default_unit="mm", image_path=sheet)
    assert mv["suggested_parameters"]["part_type"] == "multiview_feature_graph"
    assert mv["suggested_parameters"]["part_type"] != "custom_profile"

    # Now intentionally disturb a revolve segment OD (126 instead of 140) and verify the offline repair loop snaps & revalidates it!
    bad_spec = dict(mv["suggested_parameters"])
    segs = bad_spec["feature_graph"]["revolve_segments"]
    segs[0]["r_out"] = 63.0  # 126 mm instead of explicit 140 mm!
    for s in segs[1:]:
        s["r_out"] = min(s["r_out"], 55.0)
    bad_spec["feature_graph"]["revolve_segments"] = segs

    part, cad_res, report, updated, hist = reconstruct_and_revalidate_multiview(
        spec_dict=bad_spec,
        filename="unseen_multiview.png",
        analysis={"confidence_score": 0.7, "view_count": 2, "missing_info": [], "warnings": [], "inconsistencies": []},
        dimensions=dims,
        original_image_path=sheet,
        view_bounds_map={"front": {"x": 700, "y": 200, "w": 320, "h": 320}, "section": {"x": 110, "y": 200, "w": 390, "h": 330}},
        out_verification_path=tmp_path / "unseen_proof.png",
        max_iterations=5,
    )
    assert len(hist) >= 2
    assert hist[0]["dim_failed"] >= 1
    assert any("Snapped revolve step" in a for a in hist[0]["actions"])
    assert report["checks"]["CHECK_E_DIMENSIONS"]["failed_count"] == 0
    # Must NEVER mark VERIFIED just because OpenCASCADE says solid is valid!
    assert report["accuracy_status"] in ("NEEDS_CORRECTION", "INSUFFICIENT_INFO")
    assert report["geometric_edge_metrics"]["front"]["available"] is True
    assert report["geometric_edge_metrics"]["front"]["mean_contour_deviation_mm"] is not None
    assert (tmp_path / "unseen_proof.png").is_file()


def test_geometric_chamfer_metric_separate_from_dims(tmp_path: Path):
    sheet = tmp_path / "geo.png"
    _draw_synthetic_section_housing_sheet(sheet)
    spec = ParametricModelSpec(part_type="cylinder_flange", outer_diameter=140, inner_diameter=55, height=40)
    part, _ = build_solid_part(spec)
    tess = tessellate_solid(part)
    cad_res = {"properties": tess["properties"], "mesh": tess["mesh"]}
    geo = compute_geometric_edge_deviation(sheet, {"x": 700, "y": 200, "w": 320, "h": 320}, cad_res, proj_axes=(0, 2))
    assert geo["available"] is True
    assert geo["mean_contour_deviation_mm"] >= 0.0
    assert 0.0 <= geo["drawing_edge_coverage_pct"] <= 100.0
