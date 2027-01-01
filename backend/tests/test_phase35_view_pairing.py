"""Phase 35: catalog view segmentation / scale / CHECK pairing.

Catalog sheets repeat one plan depiction per variant with an
elevation strip beside each plan; segmentation labelled duplicates
side/top/detail, the plate-rectangle picker chose a table column
as the plan (92% scale residual, CHECK_C over the table), and
catalog features bound from the engineer-selected row were marked
orphan.  Fixes pair depictions by evidence (plan=top, duplicate
plans dropped, elevation strip=front), select plan rectangles by
envelope aspect, and mark row-bound features explicit.  Gates
unchanged: a wrong solid must still fail CHECK.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.blind_reconstructor import _catalog_view_pairing
from app.services.cad_verifier import _compute_aligned_view_comparison
from app.services.hole_position_extractor import (
    _select_plan_rect, extract_plate_holes_and_views)
from tests.test_phase12_partial_verified import _box_cad_result


def _sheet_views():
    # plan, elevation strip, duplicate plan, elevation, dup plan
    def v(vt, x, w, circles):
        return {"view_type": vt, "bbox": [x, 100.0, x + w, 175.0],
                "w": w, "h": 75.0, "circles": [{}] * circles,
                "classification_source": "projection_alignment"}
    return [v("side", 35, 75, 10), v("detail", 139, 41, 0),
            v("top", 213, 75, 12), v("detail", 317, 48, 0),
            v("detail", 392, 75, 10)]


def _dep_views():
    plan = {"holes": {"count": 4},
            "concentric": [{}, {}, {}, {}]}
    strip = {"holes": None, "concentric": []}
    return [dict(plan), dict(strip), dict(plan), dict(strip),
            dict(plan)]


def test_duplicate_plans_dropped_elevation_is_front():
    vb = {"side": {"x": 70, "y": 200, "w": 150, "h": 150},
          "top": {"x": 426, "y": 200, "w": 150, "h": 150}}
    out, info = _catalog_view_pairing(
        _sheet_views(), _dep_views(), 4, 2.0, vb)
    assert out is not None
    assert "side" not in out  # duplicate plan, not a projection
    assert info["dropped_duplicate_plans"] == ["side"]
    # top = a plan depiction; front = narrow elevation strip
    assert abs(out["top"]["w"] - 150) < 8
    assert out["front"]["w"] < 0.75 * out["top"]["w"]
    assert abs(out["front"]["h"] - out["top"]["h"]) < 8
    assert info["front_source"] == "catalog_elevation_strip"


def test_no_plan_depiction_no_pairing():
    out, info = _catalog_view_pairing(
        _sheet_views(), [{"holes": None, "concentric": []}] * 5,
        4, 2.0, {})
    assert out is None and info == {}


def test_plan_rect_selected_by_aspect_not_area():
    table = {"x": 118.0, "y": 504.0, "w": 172.0, "h": 908.0,
             "cx": 204.0, "cy": 958.0, "area": 156176.0}
    plan = {"x": 426.0, "y": 208.0, "w": 150.0, "h": 150.0,
            "cx": 501.0, "cy": 283.0, "area": 22500.0}
    rect, rotated = _select_plan_rect([table, plan], 108.0, 108.0)
    assert rect is plan and not rotated
    # Rotated plan (width along x) is recognised, not rejected.
    turned = dict(plan, w=120.0, h=200.0)
    rect, rotated = _select_plan_rect([table, turned], 200.0, 120.0)
    assert rect is turned and rotated


def test_extractor_ignores_table_column(tmp_path):
    img = np.full((1000, 800), 255, np.uint8)
    cv2.rectangle(img, (60, 500), (230, 980), 0, 2)      # table
    cv2.rectangle(img, (400, 100), (700, 400), 0, 2)     # plan 300x300
    for cx, cy in [(460, 160), (640, 160), (460, 340), (640, 340)]:
        cv2.circle(img, (cx, cy), 17, 0, 2)
    path = tmp_path / "catalog.png"
    cv2.imwrite(str(path), img)
    res = extract_plate_holes_and_views(
        path, 108.0, 108.0, 13.0, 12.0, 4)
    assert res["calibrated"], res["issues"]
    top = res["view_bounds_map"]["top"]
    assert top["x"] > 350 and abs(top["w"] - top["h"]) < 30
    assert len(res["holes"]) == 4


def test_wrong_model_still_fails_top_projection(tmp_path):
    # Square flange plan with boss + 4 holes; correct envelope
    # PASSes CHECK_C, a stretched wrong envelope FAILs it.
    img = np.full((400, 400), 255, np.uint8)
    cv2.rectangle(img, (50, 50), (350, 350), 0, 3)
    path = tmp_path / "flange_plan.png"
    cv2.imwrite(str(path), img)
    bounds = {"x": 40, "y": 40, "w": 320, "h": 320}
    good = _compute_aligned_view_comparison(
        path, bounds, _box_cad_result(108.0, 108.0, 30.0),
        proj_axes=(0, 1))
    bad = _compute_aligned_view_comparison(
        path, bounds, _box_cad_result(180.0, 70.0, 30.0),
        proj_axes=(0, 1))
    assert good["status"] == "PASS", good
    assert bad["status"] != "PASS", bad
