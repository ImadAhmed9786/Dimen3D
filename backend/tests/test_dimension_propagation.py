"""Mandatory 9-scenario tests for Intelligent Dimension Propagation, Feature Equality,
Conflict Detection, Unreadable Callout Detection, Missing Dimensions & Live CAD Sync.

Scenarios tested:
  1. 8 identical holes on a circular PCD with ONLY ONE explicit Ø5 mm dimension -> propagates to all 7.
  2. 4 identical mounting holes with a shared "4-Ø8" callout -> matches group count & propagates cleanly.
  3. Repeated slots with ONLY ONE width dimension -> propagates width to equivalent slots.
  4. Symmetrical left/right pair with incomplete annotation -> propagates across mirror pair.
  5. Visually similar holes with DIFFERENT diameters -> does NOT blindly propagate.
  6. Explicit dimensions contradicting each other inside one group -> conflict detected & propagation blocked.
  7. Unreadable / ambiguous dimension annotations -> flagged NEEDS INPUT with pixel bbox.
  8. Features with genuinely missing dimensions -> reported unresolved (never invented).
  9. Multiple different repeated feature groups in the same drawing (holes + slots + pockets).
  10. Live API end-to-end: edit/confirm/reject annotation updates actual OpenCASCADE B-Rep solid geometry!
"""
from __future__ import annotations

import math

from fastapi.testclient import TestClient

from app.database import init_db
from app.main import app
from app.services.dimension_propagation import (
    build_dimension_overlay_payload,
    propagate_dimensions_and_check_consistency,
)
from app.services.ocr_engine import detect_unrecognised_annotations, extract_dimensions_from_texts

init_db()
client = TestClient(app)


def test_1_eight_identical_holes_single_explicit_dim():
    feats = []
    for k in range(8):
        ang = 2.0 * math.pi * k / 8.0
        assoc = (
            [{"dim_id": "d_h0", "role": "diameter", "value_mm": 5.0, "raw_text": "Ø5", "explicit": True, "origin_status": "explicit", "confidence": 0.96}]
            if k == 0
            else []
        )
        feats.append({
            "id": f"hole_{k + 1}",
            "feature_type": "through_hole",
            "position_mm": [round(40.0 * math.cos(ang), 2), round(40.0 * math.sin(ang), 2), 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"diameter_mm": 5.0},
            "associated_dimensions": assoc,
        })
    res = propagate_dimensions_and_check_consistency(feats)
    assert res["propagated_count"] == 7
    assert len(res["groups"]) == 1
    assert res["groups"][0]["pattern_type"] == "circular_pattern"
    assert res["conflicts"] == []
    for f in res["features"][1:]:
        infs = [a for a in f["associated_dimensions"] if a["origin_status"] == "inferred"]
        assert len(infs) == 1
        assert infs[0]["value_mm"] == 5.0
        assert infs[0]["propagated_from_id"] == "hole_1"


def test_2_shared_callout_4_holes_matches_group():
    coords = [(-30, -10), (30, -10), (30, 10), (-30, 10)]
    feats = []
    for i, (x, y) in enumerate(coords):
        assoc = (
            [{"dim_id": "d_4x8", "role": "diameter", "value_mm": 8.0, "raw_text": "4-Ø8", "explicit": True, "origin_status": "explicit", "confidence": 0.95}]
            if i == 0
            else []
        )
        feats.append({
            "id": f"mount_{i + 1}",
            "feature_type": "through_hole",
            "position_mm": [float(x), float(y), 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"diameter_mm": 8.0},
            "associated_dimensions": assoc,
        })
    res = propagate_dimensions_and_check_consistency(feats)
    assert res["propagated_count"] == 3
    assert res["groups"][0]["pattern_type"] == "rectangular_pattern"
    assert res["groups"][0]["propagated_roles"][0]["shared_callout_matched"] is True
    assert res["conflicts"] == []


def test_3_repeated_slots_propagate_width():
    feats = [
        {
            "id": "slot_1",
            "feature_type": "slot",
            "position_mm": [-25.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"length_mm": 24.0, "width_mm": 8.0},
            "associated_dimensions": [{"dim_id": "sw1", "role": "slot_width", "value_mm": 8.0, "raw_text": "8", "explicit": True, "origin_status": "explicit", "confidence": 0.94}],
        },
        {
            "id": "slot_2",
            "feature_type": "slot",
            "position_mm": [25.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"length_mm": 24.0, "width_mm": 8.0},
            "associated_dimensions": [],
        },
    ]
    res = propagate_dimensions_and_check_consistency(feats)
    assert res["propagated_count"] == 1
    inf = res["features"][1]["associated_dimensions"][0]
    assert inf["origin_status"] == "inferred"
    assert inf["role"] == "slot_width"
    assert inf["value_mm"] == 8.0


def test_4_symmetrical_pair_incomplete_annotation():
    feats = [
        {
            "id": "boss_left",
            "feature_type": "boss",
            "position_mm": [-35.0, 10.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"outer_diameter_mm": 18.0},
            "associated_dimensions": [{"dim_id": "b1", "role": "outer_diameter", "value_mm": 18.0, "raw_text": "Ø18", "explicit": True, "origin_status": "explicit", "confidence": 0.95}],
        },
        {
            "id": "boss_right",
            "feature_type": "boss",
            "position_mm": [35.0, 10.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"outer_diameter_mm": 18.0},
            "associated_dimensions": [],
        },
    ]
    res = propagate_dimensions_and_check_consistency(feats)
    assert res["propagated_count"] == 1
    assert res["groups"][0]["pattern_type"] == "symmetrical_pair_x"
    assert res["features"][1]["associated_dimensions"][0]["value_mm"] == 18.0


def test_5_different_diameter_holes_do_not_propagate():
    feats = [
        {
            "id": "h_small",
            "feature_type": "through_hole",
            "position_mm": [-30.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"diameter_mm": 6.0},
            "associated_dimensions": [{"dim_id": "d1", "role": "diameter", "value_mm": 6.0, "raw_text": "Ø6", "explicit": True, "origin_status": "explicit", "confidence": 0.95}],
        },
        {
            "id": "h_large",
            "feature_type": "through_hole",
            "position_mm": [30.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"diameter_mm": 14.0},
            "associated_dimensions": [],
        },
    ]
    res = propagate_dimensions_and_check_consistency(feats)
    assert res["propagated_count"] == 0
    assert res["features"][1]["associated_dimensions"] == []


def test_6_contradicting_explicit_dims_block_propagation_and_flag_conflict():
    feats = [
        {
            "id": "h1",
            "feature_type": "through_hole",
            "position_mm": [-20.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"diameter_mm": 10.0},
            "associated_dimensions": [{"dim_id": "d1", "role": "diameter", "value_mm": 10.0, "raw_text": "Ø10", "explicit": True, "origin_status": "explicit", "confidence": 0.95}],
        },
        {
            "id": "h2",
            "feature_type": "through_hole",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"diameter_mm": 10.0},
            "associated_dimensions": [{"dim_id": "d2", "role": "diameter", "value_mm": 12.0, "raw_text": "Ø12", "explicit": True, "origin_status": "explicit", "confidence": 0.95}],
        },
        {
            "id": "h3",
            "feature_type": "through_hole",
            "position_mm": [20.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 1.0],
            "params": {"diameter_mm": 10.0},
            "associated_dimensions": [],
        },
    ]
    res = propagate_dimensions_and_check_consistency(feats)
    assert res["propagated_count"] == 0
    assert len(res["conflicts"]) == 1
    assert res["conflicts"][0]["severity"] == "critical"
    assert res["groups"][0]["has_conflict"] is True


def test_7_unreadable_annotations_flagged_needs_input_with_bbox():
    tokens = [
        {"text": "Ø8", "x": 120, "y": 200, "bbox_px": {"x": 100, "y": 190, "w": 40, "h": 20}, "confidence": 0.95},
        {"text": "Ø?", "x": 320, "y": 210, "bbox_px": {"x": 300, "y": 200, "w": 36, "h": 20}, "confidence": 0.30},
        {"text": "R??", "x": 450, "y": 180, "bbox_px": {"x": 430, "y": 170, "w": 44, "h": 20}, "confidence": 0.25},
        {"text": "FRONT VIEW", "x": 200, "y": 40, "bbox_px": {"x": 150, "y": 30, "w": 100, "h": 20}, "confidence": 0.99},
    ]
    dims = extract_dimensions_from_texts(tokens, default_unit="mm", source="explicit_ocr")
    assert dims[0]["bbox_px"] == {"x": 100, "y": 190, "w": 40, "h": 20}
    unrec = detect_unrecognised_annotations(tokens, dims)
    raws = {u["text"] for u in unrec}
    assert "Ø?" in raws and "R??" in raws
    assert "FRONT VIEW" not in raws

    overlay = build_dimension_overlay_payload(dims, {"features": []}, None, unrecognised=unrec, image_width_px=800, image_height_px=600)
    assert overlay["summary"]["needs_input"] == 2
    assert any(a["origin_status"] == "needs_input" and a["bbox_px"] is not None for a in overlay["annotations"])


def test_8_missing_feature_dimensions_never_invented():
    feats = [
        {"id": "hole_u", "feature_type": "through_hole", "position_mm": [0, 0, 0], "orientation": [0, 0, 1], "params": {}, "associated_dimensions": []},
        {"id": "pkt_u", "feature_type": "pocket", "position_mm": [20, 0, 0], "orientation": [0, 0, 1], "params": {"length_mm": 20.0, "width_mm": 12.0}, "associated_dimensions": []},
        {"id": "slot_u", "feature_type": "slot", "position_mm": [-20, 0, 0], "orientation": [0, 0, 1], "params": {}, "associated_dimensions": []},
    ]
    res = propagate_dimensions_and_check_consistency(feats)
    roles = {(m["feature_id"], m["missing_role"]) for m in res["missing_dimensions"]}
    assert ("hole_u", "diameter") in roles
    assert ("pkt_u", "pocket_depth") in roles
    assert ("slot_u", "slot_width") in roles
    assert ("slot_u", "slot_length") in roles


def test_9_multiple_distinct_repeated_feature_groups():
    feats = [
        {"id": "h1", "feature_type": "through_hole", "position_mm": [-30, -15, 0], "orientation": [0, 0, 1], "params": {"diameter_mm": 6.0},
         "associated_dimensions": [{"dim_id": "dh", "role": "diameter", "value_mm": 6.0, "raw_text": "Ø6", "explicit": True, "origin_status": "explicit", "confidence": 0.95}]},
        {"id": "h2", "feature_type": "through_hole", "position_mm": [30, -15, 0], "orientation": [0, 0, 1], "params": {"diameter_mm": 6.0}, "associated_dimensions": []},
        {"id": "s1", "feature_type": "slot", "position_mm": [-20, 15, 0], "orientation": [0, 0, 1], "params": {"length_mm": 18.0, "width_mm": 6.0},
         "associated_dimensions": [{"dim_id": "ds", "role": "slot_width", "value_mm": 6.0, "raw_text": "6", "explicit": True, "origin_status": "explicit", "confidence": 0.92}]},
        {"id": "s2", "feature_type": "slot", "position_mm": [20, 15, 0], "orientation": [0, 0, 1], "params": {"length_mm": 18.0, "width_mm": 6.0}, "associated_dimensions": []},
        {"id": "p1", "feature_type": "pocket", "position_mm": [-10, 0, 0], "orientation": [0, 0, 1], "params": {"length_mm": 12.0, "width_mm": 12.0},
         "associated_dimensions": [{"dim_id": "dp", "role": "pocket_depth", "value_mm": 4.0, "raw_text": "4 DP", "explicit": True, "origin_status": "explicit", "confidence": 0.92}]},
        {"id": "p2", "feature_type": "pocket", "position_mm": [10, 0, 0], "orientation": [0, 0, 1], "params": {"length_mm": 12.0, "width_mm": 12.0}, "associated_dimensions": []},
    ]
    res = propagate_dimensions_and_check_consistency(feats)
    assert len(res["groups"]) == 3
    assert res["propagated_count"] == 3
    assert {g["feature_type"] for g in res["groups"]} == {"through_hole", "slot", "pocket"}


def test_10_api_live_annotation_correction_updates_cad_solid():
    r_s = client.post("/api/conversions/sample")
    assert r_s.status_code == 201
    cid = r_s.json()["id"]
    try:
        r_a = client.post(f"/api/conversions/{cid}/analyze")
        assert r_a.status_code == 200
        body = r_a.json()
        assert body["dimension_overlay"] is not None
        assert body["dimension_overlay"]["summary"]["total"] >= 1

        # Reconstruct initial solid
        r_rec = client.post(f"/api/conversions/{cid}/reconstruct", json={"parameters": body["parameters"]})
        assert r_rec.status_code == 200
        v_before = r_rec.json()["cad_result"]["properties"]["volume_mm3"]

        # Update an outer_envelope dimension via the interactive annotation API (change height 12 -> 20 mm)
        r_upd = client.post(
            f"/api/conversions/{cid}/annotations/update",
            json={
                "annotation_id": "live_thk_override",
                "action": "add_missing",
                "value": 20.0,
                "unit": "mm",
                "kind": "height",
                "feature_id": "outer_envelope",
                "rebuild_solid": True,
            },
        )
        assert r_upd.status_code == 200, r_upd.text
        after = r_upd.json()
        v_after = after["cad_result"]["properties"]["volume_mm3"]
        assert v_after > v_before * 1.4
        assert abs(after["cad_result"]["properties"]["bounding_box"]["size_z"] - 20.0) < 0.2
        assert any(a["origin_status"] == "user_supplied" and a["value"] == 20.0 for a in after["dimension_overlay"]["annotations"])
    finally:
        client.delete(f"/api/conversions/{cid}")
