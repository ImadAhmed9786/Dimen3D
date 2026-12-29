"""Phase 15 round 3 worker J — FDG diameter linking, PCD no-space,
collar circle recovery, thread depth.

Generic mechanisms, gates unchanged (MATCH 0.25 / AMBIG 0.05),
never guess:
  - a diameter leader matching a round profile's outer diameter
    (equal extents + tessellated boundary levels) links to the
    envelope; a square plate of the same extent does not qualify;
  - >=3 equal modeled holes on a common circle prove a pitch
    circle node, so an assigned pitch/bolt-circle leader links
    instead of blocking low-confidence in the FDG;
  - 'P.C.D.200' / 'PCD200' / 'O.D.230' bind (not catalog codes);
  - thread/hole depth callouts bind with depth preserved, and an
    FDG depth that is not modeled keeps blocking;
  - large concentric OD/ID circles recover from chord tessellation
    (collar front profile with circles=[]), arcs/rectangles do not.
"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.callout_classifier import classify_remaining_callouts
from app.services.feature_dim_graph import (
    AMBIGUITY_MARGIN,
    MATCH_SCORE_THRESHOLD,
    build_feature_dim_graph,
)
from app.services.profile_extractor import (
    extract_front_view_profile,
    recover_profile_circles,
)


def _levels(ext, n=20, axes=("x", "y")):
    return {f"{ax}_level_{i + 1}_mm": round(ext * (i + 1) / (n + 1), 3)
            for ax in axes for i in range(n)}


def _dim(value, raw=None, kind="diameter", **kw):
    d = {"id": str(value), "label": raw or str(value), "kind": kind,
         "value": value, "unit": "mm", "raw_text": raw or str(value),
         "source": "explicit_vector", "confidence": 0.97}
    d.update(kw)
    return d


def _linked(graph, value):
    return [f["id"] for f in graph["features"]
            for a in f["associated_dimensions"]
            if a["value_mm"] == pytest.approx(value)]


def test_gates_unchanged():
    assert MATCH_SCORE_THRESHOLD == 0.25
    assert AMBIGUITY_MARGIN == 0.05


# ---- FAIR3_06 shape: OD + pitch leaders already assigned upstream ----

def _hub_features():
    feats = [
        {"id": "outer_envelope", "feature_type": "outer_envelope",
         "params": {"length_mm": 55.827, "width_mm": 55.827,
                    "height_mm": 12.7, **_levels(55.827)}},
        {"id": "hole_c", "feature_type": "through_hole",
         "position_mm": [0.0, 0.0, 0.0],
         "params": {"diameter_mm": 28.6}},
    ]
    for i in range(6):
        ang = math.radians(60 * i + 30)
        pos = [23.812 * math.cos(ang), 23.812 * math.sin(ang), 0.0]
        feats.append({
            "id": f"hole_{i}", "feature_type": "through_hole",
            "position_mm": pos, "params": {"diameter_mm": 4.31}})
        # Counterbore sharing the pitch centre at a larger diameter
        # must not break pitch-circle derivation.
        feats.append({
            "id": f"cbore_{i}", "feature_type": "counterbore",
            "position_mm": pos, "params": {"diameter_mm": 4.907}})
    return feats


def test_od_and_pitch_leaders_link_in_fdg():
    graph = build_feature_dim_graph(_hub_features(), [
        _dim(55.88), _dim(47.625, "47.63 BOLT CIRCLE"),
        _dim(28.6)])
    assert graph["ambiguities"] == []
    assert graph["unassigned_dimensions"] == []
    assert _linked(graph, 55.88) == ["outer_envelope"]
    assert _linked(graph, 28.6) == ["hole_c"]
    pitch = _linked(graph, 47.625)
    assert len(pitch) == 1
    node = next(f for f in graph["features"] if f["id"] == pitch[0])
    assert node["feature_type"] == "bolt_circle"
    assert node["params"]["pcd_mm"] == pytest.approx(47.624, abs=0.01)
    assert node["params"]["count"] == 6


def test_pitch_leader_as_plain_diameter_also_links():
    graph = build_feature_dim_graph(
        _hub_features(), [_dim(47.63, "47.63")])
    assert graph["unassigned_dimensions"] == []
    assert len(_linked(graph, 47.63)) == 1


def test_no_pitch_circle_from_two_holes_or_unequal_holes():
    feats = _hub_features()[:4]  # centre + 2 pitch holes only
    graph = build_feature_dim_graph(feats, [_dim(47.625)])
    assert not any(f["feature_type"] == "bolt_circle"
                   for f in graph["features"])
    assert graph["unassigned_dimensions"]
    feats = [f for f in _hub_features()
             if f["feature_type"] != "counterbore"]
    for i, f in enumerate(feats[2:]):
        f["params"]["diameter_mm"] = 4.0 + i  # no equal subgroup
    graph = build_feature_dim_graph(feats, [_dim(47.625)])
    assert not any(f["feature_type"] == "bolt_circle"
                   for f in graph["features"])


def test_existing_bolt_circle_not_duplicated():
    feats = _hub_features() + [{
        "id": "bolt_circle_pcd", "feature_type": "bolt_circle",
        "params": {"diameter_mm": 47.625, "pcd_mm": 47.625,
                   "count": 6}}]
    graph = build_feature_dim_graph(feats, [_dim(47.625)])
    assert [f["id"] for f in graph["features"]
            if f["feature_type"] == "bolt_circle"] == ["bolt_circle_pcd"]
    assert _linked(graph, 47.625) == ["bolt_circle_pcd"]


# ---- FAIR3_12 shape: round plate OD; square plate guard -------------

def test_round_plate_od_links_square_plate_does_not():
    for levels, links in ((_levels(230.321, 15), True), ({}, False)):
        feats = [
            {"id": "outer_envelope", "feature_type": "outer_envelope",
             "params": {"length_mm": 230.321, "width_mm": 230.321,
                        "height_mm": 25.0, **levels}},
            {"id": "hole_c", "feature_type": "through_hole",
             "position_mm": [0.0, 0.0, 0.0],
             "params": {"diameter_mm": 63.0}},
        ]
        graph = build_feature_dim_graph(feats, [_dim(230.0, "φ230")])
        if links:
            assert graph["ambiguities"] == []
            assert _linked(graph, 230.0) == ["outer_envelope"]
        else:
            # Square extent is not a diameter: stays blocking.
            assert graph["unassigned_dimensions"]
            assert graph["ambiguities"]


def test_envelope_not_linked_to_far_diameter_leader():
    feats = [{"id": "outer_envelope", "feature_type": "outer_envelope",
              "params": {"length_mm": 100.0, "width_mm": 100.0,
                         "height_mm": 10.0, **_levels(100.0)}}]
    graph = build_feature_dim_graph(feats, [_dim(80.0, "Ø80")])
    assert graph["unassigned_dimensions"]
    assert _linked(graph, 80.0) == []


# ---- FAIR3_11 shape: collar OD extent links, unmodeled ID blocks ----

def test_collar_od_links_id_stays_blocking():
    feats = [{"id": "outer_envelope", "feature_type": "outer_envelope",
              "params": {"length_mm": 113.61, "width_mm": 38.1,
                         "height_mm": 113.511,
                         **_levels(113.6, 30, axes=("u", "v"))}}]
    graph = build_feature_dim_graph(feats, [
        _dim(113.792, "4.480"), _dim(63.5, "2.500")])
    assert _linked(graph, 113.792) == ["outer_envelope"]
    # No bore modeled: the ID leader must keep blocking, not link
    # to the envelope by proximity.
    assert [u["value_mm"] for u in graph["unassigned_dimensions"]] \
        == [63.5]


def _circle_segs(cx, cy, dia, n=72, noise=0.0):
    pts = []
    for i in range(n):
        ang = 2 * math.pi * i / n
        r = dia / 2 + (noise if i % 2 else -noise)
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return [(pts[i][0], pts[i][1], pts[(i + 1) % n][0],
             pts[(i + 1) % n][1]) for i in range(n)]


def test_recover_large_concentric_circles_from_chords():
    segs = (_circle_segs(60, 60, 113.8, 96, noise=0.3)
            + _circle_segs(60, 60, 63.5, 72)
            + [(0, 60, 120, 60), (60, 0, 60, 120)])
    circles = recover_profile_circles(segs, 120, 120)
    dias = [c["diameter"] for c in circles]
    assert dias[0] == pytest.approx(113.8, abs=0.1)
    assert dias[1] == pytest.approx(63.5, abs=0.1)
    assert all(abs(c["cx"] - 60) < 0.1 and abs(c["cy"] - 60) < 0.1
               for c in circles)


def test_recover_circles_rejects_rectangle_and_arc():
    rect = [(0, 0, 100, 0), (100, 0, 100, 100),
            (100, 100, 0, 100), (0, 100, 0, 0)]
    assert recover_profile_circles(rect, 100, 100) == []
    arc = _circle_segs(50, 50, 80, 72)[:20]
    assert recover_profile_circles(arc, 100, 100) == []


def test_raster_profile_reports_od_id_circles(tmp_path):
    img = np.full((600, 600, 3), 255, np.uint8)
    cv2.circle(img, (300, 300), 240, (0, 0, 0), -1)
    cv2.circle(img, (300, 300), 134, (255, 255, 255), -1)
    path = tmp_path / "collar.png"
    cv2.imwrite(str(path), img)
    prof = extract_front_view_profile(path, None, target_width_mm=113.8)
    assert prof is not None
    by_role = {c["role"]: c["diameter_mm"] for c in prof["circles"]}
    assert by_role["outer"] == pytest.approx(113.8, abs=2.0)
    assert by_role["inner"] == pytest.approx(63.5, abs=2.0)


# ---- callout classifier: PCD no-space + thread depth ----------------

def _classify(texts, unit="mm"):
    entries = [{"text": t, "bbox": None} for t in texts]
    res = classify_remaining_callouts(entries, unit_context=unit)
    bound = {x["text"]: x for x in res.get("bound_callouts") or []}
    unclassified = [x["text"] for x in res["unclassified_callouts"]]
    cats = {x["text"]: x["category"]
            for x in res["non_geometric_callouts"]}
    return bound, unclassified, cats


def test_pcd_no_space_binds_not_catalog():
    bound, unclassified, cats = _classify(
        ["P.C.D.200", "P.C.D.90", "PCD140", "B.C.D.140"])
    assert unclassified == []
    for text, value in (("P.C.D.200", 200.0), ("P.C.D.90", 90.0),
                        ("PCD140", 140.0), ("B.C.D.140", 140.0)):
        assert bound[text]["kind"] == "pcd_dimension"
        assert bound[text]["value_mm"] == value
        assert cats[text] == "pcd_dimension"


def test_od_id_abbrev_bind_and_dotted_code_still_catalog():
    bound, unclassified, cats = _classify(
        ["O.D.230", "I.D.63", "65635.W0041"])
    assert unclassified == []
    assert bound["O.D.230"]["kind"] == "diameter_dimension"
    assert bound["O.D.230"]["value_mm"] == 230.0
    assert bound["I.D.63"]["value_mm"] == 63.0
    assert cats["65635.W0041"] == "catalog_meta"
    bound, _, _ = _classify(["O.D.4.480"], unit="in")
    assert bound["O.D.4.480"]["value_mm"] == pytest.approx(4.480 * 25.4)


def test_thread_depth_binds_with_depth_preserved():
    bound, unclassified, _ = _classify([
        "M10x1.5 DEEP 15", "M10x1.5 15 DEEP", "8-M10x1.5 DEEP 12",
        "M6x1.0-6H DEPTH 10MM", "M12x1.75 ↧15",
        "3/8-24UNF-2B ↧0.50", "Ø10 DEEP 15"])
    assert unclassified == []
    assert bound["M10x1.5 DEEP 15"]["kind"] == "thread_callout"
    assert bound["M10x1.5 DEEP 15"]["value_mm"] == 10.0
    assert bound["M10x1.5 DEEP 15"]["depth_mm"] == 15.0
    assert bound["M10x1.5 DEEP 15"]["pitch"] == 1.5
    assert bound["8-M10x1.5 DEEP 12"]["quantity"] == 8
    assert bound["8-M10x1.5 DEEP 12"]["depth_mm"] == 12.0
    assert bound["M6x1.0-6H DEPTH 10MM"]["depth_mm"] == 10.0
    assert bound["3/8-24UNF-2B ↧0.50"]["depth_mm"] \
        == pytest.approx(0.50 * 25.4)
    assert bound["Ø10 DEEP 15"]["depth_mm"] == 15.0


# ---- FDG thread role + depth gate ------------------------------------

def test_thread_dim_links_thread_feature_with_depth():
    feats = [{"id": "thread_1", "feature_type": "threaded_blind_hole",
              "position_mm": [0.0, 0.0, 0.0],
              "params": {"diameter_mm": 8.5, "thread_major_mm": 10.0,
                         "depth_mm": 15.0}}]
    graph = build_feature_dim_graph(feats, [
        _dim(10.0, "M10x1.5 DEEP 15", kind="thread", depth_mm=15.0)])
    assert graph["ambiguities"] == []
    assert _linked(graph, 10.0) == ["thread_1"]
    link = graph["features"][0]["associated_dimensions"][0]
    assert link["role"] == "thread"
    assert link["depth_mm"] == 15.0


def test_unmodeled_or_mismatched_depth_blocks():
    feats = [{"id": "hole_1", "feature_type": "through_hole",
              "position_mm": [0.0, 0.0, 0.0],
              "params": {"diameter_mm": 10.0, "depth_mm": 25.0}}]
    graph = build_feature_dim_graph(feats, [
        _dim(10.0, "Ø10 DEEP 15", depth_mm=15.0)])
    assert graph["unassigned_dimensions"]
    assert any("Depth 15" in a for a in graph["ambiguities"])
    # Matching modeled depth links.
    graph = build_feature_dim_graph(feats, [
        _dim(10.0, "Ø10 DEEP 25", depth_mm=25.0)])
    assert _linked(graph, 10.0) == ["hole_1"]
    # Thru callout carries no depth requirement.
    graph = build_feature_dim_graph(feats, [
        _dim(10.0, "Ø10 THRU", thru=True)])
    assert _linked(graph, 10.0) == ["hole_1"]
