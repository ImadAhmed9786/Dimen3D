"""Phase 18 worker A — section/datum binding from measured geometry.

Synthetic/programmatic fixtures only (no drawings): fake section line
geometry is generated from a known inner profile, callouts are plain
dim dicts, and the binder must recover roles + datum faces from edge
positions / radial spans — or refuse with one question.  Datum
"bottom" = low axial-coordinate face, "top" = high.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.revolved_ring_engine import build_revolved_ring
from app.services.section_datum_binding import bind_section_datums

SCALE = 4.0          # px per mm
ORIGIN_A = 100.0     # axial px of the bottom face
AXIS = 300.0         # radial px of the part axis


def section_geometry(segments, od, orientation="horizontal",
                     jitter_mm=0.0, inner_walls=True, faces=True,
                     center=True, circles=None):
    """segments: [(x0, x1, inner_dia)] from the bottom face."""
    height = max(s[1] for s in segments)
    raw = []  # (a1, r1, a2, r2, line_type) in mm, r signed from axis

    def both(a1, r, a2):
        raw.append((a1, r, a2, r, "solid"))
        raw.append((a1, -r, a2, -r, "solid"))

    both(0.0, od / 2.0, height)                       # OD walls
    if inner_walls:
        for x0, x1, dia in segments:
            both(x0, dia / 2.0, x1)                   # inner walls
    for i in range(len(segments) - 1):                # step/groove edges
        x = segments[i][1]
        r1, r2 = segments[i][2] / 2.0, segments[i + 1][2] / 2.0
        raw.append((x, r1, x, r2, "solid"))
        raw.append((x, -r1, x, -r2, "solid"))
    if faces:
        for x, dia in ((0.0, segments[0][2]),
                       (height, segments[-1][2])):
            raw.append((x, dia / 2.0, x, od / 2.0, "solid"))
            raw.append((x, -dia / 2.0, x, -od / 2.0, "solid"))
    if center:
        raw.append((-6.0, 0.0, height + 6.0, 0.0, "center"))

    lines = []
    for i, (a1, r1, a2, r2, ltype) in enumerate(raw):
        da = jitter_mm * math.sin(i * 2.3) if ltype == "solid" else 0.0
        dr = jitter_mm * math.cos(i * 1.7) if ltype == "solid" else 0.0
        pts = []
        for a, r in ((a1, r1), (a2, r2)):
            axial_px = ORIGIN_A + (a + da) * SCALE
            radial_px = AXIS + (r + dr) * SCALE
            pts.append((axial_px, radial_px)
                       if orientation == "horizontal"
                       else (radial_px, axial_px))
        (x1, y1), (x2, y2) = pts
        lines.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "length": math.hypot(x2 - x1, y2 - y1),
            "angle_deg": math.degrees(math.atan2(y2 - y1, x2 - x1)),
            "line_type": ltype,
        })
    geometry = {"lines": lines}
    if circles:
        geometry["circles"] = circles
    if orientation == "horizontal":
        envelope = {"x": ORIGIN_A, "y": AXIS - od / 2 * SCALE,
                    "w": height * SCALE, "h": od * SCALE}
    else:
        envelope = {"x": AXIS - od / 2 * SCALE, "y": ORIGIN_A,
                    "w": od * SCALE, "h": height * SCALE}
    bounds = {"x": envelope["x"] - 30, "y": envelope["y"] - 30,
              "w": envelope["w"] + 60, "h": envelope["h"] + 60}
    return geometry, {"section": bounds}, envelope


def make_dims(dia_values, axial_values, bounds, conf=0.95):
    dims = []
    x = bounds["x"] + bounds["w"] + 40
    for i, v in enumerate(dia_values):
        dims.append({"kind": "diameter", "value": v, "confidence": conf,
                     "raw_text": f"Ø{v:g}", "x": x,
                     "y": bounds["y"] + 20 + i * 30, "count": 1})
    for i, v in enumerate(axial_values):
        dims.append({"kind": "linear", "value": v, "confidence": conf,
                     "raw_text": f"{v:g}", "x": x,
                     "y": bounds["y"] + 20 + (len(dia_values) + i) * 30})
    return dims


# Groove + shoulder ring: opening Ø46 (0-7), bore Ø52 (7-30, depth 23
# from top), groove Ø55 width 2.2 spanning 9.8-12 (2.8 from shoulder).
GROOVE_SEGMENTS = [(0, 7, 46), (7, 9.8, 52), (9.8, 12, 55), (12, 30, 52)]
GROOVE_DIAS = [70, 55, 52, 46]
GROOVE_AXIALS = [30, 23, 2.2, 2.8]  # height, bore depth, gw, g-to-shoulder


def groove_fixture(**kw):
    geometry, vb, envelope = section_geometry(
        GROOVE_SEGMENTS, 70, jitter_mm=0.2,
        circles=[{"cx": 600, "cy": 300, "radius": 140},
                 {"cx": 600, "cy": 300, "radius": 104}], **kw)
    dims = make_dims(GROOVE_DIAS, GROOVE_AXIALS, vb["section"])
    return dims, geometry, vb, envelope


def roles(payload, kind):
    return {d["role"]: d for d in payload[kind]}


def test_groove_ring_bound_with_derived_position_and_datums():
    dims, geometry, vb, envelope = groove_fixture()
    result = bind_section_datums(dims, geometry, vb)
    assert result["status"] == "bound", result["question"]
    assert result["unconsumed"] == []
    dias = roles(result["payload"], "diameters")
    ax = roles(result["payload"], "axials")
    # The Ø55 is a groove (two interior edges), not a counterbore.
    assert dias["groove"]["value_mm"] == 55
    assert dias["bore"]["value_mm"] == 52
    assert dias["opening"]["value_mm"] == 46
    assert "counterbore" not in dias
    assert ax["height"]["value_mm"] == 30
    assert ax["bore_depth"]["value_mm"] == 23
    assert ax["bore_depth"]["datum"] == "top"
    assert ax["groove_width"]["value_mm"] == 2.2
    # groove_position = bore_depth - groove-to-shoulder - groove_width
    assert ax["groove_position"]["value_mm"] == 23 - 2.8 - 2.2
    assert ax["groove_position"]["datum"] == "top"
    derived = {d["role"]: d for d in result["derived"]}
    assert derived["groove_position"]["value_mm"] == 18
    assert derived["groove_position"]["explicit_raw_text"] == "2.8"
    assert result["payload"]["evidence"] == {
        "section_view": True, "concentric_circles": None}
    assert build_revolved_ring(result["payload"])["status"] == "buildable"
    ev = result["evidence"]
    assert ev["axis_orientation"] == "horizontal"
    assert abs(ev["axis_coord_px"] - AXIS) < 2
    for key in ("x", "y", "w", "h"):
        assert abs(ev["part_envelope_px"][key] - envelope[key]) < 2
    # Circular view: square bounds around outermost OD-consistent circle.
    assert ev["circular_view_bounds_px"] == {
        "x": 460, "y": 160, "w": 280, "h": 280}
    expected_edges = [100, 128, 139.2, 148, 220]
    assert len(ev["edge_positions_px"]) == len(expected_edges)
    for got, want in zip(ev["edge_positions_px"], expected_edges):
        assert abs(got - want) < 2
    assert ev["score_mm"] <= 0.80
    assert ev["margin_mm"] is None or ev["margin_mm"] >= 0.50


def test_explicit_groove_position_and_far_edge_shoulder_distance():
    geometry, vb, _ = section_geometry(GROOVE_SEGMENTS, 70)
    dims = make_dims(GROOVE_DIAS, [30, 23, 2.2, 18], vb["section"])
    result = bind_section_datums(dims, geometry, vb)
    assert result["status"] == "bound", result["question"]
    ax = roles(result["payload"], "axials")
    assert ax["groove_position"]["raw_text"] == "18"
    assert ax["groove_position"]["datum"] == "top"

    # 5.0 = shoulder to far groove edge (2.8 + 2.2).
    dims = make_dims(GROOVE_DIAS, [30, 23, 2.2, 5.0], vb["section"])
    result = bind_section_datums(dims, geometry, vb)
    assert result["status"] == "bound", result["question"]
    derived = {d["role"]: d for d in result["derived"]}
    assert derived["groove_position"]["value_mm"] == 18
    assert "far edge" in derived["groove_position"]["derivation"]


def test_counterbore_ring_bound_not_groove():
    # Ø60 counterbore at the top face (depth 8), Ø40 bore through rest.
    segments = [(0, 17, 40), (17, 25, 60)]
    geometry, vb, envelope = section_geometry(segments, 80)
    dims = make_dims([80, 60, 40], [25, 8], vb["section"])
    result = bind_section_datums(dims, geometry, vb)
    assert result["status"] == "bound", result["question"]
    dias = roles(result["payload"], "diameters")
    ax = roles(result["payload"], "axials")
    assert dias["counterbore"]["value_mm"] == 60
    assert dias["bore"]["value_mm"] == 40
    assert "groove" not in dias and "opening" not in dias
    assert ax["counterbore_depth"]["value_mm"] == 8
    assert ax["counterbore_depth"]["datum"] == "top"
    assert build_revolved_ring(result["payload"])["status"] == "buildable"
    assert result["evidence"]["part_envelope_px"] == envelope
    assert result["evidence"]["circular_view_bounds_px"] is None


def test_mirrored_orientation_flips_datums():
    # Same callouts, part flipped: bore from bottom, opening at top.
    segments = [(0, 18, 52), (18, 20.2, 55), (20.2, 23, 52), (23, 30, 46)]
    geometry, vb, _ = section_geometry(segments, 70)
    dims = make_dims(GROOVE_DIAS, GROOVE_AXIALS, vb["section"])
    result = bind_section_datums(dims, geometry, vb)
    assert result["status"] == "bound", result["question"]
    ax = roles(result["payload"], "axials")
    assert ax["bore_depth"]["datum"] == "bottom"
    assert ax["groove_position"]["value_mm"] == 18
    assert ax["groove_position"]["datum"] == "bottom"


def test_vertical_axis_variant():
    geometry, vb, envelope = section_geometry(
        GROOVE_SEGMENTS, 70, orientation="vertical")
    dims = make_dims(GROOVE_DIAS, GROOVE_AXIALS, vb["section"])
    result = bind_section_datums(dims, geometry, vb)
    assert result["status"] == "bound", result["question"]
    ev = result["evidence"]
    assert ev["axis_orientation"] == "vertical"
    assert abs(ev["axis_coord_px"] - AXIS) < 2
    assert ev["part_envelope_px"] == envelope
    ax = roles(result["payload"], "axials")
    assert ax["bore_depth"]["datum"] == "top"  # high axial-coordinate face
    assert ax["groove_position"]["value_mm"] == 18


def test_ambiguous_when_radial_evidence_missing():
    # Counterbore fixture with inner walls + face lines removed: the
    # shoulder edge alone fits "Ø60 counterbore / Ø40 bore" and
    # "Ø60 bore / Ø40 opening" equally well.  Must ask, never guess.
    segments = [(0, 17, 40), (17, 25, 60)]
    geometry, vb, _ = section_geometry(
        segments, 80, inner_walls=False, faces=False)
    dims = make_dims([80, 60, 40], [25, 8], vb["section"])
    result = bind_section_datums(dims, geometry, vb)
    assert result["status"] == "ambiguous"
    assert result["payload"] is None
    assert "counterbore" in result["question"]
    assert "opening" in result["question"]
    assert result["evidence"]["margin_mm"] < 0.50


def test_not_applicable_cases_return_none():
    dims, geometry, vb, _ = groove_fixture()
    assert bind_section_datums(dims, geometry, {}) is None
    assert bind_section_datums(dims, geometry,
                               {"front": vb["section"]}) is None
    few = make_dims([70, 52], [30], vb["section"])
    assert bind_section_datums(few, geometry, vb) is None
    # No axis evidence: only diagonal hatch-like lines.
    hatch = {"lines": [
        {"x1": 100 + i * 10, "y1": 200, "x2": 140 + i * 10, "y2": 240,
         "length": 56.6, "angle_deg": 45, "line_type": "solid"}
        for i in range(8)]}
    assert bind_section_datums(dims, hatch, vb) is None


def test_axis_without_profile_is_ambiguous_not_none():
    dims, _geometry, vb, _ = groove_fixture()
    center_only = {"lines": [
        {"x1": 80, "y1": 300, "x2": 240, "y2": 300, "length": 160,
         "angle_deg": 0, "line_type": "center"}]}
    result = bind_section_datums(dims, center_only, vb)
    assert result["status"] == "ambiguous"
    assert result["question"]


def test_low_confidence_callout_blocks_and_is_named():
    dims, geometry, vb, _ = groove_fixture()
    dims.append({"kind": "diameter", "value": 48, "confidence": 0.6,
                 "raw_text": "Ø48", "x": 330, "y": 200, "count": 1})
    result = bind_section_datums(dims, geometry, vb)
    assert result["status"] == "ambiguous"
    assert result["unconsumed"] == ["Ø48"]
    assert "Ø48" in result["question"]


def test_low_confidence_duplicate_read_does_not_block():
    dims, geometry, vb, _ = groove_fixture()
    bore_dim = next(d for d in dims if d["raw_text"] == "Ø52")
    dims.append({"kind": "diameter", "value": 52, "confidence": 0.6,
                 "raw_text": "Ø52 H7", "x": bore_dim["x"] + 10,
                 "y": bore_dim["y"] + 5, "count": 1})
    result = bind_section_datums(dims, geometry, vb)
    assert result["status"] == "bound", result["question"]
    assert any(e["raw_text"] == "Ø52 H7"
               for e in result["evidence"]["excluded"])


def test_extra_unexplained_diameter_is_unconsumed_never_dropped():
    dims, geometry, vb, _ = groove_fixture()
    dims.append({"kind": "diameter", "value": 60, "confidence": 0.95,
                 "raw_text": "Ø60", "x": 330, "y": 180, "count": 1})
    result = bind_section_datums(dims, geometry, vb)
    assert result["status"] == "ambiguous"
    assert result["unconsumed"] == ["Ø60"]
    assert "Ø60" in result["question"]


def test_title_block_and_pattern_dims_excluded_with_reason():
    dims, geometry, vb, _ = groove_fixture()
    dims.append({"kind": "linear", "value": 2, "confidence": 0.95,
                 "raw_text": "2", "x": 900, "y": 700})       # qty, far
    dims.append({"kind": "diameter", "value": 99, "confidence": 0.95,
                 "raw_text": "Ø99", "x": 920, "y": 720, "count": 1})
    dims.append({"kind": "diameter", "value": 9, "confidence": 0.95,
                 "raw_text": "Ø9", "x": 330, "y": 160, "count": 6})
    result = bind_section_datums(dims, geometry, vb)
    assert result["status"] == "bound", result["question"]
    excluded = {e["raw_text"]: e["reason"]
                for e in result["evidence"]["excluded"]}
    assert "far from section" in excluded["2"]
    assert "far from section" in excluded["Ø99"]
    assert "hole-pattern" in excluded["Ø9"]


def test_scale_inconsistent_height_is_ambiguous():
    geometry, vb, _ = section_geometry(GROOVE_SEGMENTS, 70)
    dims = make_dims(GROOVE_DIAS, [45, 23, 2.2, 2.8], vb["section"])
    result = bind_section_datums(dims, geometry, vb)
    assert result["status"] == "ambiguous"
    assert result["payload"] is None
    assert result["question"]


def test_fit_marked_axial_is_groove_width():
    # Groove width carries the fit marker; swapping it with the plain
    # groove-to-shoulder distance must lose by a clear margin.
    geometry, vb, _ = section_geometry(GROOVE_SEGMENTS, 70)
    dims = make_dims(GROOVE_DIAS, GROOVE_AXIALS, vb["section"])
    for d in dims:
        if d["raw_text"] == "2.2":
            d["raw_text"] = "2.2 H13"
    result = bind_section_datums(dims, geometry, vb)
    assert result["status"] == "bound", result["question"]
    ax = roles(result["payload"], "axials")
    assert ax["groove_width"]["raw_text"] == "2.2 H13"
    assert ax["groove_position"]["value_mm"] == 18
