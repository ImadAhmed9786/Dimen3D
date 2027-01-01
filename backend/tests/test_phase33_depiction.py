"""Phase 33: boss/seat diameter from depiction circle/leader evidence."""
from app.services.catalog_builder import build_catalog_candidate
from app.services.depiction_assignment import assign_depiction

VALS = {"L": 86.0, "J": 64.0, "N": 12.0, "A1": 12.0, "A": 25.5,
        "A2": 15.0, "A4": 43.0, "A5": 62.0, "B": 31.0, "A0": 33.3,
        "S": 12.7}


def _view(scale=1.0, boss=62.0, seat=43.0, hole_d=12.0, spacing=64.0,
          extent=86.0):
    """Plan view in sheet units; mm = units * scale."""
    u = lambda mm: mm / scale
    cx = cy = 100.0
    circles = [{"cx": cx, "cy": cy, "diameter": u(d)}
               for d in (boss, seat, 20.0)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            circles.append({"cx": cx + sx * u(spacing) / 2,
                            "cy": cy + sy * u(spacing) / 2,
                            "diameter": u(hole_d)})
    return {"view_type": "top", "bbox": [cx - u(extent) / 2,
            cy - u(extent) / 2, cx + u(extent) / 2,
            cy + u(extent) / 2], "w": u(extent), "h": u(extent),
            "circles": circles}


def test_exact_depiction_models_boss_and_seat():
    cand = build_catalog_candidate(
        VALS, texts=["flange unit", "4-N"], variant="V1",
        depiction={"views": [_view(scale=1.176)]})
    assert cand is not None
    assert cand["remaining_symbols"] == []
    ops = {o["id"]: o for o in cand["spec"]["operations"]}
    assert ops["catalog_boss"]["entities"][0]["r"] == 31.0
    assert ops["catalog_boss"]["params"]["depth"] == 13.5
    assert ops["catalog_seat"]["entities"][0]["r"] == 21.5
    assert ops["catalog_seat"]["params"]["depth"] == 10.5
    assert cand["taxonomy"]["A"]["disposition"] == "modeled_depiction"
    assert cand["taxonomy"]["A5"]["disposition"] == "modeled_depiction"
    assert cand["question"] is None


def test_inexact_scale_asks_with_candidates_not_models():
    # Depiction drawn 3% off: anchors disagree >0.5% / residual >0.1.
    cand = build_catalog_candidate(
        VALS, texts=["flange unit", "4-N"], variant="V1",
        depiction={"views": [_view(scale=1.176, boss=64.0, seat=44.5)]})
    assert cand is not None
    assert "A" in cand["remaining_symbols"]
    assert not cand["spec"]["operations"]
    assert "depiction candidates" in cand["question"]


def test_ambiguous_symbol_match_asks():
    vals = dict(VALS, A5=62.0, A4=62.4)  # two symbols near one circle
    cand = build_catalog_candidate(
        vals, texts=["flange unit", "4-N"], variant="V1",
        depiction={"views": [_view(scale=1.176, seat=62.4)]})
    assert cand is not None
    # Boss circle matches A5 exactly but A4 trails by only 0.4 mm
    # margin on its own circle; seat/boss assignment must not flip
    # silently: A or a seat symbol stays blocking or ops absent.
    assert cand["remaining_symbols"] or not cand["spec"]["operations"]


def test_no_depiction_unchanged():
    cand = build_catalog_candidate(
        VALS, texts=["flange unit", "4-N"], variant="V1")
    assert cand is not None
    assert set(cand["remaining_symbols"]) == {"A", "A2", "A4", "A5"}
    assert cand["depiction"] is None


def test_bolt_circle_pattern_assignment():
    # Hub: OD D, length L, bolt circle P, hole dia T depicted.
    vals = {"D": 76.2, "P": 60.0, "L": 25.4, "T": 6.0}
    import math
    circles = [{"cx": 100.0, "cy": 100.0, "diameter": 76.2},
               {"cx": 100.0, "cy": 100.0, "diameter": 30.0}]
    for i in range(4):
        a = math.pi / 4 + i * math.pi / 2
        circles.append({"cx": 100 + 30 * math.cos(a),
                        "cy": 100 + 30 * math.sin(a), "diameter": 6.0})
    view = {"view_type": "top", "bbox": [61.9, 61.9, 138.1, 138.1],
            "w": 76.2, "h": 76.2, "circles": circles}
    cand = build_catalog_candidate(
        vals, texts=["hub"], variant="H1",
        depiction={"views": [view]})
    assert cand is not None
    assert cand["remaining_symbols"] == []
    assert len(cand["spec"]["holes"]) == 4
    assert cand["taxonomy"]["P"]["disposition"] == "modeled_depiction"


def test_leader_target_assigns_symbol_circle():
    view = _view(scale=2.0)  # scale anchors: extent 43u=86 exact
    # Arrow tip on boss circle (dia 31u, center 100,100): (115.5,100);
    # leader segment to label bbox at x>=130.
    dep = {"views": [view],
           "leaders": [{"symbol": "A5", "value_mm": 62.0,
                        "bbox": [130.0, 95.0, 145.0, 105.0],
                        "raw_text": "ØA5"}],
           "arrow_tips": [(115.5, 100.0)],
           "thin_segs": [(115.5, 100.0, 132.0, 100.0)]}
    cand = build_catalog_candidate(
        VALS, texts=["flange unit", "4-N"], variant="V1", depiction=dep)
    assert cand is not None
    assert cand["depiction"]["leader_targets"]
    assert "A" not in cand["remaining_symbols"]


def test_assign_depiction_scale_anchors():
    out = assign_depiction([_view(scale=1.176)],
                           {"length": 86.0, "width": 86.0,
                            "hole_spacing": 64.0, "hole_diameter": 12.0},
                           {"A4": 43.0, "A5": 62.0})
    bv = out["views"][out["best_view_index"]]
    assert bv["exact_scale"] is True
    assert bv["holes"]["count"] == 4
    exact = {c["exact_symbol"] for c in bv["concentric"]}
    assert {"A4", "A5"} <= exact
