"""Phase 10: arrowhead detection v2 + view segmentation regressions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.arrowhead_detector import (
    classify_triangle,
    detect_arrowheads,
    detect_tick_terminators,
)


class _Pt:
    def __init__(self, x, y):
        self.x, self.y = x, y


class _Rect:
    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.width, self.height = x1 - x0, y1 - y0


def _tri_drawing(fill, stroke, tip=(10.0, 0.0)):
    pts = [tip, (0.0, -1.4), (0.0, 1.4)]
    items = [("l", _Pt(*pts[i]), _Pt(*pts[(i + 1) % 3])) for i in range(3)]
    return {"items": items, "fill": fill, "color": stroke, "width": 0.1,
            "rect": _Rect(0.0, -1.4, 10.0, 1.4)}


def test_filled_and_stroked_arrowhead_detected():
    # Catalog norm: fill+stroke same dark colour (Phase 9 missed these).
    out = detect_arrowheads([_tri_drawing((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))])
    assert len(out) == 1
    assert out[0]["kind"] == "arrow"
    assert abs(out[0]["tip"][0] - 10.0) < 0.01
    assert out[0]["dir"][0] > 0.99


def test_glyph_like_blob_rejected():
    # Near-square many-vertex outline (letter glyph) is not an arrowhead.
    pts = [(0, 0), (5, 0), (5, 5), (0, 5), (2, 2)]
    assert classify_triangle(pts) is None


def test_merged_path_subpath_triangle_detected():
    items = []
    # Long geometry lines, then a closed arrow triangle, then more lines.
    items.append(("l", _Pt(0, 50), _Pt(100, 50)))
    tri = [(50.0, 0.0), (42.0, -1.2), (42.0, 1.2)]
    for i in range(3):
        items.append(("l", _Pt(*tri[i]), _Pt(*tri[(i + 1) % 3])))
    items.append(("l", _Pt(0, 60), _Pt(100, 60)))
    dr = {"items": items, "fill": None, "color": (0.0, 0.0, 0.0),
          "width": 1.0, "rect": _Rect(0, 0, 100, 60)}
    out = detect_arrowheads([dr])
    assert len(out) == 1
    assert abs(out[0]["tip"][0] - 50.0) < 0.01


def test_dot_and_tick_terminators():
    dot = {"items": [("c", _Pt(0, 1.5), _Pt(0, 0), _Pt(3, 0), _Pt(3, 1.5)),
                     ("c", _Pt(3, 1.5), _Pt(3, 3), _Pt(0, 3), _Pt(0, 1.5))],
           "fill": (0.0, 0.0, 0.0), "color": None, "width": 0,
           "rect": _Rect(0, 0, 3, 3)}
    out = detect_arrowheads([dot])
    assert out and out[0]["kind"] == "dot"
    ticks = detect_tick_terminators([(0, 0, 6, 6), (0, 0, 20, 0), (0, 0, 0, 20)])
    assert len(ticks) == 1 and ticks[0]["kind"] == "tick"


def test_opposite_arrowheads_sharing_tip_both_kept():
    # Adjacent dimensions share an extension line: two arrowheads at the
    # same tip pointing opposite ways are both real; dedup must not merge.
    def _tri(tip, base_x):
        pts = [tip, (base_x, tip[1] - 1.5), (base_x, tip[1] + 1.5)]
        items = [("l", _Pt(*pts[i]), _Pt(*pts[(i + 1) % 3])) for i in range(3)]
        return {"items": items, "fill": (0.0, 0.0, 0.0), "color": (0.0, 0.0, 0.0),
                "width": 0.5, "rect": _Rect(min(tip[0], base_x), tip[1] - 1.5,
                                             max(tip[0], base_x), tip[1] + 1.5)}
    out = detect_arrowheads([_tri((50.0, 10.0), 41.0), _tri((50.0, 10.0), 59.0)])
    assert len(out) == 2
    assert out[0]["dir"][0] * out[1]["dir"][0] < 0
