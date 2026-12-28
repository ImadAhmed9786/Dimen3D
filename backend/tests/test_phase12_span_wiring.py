"""Phase 12 round 2 worker E: bound dimension spans wired into multiview.

Covers label-to-dimension-line binding (inside/outside arrows), ordinate
datum dims, dedupe-merge into extracted_dims, title/notes seed guard
(the 303 mm seed), and end-to-end envelope/thickness tagging through
analyze_multiview with sheet-segmenter view hints.
"""
from __future__ import annotations

from app.services.blind_reconstructor import (
    _bind_label_to_dim_line,
    _guard_title_seed_dims,
    _merge_bound_dims,
    _ordinate_bound_dims,
    _vector_bound_dims,
)
from app.services.multiview_engine import analyze_multiview


def _seg(axis, coord, lo, hi):
    return (axis, float(coord), float(lo), float(hi))


def test_bind_inside_arrows_outer_tips():
    # H dim line y=90 split by text gap, extension lines at x=100/400.
    segs = [_seg("H", 90, 100, 230), _seg("H", 90, 270, 400),
            _seg("V", 100, 80, 115), _seg("V", 400, 80, 115)]
    hit = _bind_label_to_dim_line((235, 78, 265, 89, "60.0mm"), segs)
    assert hit["axis"] == "H" and hit["tips"] == (100.0, 400.0)
    assert hit["confidence"] >= 0.9


def test_bind_outside_arrows_inner_tips():
    # Short feature: tails overshoot, extension lines at inner endpoints.
    segs = [_seg("V", 90, 382, 400), _seg("V", 90, 440, 458),
            _seg("H", 400, 80, 130), _seg("H", 440, 80, 130)]
    hit = _bind_label_to_dim_line((60, 414, 88, 425, "8.0mm"), segs)
    assert hit["axis"] == "V" and hit["tips"] == (400.0, 440.0)


def test_bind_rejects_unflanked_label():
    segs = [_seg("V", 233, 401, 476)]  # lone centerline, no flanking pair
    assert _bind_label_to_dim_line((218, 491, 249, 502, "19.1mm"), segs) is None


def test_merge_bound_dims_dedupes_and_attaches():
    dims = [{"kind": "unknown", "value": 60.0, "unit": "mm",
             "raw_text": "60.0mm", "confidence": 0.92}]
    bound = [
        {"value": 60.0, "unit": "mm", "raw_text": "60.0mm", "axis": "H",
         "view_type": "top", "span_px": 600.0, "source": "vector_dim_line"},
        # Same line re-parsed: must not duplicate.
        {"value": 60.0, "unit": "mm", "raw_text": "60.0mm", "axis": "H",
         "view_type": "top", "span_px": 600.0, "source": "vector_dim_line"},
        # New ordinate dim with no text-dim counterpart: appended.
        {"value": 117.0, "unit": "mm", "raw_text": "117.00", "axis": "H",
         "view_type": "top", "span_px": 498.0, "source": "vector_ordinate_dim"},
    ]
    assert _merge_bound_dims(dims, bound) == 2
    assert len(dims) == 2
    assert dims[0]["span_px"] == 600.0 and dims[0]["view_type"] == "top"
    assert dims[1]["raw_text"] == "117.00" and dims[1]["span_px"] == 498.0


def test_guard_title_seed_dims():
    notes = [{"kind": "general_notes", "bbox": [500, 350, 792, 612]}]
    texts = [{"text": "(303)", "x": 645, "y": 480},
             {"text": "250-8218", "x": 668, "y": 480},
             {"text": "2022", "x": 551, "y": 584},
             {"text": "(.08\")", "x": 684, "y": 392},
             {"text": "50.8mm", "x": 520, "y": 446}]
    dims = [
        {"kind": "unknown", "value": 303.0, "unit": "mm", "raw_text": "(303)",
         "confidence": 0.88, "is_reference": True},
        {"kind": "unknown", "value": 4234.0, "unit": "mm", "raw_text": "250-8218",
         "confidence": 0.90, "tolerance": "250–8218"},
        {"kind": "unknown", "value": 2022.0, "unit": "mm", "raw_text": "2022",
         "confidence": 0.88},
        # Explicit-unit spec in notes is real: never guarded.
        {"kind": "unknown", "value": 0.08, "unit": "in", "raw_text": "(.08\")",
         "confidence": 0.92},
        {"kind": "unknown", "value": 50.8, "unit": "mm", "raw_text": "50.8mm",
         "confidence": 0.92, "span_px": 288.0},
    ]
    guarded = _guard_title_seed_dims(dims, texts, notes)
    assert guarded == ["(303)", "250-8218", "2022"]
    assert all(d["confidence"] <= 0.40 for d in dims[:3])
    assert dims[3]["confidence"] == 0.92 and dims[4]["confidence"] == 0.92


def _ordinate_sheet():
    words = []
    for v in range(0, 51, 10):  # V column, datum 0 at view bottom y=300
        cy = 300 - 4 * v
        words.append((150.0, cy - 5, 180.0, cy + 5, f"{v:.2f}"))
    for v in range(0, 76, 15):  # H row, datum 0 at view left x=200
        cx = 200 + 4 * v
        words.append((cx - 12, 320.0, cx + 12, 331.0, f"{v:.2f}"))
    return {
        "page_width_pt": 800.0, "page_height_pt": 600.0, "units": "mm",
        "excluded_boxes": [], "words": words,
        "views": [{"view_type": "top", "bbox": [200, 100, 500, 300],
                   "w": 300.0, "h": 200.0}],
    }


def test_ordinate_bound_dims():
    bound = _ordinate_bound_dims(_ordinate_sheet(), zoom=2.0, default_unit="mm")
    by_value = {(b["axis"], b["value"]): b for b in bound}
    assert by_value[("V", 50.0)]["span_px"] == 400.0  # 200pt datum offset
    assert by_value[("H", 75.0)]["span_px"] == 600.0
    assert all(b["view_type"] == "top" for b in bound)
    assert all(b["source"] == "vector_ordinate_dim" for b in bound)


def test_ordinate_rejects_table_without_datum_at_view_edge():
    sheet = _ordinate_sheet()
    sheet["views"] = [{"view_type": "top", "bbox": [200, 100, 500, 280],
                       "w": 300.0, "h": 180.0}]  # datum no longer at edge
    assert _ordinate_bound_dims(sheet, zoom=2.0, default_unit="mm") == [
        b for b in _ordinate_bound_dims(sheet, zoom=2.0, default_unit="mm")
        if b["axis"] == "H"]


def _synthetic_sheet_and_prep():
    # Top view 300x200pt, front view 300x40pt; scale 0.2 mm/pt.
    sheet = {
        "page_width_pt": 800.0, "page_height_pt": 600.0, "units": "mm",
        "excluded_boxes": [], "thin_segs": [],
        "words": [(235, 78, 265, 89, "60.0mm"),      # H, top length
                  (60, 190, 88, 201, "40.0mm"),      # V, top width
                  (60, 414, 88, 425, "8.0mm")],      # V, front thickness
        "views": [
            {"view_type": "top", "bbox": [100, 100, 400, 300], "w": 300.0, "h": 200.0},
            {"view_type": "front", "bbox": [100, 400, 400, 440], "w": 300.0, "h": 40.0},
        ],
    }
    pt_segs = [
        (100, 90, 230, 90), (270, 90, 400, 90),      # 60mm dim line
        (100, 80, 100, 115), (400, 80, 400, 115),    # extension lines
        (90, 100, 90, 190), (90, 210, 90, 300),      # 40mm dim line
        (80, 100, 115, 100), (80, 300, 115, 300),
        (90, 382, 90, 400), (90, 440, 90, 458),      # 8mm outside arrows
        (80, 400, 130, 400), (80, 440, 130, 440),
    ]
    prep = {"pdf_vector_lines": [
        {"x1": x1 * 2, "y1": y1 * 2, "x2": x2 * 2, "y2": y2 * 2}
        for x1, y1, x2, y2 in pt_segs],
        "pdf_vector_rects": []}
    return sheet, prep


def test_vector_bound_dims_tag_envelope_and_thickness():
    sheet, prep = _synthetic_sheet_and_prep()
    parsed = {"linear_dims": [{
        "value_mm": 60.0, "raw_text": "60.0mm", "axis": "H",
        "view_type": "top", "measured_span_pt": 300.0,
        "tip1": [100, 90], "tip2": [400, 90]}]}
    bound, hints = _vector_bound_dims(prep, sheet, parsed, 2.0, "mm", [])
    assert hints and {h["view_type"] for h in hints} == {"top", "front"}
    dims = [{"kind": "unknown", "value": v, "unit": "mm",
             "raw_text": f"{v:.1f}mm", "confidence": 0.92}
            for v in (60.0, 40.0, 8.0)]
    _merge_bound_dims(dims, bound)
    assert len(dims) == 3  # parsed + label binding deduped, none duplicated
    assert all(d.get("span_px") for d in dims)
    geometry = {"source_type": "pdf", "texts": [], "circles": [],
                "counts": {"lines": 100}, "bbox": None, "view_regions": [],
                "detected_views_hint": hints,
                "image_width_px": 1600, "image_height_px": 1200}
    mv = analyze_multiview(geometry, dims)
    tags = mv["envelope_tagging"]["tags"]
    assert tags["length"]["value_mm"] == 60.0
    assert tags["width"]["value_mm"] == 40.0
    assert tags["height"]["value_mm"] == 8.0
    assert tags["height"]["provenance"] == "bound_span_vs_view_extent"
    assert not any("thickness" in m.lower() and "not explicitly tagged" in m
                   for m in mv["missing_info"])
    sp = mv["suggested_parameters"]
    assert (sp["length"], sp["width"], sp["height"]) == (60.0, 40.0, 8.0)
