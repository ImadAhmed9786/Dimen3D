"""Phase 14 round 3 worker J: dual-unit scale hook into vector path.

Catalog-crop sheets (tick/leader terminators, stacked dual-unit
labels) fail arrow-dim calibration; parse_vector_pdf_dimensions now
consensus-calibrates from segmenter dual_unit_dims (unchanged ±0.5%
gate) so vector builders run instead of returning None. Working
dimension-line calibration is untouched; a conflicting dual scale is
named, never silently adopted; circle-leader-only calibration may be
superseded by the stronger dual consensus (disclosed).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.dim_line_parser import parse_vector_pdf_dimensions

REPO = Path(__file__).resolve().parents[2]
FAIR2 = REPO / "benchmark" / "real" / "fair2-heldout-drawings" / "drawings"
FAIR1 = REPO / "benchmark" / "real" / "fair-heldout-drawings" / "drawings"


def _word(cx, cy, text, w=None, h=10.0):
    w = w if w is not None else max(12.0, len(text) * 6.0)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, text)


def _view(vt, x, y, w, h, circles=()):
    return {"view_type": vt, "bbox": [x, y, x + w, y + h],
            "w": float(w), "h": float(h), "cx": x + w / 2, "cy": y + h / 2,
            "segs": [(x, y, x + w, y), (x + w, y, x + w, y + h),
                     (x + w, y + h, x, y + h), (x, y + h, x, y)],
            "circles": list(circles)}


def _dual(mm, cx, cy):
    inch = round(mm / 25.4, 3)
    return {"mm": float(mm), "inch": inch, "primary": "mm",
            "form": "stacked", "raw": f'{mm:g}/{inch:g}"',
            "bbox": [cx - 14, cy - 11, cx + 14, cy + 11],
            "cx": cx, "cy": cy}


def _catalog_sheet(**kw):
    """Scale 1.2 mm/pt: front 50x100 pt = 60x120 mm, top 50x40 = 60x48,
    plus a 25 pt dimension line = 30 mm spacing. No arrowheads."""
    views = [_view("front", 100, 100, 50, 100),
             _view("top", 100, 230, 50, 40)]
    dual = [_dual(120, 80, 150), _dual(60, 125, 85),
            _dual(48, 80, 250), _dual(30, 125, 300)]
    words = []
    for d in dual:
        words.append(_word(d["cx"], d["cy"] - 6, f"{d['mm']:g}"))
        words.append(_word(d["cx"], d["cy"] + 6, f"{d['inch']:g}\""))
    sheet = {"arrowheads": [], "words": words, "views": views,
             "excluded_boxes": [], "units": "mm", "units_explicit": True,
             "thin_segs": [(100.0, 320.0, 125.0, 320.0)],
             "dual_unit_dims": dual}
    sheet.update(kw)
    return sheet


def test_dual_hook_calibrates_catalog_crop_and_binds_dims():
    res = parse_vector_pdf_dimensions(_catalog_sheet())
    assert res["scale_calibrated"] is True
    assert res["scale_basis"] == "dual_unit_dims_consensus"
    assert res["mm_per_pt"] == pytest.approx(1.2, rel=0.005)
    assert res["scale_residual_rel"] <= 0.005
    assert res["dual_unit_calibration"]["calibrated"] is True
    assert res["per_view_scale"]["front"]["calibrated"] is True
    assert res["primary_view_type"] in ("front", "top")
    bound = {d["value_mm"]: d for d in res["linear_dims"]
             if d.get("source") == "dual_unit_span"}
    assert {120.0, 60.0, 48.0, 30.0} <= set(bound)
    assert bound[120.0]["axis"] == "V"
    assert bound[30.0]["match_kind"] == "dim_line"
    assert all(d["tip1"] and d["tip2"] for d in bound.values())
    # Synthesized labels are consumed, not left as bound echoes.
    remaining = [c["text"] for c in res["remaining_callouts"]]
    assert "120" not in remaining and "60" not in remaining


def test_arrow_calibration_untouched_by_dual_hook():
    arrows = [{"tip": [20, 50], "dir": [-1.0, 0.0]},
              {"tip": [120, 50], "dir": [1.0, 0.0]},
              {"tip": [20, 110], "dir": [-1.0, 0.0]},
              {"tip": [100, 110], "dir": [1.0, 0.0]}]
    words = [_word(70, 42, "50"), _word(60, 102, "40")]
    sheet = _catalog_sheet(arrowheads=arrows, words=words)
    res = parse_vector_pdf_dimensions(sheet)
    assert res["scale_calibrated"] is True
    assert res["scale_basis"] == "dimension_lines"
    assert res["mm_per_pt"] == pytest.approx(0.5, rel=0.005)
    assert res["dual_unit_calibration"] is None
    assert not any(d.get("source") == "dual_unit_span"
                   for d in res["linear_dims"])


def test_conflicting_dual_scale_named_not_adopted():
    # One arrow dim (scale 0.5, insufficient evidence alone) vs dual
    # consensus at 1.2: conflict is a precise clarification, scale
    # stays uncalibrated.
    arrows = [{"tip": [100, 90], "dir": [-1.0, 0.0]},
              {"tip": [200, 90], "dir": [1.0, 0.0]}]
    sheet = _catalog_sheet(arrowheads=arrows)
    sheet["words"] = sheet["words"] + [_word(150, 82, "50")]
    res = parse_vector_pdf_dimensions(sheet)
    assert res["scale_calibrated"] is False
    assert any("Dual-unit scale consensus" in m and "conflicts" in m
               for m in res["issues"])


def test_circle_only_scale_superseded_by_dual_consensus():
    circles = [{"cx": 125, "cy": 150, "diameter": 10.0, "radius": 5.0}] + [
        {"cx": 110 + 10 * i, "cy": 120, "diameter": 5.0, "radius": 2.5}
        for i in range(4)]
    sheet = _catalog_sheet()
    sheet["views"][0]["circles"] = circles
    sheet["words"] = sheet["words"] + [
        _word(180, 140, "Ø20", w=30), _word(180, 170, "4×Ø10", w=36)]
    res = parse_vector_pdf_dimensions(sheet)
    # Circle ratios imply 2.0 mm/pt; dual envelope consensus 1.2 wins.
    assert res["scale_basis"] == "dual_unit_dims_consensus"
    assert res["mm_per_pt"] == pytest.approx(1.2, rel=0.005)
    assert res["dual_unit_calibration"][
        "superseded_circle_scale_mm_per_pt"] == pytest.approx(2.0, rel=0.01)


def test_dual_leader_secondary_not_a_second_diameter():
    sheet = _catalog_sheet(dual_unit_dims=[], thin_segs=[])
    sheet["words"] = [_word(180, 140, "Ø37.6", w=36),
                      _word(180, 152, "Ø1.48", w=36)]
    res = parse_vector_pdf_dimensions(sheet)
    dias = [lc for lc in res["leader_callouts"] if lc["kind"] == "diameter"]
    assert len(dias) == 1
    assert dias[0]["value_mm"] == pytest.approx(37.6)
    assert dias[0]["secondary_value"] == pytest.approx(1.48)


# --- fair2 probes (skipped when drawings absent) ----------------------

def _fair2_parse(name):
    path = FAIR2 / name
    if not path.is_file():
        pytest.skip(f"{name} absent")
    from app.services.sheet_segmenter import segment_pdf_sheet
    sheet = segment_pdf_sheet(path)
    return path, parse_vector_pdf_dimensions(sheet, pdf_path=path)


@pytest.mark.parametrize("name,scale", [
    ("FAIR2_C05.pdf", 1.17855),   # 18 bracket 29x16.5x46.5 t=2
    ("FAIR2_C06.pdf", 1.202555),  # 19 bracket 43x40.9x79
    ("FAIR2_C07.pdf", 1.176235),  # 20 single-view plate 51.2x61
])
def test_fair2_dual_hook_scales(name, scale):
    _, res = _fair2_parse(name)
    assert res["scale_calibrated"] is True
    assert res["scale_basis"] == "dual_unit_dims_consensus"
    assert res["mm_per_pt"] == pytest.approx(scale, rel=0.005)
    assert res["scale_residual_rel"] <= 0.005


def test_fair2_18_builds_solid_instead_of_none():
    path, _ = _fair2_parse("FAIR2_C05.pdf")
    from app.services.vector_pdf_reconstructor import (
        reconstruct_cad_vector_pdf)
    res = reconstruct_cad_vector_pdf(
        path, prep={"preview_width_px": 1584, "preview_height_px": 1224})
    assert res is not None and res["spec"] is not None
    dims = sorted([res["spec"].length, res["spec"].width,
                   res["spec"].height])
    assert dims == pytest.approx([16.37, 29.0, 46.371], abs=0.2)
    assert not any("section-view scale" in m or "mounting foot" in m
                   for m in res["missing_info"])


def test_fair2_16_spacing_dims_bound_no_inch_leaders():
    # Torque arm: dual envelope bounds only one axis (anisotropic
    # catalog scale), so the circle-leader scale that snaps the
    # 68.5x119.2 envelope stands and spacing dims stay honest bound
    # blockers; bogus inch-secondary diameter leaders are deduped.
    path, res = _fair2_parse("FAIR2_C03.pdf")
    assert res["scale_calibrated"] is True
    assert res["scale_basis"] == "circle_leaders"
    assert res["dual_unit_calibration"]["calibrated"] is True
    assert res["dual_unit_calibration"][
        "circle_scale_kept_mm_per_pt"] == pytest.approx(
            res["mm_per_pt"], rel=0.001)
    leaders = [lc["raw_text"] for lc in res["leader_callouts"]]
    assert not any("0.413" in t or "0.335" in t for t in leaders)
    from app.services.vector_pdf_reconstructor import (
        reconstruct_cad_vector_pdf)
    rec = reconstruct_cad_vector_pdf(
        path, prep={"preview_width_px": 1584, "preview_height_px": 1224})
    assert rec["spec"] is not None
    assert rec["spec"].length == pytest.approx(68.5, abs=0.1)
    assert rec["spec"].width == pytest.approx(119.2, abs=0.1)


@pytest.mark.parametrize("name,needle", [
    # C06 now builds a solid at calibrated scale; precise blockers
    # are the unmodeled bound dims, not a generic hole-pattern ask.
    ("FAIR2_C06.pdf", "is not modeled within ±0.1 mm"),
    # C07 builds with placeholder; thickness question reworded.
    ("FAIR2_C07.pdf", "Plate thickness not determined"),
])
def test_fair2_no_spec_precise_question(name, needle):
    path = FAIR2 / name
    if not path.is_file():
        pytest.skip(f"{name} absent")
    from app.services.blind_reconstructor import analyze_drawing_blind
    ana = analyze_drawing_blind(
        drawing_path=path, file_extension=".pdf",
        conversion_id=f"scale_hook_{name}", units="mm",
        projection="third_angle", page_index=0, fast_ocr=False)
    joined = "\n".join(ana["missing_info"])
    assert needle in joined
    assert "No feature builder matched" not in joined
    assert "Only one segmented view" not in joined


def test_fair1_arrow_sheet_unchanged():
    path = FAIR1 / "FAIR_01_thorlabs_ap90rl_m.pdf"
    if not path.is_file():
        pytest.skip("fair1 drawing absent")
    from app.services.sheet_segmenter import segment_pdf_sheet
    sheet = segment_pdf_sheet(path)
    res = parse_vector_pdf_dimensions(sheet, pdf_path=path)
    assert res["scale_basis"] == "dimension_lines"
    assert res["dual_unit_calibration"] is None
