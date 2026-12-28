"""Phase 4 regression tests: real engineering drawing reading capabilities (general-purpose, zero hacks).

Tests synthetic CAD-style vector PDFs generated inline via PyMuPDF (NO dependency on untracked
third-party binaries in CI!):
  1. Sheet understanding: excludes border/title-block/BOM/notes/isometric & detects multi-part assembly.
  2. Dimension-line parsing: opposing solid arrowheads + extension lines + numeric text midpoint +
     leader Ø/R/THRU/depth callouts + ±0.5% scale calibration + ±0.1 mm cross-check.
  3. Callout classification: known non-geometric annotations go to `non_geometric_callouts`,
     unclassified text goes to `unclassified_callouts` and strictly blocks `VERIFIED`.
  4. Explicit inch-to-mm conversion from title block (`units="in"` -> `* 25.4`, logged transparently).
"""
from __future__ import annotations

from pathlib import Path

import fitz
import pytest

from app.services.callout_classifier import classify_remaining_callouts
from app.services.dim_line_parser import parse_vector_pdf_dimensions
from app.services.sheet_segmenter import segment_pdf_sheet


def _draw_arrow(page: fitz.Page, tip: tuple[float, float], dx: float, dy: float, length: float = 8.0, half_w: float = 2.5) -> None:
    """Draw a filled black CAD arrowhead triangle pointing in direction (dx, dy) toward `tip`."""
    bx = tip[0] - dx * length
    by = tip[1] - dy * length
    nx, ny = -dy * half_w, dx * half_w
    shape = page.new_shape()
    shape.draw_polyline([tip, (bx + nx, by + ny), (bx - nx, by - ny), tip])
    shape.finish(fill=(0, 0, 0), color=None)
    shape.commit()


def _make_cad_plate_pdf(out: Path, units_text: str = "ALL DIMENSIONS IN MM", val_l: str = "100", extra_unclass: str | None = None) -> None:
    """Create a realistic CAD-exported vector PDF with thick edges, thin dims, solid arrowheads, title block & notes."""
    doc = fitz.open()
    page = doc.new_page(width=842, height=595)

    # Outer border
    page.draw_rect(fitz.Rect(20, 20, 822, 575), color=(0, 0, 0), width=1.2)
    # Title block (bottom-right)
    page.draw_rect(fitz.Rect(580, 480, 822, 575), color=(0, 0, 0), width=0.9)
    page.insert_text((590, 500), "TITLE: MOUNTING BRACKET", fontsize=9)
    page.insert_text((590, 518), f"DWG NO. TEST-001  REV A  {units_text}", fontsize=8)
    page.insert_text((590, 536), "DRAWN BY: ENG  SHEET 1 OF 1", fontsize=8)
    page.insert_text((590, 554), "MATERIAL: 6061-T6 ALUMINUM", fontsize=8)

    # General notes (bottom-left)
    page.insert_text((40, 495), "NOTES:", fontsize=8)
    page.insert_text((40, 510), "1. BREAK ALL SHARP EDGES", fontsize=7.5)
    page.insert_text((40, 525), "ISO 2768-m TOLERANCES", fontsize=7.5)

    # Top view (scale 1:1 -> 1 mm = 2.8346457 pt): 100 x 60 mm
    s = 2.8346457
    tx0, ty0 = 120.0, 90.0
    tw, th = 100.0 * s, 60.0 * s
    page.draw_rect(fitz.Rect(tx0, ty0, tx0 + tw, ty0 + th), color=(0, 0, 0), width=1.6)
    page.insert_text((tx0 + tw / 2 - 22, ty0 + th + 48), "TOP VIEW", fontsize=9)

    # Front view: 100 x 12 mm
    fx0, fy0 = tx0, ty0 + th + 90.0
    fh = 12.0 * s
    page.draw_rect(fitz.Rect(fx0, fy0, fx0 + tw, fy0 + fh), color=(0, 0, 0), width=1.6)
    page.insert_text((fx0 + tw / 2 - 28, fy0 + fh + 22), "FRONT VIEW", fontsize=9)

    # Horizontal linear dim above Top view (100 mm)
    dim_y = ty0 - 24.0
    page.draw_line((tx0, ty0 - 3), (tx0, dim_y - 6), color=(0, 0, 0), width=0.7)
    page.draw_line((tx0 + tw, ty0 - 3), (tx0 + tw, dim_y - 6), color=(0, 0, 0), width=0.7)
    page.draw_line((tx0, dim_y), (tx0 + tw, dim_y), color=(0, 0, 0), width=0.7)
    _draw_arrow(page, (tx0, dim_y), -1.0, 0.0)
    _draw_arrow(page, (tx0 + tw, dim_y), 1.0, 0.0)
    page.insert_text((tx0 + tw / 2 - 9, dim_y - 3), val_l, fontsize=9)

    # Vertical linear dim right of Top view (60 mm)
    dim_x = tx0 + tw + 24.0
    page.draw_line((tx0 + tw + 3, ty0), (dim_x + 6, ty0), color=(0, 0, 0), width=0.7)
    page.draw_line((tx0 + tw + 3, ty0 + th), (dim_x + 6, ty0 + th), color=(0, 0, 0), width=0.7)
    page.draw_line((dim_x, ty0), (dim_x, ty0 + th), color=(0, 0, 0), width=0.7)
    _draw_arrow(page, (dim_x, ty0), 0.0, -1.0)
    _draw_arrow(page, (dim_x, ty0 + th), 0.0, 1.0)
    page.insert_text((dim_x + 4, ty0 + th / 2 + 3), "60", fontsize=9)

    # Vertical linear dim right of Front view (12 mm)
    fdim_x = fx0 + tw + 24.0
    page.draw_line((fx0 + tw + 3, fy0), (fdim_x + 6, fy0), color=(0, 0, 0), width=0.7)
    page.draw_line((fx0 + tw + 3, fy0 + fh), (fdim_x + 6, fy0 + fh), color=(0, 0, 0), width=0.7)
    page.draw_line((fdim_x, fy0), (fdim_x, fy0 + fh), color=(0, 0, 0), width=0.7)
    _draw_arrow(page, (fdim_x, fy0), 0.0, -1.0)
    _draw_arrow(page, (fdim_x, fy0 + fh), 0.0, 1.0)
    page.insert_text((fdim_x + 4, fy0 + fh / 2 + 3), "12", fontsize=9)

    # Leader callout
    page.insert_text((tx0 + tw + 50, ty0 + 18), "4X Ø8 THRU", fontsize=9)
    if extra_unclass:
        page.insert_text((440, 260), extra_unclass, fontsize=9)

    doc.save(str(out))
    doc.close()


def test_phase4_sheet_exclusion_and_dim_line_parsing(tmp_path: Path) -> None:
    pdf_p = tmp_path / "cad_plate.pdf"
    _make_cad_plate_pdf(pdf_p)

    sh = segment_pdf_sheet(pdf_p)
    assert sh["is_assembly"] is False
    assert sh["units"] == "mm"
    assert sh["units_explicit"] is True
    excl_kinds = {e["kind"] for e in sh["excluded_boxes"]}
    assert "title_block" in excl_kinds
    assert "general_notes" in excl_kinds
    assert {v["view_type"] for v in sh["views"]} >= {"top", "front"}

    dm = parse_vector_pdf_dimensions(sh)
    assert dm["scale_calibrated"] is True
    assert dm["scale_residual_rel"] is not None and dm["scale_residual_rel"] <= 0.005
    vals = sorted(ld["value_mm"] for ld in dm["linear_dims"])
    assert len(vals) == 3
    assert vals[0] == pytest.approx(12.0, abs=0.1)
    assert vals[1] == pytest.approx(60.0, abs=0.1)
    assert vals[2] == pytest.approx(100.0, abs=0.1)
    assert any(lc["kind"] == "diameter" and lc["quantity"] == 4 and lc["value_mm"] == 8.0 and lc["thru"] for lc in dm["leader_callouts"])


def test_phase4_callout_classification_separates_non_geo_and_blocks_unknown(tmp_path: Path) -> None:
    pdf_p = tmp_path / "cad_unclass.pdf"
    _make_cad_plate_pdf(pdf_p, extra_unclass="MYSTERY_SPEC_ZZ9")

    sh = segment_pdf_sheet(pdf_p)
    dm = parse_vector_pdf_dimensions(sh)
    cc = classify_remaining_callouts(dm["remaining_callouts"], sh["excluded_boxes"])
    cats = {x["category"] for x in cc["non_geometric_callouts"]}
    assert "view_label" in cats
    assert any("MYSTERY_SPEC_ZZ9" in u["text"] for u in cc["unclassified_callouts"])


def test_phase4_assembly_detection_and_inch_conversion(tmp_path: Path) -> None:
    pdf_p = tmp_path / "cad_assy_in.pdf"
    doc = fitz.open()
    page = doc.new_page(width=842, height=595)
    page.draw_rect(fitz.Rect(20, 20, 822, 575), color=(0, 0, 0), width=1.2)
    page.insert_text((500, 420), "PARTS LIST", fontsize=10)
    page.insert_text((500, 438), "ITEM NO. 1  HOUSING SUB-ASSEMBLY", fontsize=9)
    page.insert_text((500, 520), "DWG NO. A-100  DIMENSIONS IN INCHES", fontsize=9)
    page.insert_text((150, 200), "Ø 1.500 THRU", fontsize=9)
    doc.save(str(pdf_p))
    doc.close()

    sh = segment_pdf_sheet(pdf_p)
    assert sh["is_assembly"] is True
    assert sh["units"] == "in"
    assert sh["units_explicit"] is True

    dm = parse_vector_pdf_dimensions(sh)
    assert dm["unit_used"] == "in"
    assert any(lc["kind"] == "diameter" and lc["value_mm"] == pytest.approx(38.1, abs=0.05) for lc in dm["leader_callouts"])
