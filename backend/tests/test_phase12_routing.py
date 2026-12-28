"""Phase 12 worker A — vector-vs-raster sheet routing.

A sheet with extractable vector views + dimension labels must never enter
raster multi-part isolation just because an isometric render (or full-page
background) image is embedded; genuine raster scans must still get raster
isolation. Criteria are generic counts only: vector primitives, extractable
dim labels, image coverage ratio. Synthetic fixtures only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.blind_reconstructor import _sheet_routing_evidence

fitz = pytest.importorskip("fitz")

DIMS = ["25.0mm", "12.5", "⌀6.0", "R4.0", "40", "9.5mm", "60°"]


def _pdf(tmp_path, name, image_rect=None):
    """One-page PDF, optionally with an embedded image over image_rect."""
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    if image_rect is not None:
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 40))
        pix.clear_with(200)
        page.insert_image(fitz.Rect(*image_rect), pixmap=pix)
    path = tmp_path / name
    doc.save(str(path))
    doc.close()
    return path


def _prep(primitives, dim_labels):
    return {
        "pdf_vector_lines": [object()] * primitives,
        "pdf_vector_rects": [],
        "pdf_vector_circles": [],
        "texts": [{"text": t} for t in DIMS[:dim_labels]],
    }


def test_strong_vector_sheet_authoritative_despite_full_page_image(tmp_path):
    # Iso render / background image covering the whole page must not veto
    # dense vector geometry + extractable dimension labels.
    path = _pdf(tmp_path, "sheet.pdf", image_rect=(0, 0, 600, 400))
    ev = _sheet_routing_evidence(_prep(800, 7), path)
    assert ev["image_coverage_ratio"] == pytest.approx(1.0, abs=0.01)
    assert ev["vector_authoritative"] is True
    assert ev["tier"] == "strong"


def test_moderate_vector_sheet_gated_by_image_coverage(tmp_path):
    small = _pdf(tmp_path, "small_img.pdf", image_rect=(450, 20, 580, 120))
    ev = _sheet_routing_evidence(_prep(40, 6), small)
    assert ev["image_coverage_ratio"] < 0.5
    assert ev["vector_authoritative"] is True
    assert ev["tier"] == "moderate"

    # Same sparse vector content, but the image dominates the page: this is
    # a scan with a vector border/title block, so raster isolation stays.
    big = _pdf(tmp_path, "big_img.pdf", image_rect=(0, 0, 600, 400))
    ev = _sheet_routing_evidence(_prep(40, 6), big)
    assert ev["vector_authoritative"] is False
    assert ev["tier"] == "raster"


def test_genuine_raster_scan_stays_raster(tmp_path):
    path = _pdf(tmp_path, "scan.pdf", image_rect=(30, 20, 570, 380))
    ev = _sheet_routing_evidence(_prep(0, 1), path)
    assert ev["vector_authoritative"] is False
    assert ev["tier"] == "raster"


def test_vector_geometry_without_dim_labels_stays_raster(tmp_path):
    # Dense paths but no extractable dimension text (e.g. outlined glyphs or
    # a vector illustration): not enough to trust the vector sheet alone.
    path = _pdf(tmp_path, "nodims.pdf", image_rect=(450, 20, 580, 120))
    ev = _sheet_routing_evidence(_prep(2000, 2), path)
    assert ev["vector_authoritative"] is False


def test_dim_labels_without_vector_geometry_stays_raster(tmp_path):
    # OCR/text layer over a scan: labels alone do not make it vector.
    path = _pdf(tmp_path, "textlayer.pdf", image_rect=(0, 0, 600, 400))
    ev = _sheet_routing_evidence(_prep(3, 7), path)
    assert ev["vector_authoritative"] is False


def test_routing_ignores_filename(tmp_path):
    a = _pdf(tmp_path, "vendor_a_part.pdf", image_rect=(0, 0, 600, 400))
    b = _pdf(tmp_path, "totally_different_name.pdf", image_rect=(0, 0, 600, 400))
    assert _sheet_routing_evidence(_prep(800, 7), a) == _sheet_routing_evidence(
        _prep(800, 7), b
    )
