"""Phase 11 unit_context: inch/mm/dual detection, never silently assume.

Synthetic cases + real-sheet checks against held-out HELD_04/07/08 and the
seen benchmark sheets (mm sheets must not flip to inch).
"""
import json
from pathlib import Path

import pytest

from app.services.unit_context import (
    build_clarification, convert_dim, detect_unit_context, parse_dim_value,
)

REPO = Path(__file__).resolve().parents[2]
HELDOUT = REPO / "benchmark" / "real" / "heldout-drawings"
SEEN = REPO / "benchmark" / "real"


def _pdf_pages(path):
    if not Path(path).exists():
        pytest.skip(f"drawing not present: {path}")
    fitz = pytest.importorskip("fitz")
    doc = fitz.open(str(path))
    return [p.get_text() for p in doc]


# ---- synthetic: declarations -------------------------------------------

@pytest.mark.parametrize("text,unit", [
    ("DIMENSIONS ARE IN INCHES", "in"),
    ("UNLESS OTHERWISE SPECIFIED DIMENSIONS ARE IN MILLIMETRES", "mm"),
    ("UNITS: INCH", "in"),
    ("UNITS MM", "mm"),
    ("Dimensions (inch)", "in"),
    ("Dimensions (mm)", "mm"),
    ("ALL DIMS IN INCHES", "in"),
    ("Dimensions in Inches", "in"),
])
def test_declarations(text, unit):
    r = detect_unit_context([text])
    assert r["unit"] == unit and r["confidence"] >= 0.75
    assert r["explicit"] and r["clarification"] is None
    assert r["factor_to_mm"] == (25.4 if unit == "in" else 1.0)


def test_declaration_split_across_text_spans():
    r = detect_unit_context(["DIMENSIONS ARE IN", "INCHES", "TOLERANCES ARE:"])
    assert r["unit"] == "in"


def test_conflicting_declarations_need_clarification():
    r = detect_unit_context(["DIMENSIONS ARE IN INCHES", "DIMENSIONS ARE IN MM"])
    assert r["unit"] is None and r["clarification"]["blocking"]
    assert {o["unit"] for o in r["clarification"]["options"]} == {"mm", "in"}


# ---- synthetic: dual dimensions ----------------------------------------

def test_dual_mm_primary():
    r = detect_unit_context(["50.8 [2.00]", "25.4 [1.00]", "Ø12.7 [0.50]"])
    assert r["unit"] == "mm" and r["dual"] and r["secondary_unit"] == "in"


def test_dual_inch_primary():
    r = detect_unit_context(["2.00 [50.8]", "1.00 [25.4]"])
    assert r["unit"] == "in" and r["dual"] and r["secondary_unit"] == "mm"
    assert r["factor_to_mm"] == 25.4


def test_dual_with_suffixes_and_rounding():
    r = detect_unit_context(["50.80 mm [2.000 in]", "33.3 [1.31]"])
    assert r["unit"] == "mm" and r["dual"]


def test_dual_ratio_mismatch_not_trusted():
    r = detect_unit_context(["50.8 mm [3.00 in]"])
    assert r["unit"] is None and r["dual"]
    assert any(e["kind"] == "dual_ratio_mismatch" for e in r["evidence"])
    assert r["clarification"] is not None


def test_unvalidated_bracket_is_not_dual():
    # e.g. reference/tolerance brackets whose ratio is not 25.4
    r = detect_unit_context(["50 [2]", "120 [4]"])
    assert not r["dual"] and r["unit"] is None


# ---- synthetic: fractions, suffixes, threads ----------------------------

def test_inch_fractions():
    r = detect_unit_context(["3-1/4", "1/2", "7/8 THRU"])
    assert r["unit"] == "in"


def test_fraction_thread_and_unc():
    r = detect_unit_context(["5/16-18 UNC-2B THRU"])
    assert r["unit"] == "in"


def test_dates_and_scales_are_not_fractions():
    r = detect_unit_context(["08/20/10", "SCALE 1:2", "SHEET 1 OF 1"])
    assert r["unit"] is None


def test_inch_suffixes():
    assert detect_unit_context(['2.500"', "1.25 IN"])["unit"] == "in"
    assert detect_unit_context(["2.5 inch dia"])["unit"] == "in"


def test_mm_suffixes_and_metric_thread():
    assert detect_unit_context(["50 mm", "M6 x 1.0 THRU"])["unit"] == "mm"


def test_asme_tolerance_block_supports_inch():
    r = detect_unit_context([
        "FRACTIONS DECIMAL ANGLES", ".XX ±.01", ".XXX ±.005", "1/8"])
    assert r["unit"] == "in"


# ---- synthetic: never silently assume -----------------------------------

def test_value_range_alone_never_decides():
    for dims in ([0.5, 1.25, 3.5, 6.0], [50, 120, 80, 200]):
        r = detect_unit_context([], dims)
        assert r["unit"] is None and r["confidence"] < 0.75
        assert r["clarification"]["type"] == "unit_clarification"


def test_no_evidence_needs_clarification():
    r = detect_unit_context(["TOP VIEW", "Ø40 THRU"], [40, 100, 76])
    assert r["unit"] is None and r["factor_to_mm"] is None


def test_standalone_nav_tokens_do_not_decide():
    r = detect_unit_context(["inch", "mm"])
    assert r["unit"] is None


def test_dims_as_dicts_and_strings():
    r = detect_unit_context([], [{"raw_text": '2.00"', "value_raw": 2.0},
                                 {"raw_text": '1.50"', "value_raw": 1.5}])
    assert r["unit"] == "in"


# ---- convert_dim / parse_dim_value --------------------------------------

def test_convert_dim_provenance():
    c = convert_dim(2.0, "in")
    assert c["value_mm"] == pytest.approx(50.8) and c["factor"] == 25.4
    assert "25.4" in c["provenance"] and c["from_unit"] == "in"
    assert convert_dim("3-1/4", "inch")["value_mm"] == pytest.approx(82.55)
    assert convert_dim(50.8, "mm", "in")["value"] == pytest.approx(2.0)
    assert convert_dim(10, "mm")["factor"] == 1.0


def test_convert_dim_refuses_unknown_unit():
    with pytest.raises(ValueError):
        convert_dim(10, None)
    with pytest.raises(ValueError):
        convert_dim(10, "furlongs")


def test_parse_dim_value():
    assert parse_dim_value("3-1/4") == 3.25
    assert parse_dim_value("3 1/4") == 3.25
    assert parse_dim_value("1/2\"") == 0.5
    assert parse_dim_value(".375") == 0.375
    assert parse_dim_value("14,0") == 14.0
    assert parse_dim_value("50.8 [2.00]") == 50.8
    assert parse_dim_value("Ø40 THRU") is None or parse_dim_value("Ø40") == 40


def test_build_clarification_shape():
    ctx = detect_unit_context([])
    c = build_clarification(ctx)
    assert c["blocking"] and len(c["options"]) == 2 and c["question"]


# ---- real sheets ---------------------------------------------------------

def _heldout(idx):
    if not (HELDOUT / "manifest.json").exists():
        pytest.skip("heldout drawings not present")
    manifest = json.loads((HELDOUT / "manifest.json").read_text())
    return _pdf_pages(HELDOUT / manifest[idx]["file"])


def test_held07_jlab_roller_is_inch():
    r = detect_unit_context(_heldout(6))
    assert r["unit"] == "in" and r["confidence"] >= 0.9


def test_held08_jlab_brackets_is_inch():
    pages = _heldout(7)
    assert detect_unit_context(pages)["unit"] == "in"
    # Declaration lives on sheet 1; sheet 2 alone has no unit evidence and
    # must ask, not assume mm.
    assert detect_unit_context([pages[0]])["unit"] == "in"
    assert detect_unit_context([pages[1]])["unit"] is None


def test_held04_igus_mixed_catalog_per_page():
    pages = _heldout(3)
    # Whole 12-page catalog alternates inch/mm product pages: no single
    # unit may be bound for the document.
    whole = detect_unit_context(pages)
    assert whole["unit"] is None and whole["clarification"] is not None
    # Per page, the inch pages resolve inch and mm pages resolve mm.
    inch_pages = [p for p in pages if "Dimensions (inch)" in p]
    mm_pages = [p for p in pages if "Dimensions (mm)" in p]
    assert len(inch_pages) >= 2 and len(mm_pages) >= 2
    for p in inch_pages:
        assert detect_unit_context([p])["unit"] == "in"
    for p in mm_pages:
        assert detect_unit_context([p])["unit"] == "mm"


def test_seen_mm_sheets_do_not_flip_to_inch():
    manifest = json.loads((SEEN / "manifest.json").read_text())
    if not all((SEEN / d["file"]).exists() for d in manifest["drawings"]
               if d["format"] == "vector_pdf" and d["units"] == "mm"
               and d["id"] != "REAL_18"):
        pytest.skip("seen drawings not present")
    checked = flipped = 0
    for d in manifest["drawings"]:
        if d["format"] != "vector_pdf" or d["units"] != "mm":
            continue
        if d["id"] == "REAL_18":
            continue  # manifest says mm; sheet itself declares INCHES (see below)
        r = detect_unit_context(_pdf_pages(SEEN / d["file"]))
        checked += 1
        flipped += r["unit"] == "in"
        assert r["unit"] in ("mm", None), (d["id"], r)
    assert checked >= 15 and flipped == 0


def test_real18_sheet_declares_inches_despite_manifest_mm():
    manifest = json.loads((SEEN / "manifest.json").read_text())
    d = next(x for x in manifest["drawings"] if x["id"] == "REAL_18")
    r = detect_unit_context(_pdf_pages(SEEN / d["file"]))
    assert r["unit"] == "in"  # "DIMENSIONS ARE IN INCHES" on the sheet


def test_seen_inch_sheet_detected():
    manifest = json.loads((SEEN / "manifest.json").read_text())
    d = next(x for x in manifest["drawings"] if x["id"] == "REAL_20")
    assert detect_unit_context(_pdf_pages(SEEN / d["file"]))["unit"] == "in"
