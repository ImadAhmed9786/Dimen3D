"""Phase 15 round 2 worker H — classification r2 + section/plate.

Generic mechanisms, gates unchanged, never guess:
  - catalog/accessory-table rows, delivery/stock length, mass and
    section-property specs, footer/address/status rows classify;
  - dimensional callouts bind with values preserved (mating thread,
    quantity-dash thread, P.C.D., quantity-for hardware with
    counterbore depth, phi diameters, thread pitch-length);
  - bare decimal labels bind ONLY with sheet unit-convention
    evidence (3-decimal inch format / metric annotations), never
    alone and never inside a dense table grid;
  - title-block initials classify only with title context;
  - word-diameter spec-table evidence ('54mm OD', label+value cell)
    locks section scale; corroborated diameter/axial pairs and a
    passed calibrated scale verify, ambiguous pairings do not.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.callout_classifier import classify_remaining_callouts
from app.services.multiview_engine import _descriptor_evidence
from app.services.section_geometry import extract_section_profile


def _classify(texts, unit=None):
    entries = [t if isinstance(t, dict) else {"text": t, "bbox": None}
               for t in texts]
    res = classify_remaining_callouts(entries, unit_context=unit)
    cats = {x["text"]: x["category"]
            for x in res["non_geometric_callouts"]}
    unclassified = [x["text"] for x in res["unclassified_callouts"]]
    bound = {(x.get("original_text") or x["text"]): x
             for x in res.get("bound_callouts") or []}
    return cats, unclassified, bound


# ---- catalog / accessory table -----------------------------------------

def test_accessory_table_rows_and_delivery_length():
    cats, unclassified, bound = _classify([
        "0.0.026.01 Cap 8 40x40, black",
        "0.0.627.16 Cap 8 40x40, grey similar to RAL 7042",
        "0.0.427.09 Cap 8 40x40 Zn, black",
        "Cap 8 D7, black",
        "1 pce., length 6000 mm",
        "1 pce.",
        "Fastening Set for Angle Bracket 8 160x160 M8",
    ])
    assert unclassified == []
    assert cats["0.0.026.01 Cap 8 40x40, black"] == "catalog_meta"
    # Stock length binds unresolved: it must clarify as cut length,
    # never be consumed as a modeled extent.
    delivery = bound["1 pce., length 6000 mm"]
    assert delivery["kind"] == "delivery_callout"
    assert delivery["value_mm"] is None
    assert delivery["length_mm"] == 6000.0
    assert delivery["quantity"] == 1


def test_mass_section_property_and_weight_specs():
    cats, unclassified, _ = _classify(
        ["1.79 kg/m", "6.64 cm2", "3.14 cm4", "1.1 kg", "1.704 LBS."])
    assert unclassified == []
    assert all(c == "spec_table_text" for c in cats.values())


def test_footer_address_status_rows():
    cats, unclassified, _ = _classify([
        "Friedenstrasse 107-109", "42699 Solingen, Germany",
        "+49 212 6580 0", "Solingen, 15 January 2019",
        "Status: 01.07.25", "RAL 9006",
    ])
    assert unclassified == []
    assert cats["Status: 01.07.25"] == "revision_table"
    assert cats["RAL 9006"] == "catalog_meta"


def test_article_row_with_bare_dimension_stays_blocking():
    # Residual bare value after the article code is not a size
    # designation: it stays unclassified.
    _, unclassified, _ = _classify(["0.0.026.01 Cap 8 37.5, black"])
    assert unclassified == ["0.0.026.01 Cap 8 37.5, black"]


# ---- dimensional binding ------------------------------------------------

def test_mating_thread_and_title_and_initials():
    cats, unclassified, bound = _classify([
        "M7x1 TO FIT HEATBREAK", "E3D Online - JR", "SM", "SM",
        "ALL DIMENSIONS IN MM", "Checked by", "Date", "1 / 1",
        "E3D-v6 1.75mm Universal HeatSink", "6.5",
    ])
    assert unclassified == []
    thread = bound["M7x1 TO FIT HEATBREAK"]
    assert thread["kind"] == "thread_callout"
    assert thread["value_mm"] == 7.0 and thread["pitch"] == 1.0
    assert "HEATBREAK" in thread["descriptor"]
    assert cats["SM"] == "title_block"
    assert cats["E3D-v6 1.75mm Universal HeatSink"] == "product_title"
    # Bare 6.5 binds in mm from sheet metric evidence, role open.
    assert bound["6.5"]["value_mm"] == 6.5
    assert bound["6.5"]["unit"] == "mm"


def test_bare_inch_dims_bind_with_inch_evidence():
    _, unclassified, bound = _classify([
        "4.480", "2.500", "1.704 LBS.", "3/8-24UNF-2B",
        "6 MM DIA. X 5/16 LG.",
    ])
    assert unclassified == []
    assert bound["4.480"]["value_mm"] == pytest.approx(4.480 * 25.4)
    assert bound["2.500"]["value_mm"] == pytest.approx(2.500 * 25.4)
    assert bound["4.480"]["unit"] == "in"


def test_bare_decimals_stay_blocking_without_sheet_evidence():
    _, unclassified, _ = _classify(
        ["455", "167", "10.40", "CA", "BZ", "112", "6.5", "0.8"],
        unit="mm")
    assert sorted(unclassified) == [
        "0.8", "10.40", "112", "167", "455", "6.5", "BZ", "CA"]


def test_bare_metric_dims_bind_with_metric_evidence():
    _, unclassified, bound = _classify(["3.5", "M2×0.4-5L", "φ20h9"])
    assert unclassified == []
    assert bound["3.5"]["value_mm"] == 3.5
    assert bound["M2×0.4-5L"]["length_mm"] == 5.0
    _, unclassified, bound = _classify(
        ["０．８", "１２ Dia h６", "M8 Socket-Head Cap Screw"])
    assert unclassified == []
    assert bound["０．８"]["value_mm"] == 0.8


def test_pcd_qty_thread_and_counterbore_hardware_bind():
    _, unclassified, bound = _classify([
        "8-M10×1.5", "P.C.D. 200", "P.C.D. 90", "P.C.D. 140",
        "4-For M10 Hex.Socket-Head Cap Screws (Counterbore Depth 11)",
        "4-For M12 Hex.Socket-Head Cap Screws (Counterbore Depth 13)",
        "φ230", "φ63H7",
        "・ Mouning holes are M10 and M12 sizes.",
    ])
    assert unclassified == []
    assert bound["8-M10×1.5"]["quantity"] == 8
    assert bound["8-M10×1.5"]["pitch"] == 1.5
    assert bound["P.C.D. 200"]["kind"] == "pcd_dimension"
    assert bound["P.C.D. 200"]["value_mm"] == 200.0
    hw = bound["4-For M10 Hex.Socket-Head Cap Screws "
               "(Counterbore Depth 11)"]
    assert hw["quantity"] == 4 and hw["value_mm"] == 10.0
    assert hw["counterbore_depth_mm"] == 11.0
    # Phi diameters take the sheet unit from metric evidence.
    assert bound["φ230"]["value_mm"] == 230.0
    assert bound["φ63H7"]["fit"] == "H7"


def test_pcd_small_value_unit_unresolved_without_context():
    _, unclassified, bound = _classify(["P.C.D. 3.5"])
    assert unclassified == []
    assert bound["P.C.D. 3.5"]["value_mm"] is None


def test_signed_tolerance_temp_and_long_codes():
    cats, unclassified, bound = _classify([
        "+0.050 mm / +0.012 mm",
        "-40°F to 350°F (-40°C to 176°C)",
        "634529221228", "2 ea", "8 or more",
    ])
    assert unclassified == []
    tol = bound["+0.050 mm / +0.012 mm"]
    assert tol["deviations"] == [0.05, 0.012]
    assert tol["value_mm"] is None
    assert cats["634529221228"] == "catalog_meta"


# ---- word-diameter evidence + section scale lock ------------------------

def test_word_diameter_descriptor_evidence():
    geometry = {"texts": [
        {"text": "Ruland collar, 54mm OD, 15mm Width"},
        {"text": "Outer Diameter (OD)"}, {"text": "54 mm"},
        {"text": "Bore (B)"}, {"text": "30 mm"},
        {"text": "Clearance Diameter (C) MAX"}, {"text": "59.2 mm"},
    ]}
    ev = _descriptor_evidence([], geometry, "mm")
    values = [d["value_mm"] for d in ev["diameters"]]
    assert values[0] == 54.0          # OD is the largest evidence
    assert 30.0 in values             # bore recorded
    assert 59.2 not in values         # clearance MAX excluded


def _draw_collar_section(path: Path) -> None:
    """Hatched collar section: span 75 px, OD 270 px (aspect 15/54),
    bore 120 px, axis y=250."""
    img = np.full((560, 420, 3), 255, dtype=np.uint8)

    def hatched(x0, y0, x1, y1):
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 0), 3)
        for d in range(-300, 600, 12):
            pts = [(px, y0 + (px - x0) - d) for px in range(x0, x1 + 1)
                   if y0 <= y0 + (px - x0) - d <= y1]
            if len(pts) >= 2:
                cv2.line(img, pts[0], pts[-1], (40, 40, 40), 1)

    hatched(150, 115, 225, 190)   # top wall: r_out 135, r_in 60
    hatched(150, 310, 225, 385)   # bottom wall
    cv2.line(img, (120, 250), (255, 250), (120, 120, 120), 1)
    cv2.imwrite(str(path), img)


_BOUNDS = {"x": 100, "y": 80, "w": 220, "h": 340}


def test_section_scale_locks_on_word_diameter_evidence(tmp_path):
    sheet = tmp_path / "collar.png"
    _draw_collar_section(sheet)
    dims = [
        {"value": 54.0, "kind": "unknown", "unit": "mm",
         "raw_text": "54mm OD", "confidence": 0.9},
        {"value": 30.0, "kind": "unknown", "unit": "mm",
         "raw_text": "30mm bore", "confidence": 0.9},
        {"value": 15.0, "kind": "unknown", "unit": "mm",
         "raw_text": "Width (W) 15", "confidence": 0.9},
        {"value": 50.0, "kind": "unknown", "unit": "mm",
         "raw_text": "Distance Across Flats (F) 50", "confidence": 0.9},
    ]
    sec = extract_section_profile(sheet, _BOUNDS, dims)
    assert sec is not None
    assert sec["scale_verified"] is True
    assert sec["scale_basis"] in (
        "corroborated_diameter_axial_pair", "explicit_outer_diameter")
    assert sec["outer_diameter_mm"] == pytest.approx(54.0, abs=1.0)
    assert not any("lock section-view scale" in m
                   for m in sec["missing_dimensions"])


def test_section_passed_calibrated_scale_verifies(tmp_path):
    sheet = tmp_path / "collar.png"
    _draw_collar_section(sheet)
    # Bore-only diameter evidence must not override a passed scale.
    dims = [{"value": 30.0, "kind": "diameter", "unit": "mm",
             "raw_text": "Bore Ø30", "confidence": 0.9}]
    sec = extract_section_profile(sheet, _BOUNDS, dims,
                                  scale_mm_per_px=0.2)
    assert sec is not None
    assert sec["scale_verified"] is True
    assert sec["scale_basis"] == "passed_calibrated_scale"
    assert sec["outer_diameter_mm"] == pytest.approx(54.0, abs=2.5)


def test_section_aspect_lock_and_ambiguous_pair_stays_unverified(
        tmp_path):
    sheet = tmp_path / "collar.png"
    _draw_collar_section(sheet)
    dims = [{"value": v, "kind": "unknown", "unit": "mm",
             "raw_text": f"{v:g}", "confidence": 0.9}
            for v in (17.0, 54.0, 50.0, 10.0)]
    sec = extract_section_profile(sheet, _BOUNDS, dims)
    assert sec is not None
    assert sec["scale_verified"] is True
    assert sec["scale_basis"] == "aspect_consistent_linear_pair"
    assert sec["outer_diameter_mm"] == pytest.approx(54.0, abs=1.0)
    # No corroborating pair: scale stays unverified with the
    # precise missing-dimension question (never guessed).
    dims = [{"value": v, "kind": "unknown", "unit": "mm",
             "raw_text": f"{v:g}", "confidence": 0.9}
            for v in (33.0, 47.0)]
    sec = extract_section_profile(sheet, _BOUNDS, dims)
    assert sec is not None
    assert sec["scale_verified"] is False
    assert any("lock section-view scale" in m
               for m in sec["missing_dimensions"])


def test_variant_table_rows_bind_all_symbol_values():
    _, unclassified, bound = _classify([
        "4” RCP4002 4.163", "4.000", ".720",
        "6” RCP6002 5.538", "6.000", ".720",
        "8” RCP8002 7.093", "8.000", ".970",
        "4”", "6”", "8”",
    ])
    assert unclassified == []
    assert bound["4” RCP4002 4.163"]["value_mm"] == \
        pytest.approx(4.163 * 25.4)
    assert bound[".720"]["value_mm"] == pytest.approx(0.720 * 25.4)
    assert bound["8.000"]["value_mm"] == pytest.approx(8.0 * 25.4)


def test_brand_title_torque_and_duplicate_value_prose():
    cats, unclassified, _ = _classify([
        "Ruland OF-MSP-30-SS, 30mm Shaft Collar With OD Flats "
        "And Holes, 303",
        "Ruland OF-MSP-30-SS is a two-piece shaft collar with a "
        "30mm bore, 54mm OD, and 15mm width. It has OD flats and "
        "tapped holes for mounting",
        "30 mm", "54 mm", "15 mm",
        "Nm using a 5.0 mm torque wrench.",
    ])
    assert unclassified == []
    assert cats["Nm using a 5.0 mm torque wrench."] == "general_note"
    # A prose value not duplicated by a bound dim stays blocking.
    _, unclassified, _ = _classify([
        "The collar is a two-piece shaft collar with a 30mm bore, "
        "54mm OD, and 99mm width for mounting adjacent components",
        "30 mm", "54 mm",
    ])
    assert len(unclassified) == 1


def test_prose_sentence_with_size_designation():
    cats, unclassified, _ = _classify([
        "Angle Bracket 8 160x160 Al is a heavy-duty fastening "
        "element for power-lock interconnection of large profiles",
        "0.0.479.96 Fastening Set for Angle Bracket 8 160x160 M8",
        "+49 212",
    ])
    assert unclassified == []
    assert cats["+49 212"] == "catalog_meta"
