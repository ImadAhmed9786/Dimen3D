"""Phase 15 round 5 worker O.

Generic, gates unchanged, never guess:
- tolerance-deviation fragments consumed only beside an adjacent
  modeled nominal; surface-finish bound consumed only with
  texture-symbol evidence (blind context binding);
- display-type corner folio numbers classify as catalog_meta only
  with corner + large-glyph + classified-context proof;
- single-letter symbolic diameter (phi-A, optional texture glyph)
  binds as symbolic_dimension (variant-keyed, still blocking);
- stock/delivery length, same-spacing groove pair, and
  half-section/thread-depth/reference confirms each fold into one
  precise question; mismatched/distinct items never fold.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.blind_reconstructor import (
    _consume_non_geometric_bound, analyze_drawing_blind)
from app.services.callout_classifier import classify_remaining_callouts
from app.services.multiview_engine import (
    consolidate_bound_dimension_clarifications,
    consolidate_groove_clarifications,
    consolidate_section_thread_reference_clarifications)

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"


def _missing(name):
    path = FAIR3 / name
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    r = analyze_drawing_blind(path, ".pdf", f"r5o{name}")
    return r["missing_info"]


# --- classifier -----------------------------------------------------

def test_symbolic_single_letter_diameter_binds():
    res = classify_remaining_callouts(
        [{"text": "φA G"}, {"text": "φA"}, {"text": "φZ"}])
    assert res["unclassified_callouts"] == []
    bound = {b["text"]: b for b in res["bound_callouts"]}
    assert bound["φA G"]["kind"] == "symbolic_dimension"
    assert bound["φA G"]["symbol"] == "A"
    assert bound["φA G"]["value_mm"] is None  # variant-keyed, blocks


def _folio_entries(folio_h=21.0, folio_box=(385, 5, 411, 5 + 21.0)):
    entries = [
        {"text": "LOCATING BUSHING", "bbox": [170, 38, 306, 56]},
        {"text": "Material : Equivalent to SK95 steel",
         "bbox": [200, 200, 330, 211]},
        {"text": "Precision ground", "bbox": [250, 230, 330, 240]},
        {"text": "How To Use", "bbox": [60, 300, 140, 310]},
        {"text": "455", "bbox": list(folio_box)},
    ]
    if folio_h != 21.0:
        entries[-1]["bbox"] = [385, 5, 411, 5 + folio_h]
    return entries


def test_display_type_corner_folio_classifies():
    res = classify_remaining_callouts(_folio_entries())
    assert "455" not in [u["text"] for u in res["unclassified_callouts"]]
    assert any(c["text"] == "455" and c["category"] == "catalog_meta"
               for c in res["non_geometric_callouts"])


def test_same_size_corner_number_stays_blocking():
    # No catalog context + normal glyph height: plausible dimension.
    res = classify_remaining_callouts(_folio_entries(folio_h=9.0))
    assert "455" in [u["text"] for u in res["unclassified_callouts"]]


# --- blind non-geometric consumption --------------------------------

def _out(bound, missing):
    return {"bound_callouts": bound, "missing_info": missing,
            "meta": {}}


def test_surface_finish_needs_symbol_evidence(tmp_path):
    out = _out(
        [{"text": "0.8", "kind": "surface_finish", "consumed": False,
          "reason": "Surface-finish value '0.8' (Ra series) printed "
                    "beside the surface-texture symbol 'G'."},
         {"text": "1.6", "kind": "surface_finish", "consumed": False,
          "reason": "Surface finish specification."}],
        ["Bound dimension '0.8' (surface_finish, surface finish) is "
         "not modeled within ±0.1 mm — confirm/model this feature "
         "before VERIFIED.",
         "Bound dimension '1.6' (surface_finish, surface finish) is "
         "not modeled within ±0.1 mm — confirm/model this feature "
         "before VERIFIED."])
    _consume_non_geometric_bound(
        out, tmp_path / "none.pdf", 0, {"dim_values_mm": [12.0]})
    assert out["bound_callouts"][0]["consumed"] is True
    assert out["bound_callouts"][1]["consumed"] is False
    assert len(out["missing_info"]) == 1
    assert "'1.6'" in out["missing_info"][0]


def test_tolerance_fragment_without_modeled_nominal_blocks(tmp_path):
    out = _out(
        [{"text": "-0.15", "kind": "tolerance_callout",
          "consumed": False, "deviations": [-0.15],
          "bbox": [249.3, 207.2, 259.8, 211.4], "reason": "fragment"}],
        ["Bound dimension '-0.15' (tolerance_callout, tolerance "
         "callout) is not modeled within ±0.1 mm — confirm/model "
         "this feature before VERIFIED."])
    # No drawing words / no modeled nominal: stays blocking.
    _consume_non_geometric_bound(
        out, tmp_path / "none.pdf", 0, {"dim_values_mm": [12.0]})
    assert out["bound_callouts"][0]["consumed"] is False
    assert len(out["missing_info"]) == 1


# --- multiview folding ----------------------------------------------

def test_delivery_stock_length_folds_to_one_question():
    items = [
        "Units assumed mm — confirm? (mm evidence 0.9 vs in 0; "
        "engineer confirmation required for VERIFIED.)",
        "Extrusion length 6000 mm taken from stock/delivery text, "
        "not a dimensioned view — confirm the cut part length "
        "before VERIFIED.",
        "Bound dimension '1 pce., length 6000 mm' (delivery_callout, "
        "delivery callout) is not modeled within ±0.1 mm — "
        "confirm/model this feature before VERIFIED."]
    out = consolidate_bound_dimension_clarifications(items)
    assert len(out) == 2
    assert "confirm the cut part length" in out[1]
    assert "6000" in out[1] and "VERIFIED is blocked" in out[1]
    # Mismatched lengths never fold.
    items[2] = items[2].replace("6000", "3000")
    assert len(consolidate_bound_dimension_clarifications(items)) == 3


def test_duplicate_bound_echo_dedupes():
    echo = ("Bound dimension 'φA G' (symbolic_dimension, symbolic "
            "dimension) is not modeled within ±0.1 mm — confirm/model "
            "this feature before VERIFIED.")
    out = consolidate_bound_dimension_clarifications([echo, echo])
    assert len(out) == 1
    assert "same callout on 2 views" in out[0]


def test_groove_pair_folds_only_when_spacing_agrees():
    items = [
        "Groove/hidden feature in top companion elevation: symmetric "
        "line pair spacing 0.73 mm about profile face centre (face "
        "4.276–17.861 mm) — groove depth/profile not dimensioned; "
        "confirm before VERIFIED.",
        "Groove/hidden feature in front companion elevation: "
        "symmetric line pair spacing 0.742 mm about profile face "
        "centre (face 4.424–12.287 mm) — groove depth/profile not "
        "dimensioned; confirm before VERIFIED."]
    out = consolidate_groove_clarifications(items)
    assert len(out) == 1 and "groove depth" in out[0]
    items[1] = items[1].replace("0.742", "1.9")
    assert len(consolidate_groove_clarifications(items)) == 2


def test_section_thread_reference_fold_numbered():
    items = [
        "Single front elevation read as a half-section: outer radii "
        "from the full silhouette side, bore/step radii from the "
        "section side — confirm section interpretation before "
        "VERIFIED.",
        "Thread M24x1.5 in the single front elevation is assigned "
        "to the internal Ø24.314 mm band at axial 41.933–46.625 mm "
        "(major Ø24 mm, tap Ø22.5 mm) — confirm thread depth and "
        "handedness before VERIFIED; no depth has been guessed.",
        "Reference dimension '(43-50)' not consumed: reference range "
        "(43-50) contains governing [45.0, 47.0, 50.0] mm but no "
        "modeled span matches it within ±0.1 mm (nearest 46.625 mm) "
        "— confirm the reference span datum faces before VERIFIED."]
    out = consolidate_section_thread_reference_clarifications(items)
    assert len(out) == 1
    for token in ("(1)", "(2)", "(3)", "M24x1.5", "(43-50)",
                  "half-section"):
        assert token in out[0]
    assert len(consolidate_section_thread_reference_clarifications(
        items[:1])) == 1


# --- subset integration ---------------------------------------------

def test_fair3_14_units_only():
    missing = _missing("FAIR3_D04.pdf")
    assert len(missing) == 1 and "Units assumed" in missing[0]


def test_fair3_17_units_only():
    missing = _missing("FAIR3_D07.pdf")
    assert len(missing) == 1 and "Units assumed" in missing[0]


def test_fair3_04_units_plus_cut_length():
    missing = _missing("FAIR3_B02.pdf")
    assert len(missing) == 2
    assert any("confirm the cut part length" in m for m in missing)


def test_fair3_01_units_plus_one_groove_question():
    missing = _missing("FAIR3_A03.pdf")
    assert len(missing) == 2
    assert sum("groove" in m.lower() for m in missing) == 1


def test_fair3_15_one_numbered_question():
    missing = _missing("FAIR3_D05.pdf")
    assert len(missing) == 1
    assert "(43-50)" in missing[0] and "M24x1.5" in missing[0]
