"""Phase 15 worker A — crash-proofing + classification completeness.

(1) A CAD/kernel exception maps to NEEDS CLARIFICATION when drawing
information is outstanding, FAILED only with complete information —
never HTTP 500. Invalid-topology B-Rep with a usable solid + info
outstanding clarifies instead of failing (export still blocked).
(2) Generic classification for shapes seen unclassified on held-out
catalog sheets; dimensional tokens bind with values preserved (or
value_mm=None to block precisely downstream), bare numbers stay
blocking without spatial/catalog context. Gates unchanged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.callout_classifier import classify_remaining_callouts
from app.services.validation_engine import generate_validation_report


def _classify(texts, unit="mm"):
    entries = [t if isinstance(t, dict) else {"text": t, "bbox": None}
               for t in texts]
    res = classify_remaining_callouts(entries, unit_context=unit)
    cats = {x["text"]: x["category"] for x in res["non_geometric_callouts"]}
    unclassified = [x["text"] for x in res["unclassified_callouts"]]
    bound = {(x.get("original_text") or x["text"]): x
             for x in res.get("bound_callouts") or []}
    return cats, unclassified, bound


# ---- classification: non-geometric shapes ------------------------------

def test_catalog_label_language_config_and_headings():
    cats, unclassified, _ = _classify([
        "Stock number: 195-1535", "EN", "1 STAGE", "2 STAGE",
        "RELOCK 2 & 8 STATION CAPACITIES", "0.0.738.16", "Line 8.",
        "9512K91", "E202B2500B24",
    ])
    assert unclassified == []
    assert cats["Stock number: 195-1535"] == "catalog_meta"
    assert cats["EN"] == "catalog_meta"
    assert cats["1 STAGE"] == "catalog_meta"
    assert cats["RELOCK 2 & 8 STATION CAPACITIES"] == "spec_table_text"
    assert cats["9512K91"] == "catalog_meta"      # grade 91 is not a fit
    assert cats["E202B2500B24"] == "catalog_meta"


def test_dates_tolerance_rows_force_and_section_scale():
    cats, unclassified, _ = _classify(
        ["1-30-17", ".X", ".XX", ".XXX", "7N", "A-A ( 2 : 1 )"])
    assert unclassified == []
    assert cats["1-30-17"] == "revision_table"
    assert cats[".X"] == cats[".XX"] == "tolerance_block"
    assert cats["7N"] == "spec_table_text"
    assert cats["A-A ( 2 : 1 )"] == "view_label"


def test_product_titles_phase15():
    cats, unclassified, _ = _classify([
        "ReLock 2-Station Vise",
        "Profile 8 40x40 1N light, black",
        '2-1/2" Rotary Encoder Collar',
    ])
    assert unclassified == []
    assert all(c == "product_title" for c in cats.values())


# ---- classification: dimensional tokens bind, never dismissed ---------

def test_gauge_fastener_and_clearance_bind():
    _, unclassified, bound = _classify(
        ["#8 SCREW", "#10 CLEARANCE", "#8 CLEARANCE", "#8 THRU 6x"],
        unit="in")
    assert unclassified == []
    screw = bound["#8 SCREW"]
    assert screw["kind"] == "thread_callout"
    assert abs(screw["major_mm"] - (0.060 + 0.013 * 8) * 25.4) < 1e-6
    # Clearance/thru hole diameter is not guessed: value unresolved
    # blocks downstream with the gauge named.
    for t in ("#10 CLEARANCE", "#8 CLEARANCE", "#8 THRU 6x"):
        assert bound[t]["kind"] == "hole_callout"
        assert bound[t]["value_mm"] is None
        assert bound[t]["screw_major_mm"] > 0
    assert bound["#8 THRU 6x"]["quantity"] == 6
    assert bound["#8 THRU 6x"]["thru"] is True


def test_fraction_rivet_binds_on_inch_sheet_only():
    _, unclassified, bound = _classify(["5/32 RIVET"], unit="in")
    assert unclassified == []
    assert abs(bound["5/32 RIVET"]["diameter_mm"] - 5 / 32 * 25.4) < 1e-9
    _, unclassified, bound = _classify(["5/32 RIVET"], unit="mm")
    assert unclassified == []
    assert bound["5/32 RIVET"]["value_mm"] is None  # unit not guessed


def test_mating_bore_note_and_quantity_for_hardware():
    _, unclassified, bound = _classify([
        "Bore for 2517 bushing",
        "2-For M2 Socket-Head Cap Screws",
        "M8 Socket-Head Cap Screw",
    ])
    assert unclassified == []
    assert bound["Bore for 2517 bushing"]["kind"] == "descriptor_callout"
    hw = bound["2-For M2 Socket-Head Cap Screws"]
    assert hw["kind"] == "thread_callout" and hw["quantity"] == 2
    assert hw["value_mm"] == 2.0
    assert bound["M8 Socket-Head Cap Screw"]["kind"] == "thread_callout"


def test_signed_tolerance_fragments_bind_unresolved():
    _, unclassified, bound = _classify(["+0.10 +0.05", "-0.15"])
    assert unclassified == []
    pair = bound["+0.10 +0.05"]
    assert pair["kind"] == "tolerance_callout"
    assert pair["deviations"] == [0.10, 0.05]
    assert pair["value_mm"] is None
    assert bound["-0.15"]["deviations"] == [-0.15]
    # 1-dp signed pair could be coordinates: stays blocking.
    _, unclassified, _ = _classify(["+ 0.5 + 0.5"])
    assert unclassified == ["+ 0.5 + 0.5"]


def test_p_pitch_threads_bind():
    _, unclassified, bound = _classify(["M24-P1.5", "M40-P1.5 1.969"])
    assert unclassified == []
    assert bound["M24-P1.5"]["kind"] == "thread_callout"
    assert bound["M24-P1.5"]["value_mm"] == 24.0
    assert bound["M24-P1.5"]["pitch"] == 1.5
    # Trailing value preserved, role not guessed.
    assert bound["M40-P1.5 1.969"]["secondary_value"] == 1.969


def test_parenthetical_range_and_square_and_pin_spec():
    _, unclassified, bound = _classify(
        ["(43-50)", "□40", "6 MM DIA. X 5/16 LG."])
    assert unclassified == []
    rng = bound["(43-50)"]
    assert rng["kind"] == "reference_dimension"
    assert rng["value_mm"] is None          # no midpoint guessed
    assert (rng["limit_min"], rng["limit_max"]) == (43.0, 50.0)
    assert bound["□40"]["value_mm"] == 40.0
    pin = bound["6 MM DIA. X 5/16 LG."]
    assert pin["diameter_mm"] == 6.0 and pin["value_mm"] is None


def test_fullwidth_normalization_binds_and_preserves_original():
    cats, unclassified, bound = _classify(
        ["１２ Dia h６", "８． Dia", "－0.15", "０．８"])
    # '０．８' normalizes to bare '0.8': a real geometry value with no
    # binding evidence stays BLOCKING, original text preserved.
    assert unclassified == ["０．８"]
    fit = bound["１２ Dia h６"]
    assert fit["kind"] == "fit_dimension" and fit["fit"] == "h6"
    assert fit["value_mm"] == 12.0 and fit["diameter_mm"] == 12.0
    assert bound["８． Dia"]["value_mm"] == 8.0
    assert bound["－0.15"]["deviations"] == [-0.15]
    assert "１２ Dia h６" in cats


def test_bare_numbers_and_symbols_stay_blocking_alone():
    _, unclassified, _ = _classify(
        ["455", "167", "10.40", "CA", "BZ", "112"])
    assert sorted(unclassified) == ["10.40", "112", "167", "455", "BZ", "CA"]
    # A real fit token still binds as a fit, never as a catalog code.
    _, unclassified, bound = _classify(["36H7"])
    assert unclassified == [] and bound["36H7"]["kind"] == "fit_dimension"


def test_bare_page_number_needs_spatial_catalog_context():
    # Corner page number on a catalog sheet classifies...
    entries = [
        {"text": "455", "bbox": [385, 5, 411, 26]},
        {"text": "Stock number: 195-1535", "bbox": [32, 186, 170, 198]},
        {"text": "Mounting bracket", "bbox": [32, 220, 200, 240]},
        {"text": "Dimensions in mm", "bbox": [32, 560, 200, 580]},
    ]
    cats, unclassified, _ = _classify(entries)
    assert "455" not in unclassified and cats["455"] == "catalog_meta"
    # ...the same bare number mid-sheet stays blocking.
    entries[0] = {"text": "455", "bbox": [200, 300, 226, 320]}
    _, unclassified, _ = _classify(entries)
    assert "455" in unclassified
    # Footer-row number sharing a baseline with catalog footer text.
    entries = [
        {"text": "167", "bbox": [101, 758, 130, 772]},
        {"text": "www.example.com", "bbox": [300, 758, 420, 772]},
        {"text": "Conversion plate", "bbox": [72, 87, 332, 120]},
        {"text": "Dimensions in inches", "bbox": [72, 400, 300, 420]},
    ]
    cats, unclassified, _ = _classify(entries, unit="in")
    assert "167" not in unclassified and cats["167"] == "catalog_meta"


def test_tolerance_finish_limit_and_applicability_shapes():
    cats, unclassified, bound = _classify([
        'Fractions 1/64"', "125 Micro", "11.195/11.200",
        "Use to locate mini (M8 size) components.",
    ], unit="in")
    assert unclassified == []
    assert cats['Fractions 1/64"'] == "tolerance_block"
    assert cats["125 Micro"] == "surface_finish"
    lim = bound["11.195/11.200"]
    assert lim["kind"] == "limit_dimension"
    assert abs(lim["limit_max"] - 11.200 * 25.4) < 1e-9
    assert abs(lim["limit_min"] - 11.195 * 25.4) < 1e-9
    assert cats["Use to locate mini (M8 size) components."] == "general_note"
    # Phase 21: a plain fraction on an inch sheet binds as an
    # inch fraction dimension (value preserved; downstream must
    # model it within +/-0.1 mm or clarify) -- it is not a limit
    # pair and no longer blocks as unclassified.
    _, unclassified, bound = _classify(["5/32"], unit="in")
    assert unclassified == []
    assert bound["5/32"]["kind"] == "fraction_dimension"
    assert abs(bound["5/32"]["value_mm"] - 5 / 32 * 25.4) < 1e-9


# ---- verdict mapping: invalid solid / kernel exception -----------------

def _report(*, is_valid, missing=(), volume=None, solids=None,
            feature_tree=()):
    props = {"is_valid_solid": is_valid,
             "bounding_box": {"size_x": 60.0, "size_y": 50.0, "size_z": 3.0}}
    if volume is not None:
        props["volume_mm3"] = volume
    if solids is not None:
        props["solid_count"] = solids
    return generate_validation_report(
        filename="synthetic.pdf",
        analysis={"missing_info": list(missing), "view_count": 2},
        dimensions=[{"kind": "length", "value": 60.0, "unit": "mm"}],
        parameters={"part_type": "plate_with_holes", "length": 60.0,
                    "width": 50.0, "height": 3.0},
        cad_result={"properties": props,
                    "feature_tree": list(feature_tree)},
    )


def test_invalid_topology_usable_solid_plus_missing_clarifies():
    rep = _report(is_valid=False, missing=["confirm companion geometry"],
                  volume=926.51, solids=1)
    assert rep["verification_status"] == "NEEDS CLARIFICATION"


def test_invalid_topology_usable_solid_complete_info_fails():
    rep = _report(is_valid=False, volume=926.51, solids=1)
    assert rep["verification_status"] == "FAILED"


def test_invalid_no_usable_solid_plus_missing_stays_failed():
    rep = _report(is_valid=False, missing=["confirm units"])
    assert rep["verification_status"] == "FAILED"
    rep = _report(is_valid=False, missing=["confirm units"],
                  volume=0.0, solids=0)
    assert rep["verification_status"] == "FAILED"


class _FakeConversion:
    def __init__(self, analysis):
        self.id = "test-id"
        self.analysis_json = json.dumps(analysis)
        self.parameters_json = None
        self.cad_result_json = None
        self.report_json = None
        self.is_solid_valid = True
        self.confidence_score = 0.9
        self.status = "reconstructing"
        self.error_message = None


class _FakeDB:
    def commit(self):
        pass

    def refresh(self, _obj):
        pass

    def rollback(self):
        pass


def test_kernel_exception_with_info_outstanding_clarifies(monkeypatch):
    from app.routers import conversions as conv
    from app.schemas import ParametricModelSpec

    def _boom(*_a, **_k):
        raise RuntimeError("TopoDS::Face")

    monkeypatch.setattr(conv, "_run_reconstruct_inner", _boom)
    c = _FakeConversion({
        "multiview": {"missing_info": [
            "1 unclassified annotation(s) require engineer review: 'X'.",
            "confirm unmodeled feature geometry."]},
        "unclassified_callouts": [{"text": "X"}],
    })
    conv._run_reconstruct(c, ParametricModelSpec(), _FakeDB())
    rep = json.loads(c.report_json)
    assert rep["verification_status"] == "NEEDS CLARIFICATION"
    assert rep["is_valid_solid"] is False
    assert "TopoDS::Face" in rep["cad_error"]
    assert c.status == "awaiting_verification"
    assert c.is_solid_valid is False


def test_kernel_exception_complete_info_fails(monkeypatch):
    from app.routers import conversions as conv
    from app.schemas import ParametricModelSpec

    def _boom(*_a, **_k):
        raise RuntimeError("TopoDS::Face")

    monkeypatch.setattr(conv, "_run_reconstruct_inner", _boom)
    c = _FakeConversion({"multiview": {"missing_info": []}})
    conv._run_reconstruct(c, ParametricModelSpec(), _FakeDB())
    rep = json.loads(c.report_json)
    assert rep["verification_status"] == "FAILED"
    assert c.status == "failed"
    assert rep["missing_information"] == []
