"""Phase 9 Steps 1+2 regression tests: dimension sanity bounds + datasheet
prose classification.

Stdlib/pytest only (no heavy imports), so these run anywhere:
    cd backend && python -m pytest tests/test_phase9_sanity_prose.py
    python backend/tests/test_phase9_sanity_prose.py   # standalone runner

Step 1 invariant: garbage numbers -> suspects + NEEDS CLARIFICATION naming
the value, never an exception, never a silent clamp.
Step 2 invariant: datasheet prose classifies as non-geometric, while
dimensional tokens stay unclassified and BLOCKING. When in doubt, block.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.callout_classifier import classify_remaining_callouts
from app.services.dimension_sanity import sanitize_dims, sanitize_suggested_params


# ---------------------------------------------------------------- Step 1 --

def test_heldout_catalog_number_times_25_4_becomes_clarification_not_crash():
    # HELD_10/HELD_13 failure mode: stray catalog number x25.4 -> 25400 mm.
    clean, suspects, missing = sanitize_suggested_params(
        {"length": 25400.0, "width": 60.0, "height": 12.0}
    )
    assert clean["length"] <= 10000.0
    assert [s["key"] for s in suspects] == ["length"]
    assert suspects[0]["value"] == 25400.0
    assert "length" in clean["_assumed_defaults_used"]
    assert any("NEEDS CLARIFICATION" in m and "25400" in m for m in missing)


def test_plausible_params_pass_through_untouched():
    params = {
        "part_type": "plate_with_holes",
        "length": 100.0, "width": 60.0, "height": 12.0,
        "fillet_radius": 0.0,               # zero-allowed schema field
        "inner_diameter": 0.0,              # zero-allowed schema field
        "holes": [{"diameter": 8.0, "depth": None, "x": -20.0, "y": 0.0}],
        "profile_polygon": [[-50.0, -30.0], [50.0, 30.0]],
        "callout_delta_mm": -0.05,          # deltas are legitimately tiny/negative
        "_assumed_defaults_used": ["height"],
    }
    clean, suspects, missing = sanitize_suggested_params(params)
    assert suspects == [] and missing == []
    assert clean["length"] == 100.0
    assert clean["holes"][0]["depth"] is None      # through-hole, legitimate
    assert clean["_assumed_defaults_used"] == ["height"]  # preserved


def test_input_params_are_never_mutated():
    params = {"length": 61010.0, "feature_graph": {"holes": [{"diameter": -3.0}]}}
    sanitize_suggested_params(params)
    assert params["length"] == 61010.0
    assert params["feature_graph"]["holes"][0]["diameter"] == -3.0


def test_fuzz_garbage_params_yield_suspects_not_exceptions():
    garbage = [
        {"length": float("inf"), "width": float("nan"), "height": -5.0},
        {"length": "abc", "width": None, "height": True},
        {"length": "25400", "width": "", "height": 0.001},
        {"length": 0, "width": -0.0, "height": 1e308},
        {"feature_graph": {"a": [{"diameter": 99999}, {"radius": "x"}, None, "junk", [1e9]]}},
        {"holes": [{"diameter": 0}, {"diameter": float("inf")}], "slots": "nope"},
        {"length": {"nested": [float("nan")]}, "width": [100.0], "height": 12.0},
        {},
        {"length": 100.0},
    ]
    for params in garbage:
        clean, suspects, missing = sanitize_suggested_params(params)
        assert isinstance(clean, dict)
        for s in suspects:
            assert set(s) == {"key", "value", "reason"}
        assert len(missing) >= len(suspects)
        assert all("NEEDS CLARIFICATION" in m for m in missing)
    # Non-dict top level is a suspect, not a raise.
    for bad in (None, "junk", 42, [1, 2], float("nan")):
        clean, suspects, missing = sanitize_suggested_params(bad)  # type: ignore[arg-type]
        assert suspects and missing and isinstance(clean, dict)


def test_nested_feature_graph_suspect_is_named_by_path_and_blocks():
    clean, suspects, missing = sanitize_suggested_params(
        {"length": 100.0, "width": 60.0, "height": 12.0,
         "feature_graph": {"holes": [{"diameter": 8.0}, {"diameter": 25400.0}]}}
    )
    assert clean["feature_graph"]["holes"][1]["diameter"] <= 10000.0
    assert suspects[0]["key"] == "feature_graph.holes[1].diameter"
    assert "feature_graph.holes[1].diameter" in clean["_assumed_defaults_used"]
    assert "feature_graph" in clean["_assumed_defaults_used"]
    assert any("25400" in m for m in missing)


def test_envelope_scale_inconsistency_flags_suspect():
    clean, suspects, missing = sanitize_suggested_params(
        {"length": 9000.0, "width": 5.0, "height": 5.0}
    )
    assert suspects and "scale inconsistency" in suspects[0]["reason"]
    assert "length" in clean["_assumed_defaults_used"]
    assert any("NEEDS CLARIFICATION" in m for m in missing)
    # A merely slender part (ratio <= 1000x) is not flagged.
    _, suspects2, _ = sanitize_suggested_params(
        {"length": 1000.0, "width": 50.0, "height": 2.0}
    )
    assert suspects2 == []


def test_sanitize_dims_drops_implausible_and_names_values():
    dims = [
        {"value_mm": 100.0, "raw_text": "100"},
        {"value_mm": 61010.0, "raw_text": "2402"},
        {"value_mm": float("nan")},
        {"value_mm": float("inf")},
        {"value_mm": -3.0},
        {"value_mm": 0},
        {"value_mm": "abc"},
        {"no_value_here": 1},
        "garbage",
        None,
        42.0,
        {"value": 25.4},
    ]
    clean, suspects = sanitize_dims(dims)
    assert [d["value_mm"] if isinstance(d, dict) and "value_mm" in d else d
            for d in clean] == [100.0, 42.0, {"value": 25.4}]
    assert len(suspects) == 9
    assert any(s["value"] == 61010.0 for s in suspects)
    assert all(set(s) == {"key", "value", "reason"} for s in suspects)
    # Fuzz: non-list input never raises.
    assert sanitize_dims(None) == ([], [])
    clean2, suspects2 = sanitize_dims("junk")  # type: ignore[arg-type]
    assert clean2 == [] and suspects2
    assert sanitize_dims([]) == ([], [])


# ---------------------------------------------------------------- Step 2 --

def _classify(texts):
    res = classify_remaining_callouts([{"text": t, "bbox": None} for t in texts])
    non_geo = {x["text"]: x["category"] for x in res["non_geometric_callouts"]}
    unclassified = [x["text"] for x in res["unclassified_callouts"]]
    return non_geo, unclassified


def test_datasheet_prose_classifies_non_geometric():
    samples = {
        "This bearing is suitable for high speed applications in electric motors": "prose_note",
        "Sealed for life lubrication free design": "prose_note",
        "RoHS compliant": "compliance_note",
        "REACH compliant": "compliance_note",
        "CE": "compliance_note",
        "UL listed": "compliance_note",
        "Proposition 65 warning for California residents": "compliance_note",
        "IP65 rated enclosure": "compliance_note",
        "World-class bearings trusted by customers worldwide": "marketing_copy",
        "Premium quality products since 1985": "marketing_copy",
        "Trusted by 5000 customers": "marketing_copy",
        "Specifications": "spec_table_text",
        "Operating temperature": "spec_table_text",
        "Size (mm)": "spec_table_text",
        "Weight (kg)": "spec_table_text",
        "Bore diameter": "spec_table_text",
        "Part No. ABC-1234": "catalog_meta",
        "Model: 6205-2RS": "catalog_meta",
        "Order number 12345": "catalog_meta",
        "6205-2RS": "catalog_meta",
        "Call us at 555-123-4567": "catalog_meta",
        "123 Industrial Street": "catalog_meta",
        "Made in Germany": "catalog_meta",
        "Contact sales@example.com for pricing": "catalog_meta",
    }
    non_geo, unclassified = _classify(list(samples))
    assert unclassified == [], unclassified
    for text, category in samples.items():
        assert non_geo[text] == category, (text, non_geo.get(text))


def test_dimensional_tokens_stay_unclassified_and_blocking():
    # Phase 12: explicit-unit / fit / hole / quantity / angle tokens now
    # classify as BOUND dimensions (recorded with value, reconciled against
    # the modeled spec downstream; unmatched bound dims block there).
    # Phase 15: bare labels ("36", "36.5") also bind -- but ONLY with
    # strong metric evidence elsewhere on the sheet (explicit mm dims
    # below); the value is recorded for reconciliation, not dismissed.
    # Alone, a bare number still stays unclassified and blocking.
    # Phase 21: inch fraction with explicit inch mark ("1/2\"") binds as
    # fraction_dimension (value preserved, reconciled downstream).
    bound = ["±0.1", "100 mm", "25.4 mm", "Ø 25.4 THRU", "4xØ10", "36h7", "50H7", "H7",
             "36", "36.5", "1/2\""]
    dimensional = [
        "(25)", "10-20",
        "Ø10", "R5", "4x holes Ø8 THRU",
        "dH7", "D1", "L1", "L=120", "D = 36",
        "100 x 60", "M8x1.25 pilot hole depth",  # see note below
        "The shaft diameter is 36 mm",   # dimension inside a sentence blocks
        "Bore 25 mm through",
        "Weight 2.5 kg",                 # spec-table value stays blocking
        "MYSTERY_SPEC_ZZ9",              # existing Phase 4 expectation
    ]
    # "M8x1.25 pilot hole depth" is claimed by the pre-existing
    # leader_qualifier rule only in its exact standalone form; with extra
    # words it must block. Drop it from the blocking list if a future rule
    # legitimately claims it -- but never silently.
    non_geo, unclassified = _classify(dimensional + bound)
    assert set(unclassified) == set(dimensional), non_geo
    assert all(t in non_geo for t in bound), non_geo
    # Bare numbers without sheet unit evidence never bind.
    for bare in ("36", "36.5"):
        _, alone_unclassified = _classify([bare])
        assert alone_unclassified == [bare]


def test_existing_categories_preserved():
    samples = {
        "TOP VIEW": "view_label",
        "MATERIAL: 6061-T6 ALUMINUM": "material_note",
        "DWG NO. TEST-001": "title_block",
        "SCALE 1:1": "scale_note",
        "NOTES:": "general_note",
        "BREAK ALL SHARP EDGES": "general_note",
    }
    non_geo, unclassified = _classify(list(samples))
    assert unclassified == []
    for text, category in samples.items():
        assert non_geo[text] == category, (text, non_geo.get(text))


def test_classifier_fuzz_never_raises():
    res = classify_remaining_callouts(
        [{"text": None}, {"text": 42}, {"no_text": True}, "plain string", None, {"text": "  "}]  # type: ignore[list-item]
    )
    assert isinstance(res["non_geometric_callouts"], list)
    assert isinstance(res["unclassified_callouts"], list)
    assert classify_remaining_callouts([]) == {
        "non_geometric_callouts": [], "unclassified_callouts": []
    }
    assert classify_remaining_callouts(None) == {  # type: ignore[arg-type]
        "non_geometric_callouts": [], "unclassified_callouts": []
    }


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001 - standalone runner
                failures += 1
                print(f"FAIL {name}: {exc!r}")
    sys.exit(1 if failures else 0)
