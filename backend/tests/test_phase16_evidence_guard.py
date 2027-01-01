"""Phase 16: classification-evidence guard (generic, synthetic inputs).

The brick failure class: complex raster classified plate_with_holes,
seeded envelope, no modeled holes, presented as the part.  The guard
must flag weak evidence generically — and must NOT flag a coherent
plate with modeled holes, a plain plate with no circular evidence,
or a revolved part whose builder models diameters itself.
"""
from app.services.evidence_guard import assess_classification_evidence


def _dim(kind, value, raw=None, conf=0.9):
    return {"kind": kind, "value": value, "unit": "mm",
            "raw_text": raw or str(value), "confidence": conf}


def _analysis(lines=40, circles=4, views=3, confirmed=None):
    a = {"counts": {"lines": lines, "circles": circles},
         "circle_count": circles, "view_count": views,
         "multiview": {"view_count": views}}
    if confirmed:
        a["engineer_confirmed"] = [{"key": k} for k in confirmed]
    return a


def _plate(**kw):
    p = {"part_type": "plate_with_holes", "length": 120.0,
         "width": 80.0, "height": 10.0, "hole_pattern_type": "none",
         "hole_pattern_count": 0, "holes": []}
    p.update(kw)
    return p


def test_diameter_callouts_unmodeled_is_weak():
    g = assess_classification_evidence(
        _analysis(circles=18),
        [_dim("diameter", 17), _dim("diameter", 10),
         _dim("diameter", 5), _dim("unknown", 34)],
        _plate(length=34, width=28, height=12))
    assert g["weak"] is True
    assert any("Ø17" in r for r in g["reasons"])
    assert "UNVERIFIED PLACEHOLDER" in g["question"]


def test_envelope_smaller_than_largest_dimension_is_weak():
    g = assess_classification_evidence(
        _analysis(lines=600, circles=26, views=1),
        [_dim("unknown", 540), _dim("unknown", 120)],
        _plate(length=120, width=120, height=37.5))
    assert g["weak"] is True
    assert any("540" in r for r in g["reasons"])
    assert any("collapsed" in r for r in g["reasons"])


def test_coherent_plate_with_modeled_holes_is_not_weak():
    g = assess_classification_evidence(
        _analysis(circles=4),
        [_dim("diameter", 9), _dim("unknown", 132),
         _dim("unknown", 74), _dim("unknown", 14)],
        _plate(length=132, width=74, height=14,
               holes=[{"id": "h1", "diameter": 9},
                      {"id": "h2", "diameter": 9}]))
    assert g["weak"] is False
    assert g["reasons"] == []


def test_plain_plate_no_circular_evidence_is_not_weak():
    g = assess_classification_evidence(
        _analysis(lines=30, circles=0, views=2),
        [_dim("unknown", 100), _dim("unknown", 60),
         _dim("unknown", 8)],
        _plate(length=100, width=60, height=8))
    assert g["weak"] is False


def test_revolved_builder_diameters_not_flagged():
    g = assess_classification_evidence(
        _analysis(circles=20),
        [_dim("diameter", 80), _dim("diameter", 40),
         _dim("unknown", 60)],
        {"part_type": "revolved_shaft", "length": 80.0,
         "width": 60.0, "height": 80.0, "holes": []})
    assert g["weak"] is False


def test_engineer_confirmed_envelope_clears_envelope_rule():
    g = assess_classification_evidence(
        _analysis(lines=50, circles=2, views=2,
                  confirmed=["length", "width", "height"]),
        [_dim("unknown", 540)],
        _plate(length=120, width=120, height=37.5))
    assert g["weak"] is False


def test_bolt_circle_diameter_does_not_trip_envelope_rule():
    # Diameter callouts are excluded from the linear-envelope rule.
    g = assess_classification_evidence(
        _analysis(circles=4),
        [_dim("diameter", 300), _dim("unknown", 120)],
        _plate(length=120, width=120, height=10,
               hole_pattern_type="circular", hole_pattern_count=4))
    assert g["weak"] is False


def test_profile_holes_on_plate_do_not_count_as_modeled():
    # Silhouette hole polygons are inert on plate_with_holes (only
    # custom_profile cuts them) — they must not clear the guard.
    g = assess_classification_evidence(
        _analysis(circles=18),
        [_dim("diameter", 17), _dim("diameter", 5)],
        _plate(profile_holes=[[[0, 0], [1, 0], [1, 1]]]))
    assert g["weak"] is True
    assert g["metrics"]["modeled_circular_features"] == 0


def test_assembly_sheet_is_weak_even_with_coherent_plate():
    a = _analysis(circles=4)
    a["multipart"] = {"parts": [{"id": "1"}, {"id": "2"}]}
    g = assess_classification_evidence(
        a, [_dim("unknown", 618), _dim("diameter", 274)],
        _plate(length=618, width=274, height=274,
               holes=[{"id": "h1", "diameter": 10}]))
    assert g["weak"] is True
    assert any("assembly/weldment" in r for r in g["reasons"])


def test_bom_finish_size_table_is_assembly():
    a = _analysis(circles=30, lines=600, views=1)
    a["raw_texts"] = ["ITEM NO", "DESCRIPTION", "FINISH SIZE",
                      "Flange plate", "6Thk", "Shell plate", "2Thk"]
    g = assess_classification_evidence(
        a, [_dim("unknown", 618)],
        _plate(length=618, width=60, height=12))
    assert g["weak"] is True
    assert any("assembly/weldment" in r for r in g["reasons"])


def test_detail_title_block_is_not_assembly():
    a = _analysis(circles=4)
    a["raw_texts"] = ["ITEM NO DESCRIPTION", "DRAWING NO.",
                      "MATERIAL", "QTY", "Guide shaft", "4339-1-5"]
    g = assess_classification_evidence(
        a, [_dim("unknown", 110), _dim("diameter", 40)],
        _plate(length=110, width=40, height=40,
               holes=[{"id": "h1", "diameter": 40}]))
    assert not any("assembly" in r for r in g["reasons"])


def test_drawing_number_is_not_a_dimension():
    from app.services.ocr_engine import extract_dimensions_from_texts
    dims = extract_dimensions_from_texts(
        [{"text": "4339-11", "confidence": 0.9},
         {"text": "4339-1-5", "confidence": 0.9},
         {"text": "9.6-10.1°", "confidence": 0.9}],
        source="explicit_ocr")
    values = [d["value"] for d in dims]
    assert 2175.0 not in values
    assert any(abs(v - 9.85) < 0.01 for v in values)


def test_low_confidence_dims_do_not_trip_guard():
    g = assess_classification_evidence(
        _analysis(circles=2),
        [_dim("unknown", 540, conf=0.3),
         _dim("diameter", 17, conf=0.3)],
        _plate())
    assert g["weak"] is False
