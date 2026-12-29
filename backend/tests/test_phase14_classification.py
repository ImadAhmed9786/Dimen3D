"""Phase 14 annotation classification (generic patterns only).

Titles / inch thread specs / quantity / thickness / dates / catalog
codes / applicability prose / reference fragments classify with values
preserved; geometric tokens bind (modeled-or-clarify downstream),
bare numbers and dimension symbols stay unclassified and BLOCKING.
"""
from app.services.callout_classifier import classify_remaining_callouts


def _classify(texts, unit="mm"):
    res = classify_remaining_callouts(
        [{"text": t, "bbox": None} for t in texts], unit_context=unit)
    cats = {x["text"]: x["category"] for x in res["non_geometric_callouts"]}
    unclassified = [x["text"] for x in res["unclassified_callouts"]]
    bound = {x["text"]: x for x in res.get("bound_callouts") or []}
    return cats, unclassified, bound


def test_product_titles_with_designation():
    titles = [
        "25.4mm DIA. ADAPTER FOR SQUARE TIP/TILT",
        "M27 MALE TO C-MOUNT FEMALE - 32MM",
        "25.4mm DIA. OPTIC MOUNTS",
        "M30.5 x 0.5 TO T-MOUNT STEP-UP ADAPTER",
        "50MM DIA. FLANGE MOUNT BRACKET",
    ]
    cats, unclassified, _ = _classify(titles)
    assert unclassified == []
    assert all(cats[t] == "product_title" for t in titles)


def test_inch_thread_specs_bind_with_values():
    cats, unclassified, bound = _classify(
        ['1"-32', '1.035" x 40TPI', '5/8-18 X 1.5" FLAT', "5/8-18"])
    assert unclassified == []
    assert bound['1"-32']["kind"] == "thread_callout"
    assert bound['1"-32']["tpi"] == 32
    assert abs(bound['1"-32']["value_mm"] - 25.4) < 1e-9
    assert bound['1.035" x 40TPI']["tpi"] == 40
    assert abs(bound['1.035" x 40TPI']["major_mm"] - 1.035 * 25.4) < 1e-9
    flat = bound['5/8-18 X 1.5" FLAT']
    assert flat["tpi"] == 18 and flat["descriptor"] == "FLAT"
    assert abs(flat["length_mm"] - 1.5 * 25.4) < 1e-9
    assert abs(flat["value_mm"] - 0.625 * 25.4) < 1e-9


def test_quantity_fragments_bind_as_places():
    _, unclassified, bound = _classify(["X2", "X4", "THRU X4", "X3 THRU"])
    assert unclassified == []
    assert bound["X2"]["quantity"] == 2
    assert bound["X4"]["quantity"] == 4
    assert bound["THRU X4"]["quantity"] == 4
    assert bound["THRU X4"]["thru"] is True
    assert all(b.get("value_mm") is None for b in bound.values())


def test_thickness_assignment_binds_as_stock():
    _, unclassified, bound = _classify(["t = 2.0", "t=3.0mm", "THK = 1.5"])
    assert unclassified == []
    assert bound["t = 2.0"]["kind"] == "stock_callout"
    assert bound["t = 2.0"]["value_mm"] == 2.0
    assert bound["t = 2.0"]["thickness_mm"] == 2.0
    assert bound["t=3.0mm"]["value_mm"] == 3.0
    # Inch-primary sheet: metric-stock-sized t is ambiguous, value
    # preserved but value_mm unresolved (clarify, never guess).
    _, _, bound_in = _classify(["t = 2.0"], unit="in")
    assert bound_in["t = 2.0"]["nominal"] == 2.0
    assert bound_in["t = 2.0"]["value_mm"] is None
    # Explicit inch thickness binds in inches.
    _, _, bound_explicit = _classify(['t = 0.08"'], unit="in")
    assert abs(bound_explicit['t = 0.08"']["value_mm"] - 0.08 * 25.4) < 1e-9


def test_revision_dates():
    cats, unclassified, _ = _classify(
        ["18 Aug 2015", "21 Oct 2014", "Aug 18, 2015", "03-Jan-2020"])
    assert unclassified == []
    assert set(cats.values()) == {"revision_table"}


def test_catalog_model_codes():
    codes = ["bkt04c", "A320U", "● SOL0U04", "0GN□KA",
             "OP-84219 (R-2L)", "OP-96436 (R-3)"]
    cats, unclassified, _ = _classify(codes)
    assert unclassified == []
    assert all(cats[c] == "catalog_meta" for c in codes)


def test_bare_catalog_number_needs_sheet_context():
    # Alone a bare integer may be a dimension: BLOCKING.
    _, unclassified, _ = _classify(["2676"])
    assert unclassified == ["2676"]
    # With catalog/title-block context on the sheet it is a product
    # number; a plausible large-part dimension (< 2000) still blocks.
    cats, unclassified, _ = _classify(["2676", "21 Oct 2014", "bkt04c"])
    assert unclassified == []
    assert cats["2676"] == "catalog_meta"
    _, unclassified, _ = _classify(["1500", "21 Oct 2014"])
    assert unclassified == ["1500"]


def test_list_markers_and_glyph_fragments():
    cats, unclassified, _ = _classify(["1.", "2.", "51.", "l l u"])
    assert unclassified == []
    assert cats["51."] == "general_note"
    assert cats["l l u"] == "glyph_symbol"


def test_motor_frame_applicability_prose():
    samples = [
        "■ For Motor Frame Size: □42 mm (□1.65 in.)",
        "■ For Motor Frame Size: □104 mm (□4.09 in.)",
        "For round shaft type motors with a frame size 104 mm",
    ]
    cats, unclassified, _ = _classify(samples)
    assert unclassified == []
    assert set(cats.values()) == {"catalog_meta"}


def test_parenthetical_reference_dimensions_bind():
    _, unclassified, bound = _classify(
        ["(0.35) (0.04)", "(4.09 in.)", "(0.04) (0.47)"])
    assert unclassified == []
    assert abs(bound["(4.09 in.)"]["value_mm"] - 4.09 * 25.4) < 1e-9
    pair = bound["(0.35) (0.04)"]
    assert pair["kind"] == "reference_dimension"
    assert [v["value"] for v in pair["values"]] == [0.35, 0.04]
    # Multi-value set must reconcile as a set downstream.
    assert pair["value_mm"] is None


def test_radius_and_merged_fragments_bind():
    _, unclassified, bound = _classify(
        ['1.14" (R)', '0.20" (R)', '× 0.14"', '0.71" 8° 3°'])
    assert unclassified == []
    assert abs(bound['1.14" (R)']["radius_mm"] - 1.14 * 25.4) < 1e-9
    assert abs(bound['0.20" (R)']["value_mm"] - 0.20 * 25.4) < 1e-9
    assert abs(bound['× 0.14"']["value_mm"] - 0.14 * 25.4) < 1e-9
    merged = bound['0.71" 8° 3°']
    assert merged["angles_deg"] == [8.0, 3.0]
    assert abs(merged["length_mm"] - 0.71 * 25.4) < 1e-9
    assert merged["value_mm"] is None  # set reconciles downstream


def test_geometric_tokens_stay_bound_not_dropped():
    _, unclassified, bound = _classify(["Ø10 THRU", "M3 x 0.5"])
    assert unclassified == []
    assert bound["Ø10 THRU"]["kind"] == "hole_callout"
    assert bound["Ø10 THRU"]["value_mm"] == 10.0
    assert bound["M3 x 0.5"]["kind"] == "thread_callout"
    assert bound["M3 x 0.5"]["pitch"] == 0.5


def test_bare_numbers_and_symbols_stay_blocking():
    blocking = [
        "25.4", "10.40", "11.00", "5.5", "36", "(25)", "R5", "Ø10",
        "D1", "L=120", "CA", "BZ", "100 x 60", "MYSTERY_SPEC_ZZ9",
        "The shaft diameter is 36 mm", "M8x1.25 pilot hole depth",
        "Weight 2.5 kg", "T = 2.0",
    ]
    _, unclassified, _ = _classify(blocking)
    assert set(unclassified) == set(blocking)
