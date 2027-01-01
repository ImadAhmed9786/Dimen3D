"""Phase 32: remaining-symbol taxonomy (assembly vs housing)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.catalog_builder import build_catalog_candidate


def test_mounted_flange_assembly_accounted_housing_blocking():
    vals = {"L": 86.0, "A": 25.5, "J": 64.0, "N": 12.0, "A1": 12.0,
            "A2": 15.0, "A0": 33.3, "B": 31.0, "S": 12.7,
            "A4": 43.0, "A5": 46.0, "A6": 8.0, "A7": 6.0, "CE": 1.0}
    cand = build_catalog_candidate(
        vals, texts=["Square flange unit", "4-N"], variant="V201")
    tax = cand["taxonomy"]
    # Bearing insert + protrusion + offset: assembly, not housing.
    assert tax["B"]["disposition"] == "assembly"
    assert tax["A0"]["category"] == "assembly_overall_height"
    assert tax["S"]["disposition"] == "assembly"
    # Housing geometry without mates stays blocking, precisely.
    assert set(cand["remaining_symbols"]) == {
        "A", "A2", "A4", "A5", "A6", "A7", "CE"}
    assert tax["A"]["category"] == "housing_total_height"
    assert "boss/seat diameter" in tax["A"]["missing"]
    assert tax["A4"]["category"] == "seat_diameter_candidate"
    assert "seat/spigot diameter" in tax["A2"]["missing"]
    assert "blocking row symbol" in cand["question"]
    # No boss guessed from total height alone.
    assert cand["spec"]["operations"] == []


def test_assembly_needs_insert_evidence():
    # A0 > A without insert width B: nothing assembly-consumed.
    vals = {"L": 86.0, "J": 64.0, "N": 12.0, "A1": 12.0,
            "A": 25.5, "A0": 33.3, "S": 12.7}
    cand = build_catalog_candidate(
        vals, texts=["Square flange unit", "4-N"], variant="Vx")
    assert "A0" in cand["remaining_symbols"]
    assert "S" in cand["remaining_symbols"]


def test_load_rating_and_coincident_plane():
    vals = {"H": 80.9625, "J": 63.5, "L": 56.3562, "A2": 9.525,
            "A": 18.2562, "A1": 9.525, "N": 7.9375, "S": 6.35,
            "E": 25.4}
    cand = build_catalog_candidate(
        vals, texts=["Two-bolt flange unit"], variant="Vg")
    assert cand["taxonomy"]["A2"]["disposition"] == "coincident"
    assert set(cand["remaining_symbols"]) == {"A", "E", "S"}
    block = build_catalog_candidate(
        {"L": 13.0, "W": 16.0, "g": 5.0, "Co": 105.0, "N": 69.0},
        texts=["Linear block"], variant="Vb")
    assert block["taxonomy"]["Co"]["disposition"] == "non_geometric"
    assert "Co" not in block["remaining_symbols"]
    # N above envelope is not assumed a rating.
    assert "N" in block["remaining_symbols"]


def test_hub_bolt_circle_blocking_precise():
    cand = build_catalog_candidate(
        {"D": 76.2, "P": 73.025, "L": 25.4, "T": 3.58},
        texts=["Weld-on hub"], variant="H1")
    assert cand["taxonomy"]["P"]["category"] == \
        "bolt_circle_diameter"
    assert "hole count" in cand["taxonomy"]["P"]["missing"]
    assert set(cand["remaining_symbols"]) == {"P", "T"}


def test_grease_and_snap_ring_text_gated():
    vals = {"L": 100.0, "W": 60.0, "H": 40.0, "G": 6.0, "K": 2.0}
    plain = build_catalog_candidate(vals, texts=["block"],
                                    variant="V1")
    assert plain["taxonomy"]["G"]["disposition"] == "blocking"
    greased = build_catalog_candidate(
        vals, texts=["block with grease nipple and snap ring"],
        variant="V1")
    # G (6) is above no thickness role here (height 40, thick=40):
    # grease fitting consumed only with text evidence.
    assert greased["taxonomy"]["G"]["disposition"] == "assembly"
    assert greased["taxonomy"]["K"]["category"] == \
        "snap_ring_groove"
