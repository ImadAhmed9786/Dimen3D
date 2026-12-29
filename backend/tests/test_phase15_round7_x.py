"""Phase 15 round 7 worker X integration.

- Slotted bushing: centred P.C.D. circle is pitch geometry, not a
  Ø16 recess; drawn oval loops give recess + inner slot sizes,
  front floor/slot-wall/cavity/bore lines give depths.  No sheet
  values hardcoded in the builder.
- Thread/concentric depth blockers cite searched companion-
  elevation evidence (genuinely undetermined; questions stay).
- Single-dim detail view at a standard enlargement factor is
  detail-scaled, not a consensus scale outlier.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.vector_pdf_reconstructor import (
    reconstruct_cad_vector_pdf)

REPO = Path(__file__).resolve().parents[2]
FAIR3 = REPO / "benchmark" / "real" / "fair3-heldout-drawings" / "drawings"
FAIR1 = REPO / "benchmark" / "real" / "fair-heldout-drawings" / "drawings"


def _run(path):
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    return reconstruct_cad_vector_pdf(path, prep={})


def test_slotted_bushing_oval_recess_and_slot():
    r = _run(FAIR3 / "FAIR3_D04.pdf")
    spec = r["spec"]
    assert spec.feature_graph["source"] == \
        "vector_pdf_flanged_slotted_bushing"
    ops = {o.id: o for o in spec.operations}
    recess = ops["oval_recess"].entities[0]
    assert (recess.length, recess.width) == \
        pytest.approx((12.1, 10.0), abs=0.15)
    assert ops["oval_recess"].params["depth"] == \
        pytest.approx(3.0, abs=0.01)  # 1 above face + 2.0 deep
    slot = ops["oval_slot"].entities[0]
    assert (slot.length, slot.width) == \
        pytest.approx((8.1, 6.0), abs=0.15)
    # Slot cut from recess floor (z=12) to cavity ceiling (z=7.5).
    assert ops["oval_slot"].params["depth"] == \
        pytest.approx(4.5, abs=0.01)
    # No Ø16 recess: revolve inner radii are bore/cavity only.
    segs = spec.feature_graph["revolve_segments"]
    assert {round(s["r_in"], 2) for s in segs} <= {0.0, 4.5, 4.75}
    assert max(s["r_out"] for s in segs) == pytest.approx(10.0)
    assert "edge_slot_1" in ops and "edge_slot_2" in ops


def test_thread_blocker_cites_searched_elevation():
    r = _run(FAIR3 / "FAIR3_D02.pdf")
    missing = " ".join(r["missing_info"])
    assert "searched companion front elevation" in missing
    assert "no paired thread wall lines" in missing
    assert "confirm thread depth before VERIFIED" in missing
    assert "no standard depth has been guessed" in missing


def test_concentric_blocker_cites_searched_steps():
    r = _run(FAIR3 / "FAIR3_C02.pdf")
    missing = " ".join(r["missing_info"])
    assert "Ø31.954" in missing and "Ø32.958" in missing
    assert "searched companion-elevation evidence" in missing
    assert "drawn step diameters" in missing
    assert "axial shoulder levels" in missing
    assert "confirm whether they are counterbore/step" in missing


def test_single_dim_detail_enlargement_not_outlier():
    files = sorted(FAIR1.glob("FAIR_08*.pdf"))
    if not files:
        pytest.skip("fair drawings not present")
    from app.services.dim_line_parser import (
        parse_vector_pdf_dimensions)
    from app.services.sheet_segmenter import segment_pdf_sheet
    sheet = segment_pdf_sheet(files[0])
    res = parse_vector_pdf_dimensions(sheet, pdf_path=files[0])
    assert res["scale_calibrated"] is True
    assert not any("mismatch" in i or "disagrees" in i
                   for i in res["issues"]), res["issues"]
    d = next(d for d in res["linear_dims"]
             if d["raw_text"] == ".250")
    assert d["scale_outlier"] is False
    assert d["measured_mm"] == pytest.approx(6.35, abs=0.1)


def test_aligned_elevation_not_panel_frame():
    # Enclosure front elevation aligned x-edges with the top view
    # must not be excluded as a ruled panel/table frame.
    path = (REPO / "benchmark" / "real" / "real-drawings"
            / "real-drawings" / "drawings"
            / "partwork_electronics-enclosure-drawing.pdf")
    if not path.exists():
        pytest.skip(f"drawing not present: {path}")
    from app.services.sheet_segmenter import segment_pdf_sheet
    sheet = segment_pdf_sheet(path)
    types = [v["view_type"] for v in sheet["views"]]
    assert "top" in types and "front" in types, types
    assert not any(b["kind"] == "panel_frame"
                   for b in sheet["excluded_boxes"])
