"""Phase 34: engineer-confirmation of named depiction candidates.

Auto runs present structured candidates (value/residual/margin/role)
in the NEEDS question and model nothing; confirming a candidate
binds it feature-linked and consumes its symbols; a corrected value
that no longer matches the row symbol leaves that symbol blocking;
a candidate that is not depiction-derived in the current analysis
is never modeled.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.catalog_builder import build_catalog_candidate
from tests.test_phase33_depiction import VALS, _view

# Depiction drawn off-scale: boss measured 64 vs symbol A5=62,
# seat measured 44.5 vs symbol A4=43.  Exact modeling must refuse;
# candidates must be named for engineer confirmation.
DEP = {"views": [_view(scale=1.176, boss=64.0, seat=44.5)]}
TEXTS = ["flange unit", "4-N"]


def _cand(**kw):
    return build_catalog_candidate(
        VALS, texts=TEXTS, variant="V1", depiction=DEP, **kw)


def test_auto_presents_candidates_models_nothing():
    cand = _cand()
    assert cand is not None
    assert not cand["spec"]["operations"]
    assert set(cand["remaining_symbols"]) == {"A", "A2", "A4", "A5"}
    open_c = [c for c in cand["confirmable_candidates"]
              if c["status"] == "confirmable"]
    assert [c["role"] for c in open_c] == [
        "boss_diameter", "seat_diameter"]
    boss, seat = open_c
    assert boss["value_mm"] == 62.0 and boss["measured_mm"] == 64.0
    assert boss["symbol"] == "A5" and boss["residual_mm"] == 2.0
    assert seat["value_mm"] == 43.0 and seat["symbol"] == "A4"
    assert boss["candidate_id"] in cand["question"]
    assert "auto verdict unchanged" in cand["question"]


def test_confirm_boss_then_seat_consumes_all():
    top = _cand()["confirmable_candidates"][0]
    after_boss = _cand(confirmed_candidates=[top])
    assert after_boss["remaining_symbols"] == ["A2", "A4"]
    ops = {o["id"]: o for o in after_boss["spec"]["operations"]}
    assert ops["catalog_boss"]["entities"][0]["r"] == 31.0
    assert ops["catalog_boss"]["params"]["depth"] == 13.5
    assert after_boss["taxonomy"]["A5"]["disposition"] == \
        "modeled_confirmed"
    assert after_boss["roles"]["boss_diameter"]["symbol"] == "A5"
    seat = next(c for c in after_boss["confirmable_candidates"]
                if c["status"] == "confirmable")
    done = _cand(confirmed_candidates=[top, seat])
    assert done["remaining_symbols"] == []
    assert done["question"] is None
    ops = {o["id"]: o for o in done["spec"]["operations"]}
    assert ops["catalog_seat"]["entities"][0]["r"] == 21.5
    assert all(a["applied"]
               for a in done["confirmed_candidates_applied"])


def test_corrected_value_leaves_symbol_blocking():
    top = dict(_cand()["confirmable_candidates"][0], value_mm=63.0)
    cand = _cand(confirmed_candidates=[top])
    # Boss models at the engineer-corrected value, total height A
    # consumes, but A5=62 no longer matches and stays blocking.
    assert "A5" in cand["remaining_symbols"]
    assert "A" not in cand["remaining_symbols"]
    assert cand["roles"]["boss_diameter"]["value_mm"] == 63.0
    assert cand["roles"]["boss_diameter"]["symbol"] == \
        "engineer_confirmed"


def test_non_depiction_candidate_never_models():
    bogus = {"candidate_id": "dep_boss_diameter_999",
             "role": "boss_diameter", "value_mm": 50.0}
    cand = _cand(confirmed_candidates=[bogus])
    assert not cand["spec"]["operations"]
    assert set(cand["remaining_symbols"]) == {"A", "A2", "A4", "A5"}
    applied = cand["confirmed_candidates_applied"][0]
    assert applied["applied"] is False
    assert "not modeled" in applied["reason"]


def test_seat_confirm_without_boss_stays_blocking():
    seat = _cand()["confirmable_candidates"][1]
    cand = _cand(confirmed_candidates=[seat])
    assert not cand["spec"]["operations"]
    assert cand["confirmed_candidates_applied"][0]["applied"] is False


def test_hole_pattern_candidate_confirm():
    # Hub with depicted bolt circle/hole dia off exact scale.
    import math
    vals = {"D": 76.2, "P": 60.0, "L": 25.4, "T": 6.0}
    circles = [{"cx": 100.0, "cy": 100.0, "diameter": 76.2},
               {"cx": 100.0, "cy": 100.0, "diameter": 30.0}]
    for i in range(4):
        a = math.pi / 4 + i * math.pi / 2
        circles.append({"cx": 100 + 28.5 * math.cos(a),
                        "cy": 100 + 28.5 * math.sin(a),
                        "diameter": 5.7})
    view = {"view_type": "top", "bbox": [61.9, 61.9, 138.1, 138.1],
            "w": 76.2, "h": 76.2, "circles": circles}
    cand = build_catalog_candidate(
        vals, texts=["hub"], variant="H1",
        depiction={"views": [view]})
    assert cand is not None
    hp = [c for c in cand["confirmable_candidates"]
          if c["role"] == "hole_pattern"]
    assert hp, cand["confirmable_candidates"]
    done = build_catalog_candidate(
        vals, texts=["hub"], variant="H1",
        depiction={"views": [view]}, confirmed_candidates=hp)
    assert len(done["spec"]["holes"]) == 4
    assert all(h["diameter"] == 6.0 for h in done["spec"]["holes"])
    assert "P" not in done["remaining_symbols"]


def test_api_rejects_unknown_candidate(tmp_path):
    import fitz
    from fastapi.testclient import TestClient
    from app.database import init_db
    from app.main import app

    pdf_p = tmp_path / "plain.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=420)
    page.draw_rect(fitz.Rect(50, 50, 300, 200), color=(0, 0, 0))
    page.insert_text((60, 230), "100", fontsize=10)
    doc.save(str(pdf_p))
    doc.close()
    init_db()
    client = TestClient(app)
    with pdf_p.open("rb") as fh:
        cid = client.post(
            "/api/conversions/upload",
            files={"file": (pdf_p.name, fh, "application/pdf")},
            data={"units": "mm",
                  "projection": "third_angle"}).json()["id"]
    try:
        client.post(f"/api/conversions/{cid}/analyze")
        resp = client.post(
            f"/api/conversions/{cid}/confirm-clarifications",
            json={"confirmations": [{
                "key": "depiction_candidate",
                "candidate_id": "dep_boss_diameter_62",
                "role": "boss_diameter", "value_mm": 62.0}],
                "rebuild_solid": True})
        assert resp.status_code == 400
        assert "No confirmable depiction candidate" in \
            resp.json()["detail"]
    finally:
        client.delete(f"/api/conversions/{cid}")


def test_seat_candidate_prefers_symbol_match_over_second_largest():
    # Concentric stack: boss 65.7, cover 62.7, seat symbols
    # A5=46/A4=43 depicted at 47.5/44.5, bore 20.  The seat
    # candidate must be the symbol-matching circle, not the
    # second-largest (cover) circle.
    vals = dict(VALS, A5=46.0)
    cx = cy = 100.0
    circles = [{"cx": cx, "cy": cy, "diameter": d}
               for d in (65.7, 62.7, 47.5, 44.5, 20.0)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            circles.append({"cx": cx + sx * 32.0, "cy": cy + sy * 32.0,
                            "diameter": 12.0})
    view = {"view_type": "top", "bbox": [57.0, 57.0, 143.0, 143.0],
            "w": 86.0, "h": 86.0, "circles": circles}
    cand = build_catalog_candidate(
        vals, texts=TEXTS, variant="V1", depiction={"views": [view]})
    seat = [c for c in cand["confirmable_candidates"]
            if c["role"] == "seat_diameter"]
    assert len(seat) == 1
    assert seat[0]["symbol"] in ("A4", "A5")
    assert seat[0]["measured_mm"] < 50.0
