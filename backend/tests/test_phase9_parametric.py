"""Phase 9 Step 3: parametric / symbolic table binding.

Synthetic text-element fixtures mirroring held-out catalog layouts:
model-code + description + symbol columns, dual in/mm sub-columns with a
tolerance sub-header, range/list cells, transposed symbol/value lists,
prose-only sheets. Pure-text: no PyMuPDF needed.
"""
from __future__ import annotations

try:
    import pytest
except ImportError:  # allow plain-python run while the venv installs
    import contextlib
    import re as _re

    class _PytestShim:
        @staticmethod
        @contextlib.contextmanager
        def raises(exc, match=None):
            try:
                yield
            except exc as err:
                assert match is None or _re.search(match, str(err)), str(err)
            else:
                raise AssertionError(f"expected {exc.__name__}")

    pytest = _PytestShim()  # type: ignore[assignment]

from app.services.parametric_table import (
    bind_variant,
    detect_parametric_sheet,
    numeric_value,
    parse_fit_symbol,
    symbol_of,
)


def el(text, x, y, w=None):
    w = w if w is not None else max(8.0, 5.0 * len(text))
    return {"text": text, "bbox": [x, y, x + w, y + 10]}


def row(cells, y):
    """cells: list of (text, x-centre)."""
    return [el(t, cx - max(8.0, 5.0 * len(t)) / 2, y) for t, cx in cells]


# --- fit symbols -----------------------------------------------------------

def test_fit_symbol_numeric_nominal():
    assert parse_fit_symbol("36h7") == {"nominal": 36.0, "fit_class": "h7", "symbolic": False}
    assert parse_fit_symbol("Ø25d8")["nominal"] == 25.0
    assert parse_fit_symbol("Ø25d8")["fit_class"] == "d8"


def test_fit_symbol_symbolic_nominal():
    r = parse_fit_symbol("dH7")
    assert r == {"nominal": "d", "fit_class": "H7", "symbolic": True}


def test_fit_symbol_mating_pair():
    r = parse_fit_symbol("12H7/g6")
    assert r["nominal"] == 12.0 and r["fit_class"] == "H7/g6"


def test_fit_symbol_rejects_non_fits():
    for t in ("D", "d1", "M8", "H7", "80", "RoHS", "", "36x99"):
        assert parse_fit_symbol(t) is None, t


def test_symbol_and_numeric_cells():
    assert symbol_of("D") == "D"
    assert symbol_of("dH7") == "d"
    assert symbol_of("ØD") == "D"
    assert symbol_of("mm") is None
    assert symbol_of("Code") is None
    assert numeric_value("20.5") == 20.5
    assert numeric_value("1/4") == 0.25
    assert numeric_value("15~32") is None      # range must not bind
    assert numeric_value("9,10") is None       # list must not bind
    assert numeric_value("+.000,") is None     # tolerance fragment


# --- handwheel-style table: Code | Description | D L dH7 h d1 ... ----------

def handwheel_elements():
    els = []
    # symbolic labels on the drawing area
    els += row([("D", 100), ("L", 160), ("d", 220), ("h", 280)], y=50)
    els += row([("Code", 60), ("Description", 150), ("D", 300), ("L", 350),
                ("dH7", 400), ("h", 450), ("d1", 500)], y=200)
    els += row([("CE.28501", 60), ("VAD.80-GXX1", 150), ("80", 300),
                ("48", 350), ("10", 400), ("16", 450), ("26", 500)], y=220)
    els += row([("CE.28601", 60), ("VAD.125-GXX2", 150), ("125", 300),
                ("61", 350), ("12", 400), ("18", 450), ("31", 500)], y=240)
    els += row([("CE.28731", 60), ("VAD.250-GXX2", 150), ("250", 300),
                ("81.5", 350), ("22", 400), ("28", 450), ("48", 500)], y=260)
    return els


def test_detect_handwheel_table():
    det = detect_parametric_sheet(handwheel_elements())
    assert det is not None
    assert det["symbols"] == ["D", "L", "d", "h", "d1"]
    assert det["fit_classes"] == {"d": "H7"}
    assert [v["id"] for v in det["variants"]] == ["CE.28501", "CE.28601", "CE.28731"]
    assert det["variants"][1]["values"] == {"D": 125.0, "L": 61.0, "d": 12.0,
                                            "h": 18.0, "d1": 31.0}
    assert det["confidence"] > 0.7
    assert "D" in det["evidence"]["symbol_labels_on_drawing"]


def test_bind_variant_handwheel():
    det = detect_parametric_sheet(handwheel_elements())
    bound = bind_variant(det, "CE.28601")
    assert bound["values"] == {"D": 125.0, "L": 61.0, "d": 12.0, "h": 18.0, "d1": 31.0}
    assert len(bound["dimensions"]) == 5
    d_entry = next(e for e in bound["dimensions"] if e["symbol"] == "d")
    assert d_entry["source"] == "engineer_confirmed"
    assert "d=12 mm" in d_entry["raw_text"]
    assert "CE.28601" in d_entry["raw_text"]
    assert "H7" in d_entry["raw_text"]  # fit recorded as tolerance note


def test_bind_unknown_variant_raises():
    det = detect_parametric_sheet(handwheel_elements())
    with pytest.raises(ValueError, match="Unknown variant 'NOPE'"):
        bind_variant(det, "NOPE")


# --- bushing-style table: dual in/mm sub-columns + tolerance sub-header ----

def bushing_elements():
    els = []
    els += row([("B", 300), ("D", 460), ("Weight", 600)], y=100)
    els += row([("+.000,", 270), ("+.000,", 430)], y=118)          # tolerance row
    els += row([("in.", 270), ("mm", 330), ("in.", 430), ("mm", 490)], y=136)
    els += row([("04", 60), (".2515", 270), ("6.388", 330),
                (".3760", 430), ("9.550", 490)], y=160)
    els += row([("08", 60), (".5015", 270), ("12.738", 330),
                (".6265", 430), ("15.913", 490)], y=180)
    els += row([("16", 60), ("1.0015", 270), ("25.438", 330),
                ("1.1898", 430), ("38.221", 490)], y=200)
    return els


def test_detect_dual_unit_binds_mm_subcolumn():
    det = detect_parametric_sheet(bushing_elements())
    assert det is not None
    assert det["symbols"] == ["B", "D"]
    assert det["unit"] == "mm"
    bound = bind_variant(det, "row-2")  # numeric first column is not a label
    # mm values, NOT the inch values (.5015 / .6265)
    assert bound["values"] == {"B": 12.738, "D": 15.913}


# --- plate-style: range/list cells must not bind ---------------------------

def test_range_cells_do_not_bind():
    els = []
    els += row([("A", 200), ("B", 280), ("T", 360)], y=100)
    els += row([("P1", 80), ("25", 200), ("15~32", 280), ("6", 360)], y=120)
    els += row([("P2", 80), ("38", 200), ("9,10", 280), ("9", 360)], y=140)
    det = detect_parametric_sheet(els)
    assert det is not None
    assert det["variants"][0]["values"] == {"A": 25.0, "T": 6.0}
    assert "B" not in det["variants"][1]["values"]


# --- transposed symbol/value list (flange style) ---------------------------

def test_transposed_symbol_value_list():
    els = []
    els += row([("O", 100), ("Outside", 160), ("diameter", 220), ("210", 400)], y=100)
    els += row([("R", 100), ("Raised", 160), ("face", 220), ("127", 400)], y=120)
    els += row([("f", 100), ("Raised", 160), ("height", 220), ("1.5", 400)], y=140)
    els += row([("tf", 100), ("Thickness", 160), ("26.9", 400)], y=160)
    det = detect_parametric_sheet(els)
    assert det is not None
    assert det["kind"] == "symbol_value_list"
    bound = bind_variant(det, "as-drawn")
    assert bound["values"] == {"O": 210.0, "R": 127.0, "f": 1.5, "tf": 26.9}


# --- no table -> None -------------------------------------------------------

def test_prose_sheet_no_table():
    els = []
    els += row([("Split", 100), ("plummer", 160), ("block", 230), ("housing", 300)], y=60)
    els += row([("Centre", 100), ("height", 170), ("3.74", 400), ("in", 440)], y=100)
    els += row([("Seating", 100), ("diameter", 180), ("5.906", 400), ("in", 440)], y=120)
    els += row([("Width", 100), ("of", 150), ("seat", 200), ("2.402", 400), ("in", 440)], y=140)
    assert detect_parametric_sheet(els) is None


def test_numeric_drawing_no_table():
    els = []
    els += row([("Ø36h7", 100), ("120", 250), ("45.5", 400)], y=80)
    els += row([("R5", 100), ("4x", 200), ("Ø8.5", 300)], y=140)
    assert detect_parametric_sheet(els) is None
    assert detect_parametric_sheet([]) is None


def test_second_table_stops_first():
    els = handwheel_elements()
    els += row([("Code", 60), ("D", 300), ("L", 350), ("H", 400)], y=300)
    els += row([("CE.99901", 60), ("80", 300), ("48", 350), ("30", 400)], y=320)
    els += row([("CE.99902", 60), ("100", 300), ("58", 350), ("35", 400)], y=340)
    det = detect_parametric_sheet(els)
    assert det is not None
    assert det["evidence"]["tables_found"] == 2
    # variant from the alternate table still binds
    assert bind_variant(det, "CE.99902")["values"]["H"] == 35.0


def test_real_sheet_guards():
    assert numeric_value("-.0010") is None   # tolerance limit fragment
    assert numeric_value("+0.5") is None
    assert symbol_of("of") is None and symbol_of("OF") is None
    assert symbol_of("M3") is None           # thread spec
    assert symbol_of("E10") is None          # model-ish token
    assert symbol_of("x") is None


def test_split_subscript_and_fit_headers_merge():
    els = []
    # header fragments as PDF extraction splits them: d H7 | d 1 | h 2
    els += [el("Code", 40, 100), el("D", 295, 100), el("d", 345, 100),
            el("H7", 352, 100), el("d", 395, 100), el("1", 402, 102),
            el("h", 445, 100), el("2", 452, 102)]
    els += row([("A-1", 60), ("80", 300), ("10", 350), ("26", 400), ("3.5", 450)], y=120)
    els += row([("A-2", 60), ("100", 300), ("12", 350), ("28", 400), ("4", 450)], y=140)
    det = detect_parametric_sheet(els)
    assert det is not None
    assert det["symbols"] == ["D", "d", "d1", "h2"]
    assert det["fit_classes"] == {"d": "H7"}
    assert bind_variant(det, "A-2")["values"]["d1"] == 28.0


if __name__ == "__main__":  # runnable without pytest during venv setup
    import sys
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {exc!r}")
    sys.exit(1 if failures else 0)
