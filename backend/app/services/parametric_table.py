"""Phase 9 Step 3: parametric / symbolic table binding.

Catalog sheets dimension the drawing with letter symbols (D, L, dH7, ...)
keyed to a size table whose rows are orderable variants. This module:

- parses fit/tolerance symbols ("36h7", "Ø25d8", "dH7", "12H7/g6"),
- detects a parametric sheet from positioned text elements (symbolic labels
  on the drawing + a size table with symbol headers),
- binds an engineer-selected variant row to concrete mm values.

It never auto-picks a variant: detection only lists rows; binding requires
an explicit variant id chosen by the engineer (confirm-clarifications
{"key": "variant", "value": "<row id>"}).

Pure-text functions (parse_fit_symbol, detect_parametric_sheet,
bind_variant) have no PDF dependency and are unit-testable from synthetic
text-element fixtures. extract_text_elements uses PyMuPDF when available.

Layout logic is generic (row/column clustering of positioned words); there
is no filename/vendor recognition. Phase 40: decimal-comma tables,
unit-suffix cells, per-row unit labels, unit rows above the header,
prime symbols, OCR-confusable numerals, vector table-grid column
assignment, and cropped OCR of a detected grid region on outline-text
sheets (no extractable words). Grounded against held-out catalog types:
model-code + description + symbol columns (handwheel style), dual in/mm
sub-columns under one symbol with a tolerance sub-header row (bushing
style), range/list cells that must not bind as a single value (plate
style), and transposed symbol/value lists (flange style).
"""
from __future__ import annotations

import re
from statistics import median
from typing import Any, Optional

# --------------------------------------------------------------------------
# Fit / tolerance symbols
# --------------------------------------------------------------------------

# nominal: number ("36", "25.5") or symbolic letter(s) ("d", "D1");
# fit class: 1-2 letters + grade digits ("h7", "H7", "js6"), optionally a
# mating pair ("H7/g6"). A bare fit class ("H7") is NOT parsed: it is
# indistinguishable from a dimension symbol.
_FIT_RE = re.compile(
    r"^[Øø⌀]?\s*"
    r"(?P<nominal>\d+(?:\.\d+)?|[A-Za-z]{1,3}\d?)"
    r"\s*(?P<fit>[A-Za-z]{1,2}\d{1,2}(?:\s*/\s*[A-Za-z]{1,2}\d{1,2})?)$"
)
# ISO fit letters: holes A-Z (no I,L,O,Q,W), shafts a-z; grade 01-18.
_FIT_LETTERS = set("ABCDEFGHJKMNPRSTUVXYZabcdefghjkmnprstuvxyz")


def parse_fit_symbol(text: str) -> Optional[dict[str, Any]]:
    """Parse a fit/tolerance callout into nominal + fit class.

    "36h7"    -> {"nominal": 36.0, "fit_class": "h7", "symbolic": False}
    "Ø25d8"   -> {"nominal": 25.0, "fit_class": "d8", "symbolic": False}
    "dH7"     -> {"nominal": "d",  "fit_class": "H7", "symbolic": True}
    "12H7/g6" -> {"nominal": 12.0, "fit_class": "H7/g6", "symbolic": False}

    The nominal binds geometrically; the fit class is a non-geometric
    tolerance note. Returns None for plain symbols ("D", "d1"), threads
    ("M8"), bare fit classes ("H7") and anything else.
    """
    if not text:
        return None
    m = _FIT_RE.match(text.strip())
    if not m:
        return None
    nominal_raw, fit = m.group("nominal"), m.group("fit").replace(" ", "")
    # Validate every fit-class part: known fit letters, sane grade.
    for part in fit.split("/"):
        letters = re.match(r"[A-Za-z]+", part).group(0)
        grade = int(part[len(letters):])
        if any(c not in _FIT_LETTERS for c in letters) or grade > 18:
            return None
    if re.fullmatch(r"\d+(?:\.\d+)?", nominal_raw):
        return {"nominal": float(nominal_raw), "fit_class": fit, "symbolic": False}
    # Symbolic nominal must be short and not itself look like a fit class
    # fragment; "dH7" -> nominal "d". Reject e.g. "AB12" style tokens where
    # the nominal already carries digits and the fit is ambiguous.
    if len(nominal_raw) > 2:
        return None
    return {"nominal": nominal_raw, "fit_class": fit, "symbolic": True}


# --------------------------------------------------------------------------
# Cell classification
# --------------------------------------------------------------------------

# Words that look symbol-shaped but are units/labels, never dimension symbols.
_NON_SYMBOLS = {
    "mm", "cm", "in", "kg", "lb", "lbs", "pcs", "ref", "max", "min",
    "tol", "dim", "dia", "no", "nos", "qty", "wt", "id", "od", "thk",
    "rev", "dwg", "sheet", "scale", "date", "code", "type", "size",
    # English function words that appear in prose rows ("Centre of ...")
    "of", "to", "by", "on", "at", "is", "as", "or", "an", "be", "do",
    "if", "it", "me", "my", "so", "up", "us", "we", "am", "he", "go",
}
_SYMBOL_RE = re.compile(r"^[Øø⌀]?([A-Za-z]{1,3}\d?)$")
_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_FRACTION_RE = re.compile(r"^(\d+)/(\d+)$")
_RANGE_RE = re.compile(r"^\d+(?:\.\d+)?\s*[~\-–]\s*\d+(?:\.\d+)?$")


def _clean(token: str) -> str:
    return token.strip().strip(",;:()[]")


def symbol_of(token: str) -> Optional[str]:
    """Return the dimension symbol a token denotes, or None.

    Accepts "D", "d1", "tf", "ØD", and fit-headed symbols "dH7" -> "d"
    (the fit class is a tolerance note on that symbol). Rejects units,
    words, numbers and model codes.

    Phase 11: footnote-marked symbols ("AP∗", "U∗1") denote the bare
    symbol; Greek angle symbols ("θ", "Wθ") are symbols too. Garbled
    variant/header rows on some catalog sheets carry both.
    """
    t = _clean(token)
    t = re.sub(r"[∗*]\d*$", "", t)
    prime = t.endswith(("'", "′", "’"))
    if prime:
        t = t[:-1]
    t = re.sub(r"^([A-Za-z])_(\d)$", r"\1\2", t)
    if re.fullmatch(r"[A-Za-z]?[θφ°]", t) and t != "°":
        return t
    fit = parse_fit_symbol(t)
    if fit and fit["symbolic"]:
        return str(fit["nominal"])
    m = _SYMBOL_RE.match(t)
    if not m:
        return None
    sym = m.group(1)
    if sym.lower() in _NON_SYMBOLS:
        return None
    if re.fullmatch(r"M\d", sym):  # metric thread spec, not a symbol
        return None
    if sym == "x":  # multiplication sign in prose/callouts
        return None
    # All-caps 3-letter tokens are usually words/abbreviations (RoHS, DIN);
    # real symbols are 1-2 letters, optionally with a digit suffix.
    if len(sym) == 3 and sym.isalpha():
        return None
    return sym + "'" if prime else sym


_CONFUSABLES = {"o": "0", "O": "0", "l": "1", "I": "1", "i": "1"}


def _confusable_key(sym: str) -> str:
    return "".join(_CONFUSABLES.get(ch, ch) for ch in str(sym))


def resolve_symbol(name: Any, values: Any) -> Optional[str]:
    """Resolve a depiction symbol label to a bound variant symbol.

    Exact match wins. Otherwise glyph-OCR confusables (O/o for 0,
    l/I/i for 1) resolve only when exactly one bound symbol matches
    under that normalization (``Ao`` -> ``A0``); ambiguous or
    unmatched labels stay unbound and keep blocking.
    """
    if not name or not values:
        return None
    name = str(name).strip()
    if name in values:
        return name
    key = _confusable_key(name)
    hits = [k for k in values if _confusable_key(str(k)) == key]
    return hits[0] if len(hits) == 1 else None


def numeric_cell(token: str, decimal_comma: bool = False
                 ) -> tuple[Optional[float], Optional[str]]:
    """Parse one numeric table cell -> (value, explicit unit or None).

    Ranges ("15~32"), lists ("9,10" as one token), tolerances ("+.000,")
    and text return (None, None): they must never bind as one dimension
    value. Simple/mixed fractions ("1/4", "1-3/32") parse; parenthesised
    values ("(6.5)") parse as the secondary value they are.

    Phase 40 forms: unit-suffix cells ("100mm", "4in", '4"', "1/2\"")
    report their explicit unit so the caller can convert exactly once;
    decimal-comma cells ("100,5", "1.234,5") parse only when the table
    context proved decimal commas (a bare "9,10" stays a list);
    OCR-confusable numerals ("l00", "8O", "1O.5") repair only when the
    token is digit-shaped with at least one true digit.
    """
    t = token.strip()
    if t.startswith("(") and t.endswith(")"):
        t = t[1:-1].strip()
    t = t.rstrip("†*")
    unit = None
    m = re.fullmatch(r"(.+?)\s*(mm|millimetres?|millimeters?)", t, re.I)
    if m:
        t, unit = m.group(1).strip(), "mm"
    else:
        m = re.fullmatch(r'(.+?)\s*(in|inch|inches|"|″)', t, re.I)
        if m and re.search(r"[\d/]$", m.group(1).strip()):
            t, unit = m.group(1).strip(), "in"
    if "," in t and not decimal_comma:
        return None, None
    if t[:1] in ("+", "-"):
        return None, None  # signed fragment: tolerance limit
    if decimal_comma:
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+,\d{1,3}", t):
            return float(t.replace(".", "").replace(",", ".")), unit
        if re.fullmatch(r"\d+,\d{1,3}", t):
            return float(t.replace(",", ".")), unit
        if "," in t:
            return None, None  # list cell in a decimal-comma table
    if _RANGE_RE.match(t):
        return None, None
    if _NUMBER_RE.match(t):
        return float(t), unit
    m = _FRACTION_RE.match(t)
    if m and int(m.group(2)) != 0:
        return int(m.group(1)) / int(m.group(2)), unit
    # Mixed fractions in inch catalog tables ("1-3/32", "2-3/8") are
    # single dimension values, not ranges.
    m = re.fullmatch(r"(\d+)[- ](\d+)/(\d+)", t)
    if m:
        whole, num, den = (int(m.group(i)) for i in (1, 2, 3))
        if 0 < num < den <= 64:
            return whole + num / den, unit
    # OCR-confusable numerals: digit-shaped token, >=1 true digit,
    # confusables l/I/| -> 1, O/o/Q -> 0. Anything else stays unbound.
    if re.fullmatch(r"[0-9lIOoQ|]+(?:[.,][0-9lIOoQ|]+)?", t) \
            and any(c.isdigit() for c in t) \
            and any(c in "lIOoQ|" for c in t):
        fixed = (t.replace("l", "1").replace("I", "1").replace("|", "1")
                 .replace("O", "0").replace("o", "0").replace("Q", "0"))
        if "," in fixed and not decimal_comma:
            return None, None
        return float(fixed.replace(",", ".")), unit
    return None, None


def numeric_value(token: str, decimal_comma: bool = False) -> Optional[float]:
    """Value of one numeric cell (see numeric_cell), or None."""
    return numeric_cell(token, decimal_comma=decimal_comma)[0]


_LIST_CELL_RE = re.compile(
    r"^\d+(?:\.\d+)?(?:\s*[,·]\s*\d+(?:\.\d+)?)+$"
)


def is_range_or_list_cell(token: str, decimal_comma: bool = False) -> bool:
    """Range ("15~32") or list ("9,10") table cell.

    Phase 11: such cells are table-data evidence for row acceptance
    (some catalog variant rows are mostly ranges/lists and were being
    dropped as non-data), but they must never bind as a single value —
    they are recorded as non-binding cells on the variant instead.
    """
    t = token.strip().strip("†*")
    if decimal_comma and re.fullmatch(r"\d+,\d{1,3}", t):
        return False  # decimal-comma value, not a list
    return bool(_RANGE_RE.match(t) or _LIST_CELL_RE.match(t))


def _is_unit_token(token: str) -> Optional[str]:
    t = _clean(token).lower().rstrip(".")
    if t in ("mm", "millimetre", "millimetres", "millimeter", "millimeters"):
        return "mm"
    if t in ("in", "inch", "inches"):
        return "in"
    return None


# --------------------------------------------------------------------------
# Row clustering
# --------------------------------------------------------------------------

def _rows(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cluster text elements into visual rows by y-centre."""
    items = []
    for el in elements:
        text = str(el.get("text") or "").strip()
        bbox = el.get("bbox")
        if not text or not bbox or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = (float(v) for v in bbox)
        items.append({
            "text": text, "bbox": [x0, y0, x1, y1],
            "cx": (x0 + x1) / 2.0, "cy": (y0 + y1) / 2.0,
            "h": max(y1 - y0, 1.0),
        })
    if not items:
        return []
    # Rotated margin text has a huge bbox height; it is never table content.
    med_h = median(i["h"] for i in items)
    items = [i for i in items if i["h"] <= 3.0 * med_h]
    tol = max(2.0, 0.6 * med_h)
    rows: list[dict[str, Any]] = []
    for it in sorted(items, key=lambda i: (i["cy"], i["cx"])):
        if rows and abs(it["cy"] - rows[-1]["cy"]) <= tol:
            rows[-1]["cells"].append(it)
            n = len(rows[-1]["cells"])
            rows[-1]["cy"] += (it["cy"] - rows[-1]["cy"]) / n
        else:
            rows.append({"cy": it["cy"], "cells": [it]})
    for r in rows:
        r["cells"].sort(key=lambda c: c["cx"])
    return rows


# --------------------------------------------------------------------------
# Table detection (symbol headers across the top, variant rows below)
# --------------------------------------------------------------------------

def _header_symbols(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Symbol cells in a row, deduped by symbol (first occurrence wins).

    Adjacent fragments merge: PDF text extraction often splits subscript
    and fit suffixes into their own word ("d"+"H7" -> symbol d, fit H7;
    "d"+"1" -> symbol d1) when the gap is a few points.
    """
    cells = row["cells"]
    out, seen = [], set()
    i = 0
    while i < len(cells):
        cell = cells[i]
        sym = symbol_of(cell["text"])
        i += 1
        if not sym:
            continue
        fit = (parse_fit_symbol(_clean(cell["text"])) or {}).get("fit_class")
        if i < len(cells):
            nxt = cells[i]
            gap = nxt["bbox"][0] - cell["bbox"][2]
            nxt_text = _clean(nxt["text"])
            if gap < 6.0 and re.fullmatch(r"\d", nxt_text) and not sym[-1].isdigit():
                sym = sym + nxt_text
                i += 1
            elif gap < 6.0 and not fit and re.fullmatch(r"[A-Za-z]{1,2}\d{1,2}", nxt_text) \
                    and parse_fit_symbol(sym + nxt_text):
                fit = nxt_text
                i += 1
        if sym not in seen:
            seen.add(sym)
            out.append({"symbol": sym, "cx": cell["cx"], "cell": cell,
                        "fit_class": fit})
    return out


def _column_tolerance(headers: list[dict[str, Any]]) -> float:
    xs = sorted(h["cx"] for h in headers)
    if len(xs) < 2:
        return 40.0
    gaps = [b - a for a, b in zip(xs, xs[1:]) if b > a]
    return max(18.0, 0.5 * median(gaps)) if gaps else 40.0



# --------------------------------------------------------------------------
# Vector table grid (Phase 40)
# --------------------------------------------------------------------------

def _norm_segments(lines) -> list[tuple[float, float, float, float]]:
    out = []
    for ln in lines or []:
        try:
            if isinstance(ln, dict):
                if "x1" in ln:
                    out.append((float(ln["x1"]), float(ln["y1"]),
                                float(ln["x2"]), float(ln["y2"])))
                elif ln.get("p1") and ln.get("p2"):
                    out.append((float(ln["p1"][0]), float(ln["p1"][1]),
                                float(ln["p2"][0]), float(ln["p2"][1])))
            elif len(ln) == 4:
                out.append(tuple(float(v) for v in ln))
        except (TypeError, ValueError, KeyError, IndexError):
            continue
    return out


def detect_table_grid_regions(lines) -> list[dict[str, Any]]:
    """Ruled-table regions from vector line segments.

    A region is a set of >=4 horizontal rules sharing (nearly) the
    same x-extent, crossed by >=4 vertical rules spanning the
    region height -- the geometry of a ruled size table, distinct
    from drawing geometry whose lines do not share extents.
    Returns regions sorted by cell count, each
    {"bbox", "verticals": [x...], "horizontals": [y...]}.
    """
    segs = _norm_segments(lines)
    horiz, vert = [], []
    for x1, y1, x2, y2 in segs:
        if abs(y1 - y2) <= 1.5 and abs(x2 - x1) >= 60.0:
            horiz.append((min(x1, x2), max(x1, x2), (y1 + y2) / 2.0))
        elif abs(x1 - x2) <= 1.5 and abs(y2 - y1) >= 24.0:
            vert.append(((x1 + x2) / 2.0, min(y1, y2), max(y1, y2)))
    if len(horiz) < 4 or len(vert) < 4:
        return []
    # Group horizontals by shared x-extent (3 pt tolerance).
    groups: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    for h in horiz:
        groups.setdefault((round(h[0] / 3.0), round(h[1] / 3.0)),
                          []).append(h)
    regions = []
    for hs in groups.values():
        ys = sorted({round(h[2], 1) for h in hs})
        # Cluster y within 2 pt.
        clustered: list[float] = []
        for y in ys:
            if clustered and y - clustered[-1] <= 2.0:
                continue
            clustered.append(y)
        if len(clustered) < 4:
            continue
        x0 = median([h[0] for h in hs]); x1 = median([h[1] for h in hs])
        y0, y1 = clustered[0], clustered[-1]
        if x1 - x0 < 120.0 or y1 - y0 < 45.0:
            continue
        row_h = [b - a for a, b in zip(clustered, clustered[1:])]
        if not (6.0 <= median(row_h) <= 60.0):
            continue
        xs = []
        for vx, vy0, vy1 in vert:
            if x0 - 3.0 <= vx <= x1 + 3.0 \
                    and vy0 <= y0 + 4.0 and vy1 >= y1 - 4.0:
                xs.append(round(vx, 1))
        xs = sorted(set(xs))
        clustered_x: list[float] = []
        for x in xs:
            if clustered_x and x - clustered_x[-1] <= 2.0:
                continue
            clustered_x.append(x)
        if len(clustered_x) < 4:
            continue
        col_w = [b - a for a, b in zip(clustered_x, clustered_x[1:])]
        if median(col_w) < 14.0:
            continue
        regions.append({
            "bbox": [x0, y0, x1, y1],
            "verticals": clustered_x,
            "horizontals": clustered,
            "cells": (len(clustered_x) - 1) * (len(clustered) - 1),
        })
    regions.sort(key=lambda r: -r["cells"])
    # Drop regions contained in a larger one.
    kept = []
    for r in regions:
        if any(k["bbox"][0] <= r["bbox"][0] + 2
               and k["bbox"][1] <= r["bbox"][1] + 2
               and k["bbox"][2] >= r["bbox"][2] - 2
               and k["bbox"][3] >= r["bbox"][3] - 2 for k in kept):
            continue
        kept.append(r)
    return kept


def _grid_column_intervals(grid, headers):
    """symbol -> (x_lo, x_hi) when headers sit in distinct grid columns."""
    if not grid:
        return {}
    best = {}
    for region in grid:
        verts = region["verticals"]
        mapping = {}
        used = set()
        for h in headers:
            for i in range(len(verts) - 1):
                if verts[i] - 2.0 <= h["cx"] <= verts[i + 1] + 2.0 \
                        and i not in used:
                    mapping[h["symbol"]] = (verts[i], verts[i + 1])
                    used.add(i)
                    break
        if len(mapping) > len(best):
            best = mapping
    return best if len(best) >= 2 else {}


def _parse_table(rows: list[dict[str, Any]], header_idx: int,
                 grid=None, decimal_comma: bool = False) -> Optional[dict[str, Any]]:
    def _num(tok):
        return numeric_value(tok, decimal_comma=decimal_comma)
    def _cell(tok):
        return numeric_cell(tok, decimal_comma=decimal_comma)
    headers = _header_symbols(rows[header_idx])
    if len(headers) < 2:
        return None
    syms = [h["symbol"] for h in headers]
    if len(syms) >= 6 and all(len(x) == 1 and x.isupper() for x in syms):
        span = ord(syms[-1]) - ord(syms[0]) + 1
        if span > 0 and len(syms) / span >= 0.8:
            return None  # section markers (A B C D ...), not a size table
    tol = _column_tolerance(headers)
    first_col_x = min(h["cx"] for h in headers)

    # Sub-header rows (units / tolerances) directly under the header:
    # map unit tokens to symbol columns. A symbol with both an "in" and a
    # "mm" sub-column binds from the mm sub-column only -- binding the inch
    # column as mm would be a silent 25.4x error.
    subcol_x: dict[str, float] = {}   # symbol -> x of the column to bind
    unit = "unknown"
    notes: list[str] = []
    # Phase 40: unit row ABOVE the symbol header (unit tokens aligned
    # to columns, or one explicit mm/inch token for the whole table;
    # a bare "in" is a preposition in prose, never table-unit proof).
    for _above in range(max(0, header_idx - 2), header_idx):
        _units = [(c, _is_unit_token(c["text"]))
                  for c in rows[_above]["cells"]]
        _units = [(c, u) for c, u in _units if u]
        if len(_units) >= 2:
            _aligned = [(c, u) for c, u in _units
                        if min(abs(h["cx"] - c["cx"]) for h in headers) <= tol]
            if len(_aligned) >= 2:
                _seen = {u for _, u in _aligned}
                unit = "mm" if "mm" in _seen else "in"
                notes.append("unit row above header")
        elif len(_units) == 1 and _units[0][0]["text"].strip().lower() \
                .rstrip(".") in ("mm", "inch", "inches", "millimetre",
                                 "millimetres", "millimeter",
                                 "millimeters"):
            unit = _units[0][1]
            notes.append("unit token above header")
    idx = header_idx + 1
    scanned = 0
    while idx < len(rows) and scanned < 6:
        row = rows[idx]
        units = [(c, _is_unit_token(c["text"])) for c in row["cells"]]
        units = [(c, u) for c, u in units if u]
        numeric_cells = [c for c in row["cells"]
                         if _num(c["text"]) is not None
                         or is_range_or_list_cell(c["text"], decimal_comma)]
        tol_like = any(c["text"].startswith(("+", "±")) for c in row["cells"])
        if units and len(numeric_cells) <= len(units):
            by_symbol: dict[str, list[tuple[float, str]]] = {}
            for cell, u in units:
                nearest = min(headers, key=lambda h: abs(h["cx"] - cell["cx"]))
                if abs(nearest["cx"] - cell["cx"]) <= tol:
                    by_symbol.setdefault(nearest["symbol"], []).append((cell["cx"], u))
            header_x = {h["symbol"]: h["cx"] for h in headers}
            for sym, cols in by_symbol.items():
                mm_cols = [x for x, u in cols if u == "mm"]
                if mm_cols and len(cols) > 1:
                    subcol_x[sym] = min(mm_cols, key=lambda x: abs(x - header_x[sym]))
                    notes.append(f"{sym}: dual-unit columns, binding mm sub-column")
                elif cols:
                    subcol_x.setdefault(sym, cols[0][0])
            seen_units = {u for _, u in units}
            unit = "mm" if "mm" in seen_units else "in"
            idx += 1
            scanned += 1
            continue
        if tol_like:
            notes.append("tolerance sub-header row skipped")
            idx += 1
            scanned += 1
            continue
        if len(numeric_cells) < max(2, (len(headers) + 1) // 2):
            # Non-data row between header and data (part-number headings,
            # notes): skip it while looking for the unit row.
            idx += 1
            scanned += 1
            continue
        break

    # Effective bind-column x per symbol.
    bind_x = {h["symbol"]: subcol_x.get(h["symbol"], h["cx"]) for h in headers}
    symbols = [h["symbol"] for h in headers]
    # Phase 40: ruled-grid column intervals assign cells by the column
    # they physically sit in (right-aligned values far from a header
    # centre, uneven column widths); nearest-centre stays fallback.
    grid_cols = _grid_column_intervals(grid, headers)
    if grid_cols:
        notes.append(f"vector grid columns for {len(grid_cols)} symbol(s)")
    min_numeric = max(2, (len(symbols) + 1) // 2)

    variants: list[dict[str, Any]] = []
    table_cells = list(rows[header_idx]["cells"])
    deviations: list[float] = []
    used_ids: set[str] = set()
    misses = 0
    while idx < len(rows) and misses < 2:
        row = rows[idx]
        idx += 1
        # Phase 25: alternate-unit / model-code sub-rows sit between
        # data rows on dual-unit catalog tables; they are misses, not
        # table end. A prose row (>=5 alphabetic words, <2 numerics)
        # does end the table.
        _alpha_words = sum(
            1 for c in row["cells"]
            if re.fullmatch(r"[A-Za-z]{2,}", c["text"].strip()))
        _num_cells = sum(
            1 for c in row["cells"]
            if _num(c["text"]) is not None)
        if variants and _alpha_words >= 5 and _num_cells < 2:
            break
        # A fresh symbol-header row starts the next table; stop here.
        row_syms = {h["symbol"] for h in _header_symbols(row)}
        if len(row_syms) >= 2 and len(row_syms & set(symbols)) >= min(3, len(symbols)):
            break
        if len(row_syms) >= 3 and not any(
            _num(c["text"]) is not None for c in row["cells"]
        ):
            break
        # Per symbol, the numeric cell closest to its bind column wins.
        # (First-match would let a neighbouring inch sub-column cell steal
        # the slot from the mm cell it sits next to.)
        numeric_cells = []
        for j, c in enumerate(row["cells"]):
            v, cell_unit = _cell(c["text"])
            if v is None:
                continue
            if j > 0 and row["cells"][j - 1]["text"] in ("-", "–", "+") \
                    and c["bbox"][0] - row["cells"][j - 1]["bbox"][2] < 8.0:
                continue  # split tolerance limit, e.g. "-" ".0010"
            numeric_cells.append((v, c, cell_unit))
        values: dict[str, float] = {}
        value_units: dict[str, str] = {}
        for v, c, cell_unit in numeric_cells:
            sym = None
            dev = None
            for gsym, (lo, hi) in grid_cols.items():
                if lo - 2.0 <= c["cx"] <= hi + 2.0:
                    sym, dev = gsym, 0.0
                    break
            if sym is None:
                sym = min(symbols, key=lambda s_: abs(bind_x[s_] - c["cx"]))
                dev = abs(bind_x[sym] - c["cx"])
                if dev > tol:
                    continue
            prev = values.get(sym)
            if prev is None or dev < prev[0]:
                values[sym] = (dev, v)
                if cell_unit:
                    value_units[sym] = cell_unit
                else:
                    value_units.pop(sym, None)
        deviations.extend(dev for dev, _ in values.values())
        values = {sym: v for sym, (dev, v) in values.items()}
        # Phase 11: range/list cells count as data evidence for row
        # acceptance but never bind; record them as non-binding cells.
        non_binding: dict[str, str] = {}
        for c in row["cells"]:
            if not is_range_or_list_cell(c["text"], decimal_comma):
                continue
            sym = min(symbols, key=lambda s_: abs(bind_x[s_] - c["cx"]))
            if abs(bind_x[sym] - c["cx"]) <= tol and sym not in values:
                non_binding.setdefault(sym, c["text"].strip())
        if not values or len(values) + len(non_binding) < min_numeric:
            # Alternate-unit/model sub-row: model-code cell(s), few
            # numerics, no prose words. Skip without counting a miss
            # (dual-unit tables interleave these between data rows).
            _model_cells = sum(
                1 for c in row["cells"]
                if re.fullmatch(r"[A-Z]{2,6}\d{2}[-\dA-Z]*",
                                c["text"].strip()))
            if variants and _model_cells >= 1 and _num_cells <= 2 \
                    and _alpha_words < 3:
                continue
            misses += 1
            continue
        misses = 0
        # Phase 40: per-row unit label in the label zone ("P1 mm ...",
        # "P1 in ...") -- alternating dual-unit rows for one variant.
        _row_units = {_is_unit_token(c["text"]) for c in row["cells"]
                      if c["cx"] < first_col_x + tol / 2
                      and _is_unit_token(c["text"])}
        row_unit = _row_units.pop() if len(_row_units) == 1 else None
        label_cells = [c["text"] for c in row["cells"]
                       if c["cx"] < first_col_x - tol / 2
                       and not _is_unit_token(c["text"])
                       and _num(c["text"]) is None
                       and not is_range_or_list_cell(c["text"], decimal_comma)
                       and c["text"].strip() not in ("—", "–", "-", "∗", "*")
                       and not re.fullmatch(r"[\ue000-\uf8ff\ufffd\s—–-]+",
                                            c["text"].strip())]
        label = " ".join(label_cells).strip()
        vid = label_cells[0] if label_cells else f"row-{len(variants) + 1}"
        if vid in used_ids and not row_unit:
            vid = f"{vid}#{len(variants) + 1}"
        used_ids.add(vid)
        table_cells.extend(row["cells"])
        variant: dict[str, Any] = {
            "id": vid,
            "label": label or vid,
            "values": {s: values[s] for s in symbols if s in values},
        }
        if non_binding:
            variant["non_binding_cells"] = non_binding
        if row_unit:
            variant["unit"] = row_unit
        if value_units:
            variant["_cell_units"] = value_units
        variants.append(variant)

    if not variants:
        return None
    # Phase 40: same variant id in mm and inch rows merges to the mm
    # row when shared symbols validate the 25.4 ratio; an unvalidated
    # inch row keeps its own unit-suffixed id and binds converted --
    # it never masquerades as an mm row.
    _merged: list[dict[str, Any]] = []
    for _v in variants:
        _twin = next((m for m in _merged if m["id"] == _v["id"]), None)
        if _twin is None:
            _merged.append(_v)
            continue
        _pair = {_twin.get("unit"), _v.get("unit")}
        if _pair == {"mm", "in"}:
            _mm = _twin if _twin.get("unit") == "mm" else _v
            _in = _v if _mm is _twin else _twin
            _ratios = [_mm["values"][k] / _in["values"][k]
                       for k in _mm["values"]
                       if k in _in["values"] and _in["values"][k] > 0]
            if len(_ratios) >= 2 and 20.0 <= median(_ratios) <= 30.0:
                notes.append(f"{_v['id']}: dual-unit rows merged "
                             "(mm row kept, ratio validated)")
                if _mm is _v:
                    _merged[_merged.index(_twin)] = _v
                continue
            _in["id"] = f"{_in['id']}-in"
            _in["label"] = f"{_in.get('label') or _in['id']} (inch row)"
            notes.append(f"{_in['id']}: inch row kept separate, "
                         "binds x25.4")
            if _in is _v:
                _merged.append(_v)
            continue
        _v["id"] = f"{_v['id']}#{len(_merged) + 1}"
        _merged.append(_v)
    variants = _merged
    # Phase 40: explicit unit-suffix cells. Unanimous suffix sets the
    # table unit; mixed suffixes convert inch cells to mm exactly
    # once here and the table binds as mm.
    _suffix_units = {u for v in variants
                     for u in (v.get("_cell_units") or {}).values()}
    if len(_suffix_units) == 1:
        unit = _suffix_units.pop()
        notes.append(f"unit-suffix cells prove table unit {unit}")
    elif len(_suffix_units) > 1:
        for v in variants:
            for sym, u in (v.get("_cell_units") or {}).items():
                if u == "in" and sym in v["values"]:
                    v["values"][sym] = round(v["values"][sym] * 25.4, 4)
        unit = "mm"
        notes.append("mixed unit-suffix cells converted to mm")
    for v in variants:
        v.pop("_cell_units", None)
    # Phase 25: variant ids must be real row identities. A label that
    # is itself a dimension symbol, a repeated family prefix with a
    # #n suffix, or shared by every row is not a SKU: rename to an
    # honest row-N id and put the distinguishing values in the label.
    _ids = [v["id"] for v in variants]
    for _n, _v in enumerate(variants, 1):
        _vid = _v["id"]
        if _vid in symbols or "#" in _vid or (
                len(variants) > 1 and _ids.count(_vid) > 1):
            _summary = ", ".join(
                f"{k}={val:g}" for k, val
                in list(_v["values"].items())[:4])
            _v["label"] = (f"Row {_n} ({_v.get('label') or _vid}"
                           + (f"; {_summary}" if _summary else "")
                           + ")")
            _v["id"] = f"row-{_n}"
    if len(variants) == 1 and len(symbols) < 4:
        return None
    if len(variants) >= 3:
        # Prose rows can fake a table; real size tables have aligned
        # numeric columns and values that actually vary by row.
        if deviations and median(deviations) > 15.0:
            return None
        tuples = {tuple(sorted(v["values"].items())) for v in variants}
        if len(tuples) == 1:
            return None
        all_values = [val for v in variants for val in v["values"].values()]
        if all_values:
            most_common = max(set(all_values), key=all_values.count)
            if all_values.count(most_common) / len(all_values) > 0.8:
                return None  # e.g. fraction numerators faking a table
    return {
        "symbols": symbols,
        "fit_classes": {h["symbol"]: h["fit_class"] for h in headers if h["fit_class"]},
        "variants": variants,
        "unit": unit,
        "header_row_y": rows[header_idx]["cy"],
        "notes": notes,
        "kind": "size_table",
        "bbox": [
            min(c["bbox"][0] for c in table_cells),
            min(c["bbox"][1] for c in table_cells),
            max(c["bbox"][2] for c in table_cells),
            max(c["bbox"][3] for c in table_cells),
        ] if table_cells else None,
    }


def _parse_transposed(rows: list[dict[str, Any]],
                      decimal_comma: bool = False) -> Optional[dict[str, Any]]:
    """Symbol/value list: rows of "<symbol> <description...> <value>".

    Single-size sheets list dimensions this way instead of a variant table.
    Requires >=3 x-aligned symbol+value rows with unique symbols; the one
    variant is "as-drawn" and still needs engineer confirmation.
    """
    pairs = []  # (sym, val, sym_x, val_x, explicit unit)
    for row in rows:
        sym_cells = [(symbol_of(c["text"]), c) for c in row["cells"]]
        sym_cells = [(s, c) for s, c in sym_cells if s]
        num_cells = [(numeric_cell(c["text"], decimal_comma), c)
                     for c in row["cells"]]
        num_cells = [((v, u), c) for (v, u), c in num_cells
                     if v is not None]
        if len(sym_cells) != 1 or not num_cells:
            continue
        sym, scell = sym_cells[0]
        right = [(vu, c) for vu, c in num_cells
                 if c["cx"] > scell["cx"] + 10]
        if not right:
            continue
        (val, vunit), vcell = right[0]
        pairs.append((sym, val, scell["cx"], vcell["cx"], vunit))
    if len(pairs) < 3:
        return None
    # Keep the largest x-aligned cluster (same symbol column position).
    best = []
    for p in pairs:
        cluster = [q for q in pairs if abs(q[2] - p[2]) <= 25.0]
        if len(cluster) > len(best):
            best = cluster
    values: dict[str, float] = {}
    _units = {u for *_, u in best if u}
    for sym, val, _, _, _u in best:
        if sym in values and values[sym] != val:
            return None  # conflicting values for one symbol: do not guess
        values[sym] = val
    if len(values) < 3:
        return None
    return {
        "symbols": list(values),
        "fit_classes": {},
        "variants": [{"id": "as-drawn", "label": "As drawn (single size)",
                      "values": values}],
        "unit": _units.pop() if len(_units) == 1 else "unknown",
        "header_row_y": None,
        "notes": ["transposed symbol/value list, single size"],
        "kind": "symbol_value_list",
    }


def detect_parametric_sheet(
    text_elements: list[dict[str, Any]],
    grid_lines=None,
) -> Optional[dict[str, Any]]:
    """Detect a parametric sheet from positioned text elements.

    text_elements: [{"text": str, "bbox": [x0, y0, x1, y1]}, ...] in page
    points, top-left origin (PyMuPDF convention).

    Returns None when no size table / symbol-value list is found.
    Otherwise:
      {"symbols": [...], "variants": [{"id", "label", "values"}...],
       "confidence": 0..1, "unit": "mm"|"in"|"unknown",
       "fit_classes": {symbol: fit}, "tables": [all tables found],
       "evidence": {...}}
    Top-level fields describe the largest table; "tables" lists every
    table on the sheet so the coordinator can clarify across families.
    Never auto-picks a variant.
    """
    if not text_elements:
        return None
    rows = _rows(text_elements)
    if not rows:
        return None
    grid = detect_table_grid_regions(grid_lines) if grid_lines else []

    def _collect(decimal_comma: bool):
        found = []
        for i, row in enumerate(rows):
            if len(_header_symbols(row)) >= 2:
                table = _parse_table(rows, i, grid=grid,
                                     decimal_comma=decimal_comma)
                if table:
                    found.append(table)
        return found

    tables = _collect(False)
    # Phase 40: decimal-comma tables parse only on table-level proof
    # (>=3 comma-decimal cells, no dot-decimal cells competing), and
    # only when that reading finds a strictly better table than the
    # list reading -- "9,10" hole lists never become 9.10.
    _texts = [str(e.get("text") or "") for e in text_elements]
    _comma = sum(1 for t in _texts
                 if re.fullmatch(r"\d+,\d{1,2}", t.strip()))
    _dot = sum(1 for t in _texts
               if re.fullmatch(r"\d+\.\d+", t.strip()))
    if _comma >= 3 and _dot == 0:
        _alt = _collect(True)
        def _score(ts):
            return max((len(t["variants"]) * len(t["symbols"])
                        for t in ts), default=0)
        if _score(_alt) > _score(tables):
            tables = _alt
            for t in tables:
                t["notes"].append("decimal-comma table values")
    if not tables and _comma >= 3 and _dot == 0:
        _tr = _parse_transposed(rows, decimal_comma=True)
        if _tr:
            tables = [_tr]
    # Drop tables wholly contained in a bigger one (same variants re-found
    # from a sub-header row that also carries symbols).
    tables.sort(key=lambda t: len(t["variants"]) * min(len(t["symbols"]), 8),
                reverse=True)
    deduped: list[dict[str, Any]] = []
    for t in tables:
        ids = {v["id"] for v in t["variants"]}
        if any(ids and ids <= {v["id"] for v in d["variants"]}
               and set(t["symbols"]) <= set(d["symbols"]) for d in deduped):
            continue
        deduped.append(t)
    tables = deduped

    if not tables:
        transposed = _parse_transposed(rows)
        if transposed:
            tables = [transposed]
    if not tables:
        return None

    best = tables[0]
    # Standalone symbolic labels outside the table header row(s): evidence
    # the drawing itself is dimensioned by these symbols.
    header_ys = {t["header_row_y"] for t in tables if t["header_row_y"] is not None}
    label_symbols: set[str] = set()
    for row in rows:
        if any(abs(row["cy"] - y) < 1.0 for y in header_ys):
            continue
        for cell in row["cells"]:
            sym = symbol_of(cell["text"])
            if sym and sym in best["symbols"]:
                label_symbols.add(sym)

    n_sym, n_var = len(best["symbols"]), len(best["variants"])
    confidence = 0.45
    confidence += 0.15 if n_sym >= 3 else 0.05
    confidence += 0.15 if n_var >= 3 else (0.08 if n_var == 2 else 0.0)
    confidence += 0.15 * (len(label_symbols) / max(n_sym, 1))
    confidence += 0.10 if best["unit"] != "unknown" else 0.0
    completeness = (sum(len(v["values"]) for v in best["variants"])
                    / max(1, n_var * n_sym))
    confidence *= 0.7 + 0.3 * completeness
    if n_var == 1:
        confidence = min(confidence, 0.75)
    if best["kind"] == "symbol_value_list":
        confidence = min(confidence, 0.7)

    return {
        "symbols": best["symbols"],
        "variants": best["variants"],
        "confidence": round(min(confidence, 0.98), 3),
        "unit": best["unit"],
        "fit_classes": best["fit_classes"],
        "kind": best["kind"],
        "bbox": best.get("bbox"),
        "tables": tables,
        "evidence": {
            "tables_found": len(tables),
            "symbol_labels_on_drawing": sorted(label_symbols),
            "header_row_y": best["header_row_y"],
            "notes": best["notes"],
            "unit_assumed_mm": best["unit"] == "unknown",
        },
    }


# --------------------------------------------------------------------------
# Variant binding (engineer-selected row only)
# --------------------------------------------------------------------------

def _table_factor(table: dict[str, Any], variant: dict[str, Any],
                  units_hint: Optional[str]) -> tuple[float, str]:
    """mm conversion factor for one variant row of one table.

    Explicit table unit wins. Unknown unit: dual-row evidence (a
    sibling row whose shared-symbol values are ~25.4x this row's)
    proves this row is the inch row; failing that, an engineer-
    confirmed inch sheet whose row values are inch-sized (median
    <= 10) binds as inches. Otherwise values stay as printed (mm
    assumed, named in notes) -- never a silent 25.4x guess on
    mm-sized values.
    """
    unit = table.get("unit") or "unknown"
    vals = {k: float(v) for k, v in (variant.get("values") or {}).items()}
    # Phase 40: an explicit per-row unit label is the strongest unit
    # evidence for that row; it beats header/sibling inference.
    if variant.get("unit") == "in":
        return 25.4, "per-row unit label in"
    if variant.get("unit") == "mm":
        return 1.0, "per-row unit label mm"
    # Phase 31: dual-unit tables interleave mm and inch rows under one
    # header; the header unit describes only one row family. A sibling
    # row at ~25.4x (or ~1/25.4x) on >=3 shared symbols proves which
    # family this row belongs to and overrides the header unit --
    # otherwise an mm row under an inch header converts twice.
    for other in table.get("variants") or []:
        if other is variant:
            continue
        ratios = [float(other["values"][k]) / v
                  for k, v in vals.items()
                  if v > 0 and k in (other.get("values") or {})
                  and float(other["values"][k]) > 0]
        if len(ratios) >= 3 and 20.0 <= median(ratios) <= 30.0:
            return 25.4, "dual-unit sibling row ~25.4x (inch row)"
        if len(ratios) >= 3 and 1.0 / 30.0 <= median(ratios) <= 1.0 / 20.0:
            return 1.0, "dual-unit sibling row ~1/25.4x (mm row)"
    if unit == "in":
        # An mm row under an inch header (dual-unit table, sibling
        # ratio not clean): dimension-scale median far beyond any
        # inch catalog row means values are already mm.
        if vals and median(list(vals.values())) > 25.0:
            return 1.0, "inch header but mm-sized row (median > 25)"
        return 25.4, "table unit in"
    if unit == "mm":
        return 1.0, "table unit mm"
    if units_hint == "in" and vals and median(list(vals.values())) <= 10.0:
        return 25.4, "engineer-confirmed inch sheet, inch-sized row"
    return 1.0, "unit unknown, values as printed (mm assumed)"


def bind_variant(detection: dict[str, Any], variant_id: str,
                 units_hint: Optional[str] = None) -> dict[str, Any]:
    """Bind an engineer-selected variant row to concrete mm values.

    Phase 29: the same variant id may appear in several tables on
    one sheet (geometry table + load/thread table); symbols merge
    across tables, and a symbol with conflicting values across
    tables is ambiguous -- excluded and named, never guessed.
    Dual-unit sibling rows fill symbols missing from the selected
    (inch) row from the metric row when shared symbols validate
    the 25.4 ratio. Inch rows convert x25.4 (see _table_factor).

    Returns {"variant_id", "label", "values", "dimensions",
    "ambiguous_symbols", "unit_evidence"}. Raises ValueError for
    an unknown variant id.
    """
    if not detection or not detection.get("variants"):
        raise ValueError("No parametric variants detected on this sheet.")
    tables = detection.get("tables") or [{
        "symbols": detection.get("symbols") or [],
        "variants": detection["variants"],
        "unit": detection.get("unit") or "unknown",
        "fit_classes": detection.get("fit_classes") or {},
    }]
    merged: dict[str, tuple[float, str]] = {}
    ambiguous: list[str] = []
    label = variant_id
    unit_evidence: list[str] = []
    found = False
    for table in tables:
        variant = next((v for v in table.get("variants") or []
                        if v["id"] == variant_id), None)
        if variant is None:
            continue
        found = True
        label = variant.get("label", variant_id)
        factor, why = _table_factor(table, variant, units_hint)
        unit_evidence.append(why)
        row = {k: float(v) * factor
               for k, v in (variant.get("values") or {}).items()}
        # Dual-unit sibling fill: symbols absent from this row but
        # present in a ~25.4x sibling row bind from that row (mm).
        if factor != 1.0:
            for other in table.get("variants") or []:
                if other is variant:
                    continue
                ratios = [float(other["values"][k]) /
                          float(variant["values"][k])
                          for k in variant.get("values") or {}
                          if float(variant["values"][k]) > 0
                          and k in (other.get("values") or {})]
                if len(ratios) >= 3 and 20.0 <= median(ratios) <= 30.0:
                    for k, v in (other.get("values") or {}).items():
                        if k not in row:
                            row[k] = float(v)
                            unit_evidence.append(
                                f"{k} filled from dual-unit sibling row")
                    break
        _tsize = len(table.get("symbols") or row)
        for symbol, value_mm in row.items():
            if symbol in ambiguous:
                continue
            if symbol in merged and abs(merged[symbol][0] - value_mm) > 0.1:
                # Phase 31: spurious sub-tables (load-rating/mass
                # columns re-parsed as symbols) conflict with the
                # geometry table and used to exclude the envelope
                # symbol itself. A conflict resolves only when one
                # side is clearly the geometry table: >=3x symbols,
                # or the other value is load-scale (>2000) while
                # this one is dimension-scale. Comparable geometry
                # tables stay ambiguous and excluded.
                _prev_v, _prev_why, _prev_size = merged[symbol]
                if _tsize >= 3 * _prev_size or (
                        _prev_v > 2000.0 >= value_mm):
                    merged[symbol] = (round(value_mm, 4),
                                      why + "; geometry table wins "
                                      "over sub-table conflict",
                                      _tsize)
                    unit_evidence.append(
                        f"{symbol}: geometry-table value wins over "
                        "conflicting sub-table")
                elif _prev_size >= 3 * _tsize or (
                        value_mm > 2000.0 >= _prev_v):
                    unit_evidence.append(
                        f"{symbol}: geometry-table value wins over "
                        "conflicting sub-table")
                else:
                    ambiguous.append(symbol)
                    del merged[symbol]
            elif symbol not in merged:
                merged[symbol] = (round(value_mm, 4), why, _tsize)
    if not found:
        available = [v["id"] for v in detection["variants"]]
        raise ValueError(
            f"Unknown variant '{variant_id}'. Available variants: "
            + ", ".join(available))
    fit_classes = detection.get("fit_classes") or {}
    values: dict[str, float] = {}
    dimensions: list[dict[str, Any]] = []
    # Load-rating/mass columns bound as symbols (values in the
    # thousands beside dimension-scale row values) are not mm
    # dimensions; exclude and name them, never model them.
    _med = median([v for v, _, _ in merged.values()]) if merged else 0
    non_geometric = [s for s, (v, _, _) in merged.items()
                     if v > 2000.0 and _med < 500.0]
    for _s in non_geometric:
        del merged[_s]
    for symbol, (value_mm, why, _sz) in merged.items():
        values[symbol] = value_mm
        fit = fit_classes.get(symbol)
        fit_note = f" fit {fit} (non-geometric tolerance)" if fit else ""
        dimensions.append({
            "id": f"eng_param_{symbol}",
            "label": f"{symbol} (parametric variant {variant_id})",
            "kind": "parametric_symbol",
            "symbol": symbol,
            "variant_id": variant_id,
            "value": value_mm,
            "unit": "mm",
            "raw_text": (f"{symbol}={value_mm:g} mm{fit_note} "
                         f"[variant {variant_id}] [engineer_confirmed]"),
            "source": "engineer_confirmed",
            "confidence": 1.0,
            "verified": True,
            "notes": (f"Engineer selected variant '{variant_id}' "
                      f"({label}); {symbol} bound from size table "
                      f"({why}).{fit_note}"),
        })
    return {
        "variant_id": variant_id,
        "label": label,
        "values": values,
        "dimensions": dimensions,
        "ambiguous_symbols": ambiguous,
        "non_geometric_symbols": non_geometric,
        "unit_evidence": unit_evidence,
    }


# --------------------------------------------------------------------------
# PDF text extraction (PyMuPDF, guarded)
# --------------------------------------------------------------------------

def extract_text_elements(pdf_path: str, page_index: int = 0) -> list[dict[str, Any]]:
    """Positioned words from one PDF page: [{"text", "bbox", "page"}].

    bbox is [x0, y0, x1, y1] in page points, top-left origin.
    Raises RuntimeError if PyMuPDF is unavailable, IndexError for a bad
    page index.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF (fitz) is not installed; cannot extract PDF text elements."
        ) from exc
    doc = fitz.open(pdf_path)
    try:
        if not 0 <= page_index < doc.page_count:
            raise IndexError(
                f"page_index {page_index} out of range (0..{doc.page_count - 1})"
            )
        page = doc[page_index]
        return [
            {"text": word[4], "bbox": [word[0], word[1], word[2], word[3]],
             "page": page_index}
            for word in page.get_text("words")
            if word[4].strip()
        ]
    finally:
        doc.close()


def extract_grid_lines(pdf_path: str, page_index: int = 0):
    """Vector line segments (incl. rectangle edges) from one PDF page."""
    try:
        import fitz
    except ImportError:
        return []
    doc = fitz.open(pdf_path)
    try:
        if not 0 <= page_index < doc.page_count:
            return []
        segs = []
        for drawing in doc[page_index].get_drawings():
            for item in drawing.get("items") or []:
                if item[0] == "l":
                    a, b = item[1], item[2]
                    segs.append((a.x, a.y, b.x, b.y))
                elif item[0] == "re":
                    r = item[1]
                    segs += [(r.x0, r.y0, r.x1, r.y0),
                             (r.x0, r.y1, r.x1, r.y1),
                             (r.x0, r.y0, r.x0, r.y1),
                             (r.x1, r.y0, r.x1, r.y1)]
                if len(segs) > 20000:
                    return segs
        return segs
    finally:
        doc.close()


def _ocr_region_elements(pdf_path: str, page_index: int,
                         bbox) -> list[dict[str, Any]]:
    """OCR words inside one page region (outline-text table crop).

    Cached on disk by file hash + page + region under TMPDIR so a
    sheet pays the OCR cost once. Words carry page-point bboxes and
    OCR confidence; low-confidence words are dropped by the caller
    acceptance guard, never silently trusted.
    """
    import hashlib
    import json
    import os
    import tempfile
    from pathlib import Path
    try:
        digest = hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()[:16]
    except OSError:
        return []
    region_key = "-".join(str(int(v)) for v in bbox)
    cache_dir = Path(os.environ.get("TMPDIR") or tempfile.gettempdir()) \
        / "dimen3d_table_ocr_cache"
    cache_file = cache_dir / f"{digest}_p{page_index}_{region_key}.json"
    if cache_file.is_file():
        try:
            return json.loads(cache_file.read_text())
        except Exception:
            pass
    try:
        import fitz
        from app.services.ocr_engine import run_ocr_on_image
    except Exception:
        return []
    doc = fitz.open(pdf_path)
    try:
        if not 0 <= page_index < doc.page_count:
            return []
        page = doc[page_index]
        clip = fitz.Rect(*bbox) & page.rect
        if clip.is_empty or clip.width < 60 or clip.height < 40:
            return []
        dpi = 300
        pix = page.get_pixmap(dpi=dpi, clip=clip)
        with tempfile.NamedTemporaryFile(
                suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
            pix.save(tmp_path)
        try:
            words = run_ocr_on_image(Path(tmp_path))
        finally:
            os.unlink(tmp_path)
    except Exception:
        return []
    finally:
        doc.close()
    scale = 72.0 / dpi
    elements = []
    for w in words or []:
        text = str(w.get("text") or "").strip()
        bb = w.get("bbox_px") or {}
        if not text or not bb:
            continue
        x0 = clip.x0 + float(bb["x"]) * scale
        y0 = clip.y0 + float(bb["y"]) * scale
        elements.append({
            "text": text,
            "bbox": [x0, y0, x0 + float(bb["w"]) * scale,
                     y0 + float(bb["h"]) * scale],
            "page": page_index,
            "confidence": float(w.get("confidence") or 0.0),
            "source": "ocr_outline",
        })
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(elements))
    except OSError:
        pass
    return elements


def detect_parametric_for_pdf(pdf_path: str, page_index: int = 0,
                              grid_lines=None):
    """Parametric detection for one PDF page -> (detection, elements).

    Extractable-text sheets use positioned words + vector grid
    columns. Outline-text sheets (no extractable words) OCR only a
    detected ruled-table grid region -- never the whole page -- and
    accept the table only on strong structure (>=3 symbols, >=2
    variants, >=70% cell completeness); anything weaker stays
    undetected and blocking, exactly as before.
    """
    elements = extract_text_elements(pdf_path, page_index=page_index)
    lines = grid_lines
    if lines is None:
        lines = extract_grid_lines(pdf_path, page_index=page_index)
    detection = detect_parametric_sheet(elements, grid_lines=lines)
    if detection or len(elements) >= 20:
        return detection, elements
    regions = detect_table_grid_regions(lines)
    if not regions and grid_lines:
        # Supplied thin segments may omit table rules; re-read the
        # page's vector lines before giving up on outline OCR.
        lines = extract_grid_lines(pdf_path, page_index=page_index)
        regions = detect_table_grid_regions(lines)
    for region in regions[:3]:
        bbox = region["bbox"]
        if (bbox[2] - bbox[0]) < 150 or (bbox[3] - bbox[1]) < 60:
            continue
        ocr_elements = [e for e in _ocr_region_elements(
            pdf_path, page_index, bbox)
            if float(e.get("confidence") or 0.0) >= 0.5]
        if len(ocr_elements) < 12:
            continue
        cand = detect_parametric_sheet(ocr_elements, grid_lines=lines)
        if not cand:
            continue
        n_sym = len(cand.get("symbols") or [])
        variants = cand.get("variants") or []
        completeness = (sum(len(v.get("values") or {})
                            for v in variants)
                        / max(1, n_sym * len(variants)))
        if n_sym >= 3 and len(variants) >= 2 and completeness >= 0.7:
            cand["evidence"] = {**(cand.get("evidence") or {}),
                                "source": "ocr_outline_grid",
                                "grid_bbox": bbox}
            cand["confidence"] = min(float(cand.get("confidence") or 0),
                                     0.8)
            return cand, elements + ocr_elements
    return None, elements


def bind_symbols_to_depiction(
    row_values: dict[str, float],
    measured_diameters_mm: Any = (),
    measured_axial_mm: Any = (),
    already_bound: Any = (),
    tol_rel: float = 0.02,
) -> dict[str, Any]:
    """Bind remaining variant-row symbols to depiction geometry.

    A symbol binds only on a UNIQUE depiction match: its row value
    matches exactly one measured concentric diameter (bearing
    seat / hub OD role) or exactly one measured axial extent
    (hub height / seat depth role) within ``tol_rel``, and no
    other unbound symbol matches the same measurement.  Ambiguous
    or unmatched symbols stay unbound and keep blocking — symbol
    names alone never assign a role.
    """
    bound: dict[str, dict[str, Any]] = {}
    skip = set(already_bound or ())
    dias = [float(d) for d in measured_diameters_mm or ()
            if isinstance(d, (int, float)) and float(d) > 0]
    axials = [float(a) for a in measured_axial_mm or ()
              if isinstance(a, (int, float)) and float(a) > 0]
    candidates: dict[str, list[tuple[str, float]]] = {}
    for sym, val in (row_values or {}).items():
        if sym in skip or not isinstance(val, (int, float)) \
                or float(val) <= 0:
            continue
        hits = [("diameter", d) for d in dias
                if abs(d - float(val)) <= max(0.35, tol_rel * float(val))]
        hits += [("axial", a) for a in axials
                 if abs(a - float(val)) <= max(0.35, tol_rel * float(val))]
        if hits:
            candidates[sym] = hits
    # A measurement claimed by two symbols binds neither.
    claims: dict[tuple[str, float], int] = {}
    for hits in candidates.values():
        for hit in hits:
            claims[hit] = claims.get(hit, 0) + 1
    for sym, hits in candidates.items():
        unique = [h for h in hits if claims[h] == 1]
        if len(unique) == 1:
            role, measured = unique[0]
            bound[sym] = {
                "role": ("bearing_seat_or_hub_diameter"
                         if role == "diameter"
                         else "hub_height_or_seat_depth"),
                "value_mm": float(row_values[sym]),
                "measured_mm": measured,
                "evidence": (f"unique depiction {role} match "
                             f"{measured:g} mm"),
            }
    unbound = [s for s in (row_values or {})
               if s not in skip and s not in bound]
    return {"bound": bound, "unbound": unbound}
