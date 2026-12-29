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
is no filename/vendor recognition. Grounded against held-out catalog types:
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
    return sym


def numeric_value(token: str) -> Optional[float]:
    """Parse a single numeric cell, or None.

    Ranges ("15~32"), lists ("9,10" as one token), tolerances ("+.000,")
    and text return None: they must never bind as one dimension value.
    Simple fractions ("1/4") parse; parenthesised values ("(6.5)") parse
    as the secondary value they are.
    """
    t = token.strip()
    if t.startswith("(") and t.endswith(")"):
        t = t[1:-1].strip()
    t = t.rstrip("†*")
    if _RANGE_RE.match(t) or "," in t:
        return None
    if t[:1] in ("+", "-"):
        return None  # signed fragment: tolerance limit, never a dimension
    if _NUMBER_RE.match(t):
        return float(t)
    m = _FRACTION_RE.match(t)
    if m and int(m.group(2)) != 0:
        return int(m.group(1)) / int(m.group(2))
    return None


_LIST_CELL_RE = re.compile(
    r"^\d+(?:\.\d+)?(?:\s*[,·]\s*\d+(?:\.\d+)?)+$"
)


def is_range_or_list_cell(token: str) -> bool:
    """Range ("15~32") or list ("9,10") table cell.

    Phase 11: such cells are table-data evidence for row acceptance
    (some catalog variant rows are mostly ranges/lists and were being
    dropped as non-data), but they must never bind as a single value —
    they are recorded as non-binding cells on the variant instead.
    """
    t = token.strip().strip("†*")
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


def _parse_table(rows: list[dict[str, Any]], header_idx: int) -> Optional[dict[str, Any]]:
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
    idx = header_idx + 1
    scanned = 0
    while idx < len(rows) and scanned < 6:
        row = rows[idx]
        units = [(c, _is_unit_token(c["text"])) for c in row["cells"]]
        units = [(c, u) for c, u in units if u]
        numeric_cells = [c for c in row["cells"]
                         if numeric_value(c["text"]) is not None
                         or is_range_or_list_cell(c["text"])]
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
    min_numeric = max(2, (len(symbols) + 1) // 2)

    variants: list[dict[str, Any]] = []
    table_cells = list(rows[header_idx]["cells"])
    deviations: list[float] = []
    used_ids: set[str] = set()
    misses = 0
    while idx < len(rows) and misses < 2:
        row = rows[idx]
        idx += 1
        # A fresh symbol-header row starts the next table; stop here.
        row_syms = {h["symbol"] for h in _header_symbols(row)}
        if len(row_syms) >= 2 and len(row_syms & set(symbols)) >= min(3, len(symbols)):
            break
        if len(row_syms) >= 3 and not any(
            numeric_value(c["text"]) is not None for c in row["cells"]
        ):
            break
        # Per symbol, the numeric cell closest to its bind column wins.
        # (First-match would let a neighbouring inch sub-column cell steal
        # the slot from the mm cell it sits next to.)
        numeric_cells = []
        for j, c in enumerate(row["cells"]):
            v = numeric_value(c["text"])
            if v is None:
                continue
            if j > 0 and row["cells"][j - 1]["text"] in ("-", "–", "+") \
                    and c["bbox"][0] - row["cells"][j - 1]["bbox"][2] < 8.0:
                continue  # split tolerance limit, e.g. "-" ".0010"
            numeric_cells.append((v, c))
        values: dict[str, float] = {}
        for v, c in numeric_cells:
            sym = min(symbols, key=lambda s_: abs(bind_x[s_] - c["cx"]))
            dev = abs(bind_x[sym] - c["cx"])
            if dev > tol:
                continue
            prev = values.get(sym)
            if prev is None or dev < prev[0]:
                values[sym] = (dev, v)
        deviations.extend(dev for dev, _ in values.values())
        values = {sym: v for sym, (dev, v) in values.items()}
        # Phase 11: range/list cells count as data evidence for row
        # acceptance but never bind; record them as non-binding cells.
        non_binding: dict[str, str] = {}
        for c in row["cells"]:
            if not is_range_or_list_cell(c["text"]):
                continue
            sym = min(symbols, key=lambda s_: abs(bind_x[s_] - c["cx"]))
            if abs(bind_x[sym] - c["cx"]) <= tol and sym not in values:
                non_binding.setdefault(sym, c["text"].strip())
        if not values or len(values) + len(non_binding) < min_numeric:
            misses += 1
            continue
        misses = 0
        label_cells = [c["text"] for c in row["cells"]
                       if c["cx"] < first_col_x - tol / 2
                       and numeric_value(c["text"]) is None
                       and not is_range_or_list_cell(c["text"])
                       and c["text"].strip() not in ("—", "–", "-", "∗", "*")
                       and not re.fullmatch(r"[\ue000-\uf8ff\ufffd\s—–-]+",
                                            c["text"].strip())]
        label = " ".join(label_cells).strip()
        vid = label_cells[0] if label_cells else f"row-{len(variants) + 1}"
        if vid in used_ids:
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
        variants.append(variant)

    if not variants:
        return None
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


def _parse_transposed(rows: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Symbol/value list: rows of "<symbol> <description...> <value>".

    Single-size sheets list dimensions this way instead of a variant table.
    Requires >=3 x-aligned symbol+value rows with unique symbols; the one
    variant is "as-drawn" and still needs engineer confirmation.
    """
    pairs: list[tuple[str, float, float, float]] = []  # sym, val, sym_x, val_x
    for row in rows:
        sym_cells = [(symbol_of(c["text"]), c) for c in row["cells"]]
        sym_cells = [(s, c) for s, c in sym_cells if s]
        num_cells = [(numeric_value(c["text"]), c) for c in row["cells"]]
        num_cells = [(v, c) for v, c in num_cells if v is not None]
        if len(sym_cells) != 1 or not num_cells:
            continue
        sym, scell = sym_cells[0]
        right = [(v, c) for v, c in num_cells if c["cx"] > scell["cx"] + 10]
        if not right:
            continue
        val, vcell = right[0]
        pairs.append((sym, val, scell["cx"], vcell["cx"]))
    if len(pairs) < 3:
        return None
    # Keep the largest x-aligned cluster (same symbol column position).
    best: list[tuple[str, float, float, float]] = []
    for p in pairs:
        cluster = [q for q in pairs if abs(q[2] - p[2]) <= 25.0]
        if len(cluster) > len(best):
            best = cluster
    values: dict[str, float] = {}
    for sym, val, _, _ in best:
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
        "unit": "unknown",
        "header_row_y": None,
        "notes": ["transposed symbol/value list, single size"],
        "kind": "symbol_value_list",
    }


def detect_parametric_sheet(
    text_elements: list[dict[str, Any]],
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

    tables = []
    for i, row in enumerate(rows):
        if len(_header_symbols(row)) >= 2:
            table = _parse_table(rows, i)
            if table:
                tables.append(table)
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

def bind_variant(detection: dict[str, Any], variant_id: str) -> dict[str, Any]:
    """Bind an engineer-selected variant row to concrete mm values.

    Returns {"variant_id", "label", "values": {symbol: value_mm},
    "dimensions": [engineer-confirmed dim entries]}. Dim entries mirror
    the confirm-clarifications entry shape in routers/conversions.py.
    Raises ValueError for an unknown variant id (coordinator converts to
    HTTP 400 / clarification). Inch tables are converted x25.4 and the
    conversion is named in each entry's raw_text/notes.
    """
    if not detection or not detection.get("variants"):
        raise ValueError("No parametric variants detected on this sheet.")
    variant = next((v for v in detection["variants"] if v["id"] == variant_id), None)
    if variant is None:  # also search alternate tables on the sheet
        for table in detection.get("tables") or []:
            variant = next((v for v in table["variants"] if v["id"] == variant_id), None)
            if variant is not None:
                detection = {**detection, "unit": table.get("unit", detection.get("unit")),
                             "fit_classes": table.get("fit_classes", {})}
                break
    if variant is None:
        available = [v["id"] for v in detection["variants"]]
        raise ValueError(
            f"Unknown variant '{variant_id}'. Available variants: "
            + ", ".join(available)
        )

    unit = detection.get("unit") or "unknown"
    factor = 25.4 if unit == "in" else 1.0
    fit_classes = detection.get("fit_classes") or {}
    values: dict[str, float] = {}
    dimensions: list[dict[str, Any]] = []
    for symbol, raw_value in variant["values"].items():
        value_mm = round(float(raw_value) * factor, 4)
        values[symbol] = value_mm
        fit = fit_classes.get(symbol)
        fit_note = f" fit {fit} (non-geometric tolerance)" if fit else ""
        conv_note = f" (converted from {raw_value:g} in)" if factor != 1.0 else ""
        dimensions.append({
            "id": f"eng_param_{symbol}",
            "label": f"{symbol} (parametric variant {variant_id})",
            "kind": "parametric_symbol",
            "symbol": symbol,
            "variant_id": variant_id,
            "value": value_mm,
            "unit": "mm",
            "raw_text": (f"{symbol}={value_mm:g} mm [variant {variant_id}]"
                         f"{conv_note}{fit_note} [engineer_confirmed]"),
            "source": "engineer_confirmed",
            "confidence": 1.0,
            "verified": True,
            "notes": (f"Engineer selected variant '{variant_id}' "
                      f"({variant.get('label', variant_id)}); {symbol} bound "
                      f"from size table{conv_note}.{fit_note}"),
        })
    return {
        "variant_id": variant_id,
        "label": variant.get("label", variant_id),
        "values": values,
        "dimensions": dimensions,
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
