"""Phase 21 — generic BOM / parts-list extraction + assembly routing.

Extracts bill-of-materials rows (item / quantity / description /
drawing number / revision) from sheet text elements (extractable
PDF words grouped into lines, or OCR text lines for outline-text
sheets), and decides whether a sheet is an assembly/weldment that
must route to per-item detail breakdown instead of a single solid.

Contract:
  extract_bom_rows(lines) -> list of row dicts. A row is only
  claimed under a recognised BOM header (ITEM + DESCRIPTION /
  PART NAME / QUANTITY / FINISH SIZE table) or as a numbered
  drawing-number row; dimension labels never become BOM rows.
  assess_assembly_sheet(lines) -> dict | None. Fires only on
  assembly evidence: a BOM table with >=3 rows, or an
  assembly/weldment title plus balloon quantity leaders / item
  references. A single detail part (even one mentioning a weld
  note) does not fire. The result carries the extracted rows and
  ONE precise breakdown question; export stays blocked upstream.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional

_HEADER_ITEM = re.compile(r"\bitem\b", re.IGNORECASE)
_HEADER_DESC = re.compile(
    r"\b(description|part\s+name|internal\s+part\s+name|name)\b",
    re.IGNORECASE)
_HEADER_QTY = re.compile(r"\b(qty|quantity|qnty)\b", re.IGNORECASE)
_HEADER_DRG = re.compile(
    r"\b(drawing|drg\.?|dwg\.?)\s*(no\.?|number|#)?\b", re.IGNORECASE)
_FINISH_SIZE = re.compile(r"\bfinish\s+size\b", re.IGNORECASE)
# Drawing-number token: 4339-11, 01-026-00-0, HLL-CED-D2-086-00.
_DRG_TOKEN = re.compile(r"\b(?=[A-Z0-9\-]*\d)[A-Z0-9]+(?:-[A-Z0-9]+){1,5}\b")
_TITLE_ASSEMBLY = re.compile(
    r"\b(pre[- ]?assembled|assembly|weldment|sub[- ]?assembly)\b",
    re.IGNORECASE)
_QTY_LEADER = re.compile(r"^\d{1,2}\s*[xX]$")
_ITEM_REF = re.compile(r"^#\d{1,3}$")
_REV_TOKEN = re.compile(r"^(?:rev\.?\s*)?([A-Z]|\d+\.\d+)$", re.IGNORECASE)


def _clean(line: Any) -> str:
    if isinstance(line, dict):
        line = line.get("text") or ""
    return " ".join(str(line or "").split()).strip()


def lines_from_words(words: Iterable[Any]) -> List[str]:
    """Group PDF words (x0,y0,x1,y1,text,...) into reading lines.

    Two-column tables (two 'Item' headers on one baseline) are
    split at the column midpoint so left/right BOM rows never
    merge into one garbled line.
    """
    parsed = []
    for w in words or []:
        try:
            x0, y0, x1, y1, text = w[0], w[1], w[2], w[3], str(w[4])
        except (TypeError, IndexError, ValueError):
            continue
        if text.strip():
            parsed.append((float(x0), float(y0), float(x1),
                           float(y1), text))
    item_xs = sorted({round(x0) for x0, y0, x1, y1, t in parsed
                      if t.strip().lower() == "item"})
    splits = []
    if len(item_xs) >= 2:
        # Only a real two-column table: item headers far apart.
        splits = [b - 40.0 for a, b in zip(item_xs, item_xs[1:])
                  if b - a > 120.0]
    # Cluster by baseline centre with a font-relative tolerance
    # (rev/qty cells can sit ~1pt off the description baseline).
    parsed.sort(key=lambda w: ((w[1] + w[3]) / 2.0, w[0]))
    clusters: List[Dict[str, Any]] = []
    for x0, y0, x1, y1, text in parsed:
        cy = (y0 + y1) / 2.0
        tol = max(3.0, 0.45 * (y1 - y0))
        if clusters and abs(cy - clusters[-1]["cy"]) <= tol:
            clusters[-1]["words"].append((x0, text))
            n = len(clusters[-1]["words"])
            clusters[-1]["cy"] += (cy - clusters[-1]["cy"]) / n
        else:
            clusters.append({"cy": cy, "words": [(x0, text)]})
    out = []
    for cl in clusters:
        cols: Dict[int, List[Any]] = {}
        for x0, text in cl["words"]:
            col = sum(1 for sp in splits if x0 >= sp)
            cols.setdefault(col, []).append((x0, text))
        for col in sorted(cols):
            out.append(" ".join(t for _x, t in sorted(cols[col])))
    return out


def lines_from_ocr_words(detections: Iterable[Any],
                         min_confidence: float = 0.55) -> List[str]:
    """OCR detections -> reading lines for outline-text sheets.

    Phase 22: glyph/OCR words feed the same BOM header/row
    detection as extractable text.  Detections below the
    confidence floor are dropped (a garbled header must not
    manufacture a BOM); word boxes group into lines exactly like
    PDF words.  Accepts {text, confidence, bbox_px:{x,y,w,h}} /
    {text, bbox:[x0,y0,x1,y1]} / {text, x, y} shapes.
    """
    words = []
    for d in detections or []:
        if not isinstance(d, dict):
            continue
        text = str(d.get("text") or "").strip()
        if not text:
            continue
        try:
            conf = float(d.get("confidence", 1.0))
        except (TypeError, ValueError):
            conf = 0.0
        if conf < min_confidence:
            continue
        bb = d.get("bbox_px") or d.get("bbox")
        try:
            if isinstance(bb, dict):
                x0 = float(bb["x"]); y0 = float(bb["y"])
                x1 = x0 + float(bb.get("w") or 40.0)
                y1 = y0 + float(bb.get("h") or 14.0)
            elif isinstance(bb, (list, tuple)) and len(bb) >= 4:
                x0, y0, x1, y1 = (float(bb[0]), float(bb[1]),
                                  float(bb[2]), float(bb[3]))
            elif d.get("x") is not None and d.get("y") is not None:
                cx, cy = float(d["x"]), float(d["y"])
                x0, y0, x1, y1 = cx - 30.0, cy - 7.0, cx + 30.0, cy + 7.0
            else:
                continue
        except (TypeError, ValueError, KeyError):
            continue
        # Multi-word OCR boxes split into words at even spacing so
        # column splitting/row parsing see the same tokens as the
        # extractable path.
        toks = text.split()
        if len(toks) == 1:
            words.append((x0, y0, x1, y1, text))
        else:
            step = (x1 - x0) / len(toks)
            for i, tok in enumerate(toks):
                words.append((x0 + i * step, y0,
                              x0 + (i + 1) * step, y1, tok))
    if not words:
        return []
    # OCR engines emit duplicate detections of the same word from
    # multiple passes; identical text at (nearly) the same place
    # is one word, not two columns.
    deduped = []
    for w in words:
        cx, cy = 0.5 * (w[0] + w[2]), 0.5 * (w[1] + w[3])
        if any(w[4] == u[4]
               and abs(cx - 0.5 * (u[0] + u[2]))
               <= 0.6 * max(w[2] - w[0], u[2] - u[0], 1.0)
               and abs(cy - 0.5 * (u[1] + u[3]))
               <= 0.8 * max(w[3] - w[1], u[3] - u[1], 1.0)
               for u in deduped):
            continue
        deduped.append(w)
    return lines_from_words(deduped)


def _parse_row(line: str) -> Optional[Dict[str, Any]]:
    """One BOM row: leading item no., description, optional rev /
    quantity / drawing number columns in any trailing order."""
    m = re.match(r"^(\d{1,3})\s+(.+)$", line)
    if not m:
        return None
    item, rest = int(m.group(1)), m.group(2).strip()
    if item <= 0 or item > 200:
        return None
    # A dimension line ('25 Ø30 ...') is not a BOM row: the
    # description must contain a real word.
    if not re.search(r"[A-Za-z]{3,}", rest):
        return None
    if re.match(r"^[Ø⌀∅Rr]?\s*\d", rest):
        return None
    qty: Optional[int] = None
    rev: Optional[str] = None
    drg: Optional[str] = None
    tokens = rest.split()
    # Trailing quantity (last token, small integer) after a
    # description that still contains a word without it.
    if len(tokens) >= 2 and re.fullmatch(r"\d{1,3}", tokens[-1]) \
            and re.search(r"[A-Za-z]{3,}", " ".join(tokens[:-1])):
        qty = int(tokens[-1])
        tokens = tokens[:-1]
    # Trailing revision token before the quantity.
    if len(tokens) >= 2 and _REV_TOKEN.match(tokens[-1]) \
            and re.search(r"[A-Za-z]{3,}", " ".join(tokens[:-1])):
        rev = tokens[-1].upper()
        tokens = tokens[:-1]
    desc = " ".join(tokens).strip(" ,;-")
    dm = _DRG_TOKEN.search(desc)
    if dm and re.search(r"\d", dm.group(0)) and "-" in dm.group(0):
        # Drawing number only when it is not a size like M5-30:
        # require >=2 dash groups or a leading digit group >=2.
        tok = dm.group(0)
        if tok.count("-") >= 2 or re.match(r"^\d{2,}-", tok):
            drg = tok
    if len(desc) < 3:
        return None
    return {"item": item, "quantity": qty, "description": desc,
            "drawing_no": drg, "revision": rev, "raw": line}


def extract_bom_rows(lines: Iterable[Any]) -> List[Dict[str, Any]]:
    """BOM rows under a recognised header (or FINISH SIZE table).

    Rows are deduplicated by (item, description); distinct items
    are never merged. Without header evidence, returns [] -- a
    numbered notes list is not a BOM.
    """
    texts = [_clean(ln) for ln in lines or []]
    texts = [t for t in texts if t]
    header_idx: Optional[int] = None
    finish_size = False
    for i, t in enumerate(texts):
        if _FINISH_SIZE.search(t):
            finish_size = True
            header_idx = i
            break
        window = " ".join(texts[max(0, i - 2):i + 3])
        if _HEADER_ITEM.search(t) and (
                _HEADER_DESC.search(window) or _HEADER_QTY.search(window)
                or _HEADER_DRG.search(window)):
            header_idx = i
            break
    if header_idx is None:
        return []
    rows: List[Dict[str, Any]] = []
    for t in texts[header_idx + 1:]:
        # A repeated header (continued table) is skipped, rows after
        # it still count.
        if _HEADER_ITEM.search(t) and (
                _HEADER_DESC.search(t) or _HEADER_QTY.search(t)):
            continue
        row = _parse_row(t)
        if row is None:
            continue
        # One row per item number: frame/balloon overlay text can
        # produce a garbled variant of the same row; keep the
        # variant carrying quantity/revision and the longest
        # description, never two rows for one item.
        prev = next((r for r in rows if r["item"] == row["item"]), None)
        if prev is not None:
            def _score(r):
                return ((2 if r["quantity"] is not None else 0)
                        + (1 if r["revision"] else 0),
                        len(r["description"]))
            if _score(row) > _score(prev):
                rows[rows.index(prev)] = row
            continue
        rows.append(row)
    # A credible BOM: >=3 rows with distinct item numbers, mostly
    # sequential from a small start. FINISH SIZE weldment tables
    # qualify with >=2 drawing-number rows.
    items = sorted({r["item"] for r in rows})
    if finish_size:
        drg_rows = [r for r in rows if r["drawing_no"]]
        if len(rows) >= 3 or len(drg_rows) >= 2:
            return sorted(rows, key=lambda r: r["item"])
        return []
    if len(rows) >= 3 and len(items) >= 3 and items[0] <= 2:
        return sorted(rows, key=lambda r: r["item"])
    return []


def assess_assembly_sheet(lines: Iterable[Any]) -> Optional[Dict[str, Any]]:
    """Assembly/weldment routing decision, or None for a detail part.

    Fires on (a) a BOM table with >=3 extracted rows, or (b) an
    assembly/weldment title line plus balloon evidence (>=3
    standalone quantity leaders like '2x', or >=4 item references
    like '#70'). Returns rows + one precise breakdown question.
    """
    texts = [_clean(ln) for ln in lines or []]
    texts = [t for t in texts if t]
    if not texts:
        return None
    rows = extract_bom_rows(texts)
    title = next((t for t in texts
                  if _TITLE_ASSEMBLY.search(t)
                  and len(t.split()) <= 8
                  and not re.search(r"\b(note|notes|shall|must)\b",
                                    t, re.IGNORECASE)), None)
    qty_leaders = sum(1 for t in texts if _QTY_LEADER.match(t))
    # Balloon leaders also appear inline in grouped lines.
    if qty_leaders < 3:
        qty_leaders = max(qty_leaders, sum(
            len(re.findall(r"\b\d{1,2}x\b", t)) for t in texts))
    item_refs = sum(len(re.findall(r"#\d{1,3}\b", t)) for t in texts)
    evidence: List[str] = []
    if len(rows) >= 3:
        evidence.append(f"BOM table with {len(rows)} item rows")
    standalone_items = {int(t) for t in texts
                        if re.fullmatch(r"\d{1,3}", t)
                        and 2 <= int(t) <= 200}
    if title and (qty_leaders >= 3 or item_refs >= 4
                  or len(standalone_items) >= 3
                  or (len(standalone_items) >= 2 and re.search(
                      r"pre[- ]?assembled|weldment", title,
                      re.IGNORECASE))):
        evidence.append(
            f"assembly/weldment title {title!r} with "
            f"{qty_leaders} balloon quantity leader(s), "
            f"{item_refs} item reference(s) and "
            f"{len(standalone_items)} balloon item number(s)")
    if not evidence:
        return None
    if rows:
        listing = "; ".join(
            f"item {r['item']}: {r['description']}"
            + (f" x{r['quantity']}" if r["quantity"] else "")
            + (f" (ref {r['drawing_no']})" if r["drawing_no"]
               else "")
            for r in rows[:15])
        if len(rows) > 15:
            listing += f"; +{len(rows) - 15} more item(s)"
        question = (
            f"Assembly/weldment sheet — BOM breakdown extracted "
            f"({len(rows)} items: {listing}). This is not a single "
            f"part: which item should be reconstructed, and can you "
            f"provide that item's detail drawing (or confirm the "
            f"item is fully dimensioned on this sheet)? Export is "
            f"blocked until an item detail is selected; no single "
            f"solid has been fabricated from the assembly.")
    else:
        question = (
            f"Assembly/weldment sheet ({title!r}) with balloon item "
            f"references but no extractable BOM table on this page. "
            f"This is not a single part: provide the BOM / parts "
            f"list and the detail drawing for the item to "
            f"reconstruct. Export is blocked; no single solid has "
            f"been fabricated from the assembly.")
    return {
        "is_assembly": True,
        "bom_rows": rows,
        "title": title,
        "evidence": evidence,
        "question": question,
        "balloon_qty_leaders": qty_leaders,
        "item_refs": item_refs,
    }
