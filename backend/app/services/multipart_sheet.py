"""Phase 9 Step 4 — multi-part sheet detection / isolation (detection only).

Detects sheets that carry several distinct parts (numbered detail labels such
as "1. BODY", a parts-list / BOM table, or several distinct title-like
blocks) so the pipeline can ask the engineer which part to run instead of
merging several parts into one solid.

Contract:
  detect_multipart_sheet(text_elements, view_regions=None, page_size=None)
      -> dict | None
      None means "no credible evidence of more than one part" (single-part
      sheet, or only view titles / notes).  A dict means multi-part evidence
      was found; ``low_confidence`` is True when part *isolation* (which
      region belongs to which part) is weak, even if multiplicity itself is
      clear.  Parts are never merged: distinct item numbers stay distinct
      even when labels repeat, and a part without an assignable region gets
      ``bbox=None`` rather than a guessed region.
  select_part(detection, part_id) -> part dict, or raises ValueError.

text_elements: iterable of dicts {"text": str, "bbox": [x0,y0,x1,y1], ...}
               (bbox optional; plain strings also accepted).
view_regions:  optional iterable of dicts {"bbox": [...], ...} from the sheet
               segmenter; used only to assign a region to a part label.
page_size:     optional (width, height) or {"width":..,"height":..}; used
               only for spatial-separation sanity, never to invent regions.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

BBox = List[float]

# --- label patterns -------------------------------------------------------
# "1. BODY", "2) COVER PLATE", "3 - SHAFT", "4: BASE"
_NUMBERED_RE = re.compile(
    r"^\s*(\d{1,2})\s*[.)\-:]\s*([A-Za-z][A-Za-z0-9 /&'\-]{1,60})\s*$")
# "PART 1 BODY" / "PART NO. 2 - COVER" / "ITEM 3: SHAFT" / "DETAIL 4 BASE"
_KEYWORD_RE = re.compile(
    r"^\s*(?:PART|ITEM|DETAIL|COMPONENT)\s*(?:NO\.?|NUMBER|#)?\s*(\d{1,2})"
    r"\s*[.):\-]?\s+([A-Za-z][A-Za-z0-9 /&'\-]{1,60})\s*$", re.IGNORECASE)
# Parts-list table headers.
_PARTS_HEADER_RE = re.compile(
    r"\b(PARTS?\s*LIST|LIST\s+OF\s+PARTS|BILL\s+OF\s+MATERIALS|PART\s+NAME|"
    r"PART\s+DESCRIPTION|ITEM\s+DESCRIPTION|DESCRIPTION\s+OF\s+PARTS?)\b",
    re.IGNORECASE)
# A parts-list row: leading item number then a name, optionally trailing
# quantity/material columns ("1 BODY 1 CAST IRON" -> name "BODY").
_ROW_RE = re.compile(
    r"^\s*(\d{1,2})\s{1,4}([A-Za-z][A-Za-z0-9 /&'\-]{1,50}?)\s*$")

# Title-like text that is NOT a part title.
_NON_PART_RE = re.compile(
    r"\b(VIEW|SECTION|ELEVATION|PLAN|ISOMETRIC|SCALE|DRAWN|CHECKED|APPROVED|"
    r"TITLE|DWG|DRAWING\s+NO|SHEET|DATE|MATERIAL|FINISH|TOLERANCE|NOTE|NOTES|"
    r"GENERAL|REVISION|REV\.?|THIRD\s+ANGLE|FIRST\s+ANGLE|PROJECTION|"
    r"ALL\s+DIMENSIONS|DO\s+NOT\s+SCALE|UNLESS\s+OTHERWISE)\b", re.IGNORECASE)
# Words that make an all-caps line a sentence/note rather than a title.
_PROSE_HINT_RE = re.compile(
    r"\b(THE|AND|FOR|WITH|SHALL|MUST|ARE|IS|TO\s+BE|PER|AS\s+SHOWN)\b",
    re.IGNORECASE)


def _norm_bbox(raw: Any) -> Optional[BBox]:
    if raw is None:
        return None
    try:
        vals = [float(v) for v in raw]
    except (TypeError, ValueError):
        return None
    if len(vals) != 4:
        return None
    x0, y0, x1, y1 = vals
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [x0, y0, x1, y1]


def _elements(text_elements: Iterable[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for el in text_elements or []:
        if isinstance(el, str):
            text, bbox, size = el, None, None
        elif isinstance(el, dict):
            text = str(el.get("text") or el.get("label") or "")
            bbox = _norm_bbox(el.get("bbox"))
            size = el.get("font_size") or el.get("size") or el.get("height")
        else:
            continue
        text = " ".join(text.split())
        if not text:
            continue
        if size is None and bbox is not None:
            size = bbox[3] - bbox[1]
        out.append({"text": text, "bbox": bbox,
                    "size": float(size) if size else None})
    return out


def _clean_label(raw: str) -> str:
    label = " ".join(raw.split()).strip(" .:-")
    # Drop trailing quantity/material columns from parts-list rows:
    # "BODY 1 CAST IRON" -> "BODY"; keep names that legitimately end in a
    # word (no bare number column present).
    m = re.match(r"^(.+?)\s+\d{1,3}(?:\s+.*)?$", label)
    if m and len(m.group(1)) >= 2:
        label = m.group(1)
    return label


def _is_plausible_part_label(label: str) -> bool:
    if len(label) < 2 or not re.search(r"[A-Za-z]{2,}", label):
        return False
    if _NON_PART_RE.search(label):
        return False
    # Pure dimension / numeric-ish strings are not part names.
    if re.fullmatch(r"[\d\s.,xXØøRr+\-/°]+", label):
        return False
    return True


def _title_like(el: Dict[str, Any], median_size: Optional[float]) -> bool:
    text = el["text"]
    if not _is_plausible_part_label(text):
        return False
    words = text.split()
    if not (1 <= len(words) <= 5) or len(text) > 48:
        return False
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isupper() for c in letters) / len(letters) < 0.85:
        return False
    if _PROSE_HINT_RE.search(text) and len(words) > 2:
        return False
    # A title is usually set larger than body text; when sizes are known,
    # require at least median size so table cells/notes don't qualify.
    if median_size and el["size"] and el["size"] < 0.95 * median_size:
        return False
    return True


def _center(bbox: BBox) -> Tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _assign_regions(parts: List[Dict[str, Any]],
                    view_regions: Optional[Iterable[Any]]) -> int:
    """Greedily assign each part the nearest still-unclaimed view region.

    Returns how many parts got a region.  A region is claimed by at most one
    part (never shared/merged); parts with no label position or no region
    left keep bbox=None.
    """
    regions: List[BBox] = []
    for r in view_regions or []:
        bbox = _norm_bbox(r.get("bbox") if isinstance(r, dict) else r)
        if bbox is not None:
            regions.append(bbox)
    if not regions:
        return 0
    pairs = []
    for pi, part in enumerate(parts):
        lb = part.get("label_bbox")
        if lb is None:
            continue
        cx, cy = _center(lb)
        for ri, rb in enumerate(regions):
            dx = max(rb[0] - cx, 0.0, cx - rb[2])
            dy = max(rb[1] - cy, 0.0, cy - rb[3])
            pairs.append(((dx * dx + dy * dy) ** 0.5, pi, ri))
    pairs.sort()
    used_p, used_r, assigned = set(), set(), 0
    for _dist, pi, ri in pairs:
        if pi in used_p or ri in used_r:
            continue
        used_p.add(pi)
        used_r.add(ri)
        parts[pi]["bbox"] = regions[ri]
        assigned += 1
    return assigned


def detect_multipart_sheet(
    text_elements: Iterable[Any],
    view_regions: Optional[Iterable[Any]] = None,
    page_size: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Detect a multi-part sheet; see module docstring for the contract."""
    els = _elements(text_elements)
    if len(els) < 2:
        return None
    evidence: List[str] = []

    sizes = sorted(e["size"] for e in els if e["size"])
    median_size = sizes[len(sizes) // 2] if sizes else None

    # -- 1. explicit numbered / keyword part labels -------------------------
    numbered: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for el in els:
        m = _NUMBERED_RE.match(el["text"]) or _KEYWORD_RE.match(el["text"])
        if not m:
            continue
        num, label = int(m.group(1)), _clean_label(m.group(2))
        if not _is_plausible_part_label(label):
            continue
        # Numbered notes ("1. REMOVE ALL BURRS") are prose, not parts:
        # part labels are short and (on detail sheets) usually title/upper.
        if len(label.split()) > 5:
            continue
        key = (num, label.upper())
        if key not in numbered:  # exact OCR duplicate only; never merge
            numbered[key] = {"id": str(num), "label": label,
                             "label_bbox": el["bbox"], "bbox": None,
                             "confidence": 0.9, "source": "numbered_label"}

    # -- 2. parts-list / BOM table ------------------------------------------
    header_idx = next((i for i, e in enumerate(els)
                       if _PARTS_HEADER_RE.search(e["text"])), None)
    list_parts: Dict[Tuple[int, str], Dict[str, Any]] = {}
    if header_idx is not None:
        header = els[header_idx]
        evidence.append(f"parts-list header: {header['text']!r}")
        for i, el in enumerate(els):
            if i == header_idx:
                continue
            # Rows live below the header (or after it when no geometry).
            if header["bbox"] and el["bbox"]:
                if el["bbox"][1] < header["bbox"][1] - 2:
                    continue
            elif i < header_idx:
                continue
            m = (_NUMBERED_RE.match(el["text"])
                 or _KEYWORD_RE.match(el["text"])
                 or _ROW_RE.match(el["text"]))
            if not m:
                continue
            num, label = int(m.group(1)), _clean_label(m.group(2))
            if not _is_plausible_part_label(label) or len(label.split()) > 5:
                continue
            key = (num, label.upper())
            if key not in list_parts:
                list_parts[key] = {"id": str(num), "label": label,
                                   "label_bbox": el["bbox"], "bbox": None,
                                   "confidence": 0.88,
                                   "source": "parts_list"}

    # -- 3. several distinct title-like blocks ------------------------------
    titles: Dict[str, Dict[str, Any]] = {}
    for el in els:
        if _NUMBERED_RE.match(el["text"]) or _KEYWORD_RE.match(el["text"]):
            continue
        if _PARTS_HEADER_RE.search(el["text"]):
            continue
        if _title_like(el, median_size):
            key = el["text"].upper()
            if key not in titles:
                titles[key] = {"id": None, "label": _clean_label(el["text"]),
                               "label_bbox": el["bbox"], "bbox": None,
                               "confidence": 0.65, "source": "title_block"}

    # -- decide --------------------------------------------------------------
    # Prefer the most explicit source; do not union sources into a merged
    # mega-list (that would double-count the same physical parts).
    parts: List[Dict[str, Any]] = []
    base_conf = 0.0
    if len(numbered) >= 2 and len({k[0] for k in numbered}) >= 2:
        parts = list(numbered.values())
        base_conf = 0.92
        evidence.append(
            f"{len(parts)} distinct numbered part labels: "
            + ", ".join(f"{p['id']}. {p['label']}" for p in parts))
        if len(list_parts) >= 2:
            base_conf = 0.96
            evidence.append("corroborated by parts-list table")
    elif len(list_parts) >= 2 and len({k[0] for k in list_parts}) >= 2:
        parts = list(list_parts.values())
        base_conf = 0.9
        evidence.append(
            f"{len(parts)} parts-list entries: "
            + ", ".join(f"{p['id']}. {p['label']}" for p in parts))
    elif len(titles) >= 2:
        parts = list(titles.values())
        # Spatial separation of the titles strengthens the case; titles
        # stacked in one column are more likely a table/notes block.
        centers = [_center(p["label_bbox"]) for p in parts
                   if p["label_bbox"]]
        separated = False
        if len(centers) >= 2:
            spread_x = max(c[0] for c in centers) - min(c[0] for c in centers)
            spread_y = max(c[1] for c in centers) - min(c[1] for c in centers)
            separated = spread_x > 60 or spread_y > 120
        base_conf = 0.78 if separated else 0.62
        evidence.append(
            f"{len(parts)} distinct title-like blocks"
            + (" (spatially separated)" if separated else
               " (no spatial separation evidence)"))
    else:
        return None  # single-part sheet, or evidence too weak to claim

    parts.sort(key=lambda p: (int(p["id"]) if p["id"] and p["id"].isdigit()
                              else 10 ** 6, p["label"].upper()))
    for i, part in enumerate(parts, start=1):
        if not part["id"]:
            part["id"] = str(i)

    assigned = _assign_regions(parts, view_regions)
    if view_regions:
        evidence.append(
            f"view-region assignment: {assigned}/{len(parts)} parts "
            "matched to a distinct region")
    isolation_known = assigned == len(parts)
    # Multiplicity can be certain while isolation is not.  Say so plainly:
    # the engineer must pick a part, and unassigned parts must not be run
    # against the whole sheet as if isolated.
    low_confidence = base_conf < 0.75 or not isolation_known
    confidence = base_conf if isolation_known else min(base_conf, 0.7)
    if not isolation_known:
        evidence.append(
            "isolation confidence low: not every part has an assigned "
            "region; do not merge parts or run the whole sheet as one part")

    return {
        "parts": parts,
        "confidence": round(confidence, 3),
        "evidence": evidence,
        "low_confidence": bool(low_confidence),
        "isolation_confidence": round(
            assigned / len(parts), 3) if parts else 0.0,
        "question": ("Multi-part sheet detected. Which part should be "
                     "reconstructed? " + "; ".join(
                         f"{p['id']}: {p['label']}" for p in parts)),
    }


def select_part(detection: Optional[Dict[str, Any]], part_id: Any) -> Dict[str, Any]:
    """Return the part with ``part_id`` (id, or exact label as a fallback).

    Raises ValueError if there is no detection or no such part — the caller
    must surface that as NEEDS CLARIFICATION, never fall back to part 1.
    """
    if not detection or not detection.get("parts"):
        raise ValueError("no multi-part detection to select a part from")
    wanted = str(part_id).strip()
    for part in detection["parts"]:
        if str(part.get("id")) == wanted:
            return part
    for part in detection["parts"]:
        if str(part.get("label", "")).strip().upper() == wanted.upper():
            return part
    valid = ", ".join(f"{p['id']} ({p['label']})" for p in detection["parts"])
    raise ValueError(f"unknown part_id {part_id!r}; valid parts: {valid}")
