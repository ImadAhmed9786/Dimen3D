"""General-purpose Engineering Drawing Callout Classifier (Step 3).

Classifies EVERY remaining text element on an engineering drawing (after Step 2 dimension-line
& leader parsing) into:
  - `non_geometric`: explicitly categorized engineering metadata (never silently dropped —
    returned in `report["non_geometric_callouts"]` so engineers see everything ignored & why):
      * zone_grid, view_label, title_block, revision_table, bom_parts_list,
        general_note, gdt_frame, weld_symbol, surface_finish, tolerance_block,
        material_note, copyright_meta, scale_note, units_note, assembly_label
      * Phase 9 datasheet prose: prose_note, compliance_note, marketing_copy,
        spec_table_text, catalog_meta
  - `unclassified`: anything uncertain -> BLOCKS `VERIFIED` (`NEEDS CLARIFICATION`!).
    When in doubt, block.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

_RULES: List[tuple[str, re.Pattern[str], str]] = [
    ("zone_grid", re.compile(r"^[A-H1-8](?:\s+[A-H1-8])*$"), "Sheet margin zone reference grid."),
    ("view_label", re.compile(r"\b(top|front|left|right|side|rear|bottom|isometric|iso|section(?:\s+[a-z]-[a-z])?|detail(?:\s+[a-z])?)\s*(?:view)?\b", re.IGNORECASE), "Orthographic/isometric view label."),
    ("scale_note", re.compile(r"^\s*scale\s*:?\s*\d+\s*:\s*\d+\s*$", re.IGNORECASE), "View or sheet scale annotation."),
    ("units_note", re.compile(r"\b(dimensions?\s+(?:are\s+)?in\s+(?:mm|millimet(?:er|re)s?|inch(?:es)?)|unless\s+otherwise\s+specified|do\s+not\s+scale|drawing\s+not\s+to\s+scale)\b", re.IGNORECASE), "Sheet units / general drawing rule."),
    ("tolerance_block", re.compile(r"\b(tolerances?|±\s*\d|angles?\s*±|iso\s*2768|asme\s*y14\.5)\b", re.IGNORECASE), "General tolerance block or drafting standard."),
    ("surface_finish", re.compile(r"\b(surface\s+finish|ra\s*\d|rz\s*\d|rms\s*\d|finish\s*:)\b", re.IGNORECASE), "Surface finish specification."),
    ("material_note", re.compile(r"\b(material|alumini?um|steel|bronze|brass|stainless|abs|nylon|peek|6061|7075|304|316)\b", re.IGNORECASE), "Material specification note."),
    ("gdt_frame", re.compile(r"\b(concentric(?:ity)?|flatness|perpendicular(?:ity)?|parallel(?:ism)?|true\s+position|runout|datum\s+[a-z])\b", re.IGNORECASE), "GD&T tolerance note (recorded for engineer review)."),
    ("weld_symbol", re.compile(r"\b(weld|fillet\s+weld|all[- ]?around|tack\s+weld|aws\s+d\d)\b", re.IGNORECASE), "Weld specification / symbol text."),
    ("assembly_label", re.compile(r"\b(parts\s+list|bill\s+of\s+materials|exploded|sub[- ]?assy|sub[- ]?assembly|item\s+no\.?)\b", re.IGNORECASE), "Assembly / BOM label."),
    ("title_block", re.compile(r"\b(title|dwg\.?\s*no\.?|rev(?:ision)?|drawn|checked|engr|approved|sheet\s+\d|size\s+[a-e]|date|comments?|project\s+name|part\s+name)\b", re.IGNORECASE), "Title block field."),
    ("revision_table", re.compile(r"\b(initial\s+release|description|dcn\s*#|ecn\s*#)\b", re.IGNORECASE), "Revision table entry."),
    ("general_note", re.compile(r"^(notes?:?|\d+\.\s+[A-Z].{4,}|break\s+all\s+sharp\s+edges|remove\s+all\s+sharp\s+edges|sample\s+drawing|matching\s+step|deburr)", re.IGNORECASE), "General manufacturing / sheet note."),
    ("leader_qualifier", re.compile(r"^(both\s+(?:ends|bends|sides|flanges|walls|legs|ears|faces)|this\s+end|bore\s+and\s+od.*|typ\.?|\(m\d+\s+pilot\)|m\d+\s*(?:x\s*\d+(?:\.\d+)?)?\s*(?:pilot|tap|thru)?)$", re.IGNORECASE), "Leader callout qualifier/thread note."),
    ("copyright_meta", re.compile(r"(©|copyright|print\s+at\s+\d+|cc\s+by|exercise\s+\d|viacad|generated\s+drawing|http|www\.|\.org|\.ai)", re.IGNORECASE), "Document metadata / license / footer."),
]


# ---------------------------------------------------------------------------
# Phase 9 Step 2 — datasheet prose classification.
#
# Catalog/datasheet sheets carry marketing copy, compliance text, spec-table
# headers and catalog metadata that previously landed in `unclassified` by
# the hundreds and blocked everything. Those are non-geometric. The safety
# invariant is unchanged: dimensional-looking tokens stay unclassified and
# BLOCKING until the parametric-table step handles them. Order matters:
#   1. existing _RULES (preserved verbatim, first match wins)
#   2. strong dimensional guard (Ø/R numeric, fit tokens, qty callouts,
#      number+unit, letter=number, threads) -> unclassified, even inside
#      an otherwise prose sentence ("shaft diameter is 36 mm" blocks)
#   3. explicit catalog/compliance labels (safe even with digits:
#      "Order No. 12345", "RoHS compliant")
#   4. weak dimensional guard (bare numbers / dimension symbols in short
#      text) -> unclassified. A bare number inside a >=4-word sentence
#      ("trusted by 5000 customers worldwide") is prose, not a dimension.
#   5. marketing / spec-table / prose classification
# When in doubt, block.
# ---------------------------------------------------------------------------

_STRONG_DIM_GUARD = re.compile(
    r"([Ø⌀∅]\s*\d"                                            # Ø10, ⌀ 25.4
    r"|\bR\s*\d+(?:\.\d+)?\b"                                  # R5, R 12.5
    r"|\b\d+(?:\.\d+)?\s*[xX×]\s*[Ø⌀∅R]?\s*\d"                # 4xØ10, 100 x 60
    r"|\b\d+(?:\.\d+)?\s*(?:mm|cm|µm|um|inch(?:es)?|in\.|\"|″|°|deg(?:rees)?|ft|feet|m)\b"
    r"|\b\d+(?:\.\d+)?[a-zA-Z]{1,2}\d{1,2}\b"                  # fit: 36h7, 50H7
    r"|\b\d+\s*[-–]\s*[a-zA-Z]\d\b"                           # 36-H7
    r"|\b(?-i:[a-z][A-Z]\d{1,2})\b"                           # symbolic fit: dH7 (case-sensitive, not IP65)
    r"|\b[A-Za-z]{1,3}\s*=\s*\d"                              # L=120, D = 36
    r"|±\s*\d|\+\s*\d+(?:\.\d+)?\s*/\s*-\s*\d"                # ±0.1, +0.2/-0.1
    r"|\bM\d+(?:\.\d+)?(?:\s*[xX×]\s*\d+(?:\.\d+)?)?\b"        # thread: M8, M8x1.25
    r"|\b\d+/\d+\s*(?:\"|in\b|inch)"                           # fraction inch: 1/2"
    r")",
    re.IGNORECASE,
)

# Single-letter dimension symbols (D1, L2, H7) block anywhere they appear as
# a token, unless an explicit catalog/compliance label already claimed the
# text ("Model D1" is catalog metadata; bare "D1" is a symbolic dimension).
_DIM_SYMBOL_TOKEN = re.compile(r"\b[A-Za-z]\d{1,3}\b")

_COMPLIANCE = re.compile(
    r"(\brohs\b|\breach\b|\bweee\b|\bfda\b|\bukca\b|\bateX\b"
    r"|\bprop(?:osition)?\.?\s*65\b|\bconflict\s+minerals\b"
    r"|\biso\s*(?:9001|14001|45001|13485|50001)\b"
    r"|\bip\s?\d{2}\b"                                         # ingress rating
    r"|\b(?:ce|ul|eac|ccc|pse|kc)\s+(?:mark(?:ing)?|listed|recognized|recognised|certified|compliant|approved)\b"
    r"|\bcomplies\s+with\b|\bcompliant\s+with\b|\bcertified\s+(?:to|by)\b"
    r"|\bapproved\s+to\b|\bmeets\s+(?:the\s+)?(?:requirements|standards?)\b"
    r")",
    re.IGNORECASE,
)
# Bare uppercase marks only (case-sensitive): "CE" / "UL" / "FDA" alone on a
# datasheet are compliance marks, not dimensions.
_COMPLIANCE_BARE = re.compile(r"^(?:CE|UL|FDA|RoHS|REACH|WEEE|UKCA|EAC)$")

_CATALOG_META = re.compile(
    r"((?:https?://|www\.)\S+"                                # URL
    r"|\b[\w.+-]+@[\w-]+\.[\w.]+\b"                           # email
    r"|\b(?:tel|phone|fax|hotline)\b\s*[:.]?\s*\+?[\d\s()/-]{5,}"
    r"|\b\d{3}[-. ]\d{3}[-. ]\d{4}\b"                         # phone shape
    r"|\b(?:part|model|order|catalog(?:ue)?|item|sku|product|article|drawing|dwg|serial)\s*(?:no\.?|number|#|code)\s*[:#]?\s*\S+"
    r"|\b(?:part|model|order|catalog(?:ue)?|sku|product)\s*:\s*\S+"
    r"|\b(?:made\s+in|country\s+of\s+origin|manufacturer|brand)\b\s*:?\s*\S+"
    r"|\b(?:p\.?\s?o\.?\s?box|zip\s*code|postal\s+code)\b"
    r"|\b\d+\s+\w+(?:\s+\w+)?\s+(?:street|st\.|road|rd\.|avenue|ave\.|boulevard|blvd\.|drive|dr\.|lane|ln\.)\b"
    r"|\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b"                       # state + ZIP
    r"|\b\w+(?:\s+\w+)?\s+(?:inc|ltd|llc|gmbh|corp|co)\.?(?:\s|$)"
    r")",
    re.IGNORECASE,
)
# Standalone part-number shape: alphanumerics joined by - or /, containing
# both a letter and a digit (6205-2RS, ABC-1234). Pure numbers and pure
# words are not catalog codes; fit tokens were already blocked above.
_PART_NUMBER_SHAPE = re.compile(r"^[A-Z0-9]{2,}(?:[-/][A-Z0-9]+)+$", re.IGNORECASE)

_MARKETING = re.compile(
    r"(\bworld[- ]class\b|\bbest[- ]in[- ]class\b|\bstate[- ]of[- ]the[- ]art\b"
    r"|\bcutting[- ]edge\b|\bglobal\s+leader\b|\bindustry[- ]leading\b|\bleading\s+(?:manufacturer|supplier|provider|brand)\b"
    r"|\binnovative\b|\binnovation\b|\bpremium\b|\bhigh[- ]quality\b|\bsuperior\b"
    r"|\btrusted\s+by\b|\bwe\s+(?:offer|provide|deliver|speciali[sz]e|manufacture)\b"
    r"|\bour\s+(?:products?|company|solutions?|range|team|customers?)\b"
    r"|\bsince\s+(?:19|20)\d{2}\b|\byears?\s+of\s+experience\b"
    r"|\bcustomers?\s+worldwide\b|\bideal\s+for\b|\bperfect\s+for\b"
    r"|\bunmatched\b|\brevolutionary\b|\bexceptional\b|\boutstanding\b"
    r")",
    re.IGNORECASE,
)

_FINISH_PHRASE = re.compile(
    r"\b(finish|coating|plated|anodiz\w+|galvaniz\w+|oxide|painted|polished|passivat\w+)\b",
    re.IGNORECASE,
)

# Non-numeric spec-table header / label vocabulary. A short label made only
# of these words (no digits) is table text, not a dimension. Any digit in a
# short label keeps it blocking via the weak guard above.
_SPEC_LABEL_WORDS = {
    "actual", "application", "applications", "assembly", "attribute",
    "attributes", "availability", "bearing", "benefit", "benefits", "bore",
    "brand", "cage", "capacity", "catalog", "catalogue", "chamfer",
    "characteristic", "characteristics", "class", "clearance", "coating",
    "code", "color", "colour", "component", "configuration", "current",
    "delivery", "designation", "detail", "details", "dimension",
    "dimensions", "feature", "features", "fillet", "finish", "fit", "flow",
    "grade", "groove", "hardness", "housing", "inner", "item", "limit",
    "limits", "load", "lubricant", "lubrication", "manufacturer", "mass",
    "maximum", "measured", "min", "max", "minimum", "model", "mounting",
    "name", "nominal", "number", "operating", "option", "options",
    "origin", "outer", "overview", "packaging", "parameter", "parameters",
    "part", "performance", "power", "preload", "pressure", "price",
    "product", "property", "properties", "quantity", "qty", "rated",
    "rating", "reference", "remarks", "result", "results", "ring", "seal",
    "series", "shaft", "shield", "size", "specification", "specifications",
    "speed", "standard", "standards", "stock", "symbol", "temperature",
    "test", "thread", "torque", "type", "unit", "units", "value",
    "variant", "voltage", "warranty", "weight", "diameter", "length",
    "width", "height", "thickness", "depth", "radius", "pitch", "spacing",
    "hole", "holes", "pattern", "distance", "angle",
}

_SPEC_UNIT_WORDS = {"mm", "cm", "inch", "inches", "kg", "lb", "lbs", "rpm", "kw", "mpa", "bar"}
_SPEC_LABEL_WORDS |= {"od", "id", "dia", "temp", "no"}

_ALPHA_WORD = re.compile(r"[A-Za-z]{2,}")


def _alpha_word_count(txt: str) -> int:
    return len(_ALPHA_WORD.findall(txt))


def _classify_datasheet_prose(txt: str) -> tuple[str, str] | None:
    """Phase 9 categories for datasheet text, or None to stay unclassified.

    Assumes existing _RULES already missed. Dimensional tokens return None
    (blocking) — see ordering note above.
    """
    # 2. Strong dimensional guard: blocks even inside sentences.
    if _STRONG_DIM_GUARD.search(txt):
        return None

    # 3. Explicit catalog / compliance labels (digits allowed: order
    #    numbers, RoHS directive numbers, phone numbers, addresses).
    if _COMPLIANCE.search(txt) or _COMPLIANCE_BARE.match(txt):
        return ("compliance_note", "Regulatory/compliance marking or statement.")
    if _CATALOG_META.search(txt):
        return ("catalog_meta", "Catalog metadata (part/model/order, contact, address).")
    if (
        _PART_NUMBER_SHAPE.match(txt)
        and any(ch.isalpha() for ch in txt)
        and any(ch.isdigit() for ch in txt)
    ):
        return ("catalog_meta", "Catalog part-number shaped token.")

    alpha_words = _alpha_word_count(txt)

    # 4a. Explicit marketing phrases classify even with a bare number
    #     ("trusted by 5000 customers"), unless a dimension symbol token
    #     is present ("premium D1 flange" stays blocking).
    if _MARKETING.search(txt) and not _DIM_SYMBOL_TOKEN.search(txt):
        return ("marketing_copy", "Marketing/promotional copy.")

    # 4b. Weak dimensional guard: short text containing a number, or a
    #     letter+number dimension symbol token, stays blocking.
    if alpha_words < 4 and any(ch.isdigit() for ch in txt):
        return None
    if _DIM_SYMBOL_TOKEN.search(txt):
        return None

    # 5a. Exclamatory marketing copy.
    if "!" in txt and alpha_words >= 2:
        return ("marketing_copy", "Marketing/promotional copy.")

    # 5b. Short finish/coating phrases ("black oxide finish").
    if alpha_words <= 5 and not any(ch.isdigit() for ch in txt) and _FINISH_PHRASE.search(txt):
        return ("surface_finish", "Surface finish specification.")

    # 5c. Spec-table headers/labels: short, digit-free, label vocabulary,
    #     or a short label ending in a colon, or a pipe-separated header row.
    if not any(ch.isdigit() for ch in txt):
        words = [w.lower() for w in _ALPHA_WORD.findall(txt)]
        if (
            words and len(words) <= 5
            and all(w in _SPEC_LABEL_WORDS or w in _SPEC_UNIT_WORDS for w in words)
            and any(w in _SPEC_LABEL_WORDS for w in words)
        ):
            return ("spec_table_text", "Non-numeric spec-table header/label.")
        if alpha_words <= 4 and txt.rstrip().endswith(":"):
            return ("spec_table_text", "Non-numeric spec-table label.")
        if "|" in txt and alpha_words >= 2:
            return ("spec_table_text", "Non-numeric spec-table header row.")

    # 5c2. Digit-free alphabetic heading/label (product names, section
    # headings, material words): no digits => cannot be a dimension value.
    # Single letters stay blocking (dimension symbols/datums).
    if not any(ch.isdigit() for ch in txt):
        words = _ALPHA_WORD.findall(txt)
        if words and len(words) <= 5 and all(len(w) >= 2 for w in words) and sum(len(w) for w in words) >= 3:
            return ("prose_heading", "Digit-free heading/label text (no dimension value).")

    # 5d. Prose: a sentence-like run of >=4 alphabetic words, mostly letters.
    if alpha_words >= 4:
        alpha_chars = sum(ch.isalpha() for ch in txt)
        digit_chars = sum(ch.isdigit() for ch in txt)
        if alpha_chars > digit_chars:
            return ("prose_note", "Prose sentence / descriptive note text.")

    return None


def classify_remaining_callouts(
    remaining_callouts: List[Dict[str, Any]],
    excluded_boxes: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Classify every non-parsed text element into `non_geometric_callouts` vs `unclassified_callouts`.

    Anything unclassifiable lands in `unclassified_callouts` and BLOCKS `VERIFIED`!
    """
    non_geo: List[Dict[str, Any]] = []
    unclassified: List[Dict[str, Any]] = []

    for c in remaining_callouts or []:
        if isinstance(c, dict):
            txt = str(c.get("text") or "").strip()
            bbox = c.get("bbox")
        else:
            txt = str(c or "").strip()
            bbox = None
        if not txt:
            continue
        matched_cat = None
        matched_reason = None
        for cat, pat, reason in _RULES:
            if pat.search(txt):
                matched_cat = cat
                matched_reason = reason
                break
        if matched_cat is None:
            # Phase 9: datasheet prose / compliance / marketing / spec-table
            # / catalog metadata. Dimensional tokens return None here and
            # stay unclassified (blocking).
            prose = _classify_datasheet_prose(txt)
            if prose is not None:
                matched_cat, matched_reason = prose
        if matched_cat is not None:
            non_geo.append({
                "text": txt,
                "category": matched_cat,
                "reason": matched_reason,
                "bbox": bbox,
            })
        else:
            # Bare single letters/numbers near edges might be datum/item balloons or unparsed dims —
            # when in doubt, BLOCK VERIFIED (do not silently ignore)!
            unclassified.append({
                "text": txt,
                "reason": "Could not classify as dimensional or known non-geometric annotation.",
                "bbox": bbox,
            })

    return {
        "non_geometric_callouts": non_geo,
        "unclassified_callouts": unclassified,
    }
