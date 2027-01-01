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


def _normalize_fullwidth(s: str) -> str:
    """Fullwidth ASCII (U+FF01-FF5E, U+3000) and U+2212 minus -> ASCII.

    CJK-typeset sheets print dimension text fullwidth ('１２ Dia h６',
    '８． Dia', '０．８', '－0.15'); without this every pattern misses.
    Only the fullwidth block is folded — no other Unicode semantics
    (superscripts, fractions, phi variants) are touched."""
    out = []
    for ch in s:
        o = ord(ch)
        if 0xFF01 <= o <= 0xFF5E:
            out.append(chr(o - 0xFEE0))
        elif o == 0x3000:
            out.append(" ")
        elif o == 0x2212:
            out.append("-")
        else:
            out.append(ch)
    return "".join(out)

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
    r"|\b[A-Za-z]\d{1,2}\s*/\s*[A-Za-z]\d{1,2}\b"             # fit pair H7/g6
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
_SPEC_LABEL_WORDS |= {
    "od", "id", "dia", "temp", "no", "stroke", "port", "cushion", "series",
    "precaution", "precautions", "applicable", "condition", "conditions",
    "wire", "connector", "fitting", "fittings", "nipple", "nipples",
    "hexagon", "socket", "elbow", "male", "female", "bore", "applicable",
}

_ALPHA_WORD = re.compile(r"[A-Za-z]{2,}")

# ---------------------------------------------------------------------------
# Phase 11 — catalog table completeness / prose drowning / glyph fragments.
#
# Held-out catalog sheets flood `unclassified` with
# orderable-variant codes ("KJS02-M3" — the thread guard saw "-M3"),
# model codes ("CLM2"), private-use glyph placeholders in model patterns
# ("D-<PUA>"), cross-references, year lists, electrical/quantity spec
# cells and dense aligned table cells. None of those is a drawing
# dimension. The safety invariant is unchanged: a token that can be a
# concrete dimension value (bare number, number+unit/inch/degree, Ø/R
# numeric, fit, thread-with-pitch callout, qty callout) stays blocking
# unless dense-table spatial evidence (below) proves it is a table cell.
# ---------------------------------------------------------------------------

_PUA = re.compile(r"[\ue000-\uf8ff\ufffd]")
_FOOTNOTE_SUFFIX = re.compile(r"[∗*]\d*$")
_CROSS_REF = re.compile(
    r"^(?:see|refer\s+to|per|in\s+accordance\s+with)\b[^;]{0,40}\.?$",
    re.IGNORECASE,
)
_YEAR_LIST = re.compile(
    r"^(?:19|20)\d{2}(?:\s*,\s*(?:19|20)\d{2})*(?:\s*,?\s*(?:and|&|to|[-–])\s*(?:19|20)\d{2})?\.?$",
    re.IGNORECASE,
)
# Standalone model/series code: >=2 letters + digits ("CLM2", "TU0212"),
# letter+digits+>=2 letters ("H7NF", "M9PV"), or letter+>=3 digits
# ("A709" steel spec). A dimension symbol is 1 letter + 1-2 digits
# ("D1", "H7") or 2 letters with no digit ("AA") — those stay blocking.
_MODEL_CODE = re.compile(
    r"^(?:[A-Z]{2,}\d+[A-Z]*|[A-Z]\d{1,2}[A-Z]{2,}|[A-Z]\d{3,})$"
)
_PART_CODE_TOKEN = re.compile(r"^[A-Za-z0-9]+(?:[-/&][A-Za-z0-9]+)+$")
_FIT_PAIR = re.compile(r"^[A-Za-z]\d{1,2}[-/][A-Za-z]\d{1,2}$")
_ELECTRICAL_SPEC = re.compile(
    r"(\b\d+\s*[- ]?wire\b|\b\d+(?:\.\d+)?\s*(?:V|mA|kW|W|Hz|kHz)\b"
    r"|\b(?:PNP|NPN)\b)",
)
_QTY_PCS = re.compile(r"\b\d+\s*(?:pcs?|pieces?)\b", re.IGNORECASE)
_PAREN_UNIT = re.compile(
    r"^\((?:mm|cm|m|in|inch(?:es)?|kg|g|lb|lbs|N|kN|J|MPa|bar|rpm|°C)\)$",
    re.IGNORECASE,
)
_PAREN_QUALIFIER = re.compile(r"^\((?:max|min|typ|ref)\.?\)$", re.IGNORECASE)
_PLACEHOLDER_CELL = re.compile(r"^[—–\-∗*·•]+$")
_FOOTNOTE_MARKER = re.compile(r"^[∗*]\d+$")
_SUFFIX_FRAGMENT = re.compile(r"^-[A-Z]$")
_ABBREV_PAIR = re.compile(r"^(?:[A-Z]\.){2,}(?:\s*[xX×]\s*(?:[A-Z]\.){2,})?$")
_FUNCTION_WORDS = {
    "OF", "DO", "TO", "IN", "ON", "BY", "AT", "OR", "AN", "BE", "IS",
    "IT", "AS", "IF", "THE", "AND", "FOR", "WITH",
}
_HEADING_DIM_WORDS = {
    "diameter", "length", "width", "height", "thickness", "depth",
    "radius", "bore", "hole", "holes", "stroke", "size", "dimension",
    "dimensions", "distance", "spacing", "pitch", "angle",
}
# Geometric evidence that must never be reclassified by table/prose rules:
# Ø/R numeric, number+unit/inch/degree, fit, tolerance, leader verbs.
_PROTECTED_DIM = re.compile(
    r"([Ø⌀∅]\s*\d|\bR\s*\d+(?:\.\d+)?\b"
    r"|\b\d+(?:\.\d+)?\s*(?:mm|cm|inch(?:es)?|in\.|\"|″|°|deg(?:rees)?)\b"
    r"|\b\d+(?:\.\d+)?[a-zA-Z]{1,2}\d{1,2}\b"
    r"|±\s*\d|(?:^|\s)[+\-]\s*\d+(?:\.\d+)?\b"
    r"|\b(?:thru|through|depth|counterbore|countersink)\b"
    r"|\b\d+\s*[xX×]\s*[Ø⌀∅])",
    re.IGNORECASE,
)


def _is_part_code_token(token: str) -> bool:
    """Orderable part/model code token, e.g. KJS02-M3, M-3AU-3&4, 6205-2RS.

    The thread guard must not claim the "-M3" tail of a catalog code.
    Rejects fit pairs ("H7/g6") and qty-chamfer ("4-C2"): those are
    dimensional callouts, not codes.
    """
    t = _FOOTNOTE_SUFFIX.sub("", token.strip().strip(",;:()[]"))
    if not _PART_CODE_TOKEN.match(t):
        return False
    if not (any(c.isalpha() for c in t) and any(c.isdigit() for c in t)):
        return False
    if _FIT_PAIR.match(t):
        return False
    segs = re.split(r"[-/&]", t)
    first, second = segs[0], segs[1] if len(segs) > 1 else ""
    if first.isdigit() and re.fullmatch(r"[A-Za-z]\d{1,2}", second):
        return False  # 4-C2 chamfer quantity, 2-H7 style callout
    if first.isdigit() and second.isalpha() and len(second) > 2:
        return False  # 3-wire style spec phrase, not a code
    if len(first) == 1 and first.isalpha() and second.isdigit():
        return False  # D-2 style symbol fragment
    return True


def _descriptor_plus_code(txt: str) -> bool:
    """'hexagon KJS04-M3' / 'Male KJH23-M5' / 'fitting M-5AU-3&4&6'.

    A part-code token with only alphabetic descriptor words beside it is
    a catalog option row, not a dimension (merged table cells).
    """
    tokens = txt.split()
    if not tokens or len(tokens) > 4:
        return False
    for i, tok in enumerate(tokens):
        if _is_part_code_token(tok) or _MODEL_CODE.match(
            _FOOTNOTE_SUFFIX.sub("", tok.strip(",;:()[]"))
        ):
            rest = tokens[:i] + tokens[i + 1:]
            if all(re.fullmatch(r"\(?[A-Za-z]{2,}\)?,?", r) for r in rest):
                return True
    return False


def _classify_catalog_fragment(txt: str) -> tuple[str, str] | None:
    """Phase 11 unambiguous non-geometric fragments (checked before the
    strong dimensional guard only where the shape cannot be a dimension).
    """
    # PDF ligatures ("speciﬁcation", "Conﬁgure") defeat word patterns.
    txt = (txt.replace("ﬁ", "fi").replace("ﬂ", "fl")
           .replace("ﬀ", "ff").replace("ﬃ", "ffi").replace("ﬄ", "ffl"))
    stripped = _FOOTNOTE_SUFFIX.sub("", txt)
    # Compliance marks ("IP65 rated enclosure") keep their Phase 9
    # category; do not let the model-code shape claim them first.
    if _COMPLIANCE.search(txt) or _COMPLIANCE_BARE.match(txt):
        return None
    # Cross-reference / spec reference, short form only ("SEE NOTE 2.",
    # "PER C&MS 711.21"). A sentence carrying a unit stays blocking.
    if _CROSS_REF.match(txt) and not _PROTECTED_DIM.search(txt) \
            and len(txt.split()) <= 6:
        return ("general_note", "Cross-reference to note/specification.")
    if _YEAR_LIST.match(txt):
        return ("catalog_meta", "Year / edition list, not a dimension.")
    if _PLACEHOLDER_CELL.match(txt) or _FOOTNOTE_MARKER.match(txt):
        return ("spec_table_cell", "Table placeholder / footnote marker cell.")
    if _SUFFIX_FRAGMENT.match(txt):
        return ("catalog_meta", "Model-code suffix fragment.")
    if _PAREN_UNIT.match(txt):
        return ("spec_table_text", "Parenthesised unit label.")
    if _PAREN_QUALIFIER.match(txt):
        return ("leader_qualifier", "Parenthesised qualifier (max/min/typ/ref).")
    if _ABBREV_PAIR.match(txt):
        return ("spec_table_text", "Abbreviated spec label (e.g. O.D. x I.D.).")
    if txt.upper() in _FUNCTION_WORDS and txt.isalpha():
        return ("prose_note", "Standalone function-word prose fragment.")
    if txt in ('"', "″", "°", "'"):
        return ("glyph_symbol", "Lone unit/degree glyph with no value.")
    # Private-use / replacement glyphs: symbol-font placeholders in model
    # patterns ("D-<PUA>", "MLGC<PUA>F<PUA>...") and glyph table rows.
    # A glyph glued to a bare number could be a diameter sign — block it.
    if _PUA.search(txt):
        if re.fullmatch(r"[\ue000-\uf8ff\ufffd]\s*\d+(?:\.\d+)?", txt):
            return None
        if _PROTECTED_DIM.search(txt):
            return None
        if any(c.isalpha() for c in txt):
            return ("catalog_meta", "Model pattern with glyph placeholder(s).")
        return ("spec_table_cell", "Glyph placeholder table cell.")
    # Part/model codes (thread tail of a code is not a thread callout).
    if _descriptor_plus_code(txt):
        return ("catalog_meta", "Catalog part/model code (option/variant row).")
    if _MODEL_CODE.match(stripped):
        return ("catalog_meta", "Catalog model/series code.")
    # Electrical / quantity spec cells are not geometry. Geometric
    # evidence (Ø, mm, inch, fit, thread pitch) still blocks.
    if (_ELECTRICAL_SPEC.search(txt) or _QTY_PCS.search(txt)) \
            and not _PROTECTED_DIM.search(txt) \
            and not re.search(r"\bM\d+(?:\.\d+)?\s*[xX×]\s*\d", txt):
        return ("spec_table_text", "Electrical/quantity specification cell.")
    # Ordering-instruction / selection-range fragments:
    # "CC=Specify 1mm Increment", "E1≤CC≤50", "(Ex.)~-CC10", "- M6",
    # code-sequence example rows "HRCZA - SSB - A80 - B60 - T6 - L60",
    # page folio fragments "2 -1725", "VFMQA (P.1735)".
    if re.search(r"\bspecify\b.*\bincrement\b", txt, re.IGNORECASE):
        return ("prose_note", "Ordering instruction (specify increment).")
    if re.fullmatch(r"[A-Za-z]\d?\s*[≤<]\s*[A-Za-z]{1,3}\s*[≤<]\s*\d+(?:\.\d+)?", txt) \
            or re.fullmatch(r"[A-Za-z]{1,3}\d?\s*[≤<]\s*\d+(?:\.\d+)?", txt):
        return ("spec_table_text", "Selection range / limit specification.")
    if re.fullmatch(r"\(Ex\.\)\s*~?\s*-?[A-Za-z]{1,3}\d+", txt) \
            or re.fullmatch(r"-\s*[A-Z]{1,3}\d+", txt) \
            or re.fullmatch(r"[A-Z]{2,}\s*\(P\.\d+\)", txt) \
            or re.fullmatch(r"\d{1,2}\s+-\d{3,}", txt):
        return ("catalog_meta", "Catalog code example / suffix / page reference.")
    if re.fullmatch(r"\d+-Hole\s+(?:specification|type|pattern)", txt, re.IGNORECASE):
        return ("prose_heading", "Hole-specification chart heading.")
    m = re.fullmatch(r"\d+(?:\.\d+)?\s*\(([A-Za-z ]+)\)\s*[A-Z]{2,}?", txt)
    if m and m.group(1).strip().lower() not in ("ref", "reference", "typ", "max", "min"):
        return ("spec_table_text", "Size option with parenthesised descriptor.")
    segments = [s.strip() for s in txt.split(" - ")]
    if len(segments) >= 3 and all(
        re.fullmatch(r"[A-Za-z0-9]{2,}", s) for s in segments
    ) and sum(any(c.isdigit() for c in s) for s in segments) >= 2:
        return ("catalog_meta", "Catalog code-sequence example row.")
    # Heading with trailing folio/section number ("Specific Product
    # Precautions 4"). Dimension vocabulary disqualifies it.
    m = re.match(r"^(.+?)\s+\d{1,2}$", txt)
    if m and not any(c.isdigit() for c in m.group(1)):
        words = [w.lower() for w in _ALPHA_WORD.findall(m.group(1))]
        if len(words) >= 3 and not (set(words) & _HEADING_DIM_WORDS):
            return ("prose_heading", "Heading with trailing folio/section number.")
    return None


def _alpha_word_count(txt: str) -> int:
    return len(_ALPHA_WORD.findall(txt))


def _classify_datasheet_prose(txt: str) -> tuple[str, str] | None:
    """Phase 9 categories for datasheet text, or None to stay unclassified.

    Assumes existing _RULES already missed. Dimensional tokens return None
    (blocking) — see ordering note above.
    """
    # 1b. Phase 11 catalog fragments whose shape cannot be a dimension
    #     (part codes with thread tails, model codes, glyph placeholders,
    #     cross-references, electrical/quantity spec cells).
    fragment = _classify_catalog_fragment(txt)
    if fragment is not None:
        return fragment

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
    #     letter+number dimension symbol token, stays blocking. Phase 11:
    #     a full sentence (>=6 alphabetic words, no strong dimensional
    #     token above) that merely mentions a symbol ("... B16, T19 not
    #     selectable when ...") is prose, not a dimension label.
    if alpha_words < 4 and any(ch.isdigit() for ch in txt):
        return None
    if alpha_words < 6 and _DIM_SYMBOL_TOKEN.search(txt):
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


# ---------------------------------------------------------------------------
# Phase 11 — dense catalog table cells (spatial evidence).
#
# Phase 10 view segmentation stopped excluding catalog charts
# as a side effect, and the sheet segmenter's dense-table exclusion does
# not trigger on charts whose rows merge across columns — so hundreds of
# variant/spec table cells (bare numbers, ranges "15~32", lists "9, 10",
# option codes) landed in `unclassified`. A dense aligned grid of short
# cells is a table, not drawing dimensions: dimension labels are sparse
# and isolated near arrowheads. Qualification is deliberately strict
# (>=12 short cells, >=4 rows, >=3 columns, majority data cells) and
# protected dimensional callouts (Ø/R numeric, number+unit/inch/degree,
# fit, tolerance, leader verbs) are never reclassified by grid evidence.
# ---------------------------------------------------------------------------

_DATA_CELL = re.compile(
    r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)"                       # bare number
    r"|\d+(?:\.\d+)?\s*[~\-–]\s*\d+(?:\.\d+)?"              # range
    r"|\d+(?:\.\d+)?(?:\s*[,·]\s*\d+(?:\.\d+)?)+"           # list
    r"|\d+(?:\.\d+)?\s*(?:mm|cm|kg|lb|lbs|N|J|V|mA|W|Hz|rpm|MPa|bar)"
    r"|M\d+(?:\.\d+)?(?:\s*[xX×]\s*\d+(?:\.\d+)?)?"         # thread option
    r"|\d+\s*(?:or\s+more|or|pcs?\.?|to\s+\d+)"             # "6 or", "250 to 400"
    r"|[—–\-∗*·•]+|[∗*]\d+)$",
    re.IGNORECASE,
)


def _is_data_cell(txt: str) -> bool:
    if _DATA_CELL.match(txt.strip()):
        return True
    if _is_part_code_token(txt) or _MODEL_CODE.match(_FOOTNOTE_SUFFIX.sub("", txt)):
        return True
    if _PUA.search(txt):
        return True
    # Merged list cells: "38~65 9, 10", "6, 8, 10 12, 16", "4 6, 8, 10".
    tokens = txt.replace(",", " ").split()
    return len(tokens) >= 2 and all(
        re.fullmatch(r"\d+(?:\.\d+)?(?:[~\-–]\d+(?:\.\d+)?)?", t) for t in tokens
    )


def _valid_bbox(bbox: Any) -> list[float] | None:
    try:
        if bbox is None or len(bbox) != 4:
            return None
        vals = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if vals[2] < vals[0] or vals[3] < vals[1]:
        return None
    return vals


def _dense_table_cell_indexes(entries: List[Dict[str, Any]]) -> set[int]:
    """Indexes of entries inside a qualified dense aligned table grid."""
    cand: list[dict[str, Any]] = []
    for i, e in enumerate(entries):
        bbox = _valid_bbox(e.get("bbox"))
        txt = e["text"]
        if bbox is None or len(txt) > 28 or _alpha_word_count(txt) > 3:
            continue
        cand.append({
            "idx": i, "text": txt, "bbox": bbox,
            "cx": 0.5 * (bbox[0] + bbox[2]), "cy": 0.5 * (bbox[1] + bbox[3]),
            "h": max(bbox[3] - bbox[1], 1.0),
            "data": _is_data_cell(txt),
        })
    if len(cand) < 12:
        return set()
    heights = sorted(c["h"] for c in cand)
    med_h = heights[len(heights) // 2]
    # Rotated margin text has a huge bbox height; never table content.
    cand = [c for c in cand if c["h"] <= 2.2 * med_h]
    if len(cand) < 12:
        return set()

    parent = list(range(len(cand)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    row_tol = max(3.5, 0.65 * med_h)
    for a in range(len(cand)):
        for b in range(a + 1, len(cand)):
            ca, cb = cand[a], cand[b]
            same_row = abs(ca["cy"] - cb["cy"]) <= row_tol and (
                max(ca["bbox"][0], cb["bbox"][0])
                - min(ca["bbox"][2], cb["bbox"][2]) <= 70.0
            )
            same_col = abs(ca["cx"] - cb["cx"]) <= 14.0 and (
                max(ca["bbox"][1], cb["bbox"][1])
                - min(ca["bbox"][3], cb["bbox"][3]) <= 40.0
            )
            if same_row or same_col:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

    comps: dict[int, list[dict[str, Any]]] = {}
    for i, c in enumerate(cand):
        comps.setdefault(find(i), []).append(c)

    def _clusters(values: list[float], tol: float) -> int:
        n = 0
        last = None
        for v in sorted(values):
            if last is None or v - last > tol:
                n += 1
                last = v
        return n

    out: set[int] = set()
    for comp in comps.values():
        if len(comp) < 12:
            continue
        data = [c for c in comp if c["data"]]
        if len(data) < 8 or len(data) / len(comp) < 0.5:
            continue
        rows = _clusters([c["cy"] for c in comp], max(4.0, 0.7 * med_h))
        cols = _clusters([c["cx"] for c in comp], 14.0)
        if rows < 4 or cols < 3:
            continue
        out.update(c["idx"] for c in comp)
    return out


# ---------------------------------------------------------------------------
# Phase 12 — dual-unit / bound dimension classification.
#
# Remaining callouts that ARE dimensions but carry their own binding
# evidence no longer block as `unclassified`; they are recorded in
# `bound_callouts` (structured: kind, value_mm, primary/secondary for
# dual pairs) and mirrored into `non_geometric_callouts` under their
# bound category so existing reports show them (never silently dropped).
# Binding evidence required — a bare number alone NEVER binds:
#   * dual-unit pair: bracketed/stacked/adjacent tokens whose 25.4
#     ratio validates within printed rounding (unit_context), primary
#     per sheet unit context, secondary recorded;
#   * explicit unit suffix (8.0mm / 0.31in), incl. merged same-unit rows;
#   * limit pair: tight stacked values within 5% (max/min limits);
#   * fit (8 h11, H9), nominal±tolerance (8 ±0.5), hole/thread/qty/
#     angle callouts (.201 THRU (6), 5/16-18 UNC, 2X .165, 60° (TYP));
#   * dual-sheet single: on a sheet with >=2 validated dual pairs, a
#     bare token matching exactly one side's printed-format convention
#     (its partner was consumed by the dimension parser) binds in that
#     unit. A token matching both/neither format stays blocking.
# Non-geometric additions: revision-table date+name rows, general
# tolerance-block rows (X ± 0.50 MM, range± rows, DECIMAL rows),
# GD&T value+datum frames (0.005 B C). Genuinely unbound dimensional
# tokens (bare numbers with no pair/suffix/context evidence) remain
# `unclassified` and BLOCKING.
# ---------------------------------------------------------------------------

try:  # package import (app.services...) with standalone fallback
    from app.services.unit_context import (
        MM_PER_INCH, bind_dual_unit_pairs, detect_unit_context,
        normalize_unit, parse_dimension_token, parse_dual_dimension,
        tokens_adjacent, validate_dual_pair,
    )
except Exception:  # pragma: no cover
    from unit_context import (  # type: ignore[no-redef]
        MM_PER_INCH, bind_dual_unit_pairs, detect_unit_context,
        normalize_unit, parse_dimension_token, parse_dual_dimension,
        tokens_adjacent, validate_dual_pair,
    )

_NUMS = r"(?:\d+(?:\.\d+)?|\.\d+)"
# R/r excluded: radius symbol (R5) is a dimension, not a fit class.
_FIT_LETTERS = set("ABCDEFGHJNPSTUVWXYZabcdefghjnpstuvwxyz")
_FIT_DIM = re.compile(r"^([Ø⌀∅]?\s*" + _NUMS + r")\s*([A-Za-z])(\d{1,2})$")
_FIT_BARE = re.compile(r"^([A-Za-z])(\d{1,2})$")
_TOL_DIM = re.compile(
    r"^([Ø⌀∅]?\s*" + _NUMS + r")\s*±\s*(" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?)?$",
    re.IGNORECASE)
_TOL_ASYM = re.compile(
    r"^([Ø⌀∅]?\s*" + _NUMS + r")\s*\+\s*(" + _NUMS + r")\s*/\s*-\s*(" + _NUMS + r")$")
_TOL_BLOCK_ROW = re.compile(
    r"^(?:[Xx](?:\.[Xx]+)?\s*±\s*" + _NUMS + r"\s*(?:mm|in\.?|inch(?:es)?)?"
    r"|angles?\s*±\s*" + _NUMS + r"\s*°?"
    # ASME general-tolerance rows: "FRACTIONAL 1/32",
    # "ANGULAR: MACH 1 BEND 5" (machined/bent angle tolerances, deg).
    r"|fractional\s*±?\s*\d+\s*/\s*\d+"
    r"|angular\s*:?\s*(?:±\s*" + _NUMS + r"\s*°?"
    r"|(?:(?:mach(?:ine)?|bend)\s*" + _NUMS + r"\s*°?\s*){1,3})"
    r"|(?:one|two|three|four)\s+place\s+decimal\s+" + _NUMS +
    r"|(?:[<>]=?\s*)?" + _NUMS + r"\s*[-–]\s*" + _NUMS +
    r"\s*(?:mm|in\.?|inch(?:es)?)?"
    r"(?:\s*±\s*" + _NUMS + r"\s*(?:mm|in\.?|inch(?:es)?)?)+"
    r"(?:\s+.*)?"
    r"|(?:±\s*" + _NUMS + r"\s*){2,}(?:\s+.*)?"
    r"|±\s*" + _NUMS +
    r"|\(\s*0(?:\.0+)?\s*\)(?:\s*\(\s*0(?:\.0+)?\s*\))+"
    r")$",
    re.IGNORECASE)
_HOLE_CALLOUT = re.compile(
    r"^(?:(\d+)\s*[xX×]\s*)?([Ø⌀∅]?\s*" + _NUMS + r")\s+"
    r"(?:hex\s+|pilot\s+|counterbore\s+|countersink\s+)?"
    r"(thru|through|deep|dp)\b\s*(?:\((\d+)\))?\s*$",
    re.IGNORECASE)
_QTY_SUFFIX = re.compile(r"^([Ø⌀∅]?\s*" + _NUMS + r")\s*\((\d+)\)$")
_ANGLE_CALLOUT = re.compile(
    r"^(" + _NUMS + r")\s*°\s*(?:\(typ\.?\)|\((\d+)\))?$", re.IGNORECASE)
_QTY_VALUE = re.compile(
    r"^(\d+)\s*[xX×]\s*([Ø⌀∅]?\s*" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")?$",
    re.IGNORECASE)
_QTY_X_VALUE = re.compile(r"^(\d{1,2})[xX](" + _NUMS + r")$")
_THREAD_CALLOUT = re.compile(
    r"^(?:(\d+)\s*[xX×]\s*)?(?:"
    r"\d+/\d+\s*-\s*\d+\s*(?:UNC|UNF|UNEF|NPT|NPS)\b.*"
    r"|#\d+\s*-\s*\d+(?:\s*[xX×]\s*" + _NUMS + r"\s*\"?\s*(?:screw|bolt|tap)?)?"
    r"|M\d+(?:\.\d+)?\s*[xX×]\s*" + _NUMS + r"(?:\s*(?:thru|through|tap|deep))?"
    r")$",
    re.IGNORECASE)
_GDT_FRAME = re.compile(r"^" + _NUMS + r"(?:\s+[A-Z]){1,3}$")
_DATE_NAME = re.compile(
    r"^(?:(\d{1,2})/(\d{1,2})/(\d{2,4})(?:\s+[A-Za-z][A-Za-z .'-]*)?"
    r"|[A-Za-z][A-Za-z .'-]*\s+(\d{1,2})/(\d{1,2})/(\d{2,4}))$")
_YYYYMMDD = re.compile(r"^((?:19|20)\d{2})(\d{2})(\d{2})$")
_SHEET_OF = re.compile(r"^sheet\s*\d+\s*(?:of|/)\s*\d+$", re.IGNORECASE)
_SCALE_PLUS = re.compile(r"^\d+\s*:\s*\d+(?:\s+\d+)?$")
_RANGE_BOUND = re.compile(r"^[<>]=?\s*" + _NUMS + r"$")
_QTY_FRAGMENTS = re.compile(r"^(?:\d+\s*[xX×]\s*)+$")
_QTY_NOTE = re.compile(r"^\d+\s*[xX×]\s+[A-Za-z]{3,}(?:\s+[A-Za-z]{2,})*$")
_CLEARANCE_NOTE = re.compile(r"^[A-Za-z][A-Za-z ]*#\d+\s+[A-Za-z ]+$")
_TITLE_SIZE = re.compile(
    r"^(?:\d+(?:in|mm)\s+)?[A-Za-z]{2,}(?:\s+[A-Za-z]{2,}){0,3}"
    r"(?:\s+\d+\s*[xX×]\s*\d+(?:\.\d+)?)?(?:\s+M\d+)?"
    r"(?:\s+\d+(?:\.\d+)?)?$",
    re.IGNORECASE)
_LEADING_VALUE = re.compile(r"^(?:\d+\s*[xX×]\s*)?[Ø⌀∅]?\s*(" + _NUMS + r")")


def _value_mm(value: float, unit: str | None) -> float | None:
    if unit == "mm":
        return value
    if unit == "in":
        return value * MM_PER_INCH
    return None


def _bound(kind: str, reason: str, **kw: Any) -> Dict[str, Any]:
    d: Dict[str, Any] = {"kind": kind, "category": kind, "reason": reason}
    d.update(kw)
    return d


_SCALE_ROW = re.compile(
    r"^(?:org\.?|original|drawing|sheet|view)?\s*scale\s*:?\s*"
    r"\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?(?:\s+\d+)?$",
    re.IGNORECASE)
_PART_PROJECT_ID = re.compile(
    r"^(?:part|project|drawing|dwg\.?)\s*(?:id|no\.?|number|#)?\s*:\s*\S+"
    r"(?:\s+(?:part|project|drawing|dwg\.?)\s*(?:id|no\.?|number|#)?"
    r"\s*:\s*\S+)*$",
    re.IGNORECASE)
_SHEET_OF_BARE = re.compile(r"^\d+\s*of\s*\d+$", re.IGNORECASE)
# Digit-led catalog code ("012A2E"): alphanumeric, both kinds present,
# not a fit token ("36H7" ends letter+digits) and not a thread ("M6..").
_DIGIT_LED_CODE = re.compile(r"^\d[A-Z0-9]*[A-Z][A-Z0-9]*$", re.IGNORECASE)


def _fit_shaped(token: str) -> bool:
    """Nominal + ISO fit class shape ('36H7'): grade must be a real
    IT grade (4-18). '9512K91' (grade 91) is a catalog code, not a fit."""
    m = re.fullmatch(r"\d+(?:\.\d+)?[A-Za-z](\d{1,2})", token)
    return bool(m) and 4 <= int(m.group(1)) <= 18


# ---------------------------------------------------------------------------
# Phase 21 — annotation classification tail (generic patterns).
#
# Shapes that starved dev revolved/flange/shaft sheets as
# `unclassified`: fit fragments without nominals, nominal+one-sided
# deviation, pitch-circle / equally-spaced prose, quantity-dash
# leaders, inch fractions, thread tolerance-class suffixes and
# chamfer/edge-break callouts. Every shape BINDS with its values
# preserved (kind + structured fields) so downstream reconciliation
# must model it within +/-0.1 mm or ask one precise question;
# binding is never dismissal. A fit fragment carries nominal=None
# and value_mm=None: no nominal is ever invented -- the spatial
# pass in classify_remaining_callouts may bind a nominal only from
# an adjacent nominal token on the same leader line, otherwise the
# fragment blocks VERIFIED with a precise question.
# ---------------------------------------------------------------------------

_FIT_CLASS = r"([A-Za-z])(\d{1,2})"
_DEV = r"([+\-]\s*" + _NUMS + r")"
# H8 +0.018 / h6 -0.011 / H8 +0.018/0 / +0.018 H8
_FIT_FRAGMENT = re.compile(
    r"^(?:Ø\s*)?" + _FIT_CLASS + r"\s*" + _DEV +
    r"(?:\s*/\s*([+\-]?\s*" + _NUMS + r"))?\s*(mm|in\.?)?$"
    r"|^" + _DEV + r"\s*" + _FIT_CLASS + r"$", re.IGNORECASE)
# 6 h8 -0.018 / Ø25 H8 +0.033/0 / 10H7 +0.015
_FIT_NOMINAL_DEV = re.compile(
    r"^([Ø⌀∅]?\s*" + _NUMS + r")\s*" + _FIT_CLASS + r"\s*" + _DEV +
    r"(?:\s*/\s*([+\-]?\s*" + _NUMS + r"))?\s*(mm|in\.?)?$",
    re.IGNORECASE)
# 25 - 0.025 / 25 +0.05 (one-sided deviation; deviation must be a
# small decimal, never a subtraction of two comparable sizes)
_NOMINAL_DEV = re.compile(
    r"^([Ø⌀∅]?\s*" + _NUMS + r")\s+([+\-])\s*(\d*\.\d+)\s*(mm|in\.?)?$")
# 0.50 min. / 5 MAX / MIN 0.5
_LIMIT_MINMAX = re.compile(
    r"^(?:(min|max)\.?\s+)?([Ø⌀∅]?\s*" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")?"
    r"\s*(min|max)?\.?$", re.IGNORECASE)
# Pitch-circle prose: 94 PITCH CIRCLE DIAMETER / 160 PCD / 160 ON
# PCD / Ø160 P.C.D. / PITCH CIRCLE Ø160 / 160 B.C.D.
_PCD_PROSE = re.compile(
    r"^(?:(pitch\s+circle(?:\s+diameter)?|bolt\s+circle(?:\s+diameter)?|"
    r"p\.?\s?c\.?\s?d\.?|b\.?\s?c\.?\s?d\.?)\s*[Ø⌀∅]?\s*(" + _NUMS + r")"
    r"|[Ø⌀∅]?\s*(" + _NUMS + r")\s*(?:on\s+(?:the\s+)?)?"
    r"(pitch\s+circle(?:\s+diameter)?|bolt\s+circle(?:\s+diameter)?|"
    r"p\.?\s?c\.?\s?d\.?|b\.?\s?c\.?\s?d\.?))"
    r"\s*(mm|in\.?|inch(?:es)?|\")?\.?$", re.IGNORECASE)
_EQS = r"(?:equally\s+spaced|eq\.?\s?sp\.?|e\.?q\.?s\.?)"
# 6X 160 EQUALLY SPACED / 6 HOLES EQUALLY SPACED / 120° EQS /
# every 120° / 4x Ø10 ON 160 PCD EQS / Ø160 PCD 6x Ø10 EQS
_PATTERN_EQS_QTY_VAL = re.compile(
    r"^(\d{1,2})\s*[xX×]\s*[Ø⌀∅]?\s*(" + _NUMS + r")\s*(mm|in\.?)?\s+"
    + _EQS + r"\.?$", re.IGNORECASE)
_PATTERN_EQS_HOLES = re.compile(
    r"^(?:(\d{1,2})\s+)?(?:holes?|places?)\s+" + _EQS +
    r"(?:\s+on\s+(?:[Ø⌀∅]?\s*(" + _NUMS + r")\s*)?"
    r"(?:p\.?\s?c\.?\s?d\.?|pitch\s+circle))?\.?$", re.IGNORECASE)
_PATTERN_EQS_ANGLE = re.compile(
    r"^(?:every\s+)?(" + _NUMS + r")\s*°\s*(?:" + _EQS + r")?\.?$"
    r"|^" + _EQS + r"\s+(" + _NUMS + r")\s*°\.?$", re.IGNORECASE)
_PATTERN_HOLE_PCD = re.compile(
    r"^(?:(\d{1,2})\s*[xX×\-]\s*)?[Ø⌀∅]\s*(" + _NUMS + r")\s*"
    r"(?:holes?\s+)?(?:" + _EQS + r"\s+)?on\s+[Ø⌀∅]?\s*(" + _NUMS + r")"
    r"\s*(?:p\.?\s?c\.?\s?d\.?|pitch\s+circle(?:\s+diameter)?)"
    r"(?:\s+" + _EQS + r")?\.?$"
    r"|^(?:(\d{1,2})\s+holes?\s+)[Ø⌀∅]\s*(" + _NUMS + r")\s+"
    + _EQS + r"\s+on\s+[Ø⌀∅]?\s*(" + _NUMS + r")"
    r"\s*(?:p\.?\s?c\.?\s?d\.?|pitch\s+circle(?:\s+diameter)?)\.?$"
    r"|^[Ø⌀∅]?\s*(" + _NUMS + r")\s*(?:p\.?\s?c\.?\s?d\.?|pitch\s+circle)"
    r"[\s,]+(\d{1,2})\s*[xX×\-]\s*[Ø⌀∅]\s*(" + _NUMS + r")"
    r"(?:\s+" + _EQS + r")?\.?$", re.IGNORECASE)
# Quantity-dash leaders: 4-Ø10 / 4 - Ø10 THRU / 6-M8 (thread via
# qty-dash thread elsewhere) / 4-R5 / 2-PLACES handled below.
_QTY_DASH = re.compile(
    r"^(\d{1,2})\s*[-–]\s*([Ø⌀∅Rr])\s*(" + _NUMS + r")\s*"
    r"(mm|in\.?|inch(?:es)?|\")?\s*(thru|through|deep|dp)?\.?$",
    re.IGNORECASE)
_QTY_PLACES = re.compile(
    r"^(?:typ\.?\s+)?(\d{1,2})\s*[-–]?\s*(?:places?|pl\.?)\.?$"
    r"|^(\d{1,2})\s+places?\s+typ\.?$", re.IGNORECASE)
_QTY_RADIUS = re.compile(
    r"^(\d{1,2})\s*[xX×]\s*[Rr]\s*(" + _NUMS + r")\s*(mm|in\.?)?\.?$")
# Inch fractions: 1/2" / 1 1/2" / 3/8 in / 1-1/2 (inch only with a
# unit mark, or mixed-number dash form on an inch sheet)
_FRACTION = re.compile(
    r"^(?:(\d+)\s*[- ]\s*)?(\d+)\s*/\s*(\d+)\s*(\"|in\.?|inch(?:es)?)?\.?$",
    re.IGNORECASE)
# Thread with tolerance class / descriptor tail: M10x1.5-6H,
# 6x M8 TAP, THREAD M12x1.75, M6-6H THRU, 3 x #0-80
_THREAD_TAIL = re.compile(
    r"^(?:thread(?:ed)?\s+)?(?:(\d{1,2})\s*[xX×]\s*)?"
    r"M(\d+(?:\.\d+)?)(?:\s*[xX×]\s*(" + _NUMS + r"))?"
    r"(?:\s*[-–]\s*([4-8][Hh]|[4-6][gGeE]))?"
    r"(?:\s+(thru|through|tap|tapped|deep|thread(?:ed)?))?\.?$",
    re.IGNORECASE)
_THREAD_GAUGE_QTY = re.compile(
    r"^(\d{1,2})\s*[xX×]\s*(#\d+)\s*[-–]\s*(\d+)\s*,?\.?$", re.IGNORECASE)
# Chamfer / edge-break: C2 / 2x C1 / CHAMFER 1x45° / 2x 45°x1 /
# C0.5x45° / BREAK ALL SHARP EDGES 0.5 MAX / ALL CHAMFERS 1x45°
_CHAMFER_C = re.compile(
    r"^(?:(\d{1,2})\s*[xX×]\s*)?[Cc]\s*(" + _NUMS + r")"
    r"(?:\s*[xX×]\s*(" + _NUMS + r")\s*°?)?\s*(mm|in\.?)?\.?$")
_CHAMFER_WORD = re.compile(
    r"^(?:all\s+)?chamfers?\s+(?:(\d{1,2})\s*[xX×]\s*)?(" + _NUMS + r")"
    r"\s*[xX×]\s*(" + _NUMS + r")\s*°?"
    r"(?:\s+unless\s+otherwise\s+specified)?\.?$", re.IGNORECASE)
_CHAMFER_ANGLE_FIRST = re.compile(
    r"^(?:(\d{1,2})\s*[xX×]\s*)?(" + _NUMS + r")\s*°\s*[xX×]\s*("
    + _NUMS + r")\s*(?:chamfer|cham\.?)?\.?$", re.IGNORECASE)
_EDGE_BREAK = re.compile(
    r"^break\s+(?:all\s+)?(?:sharp\s+)?(?:edges?|corners?)\s+"
    r"(" + _NUMS + r")\s*(mm|in\.?)?\s*(max|min)?\.?$", re.IGNORECASE)


def _deviations(*raw: Any) -> list:
    out = []
    for r in raw:
        if r is None:
            continue
        try:
            out.append(float(str(r).replace(" ", "")))
        except ValueError:
            pass
    return out


def _classify_phase21(txt: str,
                      primary_unit: str | None) -> Dict[str, Any] | None:
    """Phase 21 annotation-tail patterns, or None to stay blocking."""
    # Nominal + fit + deviation(s): 6 h8 -0.018.
    m = _FIT_NOMINAL_DEV.match(txt)
    if m and m.group(2) in _FIT_LETTERS and 4 <= int(m.group(3)) <= 13:
        tok = parse_dimension_token(m.group(1))
        if tok is not None:
            devs = _deviations(m.group(4), m.group(5))
            unit = normalize_unit(m.group(6)) or primary_unit
            return _bound(
                "fit_dimension",
                f"Fit dimension: nominal {tok['value']:g} "
                f"{unit or '(unit unresolved)'} fit class "
                f"{m.group(2)}{m.group(3)} deviation(s) "
                f"{', '.join(f'{d:+g}' for d in devs)}.",
                value_mm=_value_mm(tok["value"], unit),
                nominal=tok["value"], fit=f"{m.group(2)}{m.group(3)}",
                deviations=devs, unit=unit,
                diameter_mm=_value_mm(tok["value"], unit)
                if tok.get("symbol") else None)
    # Fit fragment without nominal: H8 +0.018. Nominal is NEVER
    # invented; spatial pass may bind an adjacent nominal token.
    m = _FIT_FRAGMENT.match(txt)
    if m:
        if m.group(1):
            letter, grade = m.group(1), m.group(2)
            devs = _deviations(m.group(3), m.group(4))
            unit = normalize_unit(m.group(5)) or primary_unit
        else:
            letter, grade = m.group(7), m.group(8)
            devs = _deviations(m.group(6))
            unit = primary_unit
        if letter in _FIT_LETTERS and 4 <= int(grade) <= 13:
            return _bound(
                "fit_fragment",
                f"Fit fragment {letter}{grade} deviation(s) "
                f"{', '.join(f'{d:+g}' for d in devs)} with NO nominal "
                f"in the callout — what nominal/feature does "
                f"{letter}{grade} qualify? Nominal not guessed; "
                f"VERIFIED blocked until bound.",
                value_mm=None, nominal=None, fit=f"{letter}{grade}",
                deviations=devs, unit=unit, fragment=True)
    # Nominal + one-sided deviation: 25 - 0.025.
    m = _NOMINAL_DEV.match(txt)
    if m:
        tok = parse_dimension_token(m.group(1))
        dev = float(m.group(3))
        if tok is not None and 0 < dev < tok["value"]:
            signed = dev if m.group(2) == "+" else -dev
            unit = normalize_unit(m.group(4)) or primary_unit
            return _bound(
                "tolerance_dimension",
                f"Dimension with one-sided deviation: "
                f"{tok['value']:g} {signed:+g} "
                f"{unit or '(unit unresolved)'}.",
                value_mm=_value_mm(tok["value"], unit),
                nominal=tok["value"], deviations=[signed], unit=unit,
                diameter_mm=_value_mm(tok["value"], unit)
                if tok.get("symbol") else None)
    # Hole pattern on a pitch circle (either order).
    m = _PATTERN_HOLE_PCD.match(txt)
    if m:
        if m.group(2):
            qty = int(m.group(1)) if m.group(1) else None
            hole, pcd = float(m.group(2)), float(m.group(3))
        elif m.group(5):
            qty, hole, pcd = int(m.group(4)), float(m.group(5)), \
                float(m.group(6))
        else:
            pcd, qty, hole = float(m.group(7)), int(m.group(8)), \
                float(m.group(9))
        unit = primary_unit
        return _bound(
            "pattern_callout",
            f"Hole pattern: {qty or '?'}x Ø{hole:g} equally spaced "
            f"on Ø{pcd:g} pitch circle "
            f"{unit or '(unit unresolved)'} (pattern must be modeled "
            f"with that count/PCD or clarified).",
            value_mm=None, nominal=hole, unit=unit, quantity=qty,
            hole_diameter_mm=_value_mm(hole, unit),
            pcd_mm=_value_mm(pcd, unit), descriptor="EQS ON PCD")
    # Pitch-circle prose.
    m = _PCD_PROSE.match(txt)
    if m:
        val = float(m.group(2) or m.group(3))
        unit = normalize_unit(m.group(5)) or primary_unit
        if unit is None and val > 40:
            unit = "mm"
        return _bound(
            "pcd_dimension",
            f"Pitch-circle diameter: Ø{val:g} "
            f"{unit or '(unit unresolved)'} (bolt-hole circle; "
            f"reconcile against modeled hole pattern).",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            diameter_mm=_value_mm(val, unit), descriptor="P.C.D.")
    # Equally-spaced pattern prose.
    m = _PATTERN_EQS_QTY_VAL.match(txt)
    if m:
        qty, val = int(m.group(1)), float(m.group(2))
        unit = normalize_unit(m.group(3)) or primary_unit
        return _bound(
            "pattern_callout",
            f"Equally-spaced pattern: {qty}x {val:g} "
            f"{unit or '(unit unresolved)'} — is {val:g} the pitch-"
            f"circle diameter or the feature size, and are {qty} "
            f"features modeled equally spaced? Role not guessed.",
            value_mm=None, nominal=val, unit=unit, quantity=qty,
            pattern_value_mm=_value_mm(val, unit),
            descriptor="EQUALLY SPACED")
    m = _PATTERN_EQS_HOLES.match(txt)
    if m and (m.group(1) or m.group(2)):
        qty = int(m.group(1)) if m.group(1) else None
        pcd = float(m.group(2)) if m.group(2) else None
        return _bound(
            "pattern_callout",
            f"Equally-spaced holes: quantity {qty or 'unstated'}"
            + (f" on Ø{pcd:g} pitch circle" if pcd else "")
            + " (pattern count/positions must be modeled or "
              "clarified).",
            value_mm=None, nominal=pcd, unit=primary_unit,
            quantity=qty,
            pcd_mm=_value_mm(pcd, primary_unit) if pcd else None,
            descriptor="EQUALLY SPACED")
    m = _PATTERN_EQS_ANGLE.match(txt)
    if m and ("every" in txt.lower() or "°" in txt):
        ang = float(m.group(1) or m.group(2))
        if 0 < ang < 360 and abs(360.0 / ang - round(360.0 / ang)) < 1e-6:
            return _bound(
                "pattern_callout",
                f"Equally-spaced pattern every {ang:g}° "
                f"({int(round(360.0 / ang))} positions around the "
                f"circle; pattern must be modeled or clarified).",
                value_mm=None, nominal=None, unit=None,
                quantity=int(round(360.0 / ang)), value_deg=ang,
                descriptor="EQS ANGLE")
    # Bare pattern qualifier / every-N fragment: bound (never
    # dropped as prose); reconciliation consumes it only against a
    # modeled bolt pattern, else it asks precisely.
    if re.fullmatch(r"(?:holes?\s+)?" + _EQS +
                    r"(?:\s+on\s+(?:the\s+)?(?:p\.?\s?c\.?\s?d\.?|pitch\s+circle))?\.?$",
                    txt, re.IGNORECASE):
        return _bound(
            "pattern_callout",
            "Equally-spaced pattern qualifier with no count/size in "
            "the callout — which modeled hole pattern does it "
            "qualify? Not dropped; VERIFIED blocked until bound.",
            value_mm=None, nominal=None, unit=primary_unit,
            quantity=None, descriptor="EQUALLY SPACED")
    m = re.fullmatch(r"every\s+(" + _NUMS + r")\s*(°|deg(?:rees)?)?\.?$",
                     txt, re.IGNORECASE)
    if m:
        val = float(m.group(1))
        return _bound(
            "pattern_callout",
            "Pattern repeat fragment: every %g%s — pattern must be "
            "modeled or clarified; role not guessed." % (
                val, "°" if m.group(2) else
                " (unit/role unstated: degrees around a pitch "
                "circle, or linear spacing?)"),
            value_mm=None, nominal=val, unit=primary_unit,
            quantity=(int(round(360.0 / val))
                      if m.group(2) and 0 < val < 360
                      and abs(360.0 / val - round(360.0 / val)) < 1e-6
                      else None),
            value_deg=val if m.group(2) else None,
            pattern_value_mm=None if m.group(2)
            else _value_mm(val, primary_unit),
            descriptor="EVERY")
    # Quantity-dash leader: 4-Ø10 / 4-R5.
    m = _QTY_DASH.match(txt)
    if m:
        qty, sym, val = int(m.group(1)), m.group(2), float(m.group(3))
        unit = normalize_unit(m.group(4)) or primary_unit
        is_radius = sym in ("R", "r")
        return _bound(
            "quantity_dimension",
            f"Quantity leader: {qty}x {'R' if is_radius else 'Ø'}"
            f"{val:g} {unit or '(unit unresolved)'}"
            + (f" {m.group(5).upper()}" if m.group(5) else "") + ".",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            quantity=qty,
            diameter_mm=None if is_radius else _value_mm(val, unit),
            radius_mm=_value_mm(val, unit) if is_radius else None,
            descriptor=(m.group(5) or "").upper() or None)
    m = _QTY_RADIUS.match(txt)
    if m:
        qty, val = int(m.group(1)), float(m.group(2))
        unit = normalize_unit(m.group(3)) or primary_unit
        return _bound(
            "quantity_dimension",
            f"Quantity radius leader: {qty}x R{val:g} "
            f"{unit or '(unit unresolved)'}.",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            quantity=qty, radius_mm=_value_mm(val, unit))
    m = _QTY_PLACES.match(txt)
    if m:
        qty = int(m.group(1) or m.group(2))
        return _bound(
            "places_callout",
            f"Quantity places qualifier: {qty} places (the dimension "
            f"it qualifies reconciles separately; count preserved).",
            value_mm=None, nominal=None, unit=primary_unit,
            quantity=qty, descriptor="PLACES")
    # Thread tail shapes (tolerance class / TAP / THREAD prefix).
    m = _THREAD_GAUGE_QTY.match(txt)
    if m:
        return _bound(
            "thread_callout",
            f"Thread callout: {m.group(1)}x {m.group(2)}-{m.group(3)} "
            f"(gauge thread; depth/positions reconcile downstream).",
            unit="in", thread=f"{m.group(2)}-{m.group(3)}",
            tpi=int(m.group(3)), quantity=int(m.group(1)))
    m = _THREAD_TAIL.match(txt)
    if m and (m.group(4) or m.group(5)
              or txt.lower().startswith("thread")):
        size = float(m.group(2))
        return _bound(
            "thread_callout",
            f"Thread callout: "
            + (f"{m.group(1)}x " if m.group(1) else "")
            + f"M{size:g}"
            + (f"x{float(m.group(3)):g}" if m.group(3) else "")
            + (f"-{m.group(4).upper()}" if m.group(4) else "")
            + (f" {m.group(5).upper()}" if m.group(5) else "")
            + " (thread depth/positions reconcile downstream).",
            unit="mm", nominal=size, value_mm=size, diameter_mm=size,
            pitch=float(m.group(3)) if m.group(3) else None,
            quantity=int(m.group(1)) if m.group(1) else None,
            thread_class=m.group(4).upper() if m.group(4) else None,
            thru=bool(m.group(5)
                      and m.group(5).lower() in ("thru", "through")))
    # Chamfer / edge-break evidence. Bound, never claimed modeled:
    # reconciliation consumes only against a modeled chamfer size.
    m = _EDGE_BREAK.match(txt)
    if m:
        val = float(m.group(1))
        unit = normalize_unit(m.group(2)) or primary_unit
        return _bound(
            "chamfer_callout",
            f"Edge-break callout: break sharp edges {val:g} "
            f"{unit or '(unit unresolved)'}"
            f"{' ' + m.group(3).upper() if m.group(3) else ''} "
            f"(edge treatment must be modeled or confirmed; not "
            f"claimed).",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            descriptor="EDGE BREAK")
    m = _CHAMFER_WORD.match(txt)
    if m:
        leg, ang = float(m.group(2)), float(m.group(3))
        return _bound(
            "chamfer_callout",
            f"Chamfer callout: {leg:g} x {ang:g}°"
            + (f", quantity {m.group(1)}" if m.group(1) else "")
            + " (chamfer size/edge location must be modeled or "
              "confirmed).",
            value_mm=_value_mm(leg, primary_unit), nominal=leg,
            unit=primary_unit, angle_deg=ang,
            quantity=int(m.group(1)) if m.group(1) else None,
            descriptor="CHAMFER")
    m = _CHAMFER_ANGLE_FIRST.match(txt)
    if m and float(m.group(2)) in (30.0, 45.0, 60.0):
        ang, leg = float(m.group(2)), float(m.group(3))
        return _bound(
            "chamfer_callout",
            f"Chamfer callout: {leg:g} x {ang:g}°"
            + (f", quantity {m.group(1)}" if m.group(1) else "")
            + " (chamfer size/edge location must be modeled or "
              "confirmed).",
            value_mm=_value_mm(leg, primary_unit), nominal=leg,
            unit=primary_unit, angle_deg=ang,
            quantity=int(m.group(1)) if m.group(1) else None,
            descriptor="CHAMFER")
    m = _CHAMFER_C.match(txt)
    if m:
        leg = float(m.group(2))
        ang = float(m.group(3)) if m.group(3) else 45.0
        unit = normalize_unit(m.group(4)) or primary_unit
        return _bound(
            "chamfer_callout",
            f"Chamfer callout: C{leg:g}"
            + (f" x {ang:g}°" if m.group(3) else " (45° chamfer)")
            + (f", quantity {m.group(1)}" if m.group(1) else "")
            + " (chamfer size/edge location must be modeled or "
              "confirmed).",
            value_mm=_value_mm(leg, unit), nominal=leg, unit=unit,
            angle_deg=ang,
            quantity=int(m.group(1)) if m.group(1) else None,
            descriptor="CHAMFER")
    # Inch fraction dimension: 1/2" / 1 1/2" / 3/8 in. A bare
    # fraction with no unit mark binds only on an inch sheet.
    m = _FRACTION.match(txt)
    if m and int(m.group(3)) in (2, 4, 8, 16, 32, 64) \
            and 0 < int(m.group(2)) < int(m.group(3)):
        whole = int(m.group(1)) if m.group(1) else 0
        val = whole + int(m.group(2)) / int(m.group(3))
        if m.group(4) or primary_unit == "in":
            return _bound(
                "fraction_dimension",
                f"Inch fraction dimension: {txt} = {val:g} in "
                f"({val * MM_PER_INCH:.3f} mm).",
                value_mm=val * MM_PER_INCH, nominal=val, unit="in")
    # Tip/root/base circle prose (gear/slew rings).
    m = re.fullmatch(
        r"([Ø⌀∅]?\s*" + _NUMS + r")\s+"
        r"(tip|root|base|pitch)\s+circle\s+diameter\.?$",
        txt, re.IGNORECASE)
    if m:
        tok = parse_dimension_token(m.group(1))
        if tok is not None:
            return _bound(
                "diameter_dimension",
                f"{m.group(2).title()} circle diameter: "
                f"Ø{tok['value']:g} "
                f"{primary_unit or '(unit unresolved)'} (reconcile "
                f"against modeled outer/root diameter).",
                value_mm=_value_mm(tok["value"], primary_unit),
                nominal=tok["value"], unit=primary_unit,
                diameter_mm=_value_mm(tok["value"], primary_unit),
                descriptor=f"{m.group(2).upper()} CIRCLE")
    # Keyway / groove notes: KEYWAY 8 x 30, DEPTH 4 /
    # RING GROOVE Ø17 x 1.3 (DIN 471) / groove 5.70 x 0.38.
    m = re.fullmatch(
        r"keyway\s+(" + _NUMS + r")\s*[xX×]\s*(" + _NUMS + r")"
        r"(?:\s*,?\s*depth\s+(" + _NUMS + r"))?\.?$",
        txt, re.IGNORECASE)
    if m:
        return _bound(
            "keyway_callout",
            f"Keyway callout: width {float(m.group(1)):g} x length "
            f"{float(m.group(2)):g}"
            + (f", depth {float(m.group(3)):g}" if m.group(3) else "")
            + f" {primary_unit or '(unit unresolved)'} (keyway must "
              f"be modeled or clarified; shaft step/position not "
              f"guessed).",
            value_mm=_value_mm(float(m.group(1)), primary_unit),
            nominal=float(m.group(1)), unit=primary_unit,
            descriptor="KEYWAY")
    m = re.fullmatch(
        r"(?:ring\s+)?groove\s+[Ø⌀∅]?\s*(" + _NUMS + r")\s*[xX×]\s*("
        + _NUMS + r")(?:\s*\([^)]*\))?\.?$", txt, re.IGNORECASE)
    if m:
        return _bound(
            "groove_callout",
            f"Groove callout: Ø{float(m.group(1)):g} x width "
            f"{float(m.group(2)):g} "
            f"{primary_unit or '(unit unresolved)'} (groove must be "
            f"modeled or clarified; axial position not guessed).",
            value_mm=_value_mm(float(m.group(1)), primary_unit),
            nominal=float(m.group(1)), unit=primary_unit,
            diameter_mm=_value_mm(float(m.group(1)), primary_unit),
            descriptor="GROOVE")
    # GD&T frame with datum pair: 0.03 A-B.
    if re.fullmatch(_NUMS + r"\s+[A-Z](?:\s*[-–]\s*[A-Z]){1,2}",
                    txt):
        return {"category": "gdt_frame",
                "reason": "GD&T tolerance value with datum "
                          "reference(s); recorded for engineer "
                          "review."}
    # Standard reference alone: DIN 3967 / ISO 2768.
    if re.fullmatch(r"(?:DIN|ISO|EN|ASME|JIS|BS)\s+\d{2,5}"
                    r"(?:[-–]\d+)?", txt, re.IGNORECASE):
        return {"category": "standard_reference",
                "reason": "Standard reference; non-geometric."}
    # MIN/MAX limit dimension: 0.50 min.
    m = _LIMIT_MINMAX.match(txt)
    if m and (m.group(1) or m.group(4)):
        tok = parse_dimension_token(m.group(2))
        if tok is not None:
            which = (m.group(1) or m.group(4)).upper()
            unit = normalize_unit(m.group(3)) or primary_unit
            return _bound(
                "limit_dimension",
                f"Limit dimension: {tok['value']:g} "
                f"{unit or '(unit unresolved)'} {which} "
                f"(modeled value must satisfy the limit or clarify).",
                value_mm=_value_mm(tok["value"], unit),
                nominal=tok["value"], unit=unit, descriptor=which,
                limit_min=_value_mm(tok["value"], unit)
                if which == "MIN" else None,
                limit_max=_value_mm(tok["value"], unit)
                if which == "MAX" else None)
    return None


# ---------------------------------------------------------------------------
# Phase 25: catalog annotation roles. Bound kinds still BLOCK VERIFIED
# until a builder models them; non-geometric only for clear metadata
# (headings, legends, type/grade/temperature notes, part codes).
# ---------------------------------------------------------------------------

_QTY_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
              "six": 6, "eight": 8}
_FRAC = r"(?:(\d+)\s+)?(\d+)\s*/\s*(2|4|8|16|32|64)"
_VAL = r"(?:\d+(?:\.\d+)?|\.\d+|" + _FRAC + r")"


def _frac_value(whole, num, den):
    return (int(whole) if whole else 0) + int(num) / int(den)


def _value_with_frac(m, base):
    """Value from a _VAL match whose fraction groups start at base+1."""
    txt = m.group(base)
    if "/" in txt:
        return _frac_value(m.group(base + 1), m.group(base + 2),
                           m.group(base + 3))
    return float(txt)


def _classify_phase25(txt: str,
                      primary_unit: str | None) -> Dict[str, Any] | None:
    t = txt.strip().replace("“", '"').replace("”", '"')
    low = t.lower()
    # Taper rate: Barrel Taper: 1.6783" per ft / taper 3/4 in/ft /
    # taper 1:12 / taper 3°.  Rate is diameter change per axial
    # length; included angle = 2*atan(rate/2).  Bound until a
    # tapered feature models it; direction (which end is large)
    # still needs depiction/section evidence.
    m = re.fullmatch(
        r"(?:barrel\s+|bore\s+|outer\s+)?taper\s*[:=]?\s*"
        r"(\d+(?:\.\d+)?|\.\d+|\d+\s*/\s*\d+)\s*"
        r"(?:\"|in|inch(?:es)?)?\s*(?:per|/)\s*(ft|foot|in|inch|mm)\.?",
        t, re.IGNORECASE)
    if m:
        _num = m.group(1).replace(" ", "")
        _val = (float(_num.split("/")[0]) / float(_num.split("/")[1])
                if "/" in _num else float(_num))
        _per_mm = {"ft": 304.8, "foot": 304.8, "in": 25.4,
                   "inch": 25.4, "mm": 1.0}[m.group(2).lower()]
        _rate = _val * 25.4 / _per_mm if m.group(2).lower() != "mm" \
            else _val
        import math as _math
        _ang = 2.0 * _math.degrees(_math.atan(_rate / 2.0))
        return _bound(
            "taper_callout",
            f"Taper callout: {_val:g} per {m.group(2)} "
            f"(diameter rate {_rate:.5f} mm/mm, included angle "
            f"{_ang:.3f}°; tapered surface must be modeled with "
            "direction/large-end diameter or clarified).",
            value_mm=None, nominal=_val, unit="taper_rate",
            value_deg=round(_ang, 4), taper_rate=round(_rate, 6),
            descriptor="TAPER")
    m = re.fullmatch(
        r"(?:barrel\s+|bore\s+|outer\s+)?taper\s*[:=]?\s*"
        r"(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)\.?",
        t, re.IGNORECASE)
    if m and float(m.group(2)) > 0:
        _rate = float(m.group(1)) / float(m.group(2))
        import math as _math
        _ang = 2.0 * _math.degrees(_math.atan(_rate / 2.0))
        return _bound(
            "taper_callout",
            f"Taper callout: {m.group(1)}:{m.group(2)} "
            f"(diameter rate {_rate:.5f} mm/mm, included angle "
            f"{_ang:.3f}°; tapered surface must be modeled with "
            "direction/large-end diameter or clarified).",
            value_mm=None, nominal=_rate, unit="taper_rate",
            value_deg=round(_ang, 4), taper_rate=round(_rate, 6),
            descriptor="TAPER")
    # Setscrew callout: TWO, 3/8 - 16 SETSCREW / 2x M6 SET SCREW.
    m = re.fullmatch(
        r"(?:(one|two|three|four|five|six|eight|\d+)\s*[,x×]?\s*)?"
        r"(" + _FRAC + r"|\d+(?:\.\d+)?|M\d+(?:\.\d+)?)"
        r"(?:\s*[-–]\s*(\d+))?\s+set\s*screws?\.?",
        t, re.IGNORECASE)
    if m:
        qty = _QTY_WORDS.get((m.group(1) or "").lower())
        if qty is None and m.group(1) and m.group(1).isdigit():
            qty = int(m.group(1))
        nominal_txt = m.group(2)
        if nominal_txt.upper().startswith("M"):
            nominal = float(nominal_txt[1:])
            unit, value_mm = "mm", nominal
        elif "/" in nominal_txt:
            nominal = _frac_value(m.group(3), m.group(4), m.group(5))
            unit, value_mm = "in", nominal * MM_PER_INCH
        else:
            nominal = float(nominal_txt)
            unit = primary_unit
            value_mm = _value_mm(nominal, unit)
        return _bound(
            "setscrew_callout",
            f"Setscrew callout: {qty or '?'}x {nominal_txt}"
            + (f"-{m.group(6)}" if m.group(6) else "")
            + " setscrew(s) (radial threaded hole(s) must be modeled "
              "with position/depth or clarified; not guessed).",
            value_mm=value_mm, nominal=nominal, unit=unit,
            quantity=qty, descriptor="SETSCREW")
    # Keyway fraction pair, either order: 1/4 X 1/8 KEYWAY.
    m = re.fullmatch(
        r"(?:keyway\s+)?(" + _FRAC + r"|\d+(?:\.\d+)?|\.\d+)\s*[xX×]\s*"
        r"(" + _FRAC + r"|\d+(?:\.\d+)?|\.\d+)\s*(?:\"|in)?\s*keyway\.?",
        t, re.IGNORECASE) or re.fullmatch(
        r"keyway\s+(" + _FRAC + r"|\d+(?:\.\d+)?|\.\d+)\s*[xX×]\s*"
        r"(" + _FRAC + r"|\d+(?:\.\d+)?|\.\d+)\s*(?:\"|in)?\.?",
        t, re.IGNORECASE)
    if m:
        def _pair_val(txtv, g):
            if "/" in txtv:
                return _frac_value(m.group(g + 1), m.group(g + 2),
                                   m.group(g + 3)), "in"
            return float(txtv), primary_unit
        width, wunit = _pair_val(m.group(1), 1)
        depth, _du = _pair_val(m.group(5), 5)
        unit = wunit or primary_unit
        return _bound(
            "keyway_callout",
            f"Keyway callout: width {width:g} x depth {depth:g} "
            f"{unit or '(unit unresolved)'} (hub/shaft keyway must be "
            "modeled or clarified; host bore/position not guessed).",
            value_mm=_value_mm(width, unit), nominal=width, unit=unit,
            width_mm=_value_mm(width, unit),
            depth_mm=_value_mm(depth, unit), descriptor="KEYWAY")
    # Slot pair: 3/8" x 2" Slots.
    m = re.fullmatch(
        r"(" + _VAL + r")\s*(\"|in|mm)?\s*[xX×]\s*(" + _VAL + r")\s*"
        r"(\"|in|mm)?\s+slots?\.?", t, re.IGNORECASE)
    if m:
        unit = normalize_unit(m.group(5) or m.group(9)) or (
            "in" if "/" in t else primary_unit)
        w = _value_with_frac(m, 1)
        ln = _value_with_frac(m, 6)
        return _bound(
            "slot_callout",
            f"Slot callout: {w:g} x {ln:g} "
            f"{unit or '(unit unresolved)'} slot(s) (must be modeled "
            "with count/position or clarified).",
            value_mm=_value_mm(w, unit), nominal=w, unit=unit,
            width_mm=_value_mm(w, unit), length_mm=_value_mm(ln, unit),
            descriptor="SLOT")
    # Descriptor + value + Dia. / value Dia. / Hole, value.
    m = re.fullmatch(
        r"(?:(hole|bolt|plate|thread|bore|boss|ring|pin|shaft|hub)"
        r"\s*,?\s*)?(" + _VAL + r")\s*(\"|″|in|mm)?\s*"
        r"(dia\.?|diameter)\s*(?:\((\d+)\)\s*)?"
        r"(?:req[’']?d|required|typ\.?|\(typ\.?\))?\.?",
        t, re.IGNORECASE)
    if m and (m.group(1) or m.group(7)):
        val = _value_with_frac(m, 2)
        unit = normalize_unit(m.group(6)) or (
            "in" if "/" in t else primary_unit)
        desc = (m.group(1) or "diameter").upper()
        return _bound(
            "diameter_dimension",
            f"{desc.title()} diameter: Ø{val:g} "
            f"{unit or '(unit unresolved)'} (reconcile against modeled "
            "hole/bore/boss or clarify).",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            diameter_mm=_value_mm(val, unit),
            quantity=int(m.group(8)) if m.group(8) else None,
            descriptor=desc)
    m = re.fullmatch(
        r"(hole|bore)\s*,?\s*(" + _VAL + r")\s*(\"|″|in|mm)?\.?",
        t, re.IGNORECASE)
    if m:
        val = _value_with_frac(m, 2)
        unit = normalize_unit(m.group(6)) or (
            "in" if "/" in t else primary_unit)
        return _bound(
            "diameter_dimension",
            f"{m.group(1).title()} diameter: Ø{val:g} "
            f"{unit or '(unit unresolved)'} (reconcile against modeled "
            "hole/bore or clarify).",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            diameter_mm=_value_mm(val, unit),
            descriptor=m.group(1).upper())
    # Value + descriptor noun: 1/2" Thickness / Height 5".
    m = re.fullmatch(
        r"(?:(thickness|height|width|length|depth)\s+)?(" + _VAL + r")"
        r"\s*(\"|″|in|mm)?\s*(thickness|height|width|length|depth)?\.?",
        t, re.IGNORECASE)
    if m and (m.group(1) or m.group(7)) and not (
            m.group(1) and m.group(7)):
        val = _value_with_frac(m, 2)
        unit = normalize_unit(m.group(6)) or (
            "in" if "/" in t else primary_unit)
        desc = (m.group(1) or m.group(7)).upper()
        return _bound(
            "descriptor_dimension",
            f"{desc.title()} dimension: {val:g} "
            f"{unit or '(unit unresolved)'} (reconcile against modeled "
            f"{desc.lower()} or clarify).",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            descriptor=desc)
    # Typical / required qualifiers on a bare value: .468 typ. / 1 typ.
    m = re.fullmatch(
        r"\(?(" + _VAL + r")\s*(\"|″|in|mm)?\s*\)?\s*"
        r"(?:\((typ\.?|typical)\)|(typ\.?|typical)|"
        r"\((\d+)\)\s*(?:req[’']?d|required))\.?",
        t, re.IGNORECASE)
    if m:
        val = _value_with_frac(m, 1)
        unit = normalize_unit(m.group(5)) or (
            "in" if "/" in t else primary_unit)
        return _bound(
            "typical_dimension",
            f"Typical dimension: {val:g} "
            f"{unit or '(unit unresolved)'} (typical feature size; "
            "reconcile against modeled features or clarify which "
            "feature it dimensions).",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            quantity=int(m.group(8)) if m.group(8) else None,
            descriptor="TYP")
    m = re.fullmatch(r"\((\d+)\)\s*(?:req[’']?d|required)\.?",
                     t, re.IGNORECASE)
    if m:
        return _bound(
            "quantity_callout",
            f"Quantity callout: ({m.group(1)}) required (feature "
            "count must be modeled or clarified; feature not named "
            "in this fragment).",
            value_mm=None, nominal=None, unit=primary_unit,
            quantity=int(m.group(1)), descriptor="REQD")
    # Radius abbreviation: .343 r. / .187 r. typ.
    m = re.fullmatch(
        r"(" + _VAL + r")\s*(\"|in|mm)?\s*r\.?\s*(?:typ\.?)?\.?",
        t, re.IGNORECASE)
    if m:
        val = _value_with_frac(m, 1)
        unit = normalize_unit(m.group(5)) or primary_unit
        return _bound(
            "radius_dimension",
            f"Radius dimension: R{val:g} "
            f"{unit or '(unit unresolved)'} (reconcile against modeled "
            "fillet/arc or clarify).",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            descriptor="RADIUS")
    # Angle only / pressure angle: 45° / Pressure 20°.
    m = re.fullmatch(r"(?:(pressure)\s+)?(\d+(?:\.\d+)?)\s*(?:[°˚]|̊)\.?",
                     t, re.IGNORECASE)
    if m:
        ang = float(m.group(2))
        return _bound(
            "angle_callout",
            f"Angle callout: {ang:g}°"
            + (" pressure angle" if m.group(1) else "")
            + " (angled feature/pattern must be modeled or clarified).",
            value_mm=None, nominal=ang, unit="deg", angle_deg=ang,
            descriptor="PRESSURE ANGLE" if m.group(1) else "ANGLE")
    # Deviation only: +0.0005" / -0.010".
    m = re.fullmatch(r"([+-])\s*(\d+(?:\.\d+)?|\.\d+)\s*(\"|″|”|in|mm)?",
                     t)
    if m:
        dev = float(m.group(2)) * (1 if m.group(1) == "+" else -1)
        unit = normalize_unit(m.group(3)) or primary_unit
        return _bound(
            "tolerance_callout",
            f"Tolerance deviation {dev:+g} "
            f"{unit or '(unit unresolved)'} with no nominal in the "
            "callout — what nominal/feature does it qualify? Nominal "
            "not guessed; VERIFIED blocked until bound.",
            value_mm=None, nominal=None, unit=unit,
            deviations=[dev], descriptor="DEVIATION")
    # Range / upto: 1 1/8" to 2" / Upto 1".
    m = re.fullmatch(
        r"(?:up\s*to\s+|upto\s+)?(" + _VAL + r")\s*(\"|″|”|in|mm)?"
        r"(?:\s+to\s+(" + _VAL + r")\s*(\"|″|”|in|mm)?)?\.?",
        t, re.IGNORECASE)
    if m and (low.startswith("up") or m.group(6)):
        unit = normalize_unit(m.group(5) or m.group(10)) or (
            "in" if "/" in t else primary_unit)
        lo = _value_with_frac(m, 1)
        hi = _value_with_frac(m, 6) if m.group(6) else None
        return _bound(
            "limit_dimension",
            f"Limit/range dimension: {lo:g}"
            + (f" to {hi:g}" if hi is not None else " (up to)")
            + f" {unit or '(unit unresolved)'} (modeled value must "
              "satisfy the limit or clarify).",
            value_mm=_value_mm(hi if hi is not None else lo, unit),
            nominal=hi if hi is not None else lo, unit=unit,
            limit_min=_value_mm(lo, unit) if hi is not None else None,
            limit_max=_value_mm(hi if hi is not None else lo, unit),
            descriptor="RANGE")
    # Feet-inch: 1'-6" (optional trailing fragment digit).
    m = re.fullmatch(r"(\d+)'\s*-\s*(\d+(?:\.\d+)?)\"\s*\d?", t)
    if m:
        val = int(m.group(1)) * 12 + float(m.group(2))
        return _bound(
            "fraction_dimension",
            f"Feet-inch dimension: {t} = {val:g} in "
            f"({val * MM_PER_INCH:.3f} mm).",
            value_mm=val * MM_PER_INCH, nominal=val, unit="in")
    # Gauge stock: 10 ga. Plate (gauge system ambiguous: never convert).
    m = re.fullmatch(r"(\d+)\s*ga\.?\s*(plate|sheet|steel)?\.?",
                     t, re.IGNORECASE)
    if m:
        return _bound(
            "gauge_callout",
            f"Gauge stock callout: {m.group(1)} ga"
            + (f" {m.group(2)}" if m.group(2) else "")
            + " (gauge system/thickness in mm must be confirmed; "
              "gauge is not converted by guessing).",
            value_mm=None, nominal=float(m.group(1)),
            unit=primary_unit, descriptor="GAUGE")
    # Thread port: EE NPT (2) / 1/2 NPT.
    m = re.fullmatch(
        r"([A-Z]{1,3}|\d+(?:/\d+)?)\s+NPT\s*(?:\((\d+)\))?\.?",
        t, re.IGNORECASE)
    if m:
        return _bound(
            "thread_callout",
            f"NPT thread port callout: {m.group(1)} NPT"
            + (f" ({m.group(2)} places)" if m.group(2) else "")
            + " (port size/position/depth must be modeled or "
              "clarified).",
            value_mm=None, nominal=None, unit=primary_unit,
            quantity=int(m.group(2)) if m.group(2) else None,
            descriptor="NPT")
    # Symbol formula: J=F/2 / F J=5 / J J=F/2.
    if re.fullmatch(r"(?:[A-Za-z]\s+)?[A-Za-z]\d?\s*=\s*"
                    r"[A-Za-z]\d?\s*/\s*\d+", t):
        return _bound(
            "parametric_symbol",
            f"Parametric symbol relation '{t}' (symbol value is "
            "keyed to the size table/variant; select a variant to "
            "bind it).",
            value_mm=None, nominal=None, unit=primary_unit,
            descriptor="SYMBOL")
    # Quoted symbol label: "L".
    if re.fullmatch(r"[\"“”'][A-Za-z]\d?[\"“”']", t):
        return _bound(
            "parametric_symbol",
            f"Parametric symbol label {t} (keyed to the size "
            "table/variant; select a variant to bind it).",
            value_mm=None, nominal=None, unit=primary_unit,
            descriptor="SYMBOL")
    # Size/code lists: 40, 60, 90 / A, C, D, ... / MN, N, Q, ...
    if re.fullmatch(r"\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?){2,}", t) or \
            re.fullmatch(r"[A-Z]{1,2}(?:\s*,\s*(?:[A-Z]{1,2}|\d+)){3,}",
                         t):
        return _bound(
            "size_list",
            f"Size/code option list '{t}' (catalog options, not a "
            "single dimension; select the variant/size to bind).",
            value_mm=None, nominal=None, unit=primary_unit,
            descriptor="SIZE LIST")
    # Inspection note: 5 UT 25%.
    if re.fullmatch(r"\d+\s+(UT|MT|PT|RT|VT)\s+\d+(?:\.\d+)?%",
                    t, re.IGNORECASE):
        return {"category": "inspection_note",
                "reason": "Non-destructive inspection coverage note; "
                          "non-geometric."}
    # Hardness / temperature / grade metadata.
    if re.search(r"\b\d+\s*HB\b", t) or re.search(
            r"temperature resistant|up to\s+-?\d+\s*°[FC]", low):
        return {"category": "material_note",
                "reason": "Hardness/temperature specification; "
                          "non-geometric."}
    if re.search(r"\bgrade\s+[A-Z]\d\b", t, re.IGNORECASE) and \
            re.search(r"\b(JIS|ISO|DIN|EN|ASME)\b", t):
        return {"category": "standard_reference",
                "reason": "Precision grade / standard reference; "
                          "non-geometric."}
    # Unit conversion identities: 1mm=0.03937inch / 1N=0.102kgf=...
    if re.fullmatch(r"1\s*(mm|inch|in|N|kgf|lbs?)\s*=.*", t,
                    re.IGNORECASE) and "=" in t:
        return {"category": "units_note",
                "reason": "Unit conversion identity; non-geometric."}
    # Section headings: 4 Specifications / 4.2 Dimensions.
    if re.fullmatch(r"\d+(?:\.\d+)?\s+(specifications?|dimensions?|"
                    r"description|features?|ordering|notes?)",
                    t, re.IGNORECASE):
        return {"category": "catalog_meta",
                "reason": "Catalog section heading; non-geometric."}
    # Page references: Page 50 / Pages 42~44 / Fig.1.
    if re.fullmatch(r"(pages?\s+\d+(?:\s*[~\-–]\s*\d+)?|fig\.?\s*\d+)",
                    t, re.IGNORECASE):
        return {"category": "catalog_meta",
                "reason": "Page/figure reference; non-geometric."}
    # Numbered ordering-code legend: 1 Model / 5 Preload amount /
    # 1 Base diameter d1 / 4 Length of track rail(800 mm).
    m = re.fullmatch(r"[1-9]\s+([A-Z][a-z]{2,}[A-Za-z0-9 /()\-]{0,40})", t)
    if m and not re.search(r"\d+\s*(mm|in|inch)\b", low):
        words = m.group(1).split()
        if len(words) <= 5 and (not re.search(
                r"\b(hole|bore|diameter|thickness|depth|radius)\b",
                low) or re.search(r"\b(model|type|class|amount|"
                                  r"specification|diameter\s+[a-z]\d|"
                                  r"thread\s+[a-z]\d)\b", low)):
            return {"category": "catalog_meta",
                    "reason": "Numbered ordering-code legend entry; "
                              "non-geometric."}
    if re.fullmatch(r"\d+\s+length of [a-z ]+\(\d+(?:\.\d+)?\s*mm\)",
                    t, re.IGNORECASE):
        return _bound(
            "descriptor_dimension",
            f"Ordering-code legend length example '{t}' (confirm "
            "whether this is the selected length or a code example "
            "before VERIFIED).",
            value_mm=None, nominal=None, unit=primary_unit,
            descriptor="LENGTH")
    # Type descriptions: B2 Solid ... base / Type B1 / 3 Type.
    if re.fullmatch(r"[•·\-]?\s*type\s+[A-Z]\d(?:\s*/\s*[A-Z]\d)?",
                    t, re.IGNORECASE) or re.fullmatch(
            r"\d+\s+type", t, re.IGNORECASE) or re.fullmatch(
            r"[A-Z]\d\s+[A-Za-z][A-Za-z® /]{3,40}\bbase\b",
            t, re.IGNORECASE):
        return {"category": "catalog_meta",
                "reason": "Product type/base description; "
                          "non-geometric."}
    # Type designation fragments: (type NB 10) / and NB 16).
    if re.fullmatch(r"\(?type\s+[A-Z]{1,3}\s+\d+\)?", t,
                    re.IGNORECASE) or re.fullmatch(
            r"(?:and\s+)?[A-Z]{1,3}\s+\d+\)", t):
        return {"category": "catalog_meta",
                "reason": "Type designation fragment; non-geometric."}
    # Product title with model: Word PR 6144 / SUS Module 1.
    if re.fullmatch(r"[A-Za-z][A-Za-z\-]*\s+[A-Z]{1,3}\s+\d{3,5}", t) \
            or re.fullmatch(r"[A-Z]{2,4}\s+module\s+\d+", t,
                            re.IGNORECASE) or re.fullmatch(
            r"special\s+symbol\s*\d*", t, re.IGNORECASE):
        return {"category": "catalog_meta",
                "reason": "Product title/model designation; "
                          "non-geometric."}
    # Part codes: 15018-2 / MB-4 / MB-<placeholder>.
    if re.fullmatch(r"\d{4,6}-\d{1,4}", t) or re.fullmatch(
            r"[A-Z]{1,4}-[\d❑□■]+", t):
        return {"category": "catalog_meta",
                "reason": "Part/catalog code; non-geometric."}
    # Assembly part label: Backer Ring 3 (words + item digit, no unit).
    if re.fullmatch(
            r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+"
            r"(?:Ring|Plate|Bracket|Hub|Shaft|Cover|Base|Block|"
            r"Flange|Collar|Pin|Bolt|Nut|Washer|Gasket|Housing|"
            r"Arm|Leg|Foot|Cap|Sleeve|Bushing)\s+\d", t):
        return {"category": "assembly_label",
                "reason": "Assembly part/item label; non-geometric."}
    # Footnote prose with supply/option values: bound, still blocking.
    if (t.startswith("†") or len(t.split()) >= 10) and re.search(
            r"\b(supplied|unless|quoted|used in|maximum length|"
            r"option|available)\b", low):
        return _bound(
            "prose_dimension",
            f"Catalog footnote '{t[:80]}' carries size/length "
            "values — confirm whether they dimension this part or "
            "an accessory/option before VERIFIED.",
            value_mm=None, nominal=None, unit=primary_unit,
            descriptor="FOOTNOTE")
    # Descriptor comma value with no Dia. word: Thread, 8".
    m = re.fullmatch(
        r"(thread|hole|bore|bolt)\s*,\s*(" + _VAL + r")\s*"
        r"(\"|″|”|in|mm)?\.?", t, re.IGNORECASE)
    if m:
        val = _value_with_frac(m, 2)
        unit = normalize_unit(m.group(6)) or (
            "in" if "/" in t else primary_unit)
        return _bound(
            "diameter_dimension",
            f"{m.group(1).title()} diameter: Ø{val:g} "
            f"{unit or '(unit unresolved)'} (reconcile against modeled "
            "hole/bore/thread or clarify).",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            diameter_mm=_value_mm(val, unit),
            descriptor=m.group(1).upper())
    # Compound descriptor: Hole in Base Hole, 1 1/4" Dia.
    m = re.search(r"(" + _VAL + r")\s*(\"|″|”|in|mm)?\s*"
                  r"(dia\.?|diameter)\s*(?:\(typ\.?\))?\.?$",
                  t, re.IGNORECASE)
    if m and re.search(r"\b(hole|bore|bolt|plate|base)\b", low):
        val = _value_with_frac(m, 1)
        unit = normalize_unit(m.group(5)) or (
            "in" if "/" in t else primary_unit)
        return _bound(
            "diameter_dimension",
            f"Diameter callout in '{t}': Ø{val:g} "
            f"{unit or '(unit unresolved)'} (reconcile against modeled "
            "hole/bore or clarify).",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            diameter_mm=_value_mm(val, unit), descriptor="DIAMETER")
    # Ordering/model code with embedded size fragments:
    # LPSO-1.25-5/16X18-B2 (code, not a dimension span).
    if re.fullmatch(r"[A-Z]{2,6}-\d+(?:\.\d+)?(?:-[A-Za-z0-9/]+)+",
                    t):
        return {"category": "catalog_meta",
                "reason": "Ordering/model code; non-geometric."}
    # Bare inch fraction with curly quote: 3/8".
    m = re.fullmatch(r"(?:(\d+)\s+)?(\d+)\s*/\s*(2|4|8|16|32|64)"
                     r"\s*(\"|in|inch)", t, re.IGNORECASE)
    if m:
        val = _frac_value(m.group(1), m.group(2), m.group(3))
        return _bound(
            "fraction_dimension",
            f"Inch fraction dimension: {t} = {val:g} in "
            f"({val * MM_PER_INCH:.3f} mm).",
            value_mm=val * MM_PER_INCH, nominal=val, unit="in")
    # Bracketed secondary value alone: [2.28] (dual-unit partner).
    m = re.fullmatch(r"\[(\d+(?:[.,]\d+)?)\]\s*([A-Za-z])?", t)
    if m:
        return _bound(
            "dual_unit_dimension",
            f"Bracketed secondary dimension [{m.group(1)}] "
            "(dual-unit partner value; primary must be modeled or "
            "the pair clarified).",
            value_mm=None, nominal=float(m.group(1).replace(",", ".")),
            unit=primary_unit, descriptor="BRACKETED")
    # Merged bracketed pair + symbol: [2.12] [1.42] D.
    if re.fullmatch(r"(?:\[\d+(?:[.,]\d+)?\]\s*){2}[A-Za-z]?", t):
        return _bound(
            "dual_unit_dimension",
            f"Merged bracketed secondary dimensions '{t}' "
            "(dual-unit partners; primaries must be modeled or "
            "clarified).",
            value_mm=None, nominal=None, unit=primary_unit,
            descriptor="BRACKETED")
    # Flange/type variant labels and connector drawing notes.
    if re.fullmatch(r"(flange\s+)?type\s+\d+\s*(and|\+|&)\s*\d+",
                    t, re.IGNORECASE) or re.fullmatch(
            r"\(drawing with [A-Z]\d+ connector\)", t, re.IGNORECASE) \
            or re.fullmatch(r"sensor size\s+\d+", t, re.IGNORECASE):
        return {"category": "catalog_meta",
                "reason": "Variant/type/connector label; "
                          "non-geometric."}
    # Thread qty + depth fragment: 1 x M3, 6 / 2 x M4, 8.
    m = re.fullmatch(r"(\d+)\s*[x×]\s*M(\d+(?:\.\d+)?)\s*,\s*"
                     r"(\d+(?:\.\d+)?)", t, re.IGNORECASE)
    if m:
        return _bound(
            "thread_callout",
            f"Thread callout: {m.group(1)}x M{m.group(2)} depth "
            f"{m.group(3)} (threaded holes must be modeled with "
            "position/depth or clarified).",
            value_mm=float(m.group(2)), nominal=float(m.group(2)),
            unit="mm", quantity=int(m.group(1)),
            depth_mm=float(m.group(3)), descriptor="THREAD")
    # Square/round flange size: Square flange, 63.5.
    m = re.fullmatch(r"(square|round)\s+flange\s*,\s*"
                     r"(\d+(?:[.,]\d+)?)", t, re.IGNORECASE)
    if m:
        val = float(m.group(2).replace(",", "."))
        return _bound(
            "descriptor_dimension",
            f"{m.group(1).title()} flange size {val:g} "
            f"{primary_unit or '(unit unresolved)'} (reconcile "
            "against modeled flange envelope or clarify).",
            value_mm=_value_mm(val, primary_unit), nominal=val,
            unit=primary_unit, descriptor="FLANGE")
    # Decimal-comma value + diameter symbol letter: 2,28 D.
    m = re.fullmatch(r"(\d+,\d+)\s+D", t)
    if m:
        val = float(m.group(1).replace(",", "."))
        return _bound(
            "diameter_dimension",
            f"Diameter dimension {val:g} "
            f"{primary_unit or '(unit unresolved)'} (decimal-comma "
            "value with diameter marker; reconcile against modeled "
            "bore/OD or clarify).",
            value_mm=_value_mm(val, primary_unit), nominal=val,
            unit=primary_unit,
            diameter_mm=_value_mm(val, primary_unit),
            descriptor="DIAMETER")
    # Fit class + diameter marker: h7 D.
    if re.fullmatch(r"[a-zA-Z]\d{1,2}\s+D", t):
        return _bound(
            "fit_fragment",
            f"Fit fragment '{t}' with no nominal in the callout — "
            "what nominal/feature does it qualify? Nominal not "
            "guessed; VERIFIED blocked until bound.",
            value_mm=None, nominal=None, unit=primary_unit,
            fragment=True, descriptor="FIT")
    # Quantity fragment: (3x).
    m = re.fullmatch(r"\((\d+)\s*[x×]\)", t, re.IGNORECASE)
    if m:
        return _bound(
            "quantity_callout",
            f"Quantity callout: ({m.group(1)}x) (feature count must "
            "be modeled or clarified).",
            value_mm=None, nominal=None, unit=primary_unit,
            quantity=int(m.group(1)), descriptor="QTY")
    # Angle pair: 5° 47°.
    if re.fullmatch(r"\d+(?:\.\d+)?°\s+\d+(?:\.\d+)?°", t):
        return _bound(
            "angle_callout",
            f"Angle pair callout '{t}' (angled features must be "
            "modeled or clarified).",
            value_mm=None, nominal=None, unit="deg",
            descriptor="ANGLE")
    # DIN size conversion label: 1/2 DIN to 1/4 DIN.
    if re.fullmatch(r"\d+/\d+\s+DIN\s+to\s+\d+/\d+\s+DIN", t,
                    re.IGNORECASE):
        return {"category": "catalog_meta",
                "reason": "DIN size conversion label; non-geometric."}
    # Merged dual-unit values: (92 mm) 5.94 in. / (5 mm) (6 mm).
    if re.fullmatch(r"\(\d+(?:\.\d+)?\s*mm\)\s*"
                    r"(?:\d+(?:\.\d+)?\s*in\.?|"
                    r"\(\d+(?:\.\d+)?\s*mm\))", t, re.IGNORECASE) or \
            re.fullmatch(r"\d+(?:\.\d+)?\s*in\.\s*\(\d+\)\s*"
                         r"\d+(?:\.\d+)?\s*in\.?", t, re.IGNORECASE):
        return _bound(
            "dual_unit_dimension",
            f"Merged dual-unit dimensions '{t}' (reconcile against "
            "modeled features or clarify which feature each "
            "dimensions).",
            value_mm=None, nominal=None, unit=primary_unit,
            descriptor="DUAL")
    # Bare unit / separator fragments.
    if re.fullmatch(r"[A-Z]{1,2}-[A-Z]{3,}\.\.\.[A-Z]\d", t) or \
            re.fullmatch(r"unit number\s+\d+\)?", t, re.IGNORECASE):
        return {"category": "catalog_meta",
                "reason": "Catalog model/unit designation; "
                          "non-geometric."}
    if t in ("mm", "in", "inch", "|", "/", "P/L", "/U"):
        return {"category": "units_note" if t in ("mm", "in", "inch")
                else "catalog_meta",
                "reason": "Unit/separator fragment; non-geometric."}
    return None

def _classify_phase29(txt: str,
                      primary_unit: str | None) -> Dict[str, Any] | None:
    """Phase 29 generic annotation kinds (seen-exam taxonomy).

    Bound kinds reuse existing reconciliation (unmodeled = blocking
    precise question, never silently dropped). Non-geometric kinds
    are shapes that cannot be a part dimension: catalog numbers
    (letter + >=6 digits / >=7 bare digits), colour codes, merged
    fraction table rows, tolerance fragments with no nominal,
    bullet marketing prose, registered marks.
    """
    t = txt.strip()
    # Catalog/part number embedded in a text line: R123456789,
    # ABC1234567, or a bare >=7-digit integer. A radius/diameter
    # leader never carries 6+ integer digits (that is >99999 mm).
    _ymd = re.fullmatch(r"((?:19|20)\d{2})(\d{2})(\d{2})", t)
    if _ymd and 1 <= int(_ymd.group(2)) <= 12 and \
            1 <= int(_ymd.group(3)) <= 31:
        return {"category": "revision_table",
                "reason": "Date stamp (YYYYMMDD) in title/revision block."}
    if re.search(r"\b[A-Za-z]{1,3}\d{6,}\b", t) or \
            re.fullmatch(r"\d{7,}", t):
        return {"category": "catalog_meta",
                "reason": "Catalog/part number (letter + 6+ digits or "
                          "7+ digit integer); not a dimension."}
    if re.fullmatch(r"[\u00ae\u2122]", t):
        return {"category": "catalog_meta",
                "reason": "Registered/trademark mark; non-geometric."}
    # Colour code: RAL 7004 (finish specification, not a dimension).
    if re.search(r"\bRAL\s*\d{4}\b", t, re.IGNORECASE):
        return {"category": "catalog_meta",
                "reason": "Colour/finish code (RAL); non-geometric."}
    # Bullet marketing/profile prose: bullet glyph + sentence words.
    if re.match(r"^[\u25b6\u25ba\u2022\u00b7]+\s*", t) and \
            len(_ALPHA_WORD.findall(t)) >= 3 and \
            not re.search(r"[\u00d8\u2300\u2205]\s*\d|\bR\s*\d", t):
        return {"category": "marketing_copy",
                "reason": "Bullet marketing/profile prose; the size "
                          "designation names a profile family, not a "
                          "part dimension."}
    # Parenthesized quantity leader: (4X) 5.50 / (4X) \u00d85.50.
    m = re.fullmatch(
        r"\(\s*(\d{1,2})\s*[xX\u00d7]\s*\)\s*"
        r"([\u00d8\u2300\u2205]?\s*" + _NUMS + r")"
        r"\s*(mm|in\.?|inch(?:es)?|\")?", t, re.IGNORECASE)
    if m and 1 <= int(m.group(1)) <= 64:
        tok = parse_dimension_token(m.group(2))
        unit = normalize_unit(m.group(3)) or primary_unit
        if tok is not None and tok["value"] > 0:
            vmm = _value_mm(tok["value"], unit)
            return _bound(
                "quantity_dimension",
                f"Quantity dimension: {m.group(1)}X "
                f"{tok['value']:g} {unit or '(unit unresolved)'} "
                "(parenthesized quantity; feature count/diameter "
                "must be modeled or clarified).",
                value_mm=vmm,
                diameter_mm=vmm if tok.get("symbol") else None,
                nominal=tok["value"], unit=unit,
                quantity=int(m.group(1)))
    # Gauge thread: 4-40 / 4-40 THREAD / #4-40 (standard TPI set,
    # gauge <= 12; a bare range with non-standard pitch stays
    # blocking).
    m = re.fullmatch(
        r"#?(\d{1,2})\s*-\s*(\d{2})\s*"
        r"(thread|unc|unf|unef)?\.?$", t, re.IGNORECASE)
    if m and (int(m.group(1)), int(m.group(2))) in (
            (0, 80), (1, 64), (1, 72), (2, 56), (2, 64), (3, 48),
            (3, 56), (4, 40), (4, 48), (5, 40), (5, 44), (6, 32),
            (6, 40), (8, 32), (8, 36), (10, 24), (10, 32),
            (12, 24), (12, 28)):
        return _bound(
            "thread_callout",
            f"Thread callout: #{m.group(1)}-{m.group(2)} gauge "
            "thread (depth/positions reconcile downstream).",
            unit="in", thread=f"#{m.group(1)}-{m.group(2)}",
            tpi=int(m.group(2)), quantity=None)
    # Tolerance fragment with no nominal: +.0000/ / -.0002 +/- .010
    # / +/- .010 / \u00b1.010. General tolerance, not a feature size.
    if re.fullmatch(
            r"[+-]\s*" + _NUMS + r"\s*/"
            r"|[+-]\s*" + _NUMS + r"\s*(?:\+/-|\u00b1)\s*" + _NUMS +
            r"|(?:\+/-|\u00b1)\s*" + _NUMS, t):
        return {"category": "tolerance_block",
                "reason": "Tolerance fragment with no nominal; "
                          "general tolerance, not a feature size."}
    # Alignment/angular tolerance prose: Self Alignment +/- 2 Degrees.
    if re.search(r"(?:\+/-|\u00b1)\s*" + _NUMS +
                 r"\s*(?:degrees?|\u00b0)", t, re.IGNORECASE) and \
            len(_ALPHA_WORD.findall(t)) >= 2:
        return {"category": "tolerance_block",
                "reason": "Angular/alignment tolerance note; "
                          "non-geometric for solid reconstruction."}
    # Available-size range prose: Diameters from 0.0625 to 1.250".
    if re.fullmatch(
            r"(?:diameters?|sizes?|bores?|lengths?)\s+from\s+" +
            _NUMS + r"\s+to\s+" + _NUMS +
            r"\s*(?:mm|in\.?|inch(?:es)?|\")?\.?$",
            t, re.IGNORECASE):
        return {"category": "spec_table_text",
                "reason": "Catalog available-size range; not a "
                          "dimension of this part."}
    # Merged fraction table row: >=3 fraction tokens, nothing else.
    if len(re.findall(r"\d+\s*/\s*\d+", t)) >= 3 and \
            not re.search(r"[A-Za-z\u00d8\u2300\u2205]", t):
        return {"category": "spec_table_text",
                "reason": "Merged fraction table row (variant "
                          "values); bound via variant selection."}
    # Decimal-comma dimension label: 1,5 / 120,6 (metric format is
    # itself dimension evidence; bound, reconcile must model it).
    m = re.fullmatch(r"(\d+),(\d{1,3})", t)
    if m:
        val = float(f"{m.group(1)}.{m.group(2)}")
        return _bound(
            "explicit_unit_dimension",
            f"Decimal-comma dimension label: {val:g} "
            f"{primary_unit or '(unit unresolved)'} (feature role "
            "must be modeled or clarified).",
            value_mm=_value_mm(val, primary_unit), nominal=val,
            unit=primary_unit, descriptor="DECIMAL_COMMA")
    return None

def _classify_phase42(txt: str,
                      primary_unit: str | None) -> Dict[str, Any] | None:
    """Phase 42 generic annotation-role kinds (unclassified tail).

    Bound kinds carry their value and reuse existing reconciliation:
    unmodeled = blocking precise question, never silently dropped.
    Non-geometric kinds are shapes that cannot be a part dimension
    (ratings, electrical/spec-table entries, ordering-code options,
    headings, standards/dates). Anything ambiguous returns None and
    stays unclassified/blocking."""
    t = txt.strip()
    # Dual-unit parenthetical: 0.59"(15mm) / 5'(1.5m) / +-0.012
    # (+-0.3mm) / +0.0004" (0.01mm). Validated by conversion within
    # printed rounding; unvalidated pairs stay unclassified.
    m = re.fullmatch(
        r"([+-]?|±|\+/-)?\s*(" + _NUMS + r")\s*(\"|in\.?|')\s*"
        r"\(\s*(?:[+-]|±|\+/-)?\s*([\d][\d ]*(?:\.\d+)?|\.\d+)\s*"
        r"(mm|m)\)", t, re.IGNORECASE)
    if m:
        sign, raw, unit_a, raw_b, unit_b = m.groups()
        va = float(raw)
        vb = float(raw_b.replace(" ", ""))
        mm_a = va * (25.4 if unit_a in ('"', "in", "in.") else 304.8)
        mm_b = vb * (1.0 if unit_b.lower() == "mm" else 1000.0)
        if mm_a > 0 and abs(mm_a - mm_b) <= max(0.6, 0.03 * mm_b):
            if sign:
                return _bound(
                    "tolerance_callout",
                    f"Dual-unit tolerance deviation: {t} "
                    f"({mm_a:.3f} mm agrees with {mm_b:g} mm within "
                    "printed rounding); qualifies its nominal.",
                    value_mm=round(mm_a, 4),
                    deviations=[round(mm_a, 4)], unit="mm")
            return _bound(
                "dual_unit_dimension",
                f"Dual-unit dimension: {t} ({mm_a:.2f} mm agrees "
                f"with {mm_b:g} mm within printed rounding; feature "
                "role must be modeled or clarified).",
                value_mm=round(mm_b, 4), nominal=va,
                unit="in" if unit_a != "'" else "ft")
    # Unilateral-tolerance dimension: 2+0.15 / 21.9+1 / L=300+10mm.
    m = re.fullmatch(
        r"(?:[A-Za-z]\s*=\s*)?([Ø⌀∅]?\s*" + _NUMS + r")\s*([+-])\s*("
        + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")?", t, re.IGNORECASE)
    if m:
        tok = parse_dimension_token(m.group(1))
        dev = float(m.group(3))
        if tok is not None and 0 < dev < tok["value"]:
            unit = normalize_unit(m.group(4)) or primary_unit
            sdev = dev if m.group(2) == "+" else -dev
            return _bound(
                "tolerance_dimension",
                f"Dimension with unilateral tolerance: "
                f"{tok['value']:g} {sdev:+g} "
                f"{unit or '(unit unresolved)'} (nominal must be "
                "modeled within ±0.1 mm or clarified).",
                value_mm=_value_mm(tok["value"], unit),
                nominal=tok["value"], unit=unit,
                deviations=[sdev],
                diameter_mm=(_value_mm(tok["value"], unit)
                             if tok.get("symbol") else None))
    # Stacked deviation pair fragment: -0.033 0 / +0.10 -0.05.
    m = re.fullmatch(r"([+-]" + _NUMS + r")\s+([+-]?" + _NUMS + r")", t)
    if m and max(abs(float(m.group(1))), abs(float(m.group(2)))) < 5.0:
        return _bound(
            "tolerance_callout",
            f"Tolerance deviation pair: {m.group(1)} / {m.group(2)} "
            "(qualifies an adjacent nominal; unattached deviations "
            "stay blocking).",
            value_mm=None,
            deviations=[float(m.group(1)), float(m.group(2))],
            unit=primary_unit)
    # Datum + geometric-tolerance value: A 0.05 (letter + sub-mm
    # decimal; 'B 40' variant codes have integer values, excluded).
    m = re.fullmatch(r"([A-HJ-NP])\s+(0\.\d+)", t)
    if m:
        return _bound(
            "geometric_tolerance",
            f"Geometric tolerance {m.group(2)} to datum {m.group(1)} "
            "(manufacturing tolerance; datum feature must exist).",
            value_mm=float(m.group(2)), nominal=float(m.group(2)),
            unit="mm", datum=m.group(1))
    # Depth descriptor: DEPTH 2 MIN. / DEPTH 4.5 / 12 DEEP MIN.
    m = re.fullmatch(
        r"(?:depth|deep)\s+(" + _NUMS + r")\s*(min|max)?\.?"
        r"|(" + _NUMS + r")\s*(min|max)?\.?\s*(?:deep|depth)\.?",
        t, re.IGNORECASE)
    if m:
        val = float(m.group(1) or m.group(3))
        return _bound(
            "depth_callout",
            f"Depth callout: {val:g} "
            f"{primary_unit or '(unit unresolved)'}"
            f"{' ' + (m.group(2) or m.group(4)).upper() if (m.group(2) or m.group(4)) else ''} "
            "(feature depth must be modeled or clarified).",
            value_mm=_value_mm(val, primary_unit), nominal=val,
            unit=primary_unit, depth_mm=_value_mm(val, primary_unit))
    # Wrench-flat size: SW 13 (across-flats dimension).
    m = re.fullmatch(r"SW\s*(" + _NUMS + r")", t, re.IGNORECASE)
    if m:
        val = float(m.group(1))
        return _bound(
            "wrench_flat_dimension",
            f"Wrench-flat (across-flats) size SW {val:g} "
            f"{primary_unit or '(unit unresolved)'} (flats must be "
            "modeled or clarified).",
            value_mm=_value_mm(val, primary_unit), nominal=val,
            unit=primary_unit)
    # Angle with OCR degree mark: 90o / (70°) reference angle.
    m = re.fullmatch(r"\(?\s*(" + _NUMS + r")\s*(?:°|[oO])\s*\)?", t)
    if m and 0 < float(m.group(1)) <= 360.0:
        return _bound(
            "angle_callout",
            f"Angle callout: {float(m.group(1)):g}° (angled feature "
            "must be modeled or clarified).",
            value_mm=None, nominal=float(m.group(1)), unit="deg",
            angle_deg=float(m.group(1)))
    # Gear parameters: m=0,2 module / z=9 teeth / x=+0,35 shift.
    m = re.fullmatch(
        r"(m|mn|mt|z|x|alpha|beta)\s*=\s*([+-]?\d+(?:[.,]\d+)?)",
        t, re.IGNORECASE)
    if m:
        val = float(m.group(2).replace(",", "."))
        return _bound(
            "gear_parameter",
            f"Gear parameter {m.group(1)}={val:g} (gear geometry "
            "must be modeled or clarified; not a linear span).",
            value_mm=None, nominal=val, unit=None,
            descriptor=m.group(1).lower())
    # Bolt-circle callout: @ 48mm B.C. / 0.16" @ 42mm B.C.
    m = re.fullmatch(
        r"(?:(" + _NUMS + r")\s*(\"|mm|in\.?)\s*)?@\s*(" + _NUMS
        + r")\s*(mm|in\.?|\")\s*B\.?C\.?", t, re.IGNORECASE)
    if m:
        bc = float(m.group(3))
        unit = normalize_unit(m.group(4))
        return _bound(
            "bolt_circle_dimension",
            f"Bolt-circle dimension: Ø{bc:g} {unit or ''} B.C. "
            "(hole pattern must be modeled or clarified).",
            value_mm=_value_mm(bc, unit), nominal=bc, unit=unit,
            diameter_mm=_value_mm(bc, unit))
    # Quantity thread with length: (3) M3 x 5mm / 4x M6x12.
    m = re.fullmatch(
        r"\(?\s*(\d{1,2})\s*[xX×]?\s*\)?\s*M(" + _NUMS
        + r")\s*[xX×]\s*(" + _NUMS + r")\s*(mm)?", t, re.IGNORECASE)
    if m and 1 <= int(m.group(1)) <= 64:
        return _bound(
            "thread_callout",
            f"Thread callout: {m.group(1)}x M{m.group(2)} x "
            f"{m.group(3)} (positions/depth reconcile downstream).",
            value_mm=float(m.group(2)), nominal=float(m.group(2)),
            unit="mm", quantity=int(m.group(1)),
            diameter_mm=float(m.group(2)))
    # Split-decimal fit: '58 6h7' = 58.6 h7 (decimal point lost /
    # superscript fit merged). Bound, never non-geometric.
    m = re.fullmatch(r"(\d+)\s+(\d)([A-Za-z])(\d{1,2})", t)
    if m and 4 <= int(m.group(4)) <= 18:
        val = float(f"{m.group(1)}.{m.group(2)}")
        return _bound(
            "fit_dimension",
            f"Fit dimension (split decimal): {val:g} "
            f"{m.group(3)}{m.group(4)} "
            f"{primary_unit or '(unit unresolved)'} (nominal must "
            "be modeled or clarified).",
            value_mm=_value_mm(val, primary_unit), nominal=val,
            unit=primary_unit)
    # Lone diameter symbol / symbol+diameter fragment: Ø / ø ø / D Ø.
    # The value lives in a neighbouring token; bound as a fragment so
    # the question stays precise instead of 'unclassified'.
    if re.fullmatch(r"[Øø⌀∅Φφ]\s*[Øø⌀∅Φφ]?", t) or \
            re.fullmatch(r"[A-Za-z]\s+[Øø⌀∅Φφ]", t):
        return _bound(
            "dimension_fragment",
            f"Diameter-symbol fragment '{t}' (value in a neighbouring "
            "token; the diameter feature must be modeled or "
            "clarified).",
            value_mm=None, nominal=None, unit=primary_unit)
    # Private-use glyph + number (symbol-font Ø/R extracted as PUA):
    # bound fragment with the numeric value, role unconfirmed.
    m = re.fullmatch(r"[\ue000-\uf8ff]\s*(" + _NUMS + r")", t)
    if m:
        val = float(m.group(1))
        return _bound(
            "dimension_fragment",
            f"Symbol-glyph dimension fragment: {val:g} "
            f"{primary_unit or '(unit unresolved)'} (glyph role "
            "unconfirmed; feature must be modeled or clarified).",
            value_mm=_value_mm(val, primary_unit), nominal=val,
            unit=primary_unit)
    # Prose hole diameter: '... predrilled holes of 22.5mm diameter'.
    m = re.search(r"holes?\s+of\s+(" + _NUMS + r")\s*mm\s+diameter"
                  r"|(" + _NUMS + r")\s*mm\s+diameter\s+holes?",
                  t, re.IGNORECASE)
    if m:
        val = float(m.group(1) or m.group(2))
        return _bound(
            "hole_callout",
            f"Hole callout in prose: Ø{val:g} mm holes (positions/"
            "count must be modeled or clarified).",
            value_mm=val, nominal=val, unit="mm", diameter_mm=val)
    # Model + size heading: A58 58mm / Single-Turn Models: 2.24".
    m = re.fullmatch(
        r"[A-Za-z][\w\- ]*?:\s*(" + _NUMS + r")\s*(\"|mm|in\.?)", t)
    if m:
        unit = normalize_unit(m.group(2))
        return _bound(
            "explicit_unit_dimension",
            f"Size designation in heading: {m.group(1)} {unit} "
            "(envelope role must be modeled or clarified).",
            value_mm=_value_mm(float(m.group(1)), unit),
            nominal=float(m.group(1)), unit=unit,
            descriptor="HEADING_SIZE")
    # --- Non-geometric roles (cannot be a part dimension) ---
    # Impact/ingress ratings: - IK08 for cover / IP65.
    if re.match(r"-?\s*(?:IK|IP)\d{2}\b", t, re.IGNORECASE) \
            and "rated" not in t.lower():
        return {"category": "catalog_meta",
                "reason": "Impact/ingress protection rating; "
                          "non-geometric."}
    # Standards / dates / scale rows / document filenames.
    if re.match(r"(?:DIN|ISO|EN|ASTM|JIS)\s+\d+", t, re.IGNORECASE) \
            or re.fullmatch(r"\d{4}-\d{2}-\d{2}", t) \
            or re.search(r"\b\d{2}\.\d{2}\.\d{4}\b", t) \
            or re.fullmatch(r"[\w\-]+\.(?:pdf|dxf|dwg|step|stp|iges?)",
                            t, re.IGNORECASE) \
            or re.fullmatch(r"M\s*\d+\s*:\s*\d+", t):
        return {"category": "title_block",
                "reason": "Standard/date/scale/document reference; "
                          "non-geometric."}
    # Electrical / performance spec entries: units that are not
    # length (V, A, W, Hz, rpm/min-1, torque, mass, counts, bit,
    # LSB, data rate, wire gauge) or bracketed electrical units.
    if len(_ALPHA_WORD.findall(t)) <= 4 and re.search(
            r"\b(?:VDC|VAC|AWG\d*|LSB|MBit/s|kHz|MHz|GHz|rpm|"
                 r"min\s*-1|Ncm|Nm|gcm2|kgcm2|counts?/?|bit|pin)\b", t) \
            or re.fullmatch(r"[A-Za-z ]{1,6}\[(?:V|A|W|Hz)\]", t) \
            or re.search(r"\bUL\d{3,}\b", t) \
            or re.match(r"(?:approx\.?|max\.?|min\.?)\s*" + _NUMS
                        + r"\s*(?:g|kg|mm/s|m/s)\b", t, re.IGNORECASE):
        return {"category": "spec_table_text",
                "reason": "Electrical/performance specification "
                          "entry; non-geometric for the solid."}
    # Ordering-code table rows: Code 2: CPR / 0 Face mount /
    # 720 counts/ (handled above) / '* Code 2: 1024, ...'.
    if re.match(r"\*?\s*Code\s+\d+\s*:", t, re.IGNORECASE) \
            or re.fullmatch(r"\d\s+[A-Z][a-z]+(?:\s+[a-z]+){0,3}", t):
        return {"category": "spec_table_text",
                "reason": "Ordering-code table entry; non-geometric."}
    # Phone/contact rows: USA: +1 330 / Germany: +49 621.
    if re.fullmatch(r"[A-Za-z ]+:\s*\+\d{1,3}\s+\d+", t):
        return {"category": "catalog_meta",
                "reason": "Contact/telephone row; non-geometric."}
    # Dimension-section headings: 'A58 Housing Dimensions (less
    # mount)' -- heading words, no dimension value of its own.
    if re.search(r"\bDimensions\b", t) \
            and len(_ALPHA_WORD.findall(t)) >= 2 \
            and not re.search(r"[Ø⌀∅]\s*\d", t):
        return {"category": "prose_heading",
                "reason": "Dimension-section heading; the dimensions "
                          "under it are separate callouts."}
    # Product-series heading: ECI/EQI 1100 series.
    if re.search(r"\bseries$", t, re.IGNORECASE) \
            and len(_ALPHA_WORD.findall(t)) >= 1:
        return {"category": "product_title",
                "reason": "Product-series heading; non-geometric."}
    # Interface/protocol name: letters + trailing digits, no space
    # (EnDat22). Fit/thread shapes are handled earlier; require
    # >=3 letters so symbol labels (A1, W2) stay blocking.
    if re.fullmatch(r"[A-Za-z]{3,}\d{1,3}", t):
        return {"category": "catalog_meta",
                "reason": "Interface/product designation; "
                          "non-geometric."}
    # Material designation: Edelstahl V2A / acier INOX V2A 0,68 /
    # cuivre 0,25. A trailing decimal may be sheet thickness, so
    # bind it (blocking) rather than dropping it as prose.
    if re.search(r"\b(?:edelstahl|stainless|acier|cuivre|copper|"
                 r"aluminium|aluminum|messing|brass|inox|V2A|V4A|"
                 r"material|werkstoff)\b", t, re.IGNORECASE):
        m = re.search(r"(\d+)[.,](\d+)\s*$", t)
        if m:
            val = float(f"{m.group(1)}.{m.group(2)}")
            return _bound(
                "material_spec",
                f"Material designation '{t}' with value {val:g} "
                "(possible sheet thickness; confirm before "
                "VERIFIED).",
                value_mm=val, nominal=val, unit="mm")
        return {"category": "material_note",
                "reason": "Material designation; non-geometric."}
    # Numbered footnote definition: '8 = Clamping surface' /
    # '16 = Undercut'. Bound (a feature note may hide here), with a
    # precise reason instead of generic unclassified.
    m = re.fullmatch(r"(\d{1,2})\s*=\s*(.+)", t)
    if m and len(_ALPHA_WORD.findall(m.group(2))) >= 1:
        return _bound(
            "note_definition",
            f"Numbered note {m.group(1)}: {m.group(2)[:80]} "
            "(confirm the noted feature is modeled).",
            value_mm=None, nominal=None, unit=None)
    # Direction/view label with code: P1 Direzione / A1 Ansicht.
    if re.fullmatch(
            r"[A-Z]\d?\s+(?:direzione|direction|ansicht|vue|vista|"
            r"view|richtung|sezione|section)", t, re.IGNORECASE):
        return {"category": "view_label",
                "reason": "Direction/view label; non-geometric."}
    # Table header row of symbol labels: E3 E4 E5 / L2 5 E1 E2 /
    # 'Series Name Flange Shaft Interface L2 L3'. >=3 symbol tokens
    # or >=4 header words with symbol tokens; no dimension values.
    toks = t.split()
    if len(toks) >= 3 and all(
            re.fullmatch(r"[A-Z]\d{0,2}|\d{1,2}", x) for x in toks) \
            and sum(1 for x in toks
                    if re.fullmatch(r"[A-Z]\d{0,2}", x)) >= 2:
        return {"category": "spec_table_text",
                "reason": "Table header row of symbol labels; values "
                          "bind via variant selection."}
    if len(toks) >= 4 and sum(
            1 for x in toks if re.fullmatch(r"[A-Za-z]\d", x)) >= 2 \
            and not re.search(r"\d+\.\d+", t):
        return {"category": "spec_table_text",
                "reason": "Table header row; values bind via "
                          "variant selection."}

    # Dual tolerance without inch mark: +-0.012 (+-0.3mm) validates
    # only as inch->mm (0.012 x 25.4 = 0.305).
    m = re.fullmatch(
        r"(?:±|\+/-)\s*(" + _NUMS + r")\s*\(\s*(?:±|\+/-)?\s*("
        + _NUMS + r")\s*mm\)", t)
    if m and abs(float(m.group(1)) * 25.4 - float(m.group(2))) \
            <= max(0.06, 0.03 * float(m.group(2))):
        return _bound(
            "tolerance_callout",
            f"Dual-unit tolerance deviation: ±{m.group(1)} in "
            f"(±{m.group(2)} mm, conversion validated); qualifies "
            "its nominal.",
            value_mm=float(m.group(2)),
            deviations=[float(m.group(2))], unit="mm")
    # Model + size heading: A58 58mm.
    m = re.fullmatch(r"[A-Za-z]+\d+\s+(" + _NUMS + r")\s*(mm|in\.?|\")", t)
    if m:
        unit = normalize_unit(m.group(2))
        return _bound(
            "explicit_unit_dimension",
            f"Size designation in model heading: {m.group(1)} {unit} "
            "(envelope role must be modeled or clarified).",
            value_mm=_value_mm(float(m.group(1)), unit),
            nominal=float(m.group(1)), unit=unit,
            descriptor="HEADING_SIZE")
    # Parenthetical value fragments: 36.5) / 36.83) 34.4) 6) -- the
    # closing half of dual-unit labels split by extraction.
    if re.fullmatch(r"(?:" + _NUMS + r"\)\s*)+", t):
        vals = [float(x) for x in re.findall(_NUMS, t)]
        return _bound(
            "dimension_fragment",
            f"Parenthetical dimension fragment(s) {vals} (dual-unit "
            "secondary reading; feature must be modeled or "
            "clarified).",
            value_mm=None, nominal=vals[0] if vals else None,
            unit=primary_unit)
    # Decimal-comma angle / chamfer: 20,00° 58,45 / 12,50 x 45.
    m = re.fullmatch(r"(\d+),(\d+)\s*°\s*(\d+),(\d+)", t)
    if m:
        ang = float(f"{m.group(1)}.{m.group(2)}")
        return _bound(
            "angle_callout",
            f"Angle callout: {ang:g}° with decimal-comma value "
            f"{m.group(3)},{m.group(4)} (angled feature must be "
            "modeled or clarified).",
            value_mm=None, nominal=ang, unit="deg", angle_deg=ang)
    m = re.fullmatch(r"(\d+),(\d+)\s*[xX×]\s*(\d+(?:[.,]\d+)?)", t)
    if m:
        val = float(f"{m.group(1)}.{m.group(2)}")
        return _bound(
            "chamfer_callout",
            f"Chamfer/size callout: {val:g} x {m.group(3)} "
            f"{primary_unit or '(unit unresolved)'} (feature must "
            "be modeled or clarified).",
            value_mm=_value_mm(val, primary_unit), nominal=val,
            unit=primary_unit)
    # Cable/lead length in prose: 'length 150 mm, red (+) / black'.
    m = re.search(r"\blength\s+(" + _NUMS + r")\s*mm\b", t,
                  re.IGNORECASE)
    if m and len(_ALPHA_WORD.findall(t)) >= 4:
        val = float(m.group(1))
        return _bound(
            "explicit_unit_dimension",
            f"Cable/lead length in prose: {val:g} mm (accessory "
            "length, not part envelope; confirm before VERIFIED).",
            value_mm=val, nominal=val, unit="mm",
            descriptor="CABLE_LENGTH")
    # Symbol + unit table header: S [mm] / L [in].
    if re.fullmatch(r"[A-Za-z]\s*\[(?:mm|in)\]", t):
        return {"category": "spec_table_text",
                "reason": "Symbol/unit table header; values bind via "
                          "variant selection."}
    # Current/voltage/power rating: 13A / 24V / 5W (bare, no space).
    if re.fullmatch(r"\d+(?:\.\d+)?(?:A|V|W|VA)", t):
        return {"category": "spec_table_text",
                "reason": "Electrical rating; non-geometric."}
    # Spec label + large count: encoder, 1024 / Output 4096.
    m = re.fullmatch(r"([A-Za-z]{3,}),?\s+(\d{3,6})", t)
    if m and m.group(1).lower() not in (
            "length", "width", "height", "depth", "diameter",
            "thickness") and int(m.group(2)) >= 512:
        return {"category": "spec_table_text",
                "reason": "Specification count entry; non-geometric."}
    # Ordering option: 0 End Exit Cable (digit + Title-Case words).
    if re.fullmatch(r"\d\s+(?:[A-Z][a-z]+\s*){2,4}", t):
        return {"category": "spec_table_text",
                "reason": "Ordering-code option entry; "
                          "non-geometric."}
    # Model codes: SC 1801 P / MC 3001 B / ECI/EQI 70F /
    # 1319 T ... SR / EnDat01 12.
    if re.fullmatch(r"[A-Z]{1,3}\s+\d{3,4}\s+[A-Z]", t) \
            or re.fullmatch(r"[A-Z]{2,}/[A-Z]{2,}\s+\w+", t) \
            or re.fullmatch(r"\d{4}\s+[A-Z]\s+\.\.\.\s*[A-Z]+", t) \
            or re.fullmatch(r"[A-Za-z]{3,}\d{2}\s+\d{1,3}", t):
        return {"category": "catalog_meta",
                "reason": "Model/product code; non-geometric."}
    # Component-count prose: 2 preloaded ball bearings.
    if re.match(r"\d+\s+", t) and re.search(
            r"\b(?:bearings?|screws?|bolts?|nuts?|washers?|seals?)\b",
            t, re.IGNORECASE) and len(_ALPHA_WORD.findall(t)) >= 3:
        return {"category": "catalog_meta",
                "reason": "Component-count note; assembly "
                          "information, not a part dimension."}
    # Numbered/code note definition with longer code: 1212 = ... .
    m = re.fullmatch(r"(\d{3,4})\s*=\s*(.+)", t)
    if m and len(_ALPHA_WORD.findall(m.group(2))) >= 1:
        return _bound(
            "note_definition",
            f"Code note {m.group(1)}: {m.group(2)[:80]} (confirm "
            "the noted feature is modeled).",
            value_mm=None, nominal=None, unit=None)
    return None


def _classify_phase44(txt: str,
                      primary_unit: str | None) -> Dict[str, Any] | None:
    """Phase 44 spec-table prose / multi-model datasheet role guards.

    Generic shapes only. Anything carrying a length value binds
    (blocking until modeled/clarified); only values in non-length
    units, ordering/model codes, addresses and numbered spec labels
    are non-geometric. Ambiguous shapes return None."""
    t = txt.strip()
    # --- Bound dimensional roles ---
    # Bolt-circle suffix: [20.9] BC / 1.812 BC / (46.0 MOUNTING).
    m = re.fullmatch(r"\[?\(?\s*(" + _NUMS + r")\s*[\]\)]?\s*"
                     r"(?:B\.?C\.?|MOUNTING)\)?", t, re.IGNORECASE)
    if m:
        val = float(m.group(1))
        unit = "mm" if t.startswith("[") else primary_unit
        return _bound("bolt_circle_dimension",
                      f"Bolt-circle/mounting dimension: {val:g} "
                      f"{unit or '(unit unresolved)'} (hole pattern "
                      "must be modeled or clarified).",
                      value_mm=_value_mm(val, unit), nominal=val,
                      unit=unit, diameter_mm=_value_mm(val, unit))
    # Symbol equation: H = .375 / L = 120 (gear m/z/x handled earlier).
    m = re.fullmatch(r"([A-Za-z]\d?)\s*=\s*(" + _NUMS + r")\s*"
                     r"(mm|in\.?|\")?", t)
    if m:
        val = float(m.group(2))
        unit = normalize_unit(m.group(3)) or primary_unit
        return _bound("symbol_dimension",
                      f"Symbol dimension {m.group(1)} = {val:g} "
                      f"{unit or '(unit unresolved)'} (feature role "
                      "must be modeled or clarified).",
                      value_mm=_value_mm(val, unit), nominal=val,
                      unit=unit, descriptor=m.group(1))
    # Slash dual-unit pair validated at 25.4: 86.00/3.390.
    m = re.fullmatch(r"(" + _NUMS + r")\s*/\s*(" + _NUMS + r")", t)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        for mm_v, in_v in ((a, b), (b, a)):
            if in_v > 0 and abs(mm_v - in_v * 25.4) <= max(
                    0.6, 0.01 * mm_v) and mm_v >= 10:
                return _bound("dual_unit_dimension",
                              f"Slash dual-unit dimension: {mm_v:g} mm "
                              f"/ {in_v:g} in (conversion validated; "
                              "feature role must be modeled or "
                              "clarified).", value_mm=mm_v,
                              nominal=mm_v, unit="mm")
    # Bracketed tolerance fragments: [0.315 0 ] / [0.55 -0.01 ] /
    # +0.03 ] -- deviation half of a bracketed dual dimension.
    if re.fullmatch(r"\[\s*" + _NUMS + r"\s+[+-]?" + _NUMS + r"\s*\]?"
                    r"|\[\s*" + _NUMS + r"\s+0\s*\]?"
                    r"|[+-]" + _NUMS + r"\s*\]", t):
        return _bound("tolerance_callout",
                      f"Bracketed tolerance fragment '{t}' (qualifies "
                      "an adjacent nominal; unattached deviations "
                      "stay blocking).", value_mm=None,
                      nominal=None, unit=primary_unit)
    # Nominal + stacked deviations: 30 +1 0.
    m = re.fullmatch(r"(" + _NUMS + r")\s+([+-]" + _NUMS + r")\s+"
                     r"([+-]?" + _NUMS + r")", t)
    if m:
        val = float(m.group(1))
        return _bound("tolerance_dimension",
                      f"Dimension with stacked deviations: {val:g} "
                      f"{m.group(2)} / {m.group(3)} "
                      f"{primary_unit or '(unit unresolved)'} "
                      "(nominal must be modeled or clarified).",
                      value_mm=_value_mm(val, primary_unit),
                      nominal=val, unit=primary_unit,
                      deviations=[float(m.group(2)),
                                  float(m.group(3))])
    # Range dimension: 0.05 - 0.15 mm (play/clearance range).
    m = re.fullmatch(r"(" + _NUMS + r")\s*[-\u2013]\s*(" + _NUMS
                     + r")\s*(mm|in\.?|\")", t, re.IGNORECASE)
    if m:
        unit = normalize_unit(m.group(3))
        return _bound("range_dimension",
                      f"Range dimension: {m.group(1)}-{m.group(2)} "
                      f"{unit} (clearance/play range; feature must "
                      "be modeled or clarified).",
                      value_mm=_value_mm(float(m.group(2)), unit),
                      nominal=float(m.group(2)), unit=unit)
    # Reversed thread designation: UNC 4-40 / UNF 1/4-20.
    m = re.fullmatch(r"(UNC|UNF|UNEF)\s+(\d+/\d+|\d+)\s*-\s*(\d+)",
                     t, re.IGNORECASE)
    if m:
        return _bound("thread_callout",
                      f"Thread callout: {m.group(2)}-{m.group(3)} "
                      f"{m.group(1).upper()} (positions/depth "
                      "reconcile downstream).", value_mm=None,
                      nominal=None, unit="in")
    # Truncated quantity thread note: 3 X M6 X 1.0-6H THRU UNLESS...
    if re.match(r"\d+\s*[xX\u00d7]\s*M" + _NUMS, t) and \
            re.search(r"\bTHRU\b", t, re.IGNORECASE):
        m = re.search(r"M(" + _NUMS + r")", t)
        val = float(m.group(1)) if m else None
        return _bound("thread_callout",
                      f"Thread note '{t[:60]}' (quantity/thread/depth "
                      "must reconcile downstream).",
                      value_mm=val, nominal=val, unit="mm",
                      diameter_mm=val)
    # Thread + minimum engagement/length: M5 10 MIN.
    m = re.fullmatch(r"M(" + _NUMS + r")\s+(" + _NUMS
                     + r")\s*(MIN|MAX)\.?", t, re.IGNORECASE)
    if m:
        return _bound("thread_callout",
                      f"Thread M{m.group(1)} with {m.group(3).upper()} "
                      f"{m.group(2)} engagement/length (must be "
                      "modeled or clarified).",
                      value_mm=float(m.group(1)),
                      nominal=float(m.group(1)), unit="mm",
                      diameter_mm=float(m.group(1)),
                      depth_mm=float(m.group(2)))
    # Approximate dimension: ~16 (never exact; stays blocking).
    m = re.fullmatch(r"[~\u2248]\s*(" + _NUMS + r")\s*(mm|in\.?)?", t)
    if m:
        val = float(m.group(1))
        unit = normalize_unit(m.group(2)) or primary_unit
        return _bound("approximate_dimension",
                      f"Approximate dimension ~{val:g} "
                      f"{unit or '(unit unresolved)'} (not an exact "
                      "value; clarify before VERIFIED).",
                      value_mm=_value_mm(val, unit), nominal=val,
                      unit=unit)
    # Bend-radius inequality / fragment: R>100 / R >.
    m = re.fullmatch(r"R\s*(>=?|<=?)\s*(" + _NUMS + r")?", t)
    if m:
        val = float(m.group(2)) if m.group(2) else None
        return _bound("radius_callout",
                      f"Bend/radius inequality '{t}' (radius must be "
                      "modeled or clarified).",
                      value_mm=_value_mm(val, primary_unit)
                      if val else None, nominal=val,
                      unit=primary_unit)
    # Descriptor value: .025 SQUARE PINS / 3.44 USABLE / 10.38 DOOR /
    # 0.2 (STEP) / [3.18] SHAFT LENGTH.
    m = re.fullmatch(r"\[?\(?\s*(" + _NUMS + r")\s*[\]\)]?\s+"
                     r"([A-Za-z][A-Za-z ]{2,30})\)?", t)
    if m and m.group(2).strip().upper() not in (
            "MM", "IN", "THRU", "DEEP") and (
            "." in m.group(1)
            or m.group(2).strip().isupper()):
        val = float(m.group(1))
        unit = "mm" if t.startswith("[") else primary_unit
        return _bound("descriptor_dimension",
                      f"Descriptor dimension: {val:g} "
                      f"{unit or '(unit unresolved)'} "
                      f"{m.group(2).strip()} (feature role must be "
                      "modeled or clarified).",
                      value_mm=_value_mm(val, unit), nominal=val,
                      unit=unit,
                      descriptor=m.group(2).strip().upper())
    # Quantity-places fragment: (4plcs.) / (6 PLS).
    m = re.fullmatch(r"\(\s*(\d+)\s*(?:plcs?|pls|places?)\.?\s*\)",
                     t, re.IGNORECASE)
    if m:
        return _bound("dimension_fragment",
                      f"Quantity fragment ({m.group(1)} places; the "
                      "dimensioned feature must be modeled or "
                      "clarified).", value_mm=None, nominal=None,
                      unit=primary_unit, quantity=int(m.group(1)))
    # Conditional / option length prose carrying a length value:
    # LENGTHS UP TO .805 [20.45] / [9.53] FOR SHAFT SIZES <= .315 /
    # REQUIRES ADDITIONAL .125 / For M5 > 45 mm / reduced 1 mm.
    if re.search(r"\b(?:up to|over|requires|additional|for\b.*"
                 r"(?:sizes?|>)|reduced|nominal|extended)\b", t,
                 re.IGNORECASE) and re.search(_NUMS, t) and \
            len(_ALPHA_WORD.findall(t)) <= 8:
        vals = [float(v) for v in re.findall(_NUMS, t)]
        return _bound("conditional_dimension",
                      f"Conditional/option length note '{t[:70]}' "
                      "(variant threshold, not a modeled feature "
                      "dimension; confirm applicability before "
                      "VERIFIED).", value_mm=None,
                      nominal=vals[0] if vals else None,
                      unit=primary_unit)
    # Inequality dimension: >= 0.75 mm (minimum feature size).
    m = re.fullmatch(r"([\u2265\u2264<>]=?)\s*(" + _NUMS + r")\s*"
                     r"(mm|in\.?|\")?", t)
    if m:
        val = float(m.group(2))
        unit = normalize_unit(m.group(3)) or primary_unit
        return _bound("conditional_dimension",
                      f"Inequality dimension {t} (feature must be "
                      "modeled or clarified).",
                      value_mm=_value_mm(val, unit), nominal=val,
                      unit=unit)
    # Approximate envelope: approx. 50.5 x 14 mm.
    m = re.fullmatch(r"(?:approx\.?|~)\s*(" + _NUMS + r")\s*[xX\u00d7]"
                     r"\s*(" + _NUMS + r")\s*(mm|in\.?|\")?", t,
                     re.IGNORECASE)
    if m:
        unit = normalize_unit(m.group(3)) or primary_unit
        return _bound("approximate_dimension",
                      f"Approximate envelope {t} (not exact; clarify "
                      "before VERIFIED).",
                      value_mm=_value_mm(float(m.group(1)), unit),
                      nominal=float(m.group(1)), unit=unit)
    # Parenthetical descriptor value: 0.2 (STEP).
    m = re.fullmatch(r"(" + _NUMS + r")\s*\(([A-Za-z]{2,20})\)", t)
    if m:
        val = float(m.group(1))
        return _bound("descriptor_dimension",
                      f"Descriptor dimension: {val:g} "
                      f"{primary_unit or '(unit unresolved)'} "
                      f"({m.group(2).upper()}; feature role must be "
                      "modeled or clarified).",
                      value_mm=_value_mm(val, primary_unit),
                      nominal=val, unit=primary_unit,
                      descriptor=m.group(2).upper())
    # Cable/accessory length prose: integrated sensor cable, 4 m.
    m = re.search(r"\bcable\b.*?(\d+(?:\.\d+)?)\s*(mm|m)\b", t,
                  re.IGNORECASE)
    if m:
        val = float(m.group(1)) * (1000.0 if m.group(2) == "m" else 1.0)
        return _bound("explicit_unit_dimension",
                      f"Cable length in prose: {val:g} mm (accessory "
                      "length; confirm before VERIFIED).",
                      value_mm=val, nominal=val, unit="mm",
                      descriptor="CABLE_LENGTH")
    # Material grade code: 1.4404 (non-magn.) / 1.4301.
    if re.fullmatch(r"1\.\d{4}(?:\s*\([A-Za-z\-\.]+\))?", t):
        return {"category": "material_note",
                "reason": "Material grade designation (EN 1.xxxx); "
                          "non-geometric."}
    # Product title with power rating: 35 mm, Brushes, 90 Watt.
    if re.search(r"\bWatt\b", t) and "," in t:
        return {"category": "catalog_meta",
                "reason": "Product title with power rating; "
                          "non-geometric."}
    # Numbered spec row carrying a length: bound, never dropped.
    if re.match(r"\d{1,2}\s+[A-Z]", t) and re.search(
            _NUMS + r"\s*mm\b", t):
        return _bound("conditional_dimension",
                      f"Numbered specification row '{t[:70]}' "
                      "carrying a length (confirm applicability "
                      "before VERIFIED).", value_mm=None,
                      nominal=None, unit="mm")
    # Conditional thread-length note: For M5 > 45 mm.
    if re.fullmatch(r"for\s+M" + _NUMS + r"\s*[<>]=?\s*" + _NUMS
                    + r"\s*mm", t, re.IGNORECASE):
        return _bound("conditional_dimension",
                      f"Conditional thread-length note '{t}' "
                      "(variant threshold; confirm applicability "
                      "before VERIFIED).", value_mm=None,
                      nominal=None, unit="mm")
    # --- Non-geometric spec-table prose ---
    # Performance units that are not part lengths: um, um/K, degC,
    # RPM, force N, %, seconds, Watt. A length token elsewhere in
    # the same string keeps it blocking (bound above / fallthrough).
    if re.search(r"(?:[\u00b5\u03bc]m|\bum\b|\u00b0\s*C\b|\bRPM\b|\bWatt\b|"
                 r"\d\s*(?:s|N)\b|\d\s*%)", t) and not re.search(
                     r"\d\s*(?:mm|in\b|\")", t):
        return {"category": "spec_table_text",
                "reason": "Performance/environmental specification "
                          "(non-length unit); non-geometric."}
    if re.search(r"\btemperature\b", t, re.IGNORECASE) and \
            re.search(r"\d", t):
        return {"category": "spec_table_text",
                "reason": "Temperature specification row; "
                          "non-geometric."}
    # Footnote-labelled spec row: Linearity 1) / Humidity 3).
    if re.fullmatch(r"[A-Za-z][A-Za-z /\-]{2,40}\s+\d+\)", t):
        return {"category": "spec_table_text",
                "reason": "Spec-table row label with footnote "
                          "marker; values are separate cells."}
    # Numbered spec label (no value of its own): 24 Axial play.
    if re.fullmatch(r"\d{1,2}\s+[A-Z][a-z]+\.?(?:\s+[a-z]+\.?){0,5}", t):
        return {"category": "spec_table_text",
                "reason": "Numbered specification label; its value "
                          "is a separate cell."}
    # Ordering-option thread code: AB...M: M20x1,5 / XY...N: 1/2 NPT.
    if re.fullmatch(r"[A-Z]{1,4}\.{2,3}[A-Z]:\s*.+", t):
        return {"category": "spec_table_text",
                "reason": "Ordering-code option entry; select a "
                          "variant to bind it."}
    # Model codes: ABC2-DEg4.0 / CTRL2 24/5 / RE 35 / X-LR-N.
    if re.fullmatch(r"[A-Z]{2,}\d\s*-\s*[A-Za-z]{2,}\d+(?:\.\d+)?", t) \
            or re.fullmatch(r"[A-Z]{2,}\d?(?:\s+[A-Z])?\s+\d+/\d+", t) \
            or re.fullmatch(r"[A-Z]{2,3}\s+\d{2}", t) \
            or re.fullmatch(r"[A-Z](?:-[A-Z]{1,3}){2}", t):
        return {"category": "catalog_meta",
                "reason": "Model/ordering code; non-geometric."}
    # Document number: 2079777-08-05/21 (long digit-led hyphen code).
    if re.fullmatch(r"\d{6,}[\-\u2010]\d{2}[\-\u2010]\d{2}/\d{2}", t):
        return {"category": "title_block",
                "reason": "Document/order number; non-geometric."}
    # Postal address: City, State 12345, USA.
    if re.search(r",\s*[A-Z][a-z]+\s+\d{5}(?:-\d{4})?,", t):
        return {"category": "catalog_meta",
                "reason": "Postal address; non-geometric."}
    # Issue/date row: Issue: 10/07.
    if re.fullmatch(r"(?:issue|rev(?:ision)?)\.?\s*:\s*[\d/\.\-]+", t,
                    re.IGNORECASE):
        return {"category": "title_block",
                "reason": "Issue/revision row; non-geometric."}
    # Option heading: 3-OPTION BASE / PIN 1 / [mm] unit header.
    if re.fullmatch(r"\d+\s*-\s*OPTION\b.*", t, re.IGNORECASE) \
            or re.fullmatch(r"PIN\s+\d+", t, re.IGNORECASE) \
            or re.fullmatch(r"\[(?:mm|in|\u00b5m)\]", t):
        return {"category": "spec_table_text",
                "reason": "Option/pin/unit table heading; "
                          "non-geometric."}
    # Product option title: E3 Optical Kit Encoder (Default).
    if re.fullmatch(r"[A-Z]\d\s+(?:[A-Z][a-z]+\s*){2,5}"
                    r"(?:\([A-Za-z]+\))?", t):
        return {"category": "catalog_meta",
                "reason": "Product option title; non-geometric."}
    return None


def _classify_phase46(txt: str,
                      primary_unit: str | None) -> Dict[str, Any] | None:
    """Phase 46 fresh-layout prose roles (generic shapes only).

    Symbol-definition rows, footnote-star table headers, variant /
    model-range catalog lines and date stamps are non-geometric
    ONLY when they carry no length value of their own; anything
    carrying a length/thread/count of geometric features binds
    (blocking until modeled/clarified).  Bare numbers, lone
    symbols and unvalidated slash pairs still refuse."""
    t = txt.strip()
    # --- Bound dimensional roles ---
    # Quantity thread with depth: 6 x M8, depth 14 / 4x M6 DEPTH 9.
    m = re.fullmatch(r"(\d+)\s*[xX\u00d7]\s*M(" + _NUMS + r")"
                     r"(?:\s*[xX\u00d7]\s*" + _NUMS + r")?"
                     r"\s*,?\s*(?:depth|deep|dp)\.?\s*(" + _NUMS
                     + r")\s*(mm|in\.?)?", t, re.IGNORECASE)
    if m:
        val = float(m.group(2))
        return _bound("thread_callout",
                      f"Thread note: {m.group(1)}x M{m.group(2)} "
                      f"depth {m.group(3)} (quantity/thread/depth "
                      "must reconcile downstream).",
                      value_mm=val, nominal=val, unit="mm",
                      diameter_mm=val, quantity=int(m.group(1)),
                      depth_mm=_value_mm(float(m.group(3)),
                                         normalize_unit(m.group(4))
                                         or primary_unit))
    # Thread fixing note: M10 FIXING / M8 FIXINGS.
    m = re.fullmatch(r"M(" + _NUMS + r")\s+fixings?", t,
                     re.IGNORECASE)
    if m:
        val = float(m.group(1))
        return _bound("thread_callout",
                      f"Thread fixing note M{m.group(1)} "
                      "(positions/depth reconcile downstream).",
                      value_mm=val, nominal=val, unit="mm",
                      diameter_mm=val)
    # Symbol definition carrying its value at the end:
    # K7: flange width 92.5 / K7/K12: first/last hole position 31.5.
    m = re.fullmatch(r"([A-Za-z]\d{0,2}(?:/[A-Za-z]\d{0,2})?)\s*:\s*"
                     r"([A-Za-z][A-Za-z /\-]{2,50}?)\s+(" + _NUMS
                     + r")\s*(mm|in\.?)?", t)
    if m:
        val = float(m.group(3))
        unit = normalize_unit(m.group(4)) or primary_unit
        return _bound("symbol_dimension",
                      f"Symbol definition {m.group(1)}: "
                      f"{m.group(2).strip()} = {val:g} "
                      f"{unit or '(unit unresolved)'} (feature role "
                      "must be modeled or clarified).",
                      value_mm=_value_mm(val, unit), nominal=val,
                      unit=unit, descriptor=m.group(1))
    # Nominal +/- tolerance with a limit value: 1.50 +-0.10 7.50 max.
    m = re.fullmatch(r"(" + _NUMS + r")\s*\u00b1\s*" + _NUMS
                     + r"\s+" + _NUMS + r"\s*(?:max|min)\.?", t,
                     re.IGNORECASE)
    if m:
        val = float(m.group(1))
        return _bound("tolerance_dimension",
                      f"Dimension with tolerance and limit: {t} "
                      "(nominal must be modeled or clarified).",
                      value_mm=_value_mm(val, primary_unit),
                      nominal=val, unit=primary_unit)
    # Nominal minus small deviation, comma decimal: 20 - 0,2.
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*-\s*0[,.](\d+)", t)
    if m:
        val = float(m.group(1))
        return _bound("tolerance_dimension",
                      f"Dimension with minus deviation: {t} "
                      "(nominal must be modeled or clarified).",
                      value_mm=_value_mm(val, primary_unit),
                      nominal=val, unit=primary_unit)
    # Geometric count fragment: 5 slots for / in 4 sectors.
    m = re.fullmatch(r"(?:in\s+)?(\d+)\s+"
                     r"(slots?|sectors?|holes?|places?|teeth|ribs?)"
                     r"(?:\s+for)?", t, re.IGNORECASE)
    if m:
        return _bound("dimension_fragment",
                      f"Count fragment: {m.group(1)} {m.group(2)} "
                      "(the dimensioned features must be modeled "
                      "or clarified).", value_mm=None, nominal=None,
                      unit=primary_unit, quantity=int(m.group(1)))
    # Stock thickness prose binds; gauge-only stock note does not.
    m = re.fullmatch(r"cut from\s+(" + _NUMS + r")\s*mm\s+"
                     r"(?:plate|sheet|stock|bar)", t, re.IGNORECASE)
    if m:
        val = float(m.group(1))
        return _bound("descriptor_dimension",
                      f"Stock thickness {val:g} mm (plate thickness "
                      "must be modeled or clarified).",
                      value_mm=val, nominal=val, unit="mm",
                      descriptor="STOCK_THICKNESS")
    # --- Non-geometric fresh-layout prose ---
    # Footnote-star table header: Centres*7 / Datum Mark*4 / L*6.
    if re.fullmatch(r"[A-Za-z][A-Za-z ]{0,30}\*\d{1,2}", t) \
            and not re.search(r"\d.*\*", t):
        return {"category": "spec_table_text",
                "reason": "Table header with footnote marker; "
                          "values are separate cells."}
    # Date / date-time stamp.
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}"
                    r"(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?", t) \
            or re.fullmatch(r"\d{4}-\d{2}-\d{2}"
                            r"(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?", t):
        return {"category": "revision_table",
                "reason": "Date/time stamp; non-geometric."}
    # Symbol definition without a value of its own:
    # K4: Spacing of fixing holes / C100: Dynamic load capacity (N)
    # / Assembly height H / clearance H2 / Block body length L1.
    if re.fullmatch(r"[A-Za-z]\d{0,3}\s*:\s*[A-Za-z][A-Za-z /\-]{2,50}"
                    r"(?:\s*\([A-Za-z/\u00b0%]+\))?", t) \
            or (re.fullmatch(r"[A-Za-z][A-Za-z ]{2,40}\s+[A-WY-Z]\d?"
                             r"(?:\s*/\s*[A-Za-z][A-Za-z ]{2,30}\s+"
                             r"[A-Z]\d?)?", t)
                and any(c.islower() for c in t)):
        return {"category": "spec_table_text",
                "reason": "Symbol definition row; its value is a "
                          "separate cell/symbol-table entry."}
    # Variant list: 15-A 15-B 15-C (same base, letter suffixes).
    toks = t.split()
    if len(toks) >= 2 and all(
            re.fullmatch(r"(\d+)-[A-Z]", tok) for tok in toks) \
            and len({tok.split("-")[0] for tok in toks}) == 1:
        return {"category": "catalog_meta",
                "reason": "Variant/size list; non-geometric."}
    # Model size range: QRS 24 - 68 / QRS 24 - 68 Flange.
    if re.fullmatch(r"[A-Z]{2,5}\s+\d+\s*[-\u2013]\s*\d+"
                    r"(?:\s+[A-Z][a-z]+)?", t):
        return {"category": "catalog_meta",
                "reason": "Model size-range designation; "
                          "non-geometric."}
    # Code + size: AB Size 20.
    if re.fullmatch(r"[A-Z]{1,4}\s+size\s+\d+", t, re.IGNORECASE) \
            and t.split()[0].isupper():
        return {"category": "catalog_meta",
                "reason": "Catalog size designation; non-geometric."}
    # Accessory quantity: Plugs x 4 (geometric nouns excluded above).
    m = re.fullmatch(r"([A-Za-z]{3,20})\s*[xX\u00d7]\s*\d+", t)
    if m and m.group(1).lower() not in (
            "holes", "slots", "places", "teeth", "ribs", "sectors",
            "thru", "through", "deep", "depth", "places"):
        return {"category": "catalog_meta",
                "reason": "Accessory quantity note; non-geometric."}
    # Gauge stock note: CUT FROM #15.
    if re.fullmatch(r"cut from\s+#\d+", t, re.IGNORECASE):
        return {"category": "material_note",
                "reason": "Stock gauge note; non-geometric."}
    # Slash code: QRS / 11-2 GB / 2.
    if re.fullmatch(r"[A-Z]{2,5}\s*/\s*\d+-\d+\s+[A-Z]{1,3}"
                    r"\s*/\s*\d+", t):
        return {"category": "catalog_meta",
                "reason": "Ordering/model code; non-geometric."}
    return None


def _classify_bound_single(txt: str, primary_unit: str | None,
                           tol_table_context: bool) -> Dict[str, Any] | None:
    """Bound-dimension / Phase-12 non-geometric classification for one
    callout string, or None to fall through to existing rules."""
    # Title-block approval-row labels: Q.A / MFG / CHK'D / APPV'D are
    # sign-off fields, never dimensions (Phase 22 frame/title filter).
    if re.fullmatch(r"(?:q\.?\s?a\.?|mfg|chk'?d|appv'?d|appr'?d|"
                    r"drawn|checked|approved|designed|engr\.?|"
                    r"qa|qc)", txt, re.IGNORECASE):
        return {"category": "title_block",
                "reason": "Title-block approval/sign-off row label; "
                          "non-geometric."}
    # Datum origin marker: a bare zero is an ordinate datum, never a
    # dimension value.
    if re.fullmatch(r"0(?:\.0+)?", txt):
        return {"category": "datum_marker",
                "reason": "Ordinate datum origin (0); non-geometric."}
    # Scale rows: "ORG. SCALE: 1:1" / "ORIGINAL SCALE 1:2".
    if _SCALE_ROW.match(txt):
        return {"category": "scale_note",
                "reason": "Sheet/view scale annotation row."}
    # Title-block identity rows: "Part ID: 1117617 Project: P020180-1".
    if _PART_PROJECT_ID.match(txt):
        return {"category": "catalog_meta",
                "reason": "Part/project identification row."}
    if _SHEET_OF_BARE.match(txt):
        return {"category": "title_block", "reason": "Sheet numbering."}
    if re.fullmatch(r"(?:section\s+)?([A-Z])\s*[-–]\s*\1", txt,
                    re.IGNORECASE):
        return {"category": "view_label",
                "reason": "Section view label; non-geometric."}
    # Abbreviated diameter / thread-depth callouts bind before the
    # catalog-code shapes below can swallow them: 'P.C.D.200' (no
    # space) is a pitch-circle dimension, not a dotted part code,
    # and 'M10x1.5 DEEP 15' is a thread with a depth, not prose.
    abbrev = _classify_abbrev_diameter_thread_depth(txt, primary_unit)
    if abbrev is not None:
        return abbrev
    phase29 = _classify_phase29(txt, primary_unit)
    if phase29 is not None:
        return phase29
    phase21 = _classify_phase21(txt, primary_unit)
    if phase21 is not None:
        return phase21
    phase25 = _classify_phase25(txt, primary_unit)
    if phase25 is not None:
        return phase25
    phase42 = _classify_phase42(txt, primary_unit)
    if phase42 is not None:
        return phase42
    phase44 = _classify_phase44(txt, primary_unit)
    if phase44 is not None:
        return phase44
    phase46 = _classify_phase46(txt, primary_unit)
    if phase46 is not None:
        return phase46
    if len(txt) >= 5 and _DIGIT_LED_CODE.match(txt) \
            and not _fit_shaped(txt):
        return {"category": "catalog_meta",
                "reason": "Catalog part/model code (digit-led)."}
    # Dual-unit single string: 50.8 [2.00] / 8.0mm 0.31in.
    dual = parse_dual_dimension(txt, primary_unit=primary_unit)
    if dual is not None:
        return _bound(
            "dual_unit_dimension",
            f"Dual-unit dimension: primary {dual['primary_text']} "
            f"{dual['primary_unit']} ({dual['primary_source']}), secondary "
            f"{dual['secondary_text']} {dual['secondary_unit']} validated "
            f"within rounding (error {dual['rounding_error_mm']:.3f} mm).",
            value_mm=dual["value_mm"], dual=dual)
    # Explicit-suffix dimension(s): 8.0mm / 100 mm / merged 6.0mm 13.0mm.
    m = re.fullmatch(r"([Ø⌀∅]?\s*" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")",
                     txt, re.IGNORECASE)
    if m:
        tok = parse_dimension_token(m.group(1))
        unit = normalize_unit(m.group(2))
        if tok is not None and unit:
            return _bound(
                "explicit_unit_dimension",
                f"Explicit unit suffix dimension: {txt} = "
                f"{_value_mm(tok['value'], unit):.3f} mm.",
                value_mm=_value_mm(tok["value"], unit),
                nominal=tok["value"], unit=unit)
    parts = txt.split()
    toks = [parse_dimension_token(p) for p in parts]
    if toks and all(t is not None and t["unit"] for t in toks) and len(parts) <= 4:
        vals = [{"text": t["text"], "value": t["value"], "unit": t["unit"],
                 "value_mm": _value_mm(t["value"], t["unit"])} for t in toks if t]
        return _bound(
            "explicit_unit_dimension",
            "Explicit unit suffix dimension(s): " + ", ".join(
                f"{v['text']} = {v['value_mm']:.3f} mm" for v in vals) + ".",
            value_mm=vals[0]["value_mm"] if len(vals) == 1 else None,
            values=vals)
    # Fit dimension: 8 h11 / 8H9 (nominal + ISO fit class).
    m = _FIT_DIM.match(txt)
    if m and m.group(2) in _FIT_LETTERS and 4 <= int(m.group(3)) <= 13:
        tok = parse_dimension_token(m.group(1))
        if tok is not None:
            return _bound(
                "fit_dimension",
                f"Fit dimension: nominal {tok['value']:g} "
                f"{primary_unit or '(unit unresolved)'} fit class "
                f"{m.group(2)}{m.group(3)}.",
                value_mm=_value_mm(tok["value"], primary_unit),
                nominal=tok["value"], fit=f"{m.group(2)}{m.group(3)}",
                unit=primary_unit)
    # Bare fit class: H9 / h11 (grade 4-13; D1-style symbols stay blocking).
    m = _FIT_BARE.match(txt)
    if m and m.group(1) in set("HhGgFfJjKkMmNnPpSsTtUuXx") \
            and 5 <= int(m.group(2)) <= 11:
        return _bound(
            "fit_callout",
            f"ISO fit class {txt} (tolerance class, no nominal value).",
            fit=txt)
    # Nominal ± tolerance: 8 ±0.5.
    m = _TOL_DIM.match(txt)
    if m:
        tok = parse_dimension_token(m.group(1))
        unit = normalize_unit(m.group(3)) or primary_unit
        if tok is not None:
            return _bound(
                "tolerance_dimension",
                f"Dimension with tolerance: {tok['value']:g} ± "
                f"{float(m.group(2)):g} {unit or '(unit unresolved)'}.",
                value_mm=_value_mm(tok["value"], unit),
                nominal=tok["value"], tolerance=float(m.group(2)), unit=unit)
    m = _TOL_ASYM.match(txt)
    if m:
        tok = parse_dimension_token(m.group(1))
        if tok is not None:
            return _bound(
                "tolerance_dimension",
                f"Dimension with asymmetric tolerance: {tok['value']:g} "
                f"+{float(m.group(2)):g}/-{float(m.group(3)):g} "
                f"{primary_unit or '(unit unresolved)'}.",
                value_mm=_value_mm(tok["value"], primary_unit),
                nominal=tok["value"], unit=primary_unit)
    # General tolerance-block rows (non-geometric).
    if _TOL_BLOCK_ROW.match(txt):
        return {"category": "tolerance_block",
                "reason": "General tolerance-block row (decimal-place / "
                          "range tolerance table), not a dimension value."}
    if tol_table_context and _RANGE_BOUND.match(txt):
        return {"category": "tolerance_block",
                "reason": "Range bound in general tolerance table."}
    # Hole callout: .201 THRU (6) / .506 HEX THRU.
    m = _HOLE_CALLOUT.match(txt)
    if m:
        tok = parse_dimension_token(m.group(2))
        if tok is not None:
            qty = m.group(1) or m.group(4)
            _vmm = _value_mm(tok["value"], primary_unit)
            return _bound(
                "hole_callout",
                f"Hole callout: {tok['value']:g} "
                f"{primary_unit or '(unit unresolved)'} {m.group(3).upper()}"
                + (f", quantity {qty}" if qty else "") + ".",
                value_mm=_vmm, diameter_mm=_vmm,
                nominal=tok["value"], unit=primary_unit,
                thru=m.group(3).lower() in ("thru", "through"),
                descriptor=m.group(3).upper(),
                quantity=int(qty) if qty else None)
    # Thread pitch fragment: "X 0.4 THRU" — the "M2" head of
    # "2X M2 X 0.4 THRU" was split off (e.g. inside an excluded
    # isometric-view box). A leading pitch separator + pitch-sized
    # value + THRU/TAP is thread syntax, never a hole diameter;
    # nearby M-size context (main classify pass) fills the nominal.
    m = re.fullmatch(r"[xX×]\s*(" + _NUMS + r")\s*"
                     r"(thru|through|tap|tapped)?\s*\.?$", txt, re.IGNORECASE)
    if m and 0.2 <= float(m.group(1)) <= 4.0 and m.group(2):
        return _bound(
            "thread_callout",
            f"Thread pitch fragment: x {float(m.group(1)):g} "
            f"{m.group(2).upper()} (M-size head split from callout; "
            f"pitch recorded, nominal from nearby M context if present).",
            unit="mm", pitch=float(m.group(1)), nominal=None,
            value_mm=None, diameter_mm=None, fragment=True,
            thru=m.group(2).lower() in ("thru", "through"))
    # Thread callout: 5/16-18 UNC / 8X #4-40 x 0.375" SCREW / M8x1.25.
    if _THREAD_CALLOUT.match(txt):
        _kw: Dict[str, Any] = {"unit": primary_unit}
        _mm = re.fullmatch(
            r"(?:(\d+)\s*[xX×]\s*)?M(\d+(?:\.\d+)?)\s*[xX×]\s*("
            + _NUMS + r")(?:\s*(thru|through|tap|deep))?",
            txt, re.IGNORECASE)
        if _mm:
            _size = float(_mm.group(2))
            _kw.update(unit="mm", nominal=_size, value_mm=_size,
                       diameter_mm=_size, pitch=float(_mm.group(3)),
                       quantity=int(_mm.group(1)) if _mm.group(1) else None,
                       thru=bool(_mm.group(4) and _mm.group(4).lower()
                                 in ("thru", "through")))
        else:
            _im = re.match(
                r"(?:(\d+)\s*[xX×]\s*)?(\d+/\d+|#\d+)\s*-\s*(\d+)",
                txt, re.IGNORECASE)
            if _im:
                _kw.update(
                    unit="in",
                    thread=f"{_im.group(2)}-{_im.group(3)}",
                    tpi=int(_im.group(3)),
                    quantity=int(_im.group(1)) if _im.group(1) else None)
                if "/" in _im.group(2):
                    _a, _b = _im.group(2).split("/")
                    _nom = int(_a) / int(_b)
                    _kw.update(nominal=_nom,
                               value_mm=_nom * MM_PER_INCH,
                               diameter_mm=_nom * MM_PER_INCH)
        return _bound("thread_callout",
                      f"Thread callout: {txt}.", **_kw)
    # Angle callout: 60.0° (TYP) / 60° (6).
    m = _ANGLE_CALLOUT.match(txt)
    if m:
        return _bound(
            "angle_callout",
            f"Angle dimension: {float(m.group(1)):g}°"
            + (f", quantity {m.group(2)}" if m.group(2) else "") + ".",
            value_deg=float(m.group(1)),
            quantity=int(m.group(2)) if m.group(2) else None)
    # Quantity + value: 2X .165 / 16X 4.0.
    m = _QTY_VALUE.match(txt)
    if m and int(m.group(1)) <= 64:
        tok = parse_dimension_token(m.group(2))
        unit = normalize_unit(m.group(3)) or primary_unit
        if tok is not None:
            _vmm = _value_mm(tok["value"], unit)
            return _bound(
                "quantity_dimension",
                f"Quantity dimension: {m.group(1)}X {tok['value']:g} "
                f"{unit or '(unit unresolved)'}.",
                value_mm=_vmm,
                diameter_mm=_vmm if tok.get("symbol") else None,
                nominal=tok["value"], unit=unit,
                quantity=int(m.group(1)))
    # Qty x size designation: 4X16.
    m = _QTY_X_VALUE.match(txt)
    if m:
        return _bound(
            "quantity_dimension",
            f"Quantity x size designation: {m.group(1)}X "
            f"{float(m.group(2)):g} {primary_unit or '(unit unresolved)'}.",
            value_mm=_value_mm(float(m.group(2)), primary_unit),
            nominal=float(m.group(2)), unit=primary_unit,
            quantity=int(m.group(1)))
    # Value with quantity suffix: .430 (6) / .75 (2).
    m = _QTY_SUFFIX.match(txt)
    if m:
        tok = parse_dimension_token(m.group(1))
        if tok is not None:
            return _bound(
                "quantity_dimension",
                f"Dimension with quantity: {tok['value']:g} "
                f"{primary_unit or '(unit unresolved)'} ({m.group(2)} places).",
                value_mm=_value_mm(tok["value"], primary_unit),
                nominal=tok["value"], unit=primary_unit,
                quantity=int(m.group(2)))
    # GD&T frame value + datum letters: 0.005 B C.
    if _GDT_FRAME.match(txt):
        return {"category": "gdt_frame",
                "reason": "GD&T tolerance value with datum reference(s); "
                          "recorded for engineer review."}
    # Revision-table date (+ author name): 6/18/2019 N. LAWRENCE.
    m = _DATE_NAME.match(txt)
    if m:
        g = [x for x in m.groups() if x is not None]
        month, day = int(g[0]), int(g[1])
        if 1 <= month <= 12 and 1 <= day <= 31:
            return {"category": "revision_table",
                    "reason": "Revision-table date / author entry."}
    m = _YYYYMMDD.match(txt)
    if m and 1 <= int(m.group(2)) <= 12 and 1 <= int(m.group(3)) <= 31:
        return {"category": "revision_table",
                "reason": "Date stamp (YYYYMMDD) in title/revision block."}
    if _SHEET_OF.match(txt):
        return {"category": "title_block", "reason": "Sheet numbering."}
    if _SCALE_PLUS.match(txt):
        return {"category": "scale_note", "reason": "View/sheet scale."}
    if _QTY_FRAGMENTS.match(txt):
        return {"category": "leader_qualifier",
                "reason": "Quantity label fragment(s) with no value."}
    if _QTY_NOTE.match(txt):
        return {"category": "leader_qualifier",
                "reason": "Quantity note fragment."}
    if _CLEARANCE_NOTE.match(txt):
        return {"category": "general_note",
                "reason": "Clearance/fastener note (no dimension value)."}
    # Product-title size line: words + size/thread designation (a size
    # code must be present; words + a bare trailing number stays blocking).
    if _TITLE_SIZE.match(txt) and not _PROTECTED_DIM.search(
            re.sub(r"\d+\s*[xX×]\s*\d+(?:\.\d+)?|\bM\d+\b|^\d+(?:in|mm)\b",
                   " ", txt, flags=re.I)) and (
            re.search(r"\d+\s*[xX×]\s*\d|\bM\d+\b|^\d+(?:in|mm)\b", txt, re.I)):
        return {"category": "catalog_meta",
                "reason": "Product title / size designation line."}
    # Dotted part code: 65635.W0041 (letter+digit segments joined by dot).
    if re.fullmatch(r"[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)+", txt) \
            and any(c.isalpha() for c in txt) and len(txt) >= 6:
        return {"category": "catalog_meta",
                "reason": "Catalog part/model code (dotted segments)."}
    # Phase 12 round 3: descriptor callouts (thread/hole/places/
    # centerline/cap-screw/depth/hex/stock/chamfer) + spaced URL /
    # revision MON dates. Whitelisted descriptors only.
    # Phase 14: titles / inch thread specs / quantity / thickness /
    # dates / catalog codes / reference fragments (see below).
    return (_classify_descriptor_callout(txt, primary_unit)
            or _classify_phase14(txt, primary_unit)
            or _classify_phase15(txt, primary_unit)
            or _classify_phase15_r2(txt, primary_unit))


# ---------------------------------------------------------------------------
# Phase 12 round 3 — descriptor callouts on dual-unit sheets.
#
# Leader text that carries its own binding evidence in words:
# thread/hole/hardware specs ("M6 x 1.0 MOUNTING HOLE",
# "FOR M6 CAP SCREW", "M6 [1/4-20] CAP SCREW", "#4-40 LOCKING SET
# SCREW"), dual/explicit values with a descriptor ("6.7mm [0.27in]
# CLEARANCE HOLE"), bracketed secondary values ("[0.11in] DEEP",
# "[1.3mm] HEX"), places/centerline/stock/chamfer callouts
# ("8 PLACES", "CL", "CL 0.98in", "4.763 STK", "2X 10.0 X 45").
# All bind with recorded values for reconciliation, never dropped.
# Descriptor words are whitelisted so prose containing a dimension
# ("shaft diameter is 36 mm") still blocks. Non-geometric additions:
# spaced-letter URLs ("w w w . vendor . com") and revision-table
# initials + DD/MON/YY dates.
# ---------------------------------------------------------------------------

_DESC_WORDS = {
    "mounting", "tapped", "thru", "through", "hole", "holes", "slot",
    "clearance", "counterbore", "counterbored", "countersink", "cap",
    "screw", "screws", "set", "locking", "hex", "hexagon", "hexagonal",
    "socket", "head",
    "deep", "dp", "pilot", "dowel", "pin", "washer", "and", "threaded",
    "thread", "aperture", "clear", "both", "sides", "typ", "stock",
    "stk", "chamfer", "internal", "external",
}
_UNIT_RE = r"(mm|in\.?|inch(?:es)?|\")"
_PREFIX_RE = r"(?:for\s+use\s+with|use\s+with|for|with)\s+"
_PLACES = re.compile(
    r"^\(?(\d+)\)?\s+places?\b\s*(?:\(([^)]*)\))?\s*"
    r"(?:both\s+sides|typ\.?)?\s*$", re.IGNORECASE)
_CENTERLINE = re.compile(
    r"^(?:cl|℄|center\s?line|centre\s?line)$", re.IGNORECASE)
_CENTERLINE_DIM = re.compile(
    r"^(?:cl|℄)\s+([Ø⌀∅]?\s*" + _NUMS + r")\s*" + _UNIT_RE + r"$"
    r"|^([Ø⌀∅]?\s*" + _NUMS + r")\s*" + _UNIT_RE +
    r"\s+(?:cl|℄)$", re.IGNORECASE)
_CHAMFER = re.compile(
    r"^(?:(\d+)\s*[xX×]\s*)?(" + _NUMS + r")\s*" + _UNIT_RE + r"?\s*"
    r"[xX×]\s*(" + _NUMS + r")\s*(°|deg(?:rees)?)?\s*"
    r"(chamfer|cham\.?)?$", re.IGNORECASE)
_STOCK = re.compile(
    r"^(" + _NUMS + r")\s*" + _UNIT_RE + r"?\s+(?:stk|stock)$"
    r"|^(?:stk|stock)\s+(" + _NUMS + r")\s*" + _UNIT_RE + r"?$",
    re.IGNORECASE)
# Metric thread spec with optional pitch, bracketed alternate-unit
# equivalent, FOR/WITH prefix and/or descriptor words.
_METRIC_THREAD_DESC = re.compile(
    r"^(" + _PREFIX_RE + r")?(?:(\d+)\s*[xX×]\s*)?"
    r"M(\d+(?:\.\d+)?)(?:\s*[xX×]\s*(\d+(?:\.\d+)?))?"
    r"(?:\s*[\[\(]\s*([^\]\)]{1,24})\s*[\]\)])?"
    r"(?:\s+([A-Za-z][A-Za-z -]*))?$", re.IGNORECASE)
# Inch-first hardware equivalent: "FOR USE WITH 1/4in [M6]".
_INCH_EQUIV_DESC = re.compile(
    r"^(" + _PREFIX_RE + r")?(\d+)\s*/\s*(\d+)\s*" + _UNIT_RE +
    r"\s*[\[\(]\s*(M\d+(?:\.\d+)?)\s*[\]\)]"
    r"(?:\s+([A-Za-z][A-Za-z ]*))?$", re.IGNORECASE)
# Inch thread spec with descriptor: "#4-40 LOCKING SET SCREW",
# "1/4-20 CAP SCREW" (UNC/UNF forms bind via _THREAD_CALLOUT above).
_INCH_THREAD_DESC = re.compile(
    r"^(" + _PREFIX_RE + r")?(?:(\d+)\s*[xX×]\s*)?"
    r"(#\d+\s*-\s*\d+|\d+\s*/\s*\d+\s*-\s*\d+)"
    r"(?:\s+(UNC|UNF|UNEF|NPT|NPS))?"
    r"(?:\s+([A-Za-z][A-Za-z -]*))?$", re.IGNORECASE)
# Dual value + descriptor: "6.7mm [0.27in] CLEARANCE HOLE".
_DUAL_DESC = re.compile(
    r"^((?:\d+\s*[xX×]\s*)?[Ø⌀∅]?\s*" + _NUMS +
    r"\s*(?:mm|in\.?|inch(?:es)?|\")?\s*"
    r"[\[\(]\s*[Ø⌀∅]?\s*" + _NUMS +
    r"\s*(?:mm|in\.?|inch(?:es)?|\")?\s*[\]\)])"
    r"\s+([A-Za-z][A-Za-z ]*)$", re.IGNORECASE)
# Bracketed secondary value + descriptor: "[0.11in] DEEP", "[1.3mm] HEX".
_BRACKET_DESC = re.compile(
    r"^[\[\(]\s*([Ø⌀∅]?\s*" + _NUMS + r")\s*" + _UNIT_RE + r"?\s*[\]\)]"
    r"\s+([A-Za-z][A-Za-z ]*)$", re.IGNORECASE)
# Explicit value + descriptor, either order: "THREADED 30mm",
# "FOR USE WITH 1/8in DOWEL PIN", "30mm THREADED".
_VALUE_DESC = re.compile(
    r"^(" + _PREFIX_RE + r")?([Ø⌀∅]?\s*(?:\d+\s*/\s*\d+|" + _NUMS +
    r"))\s*" + _UNIT_RE + r"\s+([A-Za-z][A-Za-z ]*)$", re.IGNORECASE)
_DESC_VALUE = re.compile(
    r"^([A-Za-z][A-Za-z ]*?)\s+([Ø⌀∅]?\s*(?:\d+\s*/\s*\d+|" + _NUMS +
    r"))\s*" + _UNIT_RE + r"$", re.IGNORECASE)
# Bare value + dimension descriptor (unit from sheet context):
# "1.3 HEX", "5 DEEP" (thru/deep also bind via _HOLE_CALLOUT).
_BARE_VALUE_DESC = re.compile(
    r"^([Ø⌀∅]?\s*" + _NUMS + r")\s+(hex|deep|dp)$", re.IGNORECASE)
_MONTHS = ("jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec")
_REVISION_MON_DATE = re.compile(
    r"^(?:[A-Za-z][A-Za-z .'-]*?\s+)?(\d{1,2})/(" + _MONTHS +
    r")/(\d{2,4})(?:\s+[A-Za-z][A-Za-z .'-]*)?$", re.IGNORECASE)
_SPACED_URL = re.compile(
    r"^(?:https?://)?(?:www\.)?[\w-]+(?:\.[\w-]+)+(?:/\S*)?$",
    re.IGNORECASE)


def _descriptor_ok(desc: str | None) -> bool:
    if not desc:
        return False
    words = re.findall(r"[A-Za-z]+", desc)
    return bool(words) and all(w.lower() in _DESC_WORDS for w in words)


def _desc_kind(desc: str, default: str = "hole_callout") -> str:
    words = {w.lower() for w in re.findall(r"[A-Za-z]+", desc or "")}
    if words & {"deep", "dp"}:
        return "depth_callout"
    if "hex" in words:
        return "hex_callout"
    if words & {"stk", "stock"}:
        return "stock_callout"
    if "chamfer" in words:
        return "chamfer_callout"
    if words & {"threaded", "thread", "tapped"}:
        return "thread_callout"
    return default


def _parse_value_text(s: str) -> float | None:
    s = re.sub(r"^[Ø⌀∅]\s*", "", s.strip())
    m = re.fullmatch(r"(\d+)\s*/\s*(\d+)", s)
    if m:
        return int(m.group(1)) / int(m.group(2)) if int(m.group(2)) else None
    tok = parse_dimension_token(s)
    return tok["value"] if tok is not None else None


def _classify_descriptor_callout(
        txt: str, primary_unit: str | None) -> Dict[str, Any] | None:
    """Bound descriptor callouts / round-3 non-geometric, or None."""
    # Spaced-letter URL footer: "w w w . vendor . com".
    compact = re.sub(r"\s+", "", txt)
    if _SPACED_URL.match(compact) and (
            compact.lower().startswith(("www.", "http"))
            or re.search(r"\.(?:com|org|net|io|co|info|biz)(?:/|$)",
                         compact, re.IGNORECASE)):
        return {"category": "catalog_meta",
                "reason": f"Vendor URL footer: {compact}."}
    # Revision-table initials + DD/MON/YY date: "AV 22/AUG/13",
    # "REDRAWN CG 08/SEP/14".
    m = _REVISION_MON_DATE.match(txt)
    if m and 1 <= int(m.group(1)) <= 31:
        return {"category": "revision_table",
                "reason": "Revision-table date / initials entry."}
    # Places: "8 PLACES", "3 PLACES (INDICATED BY 'X')".
    m = _PLACES.match(txt)
    if m:
        return _bound(
            "places_callout",
            f"Quantity places callout: {m.group(1)} places"
            + (f" ({m.group(2)})" if m.group(2) else "") + ".",
            quantity=int(m.group(1)))
    # Centerline: "CL" / "CL 0.98in".
    if _CENTERLINE.match(txt):
        return _bound("centerline_callout",
                      "Centerline symbol/label (no dimension value).")
    m = _CENTERLINE_DIM.match(txt)
    if m:
        val_s = m.group(1) or m.group(3)
        unit = normalize_unit(m.group(2) or m.group(4))
        val = _parse_value_text(val_s)
        if val is not None and unit:
            return _bound(
                "centerline_callout",
                f"Centerline dimension: {val:g} {unit} from centerline.",
                value_mm=_value_mm(val, unit), nominal=val, unit=unit)
    # Chamfer: "2X 10.0 X 45" / "10 X 45°" / "10 X 45 CHAMFER".
    # Qty prefix, degree mark or the word CHAMFER is required so a
    # plain "100 X 60" rectangle size never binds as a chamfer.
    m = _CHAMFER.match(txt)
    if m and (m.group(1) or m.group(5) or m.group(6)):
        nominal, angle = float(m.group(2)), float(m.group(4))
        if 0 < angle < 90 and nominal > 0:
            unit = normalize_unit(m.group(3)) or primary_unit
            return _bound(
                "chamfer_callout",
                f"Chamfer callout: {nominal:g} "
                f"{unit or '(unit unresolved)'} x {angle:g}°"
                + (f", quantity {m.group(1)}" if m.group(1) else "") + ".",
                value_mm=_value_mm(nominal, unit), nominal=nominal,
                unit=unit, angle_deg=angle,
                quantity=int(m.group(1)) if m.group(1) else None)
    # Stock thickness: "4.763 STK" / "STK 4.763".
    m = _STOCK.match(txt)
    if m:
        val = float(m.group(1) or m.group(3))
        unit = normalize_unit(m.group(2) or m.group(4)) or primary_unit
        return _bound(
            "stock_callout",
            f"Stock thickness callout: {val:g} "
            f"{unit or '(unit unresolved)'}.",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit)
    # Metric thread + descriptor / prefix / alternate equivalent.
    m = _METRIC_THREAD_DESC.match(txt)
    # A quantity prefix is itself thread evidence ("2×M2.5", "2×M3" set
    # screws): qty x M-size cannot be a linear dimension. Bare "M2.5"
    # with no qty/prefix/descriptor keeps its existing handling.
    if m and (m.group(1) or m.group(2) or m.group(5)
              or _descriptor_ok(m.group(6))) \
            and (not m.group(6) or _descriptor_ok(m.group(6))):
        size = float(m.group(3))
        desc = (m.group(6) or "").strip()
        return _bound(
            "thread_callout",
            f"Metric thread callout: M{size:g}"
            + (f" x {float(m.group(4)):g}" if m.group(4) else "")
            + (f" [{m.group(5).strip()}]" if m.group(5) else "")
            + (f" {desc}" if desc else "") + ".",
            value_mm=size, nominal=size, unit="mm",
            pitch=float(m.group(4)) if m.group(4) else None,
            quantity=int(m.group(2)) if m.group(2) else None,
            descriptor=desc or None,
            secondary_thread=m.group(5).strip() if m.group(5) else None)
    # Inch-first hardware equivalent: "FOR USE WITH 1/4in [M6]".
    m = _INCH_EQUIV_DESC.match(txt)
    if m and (not m.group(6) or _descriptor_ok(m.group(6))):
        val = int(m.group(2)) / int(m.group(3))
        unit = normalize_unit(m.group(4)) or "in"
        return _bound(
            "thread_callout",
            f"Hardware equivalent callout: {m.group(2)}/{m.group(3)} "
            f"{unit} [{m.group(5)}]"
            + (f" {m.group(6).strip()}" if m.group(6) else "") + ".",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            descriptor=(m.group(6) or "").strip() or None,
            secondary_thread=m.group(5))
    # Inch thread + descriptor: "#4-40 LOCKING SET SCREW".
    m = _INCH_THREAD_DESC.match(txt)
    if m and (m.group(1) or m.group(4) or _descriptor_ok(m.group(5))) \
            and (not m.group(5) or _descriptor_ok(m.group(5))):
        desc = (m.group(5) or "").strip()
        return _bound(
            "thread_callout",
            f"Inch thread callout: {m.group(3)}"
            + (f" {m.group(4)}" if m.group(4) else "")
            + (f" {desc}" if desc else "") + ".",
            unit="in", thread=m.group(3).replace(" ", ""),
            quantity=int(m.group(2)) if m.group(2) else None,
            descriptor=desc or None)
    # Dual value + descriptor: "6.7mm [0.27in] CLEARANCE HOLE".
    m = _DUAL_DESC.match(txt)
    if m and _descriptor_ok(m.group(2)):
        dual = parse_dual_dimension(m.group(1), primary_unit=primary_unit)
        if dual is not None:
            desc = m.group(2).strip()
            kind = _desc_kind(desc, default="dual_unit_dimension")
            return _bound(
                kind,
                f"Dual-unit {desc.lower()} callout: primary "
                f"{dual['primary_text']} {dual['primary_unit']}, "
                f"secondary {dual['secondary_text']} "
                f"{dual['secondary_unit']} validated within rounding "
                f"(error {dual['rounding_error_mm']:.3f} mm).",
                value_mm=dual["value_mm"], dual=dual, descriptor=desc,
                nominal=dual["primary_value"], unit=dual["primary_unit"],
                secondary_value=dual["secondary_value"],
                secondary_unit=dual["secondary_unit"],
                diameter_mm=(dual["value_mm"] if (
                    dual.get("symbol") in ("Ø", "⌀", "∅")
                    or {"hole", "holes", "aperture", "bore"}
                    & {w.lower() for w in re.findall(r"[A-Za-z]+", desc)})
                    else None),
                depth_mm=(dual["value_mm"]
                          if kind == "depth_callout" else None),
                thru="thru" in desc.lower()
                or "through" in desc.lower())
    # Bracketed secondary value + descriptor: "[0.11in] DEEP".
    # The bracket marks the secondary unit; the primary partner was
    # consumed by the dimension parser. Value recorded, not dropped.
    m = _BRACKET_DESC.match(txt)
    if m and _descriptor_ok(m.group(3)):
        val = _parse_value_text(m.group(1))
        unit = normalize_unit(m.group(2))
        if unit is None and primary_unit in ("mm", "in"):
            unit = "in" if primary_unit == "mm" else "mm"
        if val is not None:
            desc = m.group(3).strip()
            return _bound(
                _desc_kind(desc),
                f"Bracketed secondary {desc.lower()} callout: {val:g} "
                f"{unit or '(unit unresolved)'} (primary partner not "
                f"in remaining callouts).",
                value_mm=_value_mm(val, unit), nominal=val, unit=unit,
                descriptor=desc, bracketed=True,
                depth_mm=(_value_mm(val, unit)
                          if _desc_kind(desc) == "depth_callout" else None),
                diameter_mm=(_value_mm(val, unit)
                             if "Ø" in m.group(1) or "⌀" in m.group(1)
                             else None))
    # Explicit value + descriptor: "FOR USE WITH 1/8in DOWEL PIN".
    m = _VALUE_DESC.match(txt)
    if m and _descriptor_ok(m.group(4)):
        val = _parse_value_text(m.group(2))
        unit = normalize_unit(m.group(3))
        if val is not None and unit:
            desc = m.group(4).strip()
            return _bound(
                _desc_kind(desc),
                f"{desc.title()} callout: {val:g} {unit}.",
                value_mm=_value_mm(val, unit), nominal=val, unit=unit,
                descriptor=desc)
    # Descriptor + explicit value: "THREADED 30mm".
    m = _DESC_VALUE.match(txt)
    if m and _descriptor_ok(m.group(1)):
        val = _parse_value_text(m.group(2))
        unit = normalize_unit(m.group(3))
        if val is not None and unit:
            desc = m.group(1).strip()
            return _bound(
                _desc_kind(desc),
                f"{desc.title()} callout: {val:g} {unit}.",
                value_mm=_value_mm(val, unit), nominal=val, unit=unit,
                descriptor=desc)
    # Descriptor + bare value, socket/hex only: "Hexagonal Socket 10"
    # (across-flats / socket size; unit from sheet context). The
    # descriptor whitelist + socket/hex requirement keeps prose with a
    # trailing number blocking.
    m = re.fullmatch(r"([A-Za-z][A-Za-z ]*?)\s+([Ø⌀∅]?\s*" + _NUMS + r")",
                     txt)
    if m and _descriptor_ok(m.group(1)) and (
            {"socket", "hex", "hexagon", "hexagonal"}
            & {w.lower() for w in re.findall(r"[A-Za-z]+", m.group(1))}):
        val = _parse_value_text(m.group(2))
        if val is not None:
            desc = m.group(1).strip()
            return _bound(
                "hex_callout",
                f"{desc.title()} callout: {val:g} "
                f"{primary_unit or '(unit unresolved)'} (socket/hex "
                f"size; modeled-or-clarify downstream).",
                value_mm=_value_mm(val, primary_unit), nominal=val,
                unit=primary_unit, descriptor=desc)
    # Bare value + hex/depth descriptor: "1.3 HEX".
    m = _BARE_VALUE_DESC.match(txt)
    if m:
        val = _parse_value_text(m.group(1))
        if val is not None:
            desc = m.group(2).strip()
            return _bound(
                _desc_kind(desc),
                f"{desc.title()} callout: {val:g} "
                f"{primary_unit or '(unit unresolved)'}.",
                value_mm=_value_mm(val, primary_unit), nominal=val,
                unit=primary_unit, descriptor=desc)
    return None


# ---------------------------------------------------------------------------
# Phase 14 — annotation classification completeness (generic patterns).
#
# Catalog held-out sheets blocked on annotation shapes no earlier phase
# claimed: product titles carrying a size/thread designation, inch
# thread specs (1"-32, 1.035" x 40TPI, 5/8-18 X 1.5" FLAT), quantity
# fragments (X2, THRU X4), stock thickness assignment (t = 2.0),
# revision dates (18 Aug 2015), catalog/model codes (bkt04c, A320U,
# bullet/square-glyph codes, code + parenthetical variant), mating-
# equipment applicability prose (motor frame size), parenthetical
# reference values, radius/merged fragments (1.14" (R), x 0.14",
# 0.71" 8deg 3deg), list markers and spaced-letter glyph fragments.
#
# Safety invariant unchanged: truly geometric tokens BIND with their
# value preserved (thread_callout / stock_callout / reference /
# radius / fragment) so downstream reconciliation must model or
# clarify them — never silently dropped. Bare numbers (10.40, 11.00,
# 5.5, 25.4), bare R/Ø values, dimension symbols and two-letter
# tokens (CA, BZ) stay unclassified and BLOCKING: no context in the
# string alone proves them non-geometric.
# ---------------------------------------------------------------------------

_MONTH_NAME = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
               r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
               r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DATE_DMY = re.compile(
    r"^(\d{1,2})[ -]" + _MONTH_NAME + r"[ -](\d{2,4})$", re.IGNORECASE)
_DATE_MDY = re.compile(
    r"^" + _MONTH_NAME + r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})$",
    re.IGNORECASE)

# Inch thread: 1"-32 / 1.035" x 40TPI / 5/8-18 X 1.5" FLAT.
_THREAD_INCH_TPI = re.compile(
    r"^(?:(\d+)\s*[xX×]\s*)?(" + _NUMS + r"|\d+\s*/\s*\d+)\s*\"\s*[-–]\s*"
    r"(\d{1,3})\s*(UNC|UNF|UNEF|NPT|NPS)?"
    r"(?:\s+(thru|through|tap|tapped|flat|long))?$", re.IGNORECASE)
_THREAD_TPI_X = re.compile(
    r"^(?:(\d+)\s*[xX×]\s*)?(" + _NUMS + r"|\d+\s*/\s*\d+)\s*\"?\s*[xX×]\s*"
    r"(\d{1,3})\s*TPI\b"
    r"(?:\s+(thru|through|tap|tapped|flat|long))?$", re.IGNORECASE)
_THREAD_FRAC_LEN = re.compile(
    r"^(?:(\d+)\s*[xX×]\s*)?(\d+\s*/\s*\d+|#\d+)\s*[-–]\s*(\d{1,3})"
    r"(?:\s+(UNC|UNF|UNEF|NPT|NPS))?"
    r"(?:\s*[xX×]\s*(" + _NUMS + r")\s*(\"|mm|in\.?|inch(?:es)?))?"
    r"(?:\s+(thru|through|tap|tapped|flat|long|lg))?$", re.IGNORECASE)

_QTY_ONLY = re.compile(r"^[xX×]\s*(\d{1,3})$")
_QTY_THRU = re.compile(
    r"^(?:(thru|through)\s*[xX×]\s*(\d{1,3})"
    r"|[xX×]\s*(\d{1,3})\s+(thru|through))$", re.IGNORECASE)

# Stock thickness assignment. Lowercase "t" only (T = ... is not
# claimed); thk/thickness in any case.
_THICKNESS_T = re.compile(
    r"^t\s*=\s*(" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")?$")
_THICKNESS_WORD = re.compile(
    r"^(?:thk|thickness)\s*[:=]?\s*(" + _NUMS + r")\s*"
    r"(mm|in\.?|inch(?:es)?|\")?$", re.IGNORECASE)

# Parenthetical reference values: explicit-unit single, decimal pair.
# A single bare parenthetical integer ("(25)") stays BLOCKING.
_REF_SINGLE = re.compile(
    r"^\(\s*(" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")\s*\)$",
    re.IGNORECASE)
_REF_PAIR = re.compile(
    r"^\(\s*(\d+\.\d+)\s*\)\s*\(\s*(\d+\.\d+)\s*\)$")
_RADIUS_REF = re.compile(
    r"^(?:(" + _NUMS + r")\s*(\"|mm|in\.?|inch(?:es)?)?\s*\(\s*R\s*\)"
    r"|\(\s*R\s*\)\s*(" + _NUMS + r")\s*(\"|mm|in\.?|inch(?:es)?))$",
    re.IGNORECASE)
_MERGED_ANGLE = re.compile(
    r"^(" + _NUMS + r")\s*(\"|mm|in\.?|inch(?:es)?)"
    r"((?:\s+" + _NUMS + r"\s*°)+)$", re.IGNORECASE)
_MULT_FRAGMENT = re.compile(
    r"^[×xX]\s*(" + _NUMS + r")\s*(\"|mm|in\.?|inch(?:es)?)$")

_LIST_MARKER = re.compile(r"^\d{1,3}\.$")
_SPACED_LETTERS = re.compile(r"^[a-z](?:\s+[a-z]){2,}$")
_CODE_VARIANT = re.compile(
    r"^(\S+)\s+\(([A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*)\)$")
_BULLET_PREFIX = re.compile(r"^[■●□○◆▪·•]\s*(.+)$")

# Mating-equipment applicability prose: the size named is the frame
# size of equipment the part fits, not part geometry.
_FRAME_SIZE_LABEL = re.compile(
    r"^[■●□○◆▪·•]?\s*for\b[^;]{0,60}?\bframe\s+size\s*:?\s*□?\s*"
    r"(" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")"
    r"(?:\s*\(\s*□?\s*(" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")\s*\))?"
    r"\s*\.?$", re.IGNORECASE)
_FRAME_SIZE_PROSE = re.compile(
    r"^for\b[^;]{0,80}?\bmotors?\b[^;]{0,60}?\bframe\s+size\s+"
    r"(" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")\s*\.?$", re.IGNORECASE)

_PRODUCT_NOUNS = {
    "adapter", "adaptor", "mount", "flange", "bracket", "hub", "collar",
    "ring", "plate", "housing", "coupling", "holder", "clamp", "base",
    "block", "stage", "lens", "filter", "mirror", "prism", "post",
    "pedestal", "enclosure", "cover", "guard", "rail", "tip", "tilt",
    "optic", "optics", "reflector", "arm", "support", "stand", "frame",
    "carrier", "retainer", "spacer", "bushing", "sleeve", "knob",
    "handle", "lever", "pulley", "gear", "wheel", "roller", "hinge",
    "latch", "foot", "pad", "panel", "box", "case", "tray", "shelf",
}
_TITLE_DESIGNATION = re.compile(
    r"\bM\d+(?:\.\d+)?(?:\s*[xX×]\s*\d+(?:\.\d+)?)?\b"
    r"|\b" + _NUMS + r"\s*(?:mm|in\.?|inch(?:es)?|\")\b"
    r"|\b[A-Za-z]-mount\b", re.IGNORECASE)
_TITLE_STRIP = [
    re.compile(r"\bM\d+(?:\.\d+)?(?:\s*[xX×]\s*\d+(?:\.\d+)?)?\b",
               re.IGNORECASE),
    re.compile(r"\b" + _NUMS + r"\s*(?:mm|in\.?|inch(?:es)?|\")\b",
               re.IGNORECASE),
    re.compile(r"\bdia\.?\b", re.IGNORECASE),
]


def _is_code_token(token: str) -> bool:
    """Catalog/model code token shapes beyond Phase 11 (bkt04c, A320U,
    SOL0U04, digit-led 0GNKA). Dimension symbols (D1, H7), fit tokens
    (36H7), bare values and underscore identifiers never match."""
    t = _FOOTNOTE_SUFFIX.sub("", token.strip().strip(",;:()[]"))
    if not t or "_" in t:
        return False
    if _MODEL_CODE.match(t) or _is_part_code_token(t):
        return True
    if len(t) >= 5 and _DIGIT_LED_CODE.match(t) \
            and not _fit_shaped(t):
        return True
    # letters + digits + letter(s) (+digits): bkt04c, SOL0U04.
    if re.fullmatch(r"[A-Za-z]{2,}\d+[A-Za-z]+\d*", t) and len(t) >= 5:
        return True
    # single letter + >=3 digits + letter: A320U (fit/symbol has no
    # trailing letter; a dimension symbol is 1-2 digits).
    if re.fullmatch(r"[A-Za-z]\d{3,}[A-Za-z]", t):
        return True
    # digit-led, >=2 letters, not a value+unit (100MM) or fit (36H7).
    if len(t) >= 5 and re.fullmatch(r"\d+[A-Za-z]{2,}[A-Za-z0-9]*", t) \
            and not re.fullmatch(r"\d+(?:mm|in|cm)", t, re.IGNORECASE):
        return True
    # Long alphanumeric catalog code (E202B2500B24): >=8 chars, >=2
    # letters and >=3 digits, no separators. No dimension symbol,
    # fit token or thread designation is this long.
    if len(t) >= 8 and t.isalnum() \
            and sum(c.isalpha() for c in t) >= 2 \
            and sum(c.isdigit() for c in t) >= 3 and not _fit_shaped(t):
        return True
    return False


def _product_title(txt: str) -> bool:
    """Catalog product title carrying a size/thread designation:
    '25.4mm DIA. ADAPTER FOR SQUARE TIP/TILT', 'M27 MALE TO C-MOUNT
    FEMALE - 32MM'. Requires a designation token, a product noun,
    title casing (mostly uppercase, so prose sentences carrying a
    dimension still block), and no residual digits/callout words once
    designations are stripped."""
    if not _TITLE_DESIGNATION.search(txt):
        return False
    if _PROTECTED_DIM.search(txt) and re.search(
            r"[Ø⌀∅]\s*\d|\bR\s*\d|±\s*\d", txt):
        return False
    words = re.findall(r"[A-Za-z]+", txt)
    if len(words) < 3:
        return False
    alpha = [c for c in txt if c.isalpha()]
    if not alpha or sum(c.isupper() for c in alpha) / len(alpha) < 0.6:
        return False
    lowered = [w.lower() for w in words]
    if {"is", "are", "was", "were", "has", "have", "thru", "through",
            "deep", "hole", "holes", "diameter", "bore"} & set(lowered):
        return False
    nouns = {w[:-1] if w.endswith("s") and len(w) > 3 else w
             for w in lowered}
    if not (nouns & _PRODUCT_NOUNS):
        return False
    rest = txt
    for pat in _TITLE_STRIP:
        rest = pat.sub(" ", rest)
    if any(c.isdigit() for c in rest):
        return False
    return len(re.findall(r"[A-Za-z]{2,}", rest)) >= 2


def _inch_value(s: str) -> float | None:
    s = s.replace(" ", "")
    if "/" in s:
        a, b = s.split("/", 1)
        return int(a) / int(b) if int(b) else None
    try:
        return float(s)
    except ValueError:
        return None


def _classify_phase14(txt: str, primary_unit: str | None) -> Dict[str, Any] | None:
    """Phase 14 generic annotation patterns, or None to stay blocking."""
    # Revision dates: 18 Aug 2015 / Aug 18, 2015 / 18-Aug-15.
    m = _DATE_DMY.match(txt)
    if m and 1 <= int(m.group(1)) <= 31:
        year = int(m.group(3))
        if year < 100 or 1900 <= year <= 2100:
            return {"category": "revision_table",
                    "reason": "Revision/title-block date entry."}
    m = _DATE_MDY.match(txt)
    if m and 1 <= int(m.group(2)) <= 31 and 1900 <= int(m.group(3)) <= 2100:
        return {"category": "revision_table",
                "reason": "Revision/title-block date entry."}

    # Inch thread specs bind as thread_callout (modeled-or-clarify
    # downstream; major/TPI/length preserved, never dropped).
    for pat, kind in ((_THREAD_INCH_TPI, "dash"), (_THREAD_TPI_X, "tpi")):
        m = pat.match(txt)
        if m:
            major = _inch_value(m.group(2))
            tpi = int(m.group(3))
            if major is not None and 0.05 <= major <= 12 and 4 <= tpi <= 100:
                desc = (m.group(4) if kind == "tpi" else m.group(5)) or None
                series = m.group(4) if kind == "dash" else None
                return _bound(
                    "thread_callout",
                    f"Inch thread callout: {major:g}\" - {tpi} TPI"
                    + (f" {series}" if series else "")
                    + (f" {desc.upper()}" if desc else "") + ".",
                    unit="in", nominal=major, value_mm=major * MM_PER_INCH,
                    diameter_mm=major * MM_PER_INCH, major_mm=major * MM_PER_INCH,
                    tpi=tpi, pitch_mm=MM_PER_INCH / tpi,
                    thread=f"{major:g}\"-{tpi}",
                    quantity=int(m.group(1)) if m.group(1) else None,
                    descriptor=desc.upper() if desc else None,
                    thru=bool(desc and desc.lower() in ("thru", "through")))
    m = _THREAD_FRAC_LEN.match(txt)
    if m:
        # Fraction/#-size dash TPI shape is itself thread evidence
        # (a numeric range uses a plain dash, never a fraction).
        tpi = int(m.group(3))
        major = _inch_value(m.group(2)) if "/" in m.group(2) else None
        length_mm = None
        if m.group(5):
            lunit = normalize_unit(m.group(6)) or "in"
            length_mm = _value_mm(float(m.group(5)), lunit)
        desc = (m.group(7) or "").upper() or None
        kw: Dict[str, Any] = {
            "unit": "in", "tpi": tpi, "pitch_mm": MM_PER_INCH / tpi,
            "thread": f"{m.group(2).replace(' ', '')}-{tpi}",
            "quantity": int(m.group(1)) if m.group(1) else None,
            "descriptor": desc, "length_mm": length_mm,
            "thru": bool(desc and desc in ("THRU", "THROUGH")),
        }
        if major is not None:
            kw.update(nominal=major, value_mm=major * MM_PER_INCH,
                      diameter_mm=major * MM_PER_INCH,
                      major_mm=major * MM_PER_INCH)
        return _bound(
            "thread_callout",
            f"Inch thread callout: {kw['thread']}"
            + (f" {m.group(4)}" if m.group(4) else "")
            + (f" x {length_mm:g} mm long" if length_mm else "")
            + (f" {desc}" if desc else "") + ".", **kw)

    # Quantity fragments: X2 / X4 / THRU X4. No value of their own;
    # the feature they multiply reconciles separately downstream.
    m = _QTY_ONLY.match(txt)
    if m and 1 <= int(m.group(1)) <= 999:
        return _bound(
            "places_callout",
            f"Quantity multiplier: X{m.group(1)} (feature it qualifies "
            f"reconciles separately).",
            quantity=int(m.group(1)), descriptor="quantity")
    m = _QTY_THRU.match(txt)
    if m:
        qty = m.group(2) or m.group(3)
        return _bound(
            "places_callout",
            f"Through quantity callout: THRU X{qty} (hole it qualifies "
            f"reconciles separately).",
            quantity=int(qty), descriptor="THRU", thru=True)

    # Stock thickness assignment: t = 2.0 binds as stock/thickness
    # with the value preserved. Without an explicit unit the sheet
    # primary unit applies, except an inch-primary sheet with a
    # metric-stock-sized value (>= 0.5) is ambiguous (2.0 mm sheet
    # stock vs 2 in plate) and binds with value_mm unresolved so it
    # clarifies downstream instead of guessing.
    m = _THICKNESS_T.match(txt) or _THICKNESS_WORD.match(txt)
    if m:
        val = float(m.group(1))
        unit = normalize_unit(m.group(2)) if m.group(2) else primary_unit
        ambiguous = not m.group(2) and unit == "in" and val >= 0.5
        value_mm = None if ambiguous else _value_mm(val, unit)
        return _bound(
            "stock_callout",
            f"Stock thickness callout: t = {val:g} "
            f"{unit or '(unit unresolved)'}"
            + (" (unit ambiguous on inch-primary sheet; confirm mm vs in)."
               if ambiguous else "."),
            value_mm=value_mm, thickness_mm=value_mm, nominal=val,
            unit=None if ambiguous else unit, descriptor="thickness")

    # Parenthetical reference dimension(s): geometric, bound with
    # values preserved. Multi-value pair binds value_mm=None (like
    # merged explicit rows) so downstream must reconcile/clarify the
    # set, never just the first value.
    m = _REF_SINGLE.match(txt)
    if m:
        val, unit = float(m.group(1)), normalize_unit(m.group(2))
        return _bound(
            "reference_dimension",
            f"Parenthetical reference dimension: ({val:g} {unit}).",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            reference=True)
    m = _REF_PAIR.match(txt)
    if m:
        vals = [float(m.group(1)), float(m.group(2))]
        # Parenthetical values on a dual-unit sheet are normally the
        # secondary-unit conversions; record that inference as unit
        # context only (values preserved verbatim either way).
        unit = {"mm": "in", "in": "mm"}.get(primary_unit or "")
        return _bound(
            "reference_dimension",
            "Parenthetical reference dimensions: "
            + ", ".join(f"({v:g})" for v in vals)
            + f" {unit or '(unit unresolved)'} (merged pair; reconcile "
              f"as a set).",
            value_mm=None, nominal=None, unit=unit, reference=True,
            values=[{"value": v, "unit": unit,
                     "value_mm": _value_mm(v, unit)} for v in vals])

    # Radius reference fragment: 1.14" (R). Explicit unit required, or
    # sheet primary unit; bare R5 stays blocking (existing invariant).
    m = _RADIUS_REF.match(txt)
    if m:
        val = float(m.group(1) or m.group(3))
        unit = normalize_unit(m.group(2) or m.group(4)) or primary_unit
        return _bound(
            "radius_callout",
            f"Radius reference callout: {val:g} "
            f"{unit or '(unit unresolved)'} (R).",
            value_mm=_value_mm(val, unit), radius_mm=_value_mm(val, unit),
            nominal=val, unit=unit, descriptor="R", reference=True)

    # Merged length + angle fragment: 0.71" 8deg 3deg. All values
    # preserved; value_mm=None so the set clarifies downstream rather
    # than consuming on the length alone.
    m = _MERGED_ANGLE.match(txt)
    if m:
        val, unit = float(m.group(1)), normalize_unit(m.group(2))
        angles = [float(a) for a in re.findall(_NUMS, m.group(3))]
        return _bound(
            "merged_dimension_fragment",
            f"Merged dimension fragment: {val:g} {unit} with angle(s) "
            + ", ".join(f"{a:g}°" for a in angles)
            + " (reconcile as a set).",
            value_mm=None, nominal=val, unit=unit,
            length_mm=_value_mm(val, unit), angles_deg=angles,
            values=[{"value": val, "unit": unit,
                     "value_mm": _value_mm(val, unit)}])

    # Multiplier fragment with explicit value: x 0.14" (leader split;
    # role not guessed, value bound for reconciliation).
    m = _MULT_FRAGMENT.match(txt)
    if m:
        val, unit = float(m.group(1)), normalize_unit(m.group(2))
        return _bound(
            "dimension_fragment",
            f"Dimension fragment: × {val:g} {unit} (multiplier/leader "
            f"head split from callout; value bound, role not guessed).",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            fragment=True)

    # Mating-equipment applicability prose (motor frame size).
    m = _FRAME_SIZE_LABEL.match(txt) or _FRAME_SIZE_PROSE.match(txt)
    if m:
        return {"category": "catalog_meta",
                "reason": f"Applicability note: mating-equipment frame "
                          f"size {m.group(1)} {m.group(2)} (not part "
                          f"geometry)."}

    # Product title with size/thread designation.
    if _product_title(txt):
        return {"category": "product_title",
                "reason": "Catalog product title / size designation line "
                          "(designation recorded in text, not a drawing "
                          "dimension label)."}

    # Catalog/model codes: extended shapes, bullet/square-glyph
    # markers, code + parenthetical variant.
    m = _BULLET_PREFIX.match(txt)
    if m and _is_code_token(m.group(1).strip()):
        return {"category": "catalog_meta",
                "reason": "Catalog model code with bullet marker."}
    if "□" in txt and " " not in txt:
        squashed = txt.replace("□", "")
        if len(squashed) >= 4 and _is_code_token(squashed):
            return {"category": "catalog_meta",
                    "reason": "Catalog model code with square-glyph "
                              "placeholder."}
    m = _CODE_VARIANT.match(txt)
    if m and _is_code_token(m.group(1)) and (
            any(c.isdigit() for c in m.group(2)) or "-" in m.group(2)):
        return {"category": "catalog_meta",
                "reason": "Catalog part/model code with parenthetical "
                          "variant code."}
    if _is_code_token(txt):
        return {"category": "catalog_meta",
                "reason": "Catalog part/model code."}

    # Numbered-list marker / spaced-letter glyph fragment: no digit
    # value can hide in either shape.
    if _LIST_MARKER.match(txt):
        return {"category": "general_note",
                "reason": "Numbered-list / note marker (trailing period, "
                          "no dimension value)."}
    if _SPACED_LETTERS.match(txt):
        return {"category": "glyph_symbol",
                "reason": "Spaced single-letter glyph fragment (rotated/"
                          "split text), no dimension value."}

    # --- Phase 14 round 2 -------------------------------------------
    # Numbered-gauge inch thread: "4×No.4-40UNC" / "No. 6-32 UNC".
    # The No.N gauge + TPI + series shape is thread evidence; major
    # diameter is definitional for numbered screw gauges
    # (0.060 + 0.013*N inch for N=0..12), recorded with provenance.
    m = re.fullmatch(
        r"(?:(\d+)\s*[xX×]\s*)?No\.?\s*(\d{1,2})\s*[-–]\s*(\d{1,3})"
        r"\s*(UNC|UNF|UNEF|NPT|NPS)?"
        r"(?:\s+(thru|through|tap|tapped|flat|long))?",
        txt, re.IGNORECASE)
    if m and int(m.group(2)) <= 12 and 4 <= int(m.group(3)) <= 100:
        gauge, tpi = int(m.group(2)), int(m.group(3))
        major_in = 0.060 + 0.013 * gauge
        desc = (m.group(5) or "").upper() or None
        return _bound(
            "thread_callout",
            f"Numbered-gauge thread callout: No.{gauge}-{tpi}"
            + (f" {m.group(4).upper()}" if m.group(4) else "")
            + f" (major Ø{major_in * MM_PER_INCH:.3f} mm by the "
              f"numbered-gauge definition 0.060+0.013x{gauge} in)"
            + (f", quantity {m.group(1)}" if m.group(1) else "") + ".",
            unit="in", nominal=major_in,
            value_mm=major_in * MM_PER_INCH,
            diameter_mm=major_in * MM_PER_INCH,
            major_mm=major_in * MM_PER_INCH, tpi=tpi,
            pitch_mm=MM_PER_INCH / tpi,
            thread=f"No.{gauge}-{tpi}"
                   + (m.group(4).upper() if m.group(4) else ""),
            quantity=int(m.group(1)) if m.group(1) else None,
            descriptor=desc,
            thru=bool(desc and desc in ("THRU", "THROUGH")))
    # Dual-unit unilateral tolerance pair: "+ 0.018 + 0.0007" is the
    # same +tolerance stated in mm and inches (ratio 25.4 within
    # printed rounding), lower deviation 0 by the unilateral form.
    # A lone signed value, or a pair whose ratio is not 25.4, stays
    # blocking (could be coordinates / two separate tolerances).
    m = re.fullmatch(r"([+\-])\s*(" + _NUMS + r")\s+([+\-])\s*("
                     + _NUMS + r")", txt)
    if m and m.group(1) == m.group(3):
        a, b = float(m.group(2)), float(m.group(4))
        if a > 0 and b > 0 and abs(a - MM_PER_INCH * b) <= max(
                0.002, 0.02 * a):
            sign = 1.0 if m.group(1) == "+" else -1.0
            return _bound(
                "tolerance_callout",
                f"Dual-unit unilateral tolerance: {m.group(1)}{a:g} mm "
                f"/ {m.group(1)}{b:g} in (ratio validates within "
                f"rounding; opposite deviation 0).",
                value_mm=None, nominal=None, unit="mm",
                tolerance_mm=a, upper_mm=sign * a if sign > 0 else 0.0,
                lower_mm=sign * a if sign < 0 else 0.0,
                secondary_value=b, secondary_unit="in")
    # Symbolic diameter dimension: "ϕd2" / "ØD1" (variant-table symbol
    # dimensioning a bore; value binds via variant selection or
    # clarifies downstream -- never guessed here).
    m = re.fullmatch(r"[Ø⌀∅ϕΦφ]\s*([A-Za-z]\d{1,3})", txt)
    if m:
        return _bound(
            "symbolic_dimension",
            f"Symbolic diameter dimension: Ø{m.group(1)} (value keyed "
            f"to a size/variant table; bind by variant selection).",
            value_mm=None, nominal=None, unit=primary_unit,
            symbol=m.group(1), diameter_mm=None, symbolic=True)
    # Symbolic table header: "Shaft Hole Diameter [ϕd1, ϕd2]" -- a
    # spec-table column header naming the symbol(s) its rows bind.
    m = re.fullmatch(
        r"([A-Za-z][A-Za-z ]{2,40}?)\s*\[\s*([^\]]{1,40})\]", txt)
    if m:
        symbols = re.findall(r"[Ø⌀∅ϕΦφ]?\s*([A-Za-z]\d{1,3})\b",
                             m.group(2))
        words = {w.lower() for w in re.findall(r"[A-Za-z]+", m.group(1))}
        if symbols and words & {"diameter", "hole", "shaft", "bore",
                                "length", "width", "height", "size",
                                "dimension", "depth", "thickness"}:
            return _bound(
                "symbolic_table_header",
                f"Symbolic dimension table header: '{m.group(1).strip()}' "
                f"keyed to symbol(s) {', '.join(symbols)} (row values "
                f"bind by variant selection).",
                value_mm=None, nominal=None, unit=primary_unit,
                symbols=symbols, symbolic=True,
                descriptor=m.group(1).strip())
    return None


# ---------------------------------------------------------------------------
# Phase 15 — classification completeness (generic patterns).
#
# Shapes seen unclassified on held-out catalog sheets: stock/catalog
# label rows, bare language codes, numbered-gauge fastener/clearance
# callouts without TPI ('#8 SCREW', '#10 CLEARANCE', '#8 THRU 6x'),
# fraction rivets, configuration labels ('1 STAGE'), mating-bushing
# bore notes, dashed dates, decimal-place tolerance rows ('.X'),
# signed tolerance-deviation fragments ('-0.15', '+0.10 +0.05'),
# force ratings ('7N'), parenthetical ranges ('(43-50)'), JIS P-pitch
# threads ('M24-P1.5'), quantity-for hardware ('2-For M2 ... Screws'),
# Dia-word diameter/fit dims ('12 Dia h6', '8. Dia' after fullwidth
# normalization), square-profile sizes ('□40'), extrusion profile
# titles, station/stage product titles and capacity-table headings,
# dotted article numbers and profile line designations.
#
# Safety invariant unchanged: anything carrying a real geometry value
# BINDS with the value preserved (value_mm=None when the unit/role is
# unresolved, which blocks downstream reconciliation with a precise
# question) — never blanket-dismissed. Bare numbers stay blocking.
# ---------------------------------------------------------------------------

_LANGUAGE_CODES = {
    "EN", "DE", "FR", "ES", "IT", "NL", "PT", "SV", "DA", "FI", "NO",
    "PL", "CS", "HU", "JA", "ZH", "KO", "RU", "TR", "AR", "EL", "HE",
}
_CATALOG_LABEL_ROW = re.compile(
    r"^(?:stock|part|model|order|catalog(?:ue)?|item|sku|product|"
    r"article|drawing|dwg\.?|serial|ref(?:erence)?|material)"
    r"\s*(?:no\.?|number|#|code)\s*[:#]?\s*\S.*$"
    r"|^(?:stock|part|model|order|catalog(?:ue)?|item|sku|product|"
    r"article|drawing|dwg\.?|serial|ref(?:erence)?)"
    r"\s*:\s*\S.*$",
    re.IGNORECASE)
_SECTION_SCALE = re.compile(
    r"^(?:section|detail|view)?\s*([A-Z])\s*[-–]\s*\1\s*"
    r"\(\s*\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?\s*\)$",
    re.IGNORECASE)
_DATE_DASHED = re.compile(
    r"^(\d{1,2})[-/](\d{1,2})[-/](\d{2}|\d{4})$")
_TOL_DECIMAL_ROW = re.compile(r"^(?:\.[Xx]{1,4}|[Xx]\.[Xx]{1,4})$")
# >=2 decimal places: printed tolerance-deviation precision. A 1-dp
# signed pair ('+ 0.5 + 0.5') could be coordinates and stays blocking
# (Phase 14 invariant).
_SIGNED_DEV = re.compile(
    r"^([+\-]\s*\d+\.\d{2,})(?:\s+([+\-]\s*\d+\.\d{2,}))?$")
_FORCE_SPEC = re.compile(
    r"^(" + _NUMS + r")\s*(N|kN|lbf|kgf|Nm|N·m|N-m)$")
_CONFIG_LABEL = re.compile(
    r"^\d+\s*[- ]?\s*(?:stage|station|speed|position|axis|jaw)s?$",
    re.IGNORECASE)
_GAUGE_MAJOR_IN = lambda n: 0.060 + 0.013 * n  # noqa: E731 numbered-gauge definition


def _classify_phase15(txt: str, primary_unit: str | None) -> Dict[str, Any] | None:
    """Phase 15 generic annotation patterns, or None to stay blocking."""
    # Catalog identity label row: 'Stock number: 195-1535'. A drawing
    # number row is a title-block field, not catalog metadata (the
    # _RULES title_block pattern names 'dwg no.' explicitly).
    if _CATALOG_LABEL_ROW.match(txt):
        if re.match(r"^(?:drawing|dwg\.?)\b", txt, re.IGNORECASE):
            return {"category": "title_block",
                    "reason": "Drawing number row (title-block field); "
                              "non-geometric."}
        return {"category": "catalog_meta",
                "reason": "Catalog identity label row (stock/part/order "
                          "number); non-geometric."}
    # Bare ISO language code on a datasheet ('EN' language selector).
    # Dimension symbols are 1 letter or letter+digits; section labels
    # repeat a letter ('A-A'). Only known language codes claim this.
    if txt in _LANGUAGE_CODES:
        return {"category": "catalog_meta",
                "reason": f"Language code '{txt}' (datasheet language "
                          f"selector); non-geometric."}
    # Section label with view scale: 'A-A ( 2 : 1 )'.
    if _SECTION_SCALE.match(txt):
        return {"category": "view_label",
                "reason": "Section view label with view scale; "
                          "non-geometric."}
    # Dashed/slashed date: '1-30-17' (M-D-Y or D-M-Y, validated).
    m = _DATE_DASHED.match(txt)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        year_ok = y < 100 or 1900 <= y <= 2100
        if year_ok and ((1 <= a <= 12 and 1 <= b <= 31)
                        or (1 <= b <= 12 and 1 <= a <= 31)):
            return {"category": "revision_table",
                    "reason": "Revision/title-block date entry."}
    # Decimal-place tolerance-block row: '.X' / '.XX' / 'X.XXX'.
    if _TOL_DECIMAL_ROW.match(txt):
        return {"category": "tolerance_block",
                "reason": "General tolerance-block decimal-place row; "
                          "not a dimension value."}
    # Signed tolerance-deviation fragment(s): '-0.15', '+0.10 +0.05'
    # (nominal dimension split off by extraction). Deviations are
    # preserved; value_mm=None so downstream must reconcile/clarify
    # which nominal they qualify — never silently consumed.
    m = _SIGNED_DEV.match(txt)
    if m:
        devs = [float(g.replace(" ", "")) for g in m.groups() if g]
        return _bound(
            "tolerance_callout",
            "Tolerance deviation fragment: "
            + " / ".join(f"{d:+g}" for d in devs)
            + f" {primary_unit or '(unit unresolved)'} (nominal split "
              f"from callout; qualify the nominal before VERIFIED).",
            value_mm=None, nominal=None, unit=primary_unit,
            deviations=devs, fragment=True)
    # Force/torque rating: '7N' clamping force, '10 Nm'. A rating,
    # not a length; unit letters are case-sensitive (N, kN, Nm).
    m = _FORCE_SPEC.match(txt)
    if m:
        return {"category": "spec_table_text",
                "reason": f"Force/torque rating {m.group(1)} "
                          f"{m.group(2)} (spec value, not a length)."}
    # Configuration label: '1 STAGE' / '2 STAGE' (gearbox/vise config).
    if _CONFIG_LABEL.match(txt):
        return {"category": "catalog_meta",
                "reason": "Product configuration label (stage/station "
                          "count); non-geometric."}
    # Capacity-table heading: 'RELOCK 2 & 8 STATION CAPACITIES'.
    if re.search(r"\bcapacit\w*\b", txt, re.IGNORECASE) \
            and re.search(r"\b(?:station|stage)s?\b", txt, re.IGNORECASE) \
            and not _PROTECTED_DIM.search(txt) \
            and len(re.findall(r"[A-Za-z]{2,}", txt)) >= 3:
        return {"category": "spec_table_text",
                "reason": "Capacity table heading (station/stage "
                          "capacities); table values bind via variant "
                          "selection, not a drawing dimension."}
    # Dotted article/version number: '0.0.738.16' (>=3 numeric groups
    # can never be a dimension value).
    if re.fullmatch(r"\d+(?:\.\d+){2,}", txt):
        return {"category": "catalog_meta",
                "reason": "Catalog article/version number (dotted "
                          "numeric segments); non-geometric."}
    # Profile series line designation: 'Line 8.'.
    if re.fullmatch(r"line\s+\d+\.?", txt, re.IGNORECASE):
        return {"category": "catalog_meta",
                "reason": "Profile series line designation; "
                          "non-geometric."}
    # Extrusion profile title: 'Profile 8 40x40 1N light, black'.
    # The WxH in the title is a size designation; the profile
    # geometry is dimensioned in the views. Any other protected
    # dimension token in the line keeps it blocking.
    m = re.match(r"^profile\s+\d+\s+\d+(?:\.\d+)?\s*[xX×]\s*"
                 r"\d+(?:\.\d+)?\b(.*)$", txt, re.IGNORECASE)
    if m and not re.search(r"[Ø⌀∅]\s*\d|\bR\s*\d|±\s*\d", m.group(1)):
        return {"category": "product_title",
                "reason": "Extrusion profile product title / size "
                          "designation line."}
    # Station/stage product title: 'ReLock 2-Station Vise'.
    m = re.fullmatch(
        r"[A-Za-z][A-Za-z0-9 ]*?\d+\s*[- ]\s*(?:station|stage)\s+"
        r"([A-Za-z][A-Za-z ]*)", txt, re.IGNORECASE)
    if m and not _PROTECTED_DIM.search(txt):
        nouns = {w.lower().rstrip("s") for w in re.findall(r"[A-Za-z]+", txt)}
        if nouns & (_PRODUCT_NOUNS | {"vise", "encoder", "chuck",
                                      "receptacle", "conversion"}):
            return {"category": "product_title",
                    "reason": "Product title with station/stage "
                              "configuration designation."}
    # Mixed-fraction inch product title:
    # '2-1/2" Rotary Encoder Collar'.
    m = re.fullmatch(
        r"(?:\d+\s*[- ]\s*)?\d+\s*/\s*\d+\s*\"\s+([A-Za-z][A-Za-z ]+)",
        txt)
    if m and not re.search(r"\b(?:thru|through|deep|hole|bore|diameter)\b",
                           txt, re.IGNORECASE):
        nouns = {w.lower().rstrip("s") for w in re.findall(r"[A-Za-z]+", txt)}
        if nouns & (_PRODUCT_NOUNS | {"vise", "encoder", "chuck",
                                      "receptacle"}):
            return {"category": "product_title",
                    "reason": "Product title with inch size designation."}
    # Mating-component bore note: 'Bore for 2517 bushing'. The code
    # names the mating bushing/hub; the bore geometry itself is
    # dimensioned by its leader dims and reconciles there.
    m = re.fullmatch(
        r"(?:counter)?bore\s+for\s+\S+\s+"
        r"(bushing|hub|shaft|bearing|collet|arbor|sleeve)\.?",
        txt, re.IGNORECASE)
    if m:
        return _bound(
            "descriptor_callout",
            f"Mating-component bore note: bore for {m.group(1).lower()} "
            f"(component code in text; bore dimension reconciles "
            f"separately).",
            value_mm=None, nominal=None, unit=primary_unit,
            descriptor=f"BORE FOR {m.group(1).upper()}")
    # Numbered-gauge fastener/clearance without TPI. Major diameter
    # is definitional (0.060+0.013N in); a clearance/thru hole's
    # drill diameter is NOT guessed — value_mm=None blocks with the
    # gauge named until the modeled hole is confirmed.
    m = re.fullmatch(
        r"(?:(\d+)\s*[xX×]\s*)?#(\d{1,2})\s+"
        r"(clearance(?:\s+hole)?|thru|through|screw|bolt|rivet|pin)"
        r"(?:\s+(\d+)\s*[xX×])?\.?",
        txt, re.IGNORECASE)
    if m and int(m.group(2)) <= 12:
        gauge = int(m.group(2))
        major_mm = _GAUGE_MAJOR_IN(gauge) * MM_PER_INCH
        desc = m.group(3).upper()
        qty = m.group(1) or m.group(4)
        qty = int(qty) if qty else None
        if desc.startswith("CLEARANCE") or desc in ("THRU", "THROUGH"):
            return _bound(
                "hole_callout",
                f"Numbered-gauge {desc.lower()} hole: for #{gauge} screw "
                f"(major Ø{major_mm:.3f} mm by gauge definition; hole "
                f"diameter not stated — confirm modeled hole)"
                + (f", quantity {qty}" if qty else "") + ".",
                value_mm=None, diameter_mm=None, nominal=None,
                unit="in", gauge=gauge, screw_major_mm=round(major_mm, 4),
                descriptor=desc, quantity=qty,
                thru=desc in ("THRU", "THROUGH"))
        return _bound(
            "thread_callout",
            f"Numbered-gauge fastener callout: #{gauge} {desc} "
            f"(major Ø{major_mm:.3f} mm by the numbered-gauge "
            f"definition 0.060+0.013x{gauge} in)"
            + (f", quantity {qty}" if qty else "") + ".",
            value_mm=major_mm, diameter_mm=major_mm,
            major_mm=major_mm, nominal=_GAUGE_MAJOR_IN(gauge),
            unit="in", gauge=gauge, descriptor=desc, quantity=qty,
            thread=f"#{gauge}")
    # Fraction fastener: '5/32 RIVET' (rivet/pin diameter; fraction
    # is inches only on an inch-primary sheet — otherwise unresolved).
    m = re.fullmatch(r"(\d+)\s*/\s*(\d+)\s+(rivet|pin|screw|bolt)\.?",
                     txt, re.IGNORECASE)
    if m and int(m.group(2)):
        frac = int(m.group(1)) / int(m.group(2))
        desc = m.group(3).upper()
        if desc in ("RIVET", "PIN"):
            value_mm = frac * MM_PER_INCH if primary_unit == "in" else None
            return _bound(
                "hole_callout",
                f"{desc.title()} hole callout: {m.group(1)}/{m.group(2)}"
                + (f" in = Ø{value_mm:.3f} mm" if value_mm else
                   " (unit unresolved; confirm inch fraction)")
                + ".",
                value_mm=value_mm, diameter_mm=value_mm, nominal=frac,
                unit="in" if primary_unit == "in" else None,
                descriptor=desc)
        return _bound(
            "thread_callout",
            f"Fraction fastener callout: {m.group(1)}/{m.group(2)} "
            f"{desc} (major Ø{frac * MM_PER_INCH:.3f} mm).",
            value_mm=frac * MM_PER_INCH, diameter_mm=frac * MM_PER_INCH,
            major_mm=frac * MM_PER_INCH, nominal=frac, unit="in",
            descriptor=desc, thread=f"{m.group(1)}/{m.group(2)}")
    # JIS-style P-pitch metric thread: 'M24-P1.5', 'M40-P1.5 1.969'
    # (trailing value preserved verbatim, role not guessed).
    m = re.fullmatch(
        r"(?:(\d+)\s*[xX×]\s*)?M(\d+(?:\.\d+)?)\s*[-–]?\s*P(\d+(?:\.\d+)?)"
        r"(?:\s+(" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")?)?"
        r"(?:\s+(thru|through|tap|tapped|deep))?",
        txt, re.IGNORECASE)
    if m:
        size, pitch = float(m.group(2)), float(m.group(3))
        kw: Dict[str, Any] = {}
        if m.group(4):
            kw.update(secondary_value=float(m.group(4)),
                      secondary_unit=normalize_unit(m.group(5)))
        desc = (m.group(6) or "").upper() or None
        return _bound(
            "thread_callout",
            f"Metric thread callout: M{size:g} x {pitch:g} pitch "
            f"(P-designation)"
            + (f"; trailing value {m.group(4)} preserved, role not "
               f"guessed" if m.group(4) else "")
            + (f", quantity {m.group(1)}" if m.group(1) else "") + ".",
            value_mm=size, diameter_mm=size, major_mm=size,
            nominal=size, unit="mm", pitch=pitch,
            quantity=int(m.group(1)) if m.group(1) else None,
            descriptor=desc, thread=f"M{size:g}x{pitch:g}",
            thru=bool(desc and desc in ("THRU", "THROUGH")), **kw)
    # Quantity-for mating hardware: '2-For M2 Socket-Head Cap Screws'.
    m = re.fullmatch(
        r"(\d+)\s*[-–xX×]\s*for\s+M(\d+(?:\.\d+)?)"
        r"(?:\s*[xX×]\s*(\d+(?:\.\d+)?))?\s+([A-Za-z][A-Za-z -]*)",
        txt, re.IGNORECASE)
    if m and _descriptor_ok(m.group(4)):
        size = float(m.group(2))
        desc = m.group(4).strip()
        return _bound(
            "thread_callout",
            f"Mating hardware callout: {m.group(1)}x for M{size:g} "
            f"{desc} (clearance for mating screw; no thread in part).",
            value_mm=size, diameter_mm=size, major_mm=size,
            nominal=size, unit="mm",
            pitch=float(m.group(3)) if m.group(3) else None,
            quantity=int(m.group(1)), descriptor=f"FOR {desc.upper()}",
            thread=f"M{size:g}")
    # Dia-word diameter / fit: '12 Dia h6', '8. Dia', 'Dia 12'.
    m = re.fullmatch(
        r"(" + _NUMS + r")\.?\s*dia\.?\s*([A-Za-z])(\d{1,2})",
        txt, re.IGNORECASE)
    if m and m.group(2) in _FIT_LETTERS and 4 <= int(m.group(3)) <= 18:
        val = float(m.group(1))
        return _bound(
            "fit_dimension",
            f"Fit diameter dimension: Ø{val:g} "
            f"{primary_unit or '(unit unresolved)'} fit class "
            f"{m.group(2)}{m.group(3)}.",
            value_mm=_value_mm(val, primary_unit), nominal=val,
            diameter_mm=_value_mm(val, primary_unit),
            fit=f"{m.group(2)}{m.group(3)}", unit=primary_unit)
    m = re.fullmatch(r"(" + _NUMS + r")\.?\s*dia\.?", txt, re.IGNORECASE) \
        or re.fullmatch(r"dia\.?\s*(" + _NUMS + r")\.?", txt, re.IGNORECASE)
    if m:
        val = float(m.group(1))
        return _bound(
            "diameter_dimension",
            f"Diameter dimension: Ø{val:g} "
            f"{primary_unit or '(unit unresolved)'}.",
            value_mm=_value_mm(val, primary_unit), nominal=val,
            diameter_mm=_value_mm(val, primary_unit), unit=primary_unit)
    # Square-profile size: '□40' / '□40x40' (square section size;
    # value binds for reconciliation against the modeled section).
    m = re.fullmatch(
        r"□\s*(" + _NUMS + r")(?:\s*[xX×]\s*(" + _NUMS + r"))?"
        r"\s*(mm|in\.?|inch(?:es)?|\")?",
        txt, re.IGNORECASE)
    if m:
        val = float(m.group(1))
        unit = normalize_unit(m.group(3)) or primary_unit
        return _bound(
            "square_dimension",
            f"Square section size: □{val:g}"
            + (f" x {float(m.group(2)):g}" if m.group(2) else "")
            + f" {unit or '(unit unresolved)'}.",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            secondary_value=float(m.group(2)) if m.group(2) else None)
    # Pin spec: '6 MM DIA. X 5/16 LG.' (diameter x length set;
    # value_mm=None so the set reconciles as a set, not one value).
    m = re.fullmatch(
        r"(" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")\s*dia\.?\s*"
        r"[xX×]\s*(\d+\s*/\s*\d+|" + _NUMS + r")\s*"
        r"(lg\.?|long|length|mm|in\.?|inch(?:es)?|\")?",
        txt, re.IGNORECASE)
    if m:
        dval, dunit = float(m.group(1)), normalize_unit(m.group(2))
        lraw = m.group(3).replace(" ", "")
        lval = _inch_value(lraw) if "/" in lraw else float(lraw)
        lunit = normalize_unit(m.group(4)) if m.group(4) else None
        if lunit is None and "/" in lraw and primary_unit == "in":
            lunit = "in"
        return _bound(
            "dimension_fragment",
            f"Pin/fastener spec: Ø{dval:g} {dunit} x {m.group(3)} "
            f"{lunit or '(length unit unresolved)'} long "
            f"(reconcile as a set).",
            value_mm=None, nominal=dval, unit=dunit,
            diameter_mm=_value_mm(dval, dunit),
            length_mm=_value_mm(lval, lunit) if lval is not None else None,
            length_nominal=lval, length_unit=lunit, fragment=True)
    # Tolerance-block fraction row: 'Fractions 1/64"' (general
    # tolerance table entry, not a feature dimension).
    if re.fullmatch(r"fractions?\s*[:]?\s*\d+\s*/\s*\d+\s*(?:\"|in\.?)?",
                    txt, re.IGNORECASE):
        return {"category": "tolerance_block",
                "reason": "General tolerance-block fractional row; "
                          "not a dimension value."}
    # Surface-finish microinch value: '125 Micro' (Ra microinch
    # finish spec; 'micro' alone never denotes a length here).
    if re.fullmatch(_NUMS + r"\s*micro(?:inch(?:es)?)?\.?", txt,
                    re.IGNORECASE):
        return {"category": "surface_finish",
                "reason": "Surface finish specification (microinch "
                          "value); non-geometric."}
    # Slash limit pair: '11.195/11.200' (max/min limit dimensions,
    # both decimal, within 5% — a fraction has no decimal point and
    # never matches). Bounds preserved in sheet primary unit.
    m = re.fullmatch(r"(\d+\.\d+)\s*/\s*(\d+\.\d+)", txt)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        hi, lo = max(a, b), min(a, b)
        if hi > 0 and (hi - lo) / hi <= 0.05:
            return _bound(
                "limit_dimension",
                f"Limit dimension pair: {hi:g} / {lo:g} "
                f"{primary_unit or '(unit unresolved)'} (slash max/min "
                f"limits).",
                value_mm=_value_mm(hi, primary_unit), nominal=hi,
                limit_min=_value_mm(lo, primary_unit),
                limit_max=_value_mm(hi, primary_unit),
                unit=primary_unit)
    # Applicability prose naming a mating size in parentheses:
    # 'Use to locate mini (M8 size) components.' The size is the
    # mating component's, stated in a full sentence note.
    if re.match(r"^use\s+(?:to|for)\b", txt, re.IGNORECASE) \
            and txt.endswith(".") \
            and re.search(r"\(\s*M\d+(?:\.\d+)?\s+size\s*\)", txt) \
            and not re.search(r"[Ø⌀∅]\s*\d|±\s*\d", txt):
        return {"category": "general_note",
                "reason": "Applicability note (mating component size "
                          "in parentheses); not part geometry."}
    # Parenthetical range: '(43-50)' (clamping/capacity range; both
    # bounds preserved, no midpoint guessed).
    m = re.fullmatch(
        r"\(\s*(" + _NUMS + r")\s*[-–]\s*(" + _NUMS + r")\s*\)", txt)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        if lo < hi:
            return _bound(
                "reference_dimension",
                f"Parenthetical range dimension: ({lo:g}-{hi:g}) "
                f"{primary_unit or '(unit unresolved)'} (range bounds "
                f"preserved; confirm modeled value within range).",
                value_mm=None, nominal=None, unit=primary_unit,
                reference=True, limit_min=_value_mm(lo, primary_unit),
                limit_max=_value_mm(hi, primary_unit),
                range_nominal=[lo, hi])
    return None



# Abbreviated diameter callouts with or without a space before the
# value ('P.C.D.200', 'P.C.D. 200', 'PCD200', 'B.C.D.140',
# 'O.D.230', 'I.D.63') and thread/hole callouts carrying an explicit
# depth ('M10x1.5 DEEP 15', '8-M10x1.5 ↧12', 'M6x1.0-6H DEPTH 10MM',
# '3/8-24UNF-2B ↧0.50', 'Ø10 DEEP 15').  Values bind with depth
# preserved; unit from suffix/sheet, with values > 40 unambiguous
# as mm for the diameter abbreviations.
_ABBREV_DIA = re.compile(
    r"^(P\.?C\.?D|B\.?C\.?D|O\.?D|I\.?D)\.?\s*[Ø⌀∅φϕΦ]?\s*("
    + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")?$", re.IGNORECASE)
_THREAD_DEPTH_METRIC = re.compile(
    r"^(?:(\d+)\s*(?:[xX×]|[-–])\s*)?M(\d+(?:\.\d+)?)"
    r"(?:\s*[xX×]\s*(\d+(?:\.\d+)?))?"
    r"(?:\s*[-–]\s*(?:\d[A-Za-z]|[A-Za-z]\d))?"
    r"\s*(?:(?:deep|depth|↧|↓)\s*(" + _NUMS + r")"
    r"\s*(mm|in\.?|inch(?:es)?|\")?"
    r"|(" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")?\s*deep)$",
    re.IGNORECASE)
_THREAD_DEPTH_INCH = re.compile(
    r"^(?:(\d+)\s*[xX×]\s*)?(\d+\s*/\s*\d+|#\d+|\d+(?:\.\d+)?)"
    r"\s*[-–]\s*(\d{1,3})\s*(UNC|UNF|UNEF|NPT|NPS)?"
    r"(?:\s*[-–]\s*\d[A-Za-z])?"
    r"\s*(?:(?:deep|depth|↧|↓)\s*(" + _NUMS + r")"
    r"\s*(mm|in\.?|inch(?:es)?|\")?"
    r"|(" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")?\s*deep)$",
    re.IGNORECASE)
_HOLE_DEPTH_DIA = re.compile(
    r"^(?:(\d+)\s*[xX×]\s*)?[Ø⌀∅φϕΦ]\s*(" + _NUMS + r")"
    r"\s*(?:(?:deep|depth|↧|↓)\s*(" + _NUMS + r")"
    r"\s*(mm|in\.?|inch(?:es)?|\")?"
    r"|(" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")?\s*deep)$",
    re.IGNORECASE)


def _classify_abbrev_diameter_thread_depth(
        txt: str, primary_unit: str | None) -> Dict[str, Any] | None:
    m = _ABBREV_DIA.match(txt)
    if m:
        abbrev = re.sub(r"[^A-Za-z]", "", m.group(1)).upper()
        val = float(m.group(2))
        unit = normalize_unit(m.group(3)) or primary_unit
        if unit is None and val > 40:
            unit = "mm"
        value_mm = _value_mm(val, unit)
        if abbrev in ("PCD", "BCD"):
            desc = "P.C.D." if abbrev == "PCD" else "B.C.D."
            return _bound(
                "pcd_dimension",
                f"Pitch-circle diameter: {desc} {val:g} "
                f"{unit or '(unit unresolved)'} (bolt-hole circle; "
                f"reconcile against modeled hole pattern).",
                value_mm=value_mm, nominal=val, unit=unit,
                diameter_mm=value_mm, descriptor=desc)
        desc = "O.D." if abbrev == "OD" else "I.D."
        return _bound(
            "diameter_dimension",
            f"{'Outer' if abbrev == 'OD' else 'Inner'} diameter: "
            f"{desc} {val:g} {unit or '(unit unresolved)'} "
            f"(reconcile against modeled "
            f"{'outer' if abbrev == 'OD' else 'inner'} diameter).",
            value_mm=value_mm, nominal=val, unit=unit,
            diameter_mm=value_mm, descriptor=desc)
    m = _THREAD_DEPTH_METRIC.match(txt)
    if m:
        size = float(m.group(2))
        depth_raw = m.group(4) or m.group(6)
        depth_unit = (normalize_unit(m.group(5) or m.group(7))
                      or primary_unit or "mm")
        depth_mm = _value_mm(float(depth_raw), depth_unit)
        return _bound(
            "thread_callout",
            f"Metric thread callout: "
            + (f"{m.group(1)}x " if m.group(1) else "")
            + f"M{size:g}"
            + (f" x {float(m.group(3)):g}" if m.group(3) else "")
            + f" deep {float(depth_raw):g} {depth_unit} "
              f"(thread depth preserved; location/depth reconcile "
              f"downstream).",
            value_mm=size, diameter_mm=size, major_mm=size,
            nominal=size, unit="mm",
            pitch=float(m.group(3)) if m.group(3) else None,
            quantity=int(m.group(1)) if m.group(1) else None,
            depth_mm=depth_mm, thread_depth_mm=depth_mm,
            descriptor="DEEP", thread=f"M{size:g}", thru=False)
    m = _THREAD_DEPTH_INCH.match(txt)
    if m:
        major = _inch_value(m.group(2))
        tpi = int(m.group(3))
        if major is not None and 0.05 <= major <= 12 \
                and 4 <= tpi <= 100:
            depth_raw = m.group(5) or m.group(7)
            depth_unit = (normalize_unit(m.group(6) or m.group(8))
                          or "in")
            depth_mm = _value_mm(float(depth_raw), depth_unit)
            series = (m.group(4) or "").upper() or None
            return _bound(
                "thread_callout",
                f"Inch thread callout: {major:g}\" - {tpi} TPI"
                + (f" {series}" if series else "")
                + f" deep {float(depth_raw):g} {depth_unit} "
                  f"(thread depth preserved).",
                unit="in", nominal=major,
                value_mm=major * MM_PER_INCH,
                diameter_mm=major * MM_PER_INCH,
                major_mm=major * MM_PER_INCH, tpi=tpi,
                pitch_mm=MM_PER_INCH / tpi,
                thread=f"{major:g}\"-{tpi}",
                quantity=int(m.group(1)) if m.group(1) else None,
                depth_mm=depth_mm, thread_depth_mm=depth_mm,
                descriptor="DEEP", thru=False)
    m = _HOLE_DEPTH_DIA.match(txt)
    if m:
        val = float(m.group(2))
        depth_raw = m.group(3) or m.group(5)
        depth_unit = (normalize_unit(m.group(4) or m.group(6))
                      or primary_unit or "mm")
        unit = primary_unit or depth_unit
        return _bound(
            "hole_callout",
            f"Hole callout: Ø{val:g} deep {float(depth_raw):g} "
            f"{depth_unit} (blind-hole depth preserved).",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            diameter_mm=_value_mm(val, unit),
            quantity=int(m.group(1)) if m.group(1) else None,
            depth_mm=_value_mm(float(depth_raw), depth_unit),
            descriptor="DEEP", thru=False)
    return None


# ---------------------------------------------------------------------------
# Phase 15 round 2 — classification completeness r2 (generic patterns).
#
# Catalog/accessory-table rows ('0.0.026.01 Cap 8 40x40, black',
# '1 pce., length 6000 mm', mass/section-property specs '1.79 kg/m',
# '6.64 cm2'), footer/address/status rows, RAL colour codes, mating
# thread notes ('M7x1 TO FIT HEATBREAK'), quantity-dash threads
# ('8-M10x1.5'), pitch-circle dims ('P.C.D. 200'), quantity-for
# hardware with counterbore depth ('4-For M10 Hex.Socket-Head Cap
# Screws (Counterbore Depth 11)'), phi-variant diameters ('φ230',
# 'φ63H7'), thread pitch-length ('M2x0.4-5L'), signed tolerance pairs
# with units, temperature ranges and long catalog digit codes.
# Dimensional values BIND with values preserved; only shapes that
# cannot be part geometry classify non-geometric. Bare decimals bind
# only in the sheet-context pass in classify_remaining_callouts.
# ---------------------------------------------------------------------------

_MASS_SPEC = re.compile(
    r"^(" + _NUMS + r")\s*(kg/m|kg|g|lb|lbs|oz|cm2|cm3|cm4|mm2|mm3|mm4|"
    r"in2|in3|in4|cm²|cm³|cm⁴|mm²|mm³|mm⁴)\.?$", re.IGNORECASE)
_DELIVERY = re.compile(
    r"^(\d+)\s*(pce\.?|pcs\.?|pieces?|ea\.?)"
    r"(?:\s*,\s*length\s+(" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\"))?"
    r"\s*\.?$", re.IGNORECASE)
_STATUS_DATE = re.compile(
    r"^status\s*:\s*(\d{1,2})[./](\d{1,2})[./](\d{2,4})$", re.IGNORECASE)
_PLACE_DATE = re.compile(
    r"^[A-Z][A-Za-z .'-]+,\s*(\d{1,2})\s+" + _MONTH_NAME +
    r"\s+(\d{4})$", re.IGNORECASE)
_POSTCODE_CITY = re.compile(
    r"^\d{4,5}\s+[A-Z][a-z]+(?:,\s*[A-Z][a-z]+)?$")
_STREET_ADDR = re.compile(
    r"^[A-Za-z][A-Za-z .'-]*?(?:strasse|straße|street|st\.|road|rd\.|"
    r"avenue|ave\.|boulevard|blvd\.|drive|dr\.|lane|ln\.|weg|platz)"
    r"\s+\d{1,4}(?:\s*[-–/]\s*\d{1,4})?$", re.IGNORECASE)
_PHONE = re.compile(r"^\+\d{2,3}(?:[\s/-]\d+)+$")
_RAL = re.compile(r"^RAL\s+\d{4}$", re.IGNORECASE)
_ARTICLE_PREFIX = re.compile(r"^\d+(?:\.\d+){2,}\s+(.+)$")
_ACCESSORY_CAP = re.compile(
    r"^(?:\d+(?:\.\d+){2,}\s+)?cap\s+\d+\s+"
    r"(?:\d+(?:\.\d+)?\s*[xX×]\s*\d+(?:\.\d+)?|D\d+)"
    r"(?:\s+Zn)?\s*,\s*[A-Za-z][A-Za-z ]*"
    r"(?:similar\s+to\s+RAL\s+\d{4})?$", re.IGNORECASE)
_ACCESSORY_SET = re.compile(
    r"^[A-Za-z][A-Za-z ]*?\bset\s+for\s+[A-Za-z][A-Za-z ]*?\d+\s+"
    r"\d+(?:\.\d+)?\s*[xX×]\s*\d+(?:\.\d+)?(?:\s+M\d+(?:\.\d+)?)?$",
    re.IGNORECASE)
_THREAD_MATING = re.compile(
    r"^(?:(\d+)\s*[xX×]\s*)?M(\d+(?:\.\d+)?)"
    r"(?:\s*[xX×]\s*(\d+(?:\.\d+)?))?\s+"
    r"(to\s+fit|for|fits?|mating\s+with)\s+([A-Za-z][A-Za-z -]*)$",
    re.IGNORECASE)
_QTY_DASH_THREAD = re.compile(
    r"^(\d+)\s*[-–]\s*M(\d+(?:\.\d+)?)"
    r"(?:\s*[xX×]\s*(\d+(?:\.\d+)?))?"
    r"(?:\s+(thru|through|tap|tapped|deep))?$", re.IGNORECASE)
_PCD = re.compile(
    r"^P\.?\s?C\.?\s?D\.?\s*[Ø⌀∅φϕ]?\s*(" + _NUMS + r")\s*"
    r"(mm|in\.?|inch(?:es)?|\")?$", re.IGNORECASE)
_QTY_FOR_HW = re.compile(
    r"^(\d+)\s*[-–xX×]\s*for\s+M(\d+(?:\.\d+)?)"
    r"(?:\s*[xX×]\s*(\d+(?:\.\d+)?))?\s+([A-Za-z][A-Za-z .-]*?)"
    r"(?:\s*\(\s*(counterbore|counterbored|countersink|depth)"
    r"(?:\s+depth)?\s+(" + _NUMS + r")\s*"
    r"(mm|in\.?|inch(?:es)?|\")?\s*\))?\s*\.?$", re.IGNORECASE)
_PHI_DIM = re.compile(
    r"^[Ø⌀∅φϕΦ]\s*(" + _NUMS + r")\s*([A-Za-z])(\d{1,2})$")
_PHI_BARE = re.compile(r"^[φϕΦ]\s*(" + _NUMS + r")$")
_THREAD_PITCH_LEN = re.compile(
    r"^(?:(\d+)\s*[xX×]\s*)?M(\d+(?:\.\d+)?)\s*[xX×]\s*"
    r"(\d+(?:\.\d+)?)\s*[-–]\s*(" + _NUMS + r")\s*L\.?$",
    re.IGNORECASE)
_SIGNED_TOL_UNIT = re.compile(
    r"^([+\-]\s*" + _NUMS + r")\s*(mm|in\.?|inch(?:es)?|\")?"
    r"(?:\s*/\s*([+\-]\s*" + _NUMS + r")\s*"
    r"(mm|in\.?|inch(?:es)?|\")?)?$", re.IGNORECASE)
_TEMP_RANGE = re.compile(
    r"^-?\d+(?:\.\d+)?\s*°[CF]\s+to\s+-?\d+(?:\.\d+)?\s*°[CF]"
    r"(?:\s*\(\s*-?\d+(?:\.\d+)?\s*°[CF]\s+to\s+"
    r"-?\d+(?:\.\d+)?\s*°[CF]\s*\))?$", re.IGNORECASE)
_COMPANY_INITIALS = re.compile(
    r"^([A-Za-z0-9]+(?:\s+[A-Za-z]+)+)\s*[-–]\s*[A-Z]{2,3}$")
_TITLE_CODE_SIZE = re.compile(
    r"^(\S*[A-Za-z]\S*\d\S*)\s+(" + _NUMS + r")\s*"
    r"(mm|in\.?|inch(?:es)?|\")\s+([A-Za-z][A-Za-z ]+)$", re.IGNORECASE)
_HOLES_ARE_NOTE = re.compile(
    r"^[・•·\-]?\s*[A-Za-z]+\s+holes?\s+are\s+"
    r"M\d+(?:\.\d+)?(?:\s+and\s+M\d+(?:\.\d+)?)?\s+sizes?\.?$",
    re.IGNORECASE)
_SHEET_SPACED = re.compile(r"^(\d{1,2})\s+/\s+(\d{1,2})$")


def _classify_phase15_r2(txt: str,
                         primary_unit: str | None) -> Dict[str, Any] | None:
    """Phase 15 round-2 generic patterns, or None to stay blocking."""
    # Mass / section-property spec value: '1.79 kg/m', '1.1 kg',
    # '1.704 LBS.', '6.64 cm2', '3.14 cm4'. A rating/property, never
    # a length (area/inertia/mass units cannot dimension a feature).
    m = _MASS_SPEC.match(txt)
    if m:
        return {"category": "spec_table_text",
                "reason": f"Mass/section-property specification "
                          f"{m.group(1)} {m.group(2)} (spec value, "
                          f"not a length)."}
    # Delivery quantity / stock length: '1 pce., length 6000 mm'.
    # The stock length BINDS (value_mm=None: stock length is not the
    # cut part length) so it clarifies precisely, never consumed as
    # a modeled extent. Bare quantity is catalog metadata.
    m = _DELIVERY.match(txt)
    if m:
        if m.group(3):
            unit = normalize_unit(m.group(4))
            length_mm = _value_mm(float(m.group(3)), unit)
            return _bound(
                "delivery_callout",
                f"Delivery/stock callout: {m.group(1)} {m.group(2)} "
                f"length {m.group(3)} {unit} (stock length; confirm "
                f"cut part length before VERIFIED).",
                value_mm=None, nominal=float(m.group(3)), unit=unit,
                quantity=int(m.group(1)), length_mm=length_mm,
                descriptor="STOCK LENGTH")
        return {"category": "catalog_meta",
                "reason": "Delivery quantity (pieces/each); "
                          "non-geometric."}
    # Footer/status/address rows.
    m = _STATUS_DATE.match(txt)
    if m and 1 <= int(m.group(1)) <= 31 and 1 <= int(m.group(2)) <= 12:
        return {"category": "revision_table",
                "reason": "Document status/date footer entry."}
    m = _PLACE_DATE.match(txt)
    if m and 1 <= int(m.group(1)) <= 31 \
            and 1900 <= int(m.group(3)) <= 2100:
        return {"category": "revision_table",
                "reason": "Place + date footer entry."}
    if _POSTCODE_CITY.match(txt) or _STREET_ADDR.match(txt) \
            or (_PHONE.match(txt)
                and sum(c.isdigit() for c in txt) >= 5):
        return {"category": "catalog_meta",
                "reason": "Postal address / phone footer entry."}
    # RAL colour code alone: 'RAL 9006'.
    if _RAL.match(txt):
        return {"category": "catalog_meta",
                "reason": "RAL colour code; non-geometric."}
    # Accessory cap row, with or without dotted article number:
    # '0.0.026.01 Cap 8 40x40, black', 'Cap 8 D7, grey similar to
    # RAL 7042'. The WxH/D-size is the accessory size designation.
    if _ACCESSORY_CAP.match(txt):
        return {"category": "catalog_meta",
                "reason": "Accessory (cap) catalog row with size "
                          "designation and colour; non-geometric."}
    # Accessory set title: 'Fastening Set for Angle Bracket 8
    # 160x160 M8' (mating accessory, size designation in title).
    if _ACCESSORY_SET.match(txt):
        return {"category": "catalog_meta",
                "reason": "Accessory set catalog title with size "
                          "designation; non-geometric."}
    # Dotted article number + product descriptor: the article code
    # proves a catalog row; residual digits may only be size
    # designations (WxH, M-thread, D-size, RAL), never a bare
    # dimension value.
    m = _ARTICLE_PREFIX.match(txt)
    if m:
        rest = m.group(1)
        scrubbed = re.sub(
            r"\d+\s+(?=\d+(?:\.\d+)?\s*[xX×])"
            r"|\d+(?:\.\d+)?\s*[xX×]\s*\d+(?:\.\d+)?|\bM\d+(?:\.\d+)?\b"
            r"|\bD\d+\b|\bRAL\s+\d{4}\b|\b\d+\s*(?:mm|in)\b",
            " ", rest, flags=re.IGNORECASE)
        if len(re.findall(r"[A-Za-z]{2,}", rest)) >= 2 \
                and not any(c.isdigit() for c in scrubbed) \
                and not re.search(r"[Ø⌀∅φ]\s*\d|±\s*\d", rest):
            return {"category": "catalog_meta",
                "reason": "Catalog accessory row (dotted article "
                          "number + product descriptor)."}
    # Mating thread note: 'M7x1 TO FIT HEATBREAK'. The thread binds;
    # the mating component is named in the descriptor.
    m = _THREAD_MATING.match(txt)
    if m:
        size = float(m.group(2))
        desc = f"{m.group(4).upper()} {m.group(5).strip().upper()}"
        return _bound(
            "thread_callout",
            f"Metric thread callout: M{size:g}"
            + (f" x {float(m.group(3)):g}" if m.group(3) else "")
            + f" {desc.lower()} (mating component named; thread "
              f"location/depth reconcile downstream)"
            + (f", quantity {m.group(1)}" if m.group(1) else "") + ".",
            value_mm=size, diameter_mm=size, major_mm=size,
            nominal=size, unit="mm",
            pitch=float(m.group(3)) if m.group(3) else None,
            quantity=int(m.group(1)) if m.group(1) else None,
            descriptor=desc, thread=f"M{size:g}")
    # Quantity-dash thread: '8-M10x1.5' (8 places, M10 x 1.5).
    m = _QTY_DASH_THREAD.match(txt)
    if m and 1 <= int(m.group(1)) <= 999:
        size = float(m.group(2))
        desc = (m.group(4) or "").upper() or None
        return _bound(
            "thread_callout",
            f"Metric thread callout: {m.group(1)}x M{size:g}"
            + (f" x {float(m.group(3)):g}" if m.group(3) else "")
            + (f" {desc}" if desc else "") + ".",
            value_mm=size, diameter_mm=size, major_mm=size,
            nominal=size, unit="mm",
            pitch=float(m.group(3)) if m.group(3) else None,
            quantity=int(m.group(1)), descriptor=desc,
            thread=f"M{size:g}",
            thru=bool(desc and desc in ("THRU", "THROUGH")))
    # Pitch-circle diameter: 'P.C.D. 200'. Value binds for bolt-
    # circle reconciliation; unit from suffix/sheet, with values
    # > 40 unambiguous as mm (no 40-inch pitch circle on a plate
    # drawing); smaller values keep the sheet unit or unresolved.
    m = _PCD.match(txt)
    if m:
        val = float(m.group(1))
        unit = normalize_unit(m.group(2)) or primary_unit
        if unit is None and val > 40:
            unit = "mm"
        return _bound(
            "pcd_dimension",
            f"Pitch-circle diameter: P.C.D. {val:g} "
            f"{unit or '(unit unresolved)'} (bolt-hole circle; "
            f"reconcile against modeled hole pattern).",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            diameter_mm=_value_mm(val, unit), descriptor="P.C.D.")
    # Quantity-for mating hardware with counterbore/countersink
    # depth: '4-For M10 Hex.Socket-Head Cap Screws (Counterbore
    # Depth 11)'. Thread size, quantity and depth all preserved.
    m = _QTY_FOR_HW.match(txt)
    if m:
        desc_raw = m.group(4).strip()
        desc_words = re.findall(r"[A-Za-z]+", desc_raw)
        if desc_words and all(w.lower() in _DESC_WORDS
                              for w in desc_words):
            size = float(m.group(2))
            depth = float(m.group(6)) if m.group(6) else None
            dunit = (normalize_unit(m.group(7)) or primary_unit
                     or ("mm" if depth is not None and depth > 4
                         else None))
            depth_mm = _value_mm(depth, dunit) if depth else None
            desc = f"FOR {desc_raw.upper()}"
            if m.group(5):
                desc += (f" ({m.group(5).upper()} DEPTH "
                         f"{m.group(6)})")
            return _bound(
                "thread_callout",
                f"Mating hardware callout: {m.group(1)}x for "
                f"M{size:g} {desc_raw} (clearance/counterbore for "
                f"mating screw; no thread in part)"
                + (f"; {m.group(5).lower()} depth {depth:g} "
                   f"{dunit or '(unit unresolved)'} preserved"
                   if depth else "") + ".",
                value_mm=size, diameter_mm=size, major_mm=size,
                nominal=size, unit="mm",
                pitch=float(m.group(3)) if m.group(3) else None,
                quantity=int(m.group(1)), descriptor=desc,
                thread=f"M{size:g}",
                counterbore_depth_mm=depth_mm,
                depth_mm=depth_mm)
    # Phi-variant diameter / fit: 'φ230', 'φ63H7' (phi glyphs the
    # Ø patterns missed).
    m = _PHI_DIM.match(txt)
    if m and m.group(2) in _FIT_LETTERS and 4 <= int(m.group(3)) <= 18:
        val = float(m.group(1))
        return _bound(
            "fit_dimension",
            f"Fit diameter dimension: Ø{val:g} "
            f"{primary_unit or '(unit unresolved)'} fit class "
            f"{m.group(2)}{m.group(3)}.",
            value_mm=_value_mm(val, primary_unit), nominal=val,
            diameter_mm=_value_mm(val, primary_unit),
            fit=f"{m.group(2)}{m.group(3)}", unit=primary_unit)
    # Symbolic diameter, single-letter variant symbol, optionally
    # merged with the JIS surface-texture glyph: 'φA', 'φA G'. The
    # value is keyed to a size/variant table; it BINDS (value None)
    # so variant selection must resolve it -- never guessed, and no
    # longer an unclassified annotation.
    m = re.fullmatch(r"[Ø⌀∅ϕΦφ]\s*([A-Z])(?:\s+G)?", txt)
    if m:
        return _bound(
            "symbolic_dimension",
            f"Symbolic diameter dimension: Ø{m.group(1)} (value keyed "
            f"to a size/variant table; bind by variant selection"
            + ("; trailing 'G' is the surface-texture symbol"
               if txt.rstrip().endswith("G") and " " in txt else "")
            + ").",
            value_mm=None, nominal=None, unit=primary_unit,
            symbol=m.group(1), diameter_mm=None, symbolic=True)
    m = _PHI_BARE.match(txt)
    if m:
        val = float(m.group(1))
        return _bound(
            "diameter_dimension",
            f"Diameter dimension: Ø{val:g} "
            f"{primary_unit or '(unit unresolved)'}.",
            value_mm=_value_mm(val, primary_unit), nominal=val,
            diameter_mm=_value_mm(val, primary_unit),
            unit=primary_unit)
    # Thread pitch-length: 'M2x0.4-5L' (M2 x 0.4, 5 long).
    m = _THREAD_PITCH_LEN.match(txt)
    if m:
        size, pitch, length = (float(m.group(2)), float(m.group(3)),
                               float(m.group(4)))
        return _bound(
            "thread_callout",
            f"Metric thread callout: M{size:g} x {pitch:g}, "
            f"{length:g} mm long"
            + (f", quantity {m.group(1)}" if m.group(1) else "") + ".",
            value_mm=size, diameter_mm=size, major_mm=size,
            nominal=size, unit="mm", pitch=pitch, length_mm=length,
            quantity=int(m.group(1)) if m.group(1) else None,
            thread=f"M{size:g}")
    # Signed tolerance pair with explicit unit(s):
    # '+0.050 mm / +0.012 mm', '+0.076 mm / -0.254 mm'. Deviations
    # preserved; nominal split off, so value_mm=None blocks with a
    # precise question. A lone signed value needs its unit here
    # (bare signed fragments bind in phase 15 at >=2 dp only).
    m = _SIGNED_TOL_UNIT.match(txt)
    if m and (m.group(3) or m.group(2)):
        devs = [float(g.replace(" ", ""))
                for g in (m.group(1), m.group(3)) if g]
        unit = normalize_unit(m.group(2) or m.group(4)) or primary_unit
        return _bound(
            "tolerance_callout",
            "Tolerance deviation fragment: "
            + " / ".join(f"{d:+g}" for d in devs)
            + f" {unit or '(unit unresolved)'} (nominal split from "
              f"callout; qualify the nominal before VERIFIED).",
            value_mm=None, nominal=None, unit=unit,
            deviations=devs, fragment=True)
    # Temperature range spec: '-40°F to 350°F (-40°C to 176°C)'.
    if _TEMP_RANGE.match(txt):
        return {"category": "spec_table_text",
                "reason": "Temperature range specification; "
                          "non-geometric."}
    # Long bare digit code (UPC/UNSPC/tariff): >=8 digits can never
    # be a part dimension value.
    if re.fullmatch(r"\d{8,}", txt):
        return {"category": "catalog_meta",
                "reason": "Catalog digit code (UPC/UNSPC/article); "
                          "non-geometric."}
    # Quantity spec cell: '8 or more'.
    if re.fullmatch(r"\d+\s+or\s+more", txt, re.IGNORECASE):
        return {"category": "spec_table_text",
                "reason": "Quantity specification cell; "
                          "non-geometric."}
    # Spaced sheet numbering: '1 / 1' (spaced slash, small numbers;
    # unspaced fractions like '5/32' stay blocking dimensions).
    m = _SHEET_SPACED.match(txt)
    if m and int(m.group(1)) <= int(m.group(2)) <= 10:
        return {"category": "title_block", "reason": "Sheet numbering."}
    # Company + author initials: '<Brand> Online - JR'.
    m = _COMPANY_INITIALS.match(txt)
    if m and re.search(r"\b(online|ltd|inc|gmbh|industries|"
                       r"technologies|engineering|manufacturing)\b",
                       m.group(1), re.IGNORECASE):
        return {"category": "catalog_meta",
                "reason": "Company / author initials entry; "
                          "non-geometric."}
    # Product title: code + explicit size + product noun(s), mixed
    # case: '<code>-v6 1.75mm Universal HeatSink'.
    m = _TITLE_CODE_SIZE.match(txt)
    if m and not re.search(r"\b(?:thru|through|deep|hole|bore|"
                           r"diameter)\b", txt, re.IGNORECASE):
        nouns = {w.lower().rstrip("s")
                 for w in re.findall(r"[A-Za-z]+", m.group(4))}
        if nouns & (_PRODUCT_NOUNS | {"heatsink", "heatbreak",
                                      "encoder", "chuck", "vise"}):
            return {"category": "product_title",
                    "reason": "Product title with code and size "
                              "designation line."}
    # Catalog code + trailing spec/finish value: 'QZSD-C6-P 6.3'
    # (model code with surface-finish/spec value in title area).
    m = re.fullmatch(r"([A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)+)\s+"
                     r"(" + _NUMS + r")", txt)
    if m and any(c.isalpha() for c in m.group(1)) \
            and any(c.isdigit() for c in m.group(1)):
        return {"category": "catalog_meta",
                "reason": f"Catalog model code with spec/finish "
                          f"value {m.group(2)}; non-geometric."}
    # Descriptive prose sentence carrying a product size
    # designation: 'Angle Bracket 8 160x160 Al is a heavy-duty
    # fastening element for ...', '8 160x160 Al M8 is fastened to
    # the profile ...'. Only WxH / M-thread / series designations
    # may carry digits; any explicit unit, diameter, tolerance or
    # bare decimal keeps the sentence blocking.
    _alpha = re.findall(r"[A-Za-z]{2,}", txt)
    if len(_alpha) >= 8 and re.search(
            r"\b(?:is|are|was|were|used|fastened|designed|made|"
            r"provides|allows)\b", txt, re.IGNORECASE) \
            and not re.search(r"[Ø⌀∅φ]\s*\d|±\s*\d|"
                              r"\d+(?:\.\d+)?\s*(?:mm|inch(?:es)?|in\.|\")\b|"
                              r"\d+\.\d+", txt, re.IGNORECASE):
        _scrubbed = re.sub(
            r"\b\d+\s+(?=\d+(?:\.\d+)?\s*[xX×])"
            r"|\d+(?:\.\d+)?\s*[xX×]\s*\d+(?:\.\d+)?"
            r"|\bM\d+(?:\.\d+)?\b|\bRAL\s+\d{4}\b",
            " ", txt, flags=re.IGNORECASE)
        if not any(c.isdigit() for c in _scrubbed):
            return {"category": "prose_note",
                    "reason": "Descriptive prose sentence (product "
                              "size designation in subject); "
                              "non-geometric."}
    # Variant table row: '4" RCP4002 4.163' (size + part code +
    # symbol value). The value BINDS as a dimension fragment so
    # variant selection/reconciliation must account for it; the
    # companion B/C values bind via bare-inch context below.
    m = re.fullmatch(
        r"(\d+(?:\.\d+)?)\s*(?:\"|”|″)\s+"
        r"([A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*)\s+"
        r"(\d+\.\d+|\.\d+)", txt)
    if m and any(c.isalpha() for c in m.group(2)) \
            and any(c.isdigit() for c in m.group(2)):
        val = float(m.group(3))
        return _bound(
            "dimension_fragment",
            f"Variant table row: {m.group(1)}in {m.group(2)} "
            f"value {val:g} in (symbol dimension; bind by variant "
            f"selection).",
            value_mm=val * MM_PER_INCH, nominal=val, unit="in",
            fragment=True, descriptor=f"VARIANT {m.group(2)}")
    # Brand + code product title with size and material grade:
    # '<Brand> OF-MSP-30-SS, 30mm Shaft Collar With OD Flats And
    # Holes, 303'.
    m = re.fullmatch(
        r"[A-Za-z]+\s+\S*[A-Za-z]\S*\d\S*,\s*"
        r"\d+(?:\.\d+)?\s*(?:mm|in\.?)\s+([A-Za-z][A-Za-z ]+?)"
        r"(?:,\s*\d{3,4})?", txt, re.IGNORECASE)
    if m and not re.search(r"\b(?:thru|through|deep|hole|bore|"
                           r"diameter)\b", txt, re.IGNORECASE):
        nouns = {w.lower().rstrip("s")
                 for w in re.findall(r"[A-Za-z]+", m.group(1))}
        if nouns & (_PRODUCT_NOUNS | {"heatsink", "encoder",
                                      "chuck", "vise"}):
            return {"category": "product_title",
                    "reason": "Product title with brand, code and "
                              "size designation line."}
    # Torque-wrench instruction fragment: 'Nm using a 5.0 mm
    # torque wrench.' Assembly instruction, not part geometry.
    if re.search(r"\btorque\s+wrench\b", txt, re.IGNORECASE) \
            and len(re.findall(r"[A-Za-z]{2,}", txt)) >= 3:
        return {"category": "general_note",
                "reason": "Torque-wrench assembly instruction; "
                          "non-geometric."}
    # Mounting-holes note naming mating thread sizes:
    # 'Mounting holes are M10 and M12 sizes.' The hole callouts
    # themselves reconcile separately.
    if _HOLES_ARE_NOTE.match(txt):
        return {"category": "general_note",
                "reason": "Note naming mating hole thread sizes; "
                          "hole callouts reconcile separately."}
    return None


def _leading_value(txt: str) -> tuple[float, int] | None:
    m = _LEADING_VALUE.match(txt)
    if not m:
        return None
    s = m.group(1)
    return float(s), (len(s.split(".", 1)[1]) if "." in s else 0)


_EXCLUDED_KIND_CATEGORY = {
    "dense_table": "spec_table_cell",
    "revision_table": "revision_table",
    "bom_parts_list": "bom_parts_list",
    "title_block": "title_block",
    "general_notes": "general_note",
}


def classify_remaining_callouts(
    remaining_callouts: List[Dict[str, Any]],
    excluded_boxes: List[Dict[str, Any]] | None = None,
    unit_context: Dict[str, Any] | str | None = None,
) -> Dict[str, Any]:
    """Classify every non-parsed text element.

    Returns `non_geometric_callouts` vs `unclassified_callouts`
    (BLOCKING), plus `bound_callouts` when Phase 12 binding evidence
    identifies dimensional callouts (dual-unit pairs, explicit-suffix,
    limit/fit/tolerance/hole/thread/qty/angle dims). Bound entries are
    also mirrored into `non_geometric_callouts` under their bound
    category so existing reports show them; the key is omitted when
    empty for backward compatibility.

    `unit_context` (detect_unit_context result or 'mm'/'in') names the
    sheet primary unit for dual binding; when omitted it is inferred
    from the remaining callout texts themselves. Anything genuinely
    unbound lands in `unclassified_callouts` and BLOCKS `VERIFIED`!
    """
    entries: List[Dict[str, Any]] = []
    for c in remaining_callouts or []:
        if isinstance(c, dict):
            txt = str(c.get("text") or "").strip()
            bbox = c.get("bbox")
            evidence = c.get("bound_evidence")
        else:
            txt = str(c or "").strip()
            bbox = None
            evidence = None
        if txt:
            # Phase 15: fold fullwidth text for matching; the original
            # is preserved for report display.
            entries.append({"text": _normalize_fullwidth(txt),
                            "orig": txt, "bbox": bbox,
                            "category": None, "reason": None, "bound": None,
                            "bound_evidence": evidence
                            if isinstance(evidence, dict) else None})

    # Sheet unit context: caller-supplied, else inferred from the
    # remaining texts (declarations often survive into remaining).
    if isinstance(unit_context, dict):
        primary_unit = normalize_unit(unit_context.get("unit"))
        dual_declared = bool(unit_context.get("dual"))
    elif isinstance(unit_context, str):
        primary_unit, dual_declared = normalize_unit(unit_context), False
    else:
        ctx = detect_unit_context([e["text"] for e in entries])
        primary_unit, dual_declared = ctx.get("unit"), bool(ctx.get("dual"))

    bound_callouts: List[Dict[str, Any]] = []

    def mark(i: int, bound: Dict[str, Any]) -> None:
        e = entries[i]
        e["category"] = bound["category"]
        e["reason"] = bound["reason"]
        if "kind" in bound:  # dimensional: record structured binding
            e["bound"] = bound
            rec = {"text": e["text"], "bbox": e["bbox"]}
            if e.get("orig") and e["orig"] != e["text"]:
                rec["original_text"] = e["orig"]
            rec.update({k: v for k, v in bound.items() if k != "category"})
            bound_callouts.append(rec)

    tol_table_context = sum(
        1 for e in entries
        if re.match(r"^(?:[<>]=?\s*)?" + _NUMS + r"\s*[-–]\s*" + _NUMS +
                    r"(?:\s*±\s*" + _NUMS + r")+", e["text"])) >= 2

    # Phase 12 round 4a: parser bound-single evidence (dual secondary /
    # limit partner / exact duplicate of a parsed dimension, value +
    # position verified in dim_line_parser) binds directly.
    for i, e in enumerate(entries):
        ev = e.get("bound_evidence")
        if ev and ev.get("kind") and ev.get("reason"):
            mark(i, _bound(str(ev["kind"]), str(ev["reason"]),
                           **{k: v for k, v in ev.items()
                              if k not in ("kind", "reason")}))

    # Phase 12 round 4b: section cutting-plane markers. A lone letter
    # that a section label on the same sheet names ("SECTION X-X")
    # is a section marker, not a dimension symbol.
    section_letters = set()
    for e in entries:
        for m in re.finditer(r"\b([A-Z])\s*[-–]\s*\1\b", e["text"]):
            section_letters.add(m.group(1))
    if section_letters:
        for e in entries:
            if e["category"] is None and e["text"] in section_letters:
                e["category"] = "view_label"
                e["reason"] = (
                    f"Section cutting-plane marker '{e['text']}' "
                    f"(section {e['text']}-{e['text']} labelled on "
                    f"sheet); non-geometric.")

    # Phase 12a: spatial dual-unit pairs (stacked/adjacent tokens).
    dual_pairs = bind_dual_unit_pairs(entries, primary_unit=primary_unit)
    for pair in dual_pairs:
        bound = _bound(
            "dual_unit_dimension",
            f"Dual-unit dimension (stacked/adjacent tokens): primary "
            f"{pair['primary_text']} {pair['primary_unit']} "
            f"({pair['primary_source']}), secondary "
            f"{pair['secondary_text']} {pair['secondary_unit']} validated "
            f"within rounding (error {pair['rounding_error_mm']:.3f} mm).",
            value_mm=pair["value_mm"], dual=pair,
            nominal=pair["primary_value"], unit=pair["primary_unit"],
            secondary_value=pair["secondary_value"],
            secondary_unit=pair["secondary_unit"],
            diameter_mm=(pair["value_mm"]
                         if pair.get("symbol") in ("Ø", "⌀", "∅") else None),
            quantity=pair.get("quantity"),
            texts=pair["texts"])
        for i in pair["indexes"]:
            mark(i, bound)
    # Merged explicit rows paired token-wise:
    # "6.0mm 13.0mm" over "0.24in 0.51in".
    for i, ea in enumerate(entries):
        if ea["category"] is not None:
            continue
        ta = [parse_dimension_token(p) for p in ea["text"].split()]
        if len(ta) < 2 or not all(t and t["unit"] for t in ta):
            continue
        ba = _valid_bbox(ea.get("bbox"))
        if ba is None:
            continue
        for j, eb in enumerate(entries):
            if j == i or eb["category"] is not None:
                continue
            tb = [parse_dimension_token(p) for p in eb["text"].split()]
            bb = _valid_bbox(eb.get("bbox"))
            if len(tb) != len(ta) or bb is None \
                    or not all(t and t["unit"] for t in tb) \
                    or not tokens_adjacent(ba, bb):
                continue
            pairs = [validate_dual_pair(x["text"], y["text"],
                                        primary_unit=primary_unit)
                     for x, y in zip(ta, tb) if x and y]
            if all(p is not None for p in pairs):
                bound = _bound(
                    "dual_unit_dimension",
                    "Dual-unit dimensions (merged explicit rows): " +
                    "; ".join(
                        f"{p['primary_text']} {p['primary_unit']} / "
                        f"{p['secondary_text']} {p['secondary_unit']}"
                        for p in pairs if p) + ".",
                    value_mm=None, duals=pairs,
                    texts=[ea["text"], eb["text"]])
                mark(i, bound)
                mark(j, bound)
                dual_pairs.append({"indexes": [i, j], "duals": pairs})
                break

    # Phase 12b: single-callout binding evidence.
    for i, e in enumerate(entries):
        if e["category"] is not None:
            continue
        bound = _classify_bound_single(e["text"], primary_unit,
                                       tol_table_context)
        if bound is not None:
            # Thread pitch fragment ("X 0.4 THRU"): fill nominal/qty
            # from a nearby M-size head ("2X M2" on the same baseline
            # or just above/below) when one survives in remaining.
            if bound.get("fragment") and bound.get("pitch"):
                ba = _valid_bbox(e.get("bbox"))
                best = None
                for j, eb in enumerate(entries):
                    if j == i:
                        continue
                    mm = re.search(
                        r"(?:(\d+)\s*[xX×]\s*)?\bM(\d+(?:\.\d+)?)\b",
                        eb["text"])
                    if not mm:
                        continue
                    bb = _valid_bbox(eb.get("bbox"))
                    if ba is not None and bb is not None:
                        dx = max(bb[0] - ba[2], ba[0] - bb[2], 0.0)
                        dy = abs(0.5 * (ba[1] + ba[3])
                                 - 0.5 * (bb[1] + bb[3]))
                        if dx > 90.0 or dy > 30.0:
                            continue
                        dist = dx + dy
                    else:
                        dist = 0.0
                    if best is None or dist < best[0]:
                        best = (dist, mm, eb["text"])
                if best is not None:
                    _d, mm, _ctx = best
                    _size = float(mm.group(2))
                    bound.update(
                        nominal=_size, value_mm=_size,
                        diameter_mm=_size,
                        quantity=(int(mm.group(1))
                                  if mm.group(1) else None),
                        context_text=_ctx)
                    bound["reason"] = (
                        f"Thread callout fragment: M{_size:g} x "
                        f"{bound['pitch']:g} THRU (M-size head "
                        f"'{_ctx}' nearby; pitch fragment "
                        f"'{e['text']}').")
            mark(i, bound)

    # Phase 42 context pass: repeated variant codes and grid-zone
    # letters. A lone 'B 40' could be a symbol+value; the same
    # letter+number code repeated across the sheet (>=3 instances of
    # the pattern) is a variant/model code printed in several views
    # or table rows. Likewise >=4 lone capital letters are sheet
    # grid/zone markers (parametric symbols bind via variant
    # selection before this pass and are not in remaining callouts).
    _variant_code = re.compile(r"^[A-Z]\s+\d{2,3}$")
    _vc = [e for e in entries if e["category"] is None
           and _variant_code.match(e["text"])]
    if len(_vc) >= 3:
        for e in _vc:
            e["category"] = "catalog_meta"
            e["reason"] = (
                f"Variant/model code '{e['text']}' repeated "
                f"{len(_vc)}x on this sheet; non-geometric.")
    _grid = [e for e in entries if e["category"] is None
             and re.fullmatch(r"[A-Z]", e["text"])]
    _grid_counts = {}
    for e in _grid:
        _grid_counts[e["text"]] = _grid_counts.get(e["text"], 0) + 1
    # Repeated letters only: scattered distinct symbol labels stay
    # blocking; grid markers repeat across views/frame edges.
    if len(_grid) >= 4 and sum(
            1 for v in _grid_counts.values() if v >= 2) >= 2:
        for e in _grid:
            e["category"] = "view_label"
            e["reason"] = (
                f"Sheet grid/zone marker '{e['text']}' "
                f"({len(_grid)} lone capital letters on sheet); "
                "non-geometric.")

    # Phase 14 context pass: a bare 4-6 digit integer >= 2000 is a
    # catalog/product number only with sheet context proving a
    # catalog/title block (a classified catalog code, product title
    # or revision date on the same sheet). Alone, or below 2000 (a
    # plausible large-part dimension), it stays BLOCKING.
    if any(e["category"] in ("catalog_meta", "product_title",
                             "revision_table") for e in entries):
        for e in entries:
            if e["category"] is None and re.fullmatch(r"\d{4,6}", e["text"]) \
                    and int(e["text"]) >= 2000:
                e["category"] = "catalog_meta"
                e["reason"] = (
                    "Catalog/product number (bare integer >= 2000 with "
                    "catalog/title-block context on sheet).")

    # Phase 12b2: adjacent explicit + bracketed-secondary descriptor
    # pair on one baseline ("2.67mm" + "[0.11in] DEEP",
    # "5.7mm" + "[0.23in] DEEP") is ONE dual dimension split by the
    # line merger, not two features. Both entries stay bound/visible;
    # roles + partner links let reconciliation count it once.
    for a in bound_callouts:
        if a.get("kind") != "explicit_unit_dimension":
            continue
        ba = _valid_bbox(a.get("bbox"))
        if ba is None or a.get("value_mm") is None:
            continue
        for b in bound_callouts:
            if b is a or not b.get("bracketed") \
                    or b.get("value_mm") is None:
                continue
            bb = _valid_bbox(b.get("bbox"))
            if bb is None or b.get("unit") == a.get("unit"):
                continue
            gap = max(bb[0] - ba[2], ba[0] - bb[2])
            dy = abs(0.5 * (ba[1] + ba[3]) - 0.5 * (bb[1] + bb[3]))
            if gap > 12.0 or dy > max(4.0, 0.6 * (ba[3] - ba[1])):
                continue
            if abs(a["value_mm"] - b["value_mm"]) > max(
                    0.16, 0.03 * max(a["value_mm"], b["value_mm"])):
                continue
            a.update(dual_role="primary", dual_partner_text=b["text"],
                     secondary_value=b.get("nominal"),
                     secondary_unit=b.get("unit"),
                     descriptor=b.get("descriptor"),
                     depth_mm=(a["value_mm"] if b.get("kind")
                               == "depth_callout" else a.get("depth_mm")))
            b.update(dual_role="secondary", dual_partner_text=a["text"],
                     primary_value=a.get("nominal"),
                     primary_unit=a.get("unit"))
            break

    # Phase 12c: limit pairs — tight stacked values within 5% are
    # max/min limit dimensions. Partner may be a bare token or a bound
    # hole/qty callout carrying the other limit as its leading value.
    for i, e in enumerate(entries):
        if e["category"] is not None:
            continue
        tok = parse_dimension_token(e["text"])
        ba = _valid_bbox(e.get("bbox"))
        if tok is None or ba is None or tok["unit"] or tok["value"] <= 0 \
                or tok["quantity"] is not None:
            continue
        best = None
        for j, eb in enumerate(entries):
            if j == i:
                continue
            bb = _valid_bbox(eb.get("bbox"))
            if bb is None:
                continue
            # Stacked and centre-aligned (limit dims print one above
            # the other); a side-by-side series of position dims with
            # similar values must never bind as limits.
            acx, bcx = 0.5 * (ba[0] + ba[2]), 0.5 * (bb[0] + bb[2])
            align = min(abs(acx - bcx), abs(ba[0] - bb[0]), abs(ba[2] - bb[2]))
            if align > max(6.0, 0.25 * min(ba[2] - ba[0], bb[2] - bb[0])):
                continue
            if not tokens_adjacent(ba, bb):
                continue
            _pt = parse_dimension_token(eb["text"])
            if not (_pt is not None and _pt["quantity"] is None) and not (
                    _HOLE_CALLOUT.match(eb["text"])
                    or _QTY_SUFFIX.match(eb["text"])):
                continue
            lv = _leading_value(eb["text"])
            if lv is None or lv[1] != tok["decimals"] or lv[0] <= 0:
                continue
            rel = abs(tok["value"] - lv[0]) / max(tok["value"], lv[0])
            if 0 < rel <= 0.05 and (best is None or rel < best[0]):
                best = (rel, j, lv[0])
        if best is not None:
            _rel, j, other = best
            hi, lo = max(tok["value"], other), min(tok["value"], other)
            bound = _bound(
                "limit_dimension",
                f"Limit dimension pair: {hi:g} / {lo:g} "
                f"{primary_unit or '(unit unresolved)'} (stacked max/min "
                f"limits, partner '{entries[j]['text']}').",
                value_mm=_value_mm(hi, primary_unit),
                nominal=hi, limit_min=lo, limit_max=hi,
                unit=primary_unit, texts=[e["text"], entries[j]["text"]])
            mark(i, bound)
            if entries[j]["category"] is None:
                mark(j, bound)

    # Phase 12d: dual-sheet singles. With >=2 validated dual pairs the
    # sheet's printed-format convention is established; a bare token
    # matching exactly one side's format binds in that unit (partner
    # consumed by the dimension parser). Ambiguous formats stay blocking.
    fmt: Dict[str, set] = {"mm": set(), "in": set()}
    for pair in dual_pairs:
        for d in ([pair] if "primary_text" in pair else pair.get("duals") or []):
            for side in ("primary", "secondary"):
                t = parse_dimension_token(d[f"{side}_text"])
                if t is not None:
                    fmt[d[f"{side}_unit"]].add(t["decimals"])
    if len(dual_pairs) >= 2 and fmt["mm"] and fmt["in"]:
        for i, e in enumerate(entries):
            if e["category"] is not None:
                continue
            tok = parse_dimension_token(e["text"])
            if tok is None or tok["unit"] or tok["value"] <= 0:
                continue
            key = tok["decimals"]
            in_mm, in_in = key in fmt["mm"], key in fmt["in"]
            if in_mm == in_in:
                continue
            unit = "mm" if in_mm else "in"
            mark(i, _bound(
                "dual_unit_dimension",
                f"Dual-sheet dimension: {e['text']} {unit} (printed format "
                f"matches the {unit} side of {len(dual_pairs)} validated "
                f"dual pairs; partner not in remaining callouts).",
                value_mm=_value_mm(tok["value"], unit),
                nominal=tok["value"], unit=unit))

    # Phase 13: superscript ISO fit class split from its nominal by
    # text extraction ("4" + raised "B13" = 4 B13 slot width). The
    # bare-fit rule above only accepts common letters/grades (H9, h11)
    # so symbol tokens like D1 stay blocking; a wider letter/grade
    # binds ONLY with spatial evidence — immediately right of a bare
    # numeric nominal, raised like a superscript — plus fit context
    # elsewhere on the sheet (another fit designation) or a clear
    # superscript raise. Alone, "B13" remains unclassified.
    _iso_fit_letters = set("ABCDEFGHJNPSTUVWXYZabcdefghjnpstuvwxyz")
    _fit_context = sum(
        1 for e in entries
        if _FIT_DIM.match(e["text"])
        or (lambda m: bool(m) and m.group(1) in _iso_fit_letters
            and 4 <= int(m.group(2)) <= 18)(_FIT_BARE.match(e["text"])))
    for i, e in enumerate(entries):
        if e["category"] is not None:
            continue
        m = _FIT_BARE.match(e["text"])
        if not m or m.group(1) not in _iso_fit_letters \
                or not (4 <= int(m.group(2)) <= 18):
            continue
        ba = _valid_bbox(e.get("bbox"))
        if ba is None:
            continue
        for j, eb in enumerate(entries):
            if j == i or eb["category"] is not None:
                continue
            tok = parse_dimension_token(eb["text"])
            bb = _valid_bbox(eb.get("bbox"))
            if tok is None or tok["unit"] or tok["value"] <= 0 \
                    or bb is None:
                continue
            gap_x = ba[0] - bb[2]
            h_nom = max(bb[3] - bb[1], 1.0)
            raise_pt = bb[1] - ba[1]  # superscript: fit sits higher
            if not (-2.0 <= gap_x <= 14.0):
                continue
            if ba[3] > bb[3] + 2.0 or raise_pt < -0.2 * h_nom:
                continue
            if _fit_context < 2 and raise_pt < 0.35 * h_nom:
                continue
            bound = _bound(
                "fit_dimension",
                f"Fit dimension: nominal {tok['value']:g} "
                f"{primary_unit or '(unit unresolved)'} fit class "
                f"{e['text']} (superscript fit token adjacent to its "
                f"nominal '{eb['text']}'; {_fit_context} fit "
                f"designation(s) on sheet).",
                value_mm=_value_mm(tok["value"], primary_unit),
                nominal=tok["value"], fit=e["text"],
                unit=primary_unit, texts=[eb["text"], e["text"]])
            mark(i, bound)
            mark(j, bound)
            break

    # Phase 21: fit-fragment nominal binding from leader evidence.
    # A fragment ('H8 +0.018') binds a nominal ONLY from an adjacent
    # nominal token ('Ø25' / '25') on the same text line (baseline
    # aligned, small horizontal gap), and only when exactly one
    # distinct nominal candidate is adjacent. The nominal token is
    # consumed into the same fit dimension (one dimension printed in
    # two tokens). No candidate / rival candidates: the fragment
    # stays bound-but-nominal-less and blocks with its precise
    # question -- a nominal is never invented.
    for i, e in enumerate(entries):
        bnd = e.get("bound")
        if not bnd or bnd.get("kind") != "fit_fragment":
            continue
        ba = _valid_bbox(e.get("bbox"))
        if ba is None:
            continue
        cands = []
        for j, eb in enumerate(entries):
            if j == i or eb["category"] is not None:
                continue
            nm = re.fullmatch(r"([Ø⌀∅])?\s*(\d+(?:\.\d+)?)", eb["text"])
            if not nm:
                continue
            bb = _valid_bbox(eb.get("bbox"))
            if bb is None:
                continue
            dx = max(bb[0] - ba[2], ba[0] - bb[2], 0.0)
            dy = abs(0.5 * (ba[1] + ba[3]) - 0.5 * (bb[1] + bb[3]))
            height = max(ba[3] - ba[1], 1.0)
            if dx <= 3.0 * height and dy <= 0.6 * height:
                cands.append((j, float(nm.group(2)), bool(nm.group(1))))
        distinct = {c[1] for c in cands}
        if len(distinct) != 1:
            continue
        j, nominal, is_dia = cands[0]
        unit = bnd.get("unit") or primary_unit
        upgraded = _bound(
            "fit_dimension",
            f"Fit dimension: nominal {nominal:g} "
            f"{unit or '(unit unresolved)'} fit class {bnd.get('fit')} "
            f"deviation(s) "
            f"{', '.join(f'{d:+g}' for d in bnd.get('deviations') or [])} "
            f"(nominal bound from adjacent leader token "
            f"'{entries[j]['text']}' on the same text line).",
            value_mm=_value_mm(nominal, unit), nominal=nominal,
            fit=bnd.get("fit"), deviations=bnd.get("deviations"),
            unit=unit,
            diameter_mm=_value_mm(nominal, unit) if is_dia else None,
            texts=[entries[j]["text"], e["text"]])
        # Replace the fragment record; consume the nominal token.
        for k, rec in enumerate(bound_callouts):
            if rec.get("text") == e["text"] and rec.get("bbox") == e["bbox"] \
                    and rec.get("kind") == "fit_fragment":
                del bound_callouts[k]
                break
        e["category"] = None
        e["bound"] = None
        mark(i, upgraded)
        entries[j]["category"] = "fit_dimension"
        entries[j]["reason"] = (
            "Nominal token consumed into adjacent fit dimension "
            f"'{e['text']}' (same leader line).")
        entries[j]["bound"] = upgraded

    # Existing rules + Phase 9/11 prose for everything still unmarked.
    for e in entries:
        if e["category"] is not None:
            continue
        for cat, pat, reason in _RULES:
            if pat.search(e["text"]):
                e["category"], e["reason"] = cat, reason
                break
        if e["category"] is None:
            prose = _classify_datasheet_prose(e["text"])
            if prose is not None:
                e["category"], e["reason"] = prose

# Phase 15 context pass: a bare 2-4 digit integer is a page/catalog
    # number ONLY with spatial + sheet evidence — sharing a baseline
    # with classified footer/catalog text, or sitting in an extreme
    # sheet corner (outer 6% top/bottom AND outer 20% left/right of
    # the text extent) on a sheet with catalog/title context. A bare
    # number anywhere else is a plausible dimension and stays
    # BLOCKING (never blanket-dismissed).
    _catalog_ctx = any(
        e["category"] in ("catalog_meta", "product_title",
                          "revision_table", "copyright_meta")
        for e in entries)
    _boxes = [b for b in (_valid_bbox(e.get("bbox")) for e in entries)
              if b is not None]
    # Round 5: some catalog sheets classify no catalog_meta entry at
    # all (headings/material notes only), yet carry a folio number
    # in display type. A >=3-digit bare integer in the extreme
    # corner whose glyph height is >=1.8x the median annotation
    # height, on a sheet with >=4 classified annotations, is a
    # page/catalog folio -- dimension labels are never set in
    # display type beyond every other annotation. Same-size corner
    # numbers without catalog context stay BLOCKING.
    _classified_n = sum(1 for e in entries if e["category"] is not None)
    _heights = sorted(b[3] - b[1] for b in _boxes if b[3] > b[1])
    _median_h = (_heights[len(_heights) // 2] if _heights else 0.0)
    if (_catalog_ctx or _classified_n >= 4) and len(_boxes) >= 4:
        _x0 = min(b[0] for b in _boxes); _x1 = max(b[2] for b in _boxes)
        _y0 = min(b[1] for b in _boxes); _y1 = max(b[3] for b in _boxes)
        _w = max(_x1 - _x0, 1.0); _h = max(_y1 - _y0, 1.0)
        for e in entries:
            if e["category"] is not None \
                    or not re.fullmatch(r"\d{2,4}", e["text"]):
                continue
            bb = _valid_bbox(e.get("bbox"))
            if bb is None:
                continue
            cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
            corner = ((cy - _y0) <= 0.06 * _h or (_y1 - cy) <= 0.06 * _h) \
                and ((cx - _x0) <= 0.20 * _w or (_x1 - cx) <= 0.20 * _w)
            footer_row = any(
                o is not e
                and o["category"] in ("catalog_meta", "copyright_meta",
                                      "title_block")
                and (ob := _valid_bbox(o.get("bbox"))) is not None
                and abs(0.5 * (ob[1] + ob[3]) - cy)
                <= max(3.0, 0.6 * (bb[3] - bb[1]))
                for o in entries)
            _folio_type = (
                len(e["text"]) >= 3 and _median_h > 0
                and (bb[3] - bb[1]) >= 1.8 * _median_h
                and _classified_n >= 4)
            if (corner and (_catalog_ctx or _folio_type)) \
                    or (footer_row and _catalog_ctx):
                e["category"] = "catalog_meta"
                e["reason"] = (
                    "Page/catalog number (bare integer in sheet "
                    + ("corner" if corner else "footer row")
                    + (" in display type, glyph height "
                       f"{bb[3] - bb[1]:.1f}pt vs median annotation "
                       f"{_median_h:.1f}pt" if _folio_type
                       and not _catalog_ctx else
                       " with catalog/title context on sheet")
                    + ").")

    # Phase 25: parametric symbol context. Symbol-only labels
    # (W, W2, h k, 2xN, (W1), E Sq.) on a sheet that also carries
    # size-table evidence (dense table grid, spec-table cells, or a
    # bound symbol/size-list) are dimension symbols keyed to that
    # table. Bound (still blocking until a variant is selected and
    # modeled), never unclassified noise. Without table evidence
    # they stay unclassified and blocking (sparse-label safety).
    _SYMBOL_ONLY = re.compile(
        r"^(?:\(?\s*(?![Rr]\d)[A-Za-z]{1,2}\d{0,2}\s*\)?|"
        r"[A-Za-z]\d?\s+[A-Za-z]\d?|"
        r"\d+\s*[x×]\s*[A-Za-z]\d?|[Øø][A-Z]{2,3}|"
        r"[A-Za-z]\d?\s+Sq\.|[A-Z]{2,3}|[A-Za-z]\d[A-Za-z]|"
        r"[A-Za-z]\d\s+[A-Za-z])$")
    _symbol_texts = {e["text"] for e in entries
                     if _SYMBOL_ONLY.match(e["text"])}
    _table_ctx = (
        len(_dense_table_cell_indexes(entries)) >= 8
        or sum(1 for e in entries
               if e["category"] == "spec_table_cell") >= 4
        or any(b.get("kind") in ("parametric_symbol", "size_list",
                                "dual_unit_dimension")
               for b in bound_callouts))
    if len(_symbol_texts) >= 2 and _table_ctx:
        _grid = _dense_table_cell_indexes(entries)
        for i, e in enumerate(entries):
            if e["category"] is None and i not in _grid \
                    and _SYMBOL_ONLY.match(e["text"]):
                mark(i, _bound(
                    "parametric_symbol",
                    f"Parametric dimension symbol '{e['text']}' "
                    f"(one of {len(_symbol_texts)} symbol labels on "
                    "this sheet, keyed to a size table; select a "
                    "variant to bind its value).",
                    value_mm=None, nominal=None, unit=primary_unit,
                    descriptor="SYMBOL"))
    # Phase 25: merged garbled table rows (fraction-glyph soup ending
    # in a decimal) and comma model lists are spec-table content.
    for e in entries:
        if e["category"] is not None:
            continue
        garble = sum(e["text"].count(c) for c in "#?%$!&")
        if garble >= 3 and re.search(r"\d+\.\d{3,}$", e["text"]):
            e["category"] = "spec_table_cell"
            e["reason"] = ("Merged catalog size-table row (garbled "
                           "fraction glyphs + decimal cell); bound "
                           "via variant selection.")
        elif re.fullmatch(
                r"[A-Z]{2,6}\d+(?:\s*,\s*[A-Z]{2,6}\d+)+",
                e["text"]):
            e["category"] = "catalog_meta"
            e["reason"] = "Catalog model list; non-geometric."
    # Phase 25: garbled catalog table rows carrying a model code
    # (merged fraction glyphs + SKU) are spec-table cells.
    for e in entries:
        if e["category"] is None and re.search(
                r"[A-Z]{3,}\d{2}-\d{3}[A-Z]\d", e["text"]):
            e["category"] = "spec_table_cell"
            e["reason"] = ("Catalog size-table row carrying a model "
                           "code; bound via variant selection, not a "
                           "drawing dimension.")

    # Spatial pass over still-unclassified entries.
    table_cells = _dense_table_cell_indexes(entries)
    boxes = []
    for b in excluded_boxes or []:
        if isinstance(b, dict) and b.get("kind") in _EXCLUDED_KIND_CATEGORY:
            bb = _valid_bbox(b.get("bbox"))
            if bb is not None:
                boxes.append((str(b["kind"]), bb))
    for i, e in enumerate(entries):
        if e["category"] is not None:
            continue
        bbox = _valid_bbox(e.get("bbox"))
        if bbox is not None and boxes:
            cx, cy = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
            for kind, bb in boxes:
                if bb[0] - 2 <= cx <= bb[2] + 2 and bb[1] - 2 <= cy <= bb[3] + 2:
                    if kind != "dense_table" and _PROTECTED_DIM.search(e["text"]):
                        break
                    e["category"] = _EXCLUDED_KIND_CATEGORY[kind]
                    e["reason"] = (
                        f"Inside excluded {kind} region; recorded, "
                        "not a drawing dimension."
                    )
                    break
        if e["category"] is None and i in table_cells \
                and not _PROTECTED_DIM.search(e["text"]):
            e["category"] = "spec_table_cell"
            e["reason"] = (
                "Dense aligned catalog/spec table grid cell; bound via "
                "variant/spec selection, not a drawing dimension label."
            )

    # Phase 15 round 2 context pass A: bare decimal dimension labels.
    # A bare decimal alone NEVER binds (invariant above); it binds
    # only when the sheet itself proves the unit convention from
    # other remaining annotations, and never inside a dense table
    # grid (table cells keep their spec-table handling):
    #   * 3-decimal format ('4.480', '2.500') + inch evidence
    #     (UNC/UNF thread, lb weight, explicit inch/fraction dims,
    #     other 3-decimal labels, inch units note) -> inches;
    #   * 1-2 decimal format ('6.5', '3.5', '0.8') + metric evidence
    #     (M-thread, ISO fit, explicit mm dims, mm units note)
    #     -> millimetres.
    # The value binds with role unresolved, so downstream
    # reconciliation must model it within +/-0.1 mm or clarify
    # precisely — binding is not dismissal.
    _inch_ev = 0
    _mm_ev = 0
    _mm_strong = 0
    _three_dp = 0
    for e in entries:
        t = e["text"]
        if re.fullmatch(r"(?:\d+\.\d{3}|\.\d{3})", t):
            _three_dp += 1
        # Evidence counts only from annotations that themselves
        # classified/bound: an unclassified sentence mentioning
        # '36 mm' or an unbound thread fragment must not manufacture
        # unit context for bare labels beside it.
        if e["category"] is None:
            continue
        if re.search(r"\b(?:UNC|UNF|UNEF|NPT)\b", t) \
                or re.search(r"\b(?:lbs?|oz)\b\.?$", t, re.IGNORECASE) \
                or re.search(r"\d\s*(?:in\.?|inch(?:es)?|\"|”|″)", t) \
                or re.search(r"\b\d+/\d+\s*-\s*\d+\b", t) \
                or re.search(r"dimensions?\s+(?:are\s+)?in\s+inch",
                             t, re.IGNORECASE):
            _inch_ev += 1
        if re.search(r"\bM\d+(?:\.\d+)?(?:\s*[xX×]\s*\d+(?:\.\d+)?)?\b", t) \
                or re.search(r"\d\s*mm\b", t, re.IGNORECASE) \
                or re.search(r"dimensions?\s+(?:are\s+)?in\s+mm\b|"
                             r"all\s+dimensions\s+in\s+mm\b",
                             t, re.IGNORECASE):
            _mm_strong += 1
        if re.search(r"\bM\d+(?:\.\d+)?(?:\s*[xX×]\s*\d+(?:\.\d+)?)?\b", t) \
                or re.search(r"\b\d+(?:\.\d+)?\s*[A-Za-z]\d{1,2}\b", t) \
                and _fit_shaped(re.sub(r"\s+", "", t)) \
                or re.search(r"\d\s*mm\b", t, re.IGNORECASE) \
                or re.search(r"dimensions?\s+(?:are\s+)?in\s+mm\b|"
                             r"all\s+dimensions\s+in\s+mm\b",
                             t, re.IGNORECASE) \
                or re.search(r"\bdia\.?\s*[A-Za-z]\d{1,2}\b", t,
                             re.IGNORECASE):
            _mm_ev += 1
    # Caller-supplied primary unit alone is NOT evidence (a bare
    # '10.40' with unit_context='mm' and no sheet annotations stays
    # blocking); it only breaks ties between annotation evidence.
    # Unit-context completion: nominal-bearing bound dims whose unit
    # was unresolved at single-callout time take the sheet unit when
    # annotation evidence is one-sided.
    _sheet_unit = None
    if _mm_ev >= 1 and _mm_ev > _inch_ev:
        _sheet_unit = "mm"
    elif _inch_ev >= 1 and _inch_ev > _mm_ev:
        _sheet_unit = "in"
    if _sheet_unit:
        for rec in bound_callouts:
            if rec.get("kind") in ("diameter_dimension",
                                   "fit_dimension", "pcd_dimension") \
                    and rec.get("value_mm") is None \
                    and isinstance(rec.get("nominal"), (int, float)) \
                    and not rec.get("unit"):
                rec["unit"] = _sheet_unit
                rec["value_mm"] = _value_mm(float(rec["nominal"]),
                                            _sheet_unit)
                if rec.get("diameter_mm") is None:
                    rec["diameter_mm"] = rec["value_mm"]
                rec["reason"] = str(rec.get("reason") or "") + (
                    f" Unit {_sheet_unit} from sheet annotation "
                    f"evidence (metric {_mm_ev} vs inch {_inch_ev}).")
    for i, e in enumerate(entries):
        if e["category"] is not None or i in table_cells:
            continue
        m = re.fullmatch(r"(\d+)?(?:\.(\d{1,3}))?", e["text"])
        if m and not m.group(1) and not m.group(2):
            continue
        if not m:
            continue
        val = float(e["text"])
        if val <= 0:
            continue
        dp = len(m.group(2)) if m.group(2) else 0
        unit = None
        basis = ""
        if dp == 3 and val <= 50 and _inch_ev >= 1 \
                and _three_dp >= 2 and _inch_ev >= _mm_ev:
            unit = "in"
            basis = (f"3-decimal inch format with {_inch_ev} inch-"
                     f"evidence annotation(s) and {_three_dp} "
                     f"3-decimal label(s) on sheet")
        elif 1 <= dp <= 2 and val <= 1000 and _mm_strong >= 1 \
                and _mm_ev > _inch_ev:
            # Strong metric evidence (M-thread / explicit mm /
            # units note) is required: fit/diameter annotations
            # alone do not prove a bare decimal's unit.
            unit = "mm"
            basis = (f"decimal format with {_mm_strong} strong "
                     f"metric-evidence annotation(s) on sheet")
        elif dp == 0 and 2 <= val <= 1000 and _mm_strong >= 1 \
                and _mm_ev >= 2 and _mm_ev > _inch_ev:
            # Bare integer dimension label ('12', '22' beside
            # decimal dims on a metric sheet). Page/catalog numbers
            # in sheet corners/footers were already claimed by the
            # spatial pass above; dense-table cells are excluded.
            unit = "mm"
            basis = (f"integer label with {_mm_ev} metric-evidence "
                     f"annotation(s) on sheet")
        if unit is None:
            continue
        mark(i, _bound(
            "dimension_fragment",
            f"Bare dimension label: {val:g} {unit} ({basis}; role "
            f"unresolved — reconcile against modeled geometry).",
            value_mm=_value_mm(val, unit), nominal=val, unit=unit,
            fragment=True))

    # Phase 15 round 2 context pass B: title-block initials. A bare
    # 2-3 letter uppercase token ('SM') is a drawn/checked-by
    # initial only with title-block context on the sheet (classified
    # title/revision entries or drawn/checked/approved/date labels),
    # spatially on/near a title row when bboxes exist. Alone, or
    # without that context, two-letter tokens stay BLOCKING.
    _title_ctx = [e for e in entries
                  if e["category"] in ("title_block", "revision_table")
                  or re.search(r"\b(?:drawn|checked|approved|designed|"
                               r"date|edition|sheet)\b",
                               e["text"], re.IGNORECASE)]
    if _title_ctx:
        # Phase 22: sheet-size designation ('A4', 'A3', 'B2') is
        # title-block furniture only with title context on the sheet
        # and the token on/near a title row or in the bottom title
        # zone; a lone 'A4' with no title evidence stays BLOCKING
        # (it could be a datum/feature label).
        _all_boxes = [b for b in (_valid_bbox(e.get("bbox"))
                                  for e in entries) if b is not None]
        _y_lo = min((b[1] for b in _all_boxes), default=0.0)
        _y_hi = max((b[3] for b in _all_boxes), default=0.0)
        for e in entries:
            if e["category"] is not None or not re.fullmatch(
                    r"[A-E][0-6]", e["text"]):
                continue
            bb = _valid_bbox(e.get("bbox"))
            near = bb is None and len(_title_ctx) >= 2
            if bb is not None:
                cy = 0.5 * (bb[1] + bb[3])
                near = any(
                    (ob := _valid_bbox(o.get("bbox"))) is not None
                    and abs(0.5 * (ob[1] + ob[3]) - cy)
                    <= max(30.0, 3.0 * (bb[3] - bb[1]))
                    for o in _title_ctx) or (
                    len(_title_ctx) >= 2 and _y_hi > _y_lo
                    and cy >= _y_lo + 0.75 * (_y_hi - _y_lo))
            if near:
                e["category"] = "title_block"
                e["reason"] = (
                    f"Sheet-size designation '{e['text']}' in the "
                    f"title block (title context on sheet); "
                    f"non-geometric, never a dimension.")
        for e in entries:
            if e["category"] is not None \
                    or not re.fullmatch(r"[A-Z]{2,3}", e["text"]) \
                    or e["text"] in _LANGUAGE_CODES \
                    or _COMPLIANCE_BARE.match(e["text"]):
                continue
            bb = _valid_bbox(e.get("bbox"))
            near = bb is None and len(_title_ctx) >= 2
            if bb is not None:
                cy = 0.5 * (bb[1] + bb[3])
                near = any(
                    (ob := _valid_bbox(o.get("bbox"))) is not None
                    and abs(0.5 * (ob[1] + ob[3]) - cy)
                    <= max(30.0, 3.0 * (bb[3] - bb[1]))
                    for o in _title_ctx)
            if near:
                e["category"] = "title_block"
                e["reason"] = (
                    "Title-block author/checker initials "
                    f"('{e['text']}' with title-block context on "
                    f"sheet); non-geometric.")

    # Phase 15 round 2 context pass C: descriptive prose whose
    # explicit-unit values all duplicate bound dimensions elsewhere
    # on the sheet ('... collar with a 30mm bore, 54mm OD, and
    # 15mm width' beside the spec table binding 30/54/15). The
    # values reconcile at their bound callouts; the sentence is
    # prose. Any value not duplicated keeps it blocking.
    _bound_vals = [float(b["value_mm"]) for b in bound_callouts
                   if isinstance(b.get("value_mm"), (int, float))]
    if _bound_vals:
        for e in entries:
            if e["category"] is not None:
                continue
            if len(re.findall(r"[A-Za-z]{2,}", e["text"])) < 12:
                continue
            _vals = [(float(v), u) for v, u in re.findall(
                r"(\d+(?:\.\d+)?)\s*(mm|in\.?)\b", e["text"],
                re.IGNORECASE)]
            if not _vals or re.search(r"[Ø⌀∅φ]\s*\d|±\s*\d",
                                      e["text"]):
                continue
            if all(any(abs(_value_mm(v, normalize_unit(u)) - bv)
                       <= 0.1 for bv in _bound_vals)
                   for v, u in _vals):
                e["category"] = "prose_note"
                e["reason"] = (
                    "Descriptive prose; its stated values duplicate "
                    "bound dimensions elsewhere on the sheet and "
                    "reconcile there.")

    # Safety: a protected dimension-shaped callout (explicit unit, Ø/R,
    # fit, tolerance) sitting inside a spatially-detected dense
    # spec-table grid must not be silently bound as a drawing dimension
    # either — inside a table it is a spec/variant value, and binding
    # it would let a coincidental value match reconcile it away.
    # Demote to unclassified (blocking). Ranges/lists/bare spec values
    # keep their spec_table_cell classification above. (An excluded
    # dense_table *box* is segmenter-detected table evidence and keeps
    # its existing honoured behaviour in the spatial pass above.)
    # Unambiguous dimension *statements* (nominal±tolerance, thread /
    # hole / angle / fit / quantity / symbolic callouts) are never
    # demoted: stacked dual-unit dimension labels form an aligned
    # grid that mimics a table, and binding these kinds is safe
    # because downstream reconciliation must model or clarify them
    # with the value preserved. Only plain value-shaped bindings
    # (explicit-unit / dual-unit / radius values -- plausible spec
    # cells) demote.
    _demote_exempt = {
        "tolerance_dimension", "tolerance_callout", "thread_callout",
        "hole_callout", "angle_callout", "fit_dimension", "fit_callout",
        "quantity_dimension", "symbolic_dimension",
        "symbolic_table_header", "hex_callout", "places_callout",
        "chamfer_callout", "depth_callout", "stock_callout",
        "fit_fragment", "pattern_callout", "pcd_dimension",
        "fraction_dimension", "limit_dimension",
        "keyway_callout", "groove_callout",
    }
    for i, e in enumerate(entries):
        if e["bound"] is None or not _PROTECTED_DIM.search(e["text"]):
            continue
        if e["bound"].get("kind") in _demote_exempt:
            continue
        if i not in table_cells:
            continue
        e["category"] = None
        e["reason"] = None
        e["bound"] = None
        for k, rec in enumerate(bound_callouts):
            if rec.get("text") == e["text"] and rec.get("bbox") == e["bbox"]:
                del bound_callouts[k]
                break

    non_geo: List[Dict[str, Any]] = []
    unclassified: List[Dict[str, Any]] = []
    for e in entries:
        if e["category"] is not None:
            non_geo.append({
                "text": e.get("orig") or e["text"],
                "category": e["category"],
                "reason": e["reason"], "bbox": e["bbox"],
            })
        else:
            # Bare single letters/numbers near edges might be datum/item
            # balloons or unparsed dims — when in doubt, BLOCK VERIFIED
            # (do not silently ignore)!
            unclassified.append({
                "text": e.get("orig") or e["text"],
                "reason": "Could not classify as dimensional or known non-geometric annotation.",
                "bbox": e["bbox"],
            })

    result: Dict[str, Any] = {
        "non_geometric_callouts": non_geo,
        "unclassified_callouts": unclassified,
    }
    if bound_callouts:
        result["bound_callouts"] = bound_callouts
    return result
