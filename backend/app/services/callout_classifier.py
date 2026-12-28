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


def _classify_bound_single(txt: str, primary_unit: str | None,
                           tol_table_context: bool) -> Dict[str, Any] | None:
    """Bound-dimension / Phase-12 non-geometric classification for one
    callout string, or None to fall through to existing rules."""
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
    if len(txt) >= 5 and _DIGIT_LED_CODE.match(txt) \
            and not re.fullmatch(r"\d+[A-Za-z]\d{1,2}", txt):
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
    return _classify_descriptor_callout(txt, primary_unit)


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
    "screw", "screws", "set", "locking", "hex", "socket", "head",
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
    r"(?:\s+([A-Za-z][A-Za-z ]*))?$", re.IGNORECASE)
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
    r"(?:\s+([A-Za-z][A-Za-z ]*))?$", re.IGNORECASE)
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
    if m and (m.group(1) or m.group(5) or _descriptor_ok(m.group(6))) \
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
            entries.append({"text": txt, "bbox": bbox,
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

    # Safety: a protected dimension-shaped callout (explicit unit, Ø/R,
    # fit, tolerance) sitting inside a spatially-detected dense
    # spec-table grid must not be silently bound as a drawing dimension
    # either — inside a table it is a spec/variant value, and binding
    # it would let a coincidental value match reconcile it away.
    # Demote to unclassified (blocking). Ranges/lists/bare spec values
    # keep their spec_table_cell classification above. (An excluded
    # dense_table *box* is segmenter-detected table evidence and keeps
    # its existing honoured behaviour in the spatial pass above.)
    for i, e in enumerate(entries):
        if e["bound"] is None or not _PROTECTED_DIM.search(e["text"]):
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
                "text": e["text"], "category": e["category"],
                "reason": e["reason"], "bbox": e["bbox"],
            })
        else:
            # Bare single letters/numbers near edges might be datum/item
            # balloons or unparsed dims — when in doubt, BLOCK VERIFIED
            # (do not silently ignore)!
            unclassified.append({
                "text": e["text"],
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
