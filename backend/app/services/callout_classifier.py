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
# Held-out catalog sheets (Misumi/SMC style) flood `unclassified` with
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
    # Ordering-instruction / selection-range fragments (Misumi style):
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
# Phase 10 view segmentation stopped excluding Misumi-style catalog charts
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
) -> Dict[str, Any]:
    """Classify every non-parsed text element into `non_geometric_callouts` vs `unclassified_callouts`.

    Anything unclassifiable lands in `unclassified_callouts` and BLOCKS `VERIFIED`!

    Phase 11: `excluded_boxes` is now honoured (it was accepted but
    ignored) — unclassified text inside a dense-table / revision / BOM /
    title / general-notes box is recorded under that category, and dense
    aligned table grids are detected from callout positions. Protected
    dimensional callouts stay blocking in both paths (dense-table boxes
    excepted: their cells bind via variant selection).
    """
    entries: List[Dict[str, Any]] = []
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
            # Phase 9/11: datasheet prose / compliance / marketing /
            # spec-table / catalog metadata. Dimensional tokens return
            # None here and stay unclassified (blocking).
            prose = _classify_datasheet_prose(txt)
            if prose is not None:
                matched_cat, matched_reason = prose
        entries.append({
            "text": txt, "bbox": bbox,
            "category": matched_cat, "reason": matched_reason,
        })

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

    return {
        "non_geometric_callouts": non_geo,
        "unclassified_callouts": unclassified,
    }
