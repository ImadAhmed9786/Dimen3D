"""Phase 11: generic inch / mm / dual-unit context detection.

Motivation: held-out sheets were silently bound as mm when they were inch
(catalog inch pages, ASME sheets), and dual-dimensioned sheets
(``50.8 [2.00]``) had no primary/secondary unit model at all.

Phase 12: dual-unit dimensions split across tokens (stacked
``10.99`` over ``.433``, adjacent ``8.0mm`` / ``0.31in``, bracketed
``2.00 [50.8]``) are validated as ONE dimension by
``validate_dual_pair`` / ``parse_dual_dimension`` /
``bind_dual_unit_pairs``: the 25.4 ratio must agree within the rounding
implied by the printed decimal places, the primary side follows the
sheet unit context, and the secondary is recorded, never dropped.

Contract (never silently assume):
  - ``detect_unit_context(texts, dims)`` returns the drawing's primary unit
    only when the evidence is strong and not contradicted. Otherwise
    ``unit`` is ``None`` and a structured ``clarification`` payload is
    attached for the engineer-confirmation flow.
  - Value-range heuristics are weak evidence only: on their own they can
    never cross the acceptance threshold.
  - ``convert_dim`` converts with explicit provenance and refuses to guess
    when the source unit is unknown.

No vendor/filename hacks: only universal drafting conventions (title-block
declarations, dual-dimension brackets, inch fractions, unit suffixes,
thread standards, general-tolerance blocks).
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

MM_PER_INCH = 25.4
CONFIDENCE_THRESHOLD = 0.75
_MIN_WINNER_SCORE = 0.9

_UNIT_ALIASES = {
    "mm": "mm", "millimeter": "mm", "millimeters": "mm",
    "millimetre": "mm", "millimetres": "mm", "metric": "mm",
    "in": "in", "inch": "in", "inches": "in", '"': "in", "″": "in",
}

# Per-kind score caps (per unit side) so a flooded catalog table or a
# navigation strip ("inch / mm") cannot outvote a real declaration.
_CAPS = {
    "declaration": 4.0,
    "dual_dimension": 4.0,
    # Stacked-pair print order (first/top token): corroborating primary
    # evidence only -- some vendors print the conversion first, so it
    # never overrides an explicit declaration (see acceptance below).
    "dual_order": 2.0,
    # Bracketed/secondary side of a dual pair: recorded as dual
    # evidence with ZERO primary score. Counting it as primary
    # evidence made every dual sheet look "conflicting".
    "dual_secondary": 0.0,
    "suffix": 1.8,
    "fraction": 1.4,
    "thread": 1.6,
    "tolerance_block": 0.8,
    "standalone_token": 0.3,
    "decimal_comma": 1.8,
    "standard_reference": 0.3,
    "value_range": 0.25,
}

_UNIT_WORD = r"(inches|inch|millimetres?|millimeters?|mm)"
_DECLARATION_RES = [
    re.compile(r"\b(?:all\s+)?dimensions?\s+(?:are\s+)?(?:given\s+)?in\s+" + _UNIT_WORD + r"\b", re.I),
    re.compile(r"\bunits?\s*(?:are\s+|:|=)?\s*" + _UNIT_WORD + r"\b", re.I),
    re.compile(r"\bdimensions?\s*\(\s*" + _UNIT_WORD + r"\s*\)", re.I),
    re.compile(r"\b(?:dims?|dimensions?)\s*[:\-]\s*" + _UNIT_WORD + r"\b", re.I),
    re.compile(r"\ball\s+dims?\s+(?:in\s+)?" + _UNIT_WORD + r"\b", re.I),
    # NOTE: a bare bracketed unit ("[MM]") is NOT a primary declaration:
    # in "ALL DIMENSIONS ARE IN INCHES [MM]" the bracket names the
    # SECONDARY (dual) unit. It is handled as dual evidence below.
]

# Secondary-unit declarations: "DUAL DIMENSIONS ARE IN MILLIMETERS",
# "DIMENSIONS ARE IN INCHES [MM]" (bracketed unit after a declaration).
_DUAL_DECLARATION_RES = [
    re.compile(r"\bdual\s+dimensions?\s+(?:are\s+)?(?:given\s+)?in\s+" + _UNIT_WORD + r"\b", re.I),
    re.compile(r"\bdimensions?\s+(?:are\s+)?(?:given\s+)?in\s+(?:inches|inch|millimetres?|millimeters?|mm)\s*[\[\(]\s*" + _UNIT_WORD + r"\s*[\]\)]", re.I),
    re.compile(r"\bsecondary\s+(?:dimensions?\s+)?(?:are\s+)?in\s+" + _UNIT_WORD + r"\b", re.I),
]

_NUM = r"(?:\d+(?:\.\d+)?|\.\d+)"
# Dual dimensions: 50.8 [2.00] / 2.00 [50.8] / 50.8 (2.00), optional suffixes.
_DUAL_RE = re.compile(
    r"(?<![\d.])(" + _NUM + r")\s*(mm|in\.?|inch(?:es)?|\")?\s*"
    r"[\[\(]\s*[Ø⌀∅]?\s*(" + _NUM + r")\s*(mm|in\.?|inch(?:es)?|\")?\s*[\]\)]",
    re.I,
)
# Suffix must be on the same line as its value: "38.9\ninch" is a
# section number followed by a heading, not a 38.9-inch dimension.
_SUFFIX_MM_RE = re.compile(r"(?<![\d.])" + _NUM + r"[ \t]*(?:mm|MM|(?i:millimetres?|millimeters?))\b")
# number + inch mark / IN / inch(es); not "1 in 10" (ratio prose).
_SUFFIX_IN_RE = re.compile(
    r"(?<![\d.])" + _NUM + r"[ \t]*(?:\"|″|in\.|IN\.|inch(?:es)?\b|INCH(?:ES)?\b|IN\b|in\b(?!\s+\d))",
)
_FRACTION_RE = re.compile(
    r"(?<![\d/.:])(\d{1,2})?\s*[- ]\s*(\d{1,2})\s*/\s*(\d{1,3})(?![\d/])"
    r"|(?<![\d/.:])(\d{1,2})\s*/\s*(\d{1,3})(?![\d/])"
)
_THREAD_IN_RE = re.compile(r"\b(?:UNC|UNF|UNEF|NPT|NPS|UNJC|UNJF)\b")
_THREAD_MM_RE = re.compile(r"\bM\d+(?:\.\d+)?\s*[x×]\s*\d+(?:\.\d+)?\b")
_STANDALONE_RE = re.compile(r"\b(INCH(?:ES)?|MM|METRIC)\b")
_FRACTION_DENOMS = {2, 4, 8, 16, 32, 64}

_VULGAR = {"½": "1/2", "¼": "1/4", "¾": "3/4", "⅛": "1/8", "⅜": "3/8",
           "⅝": "5/8", "⅞": "7/8", "⅓": "1/3", "⅔": "2/3"}


def normalize_unit(unit: Optional[str]) -> Optional[str]:
    if unit is None:
        return None
    return _UNIT_ALIASES.get(str(unit).strip().lower().rstrip("."))


def _normalize_text(text: str) -> str:
    t = str(text)
    for k, v in _VULGAR.items():
        t = t.replace(k, " " + v)
    t = t.replace("″", '"').replace("”", '"').replace(" ", " ")
    return t


def _coerce_texts(texts: Any) -> List[str]:
    if texts is None:
        return []
    if isinstance(texts, str):
        return [texts]
    out: List[str] = []
    for item in texts:  # type: ignore[union-attr]
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            for key in ("text", "raw_text", "label", "value"):
                if isinstance(item.get(key), str):
                    out.append(item[key])
                    break
        elif item is not None:
            out.append(str(item))
    return out


def _coerce_dims(dims: Any) -> Tuple[List[float], List[str]]:
    """Return (numeric values, raw strings) from flexible dim inputs."""
    values: List[float] = []
    raws: List[str] = []
    if dims is None:
        return values, raws
    if isinstance(dims, (int, float, str)):
        dims = [dims]
    for d in dims:  # type: ignore[union-attr]
        if isinstance(d, (int, float)) and not isinstance(d, bool):
            if math.isfinite(float(d)):
                values.append(float(d))
        elif isinstance(d, str):
            raws.append(d)
            v = parse_dim_value(d)
            if v is not None:
                values.append(v)
        elif isinstance(d, dict):
            for key in ("raw_text", "text", "label"):
                if isinstance(d.get(key), str):
                    raws.append(d[key])
                    break
            for key in ("value_raw", "value", "value_mm"):
                v = d.get(key)
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    values.append(float(v))
                    break
                if isinstance(v, str):
                    pv = parse_dim_value(v)
                    if pv is not None:
                        values.append(pv)
                    break
    return values, raws


def parse_dim_value(raw: Any) -> Optional[float]:
    """Parse a dimension string: decimals, leading-dot, mixed fractions
    (``3-1/4``, ``3 1/4``), plain fractions, decimal commas, suffixes.
    Returns the bare numeric value in whatever unit the string carries,
    or None if unparseable. Dual strings return the primary value."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw) if math.isfinite(float(raw)) else None
    if not isinstance(raw, str):
        return None
    s = _normalize_text(raw).strip()
    # Strip dual secondary: keep primary.
    s = re.sub(r"[\[\(].*?[\]\)]\s*$", "", s).strip()
    s = re.sub(r"^(?:[⌀ØøRr]|THRU|TYP\.?)\s*", "", s)
    s = re.sub(r"\s*(?:mm|in\.?|inch(?:es)?|\")\s*$", "", s, flags=re.I)
    m = re.fullmatch(r"(\d+)\s*[- ]\s*(\d+)\s*/\s*(\d+)", s)
    if m:
        whole, num, den = (int(g) for g in m.groups())
        return whole + num / den if den else None
    m = re.fullmatch(r"(\d+)\s*/\s*(\d+)", s)
    if m:
        num, den = int(m.group(1)), int(m.group(2))
        return num / den if den else None
    if re.fullmatch(r"\d+,\d{1,3}", s):  # decimal comma, e.g. 14,0
        s = s.replace(",", ".")
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def convert_dim(value: Any, from_unit: Optional[str],
                to_unit: str = "mm") -> Dict[str, Any]:
    """Convert one dimension, with provenance. Refuses unknown units:
    a silent mm assumption is exactly the failure this module exists for."""
    src = normalize_unit(from_unit)
    dst = normalize_unit(to_unit)
    if src is None:
        raise ValueError(
            f"unknown source unit {from_unit!r}: refusing to assume; "
            "resolve unit context / ask for clarification first")
    if dst is None:
        raise ValueError(f"unknown target unit {to_unit!r}")
    parsed = parse_dim_value(value)
    if parsed is None:
        raise ValueError(f"unparseable dimension value {value!r}")
    factor = 1.0
    if src == "in" and dst == "mm":
        factor = MM_PER_INCH
    elif src == "mm" and dst == "in":
        factor = 1.0 / MM_PER_INCH
    converted = parsed * factor
    return {
        "value": converted,
        "value_mm": converted if dst == "mm" else parsed if src == "mm" else parsed * MM_PER_INCH,
        "original_value": parsed,
        "original_text": value if isinstance(value, str) else None,
        "from_unit": src,
        "to_unit": dst,
        "factor": factor,
        "provenance": (f"{parsed:g} {src} x {factor:g} = {converted:g} {dst}"
                       if factor != 1.0 else f"{parsed:g} {src} (no conversion)"),
    }


def build_clarification(context: Dict[str, Any]) -> Dict[str, Any]:
    """Structured engineer-clarification payload for an ambiguous context."""
    scores = context.get("scores") or {}
    reason = context.get("reason") or "unit evidence is weak or conflicting"
    return {
        "type": "unit_clarification",
        "blocking": True,
        "question": ("Drawing units could not be determined reliably "
                     f"({reason}). Are the dimensions in millimetres or inches?"),
        "options": [
            {"unit": "mm", "label": "Millimetres (mm)", "factor_to_mm": 1.0},
            {"unit": "in", "label": "Inches (in)", "factor_to_mm": MM_PER_INCH},
        ],
        "confidence": context.get("confidence", 0.0),
        "scores": scores,
        "dual": bool(context.get("dual")),
        "evidence": context.get("evidence", []),
    }


class _Evidence:
    def __init__(self) -> None:
        self.items: List[Dict[str, Any]] = []
        self._kind_totals: Dict[Tuple[str, str], float] = {}

    def add(self, kind: str, unit: Optional[str], weight: float,
            text: str, detail: str = "", record_zero: bool = False) -> None:
        if unit is not None:
            key = (kind, unit)
            used = self._kind_totals.get(key, 0.0)
            weight = min(weight, max(0.0, _CAPS.get(kind, weight) - used))
            if weight <= 0 and not record_zero:
                return
            weight = max(weight, 0.0)
            self._kind_totals[key] = used + weight
        self.items.append({"kind": kind, "unit": unit, "weight": round(weight, 3),
                           "text": text.strip()[:120], "detail": detail})

    def scores(self) -> Dict[str, float]:
        s = {"mm": 0.0, "in": 0.0}
        for it in self.items:
            if it["unit"] in s:
                s[it["unit"]] += it["weight"]
        return {k: round(v, 3) for k, v in s.items()}


def _decimals(s: str) -> int:
    return len(s.split(".", 1)[1]) if "." in s else 0


def _dual_primary(a_s: str, a_unit: Optional[str],
                  b_s: str, b_unit: Optional[str]) -> Optional[Tuple[str, str, float]]:
    """Validate a dual pair; return (primary, secondary, ratio) or None.
    The pair must agree at 25.4 within the rounding implied by the
    printed decimal places. Integer/integer brackets (``50 [2]``) never
    validate: they are as often counts/refs as coarse dual dims."""
    a, b = float(a_s), float(b_s)
    if a <= 0 or b <= 0:
        return None
    if "." not in a_s and "." not in b_s and not (a_unit and b_unit):
        return None
    if a_unit and b_unit and a_unit != b_unit:
        mm_s, in_s = (a_s, b_s) if a_unit == "mm" else (b_s, a_s)
        mm_val = a if a_unit == "mm" else b
        in_val = b if a_unit == "mm" else a
        # Allowed disagreement in mm from rounding of both printed values.
        tol_mm = (0.5 * 10 ** -_decimals(mm_s)
                  + MM_PER_INCH * 0.5 * 10 ** -_decimals(in_s) + 1e-9)
        if abs(mm_val - in_val * MM_PER_INCH) <= tol_mm:
            return a_unit, b_unit, a / b
        return None
    tol_mm = (0.5 * 10 ** -_decimals(a_s)
              + MM_PER_INCH * 0.5 * 10 ** -_decimals(b_s) + 1e-9)
    if abs(a - b * MM_PER_INCH) <= tol_mm:
        return "mm", "in", a / b
    tol_mm_rev = (MM_PER_INCH * 0.5 * 10 ** -_decimals(a_s)
                  + 0.5 * 10 ** -_decimals(b_s) + 1e-9)
    if abs(b - a * MM_PER_INCH) <= tol_mm_rev:
        return "in", "mm", a / b
    return None


# ---------------------------------------------------------------------------
# Phase 12 — dual-unit dimension binding.
#
# A dual dimension prints the same length twice: bracketed
# (``2.00 [50.8]``), stacked (mm token above inch token, or the reverse),
# or as adjacent explicit-suffix tokens (``8.0mm`` / ``0.31in``). Text
# extraction splits stacked/adjacent forms into separate tokens, which
# previously landed in `unclassified` and blocked VERIFIED even though
# the pair fully determines the dimension. Binding requires ALL of:
#   * both tokens parse as plain dimension values (optional Ø/R/qty
#     prefix, optional explicit unit suffix, optional brackets);
#   * the 25.4 ratio agrees within the rounding implied by the printed
#     decimal places (secondary validated, not assumed);
#   * for token pairs, spatial adjacency (stacked or side-by-side) —
#     a coincidental ratio elsewhere on the sheet never binds.
# The primary side follows the sheet unit context when known; the
# bracketed side is secondary by drafting convention; otherwise the
# first/top token is primary. ``value_mm`` is taken from the primary
# side, so a wrong primary guess is still within rounding of the
# validated secondary — and both printed values are recorded.
# ---------------------------------------------------------------------------

_DIM_TOKEN_RE = re.compile(
    r"^\s*(?P<qty>\d+\s*[xX×]\s*)?(?P<br1>[\[\(])?\s*(?P<sym>[Ø⌀∅Rr]\s*)?"
    r"(?P<br2>[\[\(])?\s*(?P<num>\d+(?:[.,]\d+)?|\.\d+)"
    r"\s*(?P<unit>mm|millimetres?|millimeters?|inch(?:es)?|in\.?|\")?"
    r"\s*(?P<brc>[\]\)])?\s*$",
    re.I,
)


def parse_dimension_token(text: Any) -> Optional[Dict[str, Any]]:
    """Parse one plain dimension token: ``10.99``, ``.433``, ``8.0mm``,
    ``0.31in``, ``[50.8]``, ``Ø12.7``, ``2X .165``. Returns
    {text, value, value_text, decimals, unit|None, bracketed, symbol,
    quantity} or None when the text is not a plain dimension token."""
    if not isinstance(text, str):
        return None
    m = _DIM_TOKEN_RE.match(_normalize_text(text).strip())
    if not m:
        return None
    num_s = m.group("num")
    if "," in num_s:
        # Decimal comma (European drafting: [139,7] = 139.7).
        # A comma followed by exactly three digits after a
        # non-zero integer part is ambiguous with a thousands
        # separator (1,000) and never parses as a dimension.
        _int, _frac = num_s.split(",", 1)
        if len(_frac) == 3 and _int not in ("0", "00"):
            return None
        num_s = _int + "." + _frac
    qty = None
    if m.group("qty"):
        qty = int(re.match(r"\d+", m.group("qty")).group(0))  # type: ignore[union-attr]
    return {
        "text": text.strip(),
        "value": float(num_s),
        "value_text": num_s,
        "decimals": _decimals(num_s),
        "leading_dot": num_s.startswith("."),
        "unit": normalize_unit(m.group("unit")) if m.group("unit") else None,
        "bracketed": bool((m.group("br1") or m.group("br2")) and m.group("brc")),
        "symbol": (m.group("sym") or "").strip() or None,
        "quantity": qty,
    }


def validate_dual_pair(a_text: Any, b_text: Any,
                       primary_unit: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Validate two tokens as one dual-unit dimension.

    Returns a bound-dimension dict {primary_text, primary_value,
    primary_unit, secondary_text, secondary_value, secondary_unit,
    value_mm, ratio, rounding_error_mm, primary_source} or None when
    the pair does not validate (ratio != 25.4 within printed rounding,
    same explicit unit on both sides, integer/integer without explicit
    units, non-positive, or unparseable)."""
    a = parse_dimension_token(a_text)
    b = parse_dimension_token(b_text)
    if a is None or b is None:
        return None
    if a["unit"] and b["unit"] and a["unit"] == b["unit"]:
        return None
    # Symbol/quantity must agree when both present (Ø pair, 2X pair);
    # a lone symbol on one side still binds (extraction often drops it).
    if a["symbol"] and b["symbol"] and a["symbol"].upper() != b["symbol"].upper():
        return None
    res = _dual_primary(a["value_text"], a["unit"], b["value_text"], b["unit"])
    if res is None:
        return None
    a_unit, b_unit = res[0], res[1]
    # _dual_primary returns (a-side unit, b-side unit) in every branch:
    # explicit units keep their sides; bare pairs resolve by ratio.
    want = normalize_unit(primary_unit)
    if want in ("mm", "in"):
        primary_is_a = a_unit == want
        source = "sheet_unit_context"
    elif a["bracketed"] != b["bracketed"]:
        primary_is_a = not a["bracketed"]  # bracketed side is secondary
        source = "bracket_convention"
    else:
        primary_is_a = True
        source = "first_token"
    prim, sec = (a, b) if primary_is_a else (b, a)
    prim_unit, sec_unit = (a_unit, b_unit) if primary_is_a else (b_unit, a_unit)
    mm_val = a["value"] if a_unit == "mm" else b["value"]
    in_val = b["value"] if a_unit == "mm" else a["value"]
    return {
        "kind": "dual_unit_dimension",
        "primary_text": prim["text"], "primary_value": prim["value"],
        "primary_unit": prim_unit,
        "secondary_text": sec["text"], "secondary_value": sec["value"],
        "secondary_unit": sec_unit,
        "value_mm": prim["value"] * (MM_PER_INCH if prim_unit == "in" else 1.0),
        "ratio": mm_val / in_val if in_val else None,
        "rounding_error_mm": abs(mm_val - in_val * MM_PER_INCH),
        "primary_source": source,
        "symbol": a["symbol"] or b["symbol"],
        "quantity": a["quantity"] or b["quantity"],
    }


_DUAL_STRING_RE = re.compile(
    r"^\s*(?P<qty>\d+\s*[xX×]\s*)?(?P<sym>[Ø⌀∅Rr]\s*)?"
    r"(?P<a>\d+(?:[.,]\d+)?|\.\d+)\s*(?P<au>mm|inch(?:es)?|in\.?|\")?"
    r"\s*(?:[\[\(]\s*(?P<bsym>[Ø⌀∅]\s*)?(?P<b>\d+(?:[.,]\d+)?|\.\d+)\s*(?P<bu>mm|inch(?:es)?|in\.?|\")?\s*[\]\)]"
    r"|(?P<b2>\d+(?:[.,]\d+)?|\.\d+)\s*(?P<bu2>mm|inch(?:es)?|in\.?|\"))\s*$",
    re.I,
)


def parse_dual_dimension(text: Any,
                         primary_unit: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Parse a single-string dual dimension: ``50.8 [2.00]``,
    ``2.00 (50.8)``, ``8.0mm 0.31in``, ``0.31in [8.0mm]``. The
    unbracketed adjacent form requires explicit suffixes on BOTH sides
    (two bare numbers in one string are as often two merged dims).
    Returns the validate_dual_pair dict plus ``text``, or None."""
    if not isinstance(text, str):
        return None
    m = _DUAL_STRING_RE.match(_normalize_text(text).strip())
    if not m:
        return None
    prefix = (m.group("qty") or "") + (m.group("sym") or "")
    a_tok = prefix + m.group("a") + (m.group("au") or "")
    if m.group("b") is not None:
        b_tok = "[" + (m.group("bsym") or "") + m.group("b") + (m.group("bu") or "") + "]"
    else:
        if not m.group("au"):
            return None  # adjacent bare+bare: not evidence of duality
        b_tok = m.group("b2") + (m.group("bu2") or "")
    bound = validate_dual_pair(a_tok, b_tok, primary_unit=primary_unit)
    if bound is not None:
        bound["text"] = text.strip()
    return bound


def _valid_bbox4(bbox: Any) -> Optional[List[float]]:
    try:
        if bbox is None or len(bbox) != 4:
            return None
        vals = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    return vals if vals[2] >= vals[0] and vals[3] >= vals[1] else None


def _tokens_adjacent(ba: List[float], bb: List[float]) -> bool:
    """Stacked (centre-aligned, small vertical gap) or side-by-side
    (baseline-aligned, small horizontal gap) dimension tokens.
    Tolerances are in page points and scale-free enough for the
    8-18pt dimension text these sheets use; rotated labels (tall
    bboxes) stack with a horizontal offset, hence the centre slack."""
    acx, acy = 0.5 * (ba[0] + ba[2]), 0.5 * (ba[1] + ba[3])
    bcx, bcy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
    aw, ah = ba[2] - ba[0], max(ba[3] - ba[1], 1.0)
    bw, bh = bb[2] - bb[0], max(bb[3] - bb[1], 1.0)
    x_overlap = min(ba[2], bb[2]) - max(ba[0], bb[0])
    y_overlap = min(ba[3], bb[3]) - max(ba[1], bb[1])
    v_gap = max(ba[1], bb[1]) - min(ba[3], bb[3])   # <0 when overlapping
    h_gap = max(ba[0], bb[0]) - min(ba[2], bb[2])
    stacked = (
        (abs(acx - bcx) <= max(14.0, 0.6 * min(aw, bw))
         or x_overlap >= 0.4 * min(aw, bw))
        and -0.9 * min(ah, bh) <= v_gap <= max(16.0, 1.1 * min(ah, bh))
        and abs(acy - bcy) <= max(30.0, 2.0 * min(ah, bh))
    )
    side_by_side = (
        (abs(acy - bcy) <= max(10.0, 0.6 * min(ah, bh))
         or y_overlap >= 0.4 * min(ah, bh))
        and -0.5 * min(aw, bw) <= h_gap <= max(28.0, 1.2 * min(aw, bw))
    )
    return bool(stacked or side_by_side)


tokens_adjacent = _tokens_adjacent  # public alias for classifier pair passes


def bind_dual_unit_pairs(entries: Sequence[Dict[str, Any]],
                         primary_unit: Optional[str] = None) -> List[Dict[str, Any]]:
    """Bind adjacent/stacked dual-unit token pairs among callout entries.

    ``entries`` are dicts with ``text`` and ``bbox``. Returns bound
    dicts (validate_dual_pair output) each with ``indexes`` (the two
    entry indexes consumed) and ``texts``. Greedy by smallest rounding
    error; each entry binds at most once. Entries without a bbox never
    pair spatially (single-string forms are parse_dual_dimension's job).
    """
    cands = []
    for i, e in enumerate(entries or []):
        if not isinstance(e, dict):
            continue
        tok = parse_dimension_token(str(e.get("text") or ""))
        bbox = _valid_bbox4(e.get("bbox"))
        if tok is not None and bbox is not None and tok["value"] > 0:
            cands.append((i, e, bbox))
    pairs: List[Tuple[float, int, int, Dict[str, Any]]] = []
    for x in range(len(cands)):
        for y in range(x + 1, len(cands)):
            i, ea, ba = cands[x]
            j, eb, bb = cands[y]
            if not _tokens_adjacent(ba, bb):
                continue
            bound = validate_dual_pair(ea.get("text"), eb.get("text"),
                                       primary_unit=primary_unit)
            if bound is not None:
                pairs.append((bound["rounding_error_mm"], i, j, bound))
    pairs.sort(key=lambda p: p[0])
    used: set[int] = set()
    out: List[Dict[str, Any]] = []
    for _err, i, j, bound in pairs:
        if i in used or j in used:
            continue
        used.update((i, j))
        bound = dict(bound)
        bound["indexes"] = [i, j]
        bound["texts"] = [str(entries[i].get("text") or ""),
                          str(entries[j].get("text") or "")]
        out.append(bound)
    return out


def detect_unit_context(texts: Any = None, dims: Any = None) -> Dict[str, Any]:
    """Detect primary drawing unit from extracted texts and/or dimensions.

    texts: str, or iterable of str / dicts with a text-ish field (title
        block, notes, dimension labels -- per page/sheet, ideally).
    dims: iterable of numbers, dimension strings, or dicts with
        value/value_raw/raw_text fields.

    Returns {unit: 'mm'|'in'|None, confidence, evidence, dual,
    secondary_unit, factor_to_mm, scores, explicit, clarification}.
    unit is None (with clarification) whenever evidence is weak or
    conflicting -- callers must not fall back to a silent mm assumption
    for VERIFIED output.
    """
    text_list = [_normalize_text(t) for t in _coerce_texts(texts)]
    dim_values, dim_raws = _coerce_dims(dims)
    # Dimension strings carry suffix/fraction/dual evidence too.
    corpus = "\n".join(text_list + [_normalize_text(r) for r in dim_raws])
    ev = _Evidence()
    dual = False
    dual_primary: Optional[str] = None
    dual_mismatch = 0
    masked = list(corpus)  # spans consumed by stronger patterns

    def mask(start: int, end: int) -> None:
        for i in range(start, min(end, len(masked))):
            if masked[i] != "\n":
                masked[i] = " "

    # 1. Dual dimensions (validated by the 25.4 ratio).
    for m in _DUAL_RE.finditer(corpus):
        a_u, b_u = normalize_unit(m.group(2)), normalize_unit(m.group(4))
        res = _dual_primary(m.group(1), a_u, m.group(3), b_u)
        if res:
            primary, secondary, ratio = res
            dual = True
            dual_primary = primary
            ev.add("dual_dimension", primary, 2.0, m.group(0),
                   f"primary {primary}, bracket {secondary}, ratio {ratio:.3f}")
            # Bracketed side is the SECONDARY unit by convention: dual
            # evidence, never primary-unit evidence against the sheet.
            ev.add("dual_secondary", secondary, 0.0, m.group(0),
                   "secondary (bracket) unit; not primary evidence",
                   record_zero=True)
            mask(m.start(), m.end())
        elif a_u and b_u and a_u != b_u:
            dual = True
            dual_mismatch += 1
            ev.add("dual_ratio_mismatch", None, 0.0, m.group(0),
                   "bracket pair labelled dual but ratio != 25.4")
            mask(m.start(), m.end())

    # 1b. Stacked dual dimensions split across lines/tokens
    #     ("13.9mm" / "0.55in", "10.99" / ".433" on consecutive
    #     non-blank lines). The second line is the conversion
    #     (secondary) mention: it must not score as primary evidence
    #     or every dual sheet reads as conflicting. Print order is
    #     only corroborating primary evidence (some vendors print
    #     the conversion first), capped and always subordinate to
    #     an explicit declaration. Requires >=2 validated pairs so
    #     a coincidental ratio in a table cannot manufacture a
    #     dual sheet. Paired lines are masked so their explicit
    #     suffixes are not re-counted as single-unit evidence.
    _line_spans: List[Tuple[str, int, int]] = []
    _pos = 0
    for _raw in corpus.splitlines(True):
        if _raw.strip():
            _line_spans.append((_raw.strip(), _pos, _pos + len(_raw)))
        _pos += len(_raw)
    _stacked = []
    for (_a, _as, _ae), (_b, _bs, _be) in zip(_line_spans, _line_spans[1:]):
        _bound = validate_dual_pair(_a, _b)
        if _bound is not None:
            _stacked.append((_a, _b, _bound, (_as, _ae), (_bs, _be)))
    if len(_stacked) >= 2:
        dual = True
        for _a, _b, _bound, _span_a, _span_b in _stacked:
            mask(*_span_a)
            mask(*_span_b)
        for _a, _b, _bound, _span_a, _span_b in _stacked[:6]:
            _ta, _tb = parse_dimension_token(_a), parse_dimension_token(_b)
            _explicit = bool(_ta and _tb and _ta["unit"] and _tb["unit"])
            ev.add("dual_order", _bound["primary_unit"],
                   0.5 if _explicit else 0.25, f"{_a} / {_b}",
                   "stacked dual pair, first/top unit "
                   "(corroborating only; declaration overrides)")
            ev.add("dual_secondary", _bound["secondary_unit"], 0.0,
                   f"{_a} / {_b}",
                   "stacked dual pair, conversion (secondary) unit; "
                   "not primary evidence", record_zero=True)

    # 2a. Secondary-unit declarations first, so "DUAL DIMENSIONS ARE IN
    #     MILLIMETERS" / "...IN INCHES [MM]" never counts as a primary
    #     declaration for the secondary unit.
    declared_secondary: List[str] = []
    for rx in _DUAL_DECLARATION_RES:
        for m in rx.finditer(corpus):
            unit = normalize_unit(m.group(1))
            if unit:
                declared_secondary.append(unit)
                dual = True
                ev.add("dual_declaration", None, 0.0, m.group(0),
                       f"secondary (dual) unit declared: {unit}")
                # Mask only the secondary unit word; a primary
                # declaration in the same phrase must still count.
                mask(m.start(1), m.end(1))
                if "dual" in m.group(0).lower() or "secondary" in m.group(0).lower():
                    mask(m.start(), m.end())

    # 2. Explicit declarations (title block / notes / table headers).
    declared: List[str] = []
    _masked_corpus = "".join(masked)
    for rx in _DECLARATION_RES:
        for m in rx.finditer(_masked_corpus):
            unit = normalize_unit(m.group(1))
            if unit:
                declared.append(unit)
                ev.add("declaration", unit, 2.0, m.group(0),
                       "explicit unit declaration")
                mask(m.start(), m.end())
    rest = "".join(masked)

    # 2b. Dual tolerance blocks ("MM SHEET TOLERANCES:" + "INCH SHEET
    #     TOLERANCES:") prove a dual-unit sheet without naming a
    #     primary; a lone one weakly supports its unit.
    _mm_sheet = bool(re.search(r"\bMM\s+SHEET\b", rest, re.I))
    _in_sheet = bool(re.search(r"\bINCH\s+SHEET\b", rest, re.I))
    if _mm_sheet and _in_sheet:
        dual = True
        ev.add("dual_declaration", None, 0.0, "MM SHEET / INCH SHEET",
               "dual-unit tolerance blocks; primary not named")
    elif _mm_sheet or _in_sheet:
        ev.add("tolerance_block", "mm" if _mm_sheet else "in", 0.6,
               "MM SHEET" if _mm_sheet else "INCH SHEET",
               "single-unit sheet tolerance block")

    # 2c. Bracketed/parenthesised alternates are secondary mentions:
    #     "[0.27in] DEEP", "M6 [1/4-20] CAP SCREW", "1/4in [M6]",
    #     "M6 (1/4in)", "Ø22.9mm (Ø0.90in)". Neither side of an
    #     equivalence callout is sheet-primary evidence, and a lone
    #     bracketed value's suffix must not vote for its unit.
    #     Declarations were already extracted above, so masking here
    #     cannot erase a primary declaration.
    _alt_inner = re.compile(
        r"(?:\bmm\b|\binch(?:es)?\b|\bin\.?\b|\"|\bM\d+(?:\.\d+)?\b"
        r"|\d+/\d+\s*-\s*\d+)", re.I)

    def _mask_alt(m: "re.Match[str]") -> str:
        return " " * len(m.group(0)) if _alt_inner.search(m.group(0)) \
            else m.group(0)

    rest = re.sub(
        r"(?:\bM\d+(?:\.\d+)?(?:\s*[xX×]\s*\d+(?:\.\d+)?)?"
        r"|\b\d+/\d+\s*(?:in\.?|inch(?:es)?|\")?"
        r"|\b" + _NUM + r"\s*(?:mm|in\.?|inch(?:es)?|\"))"
        r"\s*[\[\(][^\]\)]{0,32}[\]\)]",
        _mask_alt, rest, flags=re.I)
    rest = re.sub(r"\[[^\]]{0,32}\]", _mask_alt, rest)
    rest = re.sub(r"\([^)]{0,32}\)", _mask_alt, rest)

    # 2d. Decimal-comma dimension labels (120,6 / 9,3 / \u00d812,5)
    #     are a metric drafting convention; inch sheets print a
    #     decimal point. Two or more such labels are strong mm
    #     evidence (a lone comma could be a list separator).
    _comma_labels = re.findall(
        r"(?<![\d.,])\d+,\d{1,3}(?![\d.,])", rest)
    if len(_comma_labels) >= 2:
        for _lab in _comma_labels[:6]:
            ev.add("decimal_comma", "mm", 0.6, _lab,
                   "decimal-comma dimension label (metric convention)")

    # 3. Unit suffixes on values.
    for m in _SUFFIX_MM_RE.finditer(rest):
        ev.add("suffix", "mm", 0.9, m.group(0), "mm suffix")
    for m in _SUFFIX_IN_RE.finditer(rest):
        ev.add("suffix", "in", 0.9, m.group(0), "inch suffix/mark")

    # 4. Inch fractions (power-of-two denominators; 5/16-18 UNC included).
    for m in _FRACTION_RE.finditer(rest):
        if m.group(5) is not None:
            num, den = int(m.group(4)), int(m.group(5))
        else:
            num, den = int(m.group(2)), int(m.group(3))
        if den == 0 or num >= den or num == 0:
            continue
        # Exclude dates / page refs trailing a year or another slash part.
        tail = rest[m.end():m.end() + 6]
        if re.match(r"\s*/\s*\d{2,4}\b", tail):
            continue
        if den in _FRACTION_DENOMS:
            ev.add("fraction", "in", 0.7, m.group(0),
                   "inch-style fraction (power-of-two denominator)")
        else:
            ev.add("fraction", "in", 0.15, m.group(0),
                   "non-power-of-two fraction (weak)")

    # 5. Thread standards.
    for m in _THREAD_IN_RE.finditer(rest):
        ev.add("thread", "in", 0.8, m.group(0), "inch thread standard")
    for m in _THREAD_MM_RE.finditer(rest):
        ev.add("thread", "mm", 0.6, m.group(0), "metric thread (M x pitch)")

    # 6. General-tolerance block style: FRACTIONS/DECIMAL/ANGLES (ASME)
    #    vs ISO 2768 (metric). Weak-medium, never decisive alone.
    up = rest.upper()
    if "FRACTIONS" in up and "DECIMAL" in up and "ANGLES" in up:
        ev.add("tolerance_block", "in", 0.7, "FRACTIONS / DECIMAL / ANGLES",
               "ASME-style general tolerance block")
    if re.search(r"\bISO\s*2768\b", up):
        ev.add("tolerance_block", "mm", 0.7, "ISO 2768",
               "metric general tolerance standard")
    if re.search(r"\bASME\s*Y14\.5\b|\bY14\.5\b", up):
        ev.add("standard_reference", "in", 0.2, "ASME Y14.5",
               "US drafting standard (weak; metric ASME exists)")

    # 7. Standalone INCH/MM/METRIC tokens (nav strips, headings): weak,
    #    capped, and only counted when not already part of a declaration.
    for m in _STANDALONE_RE.finditer(rest):
        unit = normalize_unit(m.group(1))
        if unit:
            ev.add("standalone_token", unit, 0.3, m.group(0),
                   "standalone unit token")

    # 8. Value-range heuristic: WEAK ONLY (capped at 0.25; alone it
    #    reaches confidence ~0.33, far below threshold).
    vals = [v for v in dim_values if v > 0]
    if len(vals) >= 3:
        svals = sorted(vals)
        median = svals[len(svals) // 2]
        if max(vals) <= 20 and median <= 8:
            ev.add("value_range", "in", 0.2, f"dims median={median:g} max={max(vals):g}",
                   "small values consistent with inches (weak)")
        elif median >= 10 or max(vals) >= 60:
            ev.add("value_range", "mm", 0.2, f"dims median={median:g} max={max(vals):g}",
                   "large values consistent with mm (weak)")

    scores = ev.scores()
    winner = max(scores, key=lambda u: scores[u])
    loser = "in" if winner == "mm" else "mm"
    w, l = scores[winner], scores[loser]
    if w <= 0:
        confidence = 0.0
    else:
        confidence = (1.0 - math.exp(-1.6 * w)) * (w / (w + l))
    if dual_mismatch:
        confidence *= 0.7

    explicit = bool(declared) or dual
    accepted = (w >= _MIN_WINNER_SCORE and confidence >= CONFIDENCE_THRESHOLD
                and w > 1.5 * l)
    # Explicit primary declaration resolves: a lone declared unit
    # (secondary/dual declarations already separated above) wins
    # over secondary mentions and print-order evidence, which on a
    # dual sheet otherwise dilute confidence below threshold.
    # Conflicting primary declarations (mixed-unit document) and a
    # gross contradiction (opposing primary evidence ahead by >=4)
    # still need clarification.
    declared_set = set(declared)
    declared_unit = declared[0] if len(declared_set) == 1 else None
    if declared_unit is not None:
        other = "in" if declared_unit == "mm" else "mm"
        if scores[other] - scores[declared_unit] < 4.0:
            accepted = True
            winner, loser = declared_unit, other
            w, l = scores[winner], scores[loser]
            confidence = max(confidence, 0.92)
    elif dual and w >= 4.0 and w - l >= 2.5 and w > 1.5 * l \
            and not dual_mismatch:
        # Dual sheet with a clear primary margin: residual opposing
        # evidence is isolated alternate-unit callouts (e.g. an
        # inch hex size on a metric sheet), not a second primary.
        accepted = True
        confidence = max(confidence, 0.8)
    if accepted:
        unit: Optional[str] = winner
        if declared_unit == winner:
            reason = (f"explicit primary declaration: {winner} "
                      f"(evidence {w:g} vs {loser} {l:g}; secondary/dual "
                      f"mentions do not override)")
        else:
            reason = f"{winner} evidence {w:g} vs {loser} {l:g}"
    else:
        unit = None
        if dual_mismatch and w <= 0:
            reason = "dual-dimension bracket pair(s) with ratio != 25.4"
        elif w <= 0:
            reason = "no unit evidence found"
        elif set(declared) == {"mm", "in"}:
            reason = ("conflicting mm and inch declarations "
                      "(mixed-unit document? detect per page/sheet)")
        elif l > 0 and w <= 1.5 * l:
            reason = f"conflicting evidence (mm {scores['mm']:g} vs in {scores['in']:g})"
        else:
            reason = f"only weak evidence ({winner} score {w:g})"

    secondary = None
    if dual and unit is not None:
        secondary = "in" if unit == "mm" else "mm"
    elif dual and dual_primary is not None:
        secondary = "in" if dual_primary == "mm" else "mm"
    elif declared_secondary:
        secondary = declared_secondary[0]
    explicit = explicit or bool(declared_secondary)

    result: Dict[str, Any] = {
        "unit": unit,
        "confidence": round(min(confidence, 0.999), 3),
        "evidence": ev.items,
        "dual": dual,
        "secondary_unit": secondary,
        "factor_to_mm": (MM_PER_INCH if unit == "in" else 1.0) if unit else None,
        "scores": scores,
        "explicit": explicit,
        "reason": reason,
        "clarification": None,
    }
    if unit is None:
        result["clarification"] = build_clarification(result)
    return result
