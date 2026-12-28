"""Phase 11: generic inch / mm / dual-unit context detection.

Motivation: held-out sheets were silently bound as mm when they were inch
(igus catalog inch pages, JLab ASME sheets), and dual-dimensioned sheets
(``50.8 [2.00]``) had no primary/secondary unit model at all.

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
    "suffix": 1.8,
    "fraction": 1.4,
    "thread": 1.6,
    "tolerance_block": 0.8,
    "standalone_token": 0.3,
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
    # "DIMENSIONS: INCHES UNLESS OTHERWISE SPECIFIED" style fragments are
    # covered above; bracketed title-block fields: "[INCH]" / "(MM)".
    re.compile(r"[\[\(]\s*" + _UNIT_WORD + r"\s*[\]\)]", re.I),
]

_NUM = r"(?:\d+(?:\.\d+)?|\.\d+)"
# Dual dimensions: 50.8 [2.00] / 2.00 [50.8] / 50.8 (2.00), optional suffixes.
_DUAL_RE = re.compile(
    r"(?<![\d.])(" + _NUM + r")\s*(mm|in\.?|inch(?:es)?|\")?\s*"
    r"[\[\(]\s*(" + _NUM + r")\s*(mm|in\.?|inch(?:es)?|\")?\s*[\]\)]",
    re.I,
)
_SUFFIX_MM_RE = re.compile(r"(?<![\d.])" + _NUM + r"\s*(?:mm|MM|(?i:millimetres?|millimeters?))\b")
# number + inch mark / IN / inch(es); not "1 in 10" (ratio prose).
_SUFFIX_IN_RE = re.compile(
    r"(?<![\d.])" + _NUM + r"\s*(?:\"|″|in\.|IN\.|inch(?:es)?\b|INCH(?:ES)?\b|IN\b|in\b(?!\s+\d))",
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
            text: str, detail: str = "") -> None:
        if unit is not None:
            key = (kind, unit)
            used = self._kind_totals.get(key, 0.0)
            weight = min(weight, max(0.0, _CAPS.get(kind, weight) - used))
            if weight <= 0:
                return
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
    # Allowed disagreement in mm from rounding of both printed values.
    tol_mm = (0.5 * 10 ** -_decimals(a_s)
              + MM_PER_INCH * 0.5 * 10 ** -_decimals(b_s) + 1e-9)
    if a_unit and b_unit and a_unit != b_unit:
        mm_val = a if a_unit == "mm" else b
        in_val = b if a_unit == "mm" else a
        if abs(mm_val - in_val * MM_PER_INCH) <= tol_mm:
            return a_unit, b_unit, a / b
        return None
    if abs(a - b * MM_PER_INCH) <= tol_mm:
        return "mm", "in", a / b
    tol_mm_rev = (MM_PER_INCH * 0.5 * 10 ** -_decimals(a_s)
                  + 0.5 * 10 ** -_decimals(b_s) + 1e-9)
    if abs(b - a * MM_PER_INCH) <= tol_mm_rev:
        return "in", "mm", a / b
    return None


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
            ev.add("dual_dimension", secondary, 0.4, m.group(0),
                   "secondary (bracket) unit")
            mask(m.start(), m.end())
        elif a_u and b_u and a_u != b_u:
            dual = True
            dual_mismatch += 1
            ev.add("dual_ratio_mismatch", None, 0.0, m.group(0),
                   "bracket pair labelled dual but ratio != 25.4")
            mask(m.start(), m.end())

    # 2. Explicit declarations (title block / notes / table headers).
    declared: List[str] = []
    for rx in _DECLARATION_RES:
        for m in rx.finditer(corpus):
            unit = normalize_unit(m.group(1))
            if unit:
                declared.append(unit)
                ev.add("declaration", unit, 2.0, m.group(0),
                       "explicit unit declaration")
                mask(m.start(), m.end())
    rest = "".join(masked)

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
    if accepted:
        unit: Optional[str] = winner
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
