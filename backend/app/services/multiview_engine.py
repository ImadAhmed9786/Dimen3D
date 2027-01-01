"""Multi-view orthographic understanding, consistency checks, and parameter inference."""
from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _to_mm(val: float, unit: str) -> float:
    return val * 25.4 if unit == "in" else val


# ---------------------------------------------------------------------------
# Phase 13: clarification consolidation. When every blocker on a sheet
# (apart from a units confirmation, which stays separate) is the same
# class -- an undimensioned feature depth (counterbore / tapped bore /
# cross-hole) plus bound-callout echoes of that same feature -- the
# engineer gets ONE precise question naming each feature and its missing
# depth, instead of a stack of near-duplicate statements. Any blocker
# outside that class (unclosed profile, unassigned circles, ...) leaves
# the list untouched: consolidation must never bury a distinct blocker.
# ---------------------------------------------------------------------------

_DEPTH_ITEM_RE = re.compile(
    r"counterbore depth not determined"
    r"|tapped bore depth"
    r"|cross-hole face/depth"
    r"|depth(?:/axial extent)? not (?:determined|dimensioned)"
    r"|step/pocket depth .*? not dimensioned",
    re.IGNORECASE,
)
_BOUND_ECHO_RE = re.compile(
    r"^Bound dimension '(?P<text>[^']*)' \((?P<kind>[a-z_]+), (?P<desc>[^)]*)\)"
    r" is not modeled within",
)
# Bound echoes that can belong to an undimensioned-depth feature: the
# thread callout itself, its dual-unit major diameter, a set-screw hex
# socket (explicit-unit + hex callout pair), or a depth callout.
_ECHO_KINDS_THREAD = {"thread_callout", "dual_unit_dimension",
                      "explicit_unit_dimension", "hex_callout", "depth_callout"}
_ECHO_KINDS_PLAIN = {"depth_callout"}


def _depth_clause(item: str) -> str:
    """One precise 'what is the missing depth of X' clause per depth item."""
    m = re.match(
        r"(\d+) identical counterbore\(s\) (Ø[\d.]+ mm) around hole (Ø[\d.]+ mm)",
        item)
    if m:
        return (f"the depth of the {m.group(1)} identical counterbore(s) "
                f"{m.group(2)} around hole {m.group(3)} "
                f"(counterbore depth not determined by callout or "
                f"companion elevation)")
    m = re.match(r"(Counterbored slot modeled [^—]+?)\s*—\s*counterbore depth", item)
    if m:
        return (f"the depth of the {m.group(1).strip()} "
                f"(counterbore depth not determined by callout or "
                f"companion elevation)")
    m = re.match(
        r"Thread (\S+) depiction circle\(s\) ([^—]+?)\s*—\s*tapped bore depth", item)
    if m:
        return (f"the tapped-bore depth/axial extent of the {m.group(1)} "
                f"thread (depiction circle(s) {m.group(2).strip()}; "
                f"not dimensioned in the elevation)")
    m = re.search(
        r"paired edge lines at ([\d., ]+) mm from the short ends", item)
    if m:
        # Section plane inside the strip proves the strip band itself is
        # at base thickness; the adjacent face level across those edges
        # is what no view dimensions.
        return (f"the step height/depth of the base-region face behind "
                f"the paired edge lines at {m.group(1).strip()} mm from "
                f"the short ends (the section plane lies within the "
                f"strip, so it shows the strip band at base thickness "
                f"but not the adjacent face level; that step is not "
                f"modeled)")
    # Generic depth blocker: keep its own wording, minus the boilerplate tail.
    clause = re.sub(r";?\s*confirm (?:thread )?depth before VERIFIED\.?$", "", item)
    return f"the missing depth in: {clause.rstrip('.')}"


def consolidate_depth_clarifications(missing_info: List[str]) -> List[str]:
    """Collapse same-class undimensioned-depth blockers into one question.

    Fires only when (a) at least one explicit depth blocker exists and
    (b) every other non-units blocker is a bound-callout echo that can
    belong to that depth feature. Otherwise returns the list unchanged.
    """
    items = [str(m) for m in (missing_info or []) if str(m).strip()]
    if len(items) < 1:
        return items
    units = [m for m in items
             if "units assumed" in m.lower() or "units not stated" in m.lower()]
    rest = [m for m in items if m not in units]
    depth_items: List[str] = []
    echoes: List[re.Match] = []
    cross_holes: Dict[str, Dict[str, Any]] = {}
    for m in rest:
        ch = re.search(
            r"companion circle\(s\) .*? at (\([\d.]+, [\d.]+\) mm) not assigned"
            r" — thread (\S+) depiction \(major (Ø[\d.]+ mm)\);"
            r" cross-hole face/depth", m)
        if ch:
            grp = cross_holes.setdefault(
                ch.group(2), {"major": ch.group(3), "positions": []})
            grp["positions"].append(ch.group(1))
            continue
        if _DEPTH_ITEM_RE.search(m):
            depth_items.append(m)
            continue
        echo = _BOUND_ECHO_RE.match(m)
        if echo:
            echoes.append(echo)
            continue
        return items  # distinct blocker class: never consolidate
    if not depth_items and not cross_holes:
        return items
    has_thread_depth = bool(cross_holes) or any(
        "thread" in m.lower() or "tapped" in m.lower() for m in depth_items)
    allowed = _ECHO_KINDS_THREAD if has_thread_depth else _ECHO_KINDS_PLAIN
    if any(e.group("kind") not in allowed for e in echoes):
        return items

    clauses = [_depth_clause(m) for m in depth_items]
    for designation, grp in cross_holes.items():
        pos = ", ".join(grp["positions"])
        n = len(grp["positions"])
        clauses.append(
            f"the face and depth of the {n}× {designation} cross-hole(s) "
            f"(side-view companion circles at {pos}; thread {designation} "
            f"depiction, major {grp['major']}; cross-hole face/depth not "
            f"determined by the generic plate builder)")
    question = ("One clarification needed — what is "
                + ", and what is ".join(clauses) + "?")
    if echoes:
        named = "; ".join(
            f"'{e.group('text')}' ({e.group('kind')}, {e.group('desc')})"
            for e in echoes)
        question += (
            f" The bound callout(s) {named} are likewise not modeled "
            f"within ±0.1 mm — please confirm they dimension the "
            f"feature(s) above and not a separate feature.")
    question += " VERIFIED is blocked until this depth is confirmed."
    return units + [question]


# ---------------------------------------------------------------------------
# Phase 14: thread / chamfer-angle callout consumption. A bound thread
# callout whose depiction (tap-drill/minor circles) is modeled but whose
# depth is not dimensioned, and a chamfer callout that dimensions only an
# angle, each block VERIFIED -- but as ONE precise question naming the
# thread/chamfer and the missing depth/size, not as a generic "bound
# dimension not modeled" echo plus a separate edge-treatment note.
# Distinct blockers (unclassified annotations, unclosed profiles, ...)
# stay separate and untouched; nothing is dropped or modeled by guessing.
# ---------------------------------------------------------------------------

_CHAMFER_ITEM_RE = re.compile(
    r"^Chamfer callout '(?P<text>[^']*)' not modeled", re.IGNORECASE)
_THREAD_ECHO_KINDS = {"thread_callout"}
_CHAMFER_ECHO_KINDS = {"chamfer_callout", "angle_callout",
                       "countersink_callout"}


def consolidate_thread_chamfer_clarifications(
        missing_info: List[str]) -> List[str]:
    """Fold unmodeled thread-depth / chamfer-size blockers into one question.

    Fires only on (a) bound thread-callout echoes, (b) bound chamfer/angle
    echoes, and (c) generic-plate chamfer items. Every other blocker is
    preserved verbatim and in place; the folded question takes the
    position of the first folded item. Duplicate callouts (same text)
    are named once.
    """
    items = [str(m) for m in (missing_info or []) if str(m).strip()]
    clauses: List[str] = []
    seen: set = set()
    out: List[str] = []
    slot: Optional[int] = None
    for m in items:
        clause = None
        echo = _BOUND_ECHO_RE.match(m)
        cham = _CHAMFER_ITEM_RE.match(m)
        if echo and echo.group("kind") in _THREAD_ECHO_KINDS:
            text = echo.group("text")
            clause = (
                f"the thread depth/axial extent (or THRU) of '{text}' "
                f"({echo.group('desc')}; thread major/pitch is dimensioned "
                f"and its tap/minor depiction may be modeled, but no "
                f"depth is dimensioned or modeled within ±0.1 mm)")
            key = ("thread", text.strip().upper())
        elif echo and echo.group("kind") in _CHAMFER_ECHO_KINDS:
            text = echo.group("text")
            clause = (
                f"the chamfer/countersink size (leg or depth) and edge "
                f"location for '{text}' ({echo.group('desc')}; the angle "
                f"is dimensioned but the size is not modeled within "
                f"±0.1 mm)")
            key = ("chamfer", text.strip().upper())
        elif cham:
            text = cham.group("text")
            clause = (
                f"the chamfer size (leg or depth) and edge location for "
                f"'{text}' (angle dimensioned, edge treatment not modeled "
                f"by the generic plate builder)")
            key = ("chamfer", text.strip().upper())
        if clause is None:
            out.append(m)
            continue
        if slot is None:
            slot = len(out)
            out.append("")  # placeholder for the folded question
        if key not in seen:
            seen.add(key)
            clauses.append(clause)
    if not clauses or slot is None:
        return items
    out[slot] = (
        "One clarification needed — what is "
        + ", and what is ".join(clauses)
        + "? VERIFIED is blocked until this is confirmed; no depth/size "
          "has been guessed.")
    return out


# ---------------------------------------------------------------------------
# Phase 15: bound-dimension echo consolidation.  Spec-table / limit /
# explicit-unit bound dims that no builder modeled (belt pitch, pitch
# diameter, variant-table inch values) each echo as a separate blocker;
# fold duplicates and ask ONE precise question naming each distinct
# value and what feature it dimensions.  Nothing is dropped or modeled
# by guessing -- VERIFIED stays blocked.
# ---------------------------------------------------------------------------

_BOUND_AGG_RE = re.compile(
    r"^(\d+) bound dimension\(s\) not modeled \(no solid built\): (.+)\.$")


_EXTRUSION_STOCK_RE = re.compile(
    r"^Extrusion length ([\d.]+) mm taken from stock/delivery text")
_DELIVERY_ECHO_RE = re.compile(
    r"^Bound dimension '(?P<text>[^']*)' \(delivery_callout, "
    r"delivery callout\) is not modeled")


def consolidate_bound_dimension_clarifications(
        missing_info: List[str]) -> List[str]:
    items = [str(m) for m in (missing_info or []) if str(m).strip()]
    # Phase 15 round 5: stock/delivery length echo + extrusion-length
    # item are ONE cut-length decision (same length value), not two
    # blockers.  The profile stays modeled at the stock length and
    # VERIFIED stays blocked until the engineer confirms the cut
    # length -- nothing is guessed.  Mismatched lengths never fold.
    _stock = next((m for m in items if _EXTRUSION_STOCK_RE.match(m)),
                  None)
    _delivery = next((m for m in items if _DELIVERY_ECHO_RE.match(m)),
                     None)
    if _stock and _delivery:
        _len = _EXTRUSION_STOCK_RE.match(_stock).group(1)
        _dtext = _DELIVERY_ECHO_RE.match(_delivery).group("text")
        if _len in _dtext:
            _folded = (
                f"One clarification needed — confirm the cut part "
                f"length: the extrusion profile is modeled at the "
                f"stock/delivery length {_len} mm ('{_dtext}'), "
                f"which comes from delivery text, not a dimensioned "
                f"view. Is {_len} mm the required part length, or "
                f"what length should the profile be cut to? VERIFIED "
                f"is blocked until confirmed; no cut length has been "
                f"guessed.")
            items = [_folded if m is _stock else m
                     for m in items if m is not _delivery]
    out: List[str] = []
    echoes: List[str] = []
    echo_total = 0
    first_echo: Optional[str] = None
    seen: set = set()
    slot: Optional[int] = None
    for m in items:
        agg = _BOUND_AGG_RE.match(m)
        if agg:
            entries = [e.strip() for e in agg.group(2).split(", ")]
            distinct = []
            for e in entries:
                if e not in distinct:
                    distinct.append(e)
            if len(distinct) == len(entries):
                out.append(m)
            else:
                out.append(
                    f"{len(distinct)} distinct bound dimension(s) not "
                    f"modeled (no solid built; {len(entries)} table/"
                    f"variant entries): {', '.join(distinct)}. Confirm "
                    f"which variant/feature each dimensions before "
                    f"VERIFIED.")
            continue
        echo = _BOUND_ECHO_RE.match(m)
        if echo and echo.group("kind") not in (
                _THREAD_ECHO_KINDS | _CHAMFER_ECHO_KINDS):
            key = (echo.group("text").strip().upper(), echo.group("kind"))
            if slot is None:
                slot = len(out)
                out.append("")
                first_echo = m
            echo_total += 1
            if key not in seen:
                seen.add(key)
                echoes.append(
                    f"'{echo.group('text')}' ({echo.group('kind')}, "
                    f"{echo.group('desc')})")
            continue
        out.append(m)
    if slot is None:
        return out
    if len(echoes) < 2:
        if echo_total > len(echoes) and first_echo is not None:
            # Duplicate echoes of one bound callout (same symbol on
            # two variant views): one precise item, count preserved.
            out[slot] = first_echo.rstrip(".") + (
                f" (same callout on {echo_total} views; one "
                f"clarification).")
            return out
        # A lone echo keeps its original precise wording.
        return items
    out[slot] = (
        "One clarification needed — bound dimension(s) "
        + "; ".join(echoes)
        + " are not modeled within ±0.1 mm. What feature does each "
          "dimension (spec-table value, pitch/limit, or a modeled "
          "feature at a different size)? VERIFIED is blocked until "
          "confirmed; none has been guessed or dropped.")
    return out


# ---------------------------------------------------------------------------
# Phase 15 round 6 (worker R): raster variant-table clarification.
# A variant table keyed to dimension letters on a raster isometric
# view already asks the one real question (select a variant; the
# visible hole pattern is undimensioned).  The same sheet also trips
# generic detectors that restate that question or apply inapplicable
# gates: the parametric-symbol detector (same letters/table), the
# multi-part detector (station/size words in prose), dimension-line
# scale calibration (raster isometric ink is never to scale -- the
# table values are authoritative), and bound-dimension echoes of the
# variant table entries themselves.  Those echoes fold away only
# when the variant-table item is present; every distinct blocker
# stays.  Nothing is modeled or resolved by guessing.
# ---------------------------------------------------------------------------

_VARIANT_TABLE_ITEM_RE = re.compile(
    r"^Variant (?:table keyed to|envelope bound from) raster isometric"
    r" dimension letters")
_VARIANT_ECHO_RES = (
    re.compile(r"^Parametric drawing: dimensions are symbols"),
    re.compile(r"^Multi-part detail sheet detected"),
    re.compile(r"^Dimension-line scale could not be calibrated"),
    re.compile(r"^\d+ (?:distinct )?bound dimension\(s\) not modeled"
               r" \(no solid built; \d+ table/variant entries\)"),
)


def consolidate_variant_table_clarifications(
        missing_info: List[str]) -> List[str]:
    items = [str(m) for m in (missing_info or []) if str(m).strip()]
    if not any(_VARIANT_TABLE_ITEM_RE.match(m) for m in items):
        return items
    return [m for m in items
            if not any(r.match(m) for r in _VARIANT_ECHO_RES)]


# ---------------------------------------------------------------------------
# Phase 15 round 5 (worker O): same-feature clarification folding.
# A groove/hidden line pair seen in two companion elevations at the
# same spacing (within 0.05 mm) is one undimensioned feature, not
# two blockers; differing spacings stay separate.  A half-section
# interpretation confirm + assigned-thread depth confirm + reference
# range datum confirm on one turned elevation fold into one numbered
# question preserving each clause verbatim in substance.  Nothing is
# dropped or resolved by guessing in either fold.
# ---------------------------------------------------------------------------

_GROOVE_ITEM_RE = re.compile(
    r"^Groove/hidden feature in (\w+) companion elevation: symmetric "
    r"line pair spacing ([\d.]+) mm about profile face centre "
    r"\(face ([\d.]+)–([\d.]+) mm\)")


def consolidate_groove_clarifications(
        missing_info: List[str]) -> List[str]:
    items = [str(m) for m in (missing_info or []) if str(m).strip()]
    grooves = [(m, _GROOVE_ITEM_RE.match(m)) for m in items]
    grooves = [(m, g) for m, g in grooves if g]
    if len(grooves) < 2:
        return items
    spacings = [float(g.group(2)) for _m, g in grooves]
    if max(spacings) - min(spacings) > 0.05:
        return items  # distinct features: never fold
    views = " and ".join(
        f"{g.group(1)} (face {g.group(3)}–{g.group(4)} mm)"
        for _m, g in grooves)
    folded = (
        f"One clarification needed — groove/hidden feature seen in "
        f"the {views} companion elevations: symmetric line pair "
        f"spacing {' / '.join(f'{s:g}' for s in spacings)} mm about "
        f"the profile face centre in each view (same feature, "
        f"spacings agree within 0.05 mm) — groove depth/profile is "
        f"not dimensioned in any view. What is the groove depth and "
        f"profile? VERIFIED is blocked until confirmed; no depth has "
        f"been guessed.")
    out, placed = [], False
    groove_set = {id(m) for m, _g in grooves}
    for m in items:
        if id(m) in groove_set:
            if not placed:
                out.append(folded)
                placed = True
            continue
        out.append(m)
    return out


_SECTION_CONFIRM_RE = re.compile(
    r"^Single (\w+) elevation read as a half-section:")
_THREAD_DEPTH_CONFIRM_RE = re.compile(
    r"^Thread (\S+) in the single (\w+) elevation is assigned to "
    r"the internal (Ø[\d.]+ mm) band at axial ([\d.]+–[\d.]+ mm) "
    r"\(major (Ø[\d.]+ mm), tap (Ø[\d.]+ mm)\)")
_REFERENCE_RANGE_RE = re.compile(
    r"^Reference dimension '(\([\d.]+-[\d.]+\))' not consumed: "
    r"(.+?) — confirm the reference span datum faces")


def consolidate_section_thread_reference_clarifications(
        missing_info: List[str]) -> List[str]:
    items = [str(m) for m in (missing_info or []) if str(m).strip()]
    clauses: List[str] = []
    folded_ids = set()
    for m in items:
        s = _SECTION_CONFIRM_RE.match(m)
        if s:
            clauses.append(
                f"confirm the single {s.group(1)} elevation is a "
                f"half-section (outer radii from the full silhouette "
                f"side, bore/step radii from the section side)")
            folded_ids.add(id(m))
            continue
        t = _THREAD_DEPTH_CONFIRM_RE.match(m)
        if t:
            clauses.append(
                f"confirm the depth and handedness of thread "
                f"{t.group(1)} assigned to the internal "
                f"{t.group(3)} band at axial {t.group(4)} "
                f"(major {t.group(5)}, tap {t.group(6)}; no depth "
                f"has been guessed)")
            folded_ids.add(id(m))
            continue
        r = _REFERENCE_RANGE_RE.match(m)
        if r:
            clauses.append(
                f"confirm the datum faces of reference dimension "
                f"'{r.group(1)}' ({r.group(2)})")
            folded_ids.add(id(m))
    if len(clauses) < 2:
        return items
    folded = (
        "One clarification needed — "
        + "; ".join(f"({i + 1}) {c}" for i, c in enumerate(clauses))
        + ". VERIFIED is blocked until each is confirmed; none has "
          "been guessed or dropped.")
    out, placed = [], False
    for m in items:
        if id(m) in folded_ids:
            if not placed:
                out.append(folded)
                placed = True
            continue
        out.append(m)
    return out


# ---------------------------------------------------------------------------
# Phase 12: envelope / thickness tagging + view pairing / scale consistency.
#
# Dimension data reaching this engine is usually unbound text extraction
# ({kind, value, unit, raw_text, confidence}); bound dimension-line data may
# additionally carry a measured span (span_px / measured_span_pt / tip1+tip2 /
# line_bbox+orientation, axis, view_type). Tagging therefore works in tiers:
#   1. explicit kind tags (length/width/height/thickness),
#   2. bound-span vs view-extent (span ~= view extent -> envelope on that
#      axis; side/front minor-axis span -> thickness/height), cross-checked
#      against the per-view scale from other bound dims at the +-0.5% gate,
#   3. unbound cross-checks (largest corroborated candidate -> length;
#      aspect-ratio-consistent candidate -> width; aligned companion-view
#      minor extent -> height), each requiring a unique winner.
# Anything ambiguous stays untagged -> NEEDS CLARIFICATION, and untagged
# envelope values are reported as assumed defaults so downstream code never
# calibrates a scale on a mismatched envelope/view pairing.
# ---------------------------------------------------------------------------

_SCALE_GATE_REL = 0.005  # +-0.5% scale gate (unchanged)
_LINEAR_KINDS = {"unknown", "linear", "length", "width", "height", "thickness", "wall_thickness"}
# Phase 14: bound callouts that dimension a linear extent without an
# explicit length/width/height kind. Dual-unit dims are corroborated by
# construction (two unit statements of one value, validated upstream);
# leader/ordinate/unarrowed dims are candidates only -- envelope roles
# still require span/aspect/extent cross-checks, never the leader alone.
_LINEAR_CALLOUT_KINDS = {
    "dual_unit_dimension", "explicit_unit_dimension", "bound_dimension",
    "ordinate_dimension", "unarrowed_dimension", "edge_on_strip_dimension",
    "leader_dimension", "linear_dimension", "fit_dimension",
}
_DIAMETER_KINDS = {"diameter", "circle_diameter", "diameter_dimension",
                   "radial_diameter", "countersink_diameter"}
# Raw text that proves a callout is NOT a linear envelope extent even
# when its kind is generic: diameter/radius/thread/angle/depth/hole
# descriptors dimension features, not the envelope.
_NON_LINEAR_RAW_RE = re.compile(
    r"[Ø⌀∅ϕΦφ]|\bR\s*\d|\bM\d+(?:\.\d+)?\s*(?:x|×)?\s*\d*\.?\d*\b.*\b(?:tap|thru|thread)"
    r"|\d\s*°|\b(?:deep|depth|thru|through|hole|bore|tap|thread|chamfer|"
    r"countersink|counterbore|hex|socket)\b",
    re.IGNORECASE)
# Stock values may be decimal, leading-dot, fraction, or mixed fraction
# (title blocks: '1/4" Thick', '1-1/2 in thick', '.250" THK'), optionally
# followed by a bracketed dual-unit partner ('thickness 6.35 [.250]').
_STOCK_VALUE = r"(\d+\s*-\s*\d+/\d+|\d+/\d+|\d+(?:\.\d+)?|\.\d+)"
_STOCK_BRACKET = r"(?:\s*[\[(]\s*(\d+(?:\.\d+)?|\.\d+)\s*(?:mm|in\.?|\")?\s*[\])])?"
_STOCK_PATTERNS = (
    re.compile(r"\bt\s*=\s*" + _STOCK_VALUE + r"\s*(mm|in\.?|\")?"
               + _STOCK_BRACKET, re.IGNORECASE),
    re.compile(r"\b(?:stock\s+)?(?:thickness|thk\.?)\s*(?:=|:)?\s*"
               + _STOCK_VALUE + r"\s*(mm|in\.?|\")?" + _STOCK_BRACKET,
               re.IGNORECASE),
    re.compile(r"(?<![\d.])" + _STOCK_VALUE + r"\s*(mm|in\.?|\")\s*"
               r"(?:thick|thickness|thk)\b" + _STOCK_BRACKET,
               re.IGNORECASE),
)


def _stock_number(text: str) -> float:
    """Decimal / fraction / mixed-fraction stock value as float."""
    t = re.sub(r"\s+", "", str(text))
    m = re.fullmatch(r"(\d+)-(\d+)/(\d+)", t)
    if m:
        return int(m.group(1)) + int(m.group(2)) / int(m.group(3))
    m = re.fullmatch(r"(\d+)/(\d+)", t)
    if m:
        return int(m.group(1)) / int(m.group(2))
    return float(t)
_DIAMETER_TEXT_RE = re.compile(
    r"(?P<qty>\d+\s*[x×]\s*)?[Ø⌀∅ϕΦφ]\s*(?P<val>\d+(?:\.\d+)?)"
    r"\s*(?P<unit>mm|in\.?|\")?", re.IGNORECASE)


def _descriptor_evidence(
    dims: List[Dict[str, Any]], geometry: Dict[str, Any], default_unit: str
) -> Dict[str, Any]:
    """Stock-thickness (t=) and diameter descriptor evidence with provenance.

    Sources: dimension raw_texts and sheet texts (material/stock notes
    like 'SUS316L t = 2.0 0.08"' rarely arrive as parsed dims). A unique
    stock value is tagged; conflicting distinct values stay ambiguous.
    Diameter descriptors exclude quantity-prefixed hole patterns and
    parenthesized dual-unit restatements. Nothing here tags an envelope
    role by itself -- callers cross-check against view extents.
    """
    stock: List[Dict[str, Any]] = []
    diameters: List[Dict[str, Any]] = []
    texts: List[str] = []
    for d in dims:
        raw = str(d.get("raw_text") or d.get("label") or "")
        if raw:
            texts.append(raw)
        kind = d.get("kind")
        if kind in _DIAMETER_KINDS and float(d.get("confidence", 0.8)) >= 0.45:
            try:
                v = _to_mm(float(d["value"]), d.get("unit", default_unit))
            except (TypeError, ValueError, KeyError):
                continue
            if v > 0.1 and not re.search(r"\d+\s*[x×]", raw):
                diameters.append({"value_mm": round(v, 3), "raw_text": raw,
                                  "provenance": "diameter_dimension"})
    for t in geometry.get("texts") or []:
        txt = str(t.get("text", "") if isinstance(t, dict) else t).strip()
        if txt:
            texts.append(txt)
    for txt in texts:
        for pat in _STOCK_PATTERNS:
            m = pat.search(txt)
            if not m:
                continue
            unit = "in" if (m.group(2) or "").lower().startswith(("in", '"')) \
                else ("mm" if (m.group(2) or "").lower() == "mm"
                      else default_unit)
            try:
                raw_v = _stock_number(m.group(1))
            except (ValueError, ZeroDivisionError):
                break
            v = _to_mm(raw_v, unit)
            # Bracketed dual-unit partner: if it validates at 25.4
            # against the stated value, the mm side is known exactly
            # regardless of the sheet default unit.
            bracket = m.group(3) if m.lastindex and m.lastindex >= 3 else None
            if bracket:
                bv = float(bracket)
                hi, lo = max(raw_v, bv), min(raw_v, bv)
                if lo > 0 and abs(hi - lo * 25.4) <= max(0.15, 0.005 * hi):
                    v = hi
            if 0.05 < v <= 500.0:
                stock.append({"value_mm": round(v, 3), "raw_text": txt,
                              "provenance": "stock_thickness_descriptor"})
            break
        for m in _DIAMETER_TEXT_RE.finditer(txt):
            if m.group("qty"):
                continue  # hole pattern, not an outer diameter
            if txt[:m.start()].rstrip().endswith("("):
                continue  # parenthesized dual-unit restatement
            if re.search(r"\b(?:thru|through|hole|bore|tap)\b", txt,
                         re.IGNORECASE):
                continue
            unit = "in" if (m.group("unit") or "").lower().startswith(
                ("in", '"')) else (
                "mm" if (m.group("unit") or "").lower() == "mm"
                else default_unit)
            v = _to_mm(float(m.group("val")), unit)
            if v > 0.1:
                diameters.append({"value_mm": round(v, 3), "raw_text": txt,
                                  "provenance": "diameter_descriptor"})
    # Phase 15 round 2: word-diameter evidence from spec tables /
    # titles ('54mm OD', '30mm bore', 'Outer Diameter (OD)' label
    # followed by its '54 mm' value cell). Clearance/MAX diameters
    # are excluded (a clearance envelope is not the part OD), as are
    # quantity-prefixed hole patterns. This is the diameter evidence
    # that locks section-view scale on catalog sheets whose views
    # carry letter dims (B/OD/W/F) with values in a spec table.
    _word_dia = re.compile(
        r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>mm|in\.?|\")?\s*"
        r"(?:OD\b|outer\s+diameter\b|bore(?:\s+diameter)?\b(?!\s+depth))"
        r"|(?:outer\s+diameter|bore(?:\s+diameter)?|diameter)\b"
        r"(?:\s*\([A-Za-z]{1,3}\))?\s*[:=]?\s*"
        r"(?P<val2>\d+(?:\.\d+)?)\s*(?P<unit2>mm|in\.?|\")?",
        re.IGNORECASE)
    _dia_label = re.compile(
        r"^(?:outer\s+diameter|bore(?:\s+diameter)?|diameter)"
        r"(?:\s*\([A-Za-z]{1,3}\))?\s*:?$", re.IGNORECASE)
    _value_cell = re.compile(
        r"^(\d+(?:\.\d+)?)\s*(mm|in\.?|\")?$", re.IGNORECASE)
    for _i, txt in enumerate(texts):
        if re.search(r"\bclearance\b|\bmax\b", txt, re.IGNORECASE) \
                or re.search(r"\d+\s*[x×]", txt):
            continue
        for m in _word_dia.finditer(txt):
            raw_v = m.group("val") or m.group("val2")
            unit_s = (m.group("unit") or m.group("unit2") or "")
            unit = "in" if unit_s.lower().startswith(("in", '"')) else (
                "mm" if unit_s.lower() == "mm" else default_unit)
            v = _to_mm(float(raw_v), unit)
            if v > 0.1:
                diameters.append({
                    "value_mm": round(v, 3), "raw_text": txt,
                    "provenance": "diameter_word_descriptor"})
        if _dia_label.match(txt.strip()) and _i + 1 < len(texts):
            vm = _value_cell.match(texts[_i + 1].strip())
            if vm:
                unit_s = vm.group(2) or ""
                unit = "in" if unit_s.lower().startswith(
                    ("in", '"')) else (
                    "mm" if unit_s.lower() == "mm" else default_unit)
                v = _to_mm(float(vm.group(1)), unit)
                if v > 0.1:
                    diameters.append({
                        "value_mm": round(v, 3),
                        "raw_text": f"{txt} {texts[_i + 1]}",
                        "provenance": "diameter_table_label_value"})
    # Cluster stock values: unique cluster tags, conflicts stay ambiguous.
    stock_tag = None
    stock_ambiguous: List[str] = []
    if stock:
        vals = sorted({s["value_mm"] for s in stock})
        clusters: List[List[float]] = [[vals[0]]]
        for v in vals[1:]:
            if v - clusters[-1][-1] <= max(0.1, 0.01 * v):
                clusters[-1].append(v)
            else:
                clusters.append([v])
        if len(clusters) == 1:
            stock_tag = {"value_mm": clusters[0][0],
                         "provenance": "stock_thickness_descriptor",
                         "raw_texts": sorted({s["raw_text"] for s in stock})[:4]}
        else:
            stock_ambiguous.append(
                "stock thickness: conflicting descriptors "
                + ", ".join(f"{c[0]:g} mm" for c in clusters)
                + "; thickness ambiguous")
    # Dedupe diameters by value (keep first provenance).
    seen_d: Dict[float, Dict[str, Any]] = {}
    for d in diameters:
        seen_d.setdefault(round(d["value_mm"], 2), d)
    return {"stock_thickness": stock_tag,
            "stock_ambiguous": stock_ambiguous,
            "diameters": sorted(seen_d.values(),
                                key=lambda d: -d["value_mm"])}


def _dim_span(d: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Measured dimension-line span, if this dim is bound to a dimension line."""
    span = None
    for key in ("span_px", "measured_span_pt", "measured_span_px", "length_px", "span"):
        if d.get(key):
            try:
                span = float(d[key])
            except (TypeError, ValueError):
                span = None
            if span:
                break
    axis = str(d.get("axis") or d.get("orientation") or "").upper()
    axis = {"H": "H", "HORIZONTAL": "H", "V": "V", "VERTICAL": "V"}.get(axis)
    t1, t2 = d.get("tip1"), d.get("tip2")
    if t1 and t2:
        try:
            dx, dy = abs(float(t2[0]) - float(t1[0])), abs(float(t2[1]) - float(t1[1]))
        except (TypeError, ValueError, IndexError):
            dx = dy = 0.0
        if span is None and (dx or dy):
            span = max(dx, dy)
        if axis is None and (dx or dy):
            axis = "H" if dx >= dy else "V"
    if span is None and d.get("line_bbox"):
        lb = d["line_bbox"]
        try:
            dx, dy = abs(float(lb[2]) - float(lb[0])), abs(float(lb[3]) - float(lb[1]))
            span = max(dx, dy) or None
            if axis is None and span:
                axis = "H" if dx >= dy else "V"
        except (TypeError, ValueError, IndexError):
            pass
    if not span or span <= 0:
        return None
    return {"span": span, "axis": axis, "view_type": d.get("view_type")}


def _linear_candidates(
    dims: List[Dict[str, Any]], default_unit: str
) -> Dict[str, Any]:
    """Sanitized linear-dimension candidates in mm.

    Removes title-block years, dual-unit duplicates (the same physical dim
    stated in mm and inches is ONE candidate, corroborated), diameter-value
    duplicates, and lone uncorroborated outliers far above every other dim
    (misparsed callouts). Rejections are recorded with reasons.
    """
    dia_values = [
        _to_mm(float(d["value"]), d.get("unit", default_unit))
        for d in dims
        if d.get("kind") == "diameter" and float(d.get("confidence", 0.8)) >= 0.45
    ]
    raw: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for d in dims:
        kind = d.get("kind", "unknown")
        # Leader-sourced linear dims (kind unknown/linear/length/...)
        # are candidates; feature leaders (diameter/thread/radius)
        # keep their kinds and never enter here.
        if kind not in _LINEAR_KINDS and kind not in _LINEAR_CALLOUT_KINDS:
            continue
        if d.get("unit") == "deg":
            continue
        if kind in _LINEAR_CALLOUT_KINDS and _NON_LINEAR_RAW_RE.search(
                str(d.get("raw_text") or d.get("label") or "")):
            continue
        if float(d.get("confidence", 0.8)) < 0.45:
            continue
        try:
            v = _to_mm(float(d["value"]), d.get("unit", default_unit))
        except (TypeError, ValueError, KeyError):
            continue
        if v <= 0.1 or v > 9000.0:
            continue
        raw_text = str(d.get("raw_text") or d.get("label") or "")
        # Parsed value must agree with a number actually written: fraction
        # and decimal misparses (e.g. a fractional-inch callout read as whole
        # inches) must never seed the envelope. Dual-unit labels state the
        # value twice ('2.4"/61', '47/1.85"', '119.2 (4.69)'), so agreement
        # with ANY written token -- as the parsed value or as its mm/inch
        # conversion -- proves the parse; agreement with none rejects it.
        written_nums = [float(t) for t in
                        re.findall(r"\d+(?:\.\d+)?|\.\d+", raw_text)]
        if written_nums and not (d.get("tolerance") and "-" in raw_text):
            try:
                parsed = float(d["value"])
            except (TypeError, ValueError, KeyError):
                parsed = written_nums[0]
            targets = {parsed, v, v / 25.4, parsed * 25.4}
            if not any(abs(w - t) <= max(0.02, 0.01 * t)
                       for w in written_nums for t in targets):
                rejected.append({"value_mm": round(v, 3), "raw_text": raw_text,
                                 "reason": "parsed value inconsistent with written number"})
                continue
        # A bare number that merely restates a diameter callout is not linear.
        if kind in ("unknown", "linear") and any(
            abs(v - dv) <= max(0.1, 0.005 * dv) for dv in dia_values
        ) and ("Ø" in raw_text or "ø" in raw_text or "dia" in raw_text.lower()):
            rejected.append({"value_mm": round(v, 3), "raw_text": raw_text,
                             "reason": "restates a diameter callout"})
            continue
        raw.append({
            "value_mm": v, "kind": kind, "unit": d.get("unit", default_unit),
            "raw_text": raw_text, "dim": d, "span_info": _dim_span(d),
        })

    # Cluster near-equal values: dual-unit pairs / repeats corroborate a dim.
    raw.sort(key=lambda c: c["value_mm"])
    clusters: List[List[Dict[str, Any]]] = []
    for c in raw:
        if clusters and abs(c["value_mm"] - clusters[-1][0]["value_mm"]) <= max(
            0.15, 0.006 * clusters[-1][0]["value_mm"]
        ):
            clusters[-1].append(c)
        else:
            clusters.append([c])
    candidates: List[Dict[str, Any]] = []
    for cl in clusters:
        units = {c["unit"] for c in cl}
        explicit = [c for c in cl if c["kind"] not in ("unknown", "linear")]
        # Canonical value: explicit-kind first, then mm-stated, then median.
        canon = explicit[0] if explicit else next(
            (c for c in cl if c["unit"] == "mm"), cl[len(cl) // 2])
        dual_kind = any(c["kind"] == "dual_unit_dimension" for c in cl)
        candidates.append({
            "value_mm": round(float(canon["value_mm"]), 3),
            "kind": canon["kind"],
            # A dual-unit callout states one value in two units
            # (validated upstream): corroborated even as a lone dim.
            "corroborated": len(units) > 1 or len(cl) > 1 or bool(explicit)
                            or dual_kind,
            "dual_unit": len(units) > 1 or dual_kind,
            "leader": any("leader" in str(c["dim"].get("source") or "")
                          or c["kind"] == "leader_dimension" for c in cl),
            "occurrences": len(cl),
            "raw_texts": [c["raw_text"] for c in cl],
            "members": cl,
        })
    candidates.sort(key=lambda c: -c["value_mm"])

    # Reject title-block years and lone uncorroborated mega-outliers: a real
    # envelope dim is corroborated (dual-unit / repeat / explicit kind) or at
    # least within a plausible ratio of the next-largest real dim.
    # Reject only values far above the corroborated bulk (a year and a
    # misparsed mega-value can both sit above the real envelope dim). Normal
    # gaps between spacing and thickness dims must never cascade.
    corroborated = [c["value_mm"] for c in candidates if c["corroborated"]]
    ref = max(corroborated) if corroborated else None
    kept: List[Dict[str, Any]] = []
    for i, c in enumerate(candidates):
        is_year = any(re.fullmatch(r"(19|20)\d\d", t.strip()) for t in c["raw_texts"])
        reason = None
        if ref is not None and not c["corroborated"] and c["value_mm"] > 4.0 * ref:
            reason = ("title-block year, not a dimension" if is_year else
                      "lone uncorroborated outlier >4x largest corroborated dimension")
        elif is_year and ref is not None and c["value_mm"] > 3.0 * ref:
            reason = "title-block year, not a dimension"
        elif (ref is None and i == 0 and len(candidates) > 1
              and c["value_mm"] > 4.0 * candidates[1]["value_mm"]):
            reason = ("title-block year, not a dimension" if is_year else
                      "lone uncorroborated outlier >4x next-largest dimension")
        if reason:
            rejected.append({"value_mm": c["value_mm"],
                             "raw_text": c["raw_texts"][0] if c["raw_texts"] else "",
                             "reason": reason})
        else:
            kept.append(c)
    return {"candidates": kept, "rejected": rejected}


def _usable_views(
    detected_views: List[Dict[str, Any]], geometry: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Orthographic views with bounds, excluding isometric and title strips."""
    sheet_h = float(geometry.get("image_height_px") or 0) or None
    views = []
    for v in detected_views:
        b = v.get("bounds") or {}
        if v.get("view_type") == "isometric" or not b:
            continue
        try:
            w, h, x, y = float(b["w"]), float(b["h"]), float(b["x"]), float(b["y"])
        except (KeyError, TypeError, ValueError):
            continue
        if w <= 20 or h <= 20:
            continue
        # Wide shallow strip along the sheet bottom is a title block, not a view.
        if sheet_h and y >= 0.80 * sheet_h and w / h > 2.5 and h < 0.16 * sheet_h:
            continue
        views.append({"view_type": v.get("view_type"), "x": x, "y": y, "w": w, "h": h,
                      "confidence": float(v.get("confidence", 0.7))})
    # A 'top' view at sheet scale shares one extent with the front width
    # and the other with the side width. An ordinate-dimension label
    # strip segments as a wide shallow 'top' matching neither; only a
    # gross (>40%) mismatch on the better orientation excludes it.
    by_type = {v["view_type"]: v for v in views}
    if all(k in by_type for k in ("front", "side", "top")):
        fw, sw = by_type["front"]["w"], by_type["side"]["w"]
        tw, th = by_type["top"]["w"], by_type["top"]["h"]
        if min(fw, sw, tw, th) > 0:
            err = min(max(abs(tw - fw) / fw, abs(th - sw) / sw),
                      max(abs(tw - sw) / sw, abs(th - fw) / fw))
            if err > 0.40:
                views = [v for v in views if v["view_type"] != "top"]
    return views


def _view_pairing(views: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Projection-alignment pairing: views sharing an x-range are vertically
    aligned (same width axis); sharing a y-range, horizontally aligned."""
    pairs = []
    for i, a in enumerate(views):
        for b in views[i + 1:]:
            xo = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
            yo = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
            if xo >= 0.6 * min(a["w"], b["w"]):
                pairs.append({"views": [a["view_type"], b["view_type"]],
                              "alignment": "vertical", "shared_axis": "width",
                              "overlap_frac": round(xo / min(a["w"], b["w"]), 3)})
            elif yo >= 0.6 * min(a["h"], b["h"]):
                pairs.append({"views": [a["view_type"], b["view_type"]],
                              "alignment": "horizontal", "shared_axis": "height",
                              "overlap_frac": round(yo / min(a["h"], b["h"]), 3)})
    return pairs


# ---------------------------------------------------------------------------
# Phase 14 round 2: dual-unit scale calibration + projection re-pairing.
#
# Catalog-crop sheets dimension with stacked/slash dual-unit labels and
# tick/leader terminators instead of arrowhead pairs, so dimension-line
# calibration finds no spans. The dual values themselves (mm primary,
# validated against their inch restatement upstream) plus measured
# geometry -- view extents, long-segment feature levels, opposing
# arrowhead spans -- calibrate the scale by consensus voting: a ratio
# is accepted only when >=3 distinct dual values match measured spans
# at that ratio within the unchanged +-0.5% gate (printed-rounding
# allowance for small values), uniquely beating any rival ratio.
# Envelope matches (value == view extent x scale) are reported with
# view/axis so callers can tag length/width/height. This is the
# binding side for sheet_segmenter.dual_unit_dims; the dimension-line
# parser (dim_line_parser.parse_vector_pdf_dimensions) is the hook
# that should consume it to set mm_per_pt before builders run.
# ---------------------------------------------------------------------------

def _view_extents(view: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    b = view.get("bounds") or {}
    try:
        w = float(view.get("w") or b.get("w"))
        h = float(view.get("h") or b.get("h"))
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return {"view_type": view.get("view_type"), "w": w, "h": h,
            "segs": view.get("segs") or []}


def _measured_spans(views: List[Dict[str, Any]],
                    arrowheads: Optional[List[Dict[str, Any]]],
                    thin_segs: Optional[List[Any]] = None,
                    ) -> List[Dict[str, Any]]:
    spans: List[Dict[str, Any]] = []
    # Dimension-line lengths: catalog crops terminate dims with ticks,
    # but the dimension line itself still spans the dimensioned extent.
    for s in thin_segs or []:
        try:
            x1, y1, x2, y2 = (float(s[0]), float(s[1]),
                              float(s[2]), float(s[3]))
        except (TypeError, ValueError, IndexError):
            continue
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        if max(dx, dy) >= 8.0 and min(dx, dy) <= 0.6:
            spans.append({"span": max(dx, dy), "kind": "dim_line",
                          "view_type": None,
                          "axis": "H" if dx >= dy else "V",
                          "tip1": [x1, y1], "tip2": [x2, y2]})
    for v in views:
        ev = _view_extents(v)
        if ev is None:
            continue
        for c in v.get("circles") or []:
            try:
                d = float(c.get("diameter"))
            except (TypeError, ValueError, AttributeError):
                continue
            if d >= 3.0:
                spans.append({"span": d, "kind": "circle_diameter",
                              "view_type": ev["view_type"], "axis": None})
        for s in ev["segs"]:
            try:
                x1, y1, x2, y2 = (float(s[0]), float(s[1]),
                                  float(s[2]), float(s[3]))
            except (TypeError, ValueError, IndexError):
                continue
            length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
            if length >= 6.0:
                spans.append({"span": length, "kind": "segment_length",
                              "view_type": ev["view_type"],
                              "axis": "H" if abs(x2 - x1) >= abs(y2 - y1)
                              else "V"})
        spans.append({"span": ev["w"], "kind": "view_extent",
                      "view_type": ev["view_type"], "axis": "H"})
        spans.append({"span": ev["h"], "kind": "view_extent",
                      "view_type": ev["view_type"], "axis": "V"})
        # Feature levels from long axis-aligned segments only (curve
        # tessellation produces short segments at every coordinate).
        for axis, levels in (("H", []), ("V", [])):
            for s in ev["segs"]:
                try:
                    x1, y1, x2, y2 = (float(s[0]), float(s[1]),
                                      float(s[2]), float(s[3]))
                except (TypeError, ValueError, IndexError):
                    continue
                if axis == "H" and abs(y2 - y1) <= 0.6 \
                        and abs(x2 - x1) >= 0.22 * ev["w"]:
                    levels.append(0.5 * (y1 + y2))
                if axis == "V" and abs(x2 - x1) <= 0.6 \
                        and abs(y2 - y1) >= 0.22 * ev["h"]:
                    levels.append(0.5 * (x1 + x2))
            clustered: List[float] = []
            for lv in sorted(levels):
                if not clustered or lv - clustered[-1] > 0.9:
                    clustered.append(lv)
            for i, a in enumerate(clustered[:40]):
                for b_ in clustered[i + 1:40]:
                    if b_ - a >= 3.0:
                        spans.append({
                            "span": b_ - a, "kind": "feature_levels",
                            "view_type": ev["view_type"],
                            "axis": "V" if axis == "H" else "H",
                            "levels": [round(a, 3), round(b_, 3)]})
    arrows = [a for a in (arrowheads or [])
              if isinstance(a, dict) and a.get("tip") and a.get("dir")]
    # Phase 42: bucket arrowheads by cross-track coordinate so dense
    # sheets do not pay O(A^2). A qualifying pair has cross-track
    # <=2.5 pt; for an H-dominant arrow (|dir_x|>=0.85) that bounds
    # |dy|<=2.5/0.85<3 pt, so 3 pt y-buckets +-1 contain every
    # possible partner (symmetrically x-buckets for V-dominant).
    # Diagonal arrows pair against all. The exact dot/span/cross
    # checks below are unchanged, and pairs are replayed in original
    # (i, j) order.
    def _arrow_bucket(a):
        try:
            _dx, _dy = float(a["dir"][0]), float(a["dir"][1])
            _tx, _ty = float(a["tip"][0]), float(a["tip"][1])
        except (TypeError, ValueError, IndexError):
            return None
        if abs(_dx) >= 0.85:
            return ("H", int(_ty // 3.0))
        if abs(_dy) >= 0.85:
            return ("V", int(_tx // 3.0))
        return ("D", 0)
    _buckets: Dict[Any, List[int]] = {}
    for _i, _a in enumerate(arrows):
        _bk = _arrow_bucket(_a)
        if _bk is not None:
            _buckets.setdefault(_bk, []).append(_i)
    _pair_idxs = set()
    for _i, _a in enumerate(arrows):
        _bk = _arrow_bucket(_a)
        if _bk is None:
            continue
        _cands = list(_buckets.get(("D", 0), []))
        if _bk[0] == "D":
            _cands = list(range(len(arrows)))
        else:
            for _off in (-1, 0, 1):
                _cands += _buckets.get((_bk[0], _bk[1] + _off), [])
        for _j in _cands:
            if _j > _i:
                _pair_idxs.add((_i, _j))
    for i, j in sorted(_pair_idxs):
        a, b_ = arrows[i], arrows[j]
        if True:
            try:
                dot = (float(a["dir"][0]) * float(b_["dir"][0])
                       + float(a["dir"][1]) * float(b_["dir"][1]))
                dx = float(b_["tip"][0]) - float(a["tip"][0])
                dy = float(b_["tip"][1]) - float(a["tip"][1])
            except (TypeError, ValueError, IndexError):
                continue
            span = (dx * dx + dy * dy) ** 0.5
            if dot > -0.9 or span < 3.0:
                continue
            # Tips must lie on one dimension line (cross-track small).
            cross = abs(dx * float(a["dir"][1]) - dy * float(a["dir"][0]))
            if cross > 2.5:
                continue
            spans.append({"span": span, "kind": "arrowhead_pair",
                          "view_type": None,
                          "axis": "H" if abs(dx) >= abs(dy) else "V",
                          "tip1": list(a["tip"]), "tip2": list(b_["tip"])})
    return spans


def calibrate_dual_unit_scale(
        views: List[Dict[str, Any]],
        dual_unit_dims: List[Dict[str, Any]],
        arrowheads: Optional[List[Dict[str, Any]]] = None,
        thin_segs: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Consensus scale (mm per view-coordinate unit) from dual-unit dims.

    `views` are segmenter views (w/h/segs in pt) or usable views
    (w/h in px); the returned mm_per_unit is in the same coordinate
    unit. Never guesses: ambiguous or <3-value consensus returns
    calibrated=False with the reason."""
    values: Dict[float, Dict[str, Any]] = {}
    for d in dual_unit_dims or []:
        if not isinstance(d, dict):
            continue
        v = d.get("mm", d.get("value_mm"))
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if v >= 1.0:
            values.setdefault(round(v, 3), d)
    spans = _measured_spans(views or [], arrowheads, thin_segs)
    result: Dict[str, Any] = {"calibrated": False, "mm_per_unit": None,
                              "residual_rel": None, "matches": [],
                              "envelope": [], "basis": "dual_unit_dims"}
    if len(values) < 3 or not spans:
        result["reason"] = (f"only {len(values)} distinct dual-unit "
                            f"value(s) / {len(spans)} measured span(s)")
        return result

    def _tol(v: float) -> float:
        # +-0.5% scale gate, with printed-rounding allowance (dual
        # values print to 0.1 mm / 0.01 in) for small values.
        return max(_SCALE_GATE_REL, 0.06 / v)

    # Phase 42 dense-sheet speed: the legacy seed loop was
    # O(seeds x values x spans) with seeds = values x spans, i.e.
    # quartic on vector-heavy sheets (a 962 s sheet profiled inside
    # this loop). Exact-preserving reductions only:
    #  * duplicate spans (same length/kind/view/axis) are one piece of
    #    evidence for scoring; keep the first occurrence.
    #  * for a seed scale, a value v can only match spans in the
    #    bisect window [v(1-tol)/seed, v(1+tol)/seed] -- the same
    #    candidate set the full scan tested, replayed in original
    #    span order so tie-breaking is unchanged.
    #  * if seeds x values still exceeds the work budget, thin seeds
    #    to a 0.1%-spaced subset. Thinning can only miss a consensus
    #    (honest calibrated=False / NEEDS), never loosen the +-0.5%
    #    residual/extent gates applied to any scale it does return.
    _seen_span = set()
    _dedup_spans = []
    for s in spans:
        _k = (round(s["span"], 3), s["kind"], s.get("view_type"),
              s.get("axis"))
        if _k in _seen_span:
            continue
        _seen_span.add(_k)
        _dedup_spans.append(s)
    spans = _dedup_spans
    result["n_spans_deduped"] = len(spans)
    import bisect as _bisect
    import os as _os
    import time as _time
    _order = sorted(range(len(spans)), key=lambda _i: spans[_i]["span"])
    _sorted_spans = [spans[_i]["span"] for _i in _order]
    seeds = sorted({round(v / s["span"], 6)
                    for v in values for s in spans if s["span"] >= 3.0})
    _budget = int(_os.environ.get("DIMEN3D_DUAL_SEED_BUDGET", "4000000"))
    if len(seeds) * max(1, len(values)) > _budget and seeds:
        _thinned = [seeds[0]]
        for _sd in seeds[1:]:
            if _sd > _thinned[-1] * 1.001:
                _thinned.append(_sd)
        result["seed_thinned"] = {"from": len(seeds), "to": len(_thinned)}
        seeds = _thinned
    _deadline_s = float(_os.environ.get(
        "DIMEN3D_DUAL_SCALE_BUDGET_S", "120"))
    _t0 = _time.monotonic()
    scored = []
    for _seed_i, seed in enumerate(seeds):
        if _seed_i and _seed_i % 8192 == 0 \
                and _time.monotonic() - _t0 > _deadline_s:
            result["reason"] = (
                f"dense sheet: dual-unit scale consensus exceeded "
                f"{_deadline_s:g}s work budget after {_seed_i}/"
                f"{len(seeds)} candidate scales ({len(spans)} measured "
                f"spans, {len(values)} values) — scale not calibrated, "
                f"clarification required rather than a guessed scale")
            result["budget_exceeded"] = True
            return result
        best_per_value: Dict[float, Dict[str, Any]] = {}
        for v in values:
            _tol_v = _tol(v)
            _lo = _bisect.bisect_left(
                _sorted_spans, v * (1.0 - _tol_v) / seed)
            _hi = _bisect.bisect_right(
                _sorted_spans, v * (1.0 + _tol_v) / seed)
            for _oi in sorted(_order[_lo:_hi]):
                s = spans[_oi]
                err = abs(v - seed * s["span"]) / v
                if err <= _tol_v:
                    cur = best_per_value.get(v)
                    cand = {**s, "value_mm": v, "rel_err": err,
                            "span": round(s["span"], 3)}
                    if cur is None or err < cur["rel_err"] or (
                            err == cur["rel_err"]
                            and s["kind"] == "view_extent"):
                        best_per_value[v] = cand
        if len(best_per_value) < 3:
            continue
        # Refined scale: median ratio of the matched values/spans.
        # Dimension-line / envelope / arrowhead spans are drawn to the
        # dimensioned extent; segment lengths, feature levels and
        # tessellated circle diameters are stroke-inset/coincidence
        # prone and bias the median, so they vote for consensus but
        # do not refine the scale when >=3 direct spans matched.
        _direct = [m for m in best_per_value.values()
                   if m["kind"] in ("view_extent", "dim_line",
                                    "arrowhead_pair")]
        _refine = _direct if len(_direct) >= 3 else list(
            best_per_value.values())
        ratios = sorted(m["value_mm"] / m["span"] for m in _refine)
        scale = ratios[len(ratios) // 2]
        matches = []
        for v, m in best_per_value.items():
            err = abs(v - scale * m["span"]) / v
            if err <= _tol(v):
                matches.append({**m, "rel_err": round(err, 6)})
        if len(matches) < 3:
            continue
        # Envelope extent evidence counts only values that can be a
        # part extent: a tiny value matching a whole view extent at a
        # tiny scale is a coincidence cluster, not calibration.
        _max_v = max(values) if values else 0.0
        extent_vals = {m["value_mm"] for m in matches
                       if m["kind"] == "view_extent"
                       and m["value_mm"] >= 0.25 * _max_v}
        # Feature-level coincidences alone can fake a consensus at a
        # wrong ratio; at least one envelope extent must match, and
        # a 3-value consensus needs two extent matches.
        if not extent_vals or (len(matches) < 4 and len(extent_vals) < 2):
            continue
        big = [m["rel_err"] for m in matches if m["value_mm"] >= 10.0]
        resid = max(big) if big else max(m["rel_err"] for m in matches)
        scored.append({"scale": scale, "matches": matches,
                       "distinct": len(matches),
                       "extent_distinct": len(extent_vals),
                       "residual_rel": resid})
    if not scored:
        result["reason"] = ("no scale ratio matches >=3 dual-unit values "
                            "within +-0.5%")
        return result
    scored.sort(key=lambda c: (-c["distinct"], -c["extent_distinct"],
                               c["residual_rel"]))
    best = scored[0]
    rivals = [c for c in scored[1:]
              if abs(c["scale"] - best["scale"]) / best["scale"] > 0.01]
    if rivals and rivals[0]["distinct"] >= best["distinct"] and \
            rivals[0]["extent_distinct"] >= best["extent_distinct"]:
        result["reason"] = (
            f"ambiguous dual-unit scale: {best['scale']:.4f} "
            f"({best['distinct']} values) vs {rivals[0]['scale']:.4f} "
            f"({rivals[0]['distinct']} values)")
        return result
    if best["residual_rel"] > _SCALE_GATE_REL:
        result["reason"] = (
            f"dual-unit scale residual {best['residual_rel'] * 100:.2f}% "
            f"exceeds +-0.5% gate")
        return result
    envelope = []
    seen_env = set()
    matched_values = {m["value_mm"] for m in best["matches"]}
    for s in spans:
        if s["kind"] != "view_extent":
            continue
        for v in matched_values:
            if abs(v - best["scale"] * s["span"]) / v <= _tol(v):
                key = (s["view_type"], s["axis"], v)
                if key not in seen_env:
                    seen_env.add(key)
                    envelope.append({"view_type": s["view_type"],
                                     "axis": s["axis"], "value_mm": v,
                                     "extent": round(s["span"], 3)})
    result.update({
        "calibrated": True, "mm_per_unit": round(best["scale"], 6),
        "residual_rel": round(best["residual_rel"], 6),
        "matches": sorted(best["matches"], key=lambda m: -m["value_mm"]),
        "envelope": envelope, "n_values": best["distinct"],
    })
    return result


def _repair_envelope_pairing(
        views: List[Dict[str, Any]],
        candidates: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Re-pair envelope values to views by projection when the first
    pairing fails the scale gate (stale pairing: largest candidate is
    the height, not the principal-view length).

    Searches every (principal view, value pair) assignment whose
    sx/sy agree within +-0.5%, requiring a companion view whose other
    extent matches a third candidate at the same scale (or no
    companion). Unique winner only; otherwise None."""
    vals = [c["value_mm"] for c in candidates]
    if len(vals) < 2 or not views:
        return None
    scored = []
    for v in views:
        if v["view_type"] not in ("top", "front", "side", "section"):
            continue
        for a in vals:
            for b in vals:
                if a == b:
                    continue
                sx, sy = a / v["w"], b / v["h"]
                resid = abs(sx - sy) / max(sx, sy)
                if resid > _SCALE_GATE_REL:
                    continue
                scale = 0.5 * (sx + sy)
                # Companion consistency: another view sharing an extent
                # must predict a candidate value on its other extent.
                companion = None
                consistent = True
                for comp in views:
                    if comp is v:
                        continue
                    for shared, other in ((comp["w"], comp["h"]),
                                          (comp["h"], comp["w"])):
                        if abs(shared * scale - a) <= max(0.1, 0.005 * a) \
                                or abs(shared * scale - b) <= max(
                                    0.1, 0.005 * b):
                            pred = other * scale
                            hit = next((c for c in vals
                                        if abs(c - pred) <= max(
                                            0.15, 0.005 * pred)), None)
                            if hit is not None:
                                companion = {"view_type": comp["view_type"],
                                             "value_mm": hit}
                            else:
                                consistent = False
                if not consistent:
                    continue
                scored.append({
                    "view_type": v["view_type"], "w_value": a,
                    "h_value": b, "scale": scale, "residual_rel": resid,
                    "companion": companion,
                    "score": (0 if companion else 1, resid),
                })
    # A companion view must corroborate the scale: a single view's
    # exact aspect match can coincide with an ambiguous candidate
    # (annotation-inflated bounds), so it never re-pairs alone.
    scored = [s for s in scored if s["companion"]]
    if not scored:
        return None
    scored.sort(key=lambda s: s["score"])
    best = scored[0]
    # Uniqueness: no rival assignment of different values to the same
    # view at a different scale.
    rivals = [s for s in scored[1:]
              if (s["w_value"], s["h_value"]) != (best["w_value"],
                                                  best["h_value"])
              and abs(s["scale"] - best["scale"]) / best["scale"] > 0.01
              and s["score"][0] == best["score"][0]]
    if rivals:
        return None
    return best


def _tag_envelope(
    detected_views: List[Dict[str, Any]],
    dims: List[Dict[str, Any]],
    geometry: Dict[str, Any],
    default_unit: str,
) -> Dict[str, Any]:
    """Tag length/width/height with provenance; ambiguous roles stay untagged."""
    cand_info = _linear_candidates(dims, default_unit)
    candidates = cand_info["candidates"]
    descriptors = _descriptor_evidence(dims, geometry, default_unit)
    views = _usable_views(detected_views, geometry)
    pairing = _view_pairing(views)
    tags: Dict[str, Optional[Dict[str, Any]]] = {"length": None, "width": None, "height": None}
    ambiguous: List[str] = []

    def _set(role: str, value: float, provenance: str, **extra: Any) -> bool:
        cur = tags[role]
        if cur is not None:
            if abs(cur["value_mm"] - value) <= max(0.1, _SCALE_GATE_REL * value):
                return True  # agreeing cross-check
            ambiguous.append(
                f"{role}: conflicting tags {cur['value_mm']:g} mm ({cur['provenance']}) "
                f"vs {value:g} mm ({provenance})")
            tags[role] = None
            return False
        tags[role] = {"value_mm": round(float(value), 3), "provenance": provenance, **extra}
        return True

    # Tier 1: explicit kind tags.
    for c in candidates:
        role = {"length": "length", "width": "width", "height": "height",
                "thickness": "height", "wall_thickness": "height"}.get(c["kind"])
        if role:
            _set(role, c["value_mm"], "explicit_kind")

    # Tier 2: bound dimension spans vs view extents.
    bound = []
    for c in candidates:
        for m in c["members"]:
            si = m.get("span_info")
            if si and si["axis"]:
                bound.append({"value_mm": c["value_mm"], "span": si["span"],
                              "axis": si["axis"], "view_type": si["view_type"],
                              "tip1": m["dim"].get("tip1"),
                              "tip2": m["dim"].get("tip2")})
    scale_info: Dict[str, Any] = {"calibrated": False, "residual_rel": None,
                                  "basis": None}
    if bound:
        # Per-view scale from bound dims; inliers must agree within +-0.5%.
        ratios = sorted(b["value_mm"] / b["span"] for b in bound)
        med = ratios[len(ratios) // 2]
        inliers = [b for b in bound
                   if abs(b["value_mm"] / b["span"] - med) <= _SCALE_GATE_REL * med]
        if len(inliers) >= 2:
            resid = max(abs(b["value_mm"] / b["span"] - med) / med for b in inliers)
            scale_info = {"calibrated": True, "residual_rel": round(resid, 6),
                          "mm_per_span_unit": round(med, 6), "basis": "bound_dim_spans",
                          "n_inliers": len(inliers)}
        role_by_view_axis = {
            ("top", "H"): "length", ("top", "V"): "width",
            ("front", "H"): "length", ("front", "V"): "height",
            ("side", "H"): "width", ("side", "V"): "height",
            ("section", "H"): "length", ("section", "V"): "height",
        }
        by_view = {v["view_type"]: v for v in views}
        # Bound dims without a view assignment resolve by tip midpoint:
        # the uniquely nearest view (within a quarter of its size) owns
        # the dimension line. Ambiguous proximity stays unassigned.
        for b in bound:
            if b["view_type"] in by_view or not (b.get("tip1") and b.get("tip2")):
                continue
            try:
                mx = 0.5 * (float(b["tip1"][0]) + float(b["tip2"][0]))
                my = 0.5 * (float(b["tip1"][1]) + float(b["tip2"][1]))
            except (TypeError, ValueError, IndexError):
                continue
            dists = []
            for v in views:
                dx = max(v["x"] - mx, 0.0, mx - (v["x"] + v["w"]))
                dy = max(v["y"] - my, 0.0, my - (v["y"] + v["h"]))
                dists.append(((dx * dx + dy * dy) ** 0.5, v))
            dists.sort(key=lambda t: t[0])
            if dists and dists[0][0] <= 0.25 * max(dists[0][1]["w"],
                                                   dists[0][1]["h"]) and (
                    len(dists) == 1 or dists[1][0] > dists[0][0] + 20.0):
                b["view_type"] = dists[0][1]["view_type"]
                b["view_resolved_by_tips"] = True
        # Largest bound span per (view, axis): the envelope dim on that
        # axis, used to cross-check annotation-inflated view extents.
        max_span: Dict[Any, float] = {}
        for b in bound:
            key = (b["view_type"], b["axis"])
            max_span[key] = max(max_span.get(key, 0.0), b["span"])
        # End-view axial envelope (round part seen end-on): the front
        # view is the circular face -- its H envelope bound dim equals
        # a diameter descriptor (OD) and its V envelope bound dim is
        # the other cross-section extent (e.g. across-flats), while a
        # thin side companion row-aligned with it carries the axial
        # width on its minor axis.  The generic role map would tag
        # both front-V and side-H as "height" and the conflict would
        # leave height untagged (placeholder downstream).  With all
        # three bound envelope spans + diameter evidence + shared
        # front/side height extent, the assignment is determined:
        # length=OD, width=front-V cross-section, height=axial width.
        # Any missing element leaves the generic conflict untouched.
        _consumed_bound: set = set()
        _front_v = by_view.get("front")
        _side_v = by_view.get("side")
        if _front_v is not None and _side_v is not None \
                and _side_v["w"] < 0.35 * _side_v["h"] \
                and abs(_side_v["h"] - _front_v["h"]) \
                <= 0.15 * max(_front_v["h"], _side_v["h"]) \
                and descriptors["diameters"] \
                and all(tags[r] is None
                        for r in ("length", "width", "height")):
            def _env_bound(vt_: str, axis_: str):
                view_ = by_view.get(vt_)
                if view_ is None:
                    return None
                extent_ = view_["w"] if axis_ == "H" else view_["h"]
                cands_ = [b for b in bound
                          if b["view_type"] == vt_ and b["axis"] == axis_
                          and b["span"] >= 0.82 * extent_]
                return max(cands_, key=lambda b: b["span"]) \
                    if cands_ else None
            _fh = _env_bound("front", "H")
            _fv = _env_bound("front", "V")
            _sh = _env_bound("side", "H")
            _od = descriptors["diameters"][0]["value_mm"]
            if _fh is not None and _fv is not None and _sh is not None \
                    and abs(_fh["value_mm"] - _od) \
                    <= max(0.1, _SCALE_GATE_REL * _od) \
                    and _fv["value_mm"] < _fh["value_mm"] \
                    and _sh["value_mm"] < _fv["value_mm"]:
                _set("length", _fh["value_mm"],
                     "end_view_diameter_envelope",
                     view_type="front", axis="H",
                     diameter_mm=_od)
                _set("width", _fv["value_mm"],
                     "end_view_cross_section_envelope",
                     view_type="front", axis="V")
                _set("height", _sh["value_mm"],
                     "end_view_axial_width_envelope",
                     view_type="side", axis="H")
                _consumed_bound = {id(_fh), id(_fv), id(_sh)}
        for b in bound:
            if id(b) in _consumed_bound:
                continue
            vt = b["view_type"]
            view = by_view.get(vt) if vt else None
            if view is None or (vt, b["axis"]) not in role_by_view_axis:
                continue
            extent = view["w"] if b["axis"] == "H" else view["h"]
            # Never tag/calibrate from a span whose implied scale disagrees
            # with the inlier scale: that is a mismatched pairing.
            if scale_info["calibrated"] and abs(
                b["value_mm"] / b["span"] - med) > _SCALE_GATE_REL * med:
                ambiguous.append(
                    f"bound dim {b['value_mm']:g} mm in {vt} view rejected: implied scale "
                    f"disagrees with bound-dim scale by >0.5% (mismatched pairing)")
                continue
            # Span ~= view extent on this axis -> envelope dimension.
            # View bounds include annotations, so a scale-inlier span
            # that is the largest bound span on this view/axis and
            # reaches >=82% of the (inflated) extent is also envelope
            # evidence; a non-largest span never tags by this route.
            is_largest = b["span"] >= max_span.get((vt, b["axis"]), 0.0) - 1e-9
            scale_inlier = scale_info["calibrated"] and abs(
                b["value_mm"] / b["span"] - med) <= _SCALE_GATE_REL * med
            if b["span"] >= 0.90 * extent or (
                    is_largest and scale_inlier
                    and 0.82 * extent <= b["span"] <= 1.05 * extent):
                # A thin side profile's minor-axis envelope is thickness.
                role = role_by_view_axis[(vt, b["axis"])]
                if vt == "side" and b["axis"] == "H" and view["w"] < 0.35 * view["h"]:
                    role = "height"
                _set(role, b["value_mm"],
                     "bound_span_vs_view_extent", view_type=vt, axis=b["axis"],
                     span=round(b["span"], 2), view_extent=round(extent, 2),
                     largest_on_axis=is_largest)

    # Tier 2c (Phase 14 round 2): dual-unit scale calibration +
    # leader/dual envelope. When the caller supplies segmenter
    # dual_unit_dims (mm-primary pairs), consensus-match them against
    # view extents/levels; a calibrated scale tags envelope roles
    # from extent matches, and leader-sourced candidates whose value
    # equals a view extent x scale tag that axis's role (leader dims
    # dimension the envelope without a dimension-line span).
    dual_cal = None
    if geometry.get("dual_unit_dims") and views:
        # Section/detail regions from raster hatch detection are often
        # annotation-inflated blobs; when true ortho views exist they
        # must not vote in scale consensus.
        ortho = [v for v in views
                 if v["view_type"] in ("top", "front", "side")]
        dual_cal = calibrate_dual_unit_scale(
            ortho or views, geometry["dual_unit_dims"],
            geometry.get("arrowheads"), geometry.get("thin_segs"))
        if dual_cal["calibrated"]:
            if not scale_info["calibrated"]:
                scale_info = {
                    "calibrated": True,
                    "residual_rel": dual_cal["residual_rel"],
                    "mm_per_span_unit": dual_cal["mm_per_unit"],
                    "basis": "dual_unit_dims_consensus",
                    "n_inliers": dual_cal["n_values"],
                    "envelope": dual_cal["envelope"],
                }
            role_by_view_axis = {
                ("top", "H"): "length", ("top", "V"): "width",
                ("front", "H"): "length", ("front", "V"): "height",
                ("side", "H"): "width", ("side", "V"): "height",
                ("section", "H"): "length", ("section", "V"): "height",
            }
            for env in dual_cal["envelope"]:
                role = role_by_view_axis.get((env["view_type"], env["axis"]))
                if not role:
                    continue
                cur = tags[role]
                if cur is not None and abs(
                        cur["value_mm"] - env["value_mm"]) > max(
                        0.1, _SCALE_GATE_REL * env["value_mm"]) and \
                        cur["provenance"] == "bound_span_vs_view_extent":
                    # A bound span whose implied scale disagrees with
                    # the dual consensus was a mismatched label/line
                    # pairing (e.g. inch secondary bound to a long
                    # line); the consensus envelope wins, disclosed.
                    ambiguous.append(
                        f"{role}: bound-span tag {cur['value_mm']:g} mm "
                        f"replaced by dual-unit envelope "
                        f"{env['value_mm']:g} mm (span pairing "
                        f"disagrees with consensus scale)")
                    tags[role] = None
                _set(role, env["value_mm"], "dual_unit_envelope_match",
                     view_type=env["view_type"], axis=env["axis"],
                     view_extent=round(env["extent"], 2))
            scale_dual = dual_cal["mm_per_unit"]
            for c in candidates:
                if not (c.get("leader") or c.get("dual_unit")):
                    continue
                for v in views:
                    for axis, extent in (("H", v["w"]), ("V", v["h"])):
                        if abs(c["value_mm"] - extent * scale_dual) <= max(
                                0.1, _SCALE_GATE_REL * c["value_mm"]):
                            role = role_by_view_axis.get(
                                (v["view_type"], axis))
                            if role and tags[role] is None:
                                _set(role, c["value_mm"],
                                     "leader_dim_envelope_match",
                                     view_type=v["view_type"], axis=axis,
                                     view_extent=round(extent, 2))

    # Tier 2b: round-part envelope from diameter descriptor + elevation
    # extents. A square-ish end view (OD face) projection-aligned with a
    # companion elevation sharing the OD extent: the elevation's other
    # extent / OD extent ratio must match axial-length / diameter for
    # the largest diameter and largest linear candidate, uniquely and
    # within 5%. Hole diameters (quantity-prefixed, or smaller than the
    # OD) and spacing dims can never satisfy all gates together.
    diameters = descriptors["diameters"]
    if diameters and candidates and tags["length"] is None:
        od = diameters[0]["value_mm"]
        axial = candidates[0]["value_mm"]
        scored_od = []
        for end in views:
            if end["view_type"] not in ("top", "front", "side"):
                continue
            if not (0.88 <= end["w"] / end["h"] <= 1.14):
                continue
            end_extent = 0.5 * (end["w"] + end["h"])
            for comp in views:
                if comp is end or comp["view_type"] not in (
                        "front", "side", "section"):
                    continue
                xo = min(end["x"] + end["w"], comp["x"] + comp["w"]) \
                    - max(end["x"], comp["x"])
                yo = min(end["y"] + end["h"], comp["y"] + comp["h"]) \
                    - max(end["y"], comp["y"])
                if not (xo >= 0.6 * min(end["w"], comp["w"])
                        or yo >= 0.6 * min(end["h"], comp["h"])):
                    continue
                for shared, other in ((comp["h"], comp["w"]),
                                      (comp["w"], comp["h"])):
                    if abs(shared - end_extent) > 0.12 * end_extent:
                        continue
                    ratio = other / end_extent
                    if ratio < 0.2 or ratio > 4.0 or 0.87 < ratio < 1.15:
                        continue
                    resid = abs(axial / od - ratio) / ratio
                    scored_od.append((resid, end, comp, ratio))
        scored_od.sort(key=lambda t: t[0])
        if scored_od:
            best_resid, end_v, comp_v, ratio = scored_od[0]
            margin = (scored_od[1][0] - best_resid
                      if len(scored_od) > 1 else 1.0)
            conflicts = any(
                tags[r] is not None
                and abs(tags[r]["value_mm"] - v) > max(0.1, 0.005 * v)
                for r, v in (("width", od), ("height", od)))
            if best_resid <= 0.05 and margin >= 0.03 and not conflicts:
                prov = "diameter_plus_elevation_extent_crosscheck"
                _set("length", axial, prov, view_type=comp_v["view_type"],
                     diameter_mm=od, extent_ratio=round(ratio, 4),
                     residual_rel=round(best_resid, 4))
                _set("width", od, prov, view_type=end_v["view_type"],
                     diameter_mm=od)
                _set("height", od, prov, view_type=end_v["view_type"],
                     diameter_mm=od)

    # Tier 3: unbound cross-checks (unique winner required).
    principal = max(
        (v for v in views if v["view_type"] in ("top", "front")),
        key=lambda v: v["w"] * v["h"], default=None)
    if tags["length"] is None and candidates:
        top = candidates[0]
        second = candidates[1]["value_mm"] if len(candidates) > 1 else None
        if top["corroborated"] or second is None or top["value_mm"] <= 2.5 * second:
            _set("length", top["value_mm"], "largest_corroborated_candidate"
                 if top["corroborated"] else "largest_candidate")
        else:
            ambiguous.append(
                f"length: largest candidate {top['value_mm']:g} mm is uncorroborated and "
                f">2.5x the next candidate; envelope ambiguous")

    rejected_roles: List[str] = []
    # A top principal shows length x width; a front principal shows
    # length x height. Aspect-tag whichever role that view actually shows.
    aspect_role = "width" if (principal and principal["view_type"] == "top") else "height"
    if tags[aspect_role] is None and tags["length"] is not None and principal is not None:
        length = tags["length"]["value_mm"]
        sx = length / principal["w"]
        scored = []
        for c in candidates:
            if c["value_mm"] > length * 1.001:
                continue
            sy = c["value_mm"] / principal["h"]
            resid = abs(sx - sy) / max(sx, sy)
            scored.append((resid, c))
        scored.sort(key=lambda t: t[0])
        if scored:
            best_resid, best = scored[0]
            margin = (scored[1][0] - best_resid) if len(scored) > 1 else 1.0
            # View bounds include annotations, so aspect residuals of a true
            # pairing can reach ~15%; uniqueness margin is the discriminator.
            # Downstream tight-outline calibration still enforces +-0.5%.
            if best_resid <= 0.20 and margin >= 0.05:
                _set(aspect_role, best["value_mm"], "aspect_consistent_candidate",
                     view_type=principal["view_type"],
                     aspect_residual_rel=round(best_resid, 4))
            else:
                rejected_roles.append(aspect_role)
                ambiguous.append(
                    f"{aspect_role}: no unique aspect-consistent candidate for "
                    f"{principal['view_type']} view (best {best['value_mm']:g} mm at "
                    f"{best_resid * 100:.1f}% aspect residual, margin {margin * 100:.1f} pts)")

    if tags["height"] is None and tags["length"] is not None and principal is not None:
        # Aligned companion view (front/side paired with principal by
        # projection alignment): its minor extent predicts thickness/height.
        companions = [v for v in views if v is not principal
                      and v["view_type"] in ("front", "side")]
        aligned = []
        for v in companions:
            xo = min(principal["x"] + principal["w"], v["x"] + v["w"]) - max(principal["x"], v["x"])
            yo = min(principal["y"] + principal["h"], v["y"] + v["h"]) - max(principal["y"], v["y"])
            if xo >= 0.6 * min(principal["w"], v["w"]) or yo >= 0.6 * min(principal["h"], v["h"]):
                aligned.append(v)
        if aligned:
            comp = max(aligned, key=lambda v: v["w"] * v["h"])
            scale_p = tags["length"]["value_mm"] / principal["w"]
            pred = min(comp["w"], comp["h"]) * scale_p
            used = {tags[r]["value_mm"] for r in ("length", "width") if tags[r]}
            scored = sorted(
                ((abs(c["value_mm"] - pred) / max(pred, 1e-9), c) for c in candidates
                 if c["value_mm"] not in used and c["value_mm"] < tags["length"]["value_mm"]),
                key=lambda t: t[0])
            if scored:
                best_resid, best = scored[0]
                margin = (scored[1][0] - best_resid) if len(scored) > 1 else 1.0
                # Minor extents are proportionally far more annotation-inflated
                # than principal aspects, so this cross-check stays strict.
                if best_resid <= 0.08 and margin >= 0.05:
                    _set("height", best["value_mm"], "companion_minor_extent",
                         view_type=comp["view_type"], predicted_mm=round(pred, 2))
                elif "height" not in rejected_roles:
                    rejected_roles.append("height")

    # Tier 3b: stock-thickness descriptor (t= / THK / 'N mm thick').
    # Stock thickness is NOT overall height on a bent/stepped part, so
    # it tags height only with extent evidence: (a) a plate face
    # (length+width tagged, no companion elevation, no bend evidence,
    # stock thinner than the face), or (b) an aligned companion
    # elevation whose minor extent predicts the stock value. Otherwise
    # the stock tag is recorded separately and height stays untagged.
    stock = descriptors["stock_thickness"]
    ambiguous.extend(descriptors["stock_ambiguous"])
    if stock is not None and tags["height"] is None and principal is not None:
        stock_mm = stock["value_mm"]
        companions = [v for v in views if v is not principal
                      and v["view_type"] in ("front", "side", "section")]
        bend_evidence = any(d.get("kind") == "angle" for d in dims) or any(
            re.search(r"\bbend\b", str(t.get("text", "") if isinstance(t, dict)
                                      else t), re.IGNORECASE)
            for t in geometry.get("texts") or [])
        tagged_height = False
        # A larger unexplained linear candidate between stock and face
        # size may be the overall height of a stepped part (hub pilot,
        # boss): stock is then NOT overall height.  Keep the stock tag
        # separate and leave height untagged for clarification.
        _face_min = min(tags["length"]["value_mm"],
                        tags["width"]["value_mm"]) if (
            tags["length"] and tags["width"]) else None
        _step_candidate = _face_min is not None and any(
            stock_mm + max(0.1, 0.01 * stock_mm) < c["value_mm"]
            < 0.5 * _face_min and c.get("corroborated")
            for c in candidates)
        if _step_candidate:
            ambiguous.append(
                f"stock thickness {stock_mm:g} mm is tagged, but a larger "
                f"linear candidate may be the overall height of a stepped "
                f"part; height not equated with stock")
        if (principal["view_type"] == "top" and tags["length"]
                and tags["width"] and not companions and not bend_evidence
                and not _step_candidate
                and stock_mm < min(tags["length"]["value_mm"],
                                   tags["width"]["value_mm"])):
            tagged_height = _set(
                "height", stock_mm, "stock_thickness_descriptor_plate_face",
                raw_texts=stock["raw_texts"])
        elif tags["length"]:
            scale_p = tags["length"]["value_mm"] / principal["w"]
            for comp in companions:
                xo = min(principal["x"] + principal["w"], comp["x"] + comp["w"]) \
                    - max(principal["x"], comp["x"])
                yo = min(principal["y"] + principal["h"], comp["y"] + comp["h"]) \
                    - max(principal["y"], comp["y"])
                if not (xo >= 0.6 * min(principal["w"], comp["w"])
                        or yo >= 0.6 * min(principal["h"], comp["h"])):
                    continue
                pred = min(comp["w"], comp["h"]) * scale_p
                if pred > 0 and abs(pred - stock_mm) <= 0.15 * stock_mm:
                    tagged_height = _set(
                        "height", stock_mm,
                        "stock_thickness_descriptor_companion_extent",
                        view_type=comp["view_type"],
                        predicted_mm=round(pred, 2),
                        raw_texts=stock["raw_texts"])
                    break
        if tagged_height and "height" in rejected_roles:
            rejected_roles.remove("height")

    # Phase 14 round 2: projection re-pairing. When the inferred
    # pairing fails the scale gate (or width never tagged) the
    # largest candidate may be the height while the principal view
    # shows two smaller extents. Search all view/value assignments
    # for a unique sx~=sy pairing with companion consistency; only
    # inferred/untagged roles are re-paired, explicit tags stand.
    _inferred_prov = ("largest_corroborated_candidate", "largest_candidate",
                      "aspect_consistent_candidate",
                      "companion_minor_extent")
    _pairing_failed = principal is not None and candidates and (
        tags["width"] is None or tags["length"] is None or (
            tags["length"] and tags["width"]
            and principal["view_type"] == "top"
            and abs(tags["length"]["value_mm"] / principal["w"]
                    - tags["width"]["value_mm"] / principal["h"])
            / max(tags["length"]["value_mm"] / principal["w"],
                  tags["width"]["value_mm"] / principal["h"])
            > _SCALE_GATE_REL))
    if _pairing_failed and all(
            tags[r] is None
            or tags[r]["provenance"].split("+")[0] in _inferred_prov
            for r in ("length", "width", "height")):
        repair = _repair_envelope_pairing(views, candidates)
        if repair is not None:
            role_pair = {"top": ("length", "width"),
                         "front": ("length", "height"),
                         "section": ("length", "height"),
                         "side": ("width", "height")}[repair["view_type"]]
            for role, value in zip(role_pair, (repair["w_value"],
                                               repair["h_value"])):
                tags[role] = {
                    "value_mm": round(float(value), 3),
                    "provenance": "repaired_projection_pairing",
                    "view_type": repair["view_type"],
                    "residual_rel": round(repair["residual_rel"], 6)}
                if role in rejected_roles:
                    rejected_roles.remove(role)
            if repair.get("companion"):
                rest = [r for r in ("length", "width", "height")
                        if r not in role_pair]
                if rest and tags[rest[0]] is None:
                    tags[rest[0]] = {
                        "value_mm": round(
                            float(repair["companion"]["value_mm"]), 3),
                        "provenance": "repaired_projection_pairing",
                        "view_type": repair["companion"]["view_type"],
                        "residual_rel": round(repair["residual_rel"], 6)}
                    if rest[0] in rejected_roles:
                        rejected_roles.remove(rest[0])
            if not scale_info["calibrated"]:
                scale_info = {
                    "calibrated": True,
                    "residual_rel": round(repair["residual_rel"], 6),
                    "mm_per_span_unit": round(repair["scale"], 6),
                    "basis": "repaired_projection_pairing",
                    "view_type": repair["view_type"],
                }

    # Scale consistency of the final pairing: try the swapped assignment and
    # reject (never calibrate) a grossly mismatched inferred pairing.
    if (tags["length"] and tags["width"] and principal is not None
            and principal["view_type"] == "top"):
        length, width = tags["length"]["value_mm"], tags["width"]["value_mm"]
        def _resid(a: float, b: float) -> float:
            sx_, sy_ = a / principal["w"], b / principal["h"]
            return abs(sx_ - sy_) / max(sx_, sy_)
        resid, resid_swap = _resid(length, width), _resid(width, length)
        if resid_swap <= _SCALE_GATE_REL and resid > _SCALE_GATE_REL and resid_swap < resid / 3:
            tags["length"], tags["width"] = tags["width"], tags["length"]
            tags["length"]["provenance"] += "+repaired_swap"
            tags["width"]["provenance"] += "+repaired_swap"
            length, width, resid = width, length, resid_swap
        inferred = all(t["provenance"].split("+")[0] in (
            "largest_corroborated_candidate", "largest_candidate",
            "aspect_consistent_candidate") for t in (tags["length"], tags["width"]))
        if resid > 0.40 and inferred:
            ambiguous.append(
                f"width: envelope/view pairing rejected (aspect residual "
                f"{resid * 100:.1f}%); refusing to calibrate on mismatched pairing")
            tags["width"] = None
            if "width" not in rejected_roles:
                rejected_roles.append("width")
        elif not scale_info["calibrated"]:
            scale_info = {"calibrated": resid <= _SCALE_GATE_REL,
                          "residual_rel": round(resid, 6),
                          "sx_mm_per_px": round(length / principal["w"], 6),
                          "sy_mm_per_px": round(width / principal["h"], 6),
                          "basis": "envelope_vs_principal_view_bounds",
                          "note": ("view bounds include annotations; tight-outline "
                                   "calibration must still pass +-0.5%")}

    return {
        "tags": tags,
        "candidates_mm": [c["value_mm"] for c in candidates],
        "rejected_candidates": cand_info["rejected"],
        "view_pairing": pairing,
        "usable_views": views,
        "scale": scale_info,
        "ambiguous": ambiguous,
        "rejected_roles": rejected_roles,
        "stock_thickness": descriptors["stock_thickness"],
        "diameter_evidence": descriptors["diameters"],
        "dual_unit_calibration": dual_cal,
    }


def analyze_multiview(
    geometry: Dict[str, Any],
    extracted_dims: List[Dict[str, Any]],
    projection: str = "third_angle",
    default_unit: str = "mm",
    image_path: Optional[Any] = None,
    strict_blind: bool = True,
) -> Dict[str, Any]:
    """Identify orthographic views, check projection consistency, and flag missing info."""
    regions = geometry.get("view_regions", [])
    texts = geometry.get("texts", [])
    circles = geometry.get("circles", [])
    counts = geometry.get("counts", {})
    bbox = geometry.get("bbox")
    source_type = geometry.get("source_type", "raster")

    # Detect explicit view labels with STRICT word boundaries & exclude title-block standards (e.g. "DIN ISO 2768-mK")
    import re

    view_patterns = {
        "front": [r"\bfront\s*view\b", r"\belevation\b", r"\bview\s+a\b"],
        "top": [r"\btop\s*view\b", r"\bplan\s*view\b"],
        "side": [r"\bside\s*view\b", r"\bright\s*view\b", r"\bleft\s*view\b", r"\bend\s*view\b"],
        "isometric": [r"\bisometric\b", r"\biso\s*view\b", r"\b3d\s*view\b"],
        "section": [r"\bsection\s*[a-z]\s*-\s*[a-z]\b", r"\bsec\.?\s*[a-z]\s*-\s*[a-z]\b", r"^\s*[a-z]\s*-\s*[a-z]\s*$"],
    }
    standard_ignore = re.compile(r"\b(din\s*iso|iso\s*\d+|din\s*\d+|proj\.?\s*methode|en\s*\d+)\b", re.IGNORECASE)

    detected_views: List[Dict[str, Any]] = []
    found_labels: set[str] = set()

    # Auto-detect First-Angle Projection from DIN 6 T1 / Proj.methode 1
    for t in texts:
        raw_t = str(t.get("text", ""))
        if re.search(r"proj\.?\s*methode\s*1|din\s*6\s*t1|first\s*angle", raw_t, re.IGNORECASE):
            projection = "first_angle"

    for t in texts:
        raw_t = str(t.get("text", "")).strip()
        if not raw_t or standard_ignore.search(raw_t):
            continue
        txt_l = raw_t.lower()
        for vname, pats in view_patterns.items():
            if any(re.search(p, txt_l) for p in pats) and vname not in found_labels:
                found_labels.add(vname)
                detected_views.append({
                    "view_type": vname,
                    "detection_source": "text_label",
                    "label": raw_t,
                    "label_x": t.get("x"),
                    "label_y": t.get("y"),
                    "confidence": 0.92,
                })

    # Merge CV layout-classified regions onto text-label views using SPATIAL PROXIMITY to the label (x, y) first!
    hints = geometry.get("detected_views_hint", [])
    if hints:
        if not detected_views:
            detected_views = list(hints)
        else:
            import math as _m
            used_hint_idx: set[int] = set()
            for v in detected_views:
                if v.get("bounds"):
                    continue
                lx, ly = v.get("label_x"), v.get("label_y")
                if lx is not None and ly is not None:
                    cands = [(i, h) for i, h in enumerate(hints) if i not in used_hint_idx and h.get("bounds")]
                    if cands:
                        def _dist_lb(hb: Dict[str, Any]) -> float:
                            bx0, by0 = float(hb["x"]), float(hb["y"])
                            bx1, by1 = bx0 + float(hb["w"]), by0 + float(hb["h"])
                            return _m.hypot(max(bx0 - float(lx), 0.0, float(lx) - bx1), max(by0 - float(ly), 0.0, float(ly) - by1))
                        best_i, best_h = min(cands, key=lambda ih: _dist_lb(ih[1]["bounds"]))
                        v["bounds"] = best_h["bounds"]
                        used_hint_idx.add(best_i)
            # Fallback match remaining unbound text views by view_type
            for v in detected_views:
                if v.get("bounds"):
                    continue
                for i, h in enumerate(hints):
                    if i not in used_hint_idx and h.get("bounds") and h.get("view_type") == v["view_type"]:
                        v["bounds"] = h["bounds"]
                        used_hint_idx.add(i)
                        break
            existing_types = {v["view_type"] for v in detected_views}
            for i, h in enumerate(hints):
                if i not in used_hint_idx and h["view_type"] not in existing_types:
                    detected_views.append(h)
                    existing_types.add(h["view_type"])

    # If still no views, fall back to contour region layout
    if not detected_views:
        if len(regions) >= 3:
            names = ["front", "top", "side"]
            for i, r in enumerate(regions[:3]):
                detected_views.append({
                    "view_type": names[i],
                    "detection_source": "layout_region",
                    "bounds": r,
                    "confidence": 0.65,
                })
        elif len(regions) == 2:
            for i, r in enumerate(regions[:2]):
                detected_views.append({
                    "view_type": "front" if i == 0 else "top",
                    "detection_source": "layout_region",
                    "bounds": r,
                    "confidence": 0.62,
                })
        else:
            detected_views.append({
                "view_type": "front",
                "detection_source": "single_view_assumed",
                "bounds": bbox,
                "confidence": 0.70,
            })

    view_types = {v["view_type"] for v in detected_views}
    warnings: List[str] = []
    inconsistencies: List[str] = []
    missing_info: List[str] = []

    if len(view_types) == 1:
        warnings.append(
            "Single orthographic view detected. Depth / thickness cannot be inferred from geometry alone—verify explicitly before 3D reconstruction."
        )
        missing_info.append("Height / thickness (3rd dimension) requires explicit confirmation.")

    if "side" not in view_types and "top" not in view_types and len(view_types) < 2:
        missing_info.append("Missing Top and Side orthographic projections for full cross-view verification.")

    if counts.get("section_lines", 0) > 0 and "section" not in view_types:
        warnings.append("Diagonal hatching (section lines) detected—review whether internal cavities or bores exist.")

    if counts.get("hidden_lines", 0) > 0:
        warnings.append(
            f"{counts.get('hidden_lines')} dashed/hidden line segments detected—verify internal holes, steps, or pockets."
        )

    # Envelope/thickness tagging from bound spans, explicit kinds, and
    # cross-checked candidates (ambiguous roles stay untagged).
    envelope = _tag_envelope(detected_views, extracted_dims, geometry, default_unit)
    env_tags = envelope["tags"]

    # Check if we have explicit dimensions for key roles
    dim_kinds = {d.get("kind") for d in extracted_dims}
    if not extracted_dims:
        missing_info.append(
            "No explicit dimension text was extracted. Verify all primary dimensions manually before generating the CAD solid."
        )
    else:
        if env_tags["length"] is None and "diameter" not in dim_kinds \
                and not envelope.get("diameter_evidence"):
            missing_info.append("Primary length or outer diameter not explicitly tagged.")
        if env_tags["height"] is None and "hole_depth" not in dim_kinds:
            stock = envelope.get("stock_thickness")
            if stock:
                # Stock is tagged; overall height is the open question.
                # Never report thickness as missing when t= evidence
                # exists, and never equate stock with bent height.
                missing_info.append(
                    f"Part height not explicitly tagged — stock thickness "
                    f"{stock['value_mm']:g} mm is tagged from descriptor "
                    f"({'; '.join(stock['raw_texts'][:2])}), but no elevation "
                    f"extent cross-check proves overall height equals stock "
                    f"thickness.")
            else:
                missing_info.append("Part thickness / height not explicitly tagged.")

    # Cross-check DXF actual geometry bbox vs explicit dimensions when available
    if source_type in ("vector_dxf", "vector_svg") and bbox:
        if extracted_dims:
            big_dims = [
                _to_mm(float(d["value"]), d.get("unit", default_unit))
                for d in extracted_dims
                if d.get("kind") in ("length", "width", "unknown", "diameter")
            ]
            if big_dims:
                max_dim = max(big_dims)
                max_bbox = max(bbox["width"], bbox["height"])
                if max_bbox > 0 and max_dim > 0:
                    ratio = max_dim / max_bbox
                    if ratio < 0.25 or ratio > 4.0:
                        inconsistencies.append(
                            f"Scale mismatch detected: largest vector extent is {max_bbox:.1f} units while largest annotated dimension is {max_dim:.1f} mm. Drawing may be scaled."
                        )

    # Build a sensible initial ParametricModelSpec strictly prioritizing explicit dimensions
    suggested = _infer_parameters(geometry, extracted_dims, default_unit, projection, envelope)
    # A seeded display value that matches real tagged evidence elsewhere
    # (stock-thickness descriptor, diameter descriptor) is not an
    # assumption: it must never block as 'seeded for display only'.
    # Diameter evidence suppresses a seeded width/height only when the
    # other cross-section role is already tagged with that diameter
    # (round section proven on one axis); stock evidence suppresses a
    # seeded height duplicate (the height-untagged blocker above still
    # stands until an extent cross-check tags it).
    _dia_values = [d["value_mm"]
                   for d in envelope.get("diameter_evidence") or []]
    def _tagged_dia(role: str) -> List[float]:
        tag = env_tags.get(role)
        if not tag:
            return []
        return [ev for ev in _dia_values
                if abs(tag["value_mm"] - ev) <= max(0.1, 0.005 * ev)]
    _evidence_by_role = {
        "length": [],
        "width": _tagged_dia("height"),
        "height": _tagged_dia("width") + (
            [envelope["stock_thickness"]["value_mm"]]
            if envelope.get("stock_thickness") else []),
    }
    for k_def in suggested.pop("_assumed_defaults_used", []):
        if any(abs(float(suggested.get(k_def) or -1) - ev)
               <= max(0.1, 0.005 * ev)
               for ev in _evidence_by_role.get(k_def, [])):
            continue
        if (k_def in ("length", "width", "height")
                and suggested.get(k_def) in envelope["candidates_mm"]):
            missing_info.append(
                f"Primary '{k_def}' dimension could not be tagged unambiguously from "
                f"dimension/view evidence (seeded {suggested.get(k_def):g} mm for display "
                f"only — engineer confirmation required; no scale calibration on this pairing)."
            )
        else:
            missing_info.append(
                f"Primary '{k_def}' dimension was not extracted from the drawing (UI placeholder only — engineer confirmation required)."
            )

    # True general-purpose multi-view geometric reconstruction (replaces blind custom_profile silhouette extrusion!)
    section_profile = None
    circular_info = None
    ortho_corr = None
    if source_type in ("raster", "pdf") and image_path is not None and (len(view_types) >= 2 or "section" in view_types):
        try:
            from pathlib import Path as _P
            from app.services.section_geometry import (
                correlate_orthographic_extents,
                extract_circular_and_bolt_patterns,
                extract_section_profile,
            )

            img_p = _P(str(image_path))
            ortho_corr = correlate_orthographic_extents(detected_views, extracted_dims)
            inconsistencies.extend(ortho_corr.get("inconsistencies", []))
            views_map = ortho_corr.get("views_with_bounds", {})

            # First detect circular/concentric companion features in Front/Top BEFORE deciding if section revolve is valid!
            front_b = views_map.get("front") or views_map.get("top") or bbox
            circular_info = extract_circular_and_bolt_patterns(img_p, front_b, circles, scale_mm_per_px=None)
            has_circ_comp = bool(circular_info and circular_info.get("has_concentric_rings"))

            # Pick the best section view candidate (explicit 'section', else view with hatched cues / side)
            sec_bounds = views_map.get("section") or (views_map.get("side") if counts.get("section_lines", 0) > 0 else None)
            if sec_bounds is None and has_circ_comp and views_map.get("side"):
                sec_bounds = views_map.get("side")

            if sec_bounds is not None:
                # Diameter evidence from spec-table/title descriptors
                # (letter-dim catalog sheets: values live in the
                # table, not as Ø dims) joins the explicit dims so
                # section scale can lock on the outer diameter.
                _sec_dims = list(extracted_dims)
                _have_dia = {
                    round(_to_mm(float(d["value"]),
                                 d.get("unit", default_unit)), 2)
                    for d in extracted_dims
                    if d.get("kind") in _DIAMETER_KINDS
                    and isinstance(d.get("value"), (int, float))}
                for _de in envelope.get("diameter_evidence") or []:
                    if round(float(_de["value_mm"]), 2) not in _have_dia:
                        _sec_dims.append({
                            "kind": "diameter",
                            "value": float(_de["value_mm"]),
                            "unit": "mm",
                            "raw_text": _de.get("raw_text") or "",
                            "confidence": 0.8,
                            "source": _de.get("provenance"),
                        })
                # A calibrated envelope scale in image px (bound-dim
                # spans / dual consensus / repaired pairing) is a
                # verified section scale; envelope-vs-bounds aspect
                # scale is not (bounds include annotations).
                _env_scale = envelope.get("scale") or {}
                _sec_scale = None
                if _env_scale.get("calibrated") and _env_scale.get(
                        "basis") in ("bound_dim_spans",
                                     "dual_unit_dims_consensus",
                                     "repaired_projection_pairing"):
                    _sec_scale = _env_scale.get("mm_per_span_unit")
                section_profile = extract_section_profile(
                    img_p,
                    sec_bounds,
                    _sec_dims,
                    scale_mm_per_px=_sec_scale,
                    has_circular_companion=has_circ_comp,
                )
                # Guard: never scale an outer envelope from a small internal hole/bore Ø when far larger
                # explicit linear dimensions exist on the same drawing (e.g. Ø15 bore inside an 80×40×35 part!).
                if section_profile is not None and section_profile.get("scale_verified"):
                    max_lin = max(
                        (
                            _to_mm(float(d["value"]), d.get("unit", default_unit))
                            for d in extracted_dims
                            if d.get("unit") != "deg" and d.get("kind") != "diameter"
                            and float(d.get("confidence", 0.8)) >= 0.45
                            and 5.0 <= float(d.get("value", 0)) <= 5000.0
                        ),
                        default=0.0,
                    )
                    sp_od = float(section_profile.get("outer_diameter_mm", 0.0))
                    if max_lin > 0.0 and sp_od < max_lin * 0.40:
                        logger.info("Rejected section scale lock (OD %.1f mm << max linear %.1f mm — likely an inner bore Ø).", sp_od, max_lin)
                        section_profile = None

            scale_est = section_profile["scale_mm_per_px"] if section_profile else None
            if scale_est:
                circular_info = extract_circular_and_bolt_patterns(img_p, front_b, circles, scale_mm_per_px=scale_est)

            # Build parametric feature graph whenever multi-view or sectional geometry exists!
            if section_profile is not None or len(views_map) >= 2:
                fg: Dict[str, Any] = {
                    "source": "multiview_section_reconstruction",
                    "section_extracted": bool(section_profile is not None),
                    "ortho_views_used": sorted(views_map.keys()),
                }
                if section_profile is not None:
                    fg["revolve_segments"] = section_profile["segments"]
                    fg["revolve_axis"] = "Y"
                    fg["symmetry_score"] = section_profile["symmetry_score"]
                    fg["hatch_detected"] = section_profile["use_hatch"]
                    fg["scale_verified"] = section_profile["scale_verified"]
                    missing_info.extend(section_profile.get("missing_dimensions", []))
                    max_od = float(section_profile["outer_diameter_mm"])
                    rev_len = float(section_profile["total_length_mm"])
                    suggested["outer_diameter"] = round(max_od, 2)
                    suggested["inner_diameter"] = round(float(section_profile["min_bore_mm"]), 2)
                    suggested["width"] = round(max(10.0, rev_len), 2)
                    suggested["length"] = round(max(10.0, max_od), 2)
                    suggested["height"] = round(max(10.0, max_od), 2)

                    # Mounting base/feet are modeled only on evidence,
                    # never from view proportions alone: annotation-
                    # inflated or page-sized view bounds otherwise
                    # invent a foot+ribs on plain collars/bushings.
                    # Evidence = front height clearly exceeds the
                    # revolved OD AND that height snaps to an explicit
                    # linear dimension (within 5%), or the sheet text
                    # names a base/foot/flange/rib. Otherwise the
                    # excess height is a precise clarification and no
                    # foot geometry is fabricated.
                    _foot_text = " ".join(
                        str(t.get("text", "") if isinstance(t, dict)
                            else t) for t in texts).lower()
                    _foot_named = bool(re.search(
                        r"\b(mounting\s+(?:foot|base|flange)|base\s+plate"
                        r"|foot|flange|rib)\b", _foot_text))
                    if ortho_corr.get("h_over_w") and ortho_corr["h_over_w"] > 1.15:
                        est_h = round(max_od * min(1.5, float(ortho_corr["h_over_w"])), 1)
                        exp_lin = sorted({
                            _to_mm(float(d["value"]), d.get("unit", default_unit))
                            for d in extracted_dims
                            if d.get("unit") != "deg" and d.get("kind") != "diameter"
                            and float(d.get("confidence", 0.8)) >= 0.50
                            and 10.0 <= float(d.get("value", 0)) <= 2000.0
                        })
                        _height_snapped = False
                        if exp_lin:
                            cand_h = min(exp_lin, key=lambda v: abs(v - est_h))
                            if abs(cand_h - est_h) <= max(2.0, est_h * 0.05):
                                est_h = cand_h
                                _height_snapped = True
                        if est_h > max_od + 6.0 and not (
                                _height_snapped or _foot_named):
                            missing_info.append(
                                "Front-view height exceeds the revolved "
                                "outer diameter (ratio "
                                f"{float(ortho_corr['h_over_w']):.2f}) but "
                                "no explicit overall-height dimension or "
                                "mounting foot/base callout confirms a "
                                "base — confirm foot existence, thickness "
                                "& hole spacing; not modeled from "
                                "proportions alone.")
                        elif est_h > max_od + 6.0:
                            base_w = max_od
                            if exp_lin:
                                cand_w = [v for v in exp_lin if max_od * 0.85 <= v <= max_od * 1.45 and abs(v - est_h) > 4.0]
                                if cand_w:
                                    base_w = max(cand_w)
                            base_d = max(rev_len, base_w * 0.65)
                            if exp_lin:
                                cand_d = [v for v in exp_lin if rev_len * 0.8 <= v <= max_od * 1.35 and v not in (est_h, base_w)]
                                if cand_d:
                                    base_d = min(cand_d, key=lambda v: abs(v - base_d))
                            bt = max(8.0, min(28.0, round(est_h * 0.09, 1)))
                            drop = round(est_h - max_od / 2.0, 2)
                            fg["base_plate"] = {
                                "enabled": True,
                                "width_x": round(base_w, 2),
                                "depth_y": round(base_d, 2),
                                "thickness_z": bt,
                                "center_to_bottom_z": drop,
                                "barrel_overlap": 4.0,
                                "bolt_count": 4,
                                "bolt_diameter_mm": round(max(6.0, min(16.0, base_w * 0.06)), 1),
                            }
                            fg["ribs"] = {"enabled": True, "thickness": max(6.0, round(bt * 0.6, 1))}
                            suggested["length"] = round(base_w, 2)
                            suggested["width"] = round(base_d, 2)
                            suggested["height"] = round(est_h, 2)
                            missing_info.append("Base mounting foot thickness, hole spacing & rib thickness inferred from orthographic proportions — verify against drawing.")
                else:
                    # Pure multi-view prismatic part (no hatched section detected)
                    fw_mm = float(suggested.get("length", 100.0))
                    h_ratio = float(ortho_corr["h_over_w"]) if ortho_corr.get("h_over_w") else 0.75
                    d_ratio = float(ortho_corr["d_over_w"]) if ortho_corr.get("d_over_w") else 0.50
                    # Only estimate height/width from view proportions when NOT explicitly extracted!
                    assumed_set = set(suggested.get("_assumed_defaults_used") or [])
                    if "height" in assumed_set and h_ratio > 0.2:
                        suggested["height"] = round(max(10.0, fw_mm * h_ratio), 2)
                    if "width" in assumed_set and d_ratio > 0.15:
                        suggested["width"] = round(max(10.0, fw_mm * d_ratio), 2)
                    # Demand a section only when internal geometry is actually
                    # undetermined. Fully dimensioned prismatic parts and
                    # through-hole-only parts need no section view.
                    _dims_complete = all(env_tags[r] is not None
                                         for r in ("length", "width", "height"))
                    _internal_text = " ".join(
                        str(t.get("text", "")) for t in texts).lower()
                    _undetermined_internal = bool(re.search(
                        r"\b(blind|cavity|pocket|internal bore|bore depth)\b",
                        _internal_text)) or (
                        "hole_depth" in dim_kinds and not _dims_complete)
                    _through_holes_only = bool(
                        dim_kinds & {"diameter", "thread"}) and not _undetermined_internal
                    if _undetermined_internal or not (_dims_complete or _through_holes_only or (
                        suggested.get("part_type") == "plate_with_holes"
                        and (suggested.get("holes") or int(suggested.get("hole_pattern_count") or 0) > 0)
                        and not counts.get("hidden_lines")
                    )):
                        missing_info.append("No hatched sectional view detected — internal bores/cavities require manual confirmation or section view.")

                if circular_info and circular_info.get("bolt_patterns"):
                    fg["bolt_patterns"] = circular_info["bolt_patterns"]
                    if not any(bp.get("verified") for bp in circular_info["bolt_patterns"]):
                        missing_info.append("Bolt-circle PCD and hole diameters require explicit scale confirmation.")

                has_complex_mv = bool(section_profile or fg.get("base_plate") or fg.get("ribs") or fg.get("bolt_patterns"))
                has_explicit_plate_holes = bool(
                    suggested.get("part_type") == "plate_with_holes"
                    and (suggested.get("holes") or (suggested.get("hole_pattern_type") not in (None, "none") and int(suggested.get("hole_pattern_count") or 0) > 0))
                )
                if (has_complex_mv or not has_explicit_plate_holes) \
                        and (suggested.get("feature_graph") or {}).get(
                            "source") != "end_view_collar_flats":
                    suggested["part_type"] = "multiview_feature_graph"
                    suggested["feature_graph"] = fg
                    suggested["hole_pattern_type"] = "none"
                    suggested["hole_pattern_count"] = 0
                    suggested["classification_note"] = (
                        f"Multi-view CAD feature reconstruction using {len(views_map)} orthographic/section views "
                        f"({'revolve from section profile' if section_profile else 'prismatic multi-view extrude'}"
                        f"{' + mounting base/ribs' if fg.get('base_plate') else ''}"
                        f"{' + bolt circle' if fg.get('bolt_patterns') else ''}). "
                        "Silhouette extrusion bypassed."
                    )
                elif (suggested.get("feature_graph") or {}).get(
                        "source") == "end_view_collar_flats":
                    suggested["classification_note"] = (
                        "End-view collar: disc with OD flats and "
                        "through bore from spec-table envelope/"
                        "diameter evidence; threaded holes and "
                        "split geometry remain precise questions.")
                else:
                    # Preserve explicit plate hole pattern on plain multi-view plates (never drop cut holes!)
                    suggested["feature_graph"] = fg
                    suggested["classification_note"] = (
                        f"Multi-view prismatic plate using {len(views_map)} orthographic views; "
                        f"preserved explicit {suggested.get('hole_pattern_count')}× Ø{suggested.get('hole_pattern_diameter')} mm hole pattern."
                    )
        except Exception as exc:
            logger.warning("Multi-view section geometry extraction failed: %s", exc)
            warnings.append(f"Section geometry extraction failed ({exc}); manual verification required.")
            missing_info.append("Section profile could not be extracted — verify internal geometry and dimensions manually.")

    # Never inject hardcoded component-family magic-number dimensions into customer drawings.
    # (Legacy heuristic classifier removed from product reconstruction path; missing dimensions
    #  MUST surface as NEEDS CLARIFICATION instead of silently substituting template sizes.)

    # Never overwrite a multi-view drawing with blind custom_profile silhouette extrusion!
    if suggested.get("part_type") == "custom_profile" and (len(view_types) >= 2 or "section" in view_types):
        suggested["part_type"] = "multiview_feature_graph"
        suggested["feature_graph"] = suggested.get("feature_graph") or {"source": "multiview_guard"}
        suggested["classification_note"] = (
            "Multi-view/section drawing detected: blocked flat silhouette extrusion (custom_profile). "
            "Verify missing dimensions to refine the multi-view solid."
        )

    # Phase 13: one precise depth question when that is the sole blocker class.
    missing_info = consolidate_depth_clarifications(missing_info)
    # Phase 14: thread-depth / chamfer-size echoes -> one precise question.
    missing_info = consolidate_thread_chamfer_clarifications(missing_info)

    # Uncalibrated qualitative evidence completeness index (NOT a probability of CAD accuracy!).
    conf = 0.50
    if source_type in ("vector_dxf", "vector_svg"):
        conf += 0.25
    elif counts.get("lines", 0) > 4:
        conf += 0.12
    if extracted_dims:
        conf += min(0.18, 0.04 * len(extracted_dims))
    if len(view_types) >= 2:
        conf += 0.08
    if missing_info:
        conf -= min(0.20, 0.05 * len(missing_info))
    conf = round(max(0.20, min(0.96, conf)), 2)
    evidence_level = "High" if (conf >= 0.78 and not missing_info) else ("Moderate" if conf >= 0.55 else "Low")

    # Build Universal DrawingIR BEFORE returning parameters (explicit evidence gates & strategy reason!)
    from app.services.drawing_ir import (
        build_drawing_ir,
        decide_reconstruction_strategy,
        evaluate_revolve_evidence,
    )
    has_circ_ir = bool(
        (circular_info and circular_info.get("has_concentric_rings"))
        or (source_type in ("vector_dxf", "vector_svg") and len(circles) >= 2)
    )
    has_comp_ir = bool(len(view_types - {"isometric"}) >= 2)
    has_hatch_ir = bool(section_profile and section_profile.get("use_hatch"))
    sym_ir = float(section_profile.get("symmetry_score", 0.0)) if section_profile else 0.0
    ev = evaluate_revolve_evidence(
        has_circular_view=has_circ_ir,
        has_companion_view=has_comp_ir,
        has_true_periodic_hatch=has_hatch_ir,
        symmetry_score=sym_ir,
    )
    has_depth_ir = bool(
        ("side" in view_types or "top" in view_types or "section" in view_types)
        or any(d.get("kind") in ("height", "thickness", "wall_thickness", "hole_depth") for d in extracted_dims)
    )
    strat = decide_reconstruction_strategy(
        evidence=ev,
        has_non_rect_profile=(suggested.get("part_type") == "custom_profile"),
        has_depth_constraint=has_depth_ir,
        has_prismatic_envelope=True,
        missing_info=missing_info,
    )
    ir_features: List[Dict[str, Any]] = [
        {
            "id": "base_body",
            "feature_type": "revolved_body" if ev["is_revolve_justified"] and section_profile else "outer_envelope",
            "operation": "add",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 1.0, 0.0] if ev["is_revolve_justified"] and section_profile else [0.0, 0.0, 1.0],
            "source_view": "section" if section_profile else "front",
            "explicit_or_inferred": "explicit" if (section_profile and section_profile.get("scale_verified")) else "inferred",
            "confidence": conf,
            "params": {
                "length_mm": suggested.get("length"),
                "width_mm": suggested.get("width"),
                "height_mm": suggested.get("height"),
                "outer_diameter_mm": suggested.get("outer_diameter"),
            },
        }
    ]
    if section_profile and section_profile.get("has_internal_bore"):
        ir_features.append({
            "id": "central_bore",
            "feature_type": "central_bore",
            "operation": "subtract",
            "position_mm": [0.0, 0.0, 0.0],
            "orientation": [0.0, 1.0, 0.0],
            "source_view": "section",
            "explicit_or_inferred": "explicit" if section_profile.get("scale_verified") else "inferred",
            "confidence": conf,
            "params": {"diameter_mm": section_profile.get("min_bore_mm", 0.0)},
        })
    drawing_ir = build_drawing_ir(
        source_type=source_type,
        projection=projection,
        units=default_unit,
        views=detected_views,
        dimensions=extracted_dims,
        features=ir_features,
        evidence=ev,
        strategy_info=strat,
        consistency={
            "inconsistencies": inconsistencies,
            "h_over_w": ortho_corr.get("h_over_w") if ortho_corr else None,
            "d_over_w": ortho_corr.get("d_over_w") if ortho_corr else None,
        },
        missing_info=missing_info,
        scale_mm_per_px=section_profile["scale_mm_per_px"] if section_profile else None,
        scale_verified=bool(section_profile and section_profile.get("scale_verified")),
    )

    return {
        "projection": projection,
        "projection_label": "Third-Angle Projection (ISO/ASME)" if projection == "third_angle" else "First-Angle Projection (ISO)",
        "detected_views": detected_views,
        "view_count": len(detected_views),
        "warnings": warnings,
        "inconsistencies": inconsistencies,
        "missing_info": missing_info,
        "confidence_score": conf,
        "evidence_level": evidence_level,
        "confidence_note": "Uncalibrated heuristic evidence completeness score (not an accuracy probability).",
        "suggested_parameters": suggested,
        "section_profile": section_profile,
        "circular_features": circular_info,
        "orthographic_correlation": ortho_corr,
        "envelope_tagging": envelope,
        "drawing_ir": drawing_ir,
    }


def _infer_parameters(
    geometry: Dict[str, Any],
    dims: List[Dict[str, Any]],
    default_unit: str,
    projection: str,
    envelope: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    circles = geometry.get("circles", [])
    bbox = geometry.get("bbox")
    source_type = geometry.get("source_type", "raster")

    # Classify explicit dimensions in mm
    lengths, widths, heights, diameters, fillets, chamfers, thicks = [], [], [], [], [], [], []
    unknowns = []

    for d in dims:
        # Never seed primary dimensions from flagged low-confidence OCR outliers (like glued "1025" or "21702.5")
        if float(d.get("confidence", 0.8)) < 0.45:
            continue
        v = _to_mm(float(d["value"]), d.get("unit", default_unit))
        if v <= 0.1 or v > 9000.0:
            continue
        k = d.get("kind", "unknown")
        if k == "length":
            lengths.append(v)
        elif k == "width":
            widths.append(v)
        elif k == "height":
            heights.append(v)
        elif k == "diameter":
            diameters.append(v)
        elif k == "fillet_radius":
            fillets.append(v)
        elif k == "chamfer":
            chamfers.append(v)
        elif k in ("wall_thickness", "thickness"):
            thicks.append(v)
        elif k == "unknown" and d.get("unit") != "deg":
            unknowns.append(v)

    # Seed candidates are the sanitized linear candidates (dual-unit deduped,
    # title-block years / diameter restatements / lone outliers removed), so a
    # copyright year or inch restatement can never seed the envelope.
    if envelope is None:
        envelope = _tag_envelope([], dims, geometry, default_unit)
    env_tags = envelope["tags"]
    unknowns_sorted = list(envelope["candidates_mm"])

    # Primary dimensions strictly from explicit callouts or vector DXF/SVG geometry (flag any missing!)
    assumed_defaults: List[str] = []
    length = lengths[0] if lengths else None
    width = widths[0] if widths else None
    height = heights[0] if heights else (thicks[0] if thicks else None)

    # Tagged envelope roles (bound-span / cross-checked) win over seeding.
    if env_tags["length"] is not None:
        length = env_tags["length"]["value_mm"]
    if env_tags["width"] is not None:
        width = env_tags["width"]["value_mm"]
    if env_tags["height"] is not None:
        height = env_tags["height"]["value_mm"]

    bbox_seeded = set()
    if length is None and source_type in ("vector_dxf", "vector_svg") and bbox and bbox["width"] >= 1:
        length = round(float(bbox["width"]), 2)
        bbox_seeded.add("length")
    if width is None and source_type in ("vector_dxf", "vector_svg") and bbox and bbox["height"] >= 1:
        width = round(float(bbox["height"]), 2)
        bbox_seeded.add("width")

    # Phase 16: ranked-unknown seeding is a display guess, not evidence.
    # The 2nd-largest unknown is routinely a hole-spacing dimension
    # (e.g. 28 mm spacing seeded as width on a 34x21 housing), so any
    # width/height that came only from rank order — not an explicit
    # kind, envelope tag, or vector bbox — is an assumed default and
    # must block as "seeded for display only" downstream.
    seeded_unknown = set()
    if length is None and len(unknowns_sorted) >= 1:
        length = unknowns_sorted[0]
        seeded_unknown.add("length")
    if width is None and len(unknowns_sorted) >= 2:
        width = unknowns_sorted[1]
        seeded_unknown.add("width")
    if height is None and len(unknowns_sorted) >= 3 and unknowns_sorted[2] <= (length or 100) * 0.6:
        height = unknowns_sorted[2]
        seeded_unknown.add("height")

    # Envelope roles whose pairing evidence was examined and rejected are
    # assumed defaults even when a display seed exists: downstream scale
    # calibration must never run on a mismatched envelope/view pairing (the
    # 93-98% sx/sy residual failure mode).
    rejected_roles = set(envelope.get("rejected_roles") or [])
    for role, val in (("length", length), ("width", width), ("height", height)):
        if (val and env_tags[role] is None and role not in bbox_seeded
                and (role == "length" or role in rejected_roles
                     or role in seeded_unknown)):
            assumed_defaults.append(role)

    if not (length and length > 0):
        assumed_defaults.append("length")
        length = 100.0
    if not (width and width > 0):
        assumed_defaults.append("width")
        width = 60.0
    if not (height and height > 0):
        assumed_defaults.append("height")
        height = 12.0
    length = round(float(length), 2)
    width = round(float(width), 2)
    height = round(float(height), 2)

    # Decide part type
    part_type = "plate_with_holes"
    outer_d = 80.0
    inner_d = 0.0
    if len(diameters) >= 2 and max(diameters) >= 40 and not lengths:
        part_type = "cylinder_flange"
        outer_d = round(max(diameters), 2)
        inner_d = round(sorted(diameters)[len(diameters) // 2], 2)
    elif len(circles) >= 2 and source_type == "vector_dxf":
        radii = sorted([c["radius"] for c in circles], reverse=True)
        if radii[0] * 2 >= max(length, width) * 0.85:
            part_type = "cylinder_flange"
            outer_d = round(radii[0] * 2, 2)
            inner_d = round(radii[1] * 2, 2) if len(radii) > 1 else round(outer_d * 0.4, 2)

    # Hole pattern inference — respect explicit quantity prefixes (1x, 2x, 4x, etc.)!
    # NEVER invent 4 corner holes for a "1xØ18" callout (root cause of HB_15 5-body split).
    explicit_hole_qty: Optional[int] = None
    for d in dims:
        if d.get("kind") != "diameter" or float(d.get("confidence", 0.8)) < 0.45:
            continue
        notes_s = str(d.get("notes") or "")
        m_cnt = re.search(r"count\s*:\s*(\d+)", notes_s, re.IGNORECASE)
        if m_cnt:
            explicit_hole_qty = int(m_cnt.group(1))
            break
        for fld in (d.get("raw_text"), d.get("label")):
            m_q = re.search(r"\b(\d+)\s*[x×\-]\s*(?:holes?\s*)?(?:Ø|ø|∅|Φ|φ|dia\.?)\s*\d", str(fld or ""), re.IGNORECASE)
            if m_q:
                explicit_hole_qty = int(m_q.group(1))
                break
        if explicit_hole_qty is not None:
            break

    hole_pattern_type = "none"
    hole_pattern_count = 0
    hole_pattern_diameter = 8.0
    if part_type == "cylinder_flange":
        hole_pattern_type = "circular"
        hole_pattern_count = explicit_hole_qty if explicit_hole_qty else (max(4, min(12, len(circles) - 1)) if len(circles) > 2 else 4)
        hole_pattern_diameter = round(min(diameters), 2) if diameters else 8.0
    elif explicit_hole_qty is not None and diameters:
        hd_cand = round(min(diameters), 2)
        if explicit_hole_qty == 1:
            hole_pattern_type = "linear"
            hole_pattern_count = 1
            hole_pattern_diameter = hd_cand
        elif explicit_hole_qty == 2:
            hole_pattern_type = "linear"
            hole_pattern_count = 2
            hole_pattern_diameter = hd_cand
        elif explicit_hole_qty == 4 and hd_cand < min(length, width) * 0.40:
            hole_pattern_type = "corners"
            hole_pattern_count = 4
            hole_pattern_diameter = hd_cand
        elif explicit_hole_qty >= 3:
            hole_pattern_type = "linear"
            hole_pattern_count = explicit_hole_qty
            hole_pattern_diameter = hd_cand
    elif len(circles) >= 4 and not diameters:
        hole_pattern_type = "corners"
        hole_pattern_count = 4
        hole_pattern_diameter = 8.0
    elif diameters and min(diameters) <= min(length, width) * 0.25:
        hole_pattern_type = "linear"
        hole_pattern_count = 1
        hole_pattern_diameter = round(min(diameters), 2)

    # End-view axial envelope (round part end-on): circles in the
    # raster/CV geometry are the bore/OD/flat outlines, not a plate
    # hole pattern -- never invent corner holes there.  Only an
    # explicit quantity-prefixed hole callout may pattern holes.
    if explicit_hole_qty is None and str(
            (env_tags.get("height") or {}).get("provenance")
            or "").startswith("end_view_"):
        hole_pattern_type = "none"
        hole_pattern_count = 0

    # Explicit holes from vector DXF circles when few circles exist
    explicit_holes: List[Dict[str, Any]] = []
    if source_type == "vector_dxf" and 0 < len(circles) <= 12 and part_type == "plate_with_holes" and bbox:
        cx_mid = (bbox["min_x"] + bbox["max_x"]) / 2.0
        cy_mid = (bbox["min_y"] + bbox["max_y"]) / 2.0
        for idx, c in enumerate(circles):
            d = round(float(c["diameter"]), 2)
            if 0.5 <= d <= min(length, width) * 0.9:
                explicit_holes.append({
                    "id": f"hole_{idx + 1}",
                    "label": f"Hole {idx + 1} (Ø{d:g})",
                    "x": round(float(c["cx"] - cx_mid), 2),
                    "y": round(float(c["cy"] - cy_mid), 2),
                    "diameter": d,
                    "depth": None,
                    "pattern": None,
                    "count": 1,
                })
        if explicit_holes:
            hole_pattern_type = "none"
            hole_pattern_count = 0

    # End-view collar with OD flats: front circular face (OD +
    # across-flats cross-section) + thin side companion (axial
    # width) + a bore diameter descriptor determine a disc with
    # two flats and a through bore.  Threaded mounting holes /
    # split geometry stay precise questions (missing_info from
    # the spec-table issues); nothing else is invented.
    collar = None
    _prov = {r: str((env_tags.get(r) or {}).get("provenance") or "")
             for r in ("length", "width", "height")}
    if _prov["length"] == "end_view_diameter_envelope" \
            and _prov["width"] == "end_view_cross_section_envelope" \
            and _prov["height"] == "end_view_axial_width_envelope" \
            and 0 < width < length and 0 < height < length:
        _bore = None
        for _de in envelope.get("diameter_evidence") or []:
            _v = float(_de.get("value_mm") or 0.0)
            if 0 < _v < length - 5.0 and "bore" in str(
                    _de.get("raw_text") or "").lower():
                _bore = _v
                break
        if _bore is None:
            # Diameter evidence is deduped by value, so a bare
            # leader restatement can shadow the spec-table
            # "Bore ... N" cell.  Search the raw dim/text stream
            # for an explicit bore descriptor value.
            _bore_vals = set()
            _texts = [str(d.get("raw_text") or d.get("label") or "")
                      for d in dims]
            _texts += [str(t.get("text", "") if isinstance(t, dict)
                           else t)
                       for t in geometry.get("texts") or []]
            for _txt in _texts:
                for _m in re.finditer(
                        r"bore(?:\s+diameter)?\b[^0-9]{0,24}"
                        r"(\d+(?:\.\d+)?)\s*(mm|in\.?|\")?"
                        r"|(\d+(?:\.\d+)?)\s*(mm|in\.?|\")?\s*"
                        r"bore\b", _txt, re.IGNORECASE):
                    _raw = _m.group(1) or _m.group(3)
                    _unit_s = _m.group(2) or _m.group(4) or ""
                    _unit = "in" if _unit_s.lower().startswith(
                        ("in", '"')) else default_unit
                    _v = _to_mm(float(_raw), _unit)
                    if 0 < _v < length - 5.0:
                        _bore_vals.add(round(_v, 3))
            if len(_bore_vals) == 1:
                _bore = next(iter(_bore_vals))
        if _bore is None:
            # A through bore in a flatted collar must clear the
            # flats' half-width scale and sit well inside the OD;
            # thread-size diameters (M6 etc.) cannot be the bore.
            # Unique candidate only -- never guessed.
            _bore_cands = sorted({round(d, 3) for d in diameters
                                  if width / 2.0 < d < length - 5.0})
            if not _bore_cands:
                # Spec-table bore value may arrive only as a
                # corroborated linear candidate (label/value cells
                # split across texts).  With OD/flats/axial already
                # tagged from end-view evidence, a unique candidate
                # in bore range (clearing flats half-width, inside
                # OD, distinct from axial/flats) is the bore.
                _bore_cands = sorted({
                    round(float(c), 3)
                    for c in envelope.get("candidates_mm") or []
                    if width / 2.0 < float(c) < length - 5.0
                    and abs(float(c) - height) > 0.1
                    and abs(float(c) - width) > 0.1})
            if len(_bore_cands) == 1:
                _bore = _bore_cands[0]
        if _bore is not None:
            collar = {"od_mm": length, "flats_mm": width,
                      "axial_mm": height, "bore_mm": round(_bore, 3)}
    if collar is not None:
        _od, _flats = collar["od_mm"], collar["flats_mm"]
        _axial, _bore = collar["axial_mm"], collar["bore_mm"]
        _flat_ops = []
        for _i, _sign in enumerate((1.0, -1.0)):
            _flat_ops.append({
                "id": f"od_flat_{_i + 1}",
                "name": f"OD flat (across flats {_flats:g} mm)",
                "op_type": "extrude_cut",
                "sketch_plane": {
                    "kind": "face", "plane": "XY", "offset": 0.0,
                    "origin": [0.0, 0.0, _sign * _flats / 2.0],
                    "normal": [0.0, 0.0, _sign],
                    "x_dir": [1.0, 0.0, 0.0]},
                "entities": [{
                    "id": f"od_flat_{_i + 1}_e", "kind": "rect",
                    "cx": 0.0, "cy": 0.0,
                    "w": round(_od + 6.0, 3),
                    "h": round(_axial + 6.0, 3)}],
                "constraints": [],
                "params": {"depth": round(_od / 2.0 - _flats / 2.0
                                         + 2.0, 3),
                           "direction": "+", "both": False}})
        # Spec-table evidence for the split / clamp / mounting
        # geometry.  A two-piece collar's split plane is parallel
        # to the flats through the centre (end view), clamp screws
        # sit at +/-R from the centreline normal to the split, and
        # plural tapped mounting holes on two flats are one centred
        # hole per flat.  What the table does NOT determine --
        # split gap, clearance-vs-tapped diameters/depths, mounting
        # hole tapped depth -- stays a precise question (blind
        # path); the modeled holes are disclosed placeholders at
        # the thread major diameter.
        _texts = [str(d.get("raw_text") or d.get("label") or "")
                  for d in dims]
        _texts += [str(t.get("text", "") if isinstance(t, dict)
                       else t)
                   for t in geometry.get("texts") or []]
        _joined = " ".join(_texts)
        _ev: Dict[str, Any] = {}
        _m = re.search(r"screw location\s*\(?r\)?\s*[:\-]?\s*"
                       r"(\d+(?:\.\d+)?)\s*mm", _joined, re.I)
        if _m:
            _ev["screw_location_r_mm"] = float(_m.group(1))
        _m = re.search(r"number of screws\s*[:\-]?\s*(\d+)",
                       _joined, re.I)
        if _m:
            _ev["screw_count"] = int(_m.group(1))
        _m = re.search(r"clamp screw\s*[:\-]?\s*m(\d+(?:\.\d+)?)"
                       r"\s*[x×]\s*(\d+(?:\.\d+)?)", _joined, re.I)
        if _m:
            _ev["clamp_screw"] = {
                "major_mm": float(_m.group(1)),
                "length_mm": float(_m.group(2))}
        _m = re.search(r"threaded mounting hole\s*[:\-]?\s*"
                       r"m(\d+(?:\.\d+)?)", _joined, re.I)
        if _m:
            _ev["mounting_thread_major_mm"] = float(_m.group(1))
        _ev["two_piece"] = bool(re.search(
            r"two[-\s]piece|split[-\s](?:collar|clamp)", _joined, re.I))
        _ev["tapped_holes_plural"] = bool(re.search(
            r"tapped holes|mounting holes", _joined, re.I))
        _m = re.search(r"recommended gap\s*[:\-]?\s*"
                       r"(\d+(?:\.\d+)?)\s*(mm|in\.?|\")",
                       _joined, re.I)
        if _m:
            _ev["gap_text"] = f"{_m.group(1)} {_m.group(2)}"
            _ev["gap_mm"] = round(_to_mm(
                float(_m.group(1)),
                "in" if _m.group(2).lower().startswith(("in", '"'))
                else "mm"), 3)
        _hole_ops = []
        _r = _ev.get("screw_location_r_mm")
        _clamp = _ev.get("clamp_screw") or {}
        if _ev["two_piece"] and _r and _bore / 2.0 < _r < _od / 2.0 \
                and _clamp.get("major_mm"):
            for _i, _sign in enumerate((1.0, -1.0)):
                _hole_ops.append({
                    "id": f"clamp_hole_{_i + 1}",
                    "name": (f"Clamp screw hole "
                             f"M{_clamp['major_mm']:g} at "
                             f"x={_sign * _r:g} mm"),
                    "op_type": "extrude_cut",
                    "sketch_plane": {
                        "kind": "face", "plane": "XY", "offset": 0.0,
                        "origin": [0.0, 0.0, _flats / 2.0 + 2.0],
                        "normal": [0.0, 0.0, 1.0],
                        "x_dir": [1.0, 0.0, 0.0]},
                    "entities": [{
                        "id": f"clamp_hole_{_i + 1}_e",
                        "kind": "circle",
                        "cx": round(_sign * _r, 3), "cy": 0.0,
                        "r": round(_clamp["major_mm"] / 2.0, 3)}],
                    "constraints": [],
                    "params": {"depth": round(_flats + 4.0, 3),
                               "direction": "+", "both": False}})
        _mount = _ev.get("mounting_thread_major_mm")
        if _mount and _ev["tapped_holes_plural"]:
            _wall = (_flats - _bore) / 2.0
            for _i, _sign in enumerate((1.0, -1.0)):
                _hole_ops.append({
                    "id": f"mounting_hole_{_i + 1}",
                    "name": (f"Threaded mounting hole "
                             f"M{_mount:g} (flat {_i + 1})"),
                    "op_type": "extrude_cut",
                    "sketch_plane": {
                        "kind": "face", "plane": "XY", "offset": 0.0,
                        "origin": [0.0, 0.0,
                                   _sign * (_flats / 2.0 + 2.0)],
                        "normal": [0.0, 0.0, _sign],
                        "x_dir": [1.0, 0.0, 0.0]},
                    "entities": [{
                        "id": f"mounting_hole_{_i + 1}_e",
                        "kind": "circle", "cx": 0.0, "cy": 0.0,
                        "r": round(_mount / 2.0, 3)}],
                    "constraints": [],
                    "params": {"depth": round(_wall + 4.0, 3),
                               "direction": "+", "both": False}})
        collar = {**collar, "spec_evidence": _ev}
        return {
            "part_type": "multiview_feature_graph",
            "part_name": (f"Collar Ø{_od:g}×{_axial:g} mm, flats "
                          f"{_flats:g} mm, bore Ø{_bore:g} mm"),
            "units": default_unit,
            "projection": projection,
            "length": length,
            "width": width,
            "height": height,
            "outer_diameter": _od,
            "inner_diameter": _bore,
            "hole_pattern_type": "none",
            "hole_pattern_count": 0,
            "holes": [],
            "slots": [],
            "operations": _flat_ops + _hole_ops,
            "feature_graph": {
                "source": "end_view_collar_flats",
                "profile_plane": "XZ",
                "revolve_axis": "Y",
                "revolve_segments": [{
                    "x0": 0.0, "x1": _axial,
                    "r_out": round(_od / 2.0, 3),
                    "r_in": round(_bore / 2.0, 3)}],
                "collar": collar,
            },
            "_envelope_tags": {
                r: (env_tags[r] or {}).get("provenance")
                for r in env_tags},
            "_assumed_defaults_used": assumed_defaults,
        }

    return {
        "part_type": part_type,
        "part_name": "Reconstructed Part",
        "units": default_unit,
        "projection": projection,
        "length": length,
        "width": width,
        "height": height,
        "outer_diameter": outer_d,
        "inner_diameter": inner_d,
        "boss_diameter": round(outer_d * 0.55, 2),
        "boss_height": round(max(10.0, height * 1.4), 2),
        # Stock descriptor (t=) is real thickness evidence; never
        # substitute an invented wall thickness when it exists.
        "wall_thickness": round(
            thicks[0] if thicks else (
                envelope["stock_thickness"]["value_mm"]
                if envelope.get("stock_thickness") else 4.0), 2),
        "_stock_thickness_mm": (
            envelope["stock_thickness"]["value_mm"]
            if envelope.get("stock_thickness") else None),
        "step_height": round(max(8.0, height * 0.8), 2),
        "step_length": round(length * 0.45, 2),
        "fillet_radius": round(fillets[0], 2) if fillets else 0.0,
        "chamfer_size": round(chamfers[0], 2) if chamfers else 0.0,
        "mirror_x": False,
        "mirror_y": False,
        "hole_pattern_type": hole_pattern_type,
        "hole_pattern_count": hole_pattern_count,
        "hole_pattern_diameter": hole_pattern_diameter,
        "hole_pattern_pcd": round(outer_d * 0.72, 2),
        "hole_margin": 0.0,  # Phase 3: proportion hole placement deleted from product path!
        "holes": explicit_holes,
        "slots": [],
        "_envelope_tags": {r: (env_tags[r] or {}).get("provenance") for r in env_tags},
        "_assumed_defaults_used": assumed_defaults,
    }
