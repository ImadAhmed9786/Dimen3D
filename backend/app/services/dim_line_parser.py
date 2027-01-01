"""General-purpose CAD Vector Dimension-Line, Arrowhead & Leader Parser (Step 2).

Parses real engineering PDF dimensions directly from geometry (zero prose-label guessing!):
  - Linear dimensions: opposing collinear arrowheads/terminators + extension lines + numeric
    text near the dimension line -> {value, unit, axis ('H'|'V'|'D'), tip1, tip2,
    measured_span_pt, view_type, extension_traced, bound_to?}. 'D' is a diagonal pair along
    any axis; dimension text may sit up to 45% of span from the midpoint (score-penalized).
  - Diameter / Radius / Hole / Chamfer leader callouts: single arrowhead + leader line ->
    parsed {quantity, kind, diameter_mm/radius_mm/chamfer_size/angle_deg, depth_mm, thru, typ}.
  - Scale calibration is PER VIEW (Phase 10): dims grouped by view instance (named ortho
    views merged by type), robust median per view, ±0.5% consistency gate unchanged. Dims
    deviating >0.5% from their view median (view n>=3) are flagged `scale_outlier`, kept in
    `linear_dims`, and excluded from calibration only when inliers form a strict majority.
    `per_view_scale` reports each view; top-level `mm_per_pt` is the largest dim-bearing
    view's scale and `scale_calibrated` additionally requires that view calibrated and no
    multi-dim view internally contradictory (disagreement > 0.1 mm -> flagged issue!).
  - Exact unit conversion (`in -> mm` via `* 25.4`, reported explicitly!). If title-block unit
    is absent and scale is consistent with mm, marks `unit_assumed = "mm"` (requires engineer
    confirmation before granting `VERIFIED`).
  - Dual-unit dimensions (Phase 12): stacked/adjacent/bracketed label pairs whose ratio
    validates at 25.4 within printed rounding (`unit_context.bind_dual_unit_pairs` /
    `parse_dual_dimension`) bind into ONE label before arrow matching, so the secondary
    token never spawns a second dim and the mm side is never converted as inches (or
    vice versa). Primary side follows the sheet unit context; the secondary value/unit
    are recorded on the dim (`secondary_value`, `secondary_unit`, `dual`). Bare pairs
    bind only with dual evidence (>=2 validated pairs, a declared dual sheet, or an
    explicit suffix/bracket), so a coincidental ratio between two real dims on a
    single-unit sheet is never merged. Labels with an explicit unit suffix (`8.0mm`,
    `0.31in`) convert by their own unit regardless of sheet unit.
  - Open/stroked arrowhead recovery (Phase 12): some CAD exports draw arrowheads as
    stroked V outlines (often on a gray annotation layer the segmenter drops), leaving
    the sheet with almost no detected terminators and no calibratable dims. When
    detected arrows undercount numeric labels, V outlines (apex 8-32 deg, equal edges)
    are reconstructed from thin segments / tick candidates / page drawing strokes and
    merged (deduped against detected arrows, score-penalized in assignment).
  - Scale consensus & pairing repair (Phase 15): tolerance/deviation values
    ('25±0.01', stacked '+0.10/-0.00') bind to their nominal label and never
    pair as spans; detail/section scale annotations ('A-A (2:1)') read at
    their factor relative to the sheet scale; outlier labels re-pair by span
    geometry (span swaps, chain-dimension splits, square-view extent/circle
    re-binding), each verified within the unchanged gates; and the largest
    set of >=2 independent dims agreeing within ±0.5%/±0.1 mm calibrates the
    sheet even when mis-paired dims outnumber them in a view (flagged as
    label-span clarifications, never dropped). A single dimension alone
    still never calibrates — corroboration must be independent (consensus,
    diameter leader + circle, or extent label + geometry, explicit units).
  - Scale pairing round 2 (Phase 15): assignment scores penalize
    arrow pairs with no dimension-line segment joining their tips
    (cross-pairs stealing chain/overall/slot spans) and prefer chain
    segments over multi-segment spans; non-span numeric labels never
    pair (surface-finish Ra values, dual-unit thread-major readings,
    OUTSIDE DIAMETER/ID descriptor values — the latter emit diameter
    leaders that corroborate a single linear dim against circle/
    square-view extent geometry); value-first diameter labels
    ('12 Dia h6', fullwidth text NFKC-folded) pair across extension
    lines; systematic same-delta label-span offsets are named as
    drawn-geometry offset with dims staying flagged; confirmed
    variant symbol values match unlabeled arrow spans only as a
    >=2-symbol common-scale cluster.
  - Ordinate-dimension fallback (Phase 12): when arrow dims cannot calibrate (<2),
    ordinate sets (datum `0` + monotonic labels whose leader stubs chain to feature
    lines) emit datum-referenced linear dims, gated by a <=0.5% fit; non-fitting
    labels stay unbound. The +-0.5% calibration gate itself is unchanged.
"""
from __future__ import annotations

import logging
import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _resolve_glyph_symbol(name: Any, values: Any) -> Optional[str]:
    # Phase 38: quantity/diameter/fit/prime/confusable label forms
    # resolve to the bound row symbol (unique matches only).
    from app.services.symbol_span_binding import parse_symbol_label
    parsed = parse_symbol_label(name, values or {})
    return parsed["symbol"] if parsed else None


def _fold_duplicate_symbol_outliers(linear_dims: List[Dict[str, Any]],
                                    issues: List[str]) -> List[str]:
    """Phase 31 duplicate-depiction label-span reconciliation.

    Catalog sheets depict the same part twice (two series/families);
    the same symbol label + value + axis then pairs once correctly
    (inlier) and once against the other depiction's span (outlier).
    The inlier pairing proves the feature; the duplicate outlier is
    a second depiction, not an unidentified feature. Fold only that
    exact duplicate issue -- distinct labels/values/axes and
    outliers with no inlier twin keep blocking.
    """
    inliers = {(str(d.get("raw_text")), round(float(d["value_mm"]), 3),
                str(d.get("axis")))
               for d in linear_dims
               if not d.get("scale_outlier")
               and float(d.get("callout_delta_mm") or 0.0)
               <= float(d.get("crosscheck_tol_mm") or 0.1)}
    folded = []
    for d in linear_dims:
        key = (str(d.get("raw_text")), round(float(d["value_mm"]), 3),
               str(d.get("axis")))
        if d.get("scale_outlier") and key in inliers:
            d["duplicate_depiction"] = True
            folded.append(d)
    if not folded:
        return issues
    out = []
    for issue in issues:
        drop = False
        for d in folded:
            if issue.startswith("Label-span mismatch") \
                    and f"label '{d.get('raw_text')}' = " \
                    f"{float(d['value_mm']):.2f} mm" in issue \
                    and f"measures {float(d.get('measured_mm') or 0):.2f} mm" in issue:
                drop = True
                break
        if not drop:
            out.append(issue)
    return out

SCALE_CONSISTENCY_MAX_REL = 0.005  # ±0.5% across parsed linear dims
DIM_CROSSCHECK_TOL_MM = 0.1        # ±0.1 mm parsed value vs measured geometry × scale

def _isolate_depiction_groups(groups, views):
    """Phase 44 depiction isolation for multi-model datasheet pages.

    Named ortho views merge by type (fragmented clusters of one
    projection cross-check each other). On a multi-model page two
    separate depictions share a type (two 'front' drawings of
    different variants at different scales); merging poisons the
    median and every label of the smaller depiction becomes a
    label-span outlier. Split a merged group into per-instance
    depiction groups ONLY when all of: >=2 view instances, each
    with >=2 dims, each internally consistent (strict-majority
    inliers at its own median within the locked +/-0.5% gate),
    instance medians differing by more than that gate, and view
    bboxes disjoint (separated depictions, not overlapping
    fragments of one projection). Anything else keeps the merged
    group unchanged. Each isolated depiction then calibrates and
    reconciles label-spans at its own scale; gates unchanged."""
    out = {}
    for key, g in groups.items():
        vt, vi = key
        if vi is not None or vt not in ("top", "front", "side",
                                        "section"):
            out[key] = g
            continue
        by_inst = {}
        for d in g["dims"]:
            by_inst.setdefault(d.get("view_index"), []).append(d)
        insts = {k: v for k, v in by_inst.items()
                 if k is not None and len(v) >= 2}
        if len(insts) < 2 or sum(len(v) for v in insts.values()) \
                != len(g["dims"]):
            out[key] = g
            continue
        medians = {}
        ok = True
        for k, dims in insts.items():
            ratios = sorted(d["value_mm"] / d["measured_span_pt"]
                            for d in dims)
            med = ratios[len(ratios) // 2] if len(ratios) % 2 else \
                0.5 * (ratios[len(ratios) // 2 - 1]
                       + ratios[len(ratios) // 2])
            inl = sum(1 for d in dims
                      if abs(d["value_mm"]
                             - med * d["measured_span_pt"])
                      <= max(DIM_CROSSCHECK_TOL_MM,
                             SCALE_CONSISTENCY_MAX_REL
                             * d["value_mm"]))
            if inl * 2 <= len(dims):
                ok = False
                break
            medians[k] = med
        if not ok:
            out[key] = g
            continue
        vals = list(medians.values())
        if max(vals) / min(vals) - 1.0 <= SCALE_CONSISTENCY_MAX_REL:
            out[key] = g  # same scale: merging is harmless
            continue
        boxes = []
        for k in insts:
            bb = (views[k].get("bbox") if 0 <= k < len(views)
                  else None) or []
            if len(bb) != 4:
                boxes = None
                break
            boxes.append([float(x) for x in bb])
        if boxes is None:
            out[key] = g
            continue
        disjoint = all(
            boxes[a][2] < boxes[b][0] or boxes[b][2] < boxes[a][0]
            or boxes[a][3] < boxes[b][1] or boxes[b][3] < boxes[a][1]
            for a in range(len(boxes)) for b in range(a + 1, len(boxes)))
        if not disjoint:
            out[key] = g
            continue
        for k, dims in insts.items():
            for d in dims:
                d["depiction_isolated"] = True
            out[(vt, k)] = {"view_type": vt, "view_index": k,
                            "dims": dims,
                            "area": _view_area(views[k]),
                            "depiction_isolated": True,
                            "depiction_scale": medians[k]}
    return out


_NUM_RE = re.compile(r"^(\d+(?:[.,]\d+)?|\.\d+)$")
_HOLE_CALLOUT_RE = re.compile(
    r"(?:(\d+)\s*[x×X\-]\s*)?(?:Ø|ø|∅|Φ|φ|⌀|DIA\.?)\s*(\d+(?:[.,]\d+)?|\.\d+)"
    r"\s*(mm|in\.?|inch(?:es)?|\")?"
    r"(?:\s*(THRU(?:\s+ALL)?|THROUGH))?"
    r"(?:\s*(?:↧|DEPTH|DP\.?)\s*(\d+(?:[.,]\d+)?|\.\d+)\s*(mm|in\.?|inch(?:es)?|\")?)?",
    re.IGNORECASE,
)
_RADIUS_RE = re.compile(
    r"\bR\s*(\d+(?:[.,]\d+)?|\.\d+)\s*(mm\b|in\.?\b|inch(?:es)?\b|\")?"
    r"(?:\s*(TYP\.?))?(?:\s*(\d+)\s*[x×X])?",
    re.IGNORECASE,
)
# Phase 29: catalog/part numbers are never dimensions. A letter +
# 6+ digit token (R123456789) or a 7+ digit integer cannot be a
# radius/diameter/linear value (>> plausible maximum); such lines
# stay in remaining callouts for catalog_meta classification.
_CATALOG_TOKEN_RE = re.compile(r"\b[A-Za-z]{1,3}\d{6,}\b|\b\d{7,}\b")


def _is_catalog_number_text(txt: str) -> bool:
    return bool(_CATALOG_TOKEN_RE.search(txt or ""))


# Dual diameter leader in one string: "6.0mm[Ø0.24in] THRU HOLE",
# "Ø22.9mm (Ø0.90in) CLEAR APERTURE", "Ø0.24in [6.0mm] THRU".
_DUAL_DIAM_RE = re.compile(
    r"(?:(\d+)\s*[x×X]\s*)?[Øø∅Φφ⌀]?\s*(\d+(?:[.,]\d+)?|\.\d+)\s*"
    r"(mm|in\.?|inch(?:es)?|\")\s*[\[\(]\s*[Øø∅Φφ⌀]?\s*"
    r"(\d+(?:[.,]\d+)?|\.\d+)\s*(mm|in\.?|inch(?:es)?|\")\s*[\]\)]"
    r"\s*([A-Za-z][A-Za-z ]*)?$",
    re.IGNORECASE,
)
# Bracketed secondary diameter + descriptor, partner on neighbour line:
# "(Ø0.90in) CLEAR APERTURE".
_BRACKET_DIAM_RE = re.compile(
    r"^[\[\(]\s*[Øø∅Φφ⌀]\s*(\d+(?:[.,]\d+)?|\.\d+)\s*"
    r"(mm|in\.?|inch(?:es)?|\")\s*[\]\)]\s*([A-Za-z][A-Za-z ]*)?$",
    re.IGNORECASE,
)
# Inch thread series: "SM1 (Ø1.035-40) SERIES INTERNAL THREAD THRU".
_INCH_THREAD_RE = re.compile(
    r"[Øø∅Φφ⌀]?\s*(\d+(?:[.,]\d+)?|\.\d+)\s*-\s*(\d{1,3})\b"
    r"[^0-9]*\bTHREAD\b",
    re.IGNORECASE,
)
_THICKNESS_NOTE_RE = re.compile(
    r"^\s*(\d+(?:[.,]\d+)?|\.\d+)\s*(THK|THICK|WALL|FLOOR)(?:\s+TYP\.?)?\s*$",
    re.IGNORECASE,
)
_KEYWAY_NOTE_RE = re.compile(
    r"\bKEYWAY\s+(\d+(?:[.,]\d+)?)\s*(?:MM\s*)?WIDE",
    re.IGNORECASE,
)
# Catalog dimension label: symbol prefix + explicit numeric value ("tf 26.9", "O 210").
_SYM_NUM_RE = re.compile(r"^([A-Za-z][A-Za-z0-9]{0,2})\s+(\d+(?:[.,]\d+)?|\.\d+)$")
_SYM_NUM_EXCLUDE = {"R", "DP", "DIA", "THK", "TYP", "MAX", "MIN", "REF"}
_CHAMFER_RE = re.compile(
    r"(?:(\d+)\s*[x×X]\s*)?(\d+(?:[.,]\d+)?|\.\d+)\s*[x×X]\s*(\d+(?:[.,]\d+)?|\.\d+)\s*°\s*(CHAM(?:FER)?)?",
    re.IGNORECASE,
)


def _to_float(s: str) -> float:
    return float(s.replace(",", "."))


def _norm_unit(u: Optional[str]) -> Optional[str]:
    if not u:
        return None
    u = u.strip().lower().rstrip(".")
    if u == "mm":
        return "mm"
    if u in ("in", "inch", "inches", '"'):
        return "in"
    return None


def _places_quantity(c: Dict[str, Any],
                     callouts: List[Dict[str, Any]]) -> Optional[int]:
    """'N PLACES' quantity near a leader callout (same note block:
    x-overlap with the leader bbox, within ~40 pt vertically)."""
    best = None
    for oc in callouts:
        if oc is c:
            continue
        m = re.match(r"^\s*(\d{1,3})\s+places?\s*$",
                     str(oc.get("text") or ""), re.IGNORECASE)
        if not m:
            continue
        bb, cb = oc.get("bbox") or [], c.get("bbox") or []
        if len(bb) < 4 or len(cb) < 4:
            continue
        x_ov = min(bb[2], cb[2]) - max(bb[0], cb[0])
        dy = abs(0.5 * (bb[1] + bb[3]) - 0.5 * (cb[1] + cb[3]))
        if x_ov > -20.0 and dy <= 42.0 and (best is None or dy < best[0]):
            best = (dy, int(m.group(1)))
    return best[1] if best else None


def _point_in_excluded(x: float, y: float, excluded: List[Dict[str, Any]]) -> bool:
    for b in excluded:
        bx0, by0, bx1, by1 = b["bbox"]
        if bx0 <= x <= bx1 and by0 <= y <= by1:
            return True
    return False


def _nearest_view(x: float, y: float, views: List[Dict[str, Any]]) -> Tuple[Optional[int], Optional[Dict[str, Any]]]:
    """Nearest view instance by bbox distance (tolerates views without a usable bbox)."""
    best_i, best_v, best_d = None, None, 1e18
    for idx, v in enumerate(views):
        bbox = v.get("bbox") if isinstance(v, dict) else None
        if not bbox or len(bbox) < 4:
            continue
        bx0, by0, bx1, by1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        dx = max(bx0 - x, 0.0, x - bx1)
        dy = max(by0 - y, 0.0, y - by1)
        d = math.hypot(dx, dy)
        if d < best_d:
            best_i, best_v, best_d = idx, v, d
    return best_i, best_v


def _nearest_view_type(x: float, y: float, views: List[Dict[str, Any]]) -> Optional[str]:
    _, v = _nearest_view(x, y, views)
    return v.get("view_type") if v else None


def _view_area(v: Optional[Dict[str, Any]]) -> float:
    if not v:
        return 0.0
    if v.get("w") and v.get("h"):
        return float(v["w"]) * float(v["h"])
    bbox = v.get("bbox") or []
    if len(bbox) >= 4:
        return abs(float(bbox[2]) - float(bbox[0])) * abs(float(bbox[3]) - float(bbox[1]))
    return 0.0


def _circle_geom(c: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    """(cx, cy, radius) tolerating {cx,cy,radius|diameter} and {center:[x,y],r} shapes."""
    try:
        if c.get("cx") is not None and c.get("cy") is not None:
            cx, cy = float(c["cx"]), float(c["cy"])
        elif c.get("center") is not None:
            cx, cy = float(c["center"][0]), float(c["center"][1])
        else:
            return None
        if c.get("radius") is not None:
            r = float(c["radius"])
        elif c.get("r") is not None:
            r = float(c["r"])
        elif c.get("diameter") is not None:
            r = float(c["diameter"]) / 2.0
        else:
            return None
    except (TypeError, ValueError, IndexError):
        return None
    return (cx, cy, r) if r > 0 else None


def _printed_rounding_mm(raw_text: Any, unit: Optional[str],
                         secondary_text: Any = None,
                         secondary_unit: Optional[str] = None) -> float:
    """Half of the label's last printed digit, in mm.

    A printed label asserts its nominal only within ±half a last digit
    ('21.3mm' -> ±0.05 mm; '.88' in -> ±0.005 in = ±0.127 mm; a dual
    label inherits the coarser of its two sides). The ±0.1 mm span
    cross-check applies to the true nominal, so the printed-vs-measured
    gate is 0.1 mm + this rounding allowance — quantization accounting,
    not a loosened tolerance: a label off by more than that still
    blocks as a mismatch."""
    def _half(text: Any, u: Optional[str]) -> float:
        m = re.search(r"\d+(?:[.,](\d+))?|\.(\d+)", str(text or ""))
        if not m:
            return 0.0
        dec = len(m.group(1) or m.group(2) or "")
        return 0.5 * (10.0 ** -dec) * (25.4 if u == "in" else 1.0)
    return max(_half(raw_text, unit),
               _half(secondary_text, secondary_unit))


def _crosscheck_tol_mm(ld: Dict[str, Any]) -> float:
    return DIM_CROSSCHECK_TOL_MM + _printed_rounding_mm(
        ld.get("raw_text"), ld.get("unit"),
        ld.get("secondary_text"), ld.get("secondary_unit"))


# --- Phase 15 round 2: non-span numeric labels -------------------------
# Standard Ra roughness series (um). A bare value from this series
# printed beside the surface-texture symbol (the check-mark glyph,
# extracted as a neighbouring 'G' / 'Ra' / 'Rz' token) is a finish
# specification, never a linear span: pairing it to the nearest
# opposing arrowheads invents a label-span outlier.
_RA_SERIES = (0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.3, 12.5, 25.0)
_SURFACE_MARK_RE = re.compile(r"^(?:G|Ra|Rz|Rmax|√|✓)$", re.IGNORECASE)
_THREAD_MAJOR_RE = re.compile(
    r"(?:(\d+)\s*/\s*(\d+)|#\s*(\d+))\s*-\s*\d+\b")
_DIAMETER_DESCRIPTOR_RE = re.compile(
    r"^(?:(?:outside|inside|outer|inner|bore|major|minor)\s+)?"
    r"(?:diameter|dia\.?|o\.?d\.?|i\.?d\.?)$", re.IGNORECASE)
# '12 Dia h6' / '8.5 Dia' / '20h9 Dia': value-first diameter label,
# optional ISO fit class. Drawn with extension lines + arrow pair
# across the diameter (or a single arrow to the centreline).
_DIA_SUFFIX_RE = re.compile(
    r"^(\d+(?:[.,]\d+)?|\.\d+)\s*(?:[a-zA-Z]\d{1,2}\s+)?"
    r"(?:Dia\.?|DIA\.?|diameter)\s*([a-zA-Z]\d{1,2})?$")
_OD_ID_RE = re.compile(
    r"^(?:(\d+(?:[.,]\d+)?|\.\d+)\s*(O\.?D\.?|I\.?D\.?)|"
    r"(O\.?D\.?|I\.?D\.?)\s*(\d+(?:[.,]\d+)?|\.\d+))$",
    re.IGNORECASE)


def _bbox_gap_xy(a: List[float], b: List[float]) -> Tuple[float, float]:
    return (max(b[0] - a[2], a[0] - b[2], 0.0),
            max(b[1] - a[3], a[1] - b[3], 0.0))


def _thread_major_mm(text: str) -> Optional[float]:
    """Major diameter (mm) of an inch thread callout, else None."""
    m = _THREAD_MAJOR_RE.search(text or "")
    if not m:
        return None
    if m.group(1):
        return int(m.group(1)) / max(int(m.group(2)), 1) * 25.4
    return (0.060 + 0.013 * int(m.group(3))) * 25.4


def _mark_non_span_labels(callouts: List[Dict[str, Any]],
                          dual_sheet: bool) -> None:
    """Tag bare numeric callouts that are not linear spans.

    Three generic conventions, each value+position verified:
      * surface-finish Ra value beside its texture symbol;
      * dual-unit thread-major reading stacked on the thread callout
        ('[6.35]' over '1/4-20 UNC' on an inch-primary dual sheet) —
        the bracketed mm side of the thread, not a span; pairing it
        steals the neighbouring feature's arrow pair;
      * diameter value under an 'OUTSIDE DIAMETER' / 'ID' descriptor
        leader heading (a leader callout, corroborated against the
        drawn circle, not an arrow span).
    Tagged callouts are excluded from linear pairing; surface/thread
    tags carry bound_evidence so they classify downstream instead of
    landing as unclassified numbers."""
    # Phase 42: prefilter partner candidates once. The inner checks
    # can only fire for surface-symbol / thread / stock / diameter-
    # descriptor texts, so scanning every callout pair (quadratic on
    # dense sheets) is wasted work; candidate order is preserved.
    _partners = []
    for _oc in callouts:
        _ot = str(_oc.get("text") or "").strip()
        if _SURFACE_MARK_RE.match(_ot) \
                or _thread_major_mm(_ot) is not None \
                or re.match(r"^(\d+(?:\.\d+)?|\.\d+)\s*(?:STK|THK|"
                            r"STOCK|THICK(?:NESS)?)\b", _ot,
                            re.IGNORECASE) \
                or _DIAMETER_DESCRIPTOR_RE.match(_ot):
            _partners.append(_oc)
    for c in callouts:
        txt = str(c.get("text") or "").strip()
        if not _NUM_RE.match(txt) or c.get("dual") is not None:
            continue
        val = _to_float(txt)
        bb = c.get("bbox") or [0, 0, 0, 0]
        for oc in _partners:
            if oc is c:
                continue
            otxt = str(oc.get("text") or "").strip()
            ob = oc.get("bbox") or [0, 0, 0, 0]
            gap_x, gap_y = _bbox_gap_xy(bb, ob)
            x_overlap = min(bb[2], ob[2]) - max(bb[0], ob[0])
            # Surface finish: Ra-series value beside the symbol token.
            if any(abs(val - ra) <= 1e-9 for ra in _RA_SERIES) \
                    and _SURFACE_MARK_RE.match(otxt) \
                    and math.hypot(gap_x, gap_y) <= 18.0:
                c["surface_finish"] = val
                c["bound_evidence"] = {
                    "kind": "surface_finish",
                    "reason": (
                        f"Surface-finish value '{txt}' (Ra series) "
                        f"printed beside the surface-texture symbol "
                        f"'{otxt}'; non-geometric, not a dimension "
                        f"span."),
                }
                break
            # Thread-major dual reading stacked on the thread callout.
            if dual_sheet and "." in txt \
                    and len(txt.split(".", 1)[1]) >= 2:
                major_mm = _thread_major_mm(otxt)
                if major_mm is not None and x_overlap > 0 \
                        and math.hypot(gap_x, gap_y) <= 22.0 \
                        and abs(val - major_mm) <= \
                        0.1 + _printed_rounding_mm(txt, "mm"):
                    c["thread_major"] = major_mm
                    c["bound_evidence"] = {
                        "kind": "dual_unit_dimension",
                        "reason": (
                            f"Dual-unit single: '{txt}' mm is the "
                            f"secondary reading of thread callout "
                            f"'{otxt}' (major \u00d8{major_mm:.3f} mm), "
                            f"stacked/adjacent to it and agreeing "
                            f"within printed rounding."),
                        "value_mm": round(major_mm, 4), "nominal": val,
                        "unit": "mm", "partner_text": otxt,
                    }
                    break
            # Stacked dual-unit stock thickness ('.188' over
            # '4.763 STK'): the inch reading stacked on the mm stock
            # callout, ratio validating at 25.4 within printed
            # rounding. Pairing it as a mm span steals the side
            # view's thickness span and flags a false scale outlier.
            m_stock = re.match(
                r"^(\d+(?:\.\d+)?|\.\d+)\s*(?:STK|THK|STOCK|THICK(?:NESS)?)\b",
                otxt, re.IGNORECASE)
            if m_stock and val < 2.0 and x_overlap > 0 \
                    and math.hypot(gap_x, gap_y) <= 22.0:
                mm_val = _to_float(m_stock.group(1))
                decimals = len(txt.split(".", 1)[1]) if "." in txt else 0
                tol = 25.4 * 0.5 * (10 ** -decimals) + 0.02
                if abs(mm_val - 25.4 * val) <= max(0.15, tol):
                    c["dual_stock_secondary"] = mm_val
                    c["bound_evidence"] = {
                        "kind": "dual_unit_dimension",
                        "reason": (
                            f"Dual-unit single: '{txt}' in is the "
                            f"secondary reading of stock callout "
                            f"'{otxt}' ({mm_val:g} mm), stacked on it "
                            f"and agreeing within printed rounding "
                            f"({val:g} in = {25.4 * val:.3f} mm)."),
                        "value_mm": round(mm_val, 4), "nominal": val,
                        "unit": "in", "partner_text": otxt,
                    }
                    break
            # Diameter descriptor heading directly above/below.
            if _DIAMETER_DESCRIPTOR_RE.match(otxt):
                h = max(6.0, bb[3] - bb[1])
                left_aligned = abs(bb[0] - ob[0]) <= 24.0
                if gap_y <= 2.4 * h and (x_overlap > 0
                                         or left_aligned) \
                        and gap_x <= 30.0:
                    c["diameter_descriptor"] = otxt
                    break
    # Merged finish spec ('0.8 G', 'Ra 0.8') and repeated bare values:
    # a sheet that prints the same Ra value with its symbol at least
    # twice repeats that finish spec at other faces (symbol drawn as
    # glyph strokes, value extracted bare) — those bare repeats are
    # finish values, not spans. A lone bare Ra-series value with no
    # symbol evidence anywhere stays a dimension candidate.
    _finish_counts: Dict[float, int] = {}
    for c in callouts:
        txt = str(c.get("text") or "").strip()
        m = re.match(r"^(?:Ra|Rz|G)\s*(\d+(?:\.\d+)?)$", txt,
                     re.IGNORECASE) or re.match(
            r"^(\d+(?:\.\d+)?)\s*(?:Ra|Rz|G)$", txt, re.IGNORECASE)
        if m:
            v = _to_float(m.group(1))
            if any(abs(v - ra) <= 1e-9 for ra in _RA_SERIES):
                c["surface_finish"] = v
                c["bound_evidence"] = {
                    "kind": "surface_finish",
                    "reason": (
                        f"Surface-finish specification '{txt}' "
                        f"(Ra-series value with texture symbol); "
                        f"non-geometric, not a dimension span."),
                }
                _finish_counts[v] = _finish_counts.get(v, 0) + 1
        elif c.get("surface_finish") is not None:
            v = float(c["surface_finish"])
            _finish_counts[v] = _finish_counts.get(v, 0) + 1
    for c in callouts:
        txt = str(c.get("text") or "").strip()
        if c.get("surface_finish") is not None \
                or not _NUM_RE.match(txt):
            continue
        v = _to_float(txt)
        if _finish_counts.get(v, 0) >= 2:
            c["surface_finish"] = v
            c["bound_evidence"] = {
                "kind": "surface_finish",
                "reason": (
                    f"Surface-finish value '{txt}' repeated on this "
                    f"sheet with its texture symbol "
                    f"({_finish_counts[v]} symbolled instances); "
                    f"non-geometric, not a dimension span."),
            }


# --- Phase 15: tolerance/deviation labels, scale annotations, consensus ---
#
# A tolerance value ('25±0.01', stacked '+0.10/-0.00', a bare '±0.01')
# is a deviation bound, never a nominal dimension: pairing it to a span
# steals that span from the nominal label and poisons scale calibration
# (fair3 V-block: '0.01' paired to the 45 mm span). Tolerance callouts
# are bound to their nominal label before any pairing; the deviation is
# recorded on the nominal callout/dim, not dropped silently.
_TOL_NUM = r"(\d+(?:[.,]\d+)?|\.\d+)"
_TOL_NOMINAL_RE = re.compile(
    r"^(?P<prefix>[Øø∅Φφ⌀R]?\s*)" + _TOL_NUM +
    r"\s*(?:±|\+/-|\+-)\s*" + _TOL_NUM + r"\s*(mm|in\.?|inch(?:es)?|\")?$",
    re.IGNORECASE)
_TOL_NOMINAL_DEV_RE = re.compile(
    r"^(?P<prefix>[Øø∅Φφ⌀R]?\s*)" + _TOL_NUM +
    r"\s*\(?\s*\+\s*" + _TOL_NUM + r"\s*/\s*-\s*" + _TOL_NUM +
    r"\s*\)?\s*(mm|in\.?|inch(?:es)?|\")?$", re.IGNORECASE)
_TOL_AWAITING_RE = re.compile(
    r"^(?P<prefix>[Øø∅Φφ⌀R]?\s*)" + _TOL_NUM + r"\s*(?:±|\+/-|\+-)$")
_TOL_STANDALONE_RE = re.compile(
    r"^(?:±|\+/-|\+-)\s*" + _TOL_NUM + r"\s*(mm|in\.?|inch(?:es)?|\")?$",
    re.IGNORECASE)
_DEV_SIGNED_RE = re.compile(
    r"^([+-])\s*" + _TOL_NUM + r"\s*(mm|in\.?|inch(?:es)?|\")?$",
    re.IGNORECASE)


def _bbox_gap(a: List[float], b: List[float]) -> float:
    dx = max(b[0] - a[2], a[0] - b[2], 0.0)
    dy = max(b[1] - a[3], a[1] - b[3], 0.0)
    return math.hypot(dx, dy)


def _bind_tolerance_callouts(
        callouts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Bind tolerance/deviation values to their nominal label.

    Handles, generically: '25±0.01' / '25 +0.10/-0.00' in one callout;
    '25±' with the deviation as a neighbouring bare callout (rotated
    stacked text extracts as two lines); a standalone '±0.01' or signed
    '+0.10'/'-0.00' deviation beside its nominal. Bound deviation
    callouts are removed and recorded as ``tolerance`` on the nominal;
    an unbound standalone deviation is marked ``tolerance_only`` so it
    can never pair as a nominal span (it stays in remaining callouts
    for classification). A deviation must be smaller than its nominal
    (a deviation >= nominal is not a tolerance on that label)."""
    drop: set = set()

    def _attach(nom: Dict[str, Any], plus: float, minus: float,
                text: str) -> None:
        nom["tolerance"] = {"plus": plus, "minus": minus, "text": text}

    for ci, c in enumerate(callouts):
        txt = str(c.get("text") or "").strip()
        m = _TOL_NOMINAL_RE.match(txt)
        if m:
            nominal = m.group(2)
            dev = _to_float(m.group(3))
            if 0 < dev < _to_float(nominal):
                c["text"] = f"{m.group('prefix')}{nominal}".strip()
                _attach(c, dev, dev, txt)
            continue
        m = _TOL_NOMINAL_DEV_RE.match(txt)
        if m:
            nominal = m.group(2)
            plus, minus = _to_float(m.group(3)), _to_float(m.group(4))
            if max(plus, minus) < _to_float(nominal):
                c["text"] = f"{m.group('prefix')}{nominal}".strip()
                _attach(c, plus, minus, txt)
            continue
        m = _TOL_AWAITING_RE.match(txt)
        if m:
            nominal_val = _to_float(m.group(2))
            best = None
            for oj, oc in enumerate(callouts):
                if oj == ci or oj in drop:
                    continue
                otxt = str(oc.get("text") or "").strip()
                if not _NUM_RE.match(otxt):
                    continue
                dev = _to_float(otxt)
                if not (0 < dev < nominal_val):
                    continue
                gap = _bbox_gap(c["bbox"], oc["bbox"])
                if gap <= 20.0 and (best is None or gap < best[0]):
                    best = (gap, oj, dev, otxt)
            if best is not None:
                _g, oj, dev, otxt = best
                c["text"] = f"{m.group('prefix')}{m.group(2)}".strip()
                _attach(c, dev, dev, f"{txt}{otxt}")
                drop.add(oj)
            continue
        m = _TOL_STANDALONE_RE.match(txt) or _DEV_SIGNED_RE.match(txt)
        if m:
            if _DEV_SIGNED_RE.match(txt):
                sign, dev = m.group(1), _to_float(m.group(2))
            else:
                sign, dev = "±", _to_float(m.group(1))
            best = None
            for oj, oc in enumerate(callouts):
                if oj == ci or oj in drop or oc.get("tolerance"):
                    continue
                otxt = str(oc.get("text") or "").strip()
                om = re.match(r"^[Øø∅Φφ⌀R]?\s*" + _TOL_NUM + r"$", otxt)
                if not om:
                    continue
                nominal_val = _to_float(om.group(1))
                if not (0 < dev < nominal_val):
                    continue
                gap = _bbox_gap(c["bbox"], oc["bbox"])
                if gap <= 20.0 and (best is None or gap < best[0]):
                    best = (gap, oj, oc)
            if best is not None:
                _g, oj, oc = best
                prev = oc.get("tolerance") or {}
                plus = dev if sign in ("±", "+") else prev.get("plus", 0.0)
                minus = dev if sign in ("±", "-") else prev.get(
                    "minus", 0.0)
                _attach(oc, plus, minus,
                        f"{oc['text'].strip()} {txt}")
                drop.add(ci)
            else:
                c["tolerance_only"] = True
    return [c for ci, c in enumerate(callouts) if ci not in drop]


_SCALE_RATIO_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*:\s*(\d+(?:[.,]\d+)?)")


def _parse_scale_annotations(
        words: List[Any]) -> List[Dict[str, Any]]:
    """Detail/section/sheet scale annotations from word geometry.

    Recognises 'SCALE: 2:1' (sheet scale), 'A-A (2:1)', 'SECTION A-A
    2:1', 'DETAIL B (1:2)' including word-split forms ('(', '2', ':',
    '1', ')'). Returns [{kind: sheet|detail|section, label, ratio
    (drawn/real), bbox, cx, cy}]. A bare ratio with no scale/detail/
    section context (times, table ratios) is not an annotation."""
    norm: List[Tuple[float, float, float, float, str]] = []
    for w in words or []:
        try:
            if isinstance(w, dict):
                bb = w.get("bbox") or []
                if len(bb) < 4:
                    continue
                norm.append((float(bb[0]), float(bb[1]), float(bb[2]),
                             float(bb[3]), str(w.get("text") or "")))
            else:
                norm.append((float(w[0]), float(w[1]), float(w[2]),
                             float(w[3]), str(w[4])))
        except (TypeError, ValueError, IndexError):
            continue
    norm.sort(key=lambda w: (round(w[1] / 6.0), w[0]))
    lines: List[List[Tuple[float, float, float, float, str]]] = []
    for w in norm:
        cy = 0.5 * (w[1] + w[3])
        placed = False
        for ln in lines:
            lcy = 0.5 * (ln[-1][1] + ln[-1][3])
            if abs(cy - lcy) <= max(5.0, 0.65 * (w[3] - w[1])) \
                    and -4.0 <= w[0] - ln[-1][2] <= 22.0:
                ln.append(w)
                placed = True
                break
        if not placed:
            lines.append([w])
    out: List[Dict[str, Any]] = []
    for ln in lines:
        text = " ".join(w[4] for w in ln)
        for m in _SCALE_RATIO_RE.finditer(text):
            a, b = _to_float(m.group(1)), _to_float(m.group(2))
            if a <= 0 or b <= 0 or a == b and a != 1.0:
                continue
            # Plausible drawing scales only (1:100 .. 20:1).
            if not (0.01 <= a / b <= 20.0):
                continue
            before = text[:m.start()].upper()
            after = text[m.end():].upper()
            kind = label = None
            if re.search(r"\bSCALE\s*:?\s*\(?\s*$", before):
                kind, label = "sheet", "SCALE"
            else:
                ms = re.search(
                    r"\b(SECTION|DETAIL)\s+([A-Z](?:\s*-\s*[A-Z])?)\b"
                    r"[^0-9]{0,6}$", before)
                ma = re.search(r"\b([A-Z]\s*-\s*[A-Z])\s*\(?\s*$", before)
                md = re.search(r"\bDETAIL\s+([A-Z])\b[^0-9]{0,6}$",
                               before)
                if ms:
                    kind = ms.group(1).lower()
                    label = f"{kind.upper()} {ms.group(2)}"
                elif ma:
                    kind, label = "section", ma.group(1).replace(" ", "")
                elif md:
                    kind, label = "detail", f"DETAIL {md.group(1)}"
                elif re.search(r"\b(SCALE|DETAIL|SECTION)\b", before) \
                        and "(" in before[-4:]:
                    kind, label = "detail", "DETAIL"
            if kind is None:
                continue
            bbox = [min(w[0] for w in ln), min(w[1] for w in ln),
                    max(w[2] for w in ln), max(w[3] for w in ln)]
            out.append({
                "kind": kind, "label": label, "ratio": a / b,
                "ratio_text": f"{m.group(1)}:{m.group(2)}",
                "bbox": bbox,
                "cx": 0.5 * (bbox[0] + bbox[2]),
                "cy": 0.5 * (bbox[1] + bbox[3]),
                "text": text.strip(),
            })
    return out


def _detail_scale_factors(
        annotations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per-view scale factors relative to the main views.

    A detail drawn at 2:1 on a 1:1 sheet is enlarged 2x vs the main
    views (factor 2, mm_per_pt halved); on a 2:1 sheet the same
    annotation is factor 1. With no sheet-scale annotation the detail
    ratio is taken relative to a 1:1 main scale (the drafting
    convention the annotation itself asserts). Factor-1 annotations
    explain nothing and are dropped."""
    sheet_ratio = next((a["ratio"] for a in annotations
                        if a["kind"] == "sheet"), None)
    out = []
    for a in annotations:
        if a["kind"] == "sheet":
            continue
        factor = a["ratio"] / sheet_ratio if sheet_ratio else a["ratio"]
        if abs(factor - 1.0) <= 1e-9:
            continue
        out.append({**a, "factor": factor,
                    "sheet_ratio": sheet_ratio})
    return out


def _consensus_scale(
        dims: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Largest set of dims agreeing on one scale within the gates.

    Inlier = |value - span*scale| <= ±(0.1 mm + printed rounding), the
    existing cross-check gate; cluster residual uses the same _dev
    semantics as per-view calibration (0 when rounding explains the
    delta). Qualifies only with >=2 *independent* dims (distinct label
    and span geometry — a duplicated dim is one piece of evidence) and
    a strictly largest cluster: a tie between two scales is ambiguity,
    never a coin flip. Returns {scale, inliers (id set), n_independent,
    residual_rel, competing: [{scale, dims}]} or None."""
    usable = [d for d in dims if d.get("measured_span_pt", 0) > 3.0
              and d.get("value_mm", 0) > 0]
    if len(usable) < 2:
        return None

    def _inliers(scale: float) -> List[Dict[str, Any]]:
        return [d for d in usable
                if abs(d["value_mm"] - d["measured_span_pt"] * scale)
                <= _crosscheck_tol_mm(d)]

    def _independent(inliers: List[Dict[str, Any]]) -> int:
        seen = set()
        n = 0
        for d in inliers:
            bb = d.get("bbox") or [0, 0, 0, 0]
            tips = tuple(sorted(
                (round(float(t[0]), 1), round(float(t[1]), 1))
                for t in (d.get("tip1") or [0, 0], d.get("tip2")
                          or [0, 0])))
            key = (round(bb[0], 1), round(bb[1], 1), tips)
            # Same label location or same span geometry = same evidence.
            if any(abs(key[0] - s[0]) < 2.0 and abs(key[1] - s[1]) < 2.0
                   or key[2] == s[2] for s in seen):
                continue
            seen.add(key)
            n += 1
        return n

    clusters: List[Dict[str, Any]] = []
    for seed in usable:
        scale0 = seed["value_mm"] / seed["measured_span_pt"]
        inl = _inliers(scale0)
        if len(inl) < 2:
            continue
        scale = float(np.median(
            [d["value_mm"] / d["measured_span_pt"] for d in inl]))
        inl = _inliers(scale)
        if len(inl) < 2:
            continue
        if any(abs(scale - c["scale"]) / c["scale"] <= 0.005
               for c in clusters):
            continue
        resid = 0.0
        for d in inl:
            if abs(d["value_mm"] - scale * d["measured_span_pt"]) \
                    > _crosscheck_tol_mm(d):
                resid = max(resid, abs(
                    d["value_mm"] / d["measured_span_pt"] - scale)
                    / scale)
        clusters.append({
            "scale": scale, "inliers": inl,
            "inlier_ids": {id(d) for d in inl},
            "n_independent": _independent(inl),
            # Phase 42: witnessed-endpoint inliers break ties between
            # equal-size scale clusters (a coincidental cluster from
            # cross-paired spans rarely has witness lines at both
            # tips). Tie-break only; gates unchanged.
            "n_witnessed": sum(1 for d in inl
                               if (d.get("witness_tips") or 0) >= 2),
            "residual_rel": resid,
        })
    clusters = [c for c in clusters if c["n_independent"] >= 2
                and c["residual_rel"] <= SCALE_CONSISTENCY_MAX_REL]
    if not clusters:
        return None
    clusters.sort(key=lambda c: (-c["n_independent"],
                                 -c.get("n_witnessed", 0),
                                 -len(c["inliers"]),
                                 c["residual_rel"]))
    best = clusters[0]
    competing = [c for c in clusters[1:]
                 if abs(c["scale"] - best["scale"]) / best["scale"]
                 > SCALE_CONSISTENCY_MAX_REL]
    if competing and competing[0]["n_independent"] \
            >= best["n_independent"] \
            and competing[0].get("n_witnessed", 0) \
            >= best.get("n_witnessed", 0):
        return None  # tied scales: ambiguous, do not guess
    best["competing"] = competing
    return best


def _diameter_glyph_left(bbox: List[float],
                         segs: List[Tuple[float, float, float, float]]
                         ) -> bool:
    """Drawn Ø symbol immediately left of a bare numeric label.

    Some CAD exports stroke the diameter symbol as vector geometry
    (small ring + diagonal slash) instead of text, so extraction yields
    a bare number. Evidence: a cluster of short strokes in the glyph
    box left of the label forming a 4-14 pt ring crossed by a diagonal
    slash segment. A ring without slash (degree/O) does not count."""
    if not bbox or len(bbox) < 4:
        return False
    x0, y0, x1, y1 = (float(bbox[0]), float(bbox[1]),
                      float(bbox[2]), float(bbox[3]))
    h = max(y1 - y0, 1.0)
    gx1, gx0 = x0 - 0.5, x0 - 18.0
    gy0, gy1 = y0 - 0.25 * h, y1 + 0.25 * h
    pts: List[Tuple[float, float]] = []
    slash_c = None
    for sx1, sy1, sx2, sy2 in segs or []:
        if not (gx0 <= sx1 <= gx1 and gx0 <= sx2 <= gx1
                and gy0 <= sy1 <= gy1 and gy0 <= sy2 <= gy1):
            continue
        if math.hypot(sx2 - sx1, sy2 - sy1) > 20.0:
            continue
        pts.extend([(sx1, sy1), (sx2, sy2)])
        if abs(sx2 - sx1) >= 3.0 and abs(sy2 - sy1) >= 3.0:
            slash_c = (0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2))
    if slash_c is None:
        return False
    # Ring points cluster around the slash centre; nearby frame/table
    # edges in the glyph box must not widen the cluster.
    ring = [p for p in pts
            if math.hypot(p[0] - slash_c[0], p[1] - slash_c[1]) <= 9.0]
    if len(ring) < 10:
        return False
    gw = max(p[0] for p in ring) - min(p[0] for p in ring)
    gh = max(p[1] for p in ring) - min(p[1] for p in ring)
    return 3.5 <= gw <= 15.0 and 5.0 <= gh <= 18.0


def _drawn_diameter_glyph_in_callout(
        callout: Dict[str, Any], words: List[Any],
        segs: List[Tuple[float, float, float, float]]) -> bool:
    """Drawn Ø glyph immediately left of the numeric token of a callout.

    A quantity-prefixed dual leader ("2X Ø.165" over "[4.20]") extracts
    as bare text "2X .165": the Ø is vector strokes between the quantity
    and the number, so neither the callout bbox's left edge nor the text
    carries the symbol. Locate the numeric word inside the callout bbox
    and test for the glyph strokes left of that word instead."""
    bbox = callout.get("bbox") or []
    if len(bbox) < 4 or not segs:
        return False
    numeric = {t.strip("[]()") for t in
               str(callout.get("text") or "").split()
               if _NUM_RE.match(t.strip("[]()"))}
    if not numeric:
        return False
    for w in words or []:
        if isinstance(w, dict):
            wb = w.get("bbox") or []
            wt = str(w.get("text") or "").strip()
            if len(wb) < 4:
                continue
            x0, y0, x1, y1 = (float(wb[0]), float(wb[1]),
                              float(wb[2]), float(wb[3]))
        else:
            try:
                x0, y0, x1, y1 = (float(w[0]), float(w[1]),
                                  float(w[2]), float(w[3]))
                wt = str(w[4]).strip()
            except (TypeError, ValueError, IndexError):
                continue
        if wt not in numeric:
            continue
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if not (bbox[0] - 2.0 <= cx <= bbox[2] + 2.0
                and bbox[1] - 2.0 <= cy <= bbox[3] + 2.0):
            continue
        if _diameter_glyph_left([x0, y0, x1, y1], segs):
            return True
    return False


def _view_geometry_measures(view: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Diameter/extent measures (pt) a bare label can bind against:
    detected circle Ø, bolt-circle Ø (equal circles on a common
    centre), radial-cluster Ø (flange/hex outline radii about a
    concentric centre, for outlines circle detection missed), and
    view extents. Each carries its evidence kind + support count."""
    out: List[Dict[str, Any]] = []
    circles = [g for g in (_circle_geom(c)
                           for c in view.get("circles") or []) if g]
    # Circle diameters, grouped by size (quantity = equal circles).
    by_dia: Dict[float, int] = {}
    for _cx, _cy, r in circles:
        key = round(2.0 * r, 1)
        by_dia[key] = by_dia.get(key, 0) + 1
    for dia, qty in sorted(by_dia.items()):
        if dia > 3.0:
            out.append({"kind": "circle_diameter", "measure_pt": dia,
                        "quantity": qty})
    centres: List[Tuple[float, float]] = []
    for cx, cy, _r in circles:
        if not any(math.hypot(cx - ex, cy - ey) < 1.5
                   for ex, ey in centres):
            centres.append((cx, cy))
    # Bolt circles: >=3 equal circles equidistant from a centre that
    # hosts concentric circles (or their own centroid).
    equal_groups: Dict[float, List[Tuple[float, float, float]]] = {}
    for g in circles:
        equal_groups.setdefault(round(2.0 * g[2], 1), []).append(g)
    bcd_centres: List[Tuple[float, float]] = []
    for _dia, grp in equal_groups.items():
        if len(grp) < 3:
            continue
        cands = list(centres) + [(
            sum(g[0] for g in grp) / len(grp),
            sum(g[1] for g in grp) / len(grp))]
        for ccx, ccy in cands:
            if any(math.hypot(ccx - g[0], ccy - g[1]) < 1.5 for g in grp):
                continue
            radii = [math.hypot(g[0] - ccx, g[1] - ccy) for g in grp]
            if min(radii) > grp[0][2] and \
                    max(radii) - min(radii) <= 1.0:
                out.append({"kind": "bolt_circle_diameter",
                            "measure_pt": 2.0 * float(np.median(radii)),
                            "quantity": len(grp)})
                bcd_centres.append((ccx, ccy))
                break
    # Radial clusters about a concentric centre (>=2 circles share it,
    # or it is a bolt-circle centre): flange/hex outlines whose arcs
    # circle detection fragmented. Support = endpoints in the radius
    # bin across >=6 of 12 angular sectors (hex corners qualify).
    segs = _norm_thin_segs(view.get("segs"))
    radial_centres = []
    for cx, cy in centres + bcd_centres:
        n_conc = sum(1 for g in circles
                     if math.hypot(g[0] - cx, g[1] - cy) < 1.5)
        if (n_conc >= 2 or (cx, cy) in bcd_centres) and not any(
                math.hypot(cx - ex, cy - ey) < 1.5
                for ex, ey in radial_centres):
            radial_centres.append((cx, cy))
    for cx, cy in radial_centres:
        bins: Dict[int, Dict[str, Any]] = {}
        for sx1, sy1, sx2, sy2 in segs:
            for px, py in ((sx1, sy1), (sx2, sy2)):
                r = math.hypot(px - cx, py - cy)
                if r < 10.0:
                    continue
                b = bins.setdefault(int(round(r / 0.75)),
                                    {"radii": [], "sectors": set()})
                b["radii"].append(r)
                b["sectors"].add(
                    int((math.degrees(math.atan2(py - cy, px - cx))
                         + 180.0) // 30.0) % 12)
        for b in bins.values():
            if len(b["radii"]) >= 6 and len(b["sectors"]) >= 6:
                dia = 2.0 * float(np.median(b["radii"]))
                if not any(abs(dia - m["measure_pt"]) <= 1.0
                           for m in out):
                    out.append({"kind": "radial_diameter",
                                "measure_pt": dia,
                                "quantity": 1,
                                "support": len(b["radii"])})
    bbox = view.get("bbox") or []
    if len(bbox) >= 4:
        out.append({"kind": "view_extent_width",
                    "measure_pt": float(bbox[2]) - float(bbox[0]),
                    "quantity": 1})
        out.append({"kind": "view_extent_height",
                    "measure_pt": float(bbox[3]) - float(bbox[1]),
                    "quantity": 1})
    return out


def _norm_thin_segs(raw: Any) -> List[Tuple[float, float, float, float]]:
    """Normalize thin_segs: (x1,y1,x2,y2) tuples/lists or {x1,y1,x2,y2}/{p1,p2} dicts."""
    out: List[Tuple[float, float, float, float]] = []
    for s in raw or []:
        try:
            if isinstance(s, dict):
                if s.get("p1") is not None and s.get("p2") is not None:
                    out.append((float(s["p1"][0]), float(s["p1"][1]), float(s["p2"][0]), float(s["p2"][1])))
                else:
                    out.append((float(s["x1"]), float(s["y1"]), float(s["x2"]), float(s["y2"])))
            elif len(s) >= 4:
                out.append((float(s[0]), float(s[1]), float(s[2]), float(s[3])))
        except (TypeError, ValueError, KeyError, IndexError):
            continue
    return out


def _unit_context_helpers():
    """Lazy import (app package or direct module), None when unavailable."""
    try:
        from app.services import unit_context as uc
        return uc
    except Exception:
        try:
            import unit_context as uc  # type: ignore[no-redef]
            return uc
        except Exception:
            return None


def _recover_open_arrowheads(
    segs: List[Tuple[float, float, float, float]],
    existing: List[Dict[str, Any]],
    excluded: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Reconstruct stroked open-V arrowheads from short segment pairs.

    A V arrowhead is two near-equal short strokes sharing the tip endpoint
    with an acute apex (standard arrowheads ~15-25 deg; hex/thread corners
    are >=50 deg and rejected). Direction points base->tip (bisector).
    Deduped against detected arrows and itself (opposite Vs at one tip,
    from two dims sharing an extension line, are both kept)."""
    short = [s for s in segs if 5.0 <= math.hypot(s[2] - s[0], s[3] - s[1]) <= 18.0]
    if len(short) < 2:
        return []

    def _key(x: float, y: float) -> Tuple[float, float]:
        return (round(x * 2.0) / 2.0, round(y * 2.0) / 2.0)

    by_pt: Dict[Tuple[float, float], List[int]] = {}
    for idx, s in enumerate(short):
        by_pt.setdefault(_key(s[0], s[1]), []).append(idx)
        by_pt.setdefault(_key(s[2], s[3]), []).append(idx)

    known: List[Tuple[float, float, float, float]] = []
    for a in existing or []:
        try:
            d = a.get("dir") or (0.0, 0.0)
            dn = math.hypot(float(d[0]), float(d[1]))
            if dn > 1e-6:
                known.append((float(a["tip"][0]), float(a["tip"][1]),
                              float(d[0]) / dn, float(d[1]) / dn))
        except (TypeError, ValueError, KeyError, IndexError, AttributeError):
            continue

    out: List[Dict[str, Any]] = []
    seen_pairs: set = set()
    for pt, idxs in by_pt.items():
        if len(idxs) < 2 or len(idxs) > 12:
            continue
        for ai in range(len(idxs)):
            for bi in range(ai + 1, len(idxs)):
                i, j = idxs[ai], idxs[bi]
                if (i, j) in seen_pairs:
                    continue
                seen_pairs.add((i, j))

                def _other(s):
                    if _key(s[0], s[1]) == pt:
                        return (s[2], s[3]), (s[0], s[1])
                    return (s[0], s[1]), (s[2], s[3])

                o1, t1 = _other(short[i])
                o2, t2 = _other(short[j])
                if math.hypot(t1[0] - t2[0], t1[1] - t2[1]) > 1.0:
                    continue
                tip = (0.5 * (t1[0] + t2[0]), 0.5 * (t1[1] + t2[1]))
                v1 = (o1[0] - tip[0], o1[1] - tip[1])
                v2 = (o2[0] - tip[0], o2[1] - tip[1])
                l1, l2 = math.hypot(*v1), math.hypot(*v2)
                if l1 < 5.0 or l2 < 5.0 or min(l1, l2) < 0.72 * max(l1, l2):
                    continue
                cos_ang = (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)
                ang = math.degrees(math.acos(max(-1.0, min(1.0, cos_ang))))
                if not (8.0 <= ang <= 32.0):
                    continue
                bx = -(v1[0] / l1 + v2[0] / l2)
                by = -(v1[1] / l1 + v2[1] / l2)
                bl = math.hypot(bx, by)
                if bl < 1e-6:
                    continue
                dx, dy = bx / bl, by / bl
                if _point_in_excluded(tip[0], tip[1], excluded):
                    continue
                if any(math.hypot(tip[0] - kx, tip[1] - ky) < 2.0
                       and dx * kdx + dy * kdy > 0.7
                       for kx, ky, kdx, kdy in known):
                    continue
                known.append((tip[0], tip[1], dx, dy))
                out.append({
                    "tip": [round(tip[0], 3), round(tip[1], 3)],
                    "dir": [round(dx, 4), round(dy, 4)],
                    "len_pt": round(0.5 * (l1 + l2), 2),
                    "width_pt": round(2.0 * 0.5 * (l1 + l2)
                                      * math.sin(math.radians(ang) / 2.0), 2),
                    "kind": "arrow_open",
                    "recovered": True,
                })
    return out


def _page_stroke_segments(pdf_path: Any, page_index: int
                          ) -> List[Tuple[float, float, float, float]]:
    """All stroked non-white line segments on the page, any layer colour.

    The segmenter keeps only dark strokes, so gray annotation layers
    (dimension lines, extension lines, open arrowheads, ordinate leaders)
    never reach `thin_segs`; recovery paths re-read them here. Filled-only
    paths (glyph outlines, solids) are skipped."""
    segs: List[Tuple[float, float, float, float]] = []
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        page = doc[max(0, min(int(page_index), len(doc) - 1))]
        for dr in page.get_drawings() or []:
            col = dr.get("color")
            if not col:
                continue
            try:
                if sum(float(c) for c in col) / max(len(col), 1) > 0.92:
                    continue  # white / near-white stroke
            except (TypeError, ValueError):
                continue
            for it in dr.get("items") or []:
                try:
                    if it[0] == "l":
                        segs.append((float(it[1].x), float(it[1].y),
                                     float(it[2].x), float(it[2].y)))
                    elif it[0] == "re":
                        r = it[1]
                        x0, y0, x1, y1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
                        segs.extend([(x0, y0, x1, y0), (x1, y0, x1, y1),
                                     (x1, y1, x0, y1), (x0, y1, x0, y0)])
                except (TypeError, ValueError, IndexError, AttributeError):
                    continue
        doc.close()
    except Exception as exc:
        logger.warning("Phase 12 page stroke extraction failed: %s", exc)
        return []
    return segs


def _ordinate_linear_dims(
    callouts: List[Dict[str, Any]],
    consumed_idxs: set,
    segs: List[Tuple[float, float, float, float]],
    views: List[Dict[str, Any]],
    unit_used: str,
    unit_factor: float,
    expected_scale: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Ordinate dimensions: datum-referenced dims from leader chains.

    Each ordinate label has a short axis-aligned stub beside it; the stub
    either runs to the feature itself or chains through a diagonal leader
    to an axis-aligned feature line (the diagonal's far endpoint is the
    feature coordinate when no feature segment survives). A set is
    accepted only with a datum `0` label, monotonic value-vs-coordinate
    order, and a <=0.5% scale fit for >=80% of labels; only fitting
    labels emit dims (the rest stay unconsumed for clarification).
    Without a calibrated sheet scale a set needs >=4 nonzero labels;
    with `expected_scale` (mm/pt from arrow dims) a datum + >=2 labels
    whose fit agrees with that scale within 0.5% also reconciles —
    ordinate sets on an already-calibrated sheet are real dims, not
    unclassified bare numbers. Mutates `consumed_idxs` for emitted
    labels (datum included: it is non-geometric)."""
    if not segs or not views:
        return []
    # Segment endpoint graph for leader chaining.
    def _key(x: float, y: float) -> Tuple[float, float]:
        return (round(x * 2.0) / 2.0, round(y * 2.0) / 2.0)

    by_pt: Dict[Tuple[float, float], List[int]] = {}
    for idx, s in enumerate(segs):
        by_pt.setdefault(_key(s[0], s[1]), []).append(idx)
        by_pt.setdefault(_key(s[2], s[3]), []).append(idx)

    def _chain_feature(stub_idx: int, axis: str) -> Optional[Tuple[float, Tuple[float, float]]]:
        """Follow stub -> (diagonal) -> long axis-aligned feature segment.
        Returns (feature_coord, feature_midpoint) or None. `axis` is the
        measured axis: 'H' = x coords via vertical stubs/feature lines."""
        s = segs[stub_idx]
        stub_coord = s[0] if axis == "H" else s[1]
        stub_len = math.hypot(s[2] - s[0], s[3] - s[1])
        # Stub itself reaching into a view is the feature line (datum edge).
        mid = (0.5 * (s[0] + s[2]), 0.5 * (s[1] + s[3]))
        if stub_len >= 25.0:
            return stub_coord, mid
        # BFS up to 3 hops through connected segments, preferring a long
        # axis-aligned segment parallel to the stub, then a shorter
        # aligned feature extension, then the far endpoint of a diagonal
        # leader (its tip sits on the feature coordinate even when the
        # feature line itself is short or merged into the view outline).
        visited = {stub_idx}
        frontier = [stub_idx]
        best: Optional[Tuple[int, float, float, Tuple[float, float]]] = None
        for _hop in range(3):
            nxt: List[int] = []
            for fi in frontier:
                fs = segs[fi]
                for ex, ey in ((fs[0], fs[1]), (fs[2], fs[3])):
                    for ni in by_pt.get(_key(ex, ey), []):
                        if ni in visited:
                            continue
                        visited.add(ni)
                        nxt.append(ni)
                        ns = segs[ni]
                        nlen = math.hypot(ns[2] - ns[0], ns[3] - ns[1])
                        # Strict alignment: a near-axis diagonal leader
                        # (0.4 pt drift over 14 pt) is a leader, not a
                        # feature line — its far endpoint is the coord.
                        _drift = (abs(ns[0] - ns[2]) if axis == "H"
                                  else abs(ns[1] - ns[3]))
                        aligned = _drift <= max(0.15, 0.01 * nlen)
                        if aligned and nlen >= 12.0:
                            coord = ns[0] if axis == "H" else ns[1]
                            nmid = (0.5 * (ns[0] + ns[2]), 0.5 * (ns[1] + ns[3]))
                            cand = (2 if nlen >= 25.0 else 1, nlen,
                                    coord, nmid)
                            if best is None or cand[:2] > best[:2]:
                                best = cand
                        elif not aligned and nlen >= 6.0:
                            # Diagonal leader: far endpoint from the
                            # shared joint is the feature point.
                            far = ((ns[2], ns[3])
                                   if _key(ns[0], ns[1]) == _key(ex, ey)
                                   else (ns[0], ns[1]))
                            coord = far[0] if axis == "H" else far[1]
                            cand = (0, nlen, coord, far)
                            if best is None or cand[:2] > best[:2]:
                                best = cand
            frontier = nxt
            if best is not None and best[0] >= 1:
                break
        if best is not None:
            return best[2], best[3]
        # No leader chain: the stub coordinate itself is the feature
        # coordinate (datum edge stubs, leaderless ordinate labels whose
        # label centre sits on the feature line). The group fit gate
        # rejects labels where this assumption is wrong.
        return stub_coord, mid

    # Candidate labels: bare numeric or qty-prefixed numeric, unconsumed.
    cand: List[Dict[str, Any]] = []
    for ci, c in enumerate(callouts):
        if ci in consumed_idxs:
            continue
        m = re.match(r"^(?:\d+\s*[x×X]\s*)?(\d+(?:[.,]\d+)?|\.\d+)$", c["text"].strip())
        if not m:
            continue
        cand.append({"ci": ci, "value_raw": _to_float(m.group(1)), "callout": c})
    if len(cand) < (3 if expected_scale else 5):
        return []

    # For each label, find stub segments on either measured axis.
    # entries[(axis, view_index)] = [{ci, value_raw, coord, callout, mid}]
    entries: Dict[Tuple[str, Optional[int]], List[Dict[str, Any]]] = {}
    for e in cand:
        c = e["callout"]
        bx0, by0, bx1, by1 = c["bbox"]
        for axis in ("H", "V"):
            best_stub: Optional[Tuple[float, int]] = None
            for idx, s in enumerate(segs):
                slen = math.hypot(s[2] - s[0], s[3] - s[1])
                if slen < 6.0 or slen > 260.0:
                    continue
                if axis == "H":
                    if abs(s[0] - s[2]) > 0.6:
                        continue
                    # Vertical stub: x within/near label x-range, y-range
                    # just below or above the label.
                    if not (bx0 - 5.0 <= s[0] <= bx1 + 5.0):
                        continue
                    gap = max(min(s[1], s[3]) - by1, by0 - max(s[1], s[3]))
                    if gap > 22.0:
                        continue
                    score = abs(s[0] - c["cx"]) + max(gap, 0.0)
                else:
                    if abs(s[1] - s[3]) > 0.6:
                        continue
                    if not (by0 - 5.0 <= s[1] <= by1 + 5.0):
                        continue
                    gap = max(min(s[0], s[2]) - bx1, bx0 - max(s[0], s[2]))
                    if gap > 22.0:
                        continue
                    score = abs(s[1] - c["cy"]) + max(gap, 0.0)
                if best_stub is None or score < best_stub[0]:
                    best_stub = (score, idx)
            if best_stub is None:
                continue
            feat = _chain_feature(best_stub[1], axis)
            if feat is None:
                continue
            coord, mid = feat
            v_idx, v_near = _nearest_view(mid[0], mid[1], views)
            if v_near is None:
                continue
            # Feature line must lie in/near its view (not a table border).
            vb = v_near.get("bbox") or []
            if len(vb) >= 4:
                if axis == "H" and not (vb[0] - 6.0 <= coord <= vb[2] + 6.0):
                    continue
                if axis == "V" and not (vb[1] - 6.0 <= coord <= vb[3] + 6.0):
                    continue
            # Two ordinate sets can share a view+axis (left and right
            # label columns): subgroup by which side of the view centre
            # the label sits on.
            vb2 = v_near.get("bbox") or [0, 0, 0, 0]
            side = (c["cx"] < 0.5 * (vb2[0] + vb2[2])) if axis == "V" \
                else (c["cy"] < 0.5 * (vb2[1] + vb2[3]))
            entries.setdefault((axis, v_idx, side), []).append(
                {**e, "coord": coord, "mid": mid, "view_type": v_near.get("view_type")})

    out: List[Dict[str, Any]] = []
    for (axis, v_idx, _side), group in entries.items():
        datums = [g for g in group if g["value_raw"] == 0.0]
        nonzero = [g for g in group if g["value_raw"] > 0.0]
        if len(datums) != 1 or len(nonzero) < (2 if expected_scale else 4):
            logger.debug("ordinate group %s/%s rejected: %d datums, %d nonzero",
                         axis, v_idx, len(datums), len(nonzero))
            continue
        datum_coord = datums[0]["coord"]
        # Monotonic: values strictly increase with distance from datum on
        # one side (all coords on the same side of the datum).
        signs = {1 if g["coord"] > datum_coord else -1 for g in nonzero
                 if abs(g["coord"] - datum_coord) > 1.0}
        if len(signs) != 1:
            continue
        ordered = sorted(nonzero, key=lambda g: abs(g["coord"] - datum_coord))
        if any(ordered[k + 1]["value_raw"] < ordered[k]["value_raw"]
               for k in range(len(ordered) - 1)):
            continue
        ratios = [(g["value_raw"] * unit_factor) / abs(g["coord"] - datum_coord)
                  for g in nonzero if abs(g["coord"] - datum_coord) > 3.0]
        if len(ratios) < (2 if expected_scale else 4):
            continue
        scale = float(np.median(ratios))
        # A small set reconciled against a calibrated sheet must agree
        # with that scale; a large set may carry its own view scale.
        if expected_scale and len(nonzero) < 4 and abs(
                scale - expected_scale) / max(expected_scale, 1e-9) \
                > SCALE_CONSISTENCY_MAX_REL:
            continue
        inliers = []
        for g in nonzero:
            span = abs(g["coord"] - datum_coord)
            if span <= 3.0:
                continue
            value_mm = g["value_raw"] * unit_factor
            if abs(value_mm - scale * span) <= max(0.1, 0.005 * value_mm):
                inliers.append(g)
        if len(inliers) < (2 if expected_scale else 4) \
                or len(inliers) < 0.8 * len(nonzero):
            continue
        logger.debug(
            "ordinate group %s/%s datum %.1f scale %.4f inliers %s "
            "excluded %s", axis, v_idx, datum_coord, scale,
            [(g["callout"]["text"], round(g["coord"], 1)) for g in inliers],
            [(g["callout"]["text"], round(g["coord"], 1))
             for g in nonzero if g not in inliers])
        for g in inliers:
            c = g["callout"]
            span = abs(g["coord"] - datum_coord)
            if axis == "H":
                tip1, tip2 = [datum_coord, c["cy"]], [g["coord"], c["cy"]]
            else:
                tip1, tip2 = [c["cx"], datum_coord], [c["cx"], g["coord"]]
            out.append({
                "value_raw": g["value_raw"],
                "value_mm": round(g["value_raw"] * unit_factor, 4),
                "symbol": None,
                "unit": unit_used,
                "axis": axis,
                "tip1": tip1,
                "tip2": tip2,
                "measured_span_pt": round(span, 3),
                "view_type": g["view_type"],
                "view_index": v_idx,
                "raw_text": c["text"].strip(),
                "bbox": c["bbox"],
                "source": "ordinate",
                "ordinate_datum_coord_pt": round(datum_coord, 3),
            })
            consumed_idxs.add(g["ci"])
        consumed_idxs.add(datums[0]["ci"])
    return out


def _trace_extensions(
    ld: Dict[str, Any],
    thin_segs: List[Tuple[float, float, float, float]],
    views: List[Dict[str, Any]],
) -> None:
    """Witness-line tracing (additive): for each tip, find a thin segment parallel to the
    extension direction (perpendicular to the dim axis), collinear with the tip within
    3 pt, spanning near the tip. If a traced segment endpoint lands within 3 pt of a view
    circle center / circle edge / view bbox edge, record a `bound_to` hint."""
    ti, tj = ld.get("tip1"), ld.get("tip2")
    if not ti or not tj:
        ld["extension_traced"] = {"tip1": False, "tip2": False}
        return
    span = math.hypot(tj[0] - ti[0], tj[1] - ti[1])
    traced = {"tip1": False, "tip2": False}
    ld["extension_traced"] = traced
    if span < 1e-9 or not thin_segs:
        return
    ux, uy = (tj[0] - ti[0]) / span, (tj[1] - ti[1]) / span
    px, py = -uy, ux  # extension direction
    bound_by_tip: Dict[str, Dict[str, Any]] = {}
    for tip_key, tip in (("tip1", ti), ("tip2", tj)):
        best_bound: Optional[Dict[str, Any]] = None
        best_bbox_edge: Optional[Dict[str, Any]] = None
        for x1, y1, x2, y2 in thin_segs:
            sx, sy = x2 - x1, y2 - y1
            slen = math.hypot(sx, sy)
            if slen < 4.0 or abs((sx * px + sy * py) / slen) < 0.92:
                continue  # not parallel to extension direction
            # Collinearity: tip's perpendicular distance to the segment line, and the
            # tip's projection must fall near the segment span (gap/overshoot allowed).
            rx, ry = tip[0] - x1, tip[1] - y1
            if abs(rx * ux + ry * uy) > 3.0:
                continue
            proj = (rx * sx + ry * sy) / slen
            if proj < -8.0 or proj > slen + 8.0:
                continue
            traced[tip_key] = True
            for ex, ey in ((x1, y1), (x2, y2)):
                for v in views:
                    for c in (v.get("circles") or []):
                        g = _circle_geom(c)
                        if g is None:
                            continue
                        d_center = math.hypot(ex - g[0], ey - g[1])
                        if d_center <= 3.0:
                            cand = {"kind": "circle_center", "tip": tip_key,
                                    "view_type": v.get("view_type"),
                                    "circle": {"cx": g[0], "cy": g[1], "radius": g[2],
                                               "diameter": round(2.0 * g[2], 3)},
                                    "point": [round(ex, 3), round(ey, 3)],
                                    "distance_pt": round(d_center, 3)}
                        elif abs(d_center - g[2]) <= 3.0:
                            cand = {"kind": "edge", "tip": tip_key,
                                    "view_type": v.get("view_type"),
                                    "circle": {"cx": g[0], "cy": g[1], "radius": g[2],
                                               "diameter": round(2.0 * g[2], 3)},
                                    "point": [round(ex, 3), round(ey, 3)],
                                    "distance_pt": round(abs(d_center - g[2]), 3)}
                        else:
                            continue
                        if best_bound is None or cand["distance_pt"] < best_bound["distance_pt"]:
                            best_bound = cand
                    bbox = v.get("bbox") or []
                    if len(bbox) >= 4 and best_bbox_edge is None:
                        bx0, by0, bx1, by1 = (float(bbox[0]), float(bbox[1]),
                                              float(bbox[2]), float(bbox[3]))
                        on_v = (abs(ex - bx0) <= 3.0 or abs(ex - bx1) <= 3.0) and by0 - 3.0 <= ey <= by1 + 3.0
                        on_h = (abs(ey - by0) <= 3.0 or abs(ey - by1) <= 3.0) and bx0 - 3.0 <= ex <= bx1 + 3.0
                        if on_v or on_h:
                            best_bbox_edge = {"kind": "edge", "tip": tip_key,
                                          "view_type": v.get("view_type"),
                                          "point": [round(ex, 3), round(ey, 3)],
                                          "distance_pt": round(min(abs(ex - bx0), abs(ex - bx1),
                                                                   abs(ey - by0), abs(ey - by1)), 3)}
        if best_bound is None:
            best_bound = best_bbox_edge
        if best_bound is not None:
            bound_by_tip[tip_key] = best_bound
    if bound_by_tip:
        ld["bound_to_by_tip"] = bound_by_tip
        # Prefer a circle_center hint, then closest.
        ld["bound_to"] = min(
            bound_by_tip.values(),
            key=lambda b: (0 if b["kind"] == "circle_center" else 1, b["distance_pt"]),
        )


def _merge_nearby_callout_lines(
    words: List[Tuple[float, float, float, float, str]],
    excluded: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Group horizontally adjacent words on the same baseline (e.g. '4X', 'Ø9', 'THRU') into clean callouts."""
    work = []
    excluded_words = []
    for x0, y0, x1, y1, txt in words:
        # Fullwidth catalog text ('１２', '８．５') is the ASCII label
        # it prints; fold before any numeric matching.
        t = unicodedata.normalize("NFKC", txt).strip()
        if not t:
            continue
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if _point_in_excluded(cx, cy, excluded):
            excluded_words.append((x0, y0, x1, y1, t))
            continue
        work.append((x0, y0, x1, y1, t))

    work.sort(key=lambda w: (round(w[1] / 6.0), w[0]))
    lines: List[Dict[str, Any]] = []
    for x0, y0, x1, y1, t in work:
        cy = 0.5 * (y0 + y1)
        lh = max(6.0, y1 - y0)
        placed = False
        for ln in lines:
            lcy = 0.5 * (ln["bbox"][1] + ln["bbox"][3])
            gap_x = x0 - ln["bbox"][2]
            prev_last = ln["text"].rsplit(" ", 1)[-1].strip()
            # Never glue two separate bare dimension numbers on adjacent parallel lines (e.g. '60 40', '90 70')
            if _NUM_RE.match(prev_last) and _NUM_RE.match(t):
                continue
            # Never glue two dimension tokens ('6.0mm 13.0mm' is two labels;
            # '8.0mm 0.31in' is a dual pair bound later, not one callout).
            _uc_m = _unit_context_helpers()
            if _uc_m is not None:
                _pt = _uc_m.parse_dimension_token(prev_last)
                _tt = _uc_m.parse_dimension_token(t)
                # Bracketed integer "(6)" is a places suffix, not a dual
                # secondary; only decimal bracketed tokens count, and only
                # against a non-bracketed partner (bracketed table cells
                # "(0) (0.0) (0.00)" stay glued).
                def _br_dec(tok):
                    return bool(tok.get("bracketed")
                                and "." in tok.get("value_text", ""))
                if _pt is not None and _tt is not None and (
                        _pt.get("unit") or _tt.get("unit")
                        or (_br_dec(_pt) and not _tt.get("bracketed"))
                        or (_br_dec(_tt) and not _pt.get("bracketed"))):
                    continue
            # Decimal fragment split by extraction ('8.' + '5' with
            # overlapping bboxes, fullwidth decimal point): one token.
            if prev_last.endswith(".") and t.isdigit() \
                    and abs(cy - lcy) <= max(4.5, lh * 0.55) \
                    and -14.0 <= gap_x <= 4.0:
                ln["text"] = f"{ln['text']}{t}"
                ln["bbox"] = [min(ln["bbox"][0], x0), min(ln["bbox"][1], y0), max(ln["bbox"][2], x1), max(ln["bbox"][3], y1)]
                ln["cx"] = 0.5 * (ln["bbox"][0] + ln["bbox"][2])
                ln["cy"] = 0.5 * (ln["bbox"][1] + ln["bbox"][3])
                placed = True
                break
            if abs(cy - lcy) <= max(4.5, lh * 0.55) and -4.0 <= gap_x <= max(18.0, lh * 1.4):
                ln["text"] = f"{ln['text']} {t}"
                ln["bbox"] = [min(ln["bbox"][0], x0), min(ln["bbox"][1], y0), max(ln["bbox"][2], x1), max(ln["bbox"][3], y1)]
                ln["cx"] = 0.5 * (ln["bbox"][0] + ln["bbox"][2])
                ln["cy"] = 0.5 * (ln["bbox"][1] + ln["bbox"][3])
                placed = True
                break
        if not placed:
            lines.append({"text": t, "bbox": [x0, y0, x1, y1], "cx": 0.5 * (x0 + x1), "cy": cy})
    # Rescue callout fragments split by an excluded-region boundary:
    # "2X M2" inside an isometric-view box + "X 0.4 THRU" outside it
    # is one thread callout. Only fragment-shaped tokens (qty / M-size
    # / pitch separator / bare value) immediately adjacent on the same
    # baseline to a dimensional-fragment line are re-attached; title
    # block / notes prose is never pulled back in.
    _frag_tok = re.compile(
        r"^(?:\d+\s*[x×X]|[x×X]|M\d+(?:\.\d+)?|"
        r"[Øø∅⌀]?\d+(?:\.\d+)?|\.\d+|THRU|THROUGH|TAP)$",
        re.IGNORECASE)
    for ln in lines:
        for _side in ("pre", "post"):
            for _ in range(4):
                txt = ln["text"].strip()
                if _side == "pre" and not re.match(
                        r"^[x×X]\s|^(?:THRU|THROUGH)\b"
                        r"|^M\d+(?:\.\d+)?\s*[x×X]\s*[\d.]+\s+"
                        r"(?:THRU|THROUGH|TAP)\b", txt, re.IGNORECASE):
                    break
                if _side == "post" and not re.search(
                        r"(?:\bM\d+(?:\.\d+)?|[x×X])\s*$", txt,
                        re.IGNORECASE):
                    break
                lcy = 0.5 * (ln["bbox"][1] + ln["bbox"][3])
                lh = max(6.0, ln["bbox"][3] - ln["bbox"][1])
                best = None
                for (x0, y0, x1, y1, t) in excluded_words:
                    if not _frag_tok.match(t):
                        continue
                    # Once the M-size head is re-attached only a
                    # quantity prefix may still join ("2X M2 X 0.4").
                    if _side == "pre" and txt.upper().startswith("M") \
                            and not re.fullmatch(r"\d+\s*[x×X]", t,
                                                 re.IGNORECASE):
                        continue
                    if abs(0.5 * (y0 + y1) - lcy) > max(4.5, lh * 0.55):
                        continue
                    gap = (ln["bbox"][0] - x1) if _side == "pre" \
                        else (x0 - ln["bbox"][2])
                    if -4.0 <= gap <= 10.0 and (
                            best is None or gap < best[0]):
                        best = (gap, x0, y0, x1, y1, t)
                if best is None:
                    break
                _g, x0, y0, x1, y1, t = best
                excluded_words.remove((x0, y0, x1, y1, t))
                ln["text"] = (f"{t} {ln['text']}" if _side == "pre"
                              else f"{ln['text']} {t}")
                ln["bbox"] = [min(ln["bbox"][0], x0), min(ln["bbox"][1], y0),
                              max(ln["bbox"][2], x1), max(ln["bbox"][3], y1)]
                ln["cx"] = 0.5 * (ln["bbox"][0] + ln["bbox"][2])
                ln["cy"] = 0.5 * (ln["bbox"][1] + ln["bbox"][3])
    return lines


def _remaining_callouts(callouts: List[Dict[str, Any]],
                        consumed_idxs: set) -> List[Dict[str, Any]]:
    remaining = [c for ci, c in enumerate(callouts) if ci not in consumed_idxs]
    # Dual-unit evidence is a sheet property: count dual callouts already
    # consumed as dims/leaders too. Otherwise extracting one more dual
    # leader drops the remaining count below the split threshold and
    # neighbouring bare secondary values (e.g. "7.94" over a thread
    # callout) lose the dual context that classified them.
    n_dual = sum(1 for c in callouts if c.get("dual") is not None)
    out: List[Dict[str, Any]] = []
    for c in remaining:
        if c.get("dual") is not None:
            if n_dual >= 2:
                texts = c.get("dual_texts") or [
                    c["dual"]["primary_text"], c["dual"]["secondary_text"]]
                bboxes = c.get("dual_bboxes") or [c["bbox"]] * len(texts)
                out.extend({**c, "text": t, "bbox": bb,
                            "cx": 0.5 * (bb[0] + bb[2]),
                            "cy": 0.5 * (bb[1] + bb[3])}
                           for t, bb in zip(texts, bboxes))
            else:
                out.append({**c, "text":
                            f"{c['dual']['primary_text']} "
                            f"[{c['dual']['secondary_text']}]"})
        elif c.get("limit") is not None:
            bboxes = c.get("limit_bboxes") or [c["bbox"], c["bbox"]]
            for t, bb in zip((c["limit"]["max_text"], c["limit"]["min_text"]),
                             bboxes):
                out.append({**c, "text": t, "bbox": bb,
                            "cx": 0.5 * (bb[0] + bb[2]),
                            "cy": 0.5 * (bb[1] + bb[3])})
        else:
            out.append(c)
    return out

# ---------------------------------------------------------------------------
# Phase 15 round 5: raster-view letter dimensions keyed to tables.
#
# Catalog sheets whose orthographic/isometric views are embedded raster
# line art carry their dimensions as letter symbols in the raster ink
# (ØOD, ØB, W, F, R / A, B, C) keyed to a vector-text spec or variant
# table. There are no vector arrowheads to pair and the raster ink is
# typically NOT to scale, so these dims must never calibrate scale:
# the table values are authoritative, ink extents only identify which
# view/axis each letter dimensions. Emitted dims therefore carry the
# truthful ink span as measured_span_pt with source="raster_spec_table"
# / "raster_variant_table" and are appended after scale calibration.
# Features the table does not dimension (mounting-hole count/position,
# hole pattern in an isometric view) become precise blocking issues,
# never guessed geometry.
# ---------------------------------------------------------------------------

_SPEC_GEOM_KEYWORDS = (
    "bore", "diameter", "width", "flat", "thickness", "length",
    "height", "depth", "location", "across", "radius",
)
_SPEC_EXCLUDE_KEYWORDS = (
    "tolerance", "recommended", "gap", "wrench", "torque", "weight",
    "temperature", "material", "finish", "perpendicularity",
)


def _word_rows(words: List[Any]) -> List[List[Tuple[float, float, float, float, str]]]:
    """Group sheet words into text rows (cy within 4 pt), x-sorted."""
    rows: List[List[Tuple[float, float, float, float, str]]] = []
    for w in sorted(words or [], key=lambda t: (0.5 * (t[1] + t[3]), t[0])):
        cy = 0.5 * (float(w[1]) + float(w[3]))
        placed = False
        for row in rows:
            rcy = 0.5 * (row[0][1] + row[0][3])
            if abs(cy - rcy) <= 4.0:
                row.append((float(w[0]), float(w[1]), float(w[2]),
                            float(w[3]), str(w[4])))
                placed = True
                break
        if not placed:
            rows.append([(float(w[0]), float(w[1]), float(w[2]),
                          float(w[3]), str(w[4]))])
    for row in rows:
        row.sort(key=lambda t: t[0])
    return rows


def _parse_raster_spec_table(
        words: List[Any]) -> List[Dict[str, Any]]:
    """Geometric spec-table entries: 'Label (SYM) value unit' cells.

    A text row may carry two table columns; each value+unit token
    closes one cell whose label is the text since the previous cell.
    Only geometric labels (bore/diameter/width/flats/...) with an
    explicit unit, plus threaded-hole M-sizes, are returned.
    Tolerance/gap/torque/weight cells are excluded by label.
    """
    entries: List[Dict[str, Any]] = []
    num_re = re.compile(r"^\+?(\d+(?:\.\d+)?|\.\d+)$")
    glued_re = re.compile(r"^\+?(\d+(?:\.\d+)?|\.\d+)(mm|in)$", re.I)
    thread_re = re.compile(r"^M(\d+(?:\.\d+)?)$")
    for row in _word_rows(words):
        seg_start = 0
        i = 0
        while i < len(row):
            tok = row[i][4].strip()
            value = unit = None
            end = i
            m_glued = glued_re.match(tok)
            m_num = num_re.match(tok)
            m_thr = thread_re.match(tok)
            if m_glued:
                value, unit = float(m_glued.group(1)), m_glued.group(2).lower()
            elif m_num and i + 1 < len(row) \
                    and row[i + 1][4].strip().lower() in ("mm", "in"):
                value = float(m_num.group(1))
                unit = row[i + 1][4].strip().lower()
                end = i + 1
            elif m_thr:
                value, unit = float(m_thr.group(1)), "thread"
            if value is None:
                i += 1
                continue
            label_tokens = [t[4] for t in row[seg_start:i]]
            label = " ".join(label_tokens).strip(" :/-")
            cell_tokens = row[seg_start:end + 1]
            value_idx = i
            seg_start = end + 1
            i = end + 1
            low = label.lower()
            if not label or len(label) > 48:
                continue
            # Spec-table labels are Title Case; a lowercase label
            # fragment is prose ("...30mm bore, 54mm OD..."), not a
            # table cell.
            if not label_tokens[0][:1].isupper():
                continue
            if any(k in low for k in _SPEC_EXCLUDE_KEYWORDS):
                continue
            is_thread_hole = unit == "thread" and "hole" in low
            if unit == "thread" and not is_thread_hole:
                continue  # clamp/forged screw hardware, not a hole dim
            if not is_thread_hole and not any(
                    k in low for k in _SPEC_GEOM_KEYWORDS):
                continue
            sym = None
            m_sym = re.search(r"\(([A-Za-z]{1,3})\)\s*(?:MAX|MIN)?$", label)
            if m_sym:
                sym = m_sym.group(1).upper()
            elif label_tokens and re.fullmatch(
                    r"[A-Z]{1,3}", label_tokens[-1]) \
                    and len(label_tokens) >= 2:
                sym = label_tokens[-1]
            entries.append({
                "label": label, "symbol": sym, "value": value,
                "unit": unit,
                "value_mm": round(value * (25.4 if unit == "in" else 1.0), 4),
                "raw_text": " ".join(t[4] for t in cell_tokens),
                "bbox": [min(t[0] for t in cell_tokens),
                         min(t[1] for t in cell_tokens),
                         max(t[2] for t in cell_tokens),
                         max(t[3] for t in cell_tokens)],
                "value_bbox": [row[value_idx][0], row[value_idx][1],
                               row[end][2], row[end][3]],
            })
    # Dedupe identical label+value (title/description restatements are
    # prose rows and rarely parse as cells; spec rows win by order).
    seen = set()
    out = []
    for e in entries:
        key = (e["label"].lower(), e["value"], e["unit"])
        if key in seen:
            continue
        seen.add(key)
        out.append(e)
    return out


def _parse_raster_variant_table(
        words: List[Any], sheet_unit: str) -> Optional[Dict[str, Any]]:
    """Variant size table: letter columns (A B C) + part-number rows.

    Header row carries >=3 single-letter column heads; each data row
    below fills every letter column (x-aligned numeric cells) and
    carries a part-number token left of the first column. A size
    token with an inch mark whose number equals one column value
    proves the table unit is inches.
    """
    rows = _word_rows(words)
    for hi, row in enumerate(rows):
        heads = [(t, t[4].strip()) for t in row
                 if re.fullmatch(r"[A-E]", t[4].strip())]
        if len(heads) < 3:
            continue
        letters = [h[1] for h in heads]
        if len(set(letters)) != len(letters):
            continue
        head_cx = {h[1]: 0.5 * (h[0][0] + h[0][2]) for h in heads}
        first_x = min(h[0][0] for h in heads)
        variants = []
        for row2 in rows[hi + 1:hi + 8]:
            if row2[0][1] - row[0][1] > 70.0:
                break
            values: Dict[str, float] = {}
            part = None
            size_label = None
            used = []
            for t in row2:
                txt = t[4].strip()
                cx = 0.5 * (t[0] + t[2])
                if re.fullmatch(r"\d+(?:\.\d+)?|\.\d+", txt):
                    for letter in letters:
                        if abs(cx - head_cx[letter]) <= 20.0:
                            values[letter] = float(txt)
                            used.append(t)
                elif first_x - 160.0 <= t[0] < first_x \
                        and re.search(r"\d", txt) \
                        and re.search(r"[A-Za-z]", txt) \
                        and len(txt) >= 4:
                    part = txt
                    used.append(t)
                elif re.fullmatch(r"\d+(?:\.\d+)?[\"”]", txt) \
                        and t[0] >= first_x - 160.0:
                    size_label = txt
                    used.append(t)
            if part and len(values) == len(letters) and used:
                variants.append({"id": part, "size_label": size_label,
                                 "values": values,
                                 "bbox": [min(t[0] for t in used),
                                          min(t[1] for t in used),
                                          max(t[2] for t in used),
                                          max(t[3] for t in used)]})
        if len(variants) < 2:
            continue
        unit = sheet_unit
        unit_proven = False
        for v in variants:
            sl = v.get("size_label") or ""
            m = re.match(r"(\d+(?:\.\d+)?)", sl)
            if m and any(abs(float(m.group(1)) - val) <= 0.001
                         for val in v["values"].values()):
                unit = "in"
                unit_proven = True
                break
        factor = 25.4 if unit == "in" else 1.0
        for v in variants:
            v["envelope_mm"] = [round(v["values"][letter] * factor, 3)
                                for letter in letters]
        return {"letters": letters, "unit": unit,
                "unit_proven": unit_proven, "variants": variants,
                "bbox": [min(t[0] for t in row), row[0][1],
                         max(t[2] for t in row),
                         variants[-1]["bbox"][3]]}
    return None


def parse_vector_pdf_dimensions(
    sheet: Dict[str, Any],
    symbol_values: Optional[Dict[str, float]] = None,
    pdf_path: Optional[Any] = None,
    page_index: int = 0,
) -> Dict[str, Any]:
    """Parse linear dimensions, leader hole/radius/chamfer callouts, and calibrate `mm_per_pt` from geometry.

    Returns:
      linear_dims: [{value_raw, value_mm, unit, axis, tip1, tip2, measured_span_pt, view_type, raw_text, bbox, callout_delta_mm?}]
      leader_callouts: [{kind, quantity, value_raw, value_mm, depth_mm, thru, typ, angle_deg, raw_text, view_type, bbox, target_circle?}]
      mm_per_pt: float | None
      scale_residual_rel: float | None
      scale_calibrated: bool
      per_view_scale: {view_type: {mm_per_pt, residual_rel, n_dims, calibrated, ...}}
      primary_view_type: str | None  (view whose scale is top-level mm_per_pt)
      unit_used: str
      unit_explicit: bool
      unit_assumed: bool
      issues: [str]
      consumed_texts: set[str]  (exact raw line strings parsed as dimensional)
    """
    arrows = list(sheet.get("arrowheads") or [])
    views = sheet.get("views") or []
    excluded = sheet.get("excluded_boxes") or []
    words = sheet.get("words") or []
    units = sheet.get("units")
    units_explicit = bool(sheet.get("units_explicit"))
    _uctx_sheet = sheet.get("unit_context") if isinstance(sheet.get("unit_context"), dict) else {}
    # Sheet unit context determines the dual-unit primary side; fall back to
    # the segmenter's unit, then to dual-pair ordering evidence below.
    primary_unit: Optional[str] = units if units in ("mm", "in") else (
        _uctx_sheet.get("unit") if _uctx_sheet.get("unit") in ("mm", "in") else None)
    unit_used = units or primary_unit or "mm"
    unit_assumed = not units_explicit
    unit_factor = 25.4 if unit_used == "in" else 1.0

    callouts = _merge_nearby_callout_lines(words, excluded)
    # Phase 15: tolerance/deviation values bind to their nominal label
    # before dual binding/pairing, so a deviation never pairs as a
    # nominal span and steals it from the real dimension.
    callouts = _bind_tolerance_callouts(callouts)
    # Phase 15 round 2: surface-finish / thread-major / descriptor-
    # diameter bare values are not linear spans (see helper).
    _dual_sheet_pre = bool(
        _uctx_sheet.get("dual") or _uctx_sheet.get("secondary_unit")
        or sum(1 for c in callouts
               if re.match(r"^\[\s*\d+(?:\.\d+)?\s*\]$",
                           str(c.get("text") or "").strip())) >= 2)
    _mark_non_span_labels(callouts, _dual_sheet_pre)
    consumed_idxs: set[int] = set()
    issues: List[str] = []

    # 0a. Dual-unit binding (Phase 12): stacked/adjacent/bracketed pairs
    #     become ONE callout before arrow matching, so the secondary token
    #     never creates a second dim and neither side is converted with the
    #     wrong unit factor. Bare pairs need dual evidence (see docstring).
    uc = _unit_context_helpers()
    dual_bound_callouts: List[Dict[str, Any]] = []
    if uc is not None:
        try:
            _pairs = uc.bind_dual_unit_pairs(callouts, primary_unit=primary_unit)
        except Exception as exc:
            logger.warning("Phase 12 dual-unit binding failed: %s", exc)
            _pairs = []

        def _pair_has_explicit(p: Dict[str, Any]) -> bool:
            for t in p.get("texts") or []:
                tok = uc.parse_dimension_token(t)
                if tok and (tok.get("unit") or tok.get("bracketed")):
                    return True
            return False

        _dual_evidence = bool(_uctx_sheet.get("dual")) or len(_pairs) >= 2
        _accepted = [p for p in _pairs if _dual_evidence or _pair_has_explicit(p)]
        if _accepted:
            _consumed_pair_idxs: set = set()
            _bound_by_first: Dict[int, Dict[str, Any]] = {}
            for p in _accepted:
                i, j = p["indexes"]
                _consumed_pair_idxs.update((i, j))
                _bound_by_first[min(i, j)] = p
            _new_callouts: List[Dict[str, Any]] = []
            for ci, c in enumerate(callouts):
                if ci in _bound_by_first:
                    p = _bound_by_first[ci]
                    i, j = p["indexes"]
                    a, b = callouts[i], callouts[j]
                    bbox = [min(a["bbox"][0], b["bbox"][0]), min(a["bbox"][1], b["bbox"][1]),
                            max(a["bbox"][2], b["bbox"][2]), max(a["bbox"][3], b["bbox"][3])]
                    entry = {
                        "text": p["primary_text"],
                        "bbox": bbox,
                        "cx": 0.5 * (bbox[0] + bbox[2]),
                        "cy": 0.5 * (bbox[1] + bbox[3]),
                        "dual": p,
                        "dual_texts": list(p.get("texts") or []),
                        "dual_bboxes": [list(a["bbox"]), list(b["bbox"])],
                    }
                    _new_callouts.append(entry)
                    dual_bound_callouts.append(entry)
                elif ci not in _consumed_pair_idxs:
                    _new_callouts.append(c)
            callouts = _new_callouts
            # Consistent dual ordering is unit evidence for bare dims when
            # the sheet unit is otherwise unknown (still flagged assumed).
            if primary_unit is None and len(_accepted) >= 2:
                _primaries = {p["primary_unit"] for p in _accepted
                              if p.get("primary_source") != "sheet_unit_context"}
                if len(_primaries) == 1:
                    primary_unit = _primaries.pop()
                    if not units:
                        unit_used = primary_unit
                        unit_factor = 25.4 if unit_used == "in" else 1.0

    # 0a2. Limit-dimension pairs: stacked max-over-min bare values
    #      (1.125 over 1.123) are ONE dimension whose span sits between
    #      the limits; picking either side biases scale calibration.
    #      Requires >=2 such pairs on the sheet (limit-dimensioning
    #      evidence) so two close parallel dims are never merged.
    _limit_cands: List[Tuple[float, int, int]] = []
    for _i in range(len(callouts)):
        for _j in range(len(callouts)):
            if _i == _j:
                continue
            _a, _b = callouts[_i], callouts[_j]  # a = top (max), b = bottom (min)
            if "dual" in _a or "dual" in _b:
                continue
            _ta, _tb = _a["text"].strip(), _b["text"].strip()
            _ma = re.match(r"^(\d+(?:[.,]\d+)?|\.\d+)(?:\s*\(\s*\d+\s*\))?$", _ta)
            if not (_ma and _NUM_RE.match(_tb)):
                continue
            _va, _vb = _to_float(_ma.group(1)), _to_float(_tb)
            if _va <= _vb or _vb <= 0 or _va / _vb > 1.05:
                continue
            _ba, _bb = _a["bbox"], _b["bbox"]
            _x_overlap = min(_ba[2], _bb[2]) - max(_ba[0], _bb[0])
            _v_gap = _bb[1] - _ba[3]
            _h = max(1.0, min(_ba[3] - _ba[1], _bb[3] - _bb[1]))
            if _x_overlap >= 0.5 * min(_ba[2] - _ba[0], _bb[2] - _bb[0]) \
                    and -0.5 * _h <= _v_gap <= 0.9 * _h:
                _limit_cands.append((_va / _vb - 1.0, _i, _j))
    _limit_cands.sort()
    _limit_used: set = set()
    _limit_pairs: List[Tuple[int, int]] = []
    for _rel, _i, _j in _limit_cands:
        if _i in _limit_used or _j in _limit_used:
            continue
        _limit_used.update((_i, _j))
        _limit_pairs.append((_i, _j))
    if len(_limit_pairs) >= 2:
        _limit_by_first = {min(i, j): (i, j) for i, j in _limit_pairs}
        _limit_consumed = {idx for pair in _limit_pairs for idx in pair}
        _new_callouts = []
        for ci, c in enumerate(callouts):
            if ci in _limit_by_first:
                i, j = _limit_by_first[ci]
                top, bot = callouts[i], callouts[j]
                bbox = [min(top["bbox"][0], bot["bbox"][0]),
                        min(top["bbox"][1], bot["bbox"][1]),
                        max(top["bbox"][2], bot["bbox"][2]),
                        max(top["bbox"][3], bot["bbox"][3])]
                _new_callouts.append({
                    "text": top["text"].strip(),
                    "bbox": bbox,
                    "cx": 0.5 * (bbox[0] + bbox[2]),
                    "cy": 0.5 * (bbox[1] + bbox[3]),
                    "limit_bboxes": [list(top["bbox"]), list(bot["bbox"])],
                    "limit": {
                        "max_value": _to_float(re.match(
                            r"^(\d+(?:[.,]\d+)?|\.\d+)", top["text"].strip()).group(1)),
                        "min_value": _to_float(bot["text"].strip()),
                        "max_text": top["text"].strip(),
                        "min_text": bot["text"].strip(),
                    },
                })
            elif ci not in _limit_consumed:
                _new_callouts.append(c)
        callouts = _new_callouts

    # 0b. Per-callout label interpretation for linear matching: dual-bound,
    #     single-string dual, explicit-suffix token, bracketed secondary,
    #     or bare numeric in sheet units. Symbol (Ø/R) and qty-prefixed
    #     labels are leader callouts, never linear dims.
    label_info: Dict[int, Dict[str, Any]] = {}
    for ci, c in enumerate(callouts):
        if c.get("tolerance_only") or c.get("surface_finish") is not None \
                or c.get("thread_major") is not None \
                or c.get("dual_stock_secondary") is not None \
                or c.get("diameter_descriptor"):
            continue  # non-span label: never pairs to an arrow span
        txt = c["text"].strip()
        info: Optional[Dict[str, Any]] = None
        if c.get("limit") is not None:
            _lim = c["limit"]
            _mean = 0.5 * (_lim["max_value"] + _lim["min_value"])
            label_info[ci] = {
                "value_raw": _mean,
                "value_mm": round(_mean * unit_factor, 4),
                "unit": unit_used,
                "raw_text": _lim["max_text"],
                "limit": _lim,
            }
            continue
        dual = c.get("dual")
        if dual is None and uc is not None:
            try:
                dual = uc.parse_dual_dimension(txt, primary_unit=primary_unit)
            except Exception:
                dual = None
            if dual is not None:
                c["dual"] = dual
                c["dual_texts"] = [txt]
                dual_bound_callouts.append(c)
        if dual is not None:
            sym = dual.get("symbol")
            if not sym and not dual.get("quantity"):
                info = {
                    "value_raw": float(dual["primary_value"]),
                    "value_mm": round(float(dual["value_mm"]), 4),
                    "unit": dual["primary_unit"],
                    "raw_text": dual["primary_text"],
                    "dual": dual,
                }
        elif uc is not None:
            tok = uc.parse_dimension_token(txt)
            if tok is not None and tok["value"] > 0 and not tok.get("symbol") \
                    and not tok.get("quantity"):
                if tok.get("unit"):
                    info = {
                        "value_raw": float(tok["value"]),
                        "value_mm": round(float(tok["value"])
                                          * (25.4 if tok["unit"] == "in" else 1.0), 4),
                        "unit": tok["unit"],
                        "raw_text": txt,
                    }
                elif tok.get("bracketed") and primary_unit in ("mm", "in"):
                    # Lone bracketed token = secondary side; its unit is
                    # the opposite of the sheet primary by convention.
                    sec_unit = "in" if primary_unit == "mm" else "mm"
                    info = {
                        "value_raw": float(tok["value"]),
                        "value_mm": round(float(tok["value"])
                                          * (25.4 if sec_unit == "in" else 1.0), 4),
                        "unit": sec_unit,
                        "raw_text": txt,
                        "bracketed_secondary": True,
                    }
        if info is None:
            _m_dia = _DIA_SUFFIX_RE.match(txt)
            if _m_dia:
                # '12 Dia h6': diameter drawn across extension lines;
                # pairs as a linear span, fit class recorded. If no
                # arrow pair binds it, the leader pass emits it as a
                # diameter callout instead.
                _v_dia = _to_float(_m_dia.group(1))
                if _v_dia > 0:
                    info = {
                        "value_raw": _v_dia,
                        "value_mm": round(_v_dia * unit_factor, 4),
                        "unit": unit_used,
                        "raw_text": txt,
                        "diameter_label": True,
                        "fit_class": _m_dia.group(2),
                    }
            _m_places = re.match(
                r"^(\d+(?:[.,]\d+)?|\.\d+)\s*\(\s*(\d+)\s*\)$", txt)
            if info is None and (_NUM_RE.match(txt) or _m_places):
                val = _to_float(_m_places.group(1) if _m_places else txt)
                if val > 0:
                    info = {
                        "value_raw": val,
                        "value_mm": round(val * unit_factor, 4),
                        "unit": unit_used,
                        "raw_text": txt,
                    }
                    if _m_places:
                        info["quantity"] = int(_m_places.group(2))
        if info is not None:
            label_info[ci] = info

    # 0c. Open/stroked arrowhead recovery when detected terminators
    #     undercount numeric labels (gray annotation layers, V outlines).
    page_segs: List[Tuple[float, float, float, float]] = []
    _numeric_labels = len(label_info)
    if len(arrows) < max(2, _numeric_labels):
        _rec_segs = _norm_thin_segs(sheet.get("thin_segs"))
        for t in sheet.get("tick_candidates") or []:
            try:
                cx_t, cy_t = float(t["tip"][0]), float(t["tip"][1])
                dx_t, dy_t = float(t["dir"][0]), float(t["dir"][1])
                half = 0.5 * float(t.get("len_pt") or 0.0)
                _rec_segs.append((cx_t - dx_t * half, cy_t - dy_t * half,
                                  cx_t + dx_t * half, cy_t + dy_t * half))
            except (TypeError, ValueError, KeyError, IndexError, AttributeError):
                continue
        if pdf_path is not None:
            page_segs = _page_stroke_segments(pdf_path, page_index)
            _rec_segs = _rec_segs + page_segs
        _recovered = _recover_open_arrowheads(_rec_segs, arrows, excluded)
        if _recovered:
            logger.info("Phase 12 recovered %d open arrowheads", len(_recovered))
            arrows = arrows + _recovered

    # 1. Pair opposing collinear terminators along H/V or diagonal dimension lines!
    #    Supports BOTH outward-pointing (standard) AND inward-pointing (ISO short-feature)
    #    arrows. Tolerates {tip, dir, len_pt?, kind?}: tick/dot terminators pair only when
    #    they carry a usable axis direction; directionless/malformed entries are skipped.
    used_arrows: set[int] = set()
    dim_arrow_idxs: Dict[int, Tuple[int, int]] = {}
    linear_dims: List[Dict[str, Any]] = []
    # Collect (dist_score, span_pt, i, j, axis, ci, span_pt, sym) globally so the closest
    # text-to-dim-line match wins!
    matched_triples: List[Tuple[float, float, int, int, str, int, float, Optional[str], Optional[float]]] = []

    norm_arrows: List[Tuple[int, List[float], Tuple[float, float], bool]] = []
    for idx, a in enumerate(arrows):
        try:
            tip = [float(a["tip"][0]), float(a["tip"][1])]
            d = a.get("dir") or (0.0, 0.0)
            dn = math.hypot(float(d[0]), float(d[1]))
            if dn < 1e-6:
                continue
            norm_arrows.append((idx, tip, (float(d[0]) / dn, float(d[1]) / dn),
                                bool(a.get("recovered"))))
        except (TypeError, ValueError, KeyError, IndexError, AttributeError):
            continue

    # Dimension-line extension index (H/V segments): a label printed
    # outside the extension lines is still bound when the dimension line
    # itself extends from a tip toward the label (leader-style placement,
    # common for stacked dual-unit labels).
    _ext_h: Dict[int, List[Tuple[float, float]]] = {}
    _ext_v: Dict[int, List[Tuple[float, float]]] = {}
    for _s in _norm_thin_segs(sheet.get("thin_segs")) + page_segs:
        if math.hypot(_s[2] - _s[0], _s[3] - _s[1]) < 8.0:
            continue
        if abs(_s[1] - _s[3]) <= 0.6:
            _ext_h.setdefault(round(_s[1] / 2.0), []).append(
                (min(_s[0], _s[2]), max(_s[0], _s[2])))
        elif abs(_s[0] - _s[2]) <= 0.6:
            _ext_v.setdefault(round(_s[0] / 2.0), []).append(
                (min(_s[1], _s[3]), max(_s[1], _s[3])))

    _evidence_segs = _norm_thin_segs(sheet.get("thin_segs")) + page_segs
    _seg_grid: Dict[Tuple[int, int], List[int]] = {}
    for _si, _s in enumerate(_evidence_segs):
        _sl = math.hypot(_s[2] - _s[0], _s[3] - _s[1])
        _steps = max(1, int(_sl // 20.0) + 1)
        for _k in range(_steps + 1):
            _px = _s[0] + (_s[2] - _s[0]) * _k / _steps
            _py = _s[1] + (_s[3] - _s[1]) * _k / _steps
            _seg_grid.setdefault(
                (int(_px // 25.0), int(_py // 25.0)), []).append(_si)

    # Dimension-line segment support (Phase 15 round 2): a real arrow
    # pair is joined by its dimension line — thin collinear segments
    # covering the span except the label break and arrowhead zones.
    # A cross-pair (chain start to overall-dim far arrow, slot-width
    # arrow to the next view's flange arrow) has no line joining its
    # tips, yet can win greedy assignment when its midpoint happens
    # to sit near the label. Score-penalize uncovered span outside
    # the label's own projection; never a hard gate (sheets whose
    # annotation layer is missing from thin_segs keep legacy scores
    # when segment evidence is absent altogether).
    _seg_arr = None
    if len(_evidence_segs) >= 30:
        _sa = np.array(_evidence_segs, dtype=float)
        _sdx = _sa[:, 2] - _sa[:, 0]
        _sdy = _sa[:, 3] - _sa[:, 1]
        _slen = np.hypot(_sdx, _sdy)
        _keep = _slen >= 2.0
        if int(_keep.sum()) >= 30:
            _seg_arr = (_sa[_keep], _sdx[_keep] / _slen[_keep],
                        _sdy[_keep] / _slen[_keep])
    _support_cache: Dict[Tuple[int, int], Optional[list]] = {}

    def _support_penalty(i, j, ti, tj, span, ux, uy, c) -> float:
        if _seg_arr is None or span < 10.0:
            return 0.0
        key = (i, j)
        if key not in _support_cache:
            sa, sux, suy = _seg_arr
            cos = np.abs(sux * ux + suy * uy)
            rel1x = sa[:, 0] - ti[0]
            rel1y = sa[:, 1] - ti[1]
            rel2x = sa[:, 2] - ti[0]
            rel2y = sa[:, 3] - ti[1]
            perp1 = np.abs(rel1x * -uy + rel1y * ux)
            perp2 = np.abs(rel2x * -uy + rel2y * ux)
            m = (cos >= 0.98) & (perp1 <= 1.6) & (perp2 <= 1.6)
            if not m.any():
                _support_cache[key] = [(0.0, span)]
            else:
                a = rel1x[m] * ux + rel1y[m] * uy
                b = rel2x[m] * ux + rel2y[m] * uy
                iv = sorted((float(min(x, y)), float(max(x, y)))
                            for x, y in zip(a, b))
                gaps = []
                cur = 0.0
                for lo, hi in iv:
                    lo_c, hi_c = max(lo, 0.0), min(hi, span)
                    if hi_c <= cur:
                        continue
                    if lo_c > cur:
                        gaps.append((cur, lo_c))
                    cur = max(cur, hi_c)
                if cur < span:
                    gaps.append((cur, span))
                _support_cache[key] = gaps
        gaps = _support_cache[key]
        if not gaps:
            return 0.0
        # Label break + arrowhead zones are legitimate gaps.
        bb = c["bbox"]
        proj = [(px - ti[0]) * ux + (py - ti[1]) * uy
                for px, py in ((bb[0], bb[1]), (bb[2], bb[1]),
                               (bb[0], bb[3]), (bb[2], bb[3]))]
        lab_lo, lab_hi = min(proj) - 3.0, max(proj) + 3.0
        tip_zone = 6.0 if span > 20.0 else 2.0
        uncovered = 0.0
        for lo, hi in gaps:
            lo = max(lo, tip_zone)
            hi = min(hi, span - tip_zone)
            if hi <= lo:
                continue
            overlap = max(0.0, min(hi, lab_hi) - max(lo, lab_lo))
            uncovered += (hi - lo) - overlap
        if uncovered <= 1.0:
            return 0.0
        return min(36.0, 1.1 * uncovered
                   + 22.0 * uncovered / span)

    # Phase 42 witness-line endpoint scoring: a real dimension's
    # terminators sit on extension (witness) lines running from the
    # dimensioned feature to the dimension line. The support penalty
    # above checks the dimension line itself; this checks its two
    # endpoints. A cross-pair (chain start to overall-dim far arrow,
    # neighbouring view's arrow) typically has a witness line at at
    # most one tip. Score-only, never a hard gate, and only when
    # segment evidence exists at all (same >=30-seg condition as the
    # support penalty) so sheets without an annotation layer keep
    # legacy scores. Criteria mirror _trace_extensions: thin segment
    # perpendicular to the dim axis, collinear with the tip within
    # 3 pt, tip projection within the segment span +-8 pt.
    _wit_v: Dict[int, List[Tuple[float, float, float]]] = {}
    _wit_h: Dict[int, List[Tuple[float, float, float]]] = {}
    if len(_evidence_segs) >= 30:
        for _s in _evidence_segs:
            if math.hypot(_s[2] - _s[0], _s[3] - _s[1]) < 4.0:
                continue
            if abs(_s[0] - _s[2]) <= 0.6:  # vertical: witness for H dims
                _wit_v.setdefault(round(_s[0] / 2.0), []).append(
                    (_s[0], min(_s[1], _s[3]), max(_s[1], _s[3])))
            elif abs(_s[1] - _s[3]) <= 0.6:  # horizontal: witness for V
                _wit_h.setdefault(round(_s[1] / 2.0), []).append(
                    (_s[1], min(_s[0], _s[2]), max(_s[0], _s[2])))
    _wit_cache: Dict[Tuple[int, str], bool] = {}

    def _witness_at(idx: int, tip, axis: str) -> bool:
        if axis not in ("H", "V") or not (_wit_v or _wit_h):
            return False
        key = (idx, axis)
        if key in _wit_cache:
            return _wit_cache[key]
        found = False
        if axis == "H":
            index, coord, cross = _wit_v, tip[0], tip[1]
        else:
            index, coord, cross = _wit_h, tip[1], tip[0]
        for k in (round(coord / 2.0) - 2, round(coord / 2.0) - 1,
                  round(coord / 2.0), round(coord / 2.0) + 1,
                  round(coord / 2.0) + 2):
            for seg_coord, lo, hi in index.get(k, []):
                if abs(seg_coord - coord) <= 3.0 \
                        and lo - 8.0 <= cross <= hi + 8.0:
                    found = True
                    break
            if found:
                break
        _wit_cache[key] = found
        return found

    def _witness_penalty(i, j, ti, tj, axis: str) -> float:
        if axis not in ("H", "V") or not (_wit_v or _wit_h):
            return 0.0
        n = int(_witness_at(i, ti, axis)) + int(_witness_at(j, tj, axis))
        # Both endpoints witnessed: strong assignment evidence.
        # Neither: likely a cross-pair. One: neutral (witness lines
        # are often omitted on one side / hidden under the view).
        return -6.0 if n == 2 else (8.0 if n == 0 else 0.0)

    def _extension_toward_label(axis: str, ti, tj, c) -> bool:
        if axis == "H":
            line_c, tips_c, label_c = ti[1], (ti[0], tj[0]), c["cx"]
            index = _ext_h
        elif axis == "V":
            line_c, tips_c, label_c = ti[0], (ti[1], tj[1]), c["cy"]
            index = _ext_v
        else:
            return False
        lo_t, hi_t = min(tips_c), max(tips_c)
        if lo_t - 85.0 > label_c or label_c > hi_t + 85.0:
            return False
        for key in (round(line_c / 2.0) - 1, round(line_c / 2.0),
                    round(line_c / 2.0) + 1):
            for a, b in index.get(key, []):
                # Segment on the dim line extending >=8 pt beyond a tip
                # toward the label side.
                if label_c < lo_t and a <= lo_t - 8.0 and b >= lo_t - 3.0:
                    return True
                if label_c > hi_t and b >= hi_t + 8.0 and a <= hi_t + 3.0:
                    return True
        return False

    for ai in range(len(norm_arrows)):
        i, ti, di, rec_i = norm_arrows[ai]
        for aj in range(ai + 1, len(norm_arrows)):
            j, tj, dj, rec_j = norm_arrows[aj]
            if (di[0] * dj[0] + di[1] * dj[1]) > -0.85:
                continue
            dx = tj[0] - ti[0]
            dy = tj[1] - ti[1]
            span = math.hypot(dx, dy)
            if span < 2.0:
                continue
            ux, uy = dx / span, dy / span
            # Both terminator directions must align with the tip-to-tip axis (collinearity).
            align_i = di[0] * ux + di[1] * uy
            align_j = dj[0] * ux + dj[1] * uy
            if abs(align_i) < 0.85 or abs(align_j) < 0.85:
                continue
            is_outward = align_i < 0 and align_j > 0
            is_inward = align_i > 0 and align_j < 0 and span <= 65.0
            if align_i > 0 and align_j < 0 and span > 65.0:
                # Large ISO inward-arrow dimension (arrows outside extension
                # lines pointing in): accept only with extension-line
                # evidence at BOTH tips (thin segment perpendicular to the
                # dimension axis crossing near the tip).
                def _ext_evidence(tip):
                    # Phase 42: spatial-grid candidates (exact check
                    # below unchanged). Segments are sampled every
                    # 20 pt into 25 pt cells; a segment passing
                    # within 3 pt of the tip has a sample within
                    # ~13 pt, inside the tip cell +-1.
                    _cand = set()
                    _gx, _gy = int(tip[0] // 25.0), int(tip[1] // 25.0)
                    for _dx in (-1, 0, 1):
                        for _dy in (-1, 0, 1):
                            _cand.update(_seg_grid.get(
                                (_gx + _dx, _gy + _dy), ()))
                    for _si in _cand:
                        sx1, sy1, sx2, sy2 = _evidence_segs[_si]
                        sdx, sdy = sx2 - sx1, sy2 - sy1
                        sl = math.hypot(sdx, sdy)
                        if sl < 8.0:
                            continue
                        if abs((sdx / sl) * ux + (sdy / sl) * uy) > 0.2:
                            continue  # not perpendicular
                        # distance tip to segment line, projection within seg
                        px, py = tip[0] - sx1, tip[1] - sy1
                        proj = px * sdx / sl + py * sdy / sl
                        dist = abs(px * -sdy / sl + py * sdx / sl)
                        if dist <= 3.0 and -4.0 <= proj <= sl + 4.0:
                            return True
                    return False
                is_inward = _ext_evidence(ti) and _ext_evidence(tj)
            if not (is_outward or is_inward):
                continue
            if abs(dy) <= 4.0 and abs(di[0]) >= 0.85:
                axis = "H"
            elif abs(dx) <= 4.0 and abs(di[1]) >= 0.85:
                axis = "V"
            elif min(abs(align_i), abs(align_j)) >= 0.97:
                # Diagonal pairs need near-exact alignment, else arrowheads from
                # neighbouring parallel H/V dims cross-pair into spurious diagonals.
                axis = "D"
            else:
                continue
            axis_penalty = 14.0 if axis == "D" else 0.0  # H/V readings win ties for text/arrows
            if axis == "D" and views:
                # A real diagonal dim lives in one view; cross-view diagonal
                # pairs are leader/H-V arrowheads from different views whose
                # tips happen to align (spurious long spans).
                vi_i, _ = _nearest_view(ti[0], ti[1], views)
                vi_j, _ = _nearest_view(tj[0], tj[1], views)
                if vi_i is not None and vi_j is not None and vi_i != vi_j:
                    continue
            # Recovered open-V terminators are weaker evidence than detected
            # filled arrowheads: penalize so detected pairs win assignment.
            rec_penalty = 4.0 * (int(rec_i) + int(rec_j))
            mx, my = 0.5 * (ti[0] + tj[0]), 0.5 * (ti[1] + tj[1])
            for ci, c in enumerate(callouts):
                s_clean = c["text"].strip()
                # Phase 9: engineer-selected parametric variant binds symbol
                # labels (D, L, dH7, ØD) to concrete mm values.
                sym = None
                if symbol_values:
                    from app.services.parametric_table import resolve_symbol as _rsym
                    cand = s_clean.lstrip("Øø∅Φφ⌀").strip()
                    sym = _rsym(cand, symbol_values)
                    if sym is None:
                        m_fit = re.match(r"^([A-Za-z][A-Za-z0-9]?)[A-Za-z]\d{1,2}$", cand)
                        if m_fit:
                            sym = _rsym(m_fit.group(1), symbol_values)
                label_val = None
                if ci not in label_info and sym is None:
                    m_sn = _SYM_NUM_RE.match(s_clean)
                    if m_sn and m_sn.group(1).upper() not in _SYM_NUM_EXCLUDE:
                        sym = m_sn.group(1)
                        label_val = _to_float(m_sn.group(2))
                    else:
                        continue
                rx, ry = c["cx"] - mx, c["cy"] - my
                perp = abs(rx * -uy + ry * ux)
                # Perpendicular distance to the label bbox edge (0 when the
                # line passes through the label): labels printed beside a
                # vertical dim line have centres a half text-width + gap
                # away, which the centre-only gate rejected.
                _bb = c["bbox"]
                _signed = [(px - mx) * -uy + (py - my) * ux
                           for px, py in ((_bb[0], _bb[1]), (_bb[2], _bb[1]),
                                          (_bb[0], _bb[3]), (_bb[2], _bb[3]))]
                perp_edge = 0.0 if min(_signed) <= 0.0 <= max(_signed) \
                    else min(abs(v) for v in _signed)
                # Large catalog text (height ~15 pt) sits farther off the line: scale
                # the perpendicular gate with text height (16 pt floor = legacy gate).
                text_h = max(0.0, c["bbox"][3] - c["bbox"][1])
                if perp_edge > max(20.0, text_h * 2.0) \
                        or perp > max(40.0, text_h * 2.6):
                    continue
                along_off = abs(rx * ux + ry * uy)
                _has_ext = False
                centered_lim = max(16.0, span * 0.25)
                if along_off <= max(16.0, span * 0.45):
                    # Text on this dimension line; labels offset past the centered zone
                    # (catalog labels near one end) pay a score penalty so a centered
                    # label on a competing line still wins the global assignment.
                    score = (perp_edge * 1.4 + perp * 0.15 + along_off * 0.25
                             + max(0.0, along_off - centered_lim) * 0.35
                             + (0.0 if is_outward else 3.0) + axis_penalty + rec_penalty
                             + _support_penalty(i, j, ti, tj, span,
                                                ux, uy, c)
                             + _witness_penalty(i, j, ti, tj, axis)
                             + 0.03 * span)
                    matched_triples.append((score, span, i, j, axis, ci, span, sym, label_val))
                elif span <= 50.0 or (_has_ext := _extension_toward_label(axis, ti, tj, c)):
                    # Narrow/short feature, or label outside the extension
                    # lines with the dimension line extending toward it:
                    # allow text just outside one extension line. Distance
                    # is bbox-edge to tip (stacked dual labels are tall).
                    def _bbox_tip_dist(tip):
                        dx_b = max(_bb[0] - tip[0], 0.0, tip[0] - _bb[2])
                        dy_b = max(_bb[1] - tip[1], 0.0, tip[1] - _bb[3])
                        return math.hypot(dx_b, dy_b)
                    d_tip = min(_bbox_tip_dist(ti), _bbox_tip_dist(tj))
                    if d_tip <= (55.0 if _has_ext else 38.0):
                        score = (perp_edge * 1.5 + perp * 0.15 + d_tip * 0.6
                                 + 6.0 + max(0.0, along_off - span * 0.45) * 0.35
                                 + (4.0 if is_outward else 2.0) + axis_penalty + rec_penalty
                                 + _support_penalty(i, j, ti, tj, span,
                                                    ux, uy, c)
                                 + _witness_penalty(i, j, ti, tj, axis)
                                 + 0.03 * span)
                        matched_triples.append((score, span, i, j, axis, ci, span, sym, label_val))

    # Global best-first assignment (never let a nearby inner span steal an outer line's centered label!)
    matched_triples.sort(key=lambda t: (t[0], t[1]))
    tip_by_idx = {idx: tip for idx, tip, _, _ in norm_arrows}
    for _, _, i, j, axis, ci, span_pt, sym, label_val in matched_triples:
        if i in used_arrows or j in used_arrows or ci in consumed_idxs:
            continue
        used_arrows.add(i)
        used_arrows.add(j)
        consumed_idxs.add(ci)
        ti, tj = tip_by_idx[i], tip_by_idx[j]
        mx, my = 0.5 * (ti[0] + tj[0]), 0.5 * (ti[1] + tj[1])
        c = callouts[ci]
        info = label_info.get(ci)
        dim_unit = unit_used
        raw_text = c["text"].strip()
        if label_val is not None:
            # Explicit "symbol number" label: number is in drawing units.
            val_raw = label_val
            val_mm = round(val_raw * unit_factor, 4)
        elif sym is not None and symbol_values and sym in symbol_values:
            val_raw = float(symbol_values[sym])
            val_mm = round(val_raw, 4)  # already mm (variant binding converted)
        elif info is not None:
            # Dual-bound / explicit-suffix / bracketed / bare label: value_mm
            # already converted with the correct per-label unit.
            val_raw = float(info["value_raw"])
            val_mm = float(info["value_mm"])
            dim_unit = info["unit"]
            raw_text = info["raw_text"]
        else:
            val_raw = _to_float(c["text"].strip())
            val_mm = round(val_raw * unit_factor, 4)
        if val_raw > 0.0 and val_mm <= 10000.0 and \
                not _is_catalog_number_text(raw_text):
            v_idx, v_near = _nearest_view(mx, my, views)
            ld_new: Dict[str, Any] = {
                "value_raw": val_raw,
                "value_mm": val_mm,
                "symbol": sym,
                "unit": dim_unit,
                "axis": axis,
                "tip1": ti,
                "tip2": tj,
                "measured_span_pt": round(span_pt, 3),
                "view_type": v_near.get("view_type") if v_near else None,
                "view_index": v_idx,
                "raw_text": raw_text,
                "bbox": c["bbox"],
                # Phase 42: witness-line endpoints (0/1/2) as
                # assignment evidence for scale-consensus tie-breaks.
                "witness_tips": (int(_witness_at(i, ti, axis))
                                 + int(_witness_at(j, tj, axis)))
                if axis in ("H", "V") else 0,
            }
            if info is not None and info.get("dual") is not None:
                _d = info["dual"]
                ld_new["dual"] = True
                ld_new["secondary_value"] = float(_d["secondary_value"])
                ld_new["secondary_unit"] = _d["secondary_unit"]
                ld_new["secondary_text"] = _d["secondary_text"]
                ld_new["dual_primary_source"] = _d.get("primary_source")
            if info is not None and info.get("bracketed_secondary"):
                ld_new["bracketed_secondary"] = True
            if info is not None and info.get("quantity"):
                ld_new["quantity"] = info["quantity"]
            if info is not None and info.get("limit") is not None:
                ld_new["limit_max"] = info["limit"]["max_value"]
                ld_new["limit_min"] = info["limit"]["min_value"]
                ld_new["limit_min_text"] = info["limit"]["min_text"]
            if c.get("tolerance"):
                ld_new["tolerance"] = c["tolerance"]
            if info is not None and info.get("diameter_label"):
                ld_new["diameter_label"] = True
                if info.get("fit_class"):
                    ld_new["fit_class"] = info["fit_class"]
            linear_dims.append(ld_new)
            dim_arrow_idxs[id(ld_new)] = (i, j)

    # 2. Parse leader / hole / radius / chamfer callouts across remaining callout lines!
    leader_callouts: List[Dict[str, Any]] = []
    for ci, c in enumerate(callouts):
        if ci in consumed_idxs:
            continue
        txt = c["text"].strip()
        if _is_catalog_number_text(txt):
            continue
        # Phase 9: symbol diameter leader (Ød, dH7) bound by variant selection.
        if symbol_values:
            from app.services.parametric_table import resolve_symbol as _rsym2
            cand = txt.lstrip("Øø∅Φφ⌀").strip()
            sym = _rsym2(cand, symbol_values)
            _fit_sym = None
            if sym is None:
                m_fit = re.match(r"^([A-Za-z][A-Za-z0-9]?)[A-Za-z]\d{1,2}$", cand)
                if m_fit:
                    _fit_sym = _rsym2(m_fit.group(1), symbol_values)
                    sym = _fit_sym
            # Phase 31: an exact bound symbol (A1, W2, K2) is a plain
            # axial/linear label, never a diameter leader -- the fit
            # pattern [A-Za-z]\d$ matches the symbol itself. Diameter
            # only on an explicit Ø or a fit suffix on a shorter base
            # symbol (dH7 -> d).
            if sym is not None and ("Ø" in txt or "ø" in txt or "⌀" in txt or "φ" in txt or "Φ" in txt or _fit_sym is not None):
                leader_callouts.append({
                    "kind": "diameter",
                    "quantity": 1,
                    "value_raw": float(symbol_values[sym]),
                    "value_mm": round(float(symbol_values[sym]), 4),
                    "symbol": sym,
                    "thru": True,
                    "depth_mm": None,
                    "raw_text": txt,
                    "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                    "bbox": c["bbox"],
                })
                consumed_idxs.add(ci)
                continue
        # Phase 12 round 5: dual diameter leader in one string —
        # "6.0mm[Ø0.24in] THRU HOLE" / "Ø22.9mm (Ø0.90in) CLEAR
        # APERTURE". The bracketed side is the secondary conversion,
        # never a second (inch-as-mm) diameter. Ratio must validate
        # at 25.4 within printed rounding; primary = first/bracket-
        # external side. Also merges a bracketed-secondary neighbour
        # line ("(Ø0.90in) CLEAR APERTURE" beside "Ø22.9mm").
        _dd = _DUAL_DIAM_RE.match(txt)
        _dd_partner_idx = None
        _dd_desc = ""
        if _dd is None:
            _tok1 = uc.parse_dimension_token(txt) if uc is not None else None
            if _tok1 is not None and _tok1.get("symbol") in ("Ø", "⌀", "∅") \
                    and _tok1.get("unit"):
                for _oi, _oc in enumerate(callouts):
                    if _oi == ci or _oi in consumed_idxs:
                        continue
                    _bm = _BRACKET_DIAM_RE.match(
                        str(_oc.get("text") or "").strip())
                    if not _bm:
                        continue
                    _bb, _cb = _oc.get("bbox") or [], c.get("bbox") or []
                    if len(_bb) < 4 or len(_cb) < 4:
                        continue
                    _gap = max(_bb[0] - _cb[2], _cb[0] - _bb[2])
                    _dy = abs(0.5 * (_bb[1] + _bb[3])
                              - 0.5 * (_cb[1] + _cb[3]))
                    if _gap <= 14.0 and _dy <= max(
                            4.5, 0.6 * (_cb[3] - _cb[1])):
                        _dd = _bm  # groups: value, unit, descriptor
                        _dd_partner_idx = _oi
                        _dd_desc = (_bm.group(3) or "").strip()
                        _dd = ("split", _tok1, _bm)
                        break
        if _dd is not None:
            if isinstance(_dd, tuple):
                _qty_d = int(_tok1.get("quantity") or 0) or None
                _v1, _u1 = float(_tok1["value"]), _tok1["unit"]
                _v2 = _to_float(_dd[2].group(1))
                _u2 = _norm_unit(_dd[2].group(2))
                _raw_d = f"{txt} {callouts[_dd_partner_idx]['text']}"
            else:
                _qty_d = int(_dd.group(1)) if _dd.group(1) else None
                _v1, _u1 = _to_float(_dd.group(2)), _norm_unit(_dd.group(3))
                _v2, _u2 = _to_float(_dd.group(4)), _norm_unit(_dd.group(5))
                _dd_desc = (_dd.group(6) or "").strip()
                _raw_d = txt
            _mm1 = _v1 * (25.4 if _u1 == "in" else 1.0)
            _mm2 = _v2 * (25.4 if _u2 == "in" else 1.0)
            # Descriptor gate: a clearance SLOT width is not a hole
            # diameter leader; it stays a bound callout instead.
            # "CLEARANCE" alone (descriptor tail clipped by a title-block
            # exclusion boundary) is still a hole descriptor; only
            # "CLEARANCE SLOT" is gated out above.
            _desc_ok = (not _dd_desc or bool(re.search(
                r"\b(HOLE|HOLES|APERTURE|BORE|THRU|THROUGH|"
                r"CLEARANCE(?!\s+SLOT))\b",
                _dd_desc, re.IGNORECASE)))
            if _desc_ok and _u1 and _u2 and _u1 != _u2 and _v1 > 0.05 and abs(
                    _mm1 - _mm2) <= max(0.16, 0.03 * max(_mm1, _mm2)):
                if not _qty_d:
                    _qty_d = _places_quantity(c, callouts)
                leader_callouts.append({
                    "kind": "diameter",
                    "quantity": _qty_d or 1,
                    "value_raw": _v1,
                    "value_mm": round(_mm1, 4),
                    "diameter_mm": round(_mm1, 4),
                    "unit": _u1,
                    "dual": True,
                    "secondary_value": _v2,
                    "secondary_unit": _u2,
                    "secondary_text": f"{_v2:g}{_u2}",
                    "thru": bool(re.search(r"\b(THRU|THROUGH)\b",
                                           _raw_d, re.IGNORECASE)),
                    "depth_mm": None,
                    "descriptor": _dd_desc or None,
                    "raw_text": _raw_d,
                    "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                    "bbox": c["bbox"],
                })
                consumed_idxs.add(ci)
                if _dd_partner_idx is not None:
                    consumed_idxs.add(_dd_partner_idx)
                continue
        # Inch thread series leader: "SM1 (Ø1.035-40) SERIES INTERNAL
        # THREAD THRU" — major diameter in inches + TPI, not Ø1.035mm.
        _it = _INCH_THREAD_RE.search(txt)
        if _it and _to_float(_it.group(1)) < 4.0:
            _maj = _to_float(_it.group(1))
            leader_callouts.append({
                "kind": "thread",
                "quantity": 1,
                "value_raw": _maj,
                "value_mm": round(_maj * 25.4, 4),
                "diameter_mm": round(_maj * 25.4, 4),
                "unit": "in",
                "thread": f"{_maj:g}-{_it.group(2)}",
                "tpi": int(_it.group(2)),
                "thru": bool(re.search(r"\b(THRU|THROUGH)\b", txt,
                                       re.IGNORECASE)),
                "depth_mm": None,
                "raw_text": txt,
                "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                "bbox": c["bbox"],
            })
            consumed_idxs.add(ci)
            continue
        # Phase 12: dual-bound Ø/R leader pair, or explicit-suffix Ø/R
        # token ("Ø8.0mm", "R0.25in"): one callout, per-label unit.
        _dual_c = c.get("dual")
        _tok_c = uc.parse_dimension_token(txt) if uc is not None else None
        _sym_c = (_dual_c or {}).get("symbol") or (_tok_c or {}).get("symbol")
        # Phase 13: dual-bound leader whose Ø is drawn glyph strokes, not
        # text ("2X Ø.165" / "[4.20] CLEARANCE FOR #8 SCREW" extracts as
        # "2X .165"). The dual pair already validates value+unit; the
        # glyph is the diameter evidence. Without it the callout stayed a
        # generic bound dimension and no diameter leader was emitted.
        _glyph_dia = bool(
            _dual_c is not None and not _sym_c
            and _drawn_diameter_glyph_in_callout(c, words, _evidence_segs))
        if _glyph_dia or (_sym_c and (_dual_c is not None
                                      or (_tok_c and _tok_c.get("unit")))):
            if _dual_c is not None:
                _val_raw = float(_dual_c["primary_value"])
                _val_mm = round(float(_dual_c["value_mm"]), 4)
                _qty = int(_dual_c.get("quantity") or 1)
                _unit_c = _dual_c["primary_unit"]
            else:
                _val_raw = float(_tok_c["value"])
                _unit_c = _tok_c["unit"]
                _val_mm = round(_val_raw * (25.4 if _unit_c == "in" else 1.0), 4)
                _qty = int(_tok_c.get("quantity") or 1)
            if _val_raw > 0.05:
                _lc: Dict[str, Any] = {
                    "kind": "diameter" if (_glyph_dia or _sym_c in ("Ø", "⌀", "∅")) else "fillet_radius",
                    "quantity": _qty,
                    "value_raw": _val_raw,
                    "value_mm": _val_mm,
                    "unit": _unit_c,
                    # A drawn-glyph leader states no THRU/depth; never
                    # assert through-ness the sheet did not print.
                    "thru": bool(re.search(r"\b(THRU|THROUGH)\b", txt,
                                           re.IGNORECASE))
                    if _glyph_dia else True,
                    "depth_mm": None,
                    "raw_text": txt,
                    "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                    "bbox": c["bbox"],
                }
                if _glyph_dia:
                    _lc["diameter_mm"] = _val_mm
                    _lc["glyph_symbol"] = "Ø"
                    _lc["source"] = "drawn_glyph_dual"
                if _dual_c is not None:
                    _lc["dual"] = True
                    _lc["secondary_value"] = float(_dual_c["secondary_value"])
                    _lc["secondary_unit"] = _dual_c["secondary_unit"]
                    _lc["secondary_text"] = _dual_c["secondary_text"]
                leader_callouts.append(_lc)
                consumed_idxs.add(ci)
                continue
        # Phase 11: bare angle callout (bevel/taper angle, e.g. "37.5°").
        m_ang = re.match(r"^\s*(\d+(?:[.,]\d+)?)\s*(?:°|deg(?:rees?)?\.?)\s*$", txt, re.IGNORECASE)
        if m_ang:
            leader_callouts.append({
                "kind": "angle",
                "quantity": 1,
                "value_raw": _to_float(m_ang.group(1)),
                "value_mm": _to_float(m_ang.group(1)),
                "angle_deg": _to_float(m_ang.group(1)),
                "unit": "deg",
                "raw_text": txt,
                "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                "bbox": c["bbox"],
            })
            consumed_idxs.add(ci)
            continue
        m_ch = _CHAMFER_RE.search(txt)
        if m_ch and ("°" in txt or "CHAM" in txt.upper()):
            qty = int(m_ch.group(1)) if m_ch.group(1) else 1
            size_raw = _to_float(m_ch.group(2))
            ang_deg = _to_float(m_ch.group(3))
            leader_callouts.append({
                "kind": "chamfer",
                "quantity": qty,
                "value_raw": size_raw,
                "value_mm": round(size_raw * unit_factor, 4),
                "angle_deg": ang_deg,
                "raw_text": txt,
                "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                "bbox": c["bbox"],
            })
            consumed_idxs.add(ci)
            continue

        # Descriptor / value-first diameter leader: bare value under
        # an 'OUTSIDE DIAMETER'/'ID' heading, '8.5 Dia' (single arrow
        # to the centreline, no opposing pair), '4.480 OD'. Emitted as
        # a diameter leader so circle-diameter geometry can
        # corroborate a single linear dim (never calibrates alone).
        _dia_val = None
        _dia_fit = None
        if c.get("diameter_descriptor") and _NUM_RE.match(txt):
            _dia_val = _to_float(txt)
        else:
            _m_dia_l = _DIA_SUFFIX_RE.match(txt)
            _m_odid = _OD_ID_RE.match(txt)
            if _m_dia_l:
                _dia_val = _to_float(_m_dia_l.group(1))
                _dia_fit = _m_dia_l.group(2)
            elif _m_odid:
                _dia_val = _to_float(_m_odid.group(1)
                                     or _m_odid.group(4))
        if _dia_val is not None and _dia_val > 0.05:
            leader_callouts.append({
                "kind": "diameter",
                "quantity": 1,
                "value_raw": _dia_val,
                "value_mm": round(_dia_val * unit_factor, 4),
                "diameter_mm": round(_dia_val * unit_factor, 4),
                "unit": unit_used,
                "thru": False,
                "depth_mm": None,
                "descriptor": c.get("diameter_descriptor"),
                "fit_class": _dia_fit,
                "raw_text": txt,
                "view_type": _nearest_view_type(c["cx"], c["cy"],
                                                views),
                "bbox": c["bbox"],
            })
            consumed_idxs.add(ci)
            continue

        # Bare hole callout without Ø symbol: ".200 THRU(6)" /
        # ".201 THRU (6)" / qty-prefixed "6X 4.0 THRU" (diameter +
        # quantity structured for builder reconciliation).
        m_thru = re.match(
            r"^\s*(?:(\d+)\s*[x×X]\s*)?(\d+(?:[.,]\d+)?|\.\d+)"
            r"\s*(mm|in\.?|inch(?:es)?|\")?\s*THRU(?:\s+ALL)?"
            r"\s*(?:\(\s*(\d+)\s*\))?\s*$", txt, re.IGNORECASE)
        if m_thru:
            _d_raw = _to_float(m_thru.group(2))
            _d_unit = _norm_unit(m_thru.group(3))
            # Leading-dot 3dp value on a dual sheet is the inch side
            # (".201 THRU" = 5.105 mm), partner consumed elsewhere.
            if _d_unit is None and re.match(r"^\.\d{3}$",
                                            m_thru.group(2)) and (
                    _uctx_sheet.get("dual")
                    or _uctx_sheet.get("secondary_unit")):
                _d_unit = "in"
            _d_factor = (25.4 if _d_unit == "in" else 1.0) \
                if _d_unit else unit_factor
            if _d_raw > 0.05:
                leader_callouts.append({
                    "kind": "diameter",
                    "quantity": int(m_thru.group(1) or m_thru.group(4) or 1),
                    "value_raw": _d_raw,
                    "value_mm": round(_d_raw * _d_factor, 4),
                    "diameter_mm": round(_d_raw * _d_factor, 4),
                    "unit": _d_unit or unit_used,
                    "thru": True,
                    "depth_mm": None,
                    "raw_text": txt,
                    "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                    "bbox": c["bbox"],
                })
                consumed_idxs.add(ci)
                continue

        m_hs = list(_HOLE_CALLOUT_RE.finditer(txt))
        if m_hs:
            for m_h in m_hs:
                qty = int(m_h.group(1)) if m_h.group(1) else 1
                if qty == 1:
                    # "8 holes" on the line above "Ø22.2": quantity is in a
                    # neighbouring callout line, not the diameter line itself.
                    for oc in callouts:
                        if oc is c:
                            continue
                        m_q = re.match(r"^\s*(\d{1,3})\s+holes?\s*$",
                                       str(oc.get("text") or ""), re.IGNORECASE)
                        if m_q and abs(oc["cx"] - c["cx"]) <= 60 and \
                                abs(oc["cy"] - c["cy"]) <= 34:
                            qty = int(m_q.group(1))
                            break
                diam_raw = _to_float(m_h.group(2))
                # Explicit unit suffix converts by its own unit
                # ("(Ø0.90in)" is 22.86 mm, never 0.90 mm); a
                # leading-dot 3dp value on a dual sheet is inches.
                _h_unit = _norm_unit(m_h.group(3))
                if _h_unit is None and re.match(r"^\.\d{3}$",
                                                m_h.group(2)) and (
                        _uctx_sheet.get("dual")
                        or _uctx_sheet.get("secondary_unit")):
                    _h_unit = "in"
                _h_factor = (25.4 if _h_unit == "in" else 1.0) \
                    if _h_unit else unit_factor
                thru = bool(m_h.group(4))
                dp_raw = _to_float(m_h.group(5)) if m_h.group(5) else None
                _dp_unit = _norm_unit(m_h.group(6))
                _dp_factor = (25.4 if _dp_unit == "in" else 1.0) \
                    if _dp_unit else _h_factor
                if diam_raw > 0.05:
                    leader_callouts.append({
                        "kind": "diameter",
                        "quantity": qty,
                        "value_raw": diam_raw,
                        "value_mm": round(diam_raw * _h_factor, 4),
                        "diameter_mm": round(diam_raw * _h_factor, 4),
                        "unit": _h_unit or unit_used,
                        "thru": thru,
                        "depth_mm": round(dp_raw * _dp_factor, 4) if dp_raw is not None else None,
                        "raw_text": m_h.group(0).strip(),
                        "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                        "bbox": c["bbox"],
                    })
            consumed_idxs.add(ci)
            continue

        m_thk = _THICKNESS_NOTE_RE.match(txt)
        if m_thk:
            t_raw = _to_float(m_thk.group(1))
            kw = m_thk.group(2).upper()
            kind = "wall_thickness" if kw == "WALL" else ("floor_thickness" if kw == "FLOOR" else "thickness")
            if t_raw > 0.05:
                leader_callouts.append({
                    "kind": kind,
                    "quantity": 1,
                    "value_raw": t_raw,
                    "value_mm": round(t_raw * unit_factor, 4),
                    "raw_text": txt,
                    "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                    "bbox": c["bbox"],
                })
                consumed_idxs.add(ci)
                continue

        m_kw = _KEYWAY_NOTE_RE.search(txt)
        if m_kw:
            kw_raw = _to_float(m_kw.group(1))
            leader_callouts.append({
                "kind": "keyway",
                "quantity": 1,
                "value_raw": kw_raw,
                "value_mm": round(kw_raw * unit_factor, 4),
                "raw_text": txt,
                "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                "bbox": c["bbox"],
            })
            consumed_idxs.add(ci)
            continue

        m_r = _RADIUS_RE.search(txt)
        if m_r:
            rad_raw = _to_float(m_r.group(1))
            _r_unit = _norm_unit(m_r.group(2))
            _r_factor = (25.4 if _r_unit == "in" else 1.0) \
                if _r_unit else unit_factor
            typ = bool(m_r.group(3))
            qty = int(m_r.group(4)) if m_r.group(4) else 1
            # Qty prefix "8X R5.0": quantity precedes the radius.
            _mq = re.match(r"^\s*(\d+)\s*[x×X]\s*R", txt, re.IGNORECASE)
            if _mq:
                qty = int(_mq.group(1))
            if rad_raw > 0.05:
                leader_callouts.append({
                    "kind": "fillet_radius",
                    "quantity": qty,
                    "value_raw": rad_raw,
                    "value_mm": round(rad_raw * _r_factor, 4),
                    "radius_mm": round(rad_raw * _r_factor, 4),
                    "unit": _r_unit or unit_used,
                    "typ": typ,
                    "raw_text": txt,
                    "view_type": _nearest_view_type(c["cx"], c["cy"], views),
                    "bbox": c["bbox"],
                })
                consumed_idxs.add(ci)
                continue

    # 2b. Phase 11 glyph-label OCR: catalog sheets whose dimension labels
    # are glyphs/images (no extractable text) leave arrowhead spans
    # unmatched. OCR label regions bound to those spans, confidence-gated;
    # bound numeric/symbol labels become linear dims, unbound spans become
    # blocking clarifications. Gated to sheets with few text dims (or a
    # bound variant) so normal sheets never pay OCR cost or risk.
    glyph_labels: List[Dict[str, Any]] = []
    if pdf_path is not None and arrows and (len(linear_dims) <= 2 or symbol_values):
        try:
            from app.services.glyph_label_ocr import ocr_glyph_labels, pair_arrowhead_spans
            _spans = pair_arrowhead_spans(arrows)
            _matched_tips = []
            for _ld in linear_dims:
                _matched_tips.extend([_ld.get("tip1"), _ld.get("tip2")])
            def _span_unmatched(sp: Dict[str, Any]) -> bool:
                for _k in ("tip1", "tip2", "p1", "p2"):
                    _p = sp.get(_k)
                    if _p and any(_t and abs(_p[0] - _t[0]) < 2.0 and abs(_p[1] - _t[1]) < 2.0
                                  for _t in _matched_tips):
                        return False
                return True
            _unmatched = [sp for sp in _spans if _span_unmatched(sp)][:24]
            # >=1: a single unmatched span can be the sheet's only
            # glyph dimension (dual-unit label); OCR binding stays
            # confidence-gated and an unbound span blocks with a
            # clarification rather than silently dropping the dim.
            if len(_unmatched) >= 1:
                import fitz as _fitz
                _doc = _fitz.open(str(pdf_path))
                _page = _doc[max(0, min(int(page_index), len(_doc) - 1))]
                _res = ocr_glyph_labels(_page, _unmatched)
                _doc.close()
                glyph_labels = _res.get("labels") or []
                _dual_bound_spans: set = set()
                # Phase 38: symbol-span arbitration.  An unbound
                # glyph label whose OCR candidates include bound
                # variant symbols binds when exactly one symbol's
                # row value fits the measured span at a scale
                # corroborated by >=2 bound dims / >=3 glyph spans
                # within the locked +/-0.5% gate.  Ambiguous or
                # uncorroborated spans keep their clarification.
                _arb38: Dict[str, Any] = {}
                if symbol_values:
                    try:
                        from app.services.symbol_span_binding import (
                            arbitrate_glyph_spans as _arb_fn38)
                        _known38 = [
                            float(_ld38["value_mm"])
                            / float(_ld38["measured_span_pt"])
                            for _ld38 in linear_dims
                            if float(_ld38.get("measured_span_pt")
                                     or 0) > 3.0
                            and float(_ld38.get("value_mm") or 0) > 0]
                        _arb38 = _arb_fn38(
                            [l for l in glyph_labels
                             if l.get("status") != "bound"],
                            symbol_values, known_scales=_known38)
                    except Exception as _exc38:
                        logger.warning(
                            "Phase 38 glyph arbitration failed: %s",
                            _exc38)
                        _arb38 = {}
                for _lab in glyph_labels:
                    # Phase 12: a stacked dual-unit glyph label OCRs as two
                    # rival candidates ("8.0mm" vs "0.31in") and stays
                    # unbound as ambiguous. If two high-confidence
                    # candidates validate as one dual pair (25.4 ratio
                    # within printed rounding), bind ONE dim; a misread
                    # side fails the ratio and the clarification stands.
                    _gdual = None
                    _bind38 = _arb38.get(str(_lab.get("span_id")))
                    if _lab.get("status") != "bound" and _bind38:
                        _lab = dict(_lab)
                        _lab["status"] = "bound"
                        _lab["symbol"] = _bind38["symbol"]
                        _lab["value"] = None
                        _lab["raw_text"] = _bind38["symbol"]
                        _lab["confidence"] = _bind38["confidence"]
                        _lab["span_arbitration"] = _bind38
                        _dual_bound_spans.add(_lab.get("span_id"))
                    if _lab.get("status") != "bound" and uc is not None:
                        _cands = [cd for cd in (_lab.get("candidates") or [])
                                  if float(cd.get("confidence") or 0) >= 0.85]
                        for _x in range(len(_cands)):
                            _gdual = uc.parse_dual_dimension(
                                str(_cands[_x].get("text") or ""),
                                primary_unit=primary_unit)
                            if _gdual is not None:
                                break
                            for _y in range(_x + 1, len(_cands)):
                                _gdual = uc.validate_dual_pair(
                                    str(_cands[_x].get("text") or ""),
                                    str(_cands[_y].get("text") or ""),
                                    primary_unit=primary_unit)
                                if _gdual is not None:
                                    break
                            if _gdual is not None:
                                break
                        if _gdual is not None and not _gdual.get("symbol") \
                                and not _gdual.get("quantity"):
                            _lab = dict(_lab)
                            _lab["status"] = "bound"
                            _lab["dual"] = _gdual
                            _dual_bound_spans.add(_lab.get("span_id"))
                        else:
                            continue
                    elif _lab.get("status") != "bound":
                        continue
                    _sym = _lab.get("symbol")
                    _val = _lab.get("value")
                    _gdual = _lab.get("dual")
                    _dim_unit = unit_used
                    _raw = _lab.get("raw_text") or ""
                    if _gdual is not None:
                        _val_raw = float(_gdual["primary_value"])
                        _val_mm = round(float(_gdual["value_mm"]), 4)
                        _dim_unit = _gdual["primary_unit"]
                        _raw = _gdual["primary_text"]
                    elif _val is not None and float(_val) > 0:
                        # Explicit glyph unit ("8.0mm" / "0.31in") converts
                        # by its own unit, never the sheet factor.
                        _lab_unit = _lab.get("unit") if _lab.get("unit") in ("mm", "in") else None
                        _factor = (25.4 if _lab_unit == "in" else 1.0) \
                            if _lab_unit else unit_factor
                        _dim_unit = _lab_unit or unit_used
                        _val_raw, _val_mm = float(_val), round(float(_val) * _factor, 4)
                    elif _sym and symbol_values and _resolve_glyph_symbol(_sym, symbol_values):
                        _sym = _resolve_glyph_symbol(_sym, symbol_values)
                        _val_raw = float(symbol_values[_sym])
                        _val_mm = round(_val_raw, 4)  # variant values already mm
                    else:
                        issues.append(
                            f"Glyph dimension label '{_lab.get('raw_text')}' is a symbol "
                            "with no bound variant value; select a variant to bind it.")
                        continue
                    _ti, _tj = _lab.get("tip1"), _lab.get("tip2")
                    if not _ti or not _tj:
                        continue
                    _mx, _my = 0.5 * (_ti[0] + _tj[0]), 0.5 * (_ti[1] + _tj[1])
                    _v_idx, _v_near = _nearest_view(_mx, _my, views)
                    _gld: Dict[str, Any] = {
                        "value_raw": _val_raw, "value_mm": _val_mm, "symbol": _sym,
                        "unit": _dim_unit, "axis": _lab.get("axis") or "H",
                        "tip1": tuple(_ti), "tip2": tuple(_tj),
                        "measured_span_pt": round(float(_lab.get("measured_span_pt") or 0), 3),
                        "view_type": _v_near.get("view_type") if _v_near else None,
                        "view_index": _v_idx,
                        "raw_text": _raw,
                        "bbox": _lab.get("label_bbox_pt") or _lab.get("region_bbox_pt"),
                        "source": "glyph_ocr",
                        "ocr_confidence": _lab.get("confidence"),
                    }
                    if _lab.get("span_arbitration"):
                        _gld["span_arbitration"] = _lab[
                            "span_arbitration"]
                    if _gdual is not None:
                        _gld["dual"] = True
                        _gld["secondary_value"] = float(_gdual["secondary_value"])
                        _gld["secondary_unit"] = _gdual["secondary_unit"]
                        _gld["secondary_text"] = _gdual["secondary_text"]
                    linear_dims.append(_gld)
                for _cl in _res.get("clarifications") or []:
                    if _cl.get("span_id") in _dual_bound_spans:
                        continue
                    _q31 = str(_cl.get("question") or _cl.get("reason"))
                    issues.append(_q31 if _q31.startswith("Span is labeled")
                                  else "Glyph dimension label unreadable: " + _q31)
        except Exception as exc:
            logger.warning("Phase 11 glyph OCR failed: %s", exc)

    # 2c. Ordinate dimensions (Phase 12): datum-referenced sets whose
    #     labels carry no arrowheads. Runs as calibration fallback when
    #     arrow dims are scarce AND as reconciliation on calibrated
    #     sheets — otherwise a whole ordinate row/column (datum `0` +
    #     bare values) lands in `unclassified` although its stub/leader
    #     position evidence fits the sheet scale exactly.
    _ord_segs = _norm_thin_segs(sheet.get("thin_segs"))
    if pdf_path is not None and not page_segs:
        page_segs = _page_stroke_segments(pdf_path, page_index)
    _ord_segs = _ord_segs + page_segs
    # Two passes: large sets first (they may be the sheet's only scale
    # evidence), then small datum sets reconciled against the scale
    # those sets / arrow dims established.
    for _pass in range(2):
        _usable_ratios = [ld["value_mm"] / ld["measured_span_pt"]
                          for ld in linear_dims
                          if ld["measured_span_pt"] > 3.0]
        _expected_scale = (float(np.median(_usable_ratios))
                           if len(_usable_ratios) >= 2 else None)
        try:
            _ord_dims = _ordinate_linear_dims(
                callouts, consumed_idxs, _ord_segs, views, unit_used,
                unit_factor, expected_scale=_expected_scale)
        except Exception as exc:
            logger.warning("Phase 12 ordinate pass failed: %s", exc)
            _ord_dims = []
        if not _ord_dims:
            break
        logger.info("Phase 12 ordinate pass emitted %d dims",
                    len(_ord_dims))
        linear_dims.extend(_ord_dims)

    # 2c2. Confirmed-variant symbol spans (Phase 15 round 2): table
    #     dimensions A/B/C whose drawing labels are glyphs (no text)
    #     leave unlabeled arrow spans. Only when the engineer has
    #     confirmed a variant (symbol_values supplied) and >=2 symbol
    #     values match distinct unused arrow spans at one common
    #     scale within the cross-check gate, uniquely, are those
    #     spans emitted as symbol dims. Without a confirmed variant
    #     nothing is matched — the variant choice stays a
    #     clarification, and a single symbol never calibrates.
    if symbol_values and len(linear_dims) <= 2:
        _sym_vals = {str(k): float(v) for k, v in symbol_values.items()
                     if v and float(v) > 0
                     and not any(d.get("symbol") == str(k)
                                 for d in linear_dims)}
        if len(_sym_vals) >= 2:
            _cand_pairs = []
            _free_arrows = [(idx, tip, d) for idx, tip, d, _r
                            in norm_arrows if idx not in used_arrows]
            for _ai in range(len(_free_arrows)):
                _i, _ti, _di = _free_arrows[_ai]
                for _aj in range(_ai + 1, len(_free_arrows)):
                    _j, _tj, _dj = _free_arrows[_aj]
                    if _di[0] * _dj[0] + _di[1] * _dj[1] > -0.85:
                        continue
                    _dx, _dy = _tj[0] - _ti[0], _tj[1] - _ti[1]
                    _span = math.hypot(_dx, _dy)
                    if _span <= 3.0:
                        continue
                    _ux, _uy = _dx / _span, _dy / _span
                    if abs(_di[0] * _ux + _di[1] * _uy) < 0.9 \
                            or abs(_dj[0] * _ux + _dj[1] * _uy) < 0.9:
                        continue
                    _axis = ("H" if abs(_dy) <= 4.0 else
                             "V" if abs(_dx) <= 4.0 else "D")
                    _cand_pairs.append((_i, _j, _ti, _tj, _span, _axis))
            # Cluster symbol->pair assignments by implied scale.
            _best_assign = None
            for _sym0, _val0 in _sym_vals.items():
                for _pair0 in _cand_pairs:
                    _scale0 = _val0 / _pair0[4]
                    _assign = {}
                    _used_p = set()
                    for _sym, _val in sorted(_sym_vals.items()):
                        _opts = [pr for pr in _cand_pairs
                                 if pr[0] not in _used_p
                                 and pr[1] not in _used_p
                                 and abs(_val - pr[4] * _scale0)
                                 <= DIM_CROSSCHECK_TOL_MM
                                 + _printed_rounding_mm(
                                     f"{_val:.3f}", "mm")]
                        if _opts:
                            _opts.sort(key=lambda pr: abs(
                                _val - pr[4] * _scale0))
                            _assign[_sym] = _opts[0]
                            _used_p.update((_opts[0][0], _opts[0][1]))
                    if len(_assign) < 2:
                        continue
                    _resid = max(
                        abs(_sym_vals[sym] - pr[4] * _scale0)
                        for sym, pr in _assign.items())
                    _key = (len(_assign), -_resid)
                    if _best_assign is None or _key > _best_assign[0]:
                        _best_assign = (_key, _assign, _scale0)
                    elif _key == _best_assign[0] and \
                            _assign != _best_assign[1]:
                        _best_assign = (_key, None, _scale0)
            if _best_assign is not None and _best_assign[1]:
                for _sym, (_i, _j, _ti, _tj, _span, _axis) in \
                        _best_assign[1].items():
                    used_arrows.update((_i, _j))
                    _mx = 0.5 * (_ti[0] + _tj[0])
                    _my = 0.5 * (_ti[1] + _tj[1])
                    _v_idx, _v_near = _nearest_view(_mx, _my, views)
                    linear_dims.append({
                        "value_raw": _sym_vals[_sym],
                        "value_mm": round(_sym_vals[_sym], 4),
                        "symbol": _sym,
                        "unit": "mm",
                        "axis": _axis,
                        "tip1": list(_ti), "tip2": list(_tj),
                        "measured_span_pt": round(_span, 3),
                        "view_type": _v_near.get("view_type")
                        if _v_near else None,
                        "view_index": _v_idx,
                        "raw_text": _sym,
                        "bbox": [_mx - 5.0, _my - 4.0,
                                 _mx + 5.0, _my + 4.0],
                        "bound_to": "symbol_value_span",
                        "reconciled": (
                            f"confirmed variant symbol '{_sym}' "
                            f"({_sym_vals[_sym]:g} mm) matched to an "
                            f"unlabeled arrow span measuring "
                            f"{_span * _best_assign[2]:.2f} mm at the "
                            f"common symbol scale "
                            f"{_best_assign[2]:.5f} mm/pt"),
                    })

    # 2d. Dual-unit leader secondary dedupe (Phase 14 round 3): a
    #     stacked Ø37.6 / Ø1.48 leader pair parses as two diameter
    #     callouts sharing one bbox, the inch reading unconverted.
    #     Same kind + overlapping bbox + values related by exactly
    #     25.4 within printed rounding = one callout; keep the mm
    #     side and record the secondary. A lone small diameter with
    #     no overlapping mm partner is untouched.
    _drop_leaders: set = set()
    for _i, _a in enumerate(leader_callouts):
        for _j, _b in enumerate(leader_callouts):
            if _i == _j or _j in _drop_leaders:
                continue
            if _a.get("kind") != _b.get("kind") or _a.get("kind") not in (
                    "diameter", "fillet_radius"):
                continue
            _va, _vb = float(_a.get("value_mm") or 0), float(
                _b.get("value_mm") or 0)
            if not (0 < _vb < 2.0 < _va):
                continue
            if abs(_va - _vb * 25.4) > max(0.15, 0.005 * _va):
                continue
            _ba, _bb = _a.get("bbox"), _b.get("bbox")
            if not _ba or not _bb:
                continue
            # Overlapping or stacked directly adjacent (gap <=3 pt).
            if min(_ba[2], _bb[2]) - max(_ba[0], _bb[0]) <= -3.0 or \
                    min(_ba[3], _bb[3]) - max(_ba[1], _bb[1]) <= -3.0:
                continue
            _a["dual"] = True
            _a["secondary_value"] = _vb
            _a["secondary_unit"] = "in"
            _a["secondary_text"] = _b.get("raw_text")
            _drop_leaders.add(_j)
    if _drop_leaders:
        leader_callouts = [lc for _i, lc in enumerate(leader_callouts)
                           if _i not in _drop_leaders]

    # 3. Per-view scale calibration (Phase 10) & cross-check consistency!
    #    Dims group by view instance (bbox proximity via nearest view); named ortho views
    #    (top/front/side/section) merge by type so fragmented clusters of one projection
    #    still cross-check each other, while detail/unnamed views keep separate scales.
    #    Fallback ONLY when no usable linear dims: match explicit Ø leader callouts to
    #    detected circles with the same ±0.5% gate (purely circular flange sheets!).
    per_view_scale: Dict[str, Dict[str, Any]] = {}
    primary_view_type: Optional[str] = None
    mm_per_pt: Optional[float] = None
    scale_residual_rel: Optional[float] = None
    scale_calibrated = False
    usable_dims = [ld for ld in linear_dims
                   if ld["measured_span_pt"] > 3.0
                   and not ld.get("derived_span")]
    # Phase 15: detail/section scale annotations ('A-A (2:1)') and the
    # sheet scale, from the segmenter when present else parsed here.
    scale_annotations = sheet.get("scale_annotations") \
        or _parse_scale_annotations(words)
    _detail_factors = _detail_scale_factors(scale_annotations)

    def _group_key(ld: Dict[str, Any]) -> Tuple[str, Optional[int]]:
        vt = ld.get("view_type")
        vi = ld.get("view_index")
        # A view carrying its own annotated scale factor never merges
        # by type with main-scale views of the same type.
        if vi is not None and 0 <= vi < len(views):
            _vf = views[vi].get("scale_factor")
            if _vf and abs(float(_vf) - 1.0) > 1e-9:
                return (vt or "unknown", vi)
        if vt in ("top", "front", "side", "section"):
            return (vt, None)
        return (vt or "unknown", vi)

    if usable_dims:
        groups: Dict[Tuple[str, Optional[int]], Dict[str, Any]] = {}
        for ld in usable_dims:
            key = _group_key(ld)
            g = groups.setdefault(key, {"view_type": ld.get("view_type"),
                                        "view_index": ld.get("view_index"), "dims": []})
            g["dims"].append(ld)
            vi = ld.get("view_index")
            g["area"] = max(g.get("area", 0.0),
                            _view_area(views[vi]) if vi is not None and vi < len(views) else 0.0)

        # Phase 44: isolate separate depictions sharing a view
        # type before any median/consensus/outlier judgement.
        groups = _isolate_depiction_groups(groups, views)

        def _group_median(g: Dict[str, Any]) -> float:
            return float(np.median([d["value_mm"] / d["measured_span_pt"] for d in g["dims"]]))

        # Phase 15 consensus scale: the largest set of independent dims
        # agreeing within the gates, across views. It is the reference
        # for outlier reconciliation when a view's own median is
        # poisoned (outliers in the majority) or the view has too few
        # dims to judge itself; a view with its own consistent scale
        # (enlarged detail) keeps that scale as its reference.
        _consensus = _consensus_scale(usable_dims)

        def _own_consistent(g: Dict[str, Any]) -> bool:
            dims = g["dims"]
            if len(dims) < 2:
                return False
            med = _group_median(g)
            inl = [d for d in dims
                   if abs(d["value_mm"] - d["measured_span_pt"] * med)
                   <= _crosscheck_tol_mm(d)]
            return len(inl) * 2 > len(dims)

        def _ref_scale(g: Dict[str, Any]) -> Optional[float]:
            if _own_consistent(g):
                return _group_median(g)
            if _consensus is not None:
                return _consensus["scale"]
            if len(g["dims"]) >= 3:
                return _group_median(g)
            return None

        # Outlier reconciliation (Phase 12 round 4) against each view's
        # robust median, before outlier flagging so a reconciled dim
        # neither blocks nor poisons calibration:
        #  1. leading-dot inch value on a dual/inch sheet whose mm
        #     partner was lost (excluded box / consumed elsewhere):
        #     '.079' paired to a 2.00 mm span converts x25.4 when the
        #     span evidence agrees within ±0.1 mm (and symmetrically a
        #     bare mm value on an inch-primary dual sheet);
        #  2. label paired to the wrong span: re-pair to an unused
        #     opposing arrow pair whose span matches the label value,
        #     then offer the freed span to an unconsumed label that
        #     matches its measured length. Unreconciled outliers stay
        #     flagged with a label-span mismatch clarification naming
        #     both values (below), excluded from calibration.
        _dual_sheet = bool(_uctx_sheet.get("dual")
                           or _uctx_sheet.get("secondary_unit")
                           or sum(1 for d in linear_dims
                                  if d.get("dual")) >= 2)
        if len(linear_dims) >= 2:
            for g in groups.values():
                view_med = _ref_scale(g)
                if view_med is None:
                    continue
                _outliers = sorted(
                    (ld for ld in g["dims"]
                     if abs(ld["value_mm"]
                            - ld["measured_span_pt"] * view_med)
                     > _crosscheck_tol_mm(ld)),
                    key=lambda ld: -abs(
                        ld["value_mm"]
                        - ld["measured_span_pt"] * view_med))
                _handled: set = set()
                for ld in _outliers:
                    if id(ld) in _handled:
                        continue
                    if abs(ld["value_mm"]
                           - ld["measured_span_pt"] * view_med) \
                            <= _crosscheck_tol_mm(ld):
                        continue  # reconciled by an earlier swap
                    meas_mm = ld["measured_span_pt"] * view_med
                    raw = str(ld.get("raw_text") or "").strip()
                    # 1. Wrong-unit-side conversion, span-verified.
                    if _dual_sheet and not ld.get("dual") \
                            and _NUM_RE.match(raw):
                        _raw_val = _to_float(raw)
                        _alt_mm = None
                        _alt_unit = None
                        if ld.get("unit") == "mm" \
                                and re.match(r"^\.\d+$", raw):
                            _alt_mm, _alt_unit = _raw_val * 25.4, "in"
                        elif ld.get("unit") == "in" \
                                and not re.match(r"^\.\d+$", raw):
                            _alt_mm, _alt_unit = _raw_val, "mm"
                        if _alt_mm is not None and abs(
                                _alt_mm - meas_mm) <= max(
                                    DIM_CROSSCHECK_TOL_MM,
                                    0.005 * _alt_mm):
                            ld["value_mm"] = round(_alt_mm, 4)
                            ld["value_raw"] = round(_alt_mm, 4)
                            ld["unit"] = _alt_unit
                            ld["dual"] = True
                            ld["secondary_value"] = _raw_val
                            ld["secondary_unit"] = _alt_unit
                            ld["secondary_text"] = raw
                            ld["leading_dot_inch"] = _alt_unit == "in"
                            ld["reconciled"] = (
                                f"label '{raw}' is the {_alt_unit} side "
                                f"of a dual dimension (partner not "
                                f"parsed); span measures {meas_mm:.2f} "
                                f"mm, agreeing with {_alt_mm:.3f} mm")
                            continue
                    _bb0 = ld.get("bbox") or [0, 0, 0, 0]
                    _lcx0 = 0.5 * (_bb0[0] + _bb0[2])
                    _lcy0 = 0.5 * (_bb0[1] + _bb0[3])
                    # 1b. Detail/section scale annotation: the dim lives
                    #     in an enlarged/reduced view, so its span reads
                    #     at reference/factor. Only with a printed
                    #     annotation near the label, agreeing within
                    #     the cross-check gate — never inferred from
                    #     the ratio alone.
                    _explained = False
                    for _ann in _detail_factors:
                        _expected = view_med / _ann["factor"]
                        if abs(ld["value_mm"]
                               - ld["measured_span_pt"] * _expected) \
                                > _crosscheck_tol_mm(ld):
                            continue
                        if math.hypot(_lcx0 - _ann["cx"],
                                      _lcy0 - _ann["cy"]) > 350.0:
                            continue
                        ld["detail_scale_factor"] = _ann["factor"]
                        ld["detail_mm_per_pt"] = round(_expected, 6)
                        ld["detail_scale_annotation"] = (
                            f"{_ann['label']} ({_ann['ratio_text']})")
                        ld["reconciled"] = (
                            f"label '{raw}' reads at detail scale "
                            f"{_ann['label']} ({_ann['ratio_text']}, "
                            f"factor {_ann['factor']:g} vs main views): "
                            f"span measures "
                            f"{ld['measured_span_pt'] * _expected:.2f} "
                            f"mm at {_expected:.5f} mm/pt")
                        _handled.add(id(ld))
                        _explained = True
                        break
                    if _explained:
                        continue
                    # 1c. Span swap: two outlier labels paired to each
                    #     other's spans (45 on the 25 span and vice
                    #     versa). Swapping must make BOTH agree within
                    #     the gate, axes must match, and each label
                    #     must sit near the other's span.
                    _swapped = False
                    for od in _outliers:
                        if od is ld or id(od) in _handled:
                            continue
                        if ld.get("axis") in ("H", "V") \
                                and od.get("axis") in ("H", "V") \
                                and ld["axis"] != od["axis"]:
                            continue
                        if abs(ld["value_mm"]
                               - od["measured_span_pt"] * view_med) \
                                > _crosscheck_tol_mm(ld):
                            continue
                        if abs(od["value_mm"]
                               - ld["measured_span_pt"] * view_med) \
                                > _crosscheck_tol_mm(od):
                            continue
                        _omx = 0.5 * (od["tip1"][0] + od["tip2"][0])
                        _omy = 0.5 * (od["tip1"][1] + od["tip2"][1])
                        _obb = od.get("bbox") or [0, 0, 0, 0]
                        _lmx = 0.5 * (ld["tip1"][0] + ld["tip2"][0])
                        _lmy = 0.5 * (ld["tip1"][1] + ld["tip2"][1])
                        if math.hypot(_lcx0 - _omx, _lcy0 - _omy) > 90.0 \
                                or math.hypot(
                                    0.5 * (_obb[0] + _obb[2]) - _lmx,
                                    0.5 * (_obb[1] + _obb[3]) - _lmy) \
                                > 90.0:
                            continue
                        (ld["tip1"], ld["tip2"],
                         ld["measured_span_pt"], ld["axis"],
                         od["tip1"], od["tip2"],
                         od["measured_span_pt"], od["axis"]) = (
                            od["tip1"], od["tip2"],
                            od["measured_span_pt"], od["axis"],
                            ld["tip1"], ld["tip2"],
                            ld["measured_span_pt"], ld["axis"])
                        if id(ld) in dim_arrow_idxs \
                                and id(od) in dim_arrow_idxs:
                            (dim_arrow_idxs[id(ld)],
                             dim_arrow_idxs[id(od)]) = (
                                dim_arrow_idxs[id(od)],
                                dim_arrow_idxs[id(ld)])
                        for _d, _o in ((ld, od), (od, ld)):
                            _d["reconciled"] = (
                                f"label '{_d['raw_text']}' was paired "
                                f"to the span of '{_o['raw_text']}' "
                                f"and vice versa; spans swapped, both "
                                f"now agree within the ±0.1 mm gate "
                                f"at {view_med:.5f} mm/pt")
                            _handled.add(id(_d))
                        _swapped = True
                        break
                    if _swapped:
                        continue
                    # 1d. Chain dimension: stacked labels along one
                    #     span whose values sum to the measured span
                    #     (3.7 + 6 + 3 = 12.7 over one arrow pair).
                    #     Split at cumulative fractions; only the
                    #     original dim counts as scale evidence, the
                    #     split members are derived spans.
                    _ti, _tj = ld["tip1"], ld["tip2"]
                    _sdx, _sdy = _tj[0] - _ti[0], _tj[1] - _ti[1]
                    _span0 = math.hypot(_sdx, _sdy)
                    if _span0 > 3.0:
                        _ux0, _uy0 = _sdx / _span0, _sdy / _span0
                        _cands = []
                        for ci, c in enumerate(callouts):
                            if ci in consumed_idxs \
                                    or ci not in label_info:
                                continue
                            _v = label_info[ci]["value_mm"]
                            if _v <= 0 or _v >= ld["value_mm"] * 4:
                                continue
                            _rx, _ry = c["cx"] - _ti[0], c["cy"] - _ti[1]
                            _along = _rx * _ux0 + _ry * _uy0
                            _perp = abs(_rx * -_uy0 + _ry * _ux0)
                            if -6.0 <= _along <= _span0 + 6.0 \
                                    and _perp <= 28.0:
                                _cands.append((_along, ci))
                        _cands.sort()
                        _cands = _cands[:8]
                        _chain = None
                        from itertools import combinations as _combos
                        for _k in (1, 2, 3):
                            for _sub in _combos(_cands, _k):
                                _vals = [label_info[ci]["value_mm"]
                                         for _a, ci in _sub]
                                _total = ld["value_mm"] + sum(_vals)
                                _tol = _crosscheck_tol_mm(ld) + sum(
                                    _printed_rounding_mm(
                                        label_info[ci]["raw_text"],
                                        label_info[ci]["unit"])
                                    for _a, ci in _sub)
                                if abs(_total - _span0 * view_med) \
                                        > _tol:
                                    continue
                                # Each label must sit inside its own
                                # segment (projection order = value
                                # order along the span).
                                _members = sorted(
                                    [((_lcx0 - _ti[0]) * _ux0
                                      + (_lcy0 - _ti[1]) * _uy0,
                                      None, ld["value_mm"])]
                                    + [(_a, ci, label_info[ci]
                                        ["value_mm"])
                                       for _a, ci in _sub])
                                _cum = 0.0
                                _ok = True
                                for _a, _ci2, _v in _members:
                                    _seg = _span0 * _v / _total
                                    if not (_cum - 0.45 * _seg <= _a
                                            <= _cum + 1.45 * _seg):
                                        _ok = False
                                        break
                                    _cum += _seg
                                if _ok:
                                    _chain = (_members, _total)
                                    break
                            if _chain:
                                break
                        if _chain is not None:
                            _members, _total = _chain
                            _cum = 0.0
                            for _a, _ci2, _v in _members:
                                _seg = _span0 * _v / _total
                                _p1 = [_ti[0] + _ux0 * _cum,
                                       _ti[1] + _uy0 * _cum]
                                _p2 = [_ti[0] + _ux0 * (_cum + _seg),
                                       _ti[1] + _uy0 * (_cum + _seg)]
                                _cum += _seg
                                if _ci2 is None:
                                    ld["tip1"], ld["tip2"] = _p1, _p2
                                    ld["measured_span_pt"] = round(
                                        _seg, 3)
                                    ld["chain_split"] = True
                                    ld["reconciled"] = (
                                        f"chain dimension: labels sum "
                                        f"to {_total:.2f} mm over the "
                                        f"span measuring "
                                        f"{_span0 * view_med:.2f} mm; "
                                        f"split at cumulative "
                                        f"boundaries")
                                else:
                                    _info = label_info[_ci2]
                                    _new_ld = {
                                        "value_raw": float(
                                            _info["value_raw"]),
                                        "value_mm": float(
                                            _info["value_mm"]),
                                        "symbol": None,
                                        "unit": _info["unit"],
                                        "axis": ld.get("axis"),
                                        "tip1": _p1, "tip2": _p2,
                                        "measured_span_pt": round(
                                            _seg, 3),
                                        "view_type": ld.get("view_type"),
                                        "view_index": ld.get(
                                            "view_index"),
                                        "raw_text": _info["raw_text"],
                                        "bbox": callouts[_ci2]["bbox"],
                                        "chain_split": True,
                                        "derived_span": True,
                                        "reconciled": (
                                            "chain-dimension member; "
                                            "span split from the chain "
                                            "total, not independent "
                                            "scale evidence"),
                                    }
                                    if _info.get("dual") is not None:
                                        _d = _info["dual"]
                                        _new_ld["dual"] = True
                                        _new_ld["secondary_value"] = \
                                            float(_d["secondary_value"])
                                        _new_ld["secondary_unit"] = \
                                            _d["secondary_unit"]
                                        _new_ld["secondary_text"] = \
                                            _d["secondary_text"]
                                    consumed_idxs.add(_ci2)
                                    linear_dims.append(_new_ld)
                            _handled.add(id(ld))
                            continue
                    # 1e. Geometry-extent re-pair: the label matches a
                    #     nearby view extent / circle diameter at the
                    #     reference scale within the gate, uniquely —
                    #     its arrow span was a cross-pair (e.g. OD dim
                    #     paired to a diagonal inside the circular
                    #     view). Rebind to the extent endpoints.
                    _extent_hits = []
                    for _vi2, _v in enumerate(views):
                        _vb = _v.get("bbox") or []
                        if len(_vb) < 4:
                            continue
                        if _bbox_gap(_bb0, _vb) > 90.0:
                            continue
                        _w = float(_v.get("w") or (_vb[2] - _vb[0]))
                        _h = float(_v.get("h") or (_vb[3] - _vb[1]))
                        _cxv = float(_v.get("cx")
                                     or 0.5 * (_vb[0] + _vb[2]))
                        _cyv = float(_v.get("cy")
                                     or 0.5 * (_vb[1] + _vb[3]))
                        # View-extent rebind only for square/circular
                        # views (an OD dim cross-paired inside its
                        # circular view); a rectangular view's extent
                        # matching a label is too coincidental.
                        _cands_e = []
                        if abs(_w - _h) <= 0.05 * max(_w, _h):
                            _cands_e = [
                                ("view_extent", _w,
                                 [_vb[0], _cyv], [_vb[2], _cyv], "H"),
                                ("view_extent", _h,
                                 [_cxv, _vb[1]], [_cxv, _vb[3]], "V"),
                            ]
                        for _c in _v.get("circles") or []:
                            _cg = _circle_geom(_c)
                            if _cg and _cg[2] > 3.0:
                                _cands_e.append((
                                    "circle_diameter", 2.0 * _cg[2],
                                    [_cg[0] - _cg[2], _cg[1]],
                                    [_cg[0] + _cg[2], _cg[1]], "H"))
                        for _kind, _meas, _p1, _p2, _ax in _cands_e:
                            if _meas <= 3.0:
                                continue
                            if abs(ld["value_mm"] - _meas * view_med) \
                                    <= _crosscheck_tol_mm(ld):
                                _extent_hits.append(
                                    (_bbox_gap(_bb0, _vb), _kind,
                                     _meas, _p1, _p2, _ax,
                                     _vi2, _v.get("view_type")))
                    # Nearest matching view wins; a tie between two
                    # views at the same distance is ambiguous.
                    _extent_hits.sort(key=lambda h: h[0])
                    _dedup = []
                    _seen_e = set()
                    for _h in _extent_hits:
                        _k = (round(_h[2]), _h[6])
                        if _k not in _seen_e:
                            _seen_e.add(_k)
                            _dedup.append(_h)
                    _extent_hits = _dedup
                    if _extent_hits and (len(_extent_hits) == 1
                                         or _extent_hits[0][0]
                                         < _extent_hits[1][0] - 1.0):
                        (_gap_e, _kind, _meas, _p1, _p2, _ax,
                         _vi2, _vt2) = _extent_hits[0]
                        _old_meas_e = ld["measured_span_pt"] * view_med
                        if id(ld) in dim_arrow_idxs:
                            _op = dim_arrow_idxs.pop(id(ld))
                            used_arrows.discard(_op[0])
                            used_arrows.discard(_op[1])
                        ld["tip1"], ld["tip2"] = list(_p1), list(_p2)
                        ld["measured_span_pt"] = round(_meas, 3)
                        ld["axis"] = _ax
                        ld["view_index"] = _vi2
                        ld["view_type"] = _vt2
                        ld["bound_to"] = _kind
                        ld["reconciled"] = (
                            f"label '{raw}' ({ld['value_mm']:.2f} mm) "
                            f"was paired to a span measuring "
                            f"{_old_meas_e:.2f} mm; re-paired to the "
                            f"{_kind.replace('_', ' ')} measuring "
                            f"{_meas * view_med:.2f} mm at "
                            f"{view_med:.5f} mm/pt")
                        _handled.add(id(ld))
                        continue
                    # 2. Re-pair to an unused span matching the label.
                    if id(ld) not in dim_arrow_idxs:
                        continue
                    _bb = ld.get("bbox") or [0, 0, 0, 0]
                    _lcx, _lcy = (0.5 * (_bb[0] + _bb[2]),
                                  0.5 * (_bb[1] + _bb[3]))
                    _free = [(idx, tip, d) for idx, tip, d, _r
                             in norm_arrows if idx not in used_arrows]
                    _best_pair = None
                    for _ai in range(len(_free)):
                        _i, _ti, _di = _free[_ai]
                        for _aj in range(_ai + 1, len(_free)):
                            _j, _tj, _dj = _free[_aj]
                            if _di[0] * _dj[0] + _di[1] * _dj[1] > -0.85:
                                continue
                            _dx, _dy = _tj[0] - _ti[0], _tj[1] - _ti[1]
                            _span = math.hypot(_dx, _dy)
                            if _span < 2.0:
                                continue
                            _ux, _uy = _dx / _span, _dy / _span
                            if abs(_di[0] * _ux + _di[1] * _uy) < 0.85 \
                                    or abs(_dj[0] * _ux
                                           + _dj[1] * _uy) < 0.85:
                                continue
                            _axis = ("H" if abs(_dy) <= 4.0 else
                                     "V" if abs(_dx) <= 4.0 else "D")
                            if ld.get("axis") in ("H", "V") \
                                    and _axis != ld["axis"]:
                                continue
                            _delta = abs(ld["value_mm"]
                                         - _span * view_med)
                            if _delta > _crosscheck_tol_mm(ld):
                                continue
                            _mx = 0.5 * (_ti[0] + _tj[0])
                            _my = 0.5 * (_ti[1] + _tj[1])
                            _dist = math.hypot(_lcx - _mx, _lcy - _my)
                            if _dist > 90.0:
                                continue
                            _score = _dist + 10.0 * _delta
                            if _best_pair is None \
                                    or _score < _best_pair[0]:
                                _best_pair = (_score, _i, _j, _ti, _tj,
                                              _span)
                    if _best_pair is None:
                        continue
                    _old_pair = dim_arrow_idxs[id(ld)]
                    _old_tips = (ld["tip1"], ld["tip2"])
                    _old_span = ld["measured_span_pt"]
                    _old_meas = _old_span * view_med
                    _, _ni, _nj, _nti, _ntj, _nspan = _best_pair
                    used_arrows.discard(_old_pair[0])
                    used_arrows.discard(_old_pair[1])
                    used_arrows.update((_ni, _nj))
                    dim_arrow_idxs[id(ld)] = (_ni, _nj)
                    ld["tip1"], ld["tip2"] = list(_nti), list(_ntj)
                    ld["measured_span_pt"] = round(_nspan, 3)
                    ld["reconciled"] = (
                        f"label '{raw}' ({ld['value_mm']:.2f} mm) was "
                        f"paired to a span measuring {_old_meas:.2f} "
                        f"mm; re-paired to the unused span measuring "
                        f"{_nspan * view_med:.2f} mm")
                    # Offer the freed span to a matching unconsumed
                    # label (the span's own dimension).
                    _omx = 0.5 * (_old_tips[0][0] + _old_tips[1][0])
                    _omy = 0.5 * (_old_tips[0][1] + _old_tips[1][1])
                    _assign = None
                    for ci, c in enumerate(callouts):
                        if ci in consumed_idxs or ci not in label_info:
                            continue
                        if abs(label_info[ci]["value_mm"] - _old_meas) \
                                > DIM_CROSSCHECK_TOL_MM:
                            continue
                        _d_c = math.hypot(c["cx"] - _omx, c["cy"] - _omy)
                        if _d_c <= 70.0 and (_assign is None
                                             or _d_c < _assign[0]):
                            _assign = (_d_c, ci)
                    if _assign is not None:
                        _ci = _assign[1]
                        _info = label_info[_ci]
                        _new_ld: Dict[str, Any] = {
                            "value_raw": float(_info["value_raw"]),
                            "value_mm": float(_info["value_mm"]),
                            "symbol": None,
                            "unit": _info["unit"],
                            "axis": ld.get("axis"),
                            "tip1": list(_old_tips[0]),
                            "tip2": list(_old_tips[1]),
                            "measured_span_pt": _old_span,
                            "view_type": ld.get("view_type"),
                            "view_index": ld.get("view_index"),
                            "raw_text": _info["raw_text"],
                            "bbox": callouts[_ci]["bbox"],
                            "reconciled": (
                                "label assigned to the span freed by "
                                "outlier re-pairing; measured "
                                f"{_old_meas:.2f} mm agrees within "
                                "±0.1 mm"),
                        }
                        if _info.get("dual") is not None:
                            _d = _info["dual"]
                            _new_ld["dual"] = True
                            _new_ld["secondary_value"] = float(
                                _d["secondary_value"])
                            _new_ld["secondary_unit"] = _d["secondary_unit"]
                            _new_ld["secondary_text"] = _d["secondary_text"]
                        consumed_idxs.add(_ci)
                        used_arrows.update(_old_pair)
                        dim_arrow_idxs[id(_new_ld)] = _old_pair
                        linear_dims.append(_new_ld)
                        g["dims"].append(_new_ld)

        # One-shot deterministic swap ONLY for parallel-line label swaps, now against the
        # dim's own view median: if a dim disagrees while an unconsumed bare numeric
        # callout near that line matches within ±0.1 mm, swap labels (never invents values!).
        # Recompute consensus after reconciliation changed spans/values.
        _consensus = _consensus_scale(
            [d for d in linear_dims if d["measured_span_pt"] > 3.0
             and not d.get("derived_span")])
        if len(linear_dims) >= 3:
            for g in groups.values():
                if len(g["dims"]) < 3 and _consensus is None:
                    continue
                view_med = _ref_scale(g)
                if view_med is None:
                    continue
                for ld in g["dims"]:
                    if ld.get("dual") or ld.get("detail_scale_factor"):
                        continue  # dual-validated label: never swapped away
                    meas_mm = ld["measured_span_pt"] * view_med
                    if abs(ld["value_mm"] - meas_mm) <= _crosscheck_tol_mm(ld):
                        continue
                    ti, tj = ld["tip1"], ld["tip2"]
                    mx, my = 0.5 * (ti[0] + tj[0]), 0.5 * (ti[1] + tj[1])
                    swap_ci, swap_d = None, 1e9
                    for ci, c in enumerate(callouts):
                        if ci in consumed_idxs or ci not in label_info:
                            continue
                        if abs(label_info[ci]["value_mm"] - meas_mm) <= DIM_CROSSCHECK_TOL_MM:
                            d_c = math.hypot(c["cx"] - mx, c["cy"] - my)
                            if d_c <= 55.0 and d_c < swap_d:
                                swap_d, swap_ci = d_c, ci
                    if swap_ci is not None:
                        old_text = ld["raw_text"]
                        c_new = callouts[swap_ci]
                        info_new = label_info[swap_ci]
                        for old_ci, oc in enumerate(callouts):
                            if old_ci in consumed_idxs and oc["bbox"] == ld["bbox"] and oc["text"].strip() == old_text:
                                consumed_idxs.discard(old_ci)
                                break
                        consumed_idxs.add(swap_ci)
                        ld["value_raw"] = float(info_new["value_raw"])
                        ld["value_mm"] = float(info_new["value_mm"])
                        ld["unit"] = info_new["unit"]
                        ld["raw_text"] = info_new["raw_text"]
                        ld["bbox"] = c_new["bbox"]
                        if info_new.get("dual") is not None:
                            _d = info_new["dual"]
                            ld["dual"] = True
                            ld["secondary_value"] = float(_d["secondary_value"])
                            ld["secondary_unit"] = _d["secondary_unit"]
                            ld["secondary_text"] = _d["secondary_text"]

        # Final consensus after label swaps.
        _consensus = _consensus_scale(
            [d for d in linear_dims if d["measured_span_pt"] > 3.0
             and not d.get("derived_span")])

        # Robust per-view median + outlier rejection. Outliers are
        # flagged and excluded from calibration, never dropped. A view
        # calibrates on its own scale when inliers form a strict
        # majority (detail enlargements), or on the cross-view
        # consensus scale when it carries consensus inliers — consensus
        # inliers are independent dims agreeing within the gates, so a
        # view whose mis-paired dims outnumber its correct ones still
        # has a proven scale; the mis-paired dims stay flagged as
        # label-span clarifications. Detail-annotation dims read at
        # their own factor and are neither inliers nor outliers.
        vt_counts: Dict[str, int] = {}
        for vt_key, _ in groups:
            vt_counts[vt_key] = vt_counts.get(vt_key, 0) + 1
        group_results: List[Dict[str, Any]] = []
        for (vt_key, v_idx), g in groups.items():
            dims = g["dims"]
            ratios = [d["value_mm"] / d["measured_span_pt"] for d in dims]
            med_all = float(np.median(ratios))

            def _dev(r: float, d: Dict[str, Any], ref: float) -> float:
                # ±0.5% OR ±(0.1 mm + printed-label rounding),
                # whichever is larger: a dim whose label quantization
                # alone explains the delta is an inlier, not an outlier.
                if abs(d["value_mm"] - ref * d["measured_span_pt"]) \
                        <= _crosscheck_tol_mm(d):
                    return 0.0
                return abs(r - ref) / max(ref, 1e-9)

            _detail_ids = {id(d) for d in dims
                           if d.get("detail_scale_factor")}
            _own_inliers = [d for r, d in zip(ratios, dims)
                            if _dev(r, d, med_all)
                            <= SCALE_CONSISTENCY_MAX_REL
                            and id(d) not in _detail_ids]
            _own_scale = float(np.median(
                [d["value_mm"] / d["measured_span_pt"]
                 for d in _own_inliers])) if _own_inliers else med_all
            _own_calibrated = bool(_own_inliers) and (
                len(dims) < 3
                or len(_own_inliers) * 2 > len(dims))
            _cons_inliers = [d for d in dims
                             if _consensus is not None
                             and id(d) in _consensus["inlier_ids"]
                             and id(d) not in _detail_ids]
            _use_consensus = bool(_consensus is not None
                                  and _cons_inliers) and not (
                _own_calibrated
                and abs(_own_scale - _consensus["scale"])
                / _consensus["scale"] > SCALE_CONSISTENCY_MAX_REL
                and len(_own_inliers) > len(_cons_inliers))
            if _use_consensus:
                scale = _consensus["scale"]
                _inlier_ids = {id(d) for d in _cons_inliers}
                calibrated = True
                _basis = "consensus"
            else:
                scale = _own_scale
                _inlier_ids = {id(d) for d in _own_inliers}
                calibrated = _own_calibrated
                _basis = "view_median"
            # A group with no consensus inlier and no own consistent
            # majority scale (e.g. one bogus dim) does not establish
            # its own scale against the consensus: its dims are judged
            # as outliers against the consensus scale.
            # A detail view drawn at a standard enlargement factor
            # (own scale = consensus / factor within the ±0.5%
            # scale gate) is detail-scaled evidence, not a
            # mis-paired dim: a single-dim detail at exactly 2x
            # must not be judged as a consensus outlier.
            _detail_factor_ok = bool(
                vt_key == "detail" and _consensus is not None
                and _own_inliers and any(
                    abs(_consensus["scale"] / _own_scale - _f) / _f
                    <= SCALE_CONSISTENCY_MAX_REL
                    for _f in (0.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0)))
            _judge_vs_consensus = bool(
                _consensus is not None and not _cons_inliers
                and not _detail_factor_ok
                and not (_own_calibrated and len(_own_inliers) >= 2
                         and len(_own_inliers) * 2 > len(dims)))
            if _judge_vs_consensus:
                calibrated = False
            _outlier_ref = _consensus["scale"] \
                if _judge_vs_consensus else scale
            outlier_flags = [
                id(d) not in _detail_ids
                and (len(dims) >= 3 or _consensus is not None)
                and _dev(r, d, _outlier_ref)
                > SCALE_CONSISTENCY_MAX_REL
                and (id(d) not in _inlier_ids or _judge_vs_consensus)
                for r, d in zip(ratios, dims)
            ]
            # A non-inlier within the cross-check gate of the scale is
            # rounding-consistent, not an outlier.
            inlier_ratios = [r for d, r in zip(dims, ratios)
                             if id(d) in _inlier_ids]
            inlier_resid = (max(_dev(r, d, scale)
                                for r, d in zip(ratios, dims)
                                if id(d) in _inlier_ids)
                            if inlier_ratios else float("inf"))
            if inlier_resid > SCALE_CONSISTENCY_MAX_REL:
                calibrated = False
            full_resid = max(_dev(r, d, med_all)
                             for r, d in zip(ratios, dims))
            report_key = vt_key if vt_counts[vt_key] == 1 else f"{vt_key}#{v_idx}"
            entry = {
                "mm_per_pt": round(scale, 6),
                "residual_rel": round(inlier_resid, 6) if inlier_ratios else round(full_resid, 6),
                "n_dims": len(dims),
                "n_inliers": len(inlier_ratios),
                "n_outliers": int(sum(outlier_flags)),
                "n_detail_scaled": len(_detail_ids),
                "n_consensus_inliers": len(_cons_inliers),
                "scale_basis": _basis,
                "calibrated": calibrated,
                "view_type": g["view_type"],
                "view_index": v_idx,
            }
            per_view_scale[report_key] = entry
            group_results.append({**entry, "_scale": scale, "_area": g.get("area", 0.0),
                                  "_full_resid": full_resid, "_key": report_key,
                                  "_dims": dims})
            for ld, ratio, is_outlier in zip(dims, ratios, outlier_flags):
                _ld_scale = ld.get("detail_mm_per_pt") \
                    or scale / ld["detail_scale_factor"] \
                    if ld.get("detail_scale_factor") else (
                        _outlier_ref if is_outlier
                        and _judge_vs_consensus else scale)
                ld["scale_outlier"] = bool(is_outlier)
                ld["mm_per_pt"] = round(_ld_scale, 6)
                ld["view_scale_key"] = report_key
                meas_mm = ld["measured_span_pt"] * _ld_scale
                delta = abs(ld["value_mm"] - meas_mm)
                ld["measured_mm"] = round(meas_mm, 3)
                ld["callout_delta_mm"] = round(delta, 3)
                ld["label_rounding_mm"] = round(_printed_rounding_mm(
                    ld.get("raw_text"), ld.get("unit"),
                    ld.get("secondary_text"),
                    ld.get("secondary_unit")), 4)
                ld["crosscheck_tol_mm"] = round(_crosscheck_tol_mm(ld), 4)
                if is_outlier:
                    dev = abs(ratio - _outlier_ref) \
                        / max(_outlier_ref, 1e-9) * 100.0
                    issues.append(
                        f"Label-span mismatch (scale outlier) in view "
                        f"'{vt_key}': label "
                        f"'{ld['raw_text']}' = {ld['value_mm']:.2f} mm but "
                        f"its paired span measures {meas_mm:.2f} mm "
                        f"(Δ={delta:.2f} mm, ratio deviates {dev:.2f}% "
                        f"from {'consensus scale' if _basis == 'consensus' or _judge_vs_consensus else 'view median'}) — clarification required: "
                        f"which feature does '{ld['raw_text']}' "
                        f"dimension? Excluded from scale calibration; "
                        f"does not poison the view scale."
                    )
                elif delta > _crosscheck_tol_mm(ld):
                    issues.append(
                        f"Linear dim '{ld['raw_text']}' ({ld['value_mm']:.2f} mm) disagrees with measured span "
                        f"({meas_mm:.2f} mm, Δ={delta:.2f} mm > "
                        f"{_crosscheck_tol_mm(ld):.3f} mm incl. printed "
                        f"label rounding)."
                    )
                elif delta > DIM_CROSSCHECK_TOL_MM:
                    # Within printed-label rounding: nominal is the
                    # label value; record the reconciliation evidence
                    # instead of a blocking mismatch issue.
                    ld["rounding_reconciled"] = (
                        f"label '{ld['raw_text']}' printed rounding "
                        f"±{_printed_rounding_mm(ld.get('raw_text'), ld.get('unit'), ld.get('secondary_text'), ld.get('secondary_unit')):.3f} mm "
                        f"explains Δ={delta:.3f} mm vs measured "
                        f"{meas_mm:.3f} mm (gate "
                        f"{_crosscheck_tol_mm(ld):.3f} mm)")

        # Derived chain members: measured at the calibrated scale, but
        # never counted as independent scale evidence.
        _derived_scale = _consensus["scale"] if _consensus else None
        for ld in linear_dims:
            if ld.get("derived_span") and _derived_scale:
                ld.setdefault("scale_outlier", False)
                ld["mm_per_pt"] = round(_derived_scale, 6)
                ld["measured_mm"] = round(
                    ld["measured_span_pt"] * _derived_scale, 3)
                ld["callout_delta_mm"] = round(abs(
                    ld["value_mm"] - ld["measured_mm"]), 3)

        # Top-level scale: consensus scale when a consensus exists
        # (primary = view carrying most consensus inliers), else the
        # largest dim-bearing view. Calibrated only if the primary
        # calibrated, evidence is >=2 independent dims, and no
        # multi-dim view is internally contradictory without consensus
        # support. Differing scales BETWEEN calibrated views (detail
        # enlargements) do not block.
        _cons_groups = [e for e in group_results
                        if e["scale_basis"] == "consensus"]
        if _consensus is not None and _cons_groups:
            primary = max(_cons_groups,
                          key=lambda e: (e["n_consensus_inliers"],
                                         e["_area"], e["n_dims"]))
        else:
            primary = max(group_results,
                          key=lambda e: (e["_area"], e["n_dims"]))
        mm_per_pt = primary["_scale"]
        primary_view_type = primary["view_type"]
        _contradictory = [e for e in group_results
                          if e["n_dims"] >= 2 and not e["calibrated"]
                          and e["n_consensus_inliers"] == 0]
        contradiction = bool(_contradictory)
        # A competing consistent cluster inside a consensus view (same
        # view instance) is a genuine two-scales-in-one-view conflict.
        _competing_conflict = False
        if _consensus is not None:
            _cons_view_keys = {
                (d.get("view_type"), d.get("view_index"))
                for d in _consensus["inliers"]}
            for _comp in _consensus.get("competing") or []:
                # Comparable strength only: a few mis-paired dims can
                # coincide at a spurious scale through coarse label
                # rounding; that does not rival a consensus many
                # times larger.
                if _comp["n_independent"] < 2 or \
                        _comp["n_independent"] * 2 \
                        <= _consensus["n_independent"]:
                    continue
                _shared = [d for d in _comp["inliers"]
                           if (d.get("view_type"), d.get("view_index"))
                           in _cons_view_keys]
                if len(_shared) >= 2:
                    _competing_conflict = True
                    issues.append(
                        "Two consistent dimension scales inside one "
                        f"view: consensus {mm_per_pt:.5f} mm/pt vs "
                        f"{_comp['scale']:.5f} mm/pt over "
                        f"{_comp['n_independent']} independent dims — "
                        "clarification required: which scale is "
                        "correct? Scale left uncalibrated.")
                    break
        # Phase 10 tightening: a single dimension cannot calibrate a
        # sheet. Evidence = >=2 independent consensus dims, >=2 inlier
        # dims in the primary view, a second calibrated view agreeing
        # with the primary scale, or independent geometry corroboration
        # below. One dim alone never calibrates.
        _evidence = (_consensus is not None
                     and _consensus["n_independent"] >= 2
                     and primary["scale_basis"] == "consensus") \
            or primary["n_inliers"] >= 2 or any(
            e is not primary and e["calibrated"] and e["n_inliers"] >= 1
            and abs(e["_scale"] - primary["_scale"]) / max(primary["_scale"], 1e-9)
            <= SCALE_CONSISTENCY_MAX_REL
            for e in group_results)
        if not _evidence:
            # Corroboration from a diameter leader matching a drawn
            # circle, or an unconsumed numeric label matching a view
            # extent / circle diameter: an independent label/geometry
            # pair agreeing with the primary scale within the gate is
            # second evidence (flange sheets with one linear dim plus
            # Ø leaders / overall extent labels). The extent-label
            # form requires explicit units — with assumed units a
            # consistent inch-as-mm reading would corroborate itself
            # at 1/25.4 size.
            if True:
                for lc in leader_callouts:
                    if lc.get("kind") != "diameter" \
                            or not lc.get("value_mm"):
                        continue
                    # 'OUTSIDE DIAMETER' leader + square (circular)
                    # view extent: the outer circle may tessellate
                    # below circle detection, but its view extent is
                    # the OD geometry. Descriptor-gated (an ID/hole
                    # leader matching the plate extent is not OD
                    # evidence) and exact within the cross-check gate.
                    _desc = str(lc.get("descriptor") or "")
                    if re.search(r"outside|outer|\bo\.?d\.?\b",
                                 _desc, re.IGNORECASE):
                        for v in views:
                            _vb = v.get("bbox") or []
                            if len(_vb) < 4:
                                continue
                            _w = float(v.get("w") or (_vb[2] - _vb[0]))
                            _h = float(v.get("h") or (_vb[3] - _vb[1]))
                            if _w <= 3.0 or abs(_w - _h) > 0.05 * _w:
                                continue
                            if lc.get("bbox") and _bbox_gap(
                                    lc["bbox"], _vb) > 160.0:
                                continue
                            if abs(lc["value_mm"]
                                   - _w * primary["_scale"]) <= \
                                    DIM_CROSSCHECK_TOL_MM \
                                    + _printed_rounding_mm(
                                        lc.get("raw_text"),
                                        lc.get("unit")):
                                _evidence = True
                                break
                        if _evidence:
                            break
                    for v in views:
                        for c in v.get("circles") or []:
                            g = _circle_geom(c)
                            if g and g[2] > 3.0:
                                _r = lc["value_mm"] / (2.0 * g[2])
                                if abs(_r - primary["_scale"]) / max(primary["_scale"], 1e-9) \
                                        <= SCALE_CONSISTENCY_MAX_REL:
                                    _evidence = True
                                    break
                        if _evidence:
                            break
                    if _evidence:
                        break
            if not _evidence and units_explicit:
                for ci, c in enumerate(callouts):
                    if ci in consumed_idxs or ci not in label_info:
                        continue
                    _val = label_info[ci]["value_mm"]
                    if _val <= 0:
                        continue
                    for v in views:
                        _vb = v.get("bbox") or []
                        if len(_vb) < 4 \
                                or _bbox_gap(c["bbox"], _vb) > 90.0:
                            continue
                        _measures = [float(v.get("w")
                                           or (_vb[2] - _vb[0])),
                                     float(v.get("h")
                                           or (_vb[3] - _vb[1]))]
                        _measures += [2.0 * _cg[2]
                                      for _cg in (_circle_geom(_c)
                                                  for _c in
                                                  v.get("circles")
                                                  or [])
                                      if _cg and _cg[2] > 3.0]
                        if any(abs(_val - _m * primary["_scale"])
                               <= DIM_CROSSCHECK_TOL_MM
                               + _printed_rounding_mm(
                                   label_info[ci]["raw_text"],
                                   label_info[ci]["unit"])
                               for _m in _measures if _m > 3.0):
                            _evidence = True
                            break
                    if _evidence:
                        break
        scale_calibrated = bool(primary["calibrated"]
                                and not contradiction
                                and not _competing_conflict
                                and _evidence
                                and any(e["calibrated"]
                                        for e in group_results))
        if _consensus is not None \
                and primary["scale_basis"] == "consensus":
            scale_residual_rel = round(_consensus["residual_rel"], 6)
        else:
            scale_residual_rel = round(max(
                e["residual_rel"] if e["calibrated"]
                else e["_full_resid"] for e in group_results
            ), 6)
        if not scale_calibrated and _contradictory \
                and _consensus is not None:
            issues.append(
                "Dimension-line scale could not be calibrated: view(s) "
                + ", ".join(f"'{e['view_type']}'"
                            for e in _contradictory)
                + " carry multiple dimensions with no consistent "
                "scale and no consensus support — clarification "
                "required: which dimensions belong to that view?")
        elif not scale_calibrated and not issues:
            if scale_residual_rel is not None \
                    and scale_residual_rel <= SCALE_CONSISTENCY_MAX_REL:
                issues.append(
                    "Dimension-line scale could not be calibrated: insufficient "
                    "corroborating dimensions within ±0.5% (single-dimension "
                    "evidence does not calibrate a sheet).")
            else:
                issues.append(
                    f"Dimension-line scale residual {scale_residual_rel * 100.0:.2f}% exceeds ±0.5% tolerance."
                )
    else:
        circ_ratios: List[float] = []
        for lc in leader_callouts:
            if lc["kind"] != "diameter" or lc["value_mm"] <= 1.0:
                continue
            vt = lc.get("view_type")
            tv = next((v for v in views if v.get("view_type") == vt and v.get("circles")), None)
            if not tv:
                tv = next((v for v in views if v.get("circles")), None)
            if not tv:
                continue
            qty = int(lc.get("quantity", 1))
            diams_pt = sorted(
                2.0 * g[2] for g in (_circle_geom(c) for c in tv["circles"]) if g and 2.0 * g[2] > 3.0
            )
            if qty == 1 and diams_pt and lc["value_mm"] >= max(
                    x["value_mm"] for x in leader_callouts if x["kind"] == "diameter") * 0.99:
                circ_ratios.append(lc["value_mm"] / max(diams_pt))
            elif qty >= 2:
                dia_groups: List[List[float]] = []
                for dp in diams_pt:
                    if dia_groups and abs(dp - dia_groups[-1][-1]) <= max(0.8, dp * 0.03):
                        dia_groups[-1].append(dp)
                    else:
                        dia_groups.append([dp])
                eq_g = [grp for grp in dia_groups if len(grp) == qty]
                if len(eq_g) == 1:
                    circ_ratios.append(lc["value_mm"] / float(np.median(eq_g[0])))
        if len(circ_ratios) >= 2:
            mm_per_pt = float(np.median(circ_ratios))
            max_rel = max(abs(r - mm_per_pt) / max(mm_per_pt, 1e-9) for r in circ_ratios)
            scale_residual_rel = round(max_rel, 6)
            scale_calibrated = max_rel <= SCALE_CONSISTENCY_MAX_REL
            if not scale_calibrated and not issues:
                issues.append(
                    f"Dimension-line scale residual {max_rel * 100.0:.2f}% exceeds ±0.5% tolerance."
                )

    issues[:] = _fold_duplicate_symbol_outliers(linear_dims, issues)

    # Systematic label-span offset diagnostic: >=3 outliers sharing
    # the same signed delta (label - measured) within 0.06 mm is not
    # random mis-pairing — the drawn interior geometry is offset from
    # its labels (variant geometry reused across sizes, interior
    # features drawn not-to-scale). Name the pattern; the dims stay
    # flagged outliers and no span is invented to fit the label.
    if mm_per_pt:
        _deltas = sorted(
            (round(float(d["value_mm"])
                   - float(d["measured_span_pt"]) * mm_per_pt, 3),
             str(d.get("raw_text")))
            for d in linear_dims if d.get("scale_outlier"))
        _cluster: list = []
        for _delta, _txt in _deltas:
            if _cluster and abs(_delta - _cluster[0][0]) > 0.06:
                if len(_cluster) >= 3:
                    break
                _cluster = []
            _cluster.append((_delta, _txt))
        if len(_cluster) >= 3:
            _mean_delta = sum(d for d, _ in _cluster) / len(_cluster)
            # Consolidation (Phase 15 round 3): a systematic cluster
            # proves the catalog geometry is drawn not-to-scale, so
            # the per-dimension outlier questions collapse into ONE
            # clarification naming every outlier (label, measured
            # span, signed delta).  Dims stay flagged scale_outlier
            # and excluded from calibration; nothing is consumed.
            _outliers = [d for d in linear_dims
                         if d.get("scale_outlier")]
            _detail = "; ".join(
                f"'{d.get('raw_text')}' ({d.get('view_type')}) label "
                f"{float(d['value_mm']):.2f} mm vs drawn "
                f"{float(d.get('measured_mm') or float(d['measured_span_pt']) * mm_per_pt):.2f} mm "
                f"(Δ{float(d['value_mm']) - float(d.get('measured_mm') or float(d['measured_span_pt']) * mm_per_pt):+.2f} mm)"
                for d in _outliers)
            issues[:] = [
                i for i in issues
                if not i.startswith(
                    "Label-span mismatch (scale outlier)")]
            issues.append(
                f"Systematic label-span offset: {len(_cluster)} "
                f"dimensions ({', '.join(t for _, t in _cluster)}) "
                f"are each drawn {abs(_mean_delta):.2f} mm "
                f"{'short of' if _mean_delta > 0 else 'beyond'} "
                f"their labels at the calibrated scale — interior/"
                f"variant geometry drawn not-to-scale, not a "
                f"pairing or view-scale error. All "
                f"{len(_outliers)} scale-outlier dimension(s) on "
                f"this sheet: {_detail}. Clarification required "
                f"(one question): confirm the labelled values "
                f"govern over the drawn geometry for these "
                f"features, or identify which feature each label "
                f"dimensions. Outliers stay excluded from scale "
                f"calibration; the view scale is not poisoned.")

    for ld in linear_dims:
        ld.setdefault("scale_outlier", False)

    # 3b. Dual-unit scale hook (Phase 14 round 3): catalog-crop sheets
    #     dimension with stacked/slash dual-unit labels and tick/leader
    #     terminators, so arrow-dim calibration finds no spans and the
    #     vector builders never run. ONLY when arrow/circle calibration
    #     failed, consensus-match the segmenter's dual_unit_dims
    #     against measured geometry (multiview_engine.
    #     calibrate_dual_unit_scale, unchanged ±0.5% gate, >=3 distinct
    #     values + envelope evidence, unique winner). Sheets whose
    #     arrow calibration works are untouched. A dual scale that
    #     contradicts an existing (uncalibrated) arrow scale by >0.5%,
    #     or a sheet with an internally contradictory multi-dim view,
    #     is NOT overridden: the conflict is named precisely instead.
    dual_unit_calibration: Optional[Dict[str, Any]] = None
    scale_basis: Optional[str] = (
        "dimension_lines" if scale_calibrated and usable_dims else
        "circle_leaders" if scale_calibrated else None)
    # Arrow calibration "failed" also when only the circle-leader
    # fallback calibrated (no usable arrow dims): tessellated/stroke-
    # inset circle diameters are weaker scale evidence than a >=3
    # value dual-unit envelope consensus, so the hook may supersede
    # that scale (disclosed in dual_unit_calibration). A working
    # dimension-line calibration is never touched.
    if not scale_calibrated or scale_basis == "circle_leaders":
        _dual_dims: List[Dict[str, Any]] = [
            d for d in (sheet.get("dual_unit_dims") or [])
            if isinstance(d, dict)]
        if len(_dual_dims) < 3:
            # Sheets segmented before dual_unit_dims existed (or by a
            # caller that only bound callout pairs): the validated
            # dual pairs bound above are the same evidence class.
            for _c in dual_bound_callouts:
                _d = _c.get("dual") or {}
                if _d.get("value_mm"):
                    _dual_dims.append({
                        "mm": float(_d["value_mm"]),
                        "raw": _c.get("text"),
                        "bbox": _c.get("bbox")})
        if _dual_dims and views:
            try:
                from app.services.multiview_engine import (
                    calibrate_dual_unit_scale)
                _dual_cal = calibrate_dual_unit_scale(
                    views, _dual_dims, sheet.get("arrowheads"),
                    sheet.get("thin_segs"))
            except Exception as exc:
                logger.warning("Phase 14 dual-unit scale hook failed: %s",
                               exc)
                _dual_cal = None
            if _dual_cal is not None:
                dual_unit_calibration = _dual_cal
            if _dual_cal and _dual_cal.get("calibrated"):
                _dual_scale = float(_dual_cal["mm_per_unit"])
                _contradiction = any(
                    e.get("n_dims", 0) >= 2 and not e.get("calibrated")
                    for e in per_view_scale.values())
                _conflict = bool(mm_per_pt) and abs(
                    _dual_scale - float(mm_per_pt)) / float(mm_per_pt) \
                    > SCALE_CONSISTENCY_MAX_REL
                _env_axes = {e.get("axis") for e in
                             _dual_cal.get("envelope") or []}
                if scale_basis == "circle_leaders" and (
                        not _conflict or len(_env_axes) < 2):
                    # Dual consensus corroborates the circle scale
                    # within ±0.5%, or its envelope bounds only one
                    # axis (anisotropic catalog scale cannot be ruled
                    # out, so the circle scale that snapped the
                    # envelope stands): keep existing scale untouched.
                    dual_unit_calibration = {
                        **_dual_cal,
                        "corroborates_circle_scale_mm_per_pt":
                            round(float(mm_per_pt), 6)
                        if not _conflict else None,
                        "circle_scale_kept_mm_per_pt":
                            round(float(mm_per_pt), 6)
                        if _conflict else None}
                elif _contradiction or (
                        _conflict and scale_basis != "circle_leaders"):
                    issues.append(
                        "Dual-unit scale consensus "
                        f"{_dual_scale:.5f} mm/pt (residual "
                        f"{_dual_cal['residual_rel'] * 100:.3f}% over "
                        f"{_dual_cal['n_values']} dual-unit values) "
                        + (f"conflicts with the dimension-line scale "
                           f"{float(mm_per_pt):.5f} mm/pt by >0.5% — "
                           if _conflict else
                           "cannot override a contradictory "
                           "multi-dimension view — ")
                        + "clarification required: which scale is "
                          "correct? Scale left uncalibrated; no solid "
                          "built at either scale.")
                else:
                    if scale_basis == "circle_leaders" and mm_per_pt:
                        dual_unit_calibration = {
                            **_dual_cal,
                            "superseded_circle_scale_mm_per_pt":
                                round(float(mm_per_pt), 6)}
                    mm_per_pt = _dual_scale
                    scale_residual_rel = _dual_cal["residual_rel"]
                    scale_calibrated = True
                    scale_basis = "dual_unit_dims_consensus"
                    # The generic scale-failure issue is superseded;
                    # label-span mismatch/outlier issues stand.
                    issues = [
                        m for m in issues
                        if "scale could not be calibrated" not in m
                        and not m.startswith(
                            "Dimension-line scale residual")]
                    # Per-view entries for envelope-matched views so
                    # downstream per-view scale lookups (leader-circle
                    # matching, bare-geometry binding, thickness
                    # evidence) run at the consensus scale.
                    _env_types: Dict[str, int] = {}
                    for _e in _dual_cal.get("envelope") or []:
                        if _e.get("view_type"):
                            _env_types[_e["view_type"]] = \
                                _env_types.get(_e["view_type"], 0) + 1
                    for _vt, _n_env in _env_types.items():
                        if any(e.get("view_type") == _vt
                               and e.get("calibrated")
                               for e in per_view_scale.values()):
                            continue
                        _vi = next(
                            (i for i, v in enumerate(views)
                             if v.get("view_type") == _vt), None)
                        per_view_scale[_vt] = {
                            "mm_per_pt": round(_dual_scale, 6),
                            "residual_rel": _dual_cal["residual_rel"],
                            "n_dims": _n_env,
                            "n_inliers": _n_env,
                            "n_outliers": 0,
                            "calibrated": True,
                            "view_type": _vt,
                            "view_index": _vi,
                            "basis": "dual_unit_dims_consensus",
                            "dual_unit_values": _dual_cal["n_values"],
                        }
                    if primary_view_type is None and views:
                        _cand = [v for v in views
                                 if v.get("view_type") in _env_types] \
                            or list(views)
                        primary_view_type = max(
                            _cand, key=_view_area).get("view_type")
                    # Bound linear dims from the consensus matches:
                    # envelope / dimension-line / arrowhead / feature-
                    # level spans are linear dimensions (spacing and
                    # envelope) whose labels are the dual-unit pairs;
                    # emitting them lets builders snap to label values
                    # and CHECK_E verify spacing instead of leaving
                    # every dual value an unmodeled bound echo. A value
                    # already claimed by a radius/diameter leader is
                    # NOT re-emitted as linear (its span match may be
                    # coincidence), and segment-length/circle matches
                    # are not axis dimensions.
                    _leader_vals = [
                        float(lc["value_mm"]) for lc in leader_callouts
                        if lc.get("kind") in ("fillet_radius", "diameter")
                        and lc.get("value_mm")]
                    for _m in _dual_cal.get("matches") or []:
                        if _m.get("kind") not in (
                                "view_extent", "dim_line",
                                "arrowhead_pair", "feature_levels"):
                            continue
                        _val = float(_m["value_mm"])
                        _axis = _m.get("axis")
                        if _axis not in ("H", "V"):
                            continue
                        if any(abs(float(ld["value_mm"]) - _val) <= 0.1
                               and ld.get("axis") == _axis
                               for ld in linear_dims):
                            continue
                        if _m["kind"] != "view_extent" and any(
                                abs(_val - _lv) <= 0.1
                                for _lv in _leader_vals):
                            continue
                        _entry = next(
                            (d for d in _dual_dims
                             if abs(float(d.get("mm") or d.get(
                                 "value_mm") or -1) - _val) <= 0.001),
                            {})
                        _vt = _m.get("view_type")
                        _vi = next(
                            (i for i, v in enumerate(views)
                             if v.get("view_type") == _vt), None) \
                            if _vt else None
                        if _vt is None and _entry.get("cx") is not None:
                            _vi, _nv = _nearest_view(
                                float(_entry["cx"]),
                                float(_entry["cy"]), views)
                            _vt = _nv.get("view_type") if _nv else None
                        _span = float(_m["span"])
                        _tip1, _tip2 = _m.get("tip1"), _m.get("tip2")
                        if not _tip1 or not _tip2:
                            # Envelope/feature-level spans: endpoints
                            # on the view bbox / at the measured
                            # levels, so tip-consuming builders and
                            # extension tracing see real geometry.
                            _view = views[_vi] if _vi is not None \
                                and _vi < len(views) else None
                            _bb = (_view or {}).get("bbox") or []
                            if len(_bb) >= 4:
                                _cx = 0.5 * (_bb[0] + _bb[2])
                                _cy = 0.5 * (_bb[1] + _bb[3])
                                _lv = _m.get("levels") or []
                                if _m["kind"] == "feature_levels" \
                                        and len(_lv) == 2:
                                    if _axis == "V":
                                        _tip1 = [_cx, _lv[0]]
                                        _tip2 = [_cx, _lv[1]]
                                    else:
                                        _tip1 = [_lv[0], _cy]
                                        _tip2 = [_lv[1], _cy]
                                elif _axis == "H":
                                    _tip1, _tip2 = [_bb[0], _cy], [_bb[2], _cy]
                                else:
                                    _tip1, _tip2 = [_cx, _bb[1]], [_cx, _bb[3]]
                        linear_dims.append({
                            "value_raw": _val,
                            "value_mm": _val,
                            "symbol": None,
                            "unit": "mm",
                            "axis": _axis,
                            "tip1": _tip1,
                            "tip2": _tip2,
                            "measured_span_pt": round(_span, 3),
                            "view_type": _vt,
                            "view_index": _vi,
                            "raw_text": str(_entry.get("raw")
                                            or f"{_val:g}"),
                            "bbox": _entry.get("bbox"),
                            "source": "dual_unit_span",
                            "dual": True,
                            "secondary_value": _entry.get("inch"),
                            "secondary_unit": "in"
                            if _entry.get("inch") else None,
                            "scale_outlier": False,
                            "mm_per_pt": round(_dual_scale, 6),
                            "measured_mm": round(_span * _dual_scale, 3),
                            "callout_delta_mm": round(
                                abs(_val - _span * _dual_scale), 3),
                            "match_kind": _m["kind"],
                        })
                    # Consume the synthesized dims' dual labels: they
                    # are parsed dimensions now, not remaining bound
                    # echoes (double-counting them also trips the
                    # downstream dual-unit wrong-side correction).
                    # A callout is consumed only when it overlaps a
                    # synthesized label bbox and every number in it
                    # (tolerances stripped) is a synthesized dim's
                    # mm/inch value — merged callouts carrying an
                    # unsynthesized dim stay remaining and blocking.
                    _synth = [ld for ld in linear_dims
                              if ld.get("source") == "dual_unit_span"]
                    if _synth:
                        _synth_vals = [float(ld["value_mm"])
                                       for ld in _synth] + [
                            float(ld["secondary_value"]) for ld in _synth
                            if ld.get("secondary_value")]
                        _synth_boxes = [ld["bbox"] for ld in _synth
                                        if ld.get("bbox")]
                        for _ci, _c in enumerate(callouts):
                            if _ci in consumed_idxs or not _c.get("bbox"):
                                continue
                            _bb = _c["bbox"]
                            if not any(
                                    _bb[0] <= _sb[2] + 3.0
                                    and _bb[2] >= _sb[0] - 3.0
                                    and _bb[1] <= _sb[3] + 3.0
                                    and _bb[3] >= _sb[1] - 3.0
                                    for _sb in _synth_boxes):
                                continue
                            _txt = re.sub(r"±\s*[\d.]+", "",
                                          str(_c.get("text") or ""))
                            _nums = [float(n) for n in re.findall(
                                r"\d+(?:\.\d+)?|\.\d+", _txt)]
                            if _nums and all(
                                    any(abs(_n - _v) <= 0.011
                                        for _v in _synth_vals)
                                    for _n in _nums):
                                consumed_idxs.add(_ci)

    # Extension/witness tracing (additive hints; never gates calibration).
    thin_segs = _norm_thin_segs(sheet.get("thin_segs")) + page_segs
    for ld in linear_dims:
        _trace_extensions(ld, thin_segs, views)

    if unit_assumed:
        _uctx = sheet.get("unit_context") or {}
        _why = _uctx.get("reason") or "Drawing units not stated in title block"
        issues.append(
            f"Units assumed {unit_used} — confirm? ({_why}; "
            "engineer confirmation required for VERIFIED.)"
        )

    # Match leader Ø callouts against circles in their view, using that view's own
    # calibrated scale when available (detail views may differ from the primary scale).
    if mm_per_pt and scale_calibrated:
        for lc in leader_callouts:
            if lc["kind"] != "diameter":
                continue
            target_v = next((v for v in views if v.get("view_type") == lc.get("view_type")), None)
            if not target_v:
                continue
            view_entries = [e for e in per_view_scale.values()
                            if e["view_type"] == lc.get("view_type") and e["calibrated"]]
            lc_scale = view_entries[0]["mm_per_pt"] if len(view_entries) == 1 else mm_per_pt
            matched_c = [
                c for c in (target_v.get("circles") or [])
                if (g := _circle_geom(c)) is not None
                and abs(2.0 * g[2] * lc_scale - lc["value_mm"]) <= max(0.35, lc["value_mm"] * 0.025)
            ]
            lc["matched_circle_count"] = len(matched_c)
            # A diameter leader matching N identical circles in its view is a
            # pattern callout ("8 holes Ø22.2" with quantity on another line):
            # quantity is the matched count, so FDG binds the pattern instead
            # of reporting ambiguity between identical holes.
            if len(matched_c) > 1 and int(lc.get("quantity") or 1) == 1:
                lc["quantity"] = len(matched_c)

    # Bound-single reconciliation (Phase 12 round 4): an unconsumed bare
    # token stacked/adjacent to a parsed dimension's label whose value
    # is that dimension's other side — dual-unit secondary (x25.4 or
    # /25.4 within printed rounding), limit partner (same decimals,
    # within 5%), or an exact duplicate of the parsed value — is bound
    # evidence, not an unclassified number. Annotate the callout; the
    # classifier records it in `bound_callouts`. A bare token with no
    # such value+position evidence stays unclassified and blocking.
    _parsed_labels = [
        (ld.get("bbox"), float(ld["value_mm"]), str(ld.get("raw_text")))
        for ld in linear_dims if ld.get("bbox") and ld.get("value_mm")
    ] + [
        (lc.get("bbox"), float(lc["value_mm"]), str(lc.get("raw_text")))
        for lc in leader_callouts if lc.get("bbox") and lc.get("value_mm")
    ]
    for ci, c in enumerate(callouts):
        if ci in consumed_idxs or c.get("dual") is not None \
                or c.get("limit") is not None:
            continue
        txt = c["text"].strip()
        if not _NUM_RE.match(txt):
            continue
        val = _to_float(txt)
        if val <= 0:
            continue
        decimals = len(txt.split(".", 1)[1]) if "." in txt else 0
        bb = c["bbox"]
        best_ev: Optional[Tuple[float, Dict[str, Any]]] = None
        for pb, pval, praw in _parsed_labels:
            gap_x = max(pb[0] - bb[2], bb[0] - pb[2], 0.0)
            gap_y = max(pb[1] - bb[3], bb[1] - pb[3], 0.0)
            gap = math.hypot(gap_x, gap_y)
            if gap > 22.0:
                continue
            ev: Optional[Dict[str, Any]] = None
            # Dual secondary side: token is the inch (or mm) reading
            # of the parsed dimension.
            for conv, unit in ((val * 25.4, "in"), (val, "mm")):
                if abs(conv - pval) <= max(0.15, 0.005 * pval) \
                        and abs(val * unit_factor - pval) > 0.15:
                    ev = {
                        "kind": "dual_unit_dimension",
                        "reason": (
                            f"Dual-unit single: '{txt}' {unit} is the "
                            f"secondary side of parsed dimension "
                            f"'{praw}' ({pval:.3f} mm), stacked/"
                            f"adjacent to its label (gap {gap:.0f} pt) "
                            f"and agreeing within printed rounding."),
                        "value_mm": round(conv, 4), "nominal": val,
                        "unit": unit, "partner_text": praw,
                    }
                    break
            if ev is None:
                _pm = re.search(r"\d+\.(\d+)|\.(\d+)", praw)
                pdec = len(_pm.group(1) or _pm.group(2)) if _pm else 0
                rel = abs(val * unit_factor - pval) / max(pval, 1e-9)
                if 0 < rel <= 0.05 and decimals == pdec \
                        and decimals >= 2:
                    hi = max(val * unit_factor, pval)
                    lo = min(val * unit_factor, pval)
                    ev = {
                        "kind": "limit_dimension",
                        "reason": (
                            f"Limit-dimension single: '{txt}' is the "
                            f"other limit of parsed dimension '{praw}' "
                            f"({pval:.3f} mm), stacked/adjacent to its "
                            f"label (gap {gap:.0f} pt)."),
                        "value_mm": round(hi, 4), "nominal": hi,
                        "limit_max": round(hi, 4),
                        "limit_min": round(lo, 4), "unit": unit_used,
                        "partner_text": praw,
                    }
                elif abs(val * unit_factor - pval) \
                        <= DIM_CROSSCHECK_TOL_MM:
                    ev = {
                        "kind": "bound_dimension",
                        "reason": (
                            f"Bound single: '{txt}' exactly matches "
                            f"parsed dimension '{praw}' "
                            f"({pval:.3f} mm) and sits adjacent to its "
                            f"label (gap {gap:.0f} pt)."),
                        "value_mm": round(pval, 4), "nominal": val,
                        "unit": unit_used, "partner_text": praw,
                    }
            if ev is not None and (best_ev is None or gap < best_ev[0]):
                best_ev = (gap, ev)
        if best_ev is not None:
            c["bound_evidence"] = best_ev[1]

    # Orphan dual primary (Phase 14 round 3): a bare mm token stacked
    # over a bracketed inch token that merged into a neighbouring
    # callout ("0.5" over "(0.02) (0.02)") — the pair ratio validates
    # within printed rounding and the tokens are adjacent, so the
    # bare token binds as a dual-unit dimension instead of staying
    # unclassified when other dual pairs were consumed as dims.
    for ci, c in enumerate(callouts):
        if ci in consumed_idxs or c.get("dual") is not None \
                or c.get("limit") is not None or c.get("bound_evidence"):
            continue
        txt = c["text"].strip()
        if not _NUM_RE.match(txt):
            continue
        val = _to_float(txt)
        if val <= 0:
            continue
        bb = c["bbox"]
        for oc in callouts:
            if oc is c:
                continue
            ob = oc["bbox"]
            gap_x = max(ob[0] - bb[2], bb[0] - ob[2], 0.0)
            gap_y = max(ob[1] - bb[3], bb[1] - ob[3], 0.0)
            if math.hypot(gap_x, gap_y) > 22.0:
                continue
            if min(bb[2], ob[2]) - max(bb[0], ob[0]) <= 0 and \
                    min(bb[3], ob[3]) - max(bb[1], ob[1]) <= 0:
                continue
            for _m in re.finditer(r"\(\s*(\d+(?:\.\d+)?|\.\d+)\s*\)",
                                  str(oc.get("text") or "")):
                inch = _to_float(_m.group(1))
                if 0 < inch < val and abs(val - inch * 25.4) <= max(
                        0.15, 0.005 * val):
                    c["bound_evidence"] = {
                        "kind": "dual_unit_dimension",
                        "reason": (
                            f"Dual-unit dimension: '{txt}' mm stacked/"
                            f"adjacent to bracketed inch token "
                            f"'({_m.group(1)})' in "
                            f"'{str(oc.get('text') or '').strip()}'; "
                            f"ratio validates within printed rounding "
                            f"({inch:g} in = {inch * 25.4:.3f} mm)."),
                        "value_mm": round(val, 4), "nominal": val,
                        "unit": "mm", "secondary_value": inch,
                        "secondary_unit": "in",
                    }
                    break
            if c.get("bound_evidence"):
                break

    # Thread-major dual secondary (Phase 13): a bare decimal stacked on
    # an inch thread callout ("7.94" over "5/16-18 UNC") is the mm
    # reading of the thread major diameter, not a separate dimension.
    # Value must match the major diameter within printed rounding and
    # the token must sit adjacent with x-overlap; anything else stays
    # unclassified and blocking.
    _thread_major_re = re.compile(
        r"(?:(\d+)\s*/\s*(\d+)|#\s*(\d+))\s*-\s*\d+\b")
    for ci, c in enumerate(callouts):
        if ci in consumed_idxs or c.get("dual") is not None \
                or c.get("limit") is not None or c.get("bound_evidence"):
            continue
        txt = c["text"].strip()
        if not _NUM_RE.match(txt) or "." not in txt:
            continue
        if len(txt.split(".", 1)[1]) < 2:
            continue
        val = _to_float(txt)
        bb = c["bbox"]
        for oc in callouts:
            if oc is c:
                continue
            m_thr = _thread_major_re.search(str(oc.get("text") or ""))
            if not m_thr:
                continue
            if m_thr.group(1):
                major_mm = (int(m_thr.group(1))
                            / max(int(m_thr.group(2)), 1) * 25.4)
            else:  # numbered screw gauge: major = 0.060 + 0.013*N inch
                major_mm = (0.060 + 0.013 * int(m_thr.group(3))) * 25.4
            if abs(val - major_mm) > 0.1 + _printed_rounding_mm(txt, "mm"):
                continue
            ob = oc["bbox"]
            gap_x = max(ob[0] - bb[2], bb[0] - ob[2], 0.0)
            gap_y = max(ob[1] - bb[3], bb[1] - ob[3], 0.0)
            if math.hypot(gap_x, gap_y) > 22.0:
                continue
            if min(bb[2], ob[2]) - max(bb[0], ob[0]) <= 0.0:
                continue  # stacked/adjacent: x ranges must overlap
            c["bound_evidence"] = {
                "kind": "dual_unit_dimension",
                "reason": (
                    f"Dual-unit single: '{txt}' mm is the secondary "
                    f"reading of thread callout "
                    f"'{str(oc.get('text') or '').strip()}' "
                    f"(major Ø{major_mm:.3f} mm), stacked/adjacent to "
                    f"it and agreeing within printed rounding."),
                "value_mm": round(major_mm, 4), "nominal": val,
                "unit": "mm",
                "partner_text": str(oc.get("text") or "").strip(),
            }
            break

    # Bare geometry-measure binding (Phase 13): an unconsumed bare
    # numeric label whose value matches a drawn geometry measure at
    # the calibrated per-view scale — circle Ø, bolt-circle Ø,
    # radial outline Ø, or view extent — within ±(0.1 mm + printed
    # rounding) binds with that evidence, especially when a drawn Ø
    # glyph (vector strokes, lost in text extraction) precedes it.
    # No measure match, an ambiguous match, or a label far from every
    # view stays unclassified and blocking; nothing is invented.
    _ortho_best = None
    if scale_calibrated and mm_per_pt:
        _ortho_entries = [e for e in per_view_scale.values()
                          if e.get("calibrated") and e.get("view_type")
                          in ("top", "front", "side", "section")]
        if _ortho_entries:
            _ortho_best = float(max(
                _ortho_entries, key=lambda e: e.get("n_inliers", 0)
            )["mm_per_pt"])

        def _view_scale(vi: int, v: Dict[str, Any]) -> Optional[float]:
            for e in per_view_scale.values():
                if e.get("calibrated") and (
                        e.get("view_index") == vi
                        or (e.get("view_index") is None
                            and e.get("view_type") == v.get("view_type"))):
                    # A one-dim ortho view scale is label-rounding
                    # noise; ortho views share the sheet scale.
                    if e.get("n_inliers", 0) >= 2 or v.get(
                            "view_type") == "detail":
                        return float(e["mm_per_pt"])
                    break
            if v.get("view_type") in ("top", "front", "side", "section"):
                return _ortho_best or float(mm_per_pt)
            return None  # detail enlargement of unknown scale

        _measures: List[Dict[str, Any]] = []
        for vi, v in enumerate(views):
            vs = _view_scale(vi, v)
            if not vs:
                continue
            for m in _view_geometry_measures(v):
                _measures.append({**m, "view_index": vi,
                                  "view_type": v.get("view_type"),
                                  "bbox": v.get("bbox"),
                                  "measured_mm": m["measure_pt"] * vs,
                                  "mm_per_pt": vs})
        for ci, c in enumerate(callouts):
            if ci in consumed_idxs or c.get("bound_evidence") \
                    or c.get("dual") is not None \
                    or c.get("limit") is not None:
                continue
            txt = c["text"].strip()
            if not _NUM_RE.match(txt):
                continue
            val = _to_float(txt)
            if val <= 0:
                continue
            decimals = len(txt.split(".", 1)[1]) if "." in txt else 0
            glyph = _diameter_glyph_left(c["bbox"], thin_segs)
            if decimals == 0 and not glyph:
                continue  # bare integer: zone/item number until proven
            value_mm = val * unit_factor
            tol = DIM_CROSSCHECK_TOL_MM + _printed_rounding_mm(
                txt, unit_used)
            cx, cy = c.get("cx"), c.get("cy")
            if cx is None:
                cx = 0.5 * (c["bbox"][0] + c["bbox"][2])
                cy = 0.5 * (c["bbox"][1] + c["bbox"][3])
            hits = []
            for m in _measures:
                delta = abs(value_mm - m["measured_mm"])
                if delta > tol:
                    continue
                bb = m.get("bbox") or [cx, cy, cx, cy]
                dist = math.hypot(max(bb[0] - cx, 0.0, cx - bb[2]),
                                  max(bb[1] - cy, 0.0, cy - bb[3]))
                if dist > 130.0:
                    continue
                # A drawn Ø glyph + view-extent match is the
                # circumscribed diameter of a polygonal outline
                # (hex across corners = view width); recorded as a
                # diameter below, measure_kind keeps the truth.
                hits.append((delta, dist, m))
            if not hits:
                continue
            hits.sort(key=lambda t: (t[0], t[1]))
            delta, dist, m = hits[0]
            # Ambiguous: a second, materially different measure also
            # matches about as well — stay blocking.
            if any(abs(h[2]["measured_mm"] - m["measured_mm"]) > tol
                   and h[0] <= delta + 0.02 for h in hits[1:]):
                continue
            is_dia = m["kind"].endswith("diameter") or glyph
            kind = "diameter_dimension" if is_dia else "bound_dimension"
            c["bound_evidence"] = {
                "kind": kind,
                "reason": (
                    f"Bare dimension '{txt}' {unit_used} "
                    f"({'drawn Ø glyph + ' if glyph else ''}"
                    f"{m['kind'].replace('_', ' ')} in "
                    f"{m['view_type']} view measures "
                    f"{m['measured_mm']:.3f} mm at calibrated scale "
                    f"{m['mm_per_pt']:.6f} mm/pt; Δ={delta:.3f} mm "
                    f"within ±{tol:.3f} mm incl. printed rounding)."),
                "value_mm": round(value_mm, 4), "nominal": val,
                "unit": unit_used,
                "diameter_mm": round(value_mm, 4) if is_dia else None,
                "measure_kind": m["kind"],
                "measured_mm": round(m["measured_mm"], 3),
                "delta_mm": round(delta, 3),
                "quantity": m.get("quantity", 1),
                "view_type": m["view_type"],
                "view_index": m["view_index"],
                "glyph_symbol": "Ø" if glyph else None,
            }
            # A matched circle Ø is a real hole/feature diameter:
            # surface it as a leader callout for builders. Bolt-circle
            # / radial / extent matches are NOT hole diameters and are
            # never emitted as such.
            if m["kind"] == "circle_diameter" and not any(
                    lc.get("kind") == "diameter"
                    and abs(float(lc.get("value_mm") or 0) - value_mm)
                    <= tol for lc in leader_callouts):
                leader_callouts.append({
                    "kind": "diameter",
                    "quantity": int(m.get("quantity") or 1),
                    "value_raw": val, "value_mm": round(value_mm, 4),
                    "diameter_mm": round(value_mm, 4),
                    "raw_text": txt, "bbox": c["bbox"],
                    "view_type": m["view_type"],
                    "source": "bare_geometry",
                    "glyph_symbol": "Ø" if glyph else None,
                    "measured_mm": round(m["measured_mm"], 3),
                })

    # Thickness evidence completeness (Phase 13): structured, additive
    # candidates from (a) stock/thickness notes, (b) a parsed dim that
    # measures an edge-on strip's minor extent, (c) a section view's
    # base strip between long parallel edges at the view boundary.
    # Candidates carry source + evidence; none is asserted as THE
    # thickness when several exist.
    thickness_evidence: List[Dict[str, Any]] = []
    for n in sheet.get("thickness_notes") or []:
        if n.get("value_mm"):
            thickness_evidence.append({
                "kind": n.get("kind") or "thickness_note",
                "value_mm": float(n["value_mm"]), "source": "notes",
                "raw_text": n.get("raw_text"),
                "gauge_awg": n.get("gauge_awg"),
                "confidence": n.get("confidence")})
    if scale_calibrated and mm_per_pt:
        for vi, v in enumerate(views):
            bb = v.get("bbox") or []
            if len(bb) < 4:
                continue
            w_pt = float(bb[2]) - float(bb[0])
            h_pt = float(bb[3]) - float(bb[1])
            vs = None
            for e in per_view_scale.values():
                if e.get("calibrated") and (
                        e.get("view_index") == vi
                        or (e.get("view_index") is None
                            and e.get("view_type") == v.get("view_type"))):
                    if e.get("n_inliers", 0) >= 2 or v.get(
                            "view_type") == "detail":
                        vs = float(e["mm_per_pt"])
                    break
            if vs is None and v.get("view_type") in (
                    "top", "front", "side", "section"):
                vs = _ortho_best or float(mm_per_pt)
            if not vs:
                continue
            minor_pt, major_pt = min(w_pt, h_pt), max(w_pt, h_pt)
            if major_pt >= 40.0 and minor_pt <= 0.25 * major_pt:
                for ld in linear_dims:
                    if ld.get("view_index") == vi and abs(
                            ld["value_mm"] - minor_pt * vs) \
                            <= _crosscheck_tol_mm(ld):
                        thickness_evidence.append({
                            "kind": "edge_on_strip_dimension",
                            "value_mm": float(ld["value_mm"]),
                            "source": "dimension+geometry",
                            "raw_text": ld.get("raw_text"),
                            "view_type": v.get("view_type"),
                            "view_index": vi, "confidence": 0.9})
                        break
            if v.get("view_type") == "section":
                # Long parallel edges; a strip against the section
                # boundary is the plate/base thickness profile.
                for axis, extent, lo, hi in (
                        ("H", w_pt, float(bb[1]), float(bb[3])),
                        ("V", h_pt, float(bb[0]), float(bb[2]))):
                    lines: Dict[float, float] = {}
                    for sx1, sy1, sx2, sy2 in _norm_thin_segs(
                            v.get("segs")):
                        if axis == "H" and abs(sy1 - sy2) < 0.6:
                            k = round(0.5 * (sy1 + sy2), 1)
                            lines[k] = lines.get(k, 0.0) + abs(sx1 - sx2)
                        elif axis == "V" and abs(sx1 - sx2) < 0.6:
                            k = round(0.5 * (sx1 + sx2), 1)
                            lines[k] = lines.get(k, 0.0) + abs(sy1 - sy2)
                    coords = sorted(k for k, ln in lines.items()
                                    if ln >= 0.28 * extent)
                    span = hi - lo
                    for a, b in zip(coords, coords[1:]):
                        d_pt = b - a
                        if 0 < d_pt <= 0.35 * span and (
                                abs(a - lo) <= 1.0 or abs(b - hi) <= 1.0):
                            thickness_evidence.append({
                                "kind": "section_base_strip",
                                "value_mm": round(d_pt * vs, 3),
                                "source": "geometry",
                                "view_type": "section",
                                "view_index": vi,
                                "measured_pt": round(d_pt, 2),
                                "mm_per_pt": vs, "confidence": 0.75})
    # (d) Bent-strip / edge-on strip stock thickness (Phase 15
    # round 3): long parallel line pairs in an ortho/detail view
    # separated by exactly a labelled value.  Two or more pairs at
    # one separation (flange faces + leg faces + tab faces of a
    # bent sheet), or one pair plus a parsed linear dimension of
    # that value in the same view (edge-on plate strip), is stock
    # thickness evidence.  Only emitted when no other thickness
    # evidence exists, so it can never contradict an established
    # stock value; a tie between separations emits nothing.
    if not thickness_evidence and scale_calibrated and mm_per_pt:
        _label_vals = [float(d["value_mm"]) for d in linear_dims
                       if isinstance(d.get("value_mm"), (int, float))]
        for b in dual_bound_callouts:
            _bv = b.get("value_mm")
            if not isinstance(_bv, (int, float)):
                _bv = (b.get("dual") or {}).get("value_mm")
            if isinstance(_bv, (int, float)):
                _label_vals.append(float(_bv))
        _pair_counts: Dict[float, Dict[str, Any]] = {}
        for vi, v in enumerate(views):
            if v.get("view_type") not in (
                    "top", "front", "side", "section", "detail"):
                continue
            bb = v.get("bbox") or []
            if len(bb) < 4:
                continue
            w_pt = float(bb[2]) - float(bb[0])
            h_pt = float(bb[3]) - float(bb[1])
            if min(w_pt, h_pt) <= 0:
                continue
            vs = float(mm_per_pt)
            for axis, extent_pt in (("H", w_pt), ("V", h_pt)):
                lines: Dict[float, float] = {}
                spans: Dict[float, list] = {}
                for sx1, sy1, sx2, sy2 in _norm_thin_segs(
                        v.get("segs")):
                    if axis == "H" and abs(sy1 - sy2) < 0.6:
                        k = round(0.5 * (sy1 + sy2), 1)
                        lines[k] = lines.get(k, 0.0) + abs(sx1 - sx2)
                        spans.setdefault(k, []).append(
                            (min(sx1, sx2), max(sx1, sx2)))
                    elif axis == "V" and abs(sx1 - sx2) < 0.6:
                        k = round(0.5 * (sx1 + sx2), 1)
                        lines[k] = lines.get(k, 0.0) + abs(sy1 - sy2)
                        spans.setdefault(k, []).append(
                            (min(sy1, sy2), max(sy1, sy2)))
                levels = sorted(
                    k for k, ln in lines.items()
                    if ln >= 0.45 * extent_pt)

                def _overlap(a_lv, b_lv):
                    # Merged-interval overlap along the line axis:
                    # strip faces run together; hole tangents and
                    # unrelated collinear fragments do not.
                    def _merged(lv):
                        out = []
                        for lo, hi in sorted(spans.get(lv) or []):
                            if out and lo <= out[-1][1] + 0.6:
                                out[-1][1] = max(out[-1][1], hi)
                            else:
                                out.append([lo, hi])
                        return out
                    total = 0.0
                    for alo, ahi in _merged(a_lv):
                        for blo, bhi in _merged(b_lv):
                            total += max(0.0, min(ahi, bhi)
                                         - max(alo, blo))
                    return total
                for i, a in enumerate(levels):
                    for b in levels[i + 1:]:
                        t_mm = (b - a) * vs
                        if not 0.4 <= t_mm <= 15.0:
                            continue
                        if t_mm > 0.2 * min(w_pt, h_pt) * vs:
                            continue
                        # Periodic line families (fin pitch, tooth
                        # rows) repeat at a-t / b+t; a stock strip
                        # pair is isolated.
                        if any(abs((lv - (a - (b - a))) * vs) <= 0.45
                               or abs((lv - (b + (b - a))) * vs)
                               <= 0.45 for lv in levels):
                            continue
                        if _overlap(a, b) < 0.4 * extent_pt:
                            continue
                        lab = next(
                            (lv for lv in _label_vals
                             if abs(lv - t_mm) <= 0.1), None)
                        if lab is None:
                            continue
                        rec = _pair_counts.setdefault(
                            round(lab, 3),
                            {"pairs": 0, "views": set(),
                             "axes": set(),
                             "linear_in_view": False})
                        rec["pairs"] += 1
                        rec["views"].add(vi)
                        rec["axes"].add(axis)
                        if any(d.get("view_index") == vi
                               and abs(float(d["value_mm"]) - lab)
                               <= 0.1 for d in linear_dims):
                            rec["linear_in_view"] = True
        _qualified = {
            t: r for t, r in _pair_counts.items()
            if r["pairs"] <= 8 and (
                (r["pairs"] >= 2 and len(r["axes"]) >= 2)
                or r["linear_in_view"])}
        if _qualified:
            def _score(r):
                return (r["pairs"], len(r["axes"]),
                        bool(r["linear_in_view"]))
            _best = max(_score(r) for r in _qualified.values())
            _winners = [t for t, r in _qualified.items()
                        if _score(r) == _best]
            if len(_winners) == 1:
                _t = _winners[0]
                thickness_evidence.append({
                    "kind": "bent_strip_line_pairs",
                    "value_mm": float(_t),
                    "source": "dimension+geometry",
                    "raw_text": f"{_t:g}",
                    "view_index": sorted(
                        _qualified[_t]["views"])[0],
                    "pair_count": _qualified[_t]["pairs"],
                    "confidence": 0.9})
    _seen_thk = set()
    _thk_out = []
    for t in thickness_evidence:
        key = (t["kind"], round(t["value_mm"], 3), t.get("view_index"))
        if key not in _seen_thk:
            _seen_thk.add(key)
            _thk_out.append(t)
    thickness_evidence = _thk_out

    # Raster letter dims keyed to spec/variant tables (Phase 15
    # round 5; see helper header). Runs after scale calibration and
    # never feeds it: raster ink extents are view/axis identification
    # only. Gated to sheets with embedded raster line art and no
    # calibrated vector dimensioning, so vector sheets are untouched.
    raster_spec_table = None
    raster_variant_table = None
    _raster_views = sheet.get("raster_image_views") or []
    if _raster_views and not scale_calibrated \
            and len(linear_dims) <= 2:
        _subviews = [sv for rv in _raster_views
                     for sv in (rv.get("raster_subviews") or [])]
        _front = next((v for v in _subviews
                       if v.get("view_type") == "front"), None)
        _side = next((v for v in _subviews
                      if v.get("view_type") == "side"), None)
        _iso = next((v for v in _raster_views
                     if v.get("view_type") == "isometric"), None)
        _spec = _parse_raster_spec_table(words)
        _explicit_units = [e["unit"] for e in _spec
                           if e["unit"] in ("mm", "in")]
        if len(_spec) >= 3 and len(_explicit_units) >= 2 \
                and len(set(_explicit_units)) == 1:
            _table_unit = _explicit_units[0]
            raster_spec_table = {
                "unit": _table_unit, "entries": _spec,
                "front_bbox": _front.get("bbox") if _front else None,
                "side_bbox": _side.get("bbox") if _side else None,
            }
            # Explicit-unit geometric spec cells prove the sheet
            # unit; the assumed-unit clarification no longer applies.
            if unit_used == _table_unit and unit_assumed:
                unit_assumed = False
                units_explicit = True
                issues = [m for m in issues
                          if not m.startswith("Units assumed")]
            _implied_scales = []
            for e in _spec:
                low = e["label"].lower()
                sym = e.get("symbol")
                base = {
                    "raw_text": e["raw_text"], "bbox": e["bbox"],
                    "value_raw": e["value"], "value_mm": e["value_mm"],
                    "source": "raster_spec_table", "symbol": sym,
                    "spec_label": e["label"],
                }
                if e["unit"] == "thread":
                    leader_callouts.append({
                        **base, "kind": "thread", "quantity": 1,
                        "view_type": "front" if _front else "detail",
                        "thread_major_mm": e["value_mm"],
                    })
                elif "clearance" in low or "flat to bore" in low \
                        or "location" in low:
                    continue  # evidence only; no envelope axis
                elif "bore" in low or "diameter" in low:
                    leader_callouts.append({
                        **base, "kind": "diameter", "quantity": 1,
                        "view_type": "front" if _front else "detail",
                        "diameter_mm": e["value_mm"],
                    })
                    if "outer" in low or sym == "OD":
                        span = float(_front["w"]) if _front else None
                        linear_dims.append({
                            **base, "axis": "H", "view_type": "front",
                            "measured_span_pt": span,
                            "extension_traced": False,
                        })
                        if span:
                            _implied_scales.append(
                                e["value_mm"] / span)
                elif "flats" in low or "height" in low:
                    span = float(_front["h"]) if _front else None
                    linear_dims.append({
                        **base, "axis": "V", "view_type": "front",
                        "measured_span_pt": span,
                        "extension_traced": False,
                    })
                    if span:
                        _implied_scales.append(e["value_mm"] / span)
                elif "width" in low or "thickness" in low:
                    span = float(_side["w"]) if _side else None
                    linear_dims.append({
                        **base, "axis": "H", "view_type": "side",
                        "measured_span_pt": span,
                        "extension_traced": False,
                    })
                    if span:
                        _implied_scales.append(e["value_mm"] / span)
                    thickness_evidence.append({
                        "kind": "spec_table_width",
                        "value_mm": e["value_mm"],
                        "source": "raster_spec_table",
                        "raw_text": e["raw_text"], "confidence": 0.9})
                elif "length" in low:
                    span = float(_front["w"]) if _front else None
                    linear_dims.append({
                        **base, "axis": "H", "view_type": "front",
                        "measured_span_pt": span,
                        "extension_traced": False,
                    })
            _summary = "; ".join(
                f"{e['label']} = {e['value']:g} "
                f"{e['unit'] if e['unit'] != 'thread' else '(thread)'}"
                for e in _spec)
            _scale_note = ""
            if len(_implied_scales) >= 2:
                _lo, _hi = min(_implied_scales), max(_implied_scales)
                if _hi > 1.005 * _lo:
                    _scale_note = (
                        f" Raster ink is not to scale (implied scales "
                        f"{_lo:.3f}-{_hi:.3f} mm/pt disagree by "
                        f">{(_hi / _lo - 1.0) * 100:.1f}%); no scale "
                        "was calibrated from ink.")
            issues.append(
                "Raster orthographic view(s) dimensioned by letter "
                "symbols keyed to a spec table: " + _summary +
                ". Table values are authoritative for the envelope."
                + _scale_note)
            for e in _spec:
                if e["unit"] == "thread":
                    issues.append(
                        f"Threaded mounting hole M{e['value']:g}: hole "
                        "count, position and depth are not dimensioned "
                        "in the spec table or raster view — confirm "
                        "before modeling; envelope/bore/flats only "
                        "are determined.")
            _sheet_text = " ".join(str(w[4]) for w in words).lower()
            if "two-piece" in _sheet_text or "two piece" in _sheet_text:
                issues.append(
                    "Two-piece/clamp construction: split line and "
                    "clamp-screw geometry are not determined by the "
                    "spec table — confirm before modeling as a "
                    "single solid.")
        _variant = _parse_raster_variant_table(words, unit_used)
        if _variant and _iso is not None:
            raster_variant_table = _variant
            if _variant.get("unit_proven") \
                    and unit_used == _variant["unit"] and unit_assumed:
                unit_assumed = False
                units_explicit = True
                issues = [m for m in issues
                          if not m.startswith("Units assumed")]
            _letters = _variant["letters"]
            _rows_txt = "; ".join(
                f"{v['id']}"
                + (f" ({v['size_label']})" if v.get("size_label")
                   else "")
                + ": " + " x ".join(
                    f"{letter}={v['values'][letter]:g}"
                    for letter in _letters)
                + f" {_variant['unit']} (envelope "
                + " x ".join(f"{x:g}" for x in v["envelope_mm"])
                + " mm)"
                for v in _variant["variants"])
            _hole_n = len(_iso.get("raster_hole_ink_candidates")
                          or [])
            _hole_note = (
                f" Hole pattern visible in the raster isometric "
                f"view ({_hole_n} hole-ink candidate(s) inside the "
                "body outline) is undimensioned: no hole diameter, "
                "count confirmation, or position dimensions on the "
                "sheet — envelope only is determined per variant."
                if _hole_n else
                " Hole pattern in the raster isometric view is "
                "undimensioned: no hole diameter or position "
                "dimensions on the sheet — envelope only is "
                "determined per variant.")
            if symbol_values and all(
                    letter in symbol_values for letter in _letters):
                _factor = 25.4 if _variant["unit"] == "in" else 1.0
                for letter in _letters:
                    _val = float(symbol_values[letter])
                    linear_dims.append({
                        "raw_text": f"{letter} = {_val:g} "
                                    f"{_variant['unit']}",
                        "bbox": _variant["bbox"],
                        "value_raw": _val,
                        "value_mm": round(_val * _factor, 4),
                        "axis": "V" if letter == _letters[0] else "H",
                        "view_type": "isometric",
                        "measured_span_pt": None,
                        "extension_traced": False,
                        "source": "raster_variant_table",
                        "symbol": letter,
                    })
                issues.append(
                    "Variant envelope bound from raster isometric "
                    "dimension letters "
                    + "/".join(_letters) + ": " + _rows_txt + "."
                    + _hole_note)
            else:
                issues.append(
                    "Variant table keyed to raster isometric "
                    "dimension letters " + "/".join(_letters) + ": "
                    + _rows_txt + ". Select a variant to bind the "
                    "envelope." + _hole_note)
    return {
        "linear_dims": linear_dims,
        "leader_callouts": leader_callouts,
        "mm_per_pt": round(mm_per_pt, 6) if mm_per_pt is not None else None,
        "per_view_scale": per_view_scale,
        "primary_view_type": primary_view_type,
        "scale_residual_rel": scale_residual_rel,
        "scale_calibrated": scale_calibrated,
        "scale_basis": scale_basis,
        "dual_unit_calibration": dual_unit_calibration,
        "scale_annotations": scale_annotations,
        "detail_scale_evidence": [
            {**a,
             "sheet_ratio": next(
                 (x["ratio"] for x in scale_annotations
                  if x.get("kind") == "sheet"), None),
             "relative_factor": (
                 a["ratio"] / next(
                     (x["ratio"] for x in scale_annotations
                      if x.get("kind") == "sheet"), a["ratio"]))}
            for a in scale_annotations if a.get("kind") != "sheet"],
        "scale_consensus": (
            {"mm_per_pt": round(_consensus["scale"], 6),
             "n_independent": _consensus["n_independent"],
             "n_inliers": len(_consensus["inliers"]),
             "residual_rel": round(_consensus["residual_rel"], 6)}
            if usable_dims and _consensus is not None else None),
        "unit_used": unit_used,
        "unit_explicit": units_explicit,
        "unit_assumed": unit_assumed,
        "issues": issues,
        "glyph_labels": glyph_labels,
        "thickness_evidence": thickness_evidence,
        "raster_spec_table": raster_spec_table,
        "raster_variant_table": raster_variant_table,
        "dual_bound_callouts": dual_bound_callouts,
        # Unmatched dual pairs: with >=2 of them, return the two original
        # tokens so downstream classification keeps its dual-sheet
        # evidence (bare singles whose partner was consumed still bind);
        # a lone pair returns as one bracketed dual string. Limit pairs
        # return as two tokens (classifier binds stacked limits).
        "remaining_callouts": _remaining_callouts(callouts, consumed_idxs),
        # Fastener specs scanned from merged callout lines: pin
        # diameter x length sets and screw/thread designations
        # (depth stays a named blocker, never guessed).
        "pin_specs": [spec for spec in (
            parse_pin_spec(c.get("text"), primary_unit=unit_used)
            for c in callouts) if spec],
        "screw_thread_specs": [spec for spec in (
            parse_screw_thread_spec(c.get("text"))
            for c in callouts) if spec],
    }


# ---------------------------------------------------------------------------
# Phase 15 round 6 (worker S): pin / screw fastener specs.
#
# '6 MM DIA. X 5/16 LG. TARGET' is a pin set (diameter x length),
# not a dimension fragment: the length unit follows the sheet
# primary unit for a bare fraction, and the role word (TARGET)
# names what the pins are.  '3/8-24UNF-2B Socket Head Cap Screw'
# is a screw + internal-thread class: major/pitch are determined,
# thread depth/axial extent is not in the callout and stays a
# precise blocker (never guessed from the screw name).
# ---------------------------------------------------------------------------

_PIN_SPEC_RE = re.compile(
    r"(\d+(?:[.,]\d+)?|\.\d+)\s*(mm|in\.?|inch(?:es)?|\")\s*dia\.?\s*"
    r"[x×]\s*(\d+\s*/\s*\d+|\d+(?:[.,]\d+)?|\.\d+)\s*"
    r"(lg\.?|long|length|mm|in\.?|inch(?:es)?|\")?"
    r"(?:\s+(target|pin|dowel|plug|insert)s?)?",
    re.IGNORECASE)
_SCREW_THREAD_RE = re.compile(
    r"(\d+)\s*/\s*(\d+)\s*-\s*(\d+)\s*(UNC|UNF|UNEF|NPT|NPS)?"
    r"(?:\s*-\s*(\d[AB]))?"
    r"(?:\s+(socket\s+head\s+cap\s+screw|cap\s+screw|set\s+screw|"
    r"shoulder\s+screw|screw|bolt))?",
    re.IGNORECASE)


def _spec_value_mm(raw: str, unit: Optional[str],
                   primary_unit: Optional[str]) -> Optional[float]:
    raw = raw.replace(" ", "")
    if "/" in raw:
        num, den = raw.split("/", 1)
        val = float(num) / float(den)
    else:
        val = _to_float(raw)
    unit = _norm_unit(unit) if unit else None
    if unit is None:
        unit = primary_unit if primary_unit in ("mm", "in") else None
    if unit == "mm":
        return round(val, 4)
    if unit == "in":
        return round(val * 25.4, 4)
    return None


def parse_pin_spec(text: Any,
                   primary_unit: Optional[str] = None
                   ) -> Optional[Dict[str, Any]]:
    """'6 MM DIA. X 5/16 LG. TARGET' -> pin diameter/length/role."""
    m = _PIN_SPEC_RE.search(str(text or ""))
    if not m:
        return None
    dia_mm = _spec_value_mm(m.group(1), m.group(2), primary_unit)
    len_unit = m.group(4)
    if len_unit and len_unit.lower().rstrip(".") in (
            "lg", "long", "length"):
        len_unit = None  # length word, not a unit: sheet unit governs
    len_mm = _spec_value_mm(m.group(3), len_unit, primary_unit)
    if dia_mm is None:
        return None
    return {"kind": "pin_spec", "text": str(text),
            "diameter_mm": dia_mm, "length_mm": len_mm,
            "role": (m.group(5).lower() if m.group(5) else None),
            "depth_determined": len_mm is not None}


def parse_screw_thread_spec(text: Any) -> Optional[Dict[str, Any]]:
    """'3/8-24UNF-2B Socket Head Cap Screw' -> thread + screw spec.

    Major diameter and pitch are exact from the designation; the
    2B class denotes an internal thread.  No depth/length is in
    the callout: ``depth_mm`` stays None with a named blocker.
    """
    m = _SCREW_THREAD_RE.search(str(text or ""))
    if not m:
        return None
    major_mm = int(m.group(1)) / int(m.group(2)) * 25.4
    tpi = int(m.group(3))
    series = (m.group(4) or "").upper() or None
    tclass = (m.group(5) or "").upper() or None
    head = (re.sub(r"\s+", " ", m.group(6).lower())
            if m.group(6) else None)
    designation = f"{m.group(1)}/{m.group(2)}-{tpi}" \
        + (series or "") + (f"-{tclass}" if tclass else "")
    return {"kind": "screw_thread_spec", "text": str(text),
            "designation": designation,
            "major_mm": round(major_mm, 4),
            "pitch_mm": round(25.4 / tpi, 4),
            "tpi": tpi, "series": series,
            "thread_class": tclass,
            "internal": bool(tclass and tclass.endswith("B")),
            "head": head,
            "depth_mm": None,
            "blocker": (
                f"thread depth/axial extent of '{designation}'"
                + (f" ({head})" if head else "")
                + " is not dimensioned in the callout — confirm "
                "depth (or THRU) and screw length before VERIFIED")}
