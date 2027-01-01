"""Phase 22 — generic geometry-assignment layer.

Three evidence-only helpers, shared by the classifier, the vector
reconstructor and the turned-shaft binder.  Nothing here invents a
dimension: every helper either proves a token is sheet furniture
(frame grid), proves a set of bare numbers is an ordinate datum
chain (label coordinate affine in value, datum 0 present), or
scores diameter-to-step assignments with an ambiguity margin so a
symmetric tie that changes the modeled geometry asks instead of
guessing, while a tie between identical diameters (same modeled
geometry either way) is not false ambiguity.

Also: view-pairing / profile-closure measurement used to decide
whether a segmentation change actually helps (measure first, keep
only on improvement).
"""
from __future__ import annotations

import itertools
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

_BARE_NUM = re.compile(r"^(\d+(?:\.\d+)?|\.\d+)$")
_FRAME_INT = re.compile(r"^([1-9]|1[0-2])$")
_FRAME_LETTER = re.compile(r"^[A-H]$")


def _word_parts(w: Any) -> Optional[Tuple[float, float, float, float, str]]:
    try:
        if isinstance(w, dict):
            bb = w.get("bbox") or []
            if len(bb) >= 4:
                return (float(bb[0]), float(bb[1]), float(bb[2]),
                        float(bb[3]), str(w.get("text") or "").strip())
            return None
        return (float(w[0]), float(w[1]), float(w[2]), float(w[3]),
                str(w[4]).strip())
    except (TypeError, ValueError, IndexError):
        return None


def frame_grid_indexes(words: Sequence[Any]) -> Dict[int, str]:
    """Indexes of drawing-frame zone labels (1..8 top/bottom, A..F
    left/right) in a word list.

    Evidence required, all of it: the token is a small integer or a
    single letter A-H; it sits in the outer 5% band of the text
    extent on one edge; an identical token mirrors it on the
    opposite edge at (nearly) the same along-edge coordinate; and
    at least three distinct such labels share the edge (a zone
    sequence, not a lone dimension that happens to repeat).
    A real dimension label inside the drawing area, or a repeated
    value without the mirrored sequence, is never claimed.
    """
    parsed = [_word_parts(w) for w in words or []]
    boxes = [p for p in parsed if p is not None]
    if len(boxes) < 6:
        return {}
    x0 = min(p[0] for p in boxes); x1 = max(p[2] for p in boxes)
    y0 = min(p[1] for p in boxes); y1 = max(p[3] for p in boxes)
    wdt = max(x1 - x0, 1.0); hgt = max(y1 - y0, 1.0)
    out: Dict[int, str] = {}
    # Horizontal edges: integer zone numbers along top/bottom.
    for pattern, edge in ((_FRAME_INT, "h"), (_FRAME_LETTER, "v")):
        cand = []
        for i, p in enumerate(parsed):
            if p is None or not pattern.match(p[4]):
                continue
            cx, cy = 0.5 * (p[0] + p[2]), 0.5 * (p[1] + p[3])
            if edge == "h":
                side = ("top" if cy - y0 <= 0.05 * hgt else
                        "bottom" if y1 - cy <= 0.05 * hgt else None)
                along = cx
            else:
                side = ("left" if cx - x0 <= 0.05 * wdt else
                        "right" if x1 - cx <= 0.05 * wdt else None)
                along = cy
            if side:
                cand.append({"i": i, "text": p[4], "side": side,
                             "along": along})
        sides: Dict[str, List[Dict[str, Any]]] = {}
        for c in cand:
            sides.setdefault(c["side"], []).append(c)
        opp = {"top": "bottom", "bottom": "top",
               "left": "right", "right": "left"}
        tol = 0.02 * (wdt if edge == "h" else hgt)
        for side, items in sides.items():
            distinct = {c["text"] for c in items}
            mirror = sides.get(opp[side]) or []
            if len(distinct) < 3 or len({c["text"] for c in mirror}) < 3:
                continue
            for c in items:
                if any(m["text"] == c["text"]
                       and abs(m["along"] - c["along"]) <= tol
                       for m in mirror):
                    out[c["i"]] = (
                        f"Drawing-frame zone label '{c['text']}' "
                        f"({side} edge, mirrored on the "
                        f"{opp[side]} edge in a "
                        f"{len(distinct)}-label zone sequence); "
                        f"sheet furniture, never a dimension.")
    return out


def _affine_inliers(items: List[Dict[str, Any]], coord: str,
                    min_values: int = 5,
                    ) -> Optional[Dict[str, Any]]:
    """Robust coord = a + b*value fit; inliers or None.

    Seeded by the datum (value 0) and the farthest label, so one
    stray label sharing the row (a keyway width printed on the
    ordinate baseline) is an outlier, not a veto.
    """
    datum = next((g for g in items if g["value"] == 0.0), None)
    if datum is None or len(items) < min_values:
        return None
    far = max(items, key=lambda g: abs(g[coord] - datum[coord]))
    if far["value"] <= 0 or abs(far[coord] - datum[coord]) < 40.0:
        return None
    b = (far[coord] - datum[coord]) / far["value"]
    a = datum[coord]
    span = abs(far[coord] - datum[coord])
    tol = max(2.5, 0.012 * span)
    inliers = [g for g in items
               if abs(g[coord] - (a + b * g["value"])) <= tol]
    values = sorted({g["value"] for g in inliers})
    if len(values) < min_values or values[0] != 0.0 \
            or values[-1] != far["value"]:
        return None
    if len(inliers) < 0.6 * len(items):
        return None
    # Least-squares refine on inliers; residual must stay tight
    # (label centres sit on their tick within printed rounding).
    n = len(inliers)
    sv = sum(g["value"] for g in inliers)
    sc = sum(g[coord] for g in inliers)
    svv = sum(g["value"] ** 2 for g in inliers)
    svc = sum(g["value"] * g[coord] for g in inliers)
    den = n * svv - sv * sv
    if abs(den) < 1e-9:
        return None
    b2 = (n * svc - sv * sc) / den
    a2 = (sc - b2 * sv) / n
    resid = max(abs(g[coord] - (a2 + b2 * g["value"]))
                for g in inliers)
    if resid > max(3.0, 0.015 * span):
        return None
    return {"a": a2, "b": b2, "inliers": inliers,
            "residual_pt": resid, "values": values}


def detect_ordinate_chains(words: Sequence[Any],
                           excluded_boxes: Optional[Sequence[Any]] = None,
                           ) -> List[Dict[str, Any]]:
    """Ordinate (datum-coordinate) dimension chains from sheet words.

    A chain is a row (H) or column (V) of >=5 bare numeric labels
    including a 0 datum whose label coordinate is affine in value
    (the defining geometry of ordinate dimensioning).  Secondary
    rows/columns sharing the same datum origin and scale (the
    opposite side of the same view, keyway/groove positions) merge
    into the primary chain: their values are positions from the
    same datum.  Table columns fail: no 0 datum with affine
    spacing at drawing scale.  Frame-grid labels are excluded
    first so zone numbers can never seed a chain.
    """
    frame = frame_grid_indexes(words)
    labels = []
    for i, w in enumerate(words or []):
        if i in frame:
            continue
        p = _word_parts(w)
        if p is None or not _BARE_NUM.match(p[4]):
            continue
        cx, cy = 0.5 * (p[0] + p[2]), 0.5 * (p[1] + p[3])
        inside = False
        for b in excluded_boxes or []:
            bb = b.get("bbox") if isinstance(b, dict) else b
            if bb and len(bb) >= 4 and bb[0] <= cx <= bb[2] \
                    and bb[1] <= cy <= bb[3]:
                inside = True
                break
        if inside:
            continue
        labels.append({"text": p[4], "value": float(p[4]),
                       "bbox": [p[0], p[1], p[2], p[3]],
                       "cx": cx, "cy": cy, "index": i})
    chains: List[Dict[str, Any]] = []
    for axis, row_key, coord in (("H", "cy", "cx"), ("V", "cx", "cy")):
        groups: Dict[int, List[Dict[str, Any]]] = {}
        for lab in labels:
            # Row/column membership by centre, tolerant of the
            # taller datum label ('0' often sits a few pt off).
            key = round(lab[row_key] / 6.0)
            groups.setdefault(key, []).append(lab)
        # Merge adjacent buckets that are really one row.
        merged_groups: List[List[Dict[str, Any]]] = []
        for key in sorted(groups):
            grp = groups[key]
            if merged_groups and abs(
                    sum(g[row_key] for g in grp) / len(grp)
                    - sum(g[row_key] for g in merged_groups[-1])
                    / len(merged_groups[-1])) <= 6.0:
                merged_groups[-1].extend(grp)
            else:
                merged_groups.append(list(grp))
        for grp in merged_groups:
            fit = _affine_inliers(grp, coord)
            if fit is None:
                continue
            chains.append({
                "axis": axis, "datum_coord_pt": fit["a"],
                "pt_per_unit": fit["b"],
                "residual_pt": round(fit["residual_pt"], 3),
                "positions": [
                    {"value": g["value"], "text": g["text"],
                     "bbox": g["bbox"], "index": g["index"]}
                    for g in sorted(fit["inliers"],
                                    key=lambda g: g["value"])],
            })
    # Secondary chains: a perpendicular ordinate column/row with
    # only 4 labels (radial positions 0/11/19/30) is still proven
    # when its affine scale matches a primary chain's drawing
    # scale within 3% -- table columns do not share the drawing
    # scale by coincidence.
    if chains:
        primary_scales = [abs(c["pt_per_unit"]) for c in chains]
        claimed_idx = {p["index"] for c in chains
                       for p in c["positions"]}
        for axis, row_key, coord in (("H", "cy", "cx"),
                                     ("V", "cx", "cy")):
            groups = {}
            for lab in labels:
                if lab["index"] in claimed_idx:
                    continue
                key = round(lab[row_key] / 6.0)
                groups.setdefault(key, []).append(lab)
            # Merge adjacent buckets (rotated labels centre a few
            # pt off the column: '16.5' beside '20'/'0').
            merged = []
            for key in sorted(groups):
                grp = groups[key]
                if merged and abs(
                        sum(g[row_key] for g in grp) / len(grp)
                        - sum(g[row_key] for g in merged[-1])
                        / len(merged[-1])) <= 8.0:
                    merged[-1].extend(grp)
                else:
                    merged.append(list(grp))
            groups = {i: g for i, g in enumerate(merged)}
            # Split a column/row into view regions by large
            # coordinate gaps (two views share one label column).
            split_groups = []
            def _split(grp):
                grp = sorted(grp, key=lambda g: g[coord])
                if len(grp) < 6:
                    return [grp]
                gaps = [(grp[i + 1][coord] - grp[i][coord], i)
                        for i in range(len(grp) - 1)]
                gap, i = max(gaps)
                if gap <= 100.0:
                    return [grp]
                return _split(grp[:i + 1]) + _split(grp[i + 1:])
            for grp in groups.values():
                split_groups.extend(_split(grp))
            for grp in sorted(split_groups, key=len, reverse=True):
                # 4 labels, or 3 when the chain spans the same
                # envelope as a primary chain (opposite view of
                # the same part: 0 / keyway-floor / OD).
                _min = 4
                if len(grp) == 3 and any(
                        abs(max(g["value"] for g in grp)
                            - max(p["value"] for p in c["positions"]))
                        <= 0.1 for c in chains):
                    _min = 3
                if len(grp) < _min:
                    continue
                fit = _affine_inliers(grp, coord, min_values=_min)
                if fit is None:
                    continue
                if not any(abs(abs(fit["b"]) - ps) <= 0.03 * ps
                           for ps in primary_scales):
                    continue
                chains.append({
                    "axis": axis, "datum_coord_pt": fit["a"],
                    "pt_per_unit": fit["b"],
                    "residual_pt": round(fit["residual_pt"], 3),
                    "positions": [
                        {"value": g["value"], "text": g["text"],
                         "bbox": g["bbox"], "index": g["index"]}
                        for g in sorted(fit["inliers"],
                                        key=lambda g: g["value"])],
                })
                claimed_idx.update(g["index"]
                                   for g in fit["inliers"])
    # Merge secondary labels: any bare label (not already in a
    # chain) whose coordinate matches a chain's datum+scale within
    # tolerance and which lies in a row/column parallel to the
    # chain is another position from the same datum.  Require the
    # value to be new or duplicated at a different row position;
    # a lone coincidental match (one label) is not merged -- at
    # least two secondary labels must agree with the chain, or the
    # label duplicates an existing position on the opposite side.
    claimed = {p["index"] for c in chains for p in c["positions"]}
    for chain in chains:
        coord = "cx" if chain["axis"] == "H" else "cy"
        row_key = "cy" if chain["axis"] == "H" else "cx"
        primary_rows = [0.5 * (p["bbox"][1] + p["bbox"][3])
                        if chain["axis"] == "H"
                        else 0.5 * (p["bbox"][0] + p["bbox"][2])
                        for p in chain["positions"]]
        secondary = []
        for lab in labels:
            if lab["index"] in claimed or lab["value"] <= 0:
                continue
            pred = chain["datum_coord_pt"] \
                + chain["pt_per_unit"] * lab["value"]
            if abs(lab[coord] - pred) > max(3.0, 0.02 * abs(
                    chain["pt_per_unit"]) * max(lab["value"], 1.0)):
                continue
            # Not on the primary row itself (that was an outlier
            # there for a reason) -- a parallel row/column.
            if any(abs(lab[row_key] - r) <= 6.0
                   for r in primary_rows):
                continue
            secondary.append(lab)
        if len(secondary) >= 2:
            for lab in secondary:
                chain["positions"].append(
                    {"value": lab["value"], "text": lab["text"],
                     "bbox": lab["bbox"], "index": lab["index"],
                     "secondary": True})
                claimed.add(lab["index"])
            chain["positions"].sort(key=lambda p: p["value"])
    # Dedupe chains that are the same datum/scale/axis (two rows
    # both fitting): keep the one with more positions.
    chains.sort(key=lambda c: -len(c["positions"]))
    kept: List[Dict[str, Any]] = []
    for c in chains:
        dup = any(k["axis"] == c["axis"]
                  and abs(k["datum_coord_pt"] - c["datum_coord_pt"]) <= 4.0
                  and abs(k["pt_per_unit"] - c["pt_per_unit"])
                  <= 0.02 * abs(k["pt_per_unit"]) for k in kept)
        if not dup:
            kept.append(c)
    return kept


def assign_diameters_to_steps(
        spans: Sequence[Dict[str, Any]],
        dias: Sequence[Dict[str, Any]],
        match_tol_mm: float = 1.6,
        margin_mm: float = 0.5,
) -> Dict[str, Any]:
    """Score every diameter-callout -> measured-step assignment.

    spans: [{dia_mm, lo_mm, hi_mm}...] in axial order.
    dias:  [{value, raw_text}...] confident diameter callouts.
    Cost of an assignment is the sum of |callout - measured| over
    steps (each callout used at most once; surplus callouts are
    reported, never silently dropped).  The best assignment binds
    only when it beats the best *geometrically distinct* rival by
    >= margin_mm; swapping two identical diameters is the same
    geometry and never counts as ambiguity (symmetric shaft ends),
    while a rival that would model a different step diameter
    within the margin is a precise question, never a guess.
    """
    spans = list(spans or [])
    dias = list(dias or [])
    if not spans or len(dias) < len(spans):
        return {"status": "insufficient",
                "question": "Fewer diameter callouts than measured "
                            "steps; what diameter is each step?",
                "unconsumed": [d.get("raw_text") for d in dias]}
    best = None       # (cost, perm, modeled tuple)
    rival = None      # best cost with different modeled geometry
    for perm in itertools.permutations(range(len(dias)), len(spans)):
        deltas = [abs(float(dias[perm[i]]["value"])
                      - float(spans[i]["dia_mm"]))
                  for i in range(len(spans))]
        if any(d > match_tol_mm for d in deltas):
            continue
        cost = sum(deltas)
        modeled = tuple(round(float(dias[perm[i]]["value"]), 3)
                        for i in range(len(spans)))
        if best is None or cost < best[0] - 1e-9:
            if best is not None and best[2] != modeled:
                rival = best if rival is None or best[0] < rival[0] \
                    else rival
            best = (cost, perm, modeled)
        elif modeled != best[2] and (rival is None or cost < rival[0]):
            rival = (cost, perm, modeled)
    if best is None:
        return {"status": "no_match",
                "question": "No diameter callout assignment fits the "
                            "measured step walls within tolerance; "
                            "which diameter belongs to which step?",
                "unconsumed": [d.get("raw_text") for d in dias]}
    cost, perm, modeled = best
    margin = (rival[0] - cost) if rival is not None else None
    surplus = [dias[i]["raw_text"] for i in range(len(dias))
               if i not in perm]
    result = {
        "status": "bound",
        "assignment": [
            {"step": i + 1, "raw_text": dias[perm[i]]["raw_text"],
             "value_mm": float(dias[perm[i]]["value"]),
             "measured_mm": round(float(spans[i]["dia_mm"]), 3),
             "delta_mm": round(abs(float(dias[perm[i]]["value"])
                                   - float(spans[i]["dia_mm"])), 3)}
            for i in range(len(spans))],
        "cost_mm": round(cost, 4),
        "margin_mm": (round(margin, 4) if margin is not None
                      else None),
        "surplus": surplus,
    }
    if margin is not None and margin < margin_mm:
        result["status"] = "ambiguous"
        result["question"] = (
            "Diameter callouts fit the measured steps two ways "
            f"that model different geometry (assignment cost "
            f"{cost:.2f} mm vs rival {rival[0]:.2f} mm, margin "
            f"{margin:.2f} mm < {margin_mm:g} mm); which diameter "
            f"belongs to which step?")
        result["unconsumed"] = [dias[i]["raw_text"] for i in perm]
    return result


def view_pairing_score(views: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Projection-consistency score for segmented views.

    Orthographic truth: front/top share width and x-extent,
    front/side share height and y-extent (within segmentation
    tolerance).  Returns per-pair shared-extent agreement so a
    segmentation change can be measured before/after on the same
    sheets instead of asserted.
    """
    by_type: Dict[str, Dict[str, Any]] = {}
    for v in views or []:
        vt = str(v.get("view_type") or "")
        if vt in ("front", "top", "side", "section") \
                and vt not in by_type:
            by_type[vt] = v
    pairs = []
    for a, b, axis in (("front", "top", "w"), ("front", "side", "h"),
                       ("section", "top", "w"), ("section", "side", "h")):
        if a in by_type and b in by_type:
            va = float(by_type[a].get(axis) or 0.0)
            vb = float(by_type[b].get(axis) or 0.0)
            rel = abs(va - vb) / max(va, vb, 1.0)
            pairs.append({"pair": f"{a}-{b}", "axis": axis,
                          "rel_diff": round(rel, 4),
                          "agree": rel <= 0.08})
    return {"views": sorted(by_type), "pairs": pairs,
            "agreeing": sum(1 for p in pairs if p["agree"]),
            "total": len(pairs)}


def profile_closure_metrics(missing_info: Sequence[str],
                            verdict: Optional[str]) -> Dict[str, Any]:
    """Classify one page's blockers for before/after measurement."""
    text = " \n".join(str(m) for m in missing_info or [])
    return {
        "verdict": verdict,
        "profile_not_closed": bool(re.search(
            r"profile could not be closed|profile not determined|"
            r"stepped/bent profile", text, re.IGNORECASE)),
        "view_pairing": bool(re.search(
            r"view pairing|views have likely collapsed|"
            r"only 1 view detected|differ by \d+% — check view",
            text, re.IGNORECASE)),
        "scale": bool(re.search(
            r"scale calibration residual|scale outlier",
            text, re.IGNORECASE)),
        "unclassified": bool(re.search(
            r"unclassified annotation", text, re.IGNORECASE)),
        "blockers": len(missing_info or []),
    }
