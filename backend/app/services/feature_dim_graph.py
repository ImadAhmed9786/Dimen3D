"""Structured Feature-to-Dimension Association & Feature-Level Verification Engine.

Every extracted engineering dimension is explicitly linked to its intended geometric feature
(outer_envelope, revolved_step, central_bore, through_hole, blind_hole, counterbore, slot,
pocket, step, mounting_base, rib, fillet, chamfer) BEFORE CAD reconstruction — never merely
checked against "any matching number anywhere on the solid."

Zero hardcoded component dimensions or benchmark lookup tables.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _to_mm(val: float, unit: str = "mm") -> float:
    return float(val) * 25.4 if str(unit).lower() == "in" else float(val)


def _norm_role(label: str, kind: str) -> str:
    label_low = (label or "").lower()
    kind_low = (kind or "").lower()
    txt = f"{label_low} {kind_low}"
    if any(k in txt for k in ("overall width", "total width", "base width", "width")):
        return "width"
    if any(k in txt for k in ("overall height", "total height", "height")):
        return "height"
    # Check raw label BEFORE kind so OCR kind='wall_thickness' never overrides plate 'THICKNESS'
    # and 'POCKET DEPTH' never gets poisoned by kind='hole_depth'.
    if "wall" in label_low:
        return "wall_thickness"
    if any(k in label_low for k in ("pocket", "recess")) and any(k in txt for k in ("depth", "dp", "deep", "thickness", "thk")):
        return "pocket_depth"
    if any(k in label_low for k in ("hole", "blind", "bore")) and any(k in txt for k in ("depth", "dp", "deep")):
        return "hole_depth"
    if any(k in label_low for k in ("thickness", "thk", "plate thick")):
        return "thickness"
    # A thread callout carrying a depth ('M10x1.5 DEEP 15', kind
    # 'thread') is a thread dimension with a depth parameter, never
    # a plate thickness.
    if "thread" in txt or kind_low == "thread":
        return "thread"
    if any(k in txt for k in ("depth", "dp")):
        if "pocket" in txt or "recess" in txt:
            return "pocket_depth"
        if "hole" in txt or "blind" in txt or "bore" in txt:
            return "hole_depth"
        if "wall" in txt:
            return "wall_thickness"
        return "thickness"
    if "wall" in txt or kind_low == "wall_thickness":
        return "wall_thickness"
    if any(k in txt for k in ("thickness", "thk", "plate thick")):
        return "thickness"
    if any(k in txt for k in ("pcd", "p.c.d", "b.c.d", "bolt circle",
                              "pitch circle", "pitch diameter",
                              "spacing")):
        return "hole_spacing"
    if any(k in txt for k in ("bore", "inner", "id ", "i.d")):
        return "inner_diameter"
    if any(k in txt for k in ("outer", "od ", "o.d", "flange od", "major", "shell od")):
        return "outer_diameter"
    if any(k in txt for k in ("cbore", "counterbore")):
        return "counterbore_diameter"
    if any(k in txt for k in ("slot length", "slot_length")):
        return "slot_length"
    if any(k in txt for k in ("slot width", "slot_width")):
        return "slot_width"
    if any(k in txt for k in ("step length", "shoulder")):
        return "step_length"
    if any(k in txt for k in ("step height",)):
        return "step_height"
    if any(k in txt for k in ("fillet", "rad")) or kind in ("fillet_radius", "radius"):
        return "fillet_radius"
    if any(k in txt for k in ("chamfer",)) or kind == "chamfer":
        return "chamfer"
    if any(k in txt for k in ("thread",)) or kind == "thread":
        return "thread"
    if kind == "diameter" or "dia" in txt or "ø" in txt or "∅" in txt:
        return "diameter"
    if any(k in txt for k in ("overall length", "total length", "length", "len")):
        return "length"
    return kind or "unknown"


# Documented feature-to-dimension matching thresholds (lower score = better match).
# Score = relative numeric error |candidate - callout| / max(candidate, callout, 1.0)
#       + optional spatial proximity penalty in [0.0, 0.5].
# Any best score > MATCH_SCORE_THRESHOLD, or any tie within AMBIGUITY_MARGIN between the top two
# candidates, leaves the dimension UNASSIGNED with its candidate list -> NEEDS CLARIFICATION.
MATCH_SCORE_THRESHOLD = 0.25
AMBIGUITY_MARGIN = 0.05


def _make_dim_link(
    dim: Dict[str, Any],
    role: str,
    explicit: bool = True,
    note: str = "",
    match_score: Optional[float] = None,
    candidates: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    link: Dict[str, Any] = {
        "dim_id": str(dim.get("id") or ""),
        "role": role,
        "value_mm": round(_to_mm(float(dim.get("value", 0.0)), dim.get("unit", "mm")), 4),
        "tolerance": dim.get("tolerance"),
        "raw_text": str(dim.get("raw_text") or dim.get("label") or ""),
        "source": str(dim.get("source") or ("explicit_vector" if explicit else "geometry_measured")),
        "explicit": bool(explicit),
        "confidence": round(float(dim.get("confidence", 0.85 if explicit else 0.5)), 2),
        "note": note,
    }
    if isinstance(dim.get("depth_mm"), (int, float)) \
            and float(dim["depth_mm"]) > 0:
        link["depth_mm"] = round(float(dim["depth_mm"]), 4)
    if dim.get("thru"):
        link["thru"] = True
    if match_score is not None:
        link["match_score"] = round(float(match_score), 4)
    if candidates:
        link["candidates"] = candidates
    return link


def _score_candidates(
    cands: List[Dict[str, Any]],
    val_mm: float,
    param_keys: Tuple[str, ...],
    dx: Any = None,
    dy: Any = None,
    double_keys: Tuple[str, ...] = ("r_out",),
) -> List[Tuple[float, float, Dict[str, Any]]]:
    """Return sorted list of (total_score, feature_val_mm, candidate_node). Lower score = better."""
    scored: List[Tuple[float, float, Dict[str, Any]]] = []
    for c in cands:
        cp = c.get("params", {}) or {}
        cv = 0.0
        for pk in param_keys:
            raw = cp.get(pk)
            if raw is not None and float(raw) > 0.0:
                cv = float(raw)
                break
        if cv <= 0.0:
            for dk in double_keys:
                raw = cp.get(dk)
                if raw is not None and float(raw) > 0.0:
                    cv = float(raw) * 2.0
                    break
        # Unpopulated feature parameter cannot be silently forced — score above threshold (0.60)
        dv = abs(cv - val_mm) / max(val_mm, cv, 1.0) if cv > 0.0 else 0.60
        dist_pen = 0.0
        if dx is not None and dy is not None and c.get("view_xy") is not None:
            vx, vy = c["view_xy"]
            dist_pen = min(0.5, math.hypot(float(dx) - float(vx), float(dy) - float(vy)) / 200.0)
        scored.append((dv + dist_pen, cv, c))
    scored.sort(key=lambda t: t[0])
    return scored


def _envelope_round_diameter(params: Dict[str, Any]) -> Optional[float]:
    """Outer diameter of a round-profile envelope, or None.

    Evidence, never a guess: an explicit diameter parameter, or two
    profile extents that agree (a round face spans the same length
    and width) together with a tessellated boundary -- many interior
    polygon levels on both profile axes.  A square plate has equal
    extents but (near-)zero interior levels, so it never qualifies;
    a rectangular plate fails the equal-extent test.
    """
    for key in ("outer_diameter_mm", "diameter_mm"):
        raw = params.get(key)
        if isinstance(raw, (int, float)) and float(raw) > 0:
            return float(raw)
    extents = []
    for key in ("length_mm", "width_mm", "height_mm"):
        raw = params.get(key)
        if isinstance(raw, (int, float)) and float(raw) > 0:
            extents.append(float(raw))
    if len(extents) < 2:
        return None
    levels: Dict[str, int] = {}
    for key in params:
        m = re.fullmatch(r"([xyuv])_level_\d+_mm", str(key))
        if m:
            levels[m.group(1)] = levels.get(m.group(1), 0) + 1
    if len(levels) < 2 or min(levels.values()) < 6:
        return None
    best: Optional[float] = None
    for i in range(len(extents)):
        for j in range(i + 1, len(extents)):
            mean = 0.5 * (extents[i] + extents[j])
            if abs(extents[i] - extents[j]) <= max(0.6, 0.01 * mean):
                if best is None or mean > best:
                    best = mean
    return best


def _derive_pitch_circles(
        feat_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Bolt/pitch circles proven by modeled hole centres.

    Generic plate builders model the holes but emit no bolt_circle
    node, so a pitch leader the vector path already assigned (hole
    centres on a common circle) had no FDG candidate and blocked as
    low-confidence.  A pitch circle is derived only from >=3
    equal-diameter modeled holes whose centres lie on one circle
    (radius agreement within max(0.35 mm, 1%)) around the part
    centre or the hole-group centroid, with angular spread covering
    at least a half turn.  Existing bolt_circle nodes are not
    duplicated.
    """
    holes = []
    for f in feat_list:
        if f.get("feature_type") not in (
                "through_hole", "blind_hole", "counterbore",
                "central_bore"):
            continue
        dia = (f.get("params") or {}).get("diameter_mm")
        pos = f.get("position_mm") or []
        if isinstance(dia, (int, float)) and float(dia) > 0 \
                and len(pos) == 3:
            holes.append(f)
    if len(holes) < 3:
        return []
    # Pitch plane is perpendicular to the holes' dominant axis.
    axis_votes = [0, 0, 0]
    for f in holes:
        orient = f.get("orientation") or [0.0, 0.0, 1.0]
        if len(orient) == 3:
            axis_votes[int(max(range(3),
                               key=lambda i: abs(float(orient[i]))))] += 1
    axis = int(max(range(3), key=lambda i: axis_votes[i]))
    plane = [i for i in range(3) if i != axis]

    def _xy(f: Dict[str, Any]) -> Tuple[float, float]:
        pos = f["position_mm"]
        return float(pos[plane[0]]), float(pos[plane[1]])

    centres: List[Tuple[float, float]] = [(0.0, 0.0)]
    cx = sum(_xy(f)[0] for f in holes) / len(holes)
    cy = sum(_xy(f)[1] for f in holes) / len(holes)
    if math.hypot(cx, cy) > 0.35:
        centres.append((cx, cy))
    existing = []
    for f in feat_list:
        if f.get("feature_type") in ("bolt_circle", "hole_pattern"):
            for key in ("pcd_mm", "diameter_mm", "spacing_mm"):
                raw = (f.get("params") or {}).get(key)
                if isinstance(raw, (int, float)) and float(raw) > 0:
                    existing.append(float(raw))
                    break
    out: List[Dict[str, Any]] = []
    seen_groups = set()
    for centre in centres:
        radii = []
        for f in holes:
            x, y = _xy(f)
            radii.append((math.hypot(x - centre[0], y - centre[1]), f))
        radii.sort(key=lambda t: t[0])
        used = [False] * len(radii)
        for i, (r0, f0) in enumerate(radii):
            if used[i] or r0 <= max(1.0, float(
                    f0["params"]["diameter_mm"])):
                continue
            tol = max(0.35, 0.01 * r0)
            group = [(r, f) for r, f in radii if abs(r - r0) <= tol]
            if len(group) < 3:
                continue
            # Counterbores share the pitch centres at a larger
            # diameter: take the largest equal-diameter subgroup.
            by_dia = sorted(group, key=lambda t: float(
                t[1]["params"]["diameter_mm"]))
            subgroups: List[List[Tuple[float, Dict[str, Any]]]] = []
            for item in by_dia:
                dia = float(item[1]["params"]["diameter_mm"])
                if subgroups and dia - float(
                        subgroups[-1][0][1]["params"]
                        ["diameter_mm"]) <= 0.35:
                    subgroups[-1].append(item)
                else:
                    subgroups.append([item])
            group = max(subgroups, key=len)
            if len(group) < 3:
                continue
            dias = [float(f["params"]["diameter_mm"])
                    for _r, f in group]
            angs = sorted(
                math.degrees(math.atan2(_xy(f)[1] - centre[1],
                                        _xy(f)[0] - centre[0])) % 360.0
                for _r, f in group)
            gaps = [b - a for a, b in zip(angs, angs[1:])]
            gaps.append(angs[0] + 360.0 - angs[-1])
            if max(gaps) > 180.0:
                continue
            ids = tuple(sorted(str(f.get("id")) for _r, f in group))
            if ids in seen_groups:
                continue
            seen_groups.add(ids)
            for k, (_r, f) in enumerate(radii):
                if str(f.get("id")) in ids:
                    used[k] = True
            pcd = 2.0 * sum(r for r, _f in group) / len(group)
            if any(abs(pcd - e) <= 0.5 for e in existing):
                continue
            orient = [0.0, 0.0, 0.0]
            orient[axis] = 1.0
            pos = [0.0, 0.0, 0.0]
            pos[plane[0]], pos[plane[1]] = centre
            out.append({
                "id": f"bolt_circle_pcd_derived_{len(out) + 1}",
                "feature_type": "bolt_circle",
                "associated_dimensions": [],
                "position_mm": pos,
                "orientation": orient,
                "relationships": list(ids),
                "confidence": 0.9,
                "source_view": group[0][1].get("source_view", "front"),
                "explicit_or_inferred": "explicit",
                "params": {
                    "diameter_mm": round(pcd, 3),
                    "pcd_mm": round(pcd, 3),
                    "count": len(group),
                    "hole_diameter_mm": round(
                        sum(dias) / len(dias), 3),
                    "derived_from_hole_ids": list(ids),
                    "evidence": (
                        f"{len(group)} modeled hole centres on a "
                        f"common circle Ø{pcd:.3f} mm"),
                },
            })
    return out



def resolve_identical_hole_ambiguities(fdg: Dict[str, Any]) -> None:
    """Diameter callout matching multiple identical holes is not ambiguous.

    Applied inside build_feature_dim_graph so every caller/path gets
    it (not only the vector reconstructor).  Evidence gates: role is a
    diameter role; >=2 modeled holes/bores/counterbores in the graph
    have diameter within +/-0.1 mm of the callout; those identical
    features are the tied best candidates (within AMBIGUITY_MARGIN of
    the best score, thresholds unchanged); and a quantity prefix, when
    present, equals the number of identical modeled holes (counted in
    the graph, not in a truncated candidate list).  Anything else
    stays ambiguous/unassigned.
    """
    features = {f.get("id"): f for f in fdg.get("features") or []}
    resolved: List[str] = []
    kept_unassigned = []
    for dim in fdg.get("unassigned_dimensions") or []:
        cands = dim.get("candidates") or []
        value = dim.get("value_mm")
        qty_m = re.match(r"\s*\(?(\d+)\s*[xX×](?=[\sØø∅⌀\d])",
                         str(dim.get("raw_text") or ""))
        qty = int(qty_m.group(1)) if qty_m else None
        identical_ids: List[str] = []
        if isinstance(value, (int, float)) and dim.get("role") in (
                "diameter", "inner_diameter", "counterbore_diameter"):
            for fid, feat in features.items():
                ftype = str(feat.get("feature_type") or "")
                if not any(w in ftype for w in
                           ("hole", "bore", "counterbore")):
                    continue
                dia = (feat.get("params") or {}).get("diameter_mm")
                if isinstance(dia, (int, float)) \
                        and abs(float(dia) - float(value)) <= 0.1:
                    identical_ids.append(fid)
        cand_by_id = {c.get("feature_id"): c for c in cands}
        scores = [float(c["score"]) for c in cands
                  if isinstance(c.get("score"), (int, float))]
        tied = [
            fid for fid in identical_ids
            if fid in cand_by_id
            and (not isinstance(cand_by_id[fid].get("score"), (int, float))
                 or not scores
                 or float(cand_by_id[fid]["score"])
                 <= min(scores) + AMBIGUITY_MARGIN)
        ]
        # Every identical modeled hole must be a tied candidate; a
        # quantity prefix must equal the identical-hole count.
        identical = (
            len(identical_ids) >= 2
            and len(tied) == len(identical_ids)
            and (qty is None or qty == len(identical_ids))
        )
        if not identical:
            kept_unassigned.append(dim)
            continue
        for fid in identical_ids:
            feat = features.get(fid)
            if feat is not None:
                feat.setdefault("associated_dimensions", []).append({
                    "dim_id": dim.get("dim_id"),
                    "role": dim.get("role"),
                    "value_mm": value,
                    "raw_text": dim.get("raw_text"),
                    "source": dim.get("source"),
                    "explicit": dim.get("explicit", False),
                    "confidence": dim.get("confidence"),
                    "note": (f"Diameter callout matches "
                             f"{len(identical_ids)} identical holes "
                             f"Ø{float(value):g} mm — not ambiguous."),
                    "match_score": dim.get("match_score"),
                })
        resolved.append(
            f"Diameter {float(value):g} mm callout matches "
            f"{len(identical_ids)} identical holes "
            f"({', '.join(identical_ids)}) — resolved, not ambiguous.")
    if not resolved:
        return
    fdg["unassigned_dimensions"] = kept_unassigned
    resolved_values = []
    for note in resolved:
        m = re.search(r"Diameter (\S+) mm", note)
        if m:
            resolved_values.append(m.group(1))
    fdg["ambiguities"] = [
        a for a in fdg.get("ambiguities") or []
        if not (a.startswith("Ambiguous diameter")
                and any(f"diameter {v} mm" in a for v in resolved_values))
    ]
    fdg["resolved_ambiguities"] = list(
        fdg.get("resolved_ambiguities") or []) + resolved
    summary = fdg.get("summary") or {}
    summary["unassigned_dim_count"] = len(kept_unassigned)
    summary["ambiguity_count"] = len(fdg["ambiguities"])
    summary["explicit_associated_dim_count"] = sum(
        1 for f in fdg.get("features") or []
        for a in f.get("associated_dimensions") or [] if a.get("explicit"))
    fdg["summary"] = summary


def build_feature_dim_graph(
    features: List[Dict[str, Any]],
    extracted_dims: List[Dict[str, Any]],
    default_unit: str = "mm",
    views_present: Optional[List[str]] = None,
    ambiguities: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Associate extracted drawing dimensions to explicit structured CAD features.

    Returns a JSON-serializable feature-and-dimension graph storing per-feature:
      id, feature_type, associated_dimensions, position_mm, orientation,
      relationships, confidence, source_view, explicit_or_inferred, params.

    NO forced links (`len(cands) == 1` bypass removed): every non-envelope role is scored
    against `MATCH_SCORE_THRESHOLD` (0.25); weak or ambiguous matches stay unassigned with
    `candidates` and emit an entry in `ambiguities` -> NEEDS CLARIFICATION.
    """
    feat_list: List[Dict[str, Any]] = []
    for f in features:
        node = dict(f)
        node.setdefault("associated_dimensions", [])
        node.setdefault("position_mm", [0.0, 0.0, 0.0])
        node.setdefault("orientation", [0.0, 0.0, 1.0])
        node.setdefault("relationships", [])
        node.setdefault("confidence", 0.75)
        node.setdefault("source_view", "front")
        node.setdefault("explicit_or_inferred", "inferred")
        node.setdefault("params", {})
        feat_list.append(node)

    # Round-profile envelopes carry their outer diameter as a
    # parameter (equal extents + tessellated boundary levels), and
    # modeled hole centres prove pitch circles the builders did not
    # emit as nodes.  Both give diameter/pitch leaders the candidate
    # the vector path already assigned them to.
    for node in feat_list:
        if node.get("feature_type") in (
                "outer_envelope", "flange_profile", "revolved_body"):
            params = node.setdefault("params", {})
            if not isinstance(params.get("outer_diameter_mm"),
                              (int, float)):
                od = _envelope_round_diameter(params)
                if od is not None:
                    params["outer_diameter_mm"] = round(od, 3)
                    params["outer_diameter_evidence"] = (
                        "equal round-profile extents with "
                        "tessellated boundary levels")
    feat_list.extend(_derive_pitch_circles(feat_list))

    amb_list: List[str] = list(ambiguities or [])
    unassigned_dims: List[Dict[str, Any]] = []

    def _find_by_type(*ftypes: str) -> List[Dict[str, Any]]:
        return [f for f in feat_list if f["feature_type"] in ftypes]

    def _extract_callout_qty(dim: Dict[str, Any]) -> Optional[int]:
        """Extract explicit quantity prefix (e.g., '4xØ10', '6× Hole Ø11', 'Count: 4')."""
        notes = str(dim.get("notes") or "")
        m_note = re.search(r"count\s*:\s*(\d+)", notes, re.IGNORECASE)
        if m_note:
            q = int(m_note.group(1))
            if q >= 2:
                return q
        for field in (dim.get("raw_text"), dim.get("label")):
            s = str(field or "")
            m = re.search(r"\b(\d+)\s*[x×]\s*(?:holes?\s*)?(?:Ø|ø|∅|⌀|Φ|φ|dia\.?)?\s*\d", s, re.IGNORECASE)
            if m:
                q = int(m.group(1))
                if q >= 2:
                    return q
        return None

    def _try_scored_link(
        d: Dict[str, Any],
        role: str,
        val_mm: float,
        cands: List[Dict[str, Any]],
        param_keys: Tuple[str, ...],
        dx: Any,
        dy: Any,
        double_keys: Tuple[str, ...] = (),
        allow_tie_when_explicit_role: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[float], List[Dict[str, Any]], str]:
        if not cands:
            return None, None, [], f"Unassigned — no candidate feature for role '{role}'."
        scored = _score_candidates(cands, val_mm, param_keys, dx=dx, dy=dy, double_keys=double_keys)
        cand_summary = [
            {
                "feature_id": c["id"],
                "feature_type": c["feature_type"],
                "score": round(float(sc), 4),
                "feature_value_mm": round(float(cv), 3) if cv > 0.0 else None,
            }
            # First five plus every tied-best candidate: truncating a
            # tie at five identical holes (6X Ø4) would hide the sixth
            # and make quantity reconciliation impossible.
            for i, (sc, cv, c) in enumerate(scored)
            if i < 5 or sc <= scored[0][0] + AMBIGUITY_MARGIN
        ]
        best_score, _, best_c = scored[0]
        is_ambiguous = (
            len(scored) >= 2
            and abs(scored[1][0] - best_score) < AMBIGUITY_MARGIN
            and not allow_tie_when_explicit_role
        )
        if is_ambiguous:
            amb_list.append(
                f"Ambiguous {role} {val_mm:g} mm callout matches both '{best_c['id']}' "
                f"(score={best_score:.3f}) and '{scored[1][2]['id']}' (score={scored[1][0]:.3f})."
            )
            return None, best_score, cand_summary, "Unassigned — ambiguous tie between multiple candidate features."
        if best_score > MATCH_SCORE_THRESHOLD:
            amb_list.append(
                f"Low-confidence {role} {val_mm:g} mm callout could not be safely linked "
                f"(best candidate '{best_c['id']}', score={best_score:.3f} > {MATCH_SCORE_THRESHOLD:.2f})."
            )
            return None, best_score, cand_summary, (
                f"Unassigned — best match score {best_score:.3f} exceeds threshold {MATCH_SCORE_THRESHOLD:.2f}."
            )
        return best_c, best_score, cand_summary, f"Linked {role} {val_mm:g} mm (score={best_score:.3f} <= {MATCH_SCORE_THRESHOLD:.2f})."

    for d in extracted_dims:
        if d.get("unit") == "deg":
            continue
        try:
            raw_v = float(d.get("value", 0.0))
        except Exception:
            continue
        if raw_v <= 0.05 or raw_v > 9000.0:
            continue
        conf = float(d.get("confidence", 0.8))
        if conf < 0.45:
            continue
        val_mm = _to_mm(raw_v, d.get("unit", default_unit))
        role = _norm_role(str(d.get("label") or d.get("raw_text") or ""), str(d.get("kind") or "unknown"))
        src = str(d.get("source") or "explicit_ocr")
        is_explicit = src in ("explicit_vector", "explicit_ocr", "user_defined")
        dx = d.get("x")
        dy = d.get("y")
        matched: Optional[Dict[str, Any]] = None
        match_score: Optional[float] = None
        cand_list: List[Dict[str, Any]] = []
        note = ""

        # 1. Outer envelope dimensions (explicit axis role)
        if role in ("length", "width", "height", "thickness"):
            envs = _find_by_type("outer_envelope", "revolved_body")
            if envs:
                matched = envs[0]
                match_score = 0.0
                note = f"Bound axis role '{role}' to {matched['id']}."

        # 2. Inner/outer diameters -> strictly scored match (with shared Nx group binding for quantity prefixes!)
        elif role in ("inner_diameter", "outer_diameter", "diameter", "counterbore_diameter"):
            cands = _find_by_type(
                "central_bore", "through_hole", "blind_hole",
                "counterbore", "stepped_segment", "revolved_body",
                "bolt_circle", "outer_envelope", "flange_profile",
                "boss")
            # An envelope is a diameter candidate only on round-
            # profile evidence (outer_diameter_mm derived above or
            # explicit) AND a tight value agreement: a leader far
            # from the modeled OD is some other feature, never the
            # envelope by relative-score proximity.
            cands = [
                c for c in cands
                if c["feature_type"] not in (
                    "outer_envelope", "flange_profile")
                or (isinstance(
                        (c.get("params") or {}).get(
                            "outer_diameter_mm"), (int, float))
                    and abs(float(c["params"]["outer_diameter_mm"])
                            - val_mm) <= max(0.6, 0.015 * val_mm))]
            if role == "inner_diameter":
                cands = _find_by_type("central_bore", "through_hole", "blind_hole") or cands
            elif role == "outer_diameter":
                cands = [c for c in cands if c["feature_type"] in (
                    "revolved_body", "stepped_segment",
                    "outer_envelope", "flange_profile", "boss")] or cands
            elif role == "counterbore_diameter":
                cands = _find_by_type("counterbore") or cands

            qty = _extract_callout_qty(d) if role == "diameter" else None
            if qty is not None and cands:
                hole_cands = [c for c in cands if c["feature_type"] in ("through_hole", "blind_hole", "counterbore", "central_bore")]
                dim_vt = str(d.get("view_type") or "").strip().lower()
                view_pool = (
                    [hc for hc in hole_cands if str(hc.get("source_view") or "").strip().lower() == dim_vt]
                    if dim_vt else []
                )
                active_pool = view_pool if view_pool else hole_cands
                matching_grp: List[Tuple[float, Dict[str, Any]]] = []
                for hc in active_pool:
                    cp = hc.get("params", {}) or {}
                    cd = float(cp.get("diameter_mm") or 0.0)
                    if cd > 0.0:
                        dv = abs(cd - val_mm) / max(val_mm, cd, 1.0)
                        # Quantity group = identical holes: diameter
                        # within +/-0.1 mm, not merely within the
                        # relative match threshold (Ø3 vs Ø4 callout
                        # scores exactly 0.25 and is a different hole).
                        if abs(cd - val_mm) <= 0.1:
                            matching_grp.append((dv, hc))
                # If view-scoped group didn't match qty, check full pool ONLY when total == qty
                if len(matching_grp) != qty and active_pool is not hole_cands:
                    full_grp: List[Tuple[float, Dict[str, Any]]] = []
                    for hc in hole_cands:
                        cp = hc.get("params", {}) or {}
                        cd = float(cp.get("diameter_mm") or 0.0)
                        if cd > 0.0:
                            dv = abs(cd - val_mm) / max(val_mm, cd, 1.0)
                            if abs(cd - val_mm) <= 0.1:
                                full_grp.append((dv, hc))
                    if len(full_grp) == qty:
                        matching_grp = full_grp
                if len(matching_grp) == qty:
                    grp_note = f"Shared {qty}× callout Ø{val_mm:g} mm bound to equal-diameter hole group ({', '.join(hc['id'] for _, hc in matching_grp)})."
                    for dv, hc in matching_grp:
                        hc["associated_dimensions"].append(
                            _make_dim_link(d, role, explicit=is_explicit, note=grp_note, match_score=dv)
                        )
                        if is_explicit:
                            hc["explicit_or_inferred"] = "explicit"
                    continue
                else:
                    amb_list.append(
                        f"Quantity mismatch for '{d.get('raw_text') or d.get('label')}': callout specifies {qty}× Ø{val_mm:g} mm, found {len(matching_grp)} matching hole(s)."
                    )
                    unassigned_dims.append(
                        _make_dim_link(
                            d, role, explicit=is_explicit,
                            note=f"Unassigned — quantity prefix {qty}× does not match {len(matching_grp)} hole(s) within threshold {MATCH_SCORE_THRESHOLD:.2f}.",
                            candidates=[
                                {"feature_id": hc["id"], "feature_type": hc["feature_type"], "score": round(dv, 4), "feature_value_mm": round(float(hc["params"].get("diameter_mm", 0.0)), 3)}
                                for dv, hc in matching_grp[:6]
                            ],
                        )
                    )
                    continue

            matched, match_score, cand_list, note = _try_scored_link(
                d, role, val_mm, cands,
                param_keys=("diameter_mm", "outer_diameter_mm"),
                dx=dx, dy=dy,
                double_keys=("r_out",),
                allow_tie_when_explicit_role=(role in ("inner_diameter", "outer_diameter", "counterbore_diameter") and len(cands) > 1),
            )

        # 3. ALL non-diameter roles get scored matching — ZERO first-of-type blind assignment!
        elif role == "pocket_depth":
            matched, match_score, cand_list, note = _try_scored_link(
                d, role, val_mm, _find_by_type("pocket"), ("depth_mm",), dx, dy
            )
        elif role == "hole_depth":
            matched, match_score, cand_list, note = _try_scored_link(
                d, role, val_mm, _find_by_type("blind_hole", "counterbore", "central_bore"), ("depth_mm",), dx, dy
            )
        elif role == "wall_thickness":
            matched, match_score, cand_list, note = _try_scored_link(
                d, role, val_mm, _find_by_type("shell_cavity", "pocket", "l_bracket_body", "revolved_body"), ("wall_mm", "thickness_mm"), dx, dy
            )
        elif role == "slot_length":
            matched, match_score, cand_list, note = _try_scored_link(
                d, role, val_mm, _find_by_type("slot"), ("length_mm",), dx, dy
            )
        elif role == "slot_width":
            matched, match_score, cand_list, note = _try_scored_link(
                d, role, val_mm, _find_by_type("slot"), ("width_mm",), dx, dy
            )
        elif role == "step_length":
            matched, match_score, cand_list, note = _try_scored_link(
                d, role, val_mm, _find_by_type("step", "stepped_segment"), ("length_mm", "len_mm"), dx, dy
            )
        elif role == "step_height":
            matched, match_score, cand_list, note = _try_scored_link(
                d, role, val_mm, _find_by_type("step", "stepped_segment"), ("height_mm",), dx, dy
            )
        elif role == "fillet_radius":
            matched, match_score, cand_list, note = _try_scored_link(
                d, role, val_mm, _find_by_type("fillet"), ("radius_mm",), dx, dy
            )
        elif role == "chamfer":
            matched, match_score, cand_list, note = _try_scored_link(
                d, role, val_mm, _find_by_type("chamfer"), ("size_mm",), dx, dy
            )
        elif role == "thread":
            matched, match_score, cand_list, note = _try_scored_link(
                d, role, val_mm,
                _find_by_type("thread", "threaded_blind_hole",
                              "top_face_thread_position"),
                ("thread_major_mm", "diameter_mm", "major_mm"),
                dx, dy)
        elif role == "hole_spacing":
            matched, match_score, cand_list, note = _try_scored_link(
                d, role, val_mm, _find_by_type("bolt_circle", "hole_pattern"), ("pcd_mm", "spacing_mm"), dx, dy
            )
        else:
            note = f"Unassigned — role '{role}' has no feature-binding rule."

        # Depth evidence on the callout must be modeled: a blind /
        # threaded depth that no matched feature carries (or that
        # disagrees with the modeled depth) keeps blocking instead
        # of linking on diameter alone.
        depth_mm = d.get("depth_mm")
        if matched is not None and isinstance(depth_mm, (int, float)) \
                and float(depth_mm) > 0 and not d.get("thru"):
            mp = matched.get("params", {}) or {}
            modeled_depths = [
                float(mp[k]) for k in (
                    "depth_mm", "thread_depth_mm",
                    "counterbore_depth_mm", "axial_length_mm")
                if isinstance(mp.get(k), (int, float))
                and float(mp[k]) > 0]
            if not any(abs(md - float(depth_mm)) <= 0.35
                       for md in modeled_depths):
                amb_list.append(
                    f"Depth {float(depth_mm):g} mm on '{d.get('raw_text') or d.get('label')}' "
                    f"is not modeled on '{matched['id']}'"
                    + (f" (modeled depth {modeled_depths[0]:g} mm)."
                       if modeled_depths else
                       " (no modeled depth)."))
                note = (
                    f"Unassigned — callout depth "
                    f"{float(depth_mm):g} mm not modeled on "
                    f"'{matched['id']}'.")
                matched = None
        if matched is not None:
            matched["associated_dimensions"].append(
                _make_dim_link(d, role, explicit=is_explicit, note=note, match_score=match_score)
            )
            if is_explicit:
                matched["explicit_or_inferred"] = "explicit"
        else:
            unassigned_dims.append(
                _make_dim_link(d, role, explicit=is_explicit, note=note, match_score=match_score, candidates=cand_list)
            )

    explicit_count = sum(
        1 for f in feat_list for a in f["associated_dimensions"] if a.get("explicit")
    )
    inferred_count = sum(1 for f in feat_list if f["explicit_or_inferred"] != "explicit")

    graph = {
        "features": feat_list,
        "unassigned_dimensions": unassigned_dims,
        "ambiguities": amb_list,
        "match_score_threshold": MATCH_SCORE_THRESHOLD,
        "ambiguity_margin": AMBIGUITY_MARGIN,
        "views_present": list(views_present or []),
        "summary": {
            "feature_count": len(feat_list),
            "explicit_associated_dim_count": explicit_count,
            "inferred_feature_count": inferred_count,
            "unassigned_dim_count": len(unassigned_dims),
            "ambiguity_count": len(amb_list),
        },
    }
    # Identical-hole ties are not ambiguity, on every path that
    # builds a graph (quantity-prefixed groups already bound above).
    resolve_identical_hole_ambiguities(graph)
    return graph


def _extract_ocp_cylinders(part: Any) -> List[Dict[str, Any]]:
    """Extract analytic cylindrical faces (center, axis, diameter, is_internal_hole proxy)."""
    cyls: List[Dict[str, Any]] = []
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Cylinder
        from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        exp = TopExp_Explorer(part.wrapped, TopAbs_FACE)
        while exp.More():
            face = TopoDS.Face_s(exp.Current())
            surf = BRepAdaptor_Surface(face)
            if surf.GetType() == GeomAbs_Cylinder:
                c = surf.Cylinder()
                loc = c.Location()
                ax = c.Axis().Direction()
                cyls.append({
                    "diameter": float(c.Radius()) * 2.0,
                    "loc": np.array([float(loc.X()), float(loc.Y()), float(loc.Z())], dtype=float),
                    "axis": np.array([float(ax.X()), float(ax.Y()), float(ax.Z())], dtype=float),
                    "reversed": bool(face.Orientation() == TopAbs_REVERSED),
                })
            exp.Next()
    except Exception as exc:
        logger.debug("Cylinder extraction failed: %s", exc)
    return cyls


def _dist_point_to_line(pt: np.ndarray, line_pt: np.ndarray, line_dir: np.ndarray) -> float:
    n = np.linalg.norm(line_dir)
    if n < 1e-8:
        return float(np.linalg.norm(pt - line_pt))
    d = line_dir / n
    diff = pt - line_pt
    return float(np.linalg.norm(diff - np.dot(diff, d) * d))


def verify_feature_dim_graph(
    part: Any,
    cad_result: Dict[str, Any],
    fdg: Dict[str, Any],
    dim_tol_mm: float = 0.75,
    dim_tol_rel: float = 0.015,
    pos_tol_mm: float = 1.5,
) -> Dict[str, Any]:
    """Verify EVERY associated dimension against its specific intended CAD feature (NOT random bbox/cyl matches!)."""
    bb = cad_result.get("properties", {}).get("bounding_box", {})
    size_x = float(bb.get("size_x", 0.0))
    size_y = float(bb.get("size_y", 0.0))
    size_z = float(bb.get("size_z", 0.0))
    cyls = _extract_ocp_cylinders(part)

    checks: List[Dict[str, Any]] = []
    mismatches: List[Dict[str, Any]] = []
    features_verified = 0
    features_failed = 0
    features_uncertain = 0

    def _tol(v: float) -> float:
        return max(dim_tol_mm, abs(v) * dim_tol_rel)

    for feat in fdg.get("features", []):
        fid = feat["id"]
        ftype = feat["feature_type"]
        pos = np.array(feat.get("position_mm") or [0.0, 0.0, 0.0], dtype=float)
        orient = np.array(feat.get("orientation") or [0.0, 0.0, 1.0], dtype=float)
        n_or = np.linalg.norm(orient)
        if n_or > 1e-8:
            orient = orient / n_or
        assoc = feat.get("associated_dimensions", [])
        feat_ok = True
        feat_checked = False

        if ftype in ("outer_envelope", "revolved_body"):
            # Check explicit axis-assigned dimensions directly against the solid's true extent on that axis!
            ext_vec = np.array([size_x, size_y, size_z], dtype=float)
            ax_idx = int(np.argmax(np.abs(orient)))
            for a in assoc:
                role = a["role"]
                exp_v = float(a["value_mm"])
                if not a.get("explicit"):
                    continue
                if role == "length":
                    # Revolved bodies measure length along their revolution axis (e.g. Y when orient=[0,1,0])!
                    act_v = float(ext_vec[ax_idx]) if ftype == "revolved_body" else size_x
                    code = "LENGTH_ERROR"
                elif role == "width":
                    if ftype == "revolved_body":
                        trans = [ext_vec[i] for i in range(3) if i != ax_idx]
                        act_v = float(max(trans))
                    else:
                        act_v = size_y
                    code = "WIDTH_ERROR"
                elif role in ("height", "thickness"):
                    if ftype == "revolved_body":
                        trans = [ext_vec[i] for i in range(3) if i != ax_idx]
                        act_v = float(min(trans))
                    else:
                        act_v = size_z
                    code = "HEIGHT_ERROR"
                elif role in ("outer_diameter", "diameter"):
                    # Largest coaxial cylinder aligned with orient.
                    # A tessellated round profile has no analytic
                    # cylinder at the OD, so on round-envelope
                    # evidence the solid's transverse extent is the
                    # measured outer diameter.
                    aligned = [c for c in cyls if abs(float(np.dot(c["axis"], orient))) > 0.9]
                    act_v = max((c["diameter"] for c in aligned), default=max(size_x, size_y, size_z))
                    if (feat.get("params", {}) or {}).get(
                            "outer_diameter_evidence"):
                        ext_vec2 = [size_x, size_y, size_z]
                        transverse = [ext_vec2[i] for i in range(3)
                                      if i != ax_idx]
                        act_v = max([act_v] + transverse)
                    code = "OUTER_DIAMETER_ERROR"
                else:
                    continue
                feat_checked = True
                delta = abs(act_v - exp_v)
                tol = _tol(exp_v)
                passed = delta <= tol
                checks.append({
                    "feature_id": fid,
                    "parameter": f"{fid}.{role}",
                    "kind": role,
                    "expected_mm": round(exp_v, 3),
                    "actual_mm": round(act_v, 3),
                    "delta_mm": round(delta, 3),
                    "tolerance_mm": round(tol, 3),
                    "source": "feature_axis_extent",
                    "status": "PASS" if passed else "FAIL",
                })
                if not passed:
                    feat_ok = False
                    mismatches.append({
                        "code": code,
                        "feature_id": fid,
                        "role": role,
                        "expected_mm": round(exp_v, 3),
                        "actual_mm": round(act_v, 3),
                        "delta_mm": round(delta, 3),
                        "severity": "critical",
                        "message": f"{fid} {role}: expected {exp_v:.2f} mm, actual {act_v:.2f} mm (Δ={delta:.2f} mm).",
                    })

        elif ftype in ("through_hole", "blind_hole", "central_bore", "counterbore"):
            # Match a cylinder whose axis is parallel to feature orientation AND closest to feature center!
            target_d = float(feat.get("params", {}).get("diameter_mm") or 0.0)
            for a in assoc:
                if a["role"] in ("diameter", "inner_diameter", "counterbore_diameter") and a.get("explicit"):
                    target_d = float(a["value_mm"])
                    break
            if target_d > 0.2:
                feat_checked = True
                aligned = [c for c in cyls if abs(float(np.dot(c["axis"], orient))) > 0.85]
                if not aligned:
                    feat_ok = False
                    checks.append({
                        "feature_id": fid,
                        "parameter": f"{fid}.diameter",
                        "kind": "diameter",
                        "expected_mm": round(target_d, 3),
                        "actual_mm": 0.0,
                        "delta_mm": round(target_d, 3),
                        "tolerance_mm": round(_tol(target_d), 3),
                        "source": "feature_cylinder_axis",
                        "status": "FAIL",
                    })
                    mismatches.append({
                        "code": "BORE_MISSING" if ftype == "central_bore" else "HOLE_MISSING",
                        "feature_id": fid,
                        "expected_mm": round(target_d, 3),
                        "actual_mm": 0.0,
                        "delta_mm": round(target_d, 3),
                        "severity": "critical",
                        "message": f"Missing {ftype} '{fid}' (Ø{target_d:.2f} mm) at {pos.round(1).tolist()}.",
                    })
                else:
                    # Pick cylinder closest in position first, then diameter
                    best_c = min(
                        aligned,
                        key=lambda c: _dist_point_to_line(pos, c["loc"], c["axis"]) + 0.2 * abs(c["diameter"] - target_d),
                    )
                    pos_err = _dist_point_to_line(pos, best_c["loc"], best_c["axis"])
                    d_err = abs(best_c["diameter"] - target_d)
                    d_ok = d_err <= _tol(target_d)
                    p_ok = pos_err <= pos_tol_mm
                    checks.append({
                        "feature_id": fid,
                        "parameter": f"{fid}.diameter",
                        "kind": "diameter",
                        "expected_mm": round(target_d, 3),
                        "actual_mm": round(best_c["diameter"], 3),
                        "delta_mm": round(d_err, 3),
                        "tolerance_mm": round(_tol(target_d), 3),
                        "source": "feature_matched_cylinder",
                        "status": "PASS" if d_ok else "FAIL",
                    })
                    checks.append({
                        "feature_id": fid,
                        "parameter": f"{fid}.position",
                        "kind": "position",
                        "expected_mm": 0.0,
                        "actual_mm": round(pos_err, 3),
                        "delta_mm": round(pos_err, 3),
                        "tolerance_mm": round(pos_tol_mm, 3),
                        "source": "feature_cylinder_center",
                        "status": "PASS" if p_ok else "FAIL",
                    })
                    if not d_ok:
                        feat_ok = False
                        mismatches.append({
                            "code": "BORE_DIAMETER_ERROR" if ftype == "central_bore" else "HOLE_DIAMETER_ERROR",
                            "feature_id": fid,
                            "expected_mm": round(target_d, 3),
                            "actual_mm": round(best_c["diameter"], 3),
                            "delta_mm": round(d_err, 3),
                            "severity": "critical",
                            "message": f"{fid} Ø mismatch: expected {target_d:.2f}, actual {best_c['diameter']:.2f} mm.",
                        })
                    if not p_ok:
                        feat_ok = False
                        mismatches.append({
                            "code": "HOLE_POSITION_ERROR",
                            "feature_id": fid,
                            "expected_mm": 0.0,
                            "actual_mm": round(pos_err, 3),
                            "delta_mm": round(pos_err, 3),
                            "severity": "major",
                            "message": f"{fid} center displaced by {pos_err:.2f} mm from drawing position {pos.round(1).tolist()}.",
                        })

        elif ftype == "slot":
            # Verify interior center of slot is empty (void probe!)
            try:
                import build123d as bd
                inside = bool(part.is_inside(bd.Vector(float(pos[0]), float(pos[1]), float(pos[2]))))
                feat_checked = True
                checks.append({
                    "feature_id": fid,
                    "parameter": f"{fid}.cavity_open",
                    "kind": "slot",
                    "expected_mm": 0.0,
                    "actual_mm": 1.0 if inside else 0.0,
                    "delta_mm": 1.0 if inside else 0.0,
                    "tolerance_mm": 0.0,
                    "source": "brep_void_probe",
                    "status": "FAIL" if inside else "PASS",
                })
                if inside:
                    feat_ok = False
                    mismatches.append({
                        "code": "SLOT_MISSING",
                        "feature_id": fid,
                        "expected_mm": float(feat.get("params", {}).get("length_mm", 0.0)),
                        "actual_mm": 0.0,
                        "delta_mm": float(feat.get("params", {}).get("length_mm", 0.0)),
                        "severity": "critical",
                        "message": f"Slot '{fid}' center {pos.round(1).tolist()} is still solid material.",
                    })
            except Exception:
                pass

        elif ftype == "stepped_segment":
            od_t = float(feat.get("params", {}).get("outer_diameter_mm") or 0.0)
            if od_t > 1.0 and cyls:
                feat_checked = True
                aligned = [c for c in cyls if abs(float(np.dot(c["axis"], orient))) > 0.85]
                if aligned:
                    best_c = min(aligned, key=lambda c: abs(c["diameter"] - od_t))
                    delta = abs(best_c["diameter"] - od_t)
                    ok = delta <= _tol(od_t)
                    checks.append({
                        "feature_id": fid,
                        "parameter": f"{fid}.outer_diameter",
                        "kind": "diameter",
                        "expected_mm": round(od_t, 3),
                        "actual_mm": round(best_c["diameter"], 3),
                        "delta_mm": round(delta, 3),
                        "tolerance_mm": round(_tol(od_t), 3),
                        "source": "coaxial_cylinder",
                        "status": "PASS" if ok else "FAIL",
                    })
                    if not ok:
                        feat_ok = False
                        mismatches.append({
                            "code": "STEP_DIAMETER_ERROR",
                            "feature_id": fid,
                            "expected_mm": round(od_t, 3),
                            "actual_mm": round(best_c["diameter"], 3),
                            "delta_mm": round(delta, 3),
                            "severity": "major",
                            "message": f"Stepped segment '{fid}' OD expected {od_t:.2f}, actual {best_c['diameter']:.2f} mm.",
                        })

        if feat_checked:
            if feat_ok:
                features_verified += 1
            else:
                features_failed += 1
        elif feat.get("explicit_or_inferred") != "explicit":
            features_uncertain += 1

    passed_count = sum(1 for c in checks if c["status"] == "PASS")
    failed_count = sum(1 for c in checks if c["status"] == "FAIL")

    return {
        "status": "FAIL" if failed_count > 0 else ("PASS" if checks and features_uncertain == 0 else "WARN"),
        "checked_count": len(checks),
        "passed_count": passed_count,
        "failed_count": failed_count,
        "unverified_count": features_uncertain,
        "features_verified": features_verified,
        "features_failed": features_failed,
        "features_uncertain": features_uncertain,
        "checks": checks,
        "mismatches": mismatches,
    }
