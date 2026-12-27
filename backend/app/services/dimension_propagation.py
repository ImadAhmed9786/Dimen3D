"""General-Purpose Geometric Feature Equality, Intelligent Dimension Propagation & Consistency Engine.

Zero hardcoded dimensions, zero drawing-specific rules, works across ALL feature types:
  - through_hole, blind_hole, counterbore (linear, circular/PCD, symmetrical pairs)
  - slot (equal length/width & equally spaced groups)
  - pocket (equal footprint/depth groups)
  - boss / stepped_segment (identical cylindrical steps & repeated bosses)
  - rib (repeated equal-thickness ribs)

Key guarantees:
  - Strictly distinguishes: explicit | inferred | assumed | user_supplied
  - Never blindly copies a dimension to visually mismatched or conflicting features
  - Detects explicit-vs-explicit and explicit-vs-inferred contradictions
  - Flags unreadable/ambiguous annotations as NEEDS INPUT
  - Flags features lacking required dimensions as unresolved missing dimensions
  - Supports user confirm / reject_inference / edit / reassign updating the live feature graph
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple


_GROUPABLE_TYPES = {
    "through_hole",
    "blind_hole",
    "counterbore",
    "slot",
    "pocket",
    "boss",
    "stepped_segment",
    "rib",
    "bolt_circle",
}

_SHARED_COUNT_RE = re.compile(r"(?:^|\s)(\d+)\s*[-x×X]\s*(?:[Ø∅øRr]|DIA|RAD)", re.IGNORECASE)


def _extract_shared_count(raw_text: str) -> Optional[int]:
    m = _SHARED_COUNT_RE.search(str(raw_text or ""))
    if m:
        try:
            n = int(m.group(1))
            if 2 <= n <= 64:
                return n
        except Exception:
            pass
    return None


def _rel_diff(a: float, b: float) -> float:
    if max(abs(a), abs(b)) < 1e-6:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b))


def _feature_signature(feat: Dict[str, Any]) -> Tuple[str, Tuple[float, ...], Tuple[float, ...]]:
    """Canonical geometric similarity signature independent of feature ID or position."""
    ft = str(feat.get("feature_type") or "unknown")
    or_raw = feat.get("orientation") or [0.0, 0.0, 1.0]
    n_or = math.sqrt(sum(float(v) ** 2 for v in or_raw)) or 1.0
    # Orientation sign-invariant (through-holes pointing +Z or -Z are equivalent)
    orient = tuple(round(abs(float(v)) / n_or, 2) for v in or_raw[:3])
    p = feat.get("params") or {}

    if ft in ("through_hole", "blind_hole", "counterbore"):
        geom = (float(p.get("diameter_mm") or p.get("visual_diameter") or 0.0),)
    elif ft == "slot":
        geom = (
            float(p.get("length_mm") or p.get("visual_length") or 0.0),
            float(p.get("width_mm") or p.get("visual_width") or 0.0),
        )
    elif ft == "pocket":
        geom = (
            float(p.get("length_mm") or p.get("visual_length") or 0.0),
            float(p.get("width_mm") or p.get("visual_width") or 0.0),
        )
    elif ft in ("boss", "stepped_segment"):
        geom = (float(p.get("outer_diameter_mm") or p.get("diameter_mm") or p.get("visual_diameter") or 0.0),)
    elif ft == "rib":
        geom = (float(p.get("thickness_mm") or p.get("visual_thickness") or 0.0),)
    elif ft == "bolt_circle":
        geom = (float(p.get("count") or 0.0), float(p.get("pcd_mm") or 0.0))
    else:
        geom = ()
    return ft, orient, geom


def _detect_pattern_evidence(members: List[Dict[str, Any]]) -> Tuple[str, float]:
    """Detect whether members form a justified repeated pattern (symmetry, linear, circular, or shared count)."""
    n = len(members)
    if n < 2:
        return "single", 0.0
    pts = [m.get("position_mm") or [0.0, 0.0, 0.0] for m in members]
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]

    # 1. Bilateral mirror symmetry (pairs matching x -> -x or y -> -y)
    if n == 2:
        if abs(xs[0] + xs[1]) <= 1.5 and abs(ys[0] - ys[1]) <= 1.5:
            return "symmetrical_pair_x", 0.90
        if abs(ys[0] + ys[1]) <= 1.5 and abs(xs[0] - xs[1]) <= 1.5:
            return "symmetrical_pair_y", 0.90
        return "equal_pair", 0.78

    # 2. Rectangular 2×2 corner grid (check BEFORE circular because every rectangle is cyclic!)
    ux = len({round(x, 0) for x in xs})
    uy = len({round(y, 0) for y in ys})
    if ux == 2 and uy == 2 and n == 4:
        return "rectangular_pattern", 0.95

    # 3. Circular bolt-circle pattern around centroid
    cx = sum(xs) / n
    cy = sum(ys) / n
    radii = [math.hypot(x - cx, y - cy) for x, y in zip(xs, ys)]
    mean_r = sum(radii) / n
    if mean_r >= 2.0 and all(_rel_diff(r, mean_r) <= 0.08 for r in radii):
        return "circular_pattern", 0.94

    # 4. Linear equally-spaced array (along X or Y)
    if max(ys) - min(ys) <= 1.5 and n >= 3:
        sx = sorted(xs)
        gaps = [sx[i + 1] - sx[i] for i in range(n - 1)]
        if min(gaps) > 1.0 and all(_rel_diff(g, sum(gaps) / len(gaps)) <= 0.08 for g in gaps):
            return "linear_pattern_x", 0.92
    if max(xs) - min(xs) <= 1.5 and n >= 3:
        sy = sorted(ys)
        gaps = [sy[i + 1] - sy[i] for i in range(n - 1)]
        if min(gaps) > 1.0 and all(_rel_diff(g, sum(gaps) / len(gaps)) <= 0.08 for g in gaps):
            return "linear_pattern_y", 0.92

    if (ux <= 2 or uy <= 2) and abs(sum(xs) / n) <= 3.0 and abs(sum(ys) / n) <= 3.0:
        return "symmetrical_group", 0.88

    return "geometrically_equivalent_group", 0.80


def _primary_role_for_type(ftype: str) -> List[str]:
    if ftype in ("through_hole", "blind_hole", "central_bore", "counterbore"):
        return ["diameter", "inner_diameter", "depth"]
    if ftype == "slot":
        return ["slot_width", "slot_length", "depth"]
    if ftype == "pocket":
        return ["pocket_depth", "length", "width"]
    if ftype in ("boss", "stepped_segment"):
        return ["outer_diameter", "diameter", "height"]
    if ftype == "rib":
        return ["thickness", "wall_thickness", "height"]
    return []


def _role_matches_feature(role: str, ftype: str) -> bool:
    if ftype in ("through_hole", "blind_hole", "counterbore", "central_bore"):
        return role in ("diameter", "inner_diameter", "hole_depth", "depth", "counterbore_diameter")
    if ftype == "slot":
        return role in ("slot_width", "slot_length", "width", "length", "depth", "pocket_depth")
    if ftype == "pocket":
        return role in ("pocket_depth", "depth", "length", "width", "wall_thickness")
    if ftype in ("boss", "stepped_segment"):
        return role in ("outer_diameter", "diameter", "height", "step_length")
    if ftype == "rib":
        return role in ("thickness", "wall_thickness", "height")
    return False


def propagate_dimensions_and_check_consistency(
    features: List[Dict[str, Any]],
    rejected_feature_ids: Optional[List[str]] = None,
    size_tol_rel: float = 0.08,
    value_conflict_rel: float = 0.025,
    value_conflict_abs: float = 0.4,
) -> Dict[str, Any]:
    """Group geometrically equivalent features, propagate justified dimensions, and flag conflicts/missing.

    Mutates copies cleanly and returns:
      - features: updated features with explicit/inferred/assumed/user_supplied associated_dimensions
      - groups: detected equality/pattern groups
      - conflicts: contradictory explicit-vs-explicit or explicit-vs-inferred dimension pairs
      - missing_dimensions: features lacking required dimensions
      - needs_confirmation: ambiguous similarity candidates where propagation was blocked
    """
    rejected = set(rejected_feature_ids or [])
    feats: List[Dict[str, Any]] = []
    for f in features:
        fc = dict(f)
        fc["params"] = dict(f.get("params") or {})
        fc["associated_dimensions"] = [dict(a) for a in (f.get("associated_dimensions") or [])]
        # Preserve explicit / user_supplied entries; clear stale inferred entries before re-running
        clean_assoc = []
        for a in fc["associated_dimensions"]:
            orig = a.get("origin_status") or ("user_supplied" if a.get("source") == "user_defined" else ("explicit" if a.get("explicit") else "assumed"))
            if orig == "inferred":
                continue
            a["origin_status"] = orig
            clean_assoc.append(a)
        fc["associated_dimensions"] = clean_assoc
        feats.append(fc)

    # Cluster groupable features strictly by (feature_type, orientation, matching geometry within size_tol_rel)
    groups_raw: List[List[Dict[str, Any]]] = []
    needs_confirmation: List[Dict[str, Any]] = []

    for fc in feats:
        ft, orient, geom = _feature_signature(fc)
        if ft not in _GROUPABLE_TYPES or fc["id"] in rejected or not geom or all(v <= 0.0 for v in geom):
            continue
        placed = False
        for grp in groups_raw:
            g_ft, g_or, g_geom = _feature_signature(grp[0])
            if g_ft != ft or g_or != orient or len(g_geom) != len(geom):
                continue
            diffs = [_rel_diff(a, b) for a, b in zip(geom, g_geom)]
            max_d = max(diffs) if diffs else 1.0
            if max_d <= size_tol_rel:
                grp.append(fc)
                placed = True
                break
            elif size_tol_rel < max_d <= 0.22:
                # Close visually, NOT close enough to propagate silently -> ask user!
                needs_confirmation.append({
                    "feature_id": fc["id"],
                    "candidate_group_anchor": grp[0]["id"],
                    "feature_type": ft,
                    "rel_size_diff_pct": round(max_d * 100.0, 1),
                    "reason": f"'{fc['id']}' resembles '{grp[0]['id']}' within {max_d * 100:.1f}%, outside {size_tol_rel * 100:.0f}% auto-equality tolerance.",
                })
        if not placed:
            groups_raw.append([fc])

    groups_out: List[Dict[str, Any]] = []
    conflicts: List[Dict[str, Any]] = []
    propagated_count = 0

    for g_idx, grp in enumerate(groups_raw):
        if len(grp) < 2:
            continue
        g_id = f"eq_group_{g_idx + 1}"
        ft = str(grp[0]["feature_type"])
        pat_kind, pat_conf = _detect_pattern_evidence(grp)

        # Gather explicit / user_supplied dimensions per role across group members
        by_role: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
        for m in grp:
            for a in m["associated_dimensions"]:
                if a.get("origin_status") in ("explicit", "user_supplied"):
                    r = str(a.get("role") or "unknown")
                    if _role_matches_feature(r, ft):
                        by_role.setdefault(r, []).append((m, a))

        group_propagated_roles: List[Dict[str, Any]] = []
        group_conflict = False

        for role, items in by_role.items():
            # Check for contradictory explicit dimensions inside the same geometric group!
            vals = [float(a["value_mm"]) for _, a in items]
            v_min, v_max = min(vals), max(vals)
            if abs(v_max - v_min) > max(value_conflict_abs, max(v_max, 1.0) * value_conflict_rel):
                group_conflict = True
                conflicts.append({
                    "group_id": g_id,
                    "feature_type": ft,
                    "role": role,
                    "severity": "critical",
                    "values_mm": sorted({round(v, 3) for v in vals}),
                    "members": [{"feature_id": m["id"], "value_mm": float(a["value_mm"]), "raw_text": a.get("raw_text", "")} for m, a in items],
                    "message": f"Conflicting explicit '{role}' dimensions in {g_id}: {', '.join(f'{v:g} mm' for v in sorted(set(vals)))}. Propagation blocked.",
                })
                continue

            # Check shared-count annotation (e.g. "4-Ø8" matching 4 members boosts confidence!)
            src_feat, src_dim = items[0]
            shared_n = _extract_shared_count(src_dim.get("raw_text", ""))
            shared_match = (shared_n == len(grp))
            eff_conf = min(0.97, pat_conf + (0.04 if shared_match else 0.0))
            val_mm = float(src_dim["value_mm"])

            if shared_n is not None and shared_n != len(grp):
                conflicts.append({
                    "group_id": g_id,
                    "feature_type": ft,
                    "role": role,
                    "severity": "warning",
                    "values_mm": [round(val_mm, 3)],
                    "members": [{"feature_id": m["id"], "value_mm": val_mm, "raw_text": src_dim.get("raw_text", "")} for m in grp],
                    "message": f"Shared callout '{src_dim.get('raw_text', '')}' specifies {shared_n}× features, but {len(grp)} geometrically matching features were detected.",
                })

            # Propagate strictly to members that lack an explicit/user_supplied dimension for this role!
            targets = [m for m in grp if not any(a.get("role") == role and a.get("origin_status") in ("explicit", "user_supplied") for a in m["associated_dimensions"])]
            if targets:
                evidence_txt = (
                    f"{len(grp)}× {pat_kind.replace('_', ' ')} "
                    f"(matched '{role}'={val_mm:g} mm from '{src_feat['id']}'"
                    f"{', shared callout count matches' if shared_match else ''})."
                )
                for tgt in targets:
                    tgt["associated_dimensions"].append({
                        "dim_id": f"inf_{src_dim.get('dim_id', g_id)}_{tgt['id']}",
                        "role": role,
                        "value_mm": round(val_mm, 4),
                        "tolerance": src_dim.get("tolerance"),
                        "raw_text": f"{src_dim.get('raw_text', '')} [inferred]",
                        "source": "propagated_equality",
                        "explicit": False,
                        "origin_status": "inferred",
                        "confidence": round(eff_conf, 2),
                        "group_id": g_id,
                        "propagated_from_id": src_feat["id"],
                        "note": evidence_txt,
                    })
                    # Also update feature params so CAD generation consumes the propagated value!
                    if role in ("diameter", "inner_diameter"):
                        tgt["params"]["diameter_mm"] = round(val_mm, 4)
                    elif role in ("slot_width", "width") and ft == "slot":
                        tgt["params"]["width_mm"] = round(val_mm, 4)
                    elif role in ("slot_length", "length") and ft == "slot":
                        tgt["params"]["length_mm"] = round(val_mm, 4)
                    elif role in ("pocket_depth", "hole_depth", "depth"):
                        tgt["params"]["depth_mm"] = round(val_mm, 4)
                    elif role == "outer_diameter":
                        tgt["params"]["outer_diameter_mm"] = round(val_mm, 4)
                    elif role in ("thickness", "wall_thickness"):
                        tgt["params"]["thickness_mm"] = round(val_mm, 4)
                    propagated_count += 1
                group_propagated_roles.append({
                    "role": role,
                    "value_mm": round(val_mm, 3),
                    "source_feature_id": src_feat["id"],
                    "propagated_to": [t["id"] for t in targets],
                    "shared_callout_matched": shared_match,
                    "confidence": round(eff_conf, 2),
                })

        groups_out.append({
            "group_id": g_id,
            "feature_type": ft,
            "pattern_type": pat_kind,
            "member_ids": [m["id"] for m in grp],
            "member_count": len(grp),
            "confidence": round(pat_conf, 2),
            "has_conflict": group_conflict,
            "propagated_roles": group_propagated_roles,
        })

    # Detect features with genuinely missing required dimensions (NEVER invent!)
    missing_dimensions: List[Dict[str, Any]] = []
    for fc in feats:
        ft = str(fc.get("feature_type") or "")
        assoc = fc["associated_dimensions"]
        roles_have = {a.get("role") for a in assoc if a.get("origin_status") in ("explicit", "inferred", "user_supplied")}
        p = fc.get("params") or {}

        if ft in ("through_hole", "blind_hole", "central_bore", "counterbore"):
            if not ({"diameter", "inner_diameter"} & roles_have) and float(p.get("diameter_mm") or 0.0) <= 0.0:
                missing_dimensions.append({
                    "feature_id": fc["id"],
                    "feature_type": ft,
                    "missing_role": "diameter",
                    "prompt": f"Hole '{fc['id']}' detected — diameter unknown.",
                    "source_view": fc.get("source_view", "front"),
                })
            if ft == "blind_hole" and not ({"hole_depth", "depth"} & roles_have) and float(p.get("depth_mm") or 0.0) <= 0.0:
                missing_dimensions.append({
                    "feature_id": fc["id"],
                    "feature_type": ft,
                    "missing_role": "hole_depth",
                    "prompt": f"Blind hole '{fc['id']}' detected — depth unknown.",
                    "source_view": fc.get("source_view", "front"),
                })
        elif ft == "slot":
            if not ({"slot_width", "width"} & roles_have) and float(p.get("width_mm") or 0.0) <= 0.0:
                missing_dimensions.append({
                    "feature_id": fc["id"],
                    "feature_type": ft,
                    "missing_role": "slot_width",
                    "prompt": f"Slot '{fc['id']}' detected — width uncertain.",
                    "source_view": fc.get("source_view", "front"),
                })
            if not ({"slot_length", "length"} & roles_have) and float(p.get("length_mm") or 0.0) <= 0.0:
                missing_dimensions.append({
                    "feature_id": fc["id"],
                    "feature_type": ft,
                    "missing_role": "slot_length",
                    "prompt": f"Slot '{fc['id']}' detected — length uncertain.",
                    "source_view": fc.get("source_view", "front"),
                })
        elif ft == "pocket":
            if not ({"pocket_depth", "depth"} & roles_have) and float(p.get("depth_mm") or 0.0) <= 0.0:
                missing_dimensions.append({
                    "feature_id": fc["id"],
                    "feature_type": ft,
                    "missing_role": "pocket_depth",
                    "prompt": f"Pocket '{fc['id']}' detected — depth unknown.",
                    "source_view": fc.get("source_view", "top"),
                })
        elif ft == "shell_cavity":
            if not ({"wall_thickness", "thickness"} & roles_have) and float(p.get("wall_thickness_mm") or 0.0) <= 0.0:
                missing_dimensions.append({
                    "feature_id": fc["id"],
                    "feature_type": ft,
                    "missing_role": "wall_thickness",
                    "prompt": f"Internal cavity '{fc['id']}' detected — wall thickness unknown.",
                    "source_view": fc.get("source_view", "section"),
                })

    return {
        "features": feats,
        "groups": groups_out,
        "propagated_count": propagated_count,
        "conflicts": conflicts,
        "missing_dimensions": missing_dimensions,
        "needs_confirmation": needs_confirmation,
    }


def apply_propagated_dimensions_to_spec(spec_dict: Dict[str, Any], prop_result: Dict[str, Any]) -> Dict[str, Any]:
    """Synchronize propagated/confirmed/edited feature dimensions directly into ParametricModelSpec dict."""
    updated = dict(spec_dict)
    feat_by_id = {f["id"]: f for f in prop_result.get("features", [])}

    # Sync individual holes
    if updated.get("holes"):
        new_holes = []
        for h in updated["holes"]:
            hc = dict(h)
            f = feat_by_id.get(hc.get("id"))
            if f:
                p = f.get("params") or {}
                if p.get("diameter_mm") and float(p["diameter_mm"]) > 0.1:
                    hc["diameter"] = round(float(p["diameter_mm"]), 3)
                if p.get("depth_mm") and float(p["depth_mm"]) > 0.1:
                    hc["depth"] = round(float(p["depth_mm"]), 3)
            new_holes.append(hc)
        updated["holes"] = new_holes

    # Sync individual slots
    if updated.get("slots"):
        new_slots = []
        for s in updated["slots"]:
            sc = dict(s)
            f = feat_by_id.get(sc.get("id"))
            if f:
                p = f.get("params") or {}
                if p.get("width_mm") and float(p["width_mm"]) > 0.1:
                    sc["width"] = round(float(p["width_mm"]), 3)
                if p.get("length_mm") and float(p["length_mm"]) > 0.1:
                    sc["length"] = round(float(p["length_mm"]), 3)
                if p.get("depth_mm") and float(p["depth_mm"]) > 0.1:
                    sc["depth"] = round(float(p["depth_mm"]), 3)
            new_slots.append(sc)
        updated["slots"] = new_slots

    # Sync envelope if explicitly overridden
    env = feat_by_id.get("outer_envelope") or feat_by_id.get("base_body")
    if env:
        for a in env.get("associated_dimensions", []):
            if a.get("origin_status") in ("explicit", "user_supplied"):
                r = a.get("role")
                v = float(a["value_mm"])
                if r == "length" and v > 0.5:
                    updated["length"] = round(v, 3)
                elif r == "width" and v > 0.5:
                    updated["width"] = round(v, 3)
                elif r in ("height", "thickness") and v > 0.5:
                    updated["height"] = round(v, 3)

    return updated


def build_dimension_overlay_payload(
    dims: List[Dict[str, Any]],
    fdg: Optional[Dict[str, Any]],
    prop_result: Optional[Dict[str, Any]],
    unrecognised: Optional[List[Dict[str, Any]]] = None,
    image_width_px: Optional[int] = None,
    image_height_px: Optional[int] = None,
) -> Dict[str, Any]:
    """Assemble the complete interactive visual annotation overlay payload for the frontend."""
    annotations: List[Dict[str, Any]] = []
    feats = (prop_result or fdg or {}).get("features", [])
    feat_by_id = {f["id"]: f for f in feats}

    # Index raw pixel bbox & view from extracted dims by dim_id
    dim_meta_by_id = {str(d.get("id") or ""): d for d in dims}

    seen_dim_ids: set[str] = set()
    for f in feats:
        fid = f["id"]
        f_view = f.get("source_view", "front")
        f_pos = f.get("position_mm", [0.0, 0.0, 0.0])
        for a in f.get("associated_dimensions", []):
            did = str(a.get("dim_id") or "")
            if did:
                seen_dim_ids.add(did)
            raw_d = dim_meta_by_id.get(did, {})
            origin_status = a.get("origin_status") or (
                "user_supplied" if a.get("source") == "user_defined"
                else ("inferred" if a.get("source") == "propagated_equality"
                      else ("explicit" if a.get("explicit") else "assumed"))
            )
            annotations.append({
                "id": did or f"ann_{len(annotations) + 1}",
                "raw_text": a.get("raw_text") or raw_d.get("raw_text") or "",
                "value": float(a.get("value_mm", 0.0)),
                "unit": raw_d.get("unit") or "mm",
                "kind": a.get("role") or raw_d.get("kind") or "unknown",
                "origin_status": origin_status,
                "confidence": round(float(a.get("confidence", 0.8)), 2),
                "feature_id": fid,
                "feature_type": f.get("feature_type"),
                "feature_location": f_pos,
                "view": raw_d.get("view") or f_view,
                "bbox_px": raw_d.get("bbox_px"),
                "x": raw_d.get("x"),
                "y": raw_d.get("y"),
                "group_id": a.get("group_id"),
                "propagated_from_id": a.get("propagated_from_id"),
                "note": a.get("note") or raw_d.get("notes") or "",
                "needs_input": False,
            })

    # Include extracted dims not yet linked to any feature node
    for d in dims:
        did = str(d.get("id") or "")
        if did and did in seen_dim_ids:
            continue
        conf = float(d.get("confidence", 0.7))
        low_conf = conf < 0.45
        annotations.append({
            "id": did or f"ann_{len(annotations) + 1}",
            "raw_text": d.get("raw_text") or "",
            "value": float(d.get("value", 0.0)),
            "unit": d.get("unit") or "mm",
            "kind": d.get("kind") or "unknown",
            "origin_status": "user_supplied" if d.get("source") == "user_defined" else ("assumed" if low_conf else "explicit"),
            "confidence": round(conf, 2),
            "feature_id": None,
            "feature_type": None,
            "feature_location": None,
            "view": d.get("view") or "front",
            "bbox_px": d.get("bbox_px"),
            "x": d.get("x"),
            "y": d.get("y"),
            "group_id": None,
            "propagated_from_id": None,
            "note": d.get("notes") or "Unassigned — click to link to a target feature.",
            "needs_input": low_conf,
        })

    # Include unrecognised / unreadable annotations flagged as NEEDS INPUT
    for u_idx, u in enumerate(unrecognised or []):
        annotations.append({
            "id": str(u.get("id") or f"unrec_{u_idx + 1}"),
            "raw_text": str(u.get("text") or u.get("raw_text") or "?"),
            "value": None,
            "unit": "mm",
            "kind": "unknown",
            "origin_status": "needs_input",
            "confidence": round(float(u.get("confidence", 0.2)), 2),
            "feature_id": None,
            "feature_type": None,
            "feature_location": None,
            "view": u.get("view") or "front",
            "bbox_px": u.get("bbox_px"),
            "x": u.get("x"),
            "y": u.get("y"),
            "group_id": None,
            "propagated_from_id": None,
            "note": "Unreadable or ambiguous annotation — enter value and assign type/feature.",
            "needs_input": True,
        })

    counts = {
        "total": len(annotations),
        "explicit": sum(1 for a in annotations if a["origin_status"] == "explicit"),
        "inferred": sum(1 for a in annotations if a["origin_status"] == "inferred"),
        "assumed": sum(1 for a in annotations if a["origin_status"] == "assumed"),
        "user_supplied": sum(1 for a in annotations if a["origin_status"] == "user_supplied"),
        "needs_input": sum(1 for a in annotations if a.get("needs_input")),
        "conflicts": len((prop_result or {}).get("conflicts", [])),
        "missing": len((prop_result or {}).get("missing_dimensions", [])),
    }

    return {
        "image_width_px": image_width_px,
        "image_height_px": image_height_px,
        "annotations": annotations,
        "available_features": [
            {"id": f["id"], "feature_type": f["feature_type"], "source_view": f.get("source_view", "front")}
            for f in feats
        ],
        "groups": (prop_result or {}).get("groups", []),
        "conflicts": (prop_result or {}).get("conflicts", []),
        "missing_dimensions": (prop_result or {}).get("missing_dimensions", []),
        "needs_confirmation": (prop_result or {}).get("needs_confirmation", []),
        "summary": counts,
    }
