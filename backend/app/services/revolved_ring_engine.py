"""Phase 17 — generic stepped hollow revolved ring/hub builder (pure).

Builds a stepped inner profile for a single-OD axisymmetric ring/hub
from *bound* callouts (role already assigned upstream) plus view
evidence, or refuses with ONE precise clarification question.  It never
picks between ambiguous assignments, never drops a supplied explicit
dimension, and never invents a missing one: every supplied diameter /
axial is either consumed in the emitted profile or named in a refusal.

This module is pure (stdlib only, no CAD kernel, no I/O).  Routing /
extraction live elsewhere; the coordinator feeds bound callouts in and
hands the emitted ``feature_graph`` to the existing multiview builder
(``spec.part_type == "multiview_feature_graph"``), whose revolve
segments are ``{x0, x1, r_in, r_out}`` with axial ``x`` and
``revolve_axis`` in {X, Y, Z}.  Segments here use x=0 at the bottom
face, x=height at the top face, ``revolve_axis == "Z"``.

INTEGRATION INTERFACE (coordinator contract)
--------------------------------------------
Input dict::

    {
      "diameters": [                      # each role at most once
        {"role": "outer"|"bore"|"counterbore"|"opening"|"groove",
         "value_mm": float,               # diameter, mm, > 0
         "confidence": float,             # 0..1, must be >= 0.80
         "raw_text": str,                 # as read, e.g. "Ø52 H7"
         "datum": "top"|"bottom"|None},   # face it opens from (optional;
                                          #  required-ness is on axials)
        ...],
      "axials": [                         # each role at most once
        {"role": "height"|"bore_depth"|"counterbore_depth"
                 |"opening_depth"|"groove_width"|"groove_position",
         "value_mm": float, "confidence": float, "raw_text": str,
         "datum": "top"|"bottom"|None},   # face the depth/position is
                                          #  measured from; REQUIRED for
                                          #  every depth/position role
        ...],
      "evidence": {"concentric_circles": int|None,
                   "section_view": bool},
    }

Semantics:
  * ``outer`` + ``bore`` + ``height`` are the minimum buildable set
    (through bore).  Single outer diameter only: a second ``outer``
    (stepped OD) is refused, not merged.
  * ``bore_depth`` (with datum): bore occupies that depth from the
    datum face; the remaining span must be explained by ``opening``
    (its depth derived as height-bore_depth, or given as
    ``opening_depth`` and then required to tile exactly).
  * ``counterbore`` needs ``counterbore_depth``+datum, must satisfy
    bore < counterbore < outer, and must lie inside the bore span.
  * ``opening`` is a reduced step diameter (opening < bore): either
    the remainder opposite a depth-limited bore, or an
    ``opening_depth``+datum step into a through bore.
  * ``groove`` is an internal groove in the bore wall: needs groove
    diameter (bore < groove < outer), ``groove_width`` and
    ``groove_position``+datum, where position is the distance from
    the datum face to the groove edge nearest that face.  The groove
    span must lie strictly inside the bore-diameter region.
  * Evidence: at least one of (concentric_circles >= 2, section_view)
    must hold, and concentric_circles must not exceed the number of
    supplied diameters (an extra circle is an unexplained feature).
    Fewer circles than diameters is allowed (a groove/counterbore
    diameter may be bound from the section alone).
  * Any unknown role, duplicate role, confidence < 0.80, missing
    datum on a depth/position, ordering violation, unexplained axial
    span, or segment <= 0.05 mm wide (the CAD builder drops those
    silently) is a refusal naming the offending item.

Output, buildable::

    {"status": "buildable",
     "feature_graph": {"source": "revolved_ring_section",
                       "revolve_axis": "Z",
                       "revolve_segments": [{"x0","x1","r_in","r_out"}...]},
     "bound_dimensions": [{"kind","role","raw_text","value_mm",
                           "modeled_value_mm","datum","confidence"}...],
     "derived_dimensions": [{"role","value_mm","derivation"}...],
     "feature_count": int,   # outer + bore + each of counterbore /
                             # opening / groove present
     "segment_count": int,
     "envelope": {"outer_diameter_mm": float, "height_mm": float},
     "checks": [...],        # verify_segments() output, all "pass"
     "spec_hint": {"part_type": "multiview_feature_graph",
                   "length","width","height","outer_diameter",
                   "inner_diameter"}}

Output, refusal (exactly one question; fix it and re-ask)::

    {"status": "needs_clarification",
     "reason_code": str,     # machine-readable, see _refuse call sites
     "question": str,        # the one precise question for the user
     "offending": [str...],  # raw_texts / role labels involved
     "unconsumed": [str...]} # supplied items not modeled (may be [])

``verify_segments(segments, bound_dimensions)`` independently
re-derives every bound diameter/axial from segment geometry alone and
returns checks ``{name, role, raw_text, expected_mm, modeled_mm,
delta_mm, tolerance_mm, status}``; buildable output is only emitted
when every check passes within 0.1 mm.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

CONFIDENCE_MIN = 0.80
TOL_MM = 0.1
# cad_engine._build_multiview_feature_graph drops segments with
# x1 <= x0 + 0.05 and clamps r_in >= r_out; both would silently change
# the part, so profiles that would trigger them are refused here.
MIN_SEGMENT_WIDTH_MM = 0.05

DIAMETER_ROLES = ("outer", "bore", "counterbore", "opening", "groove")
AXIAL_ROLES = ("height", "bore_depth", "counterbore_depth",
               "opening_depth", "groove_width", "groove_position")
_DATUMS = ("top", "bottom")


def _refuse(reason_code: str, question: str,
            offending: Optional[List[str]] = None,
            unconsumed: Optional[List[str]] = None) -> Dict[str, Any]:
    return {
        "status": "needs_clarification",
        "reason_code": reason_code,
        "question": question,
        "offending": list(offending or []),
        "unconsumed": list(unconsumed or []),
    }


def _label(item: Dict[str, Any]) -> str:
    raw = str(item.get("raw_text") or "").strip()
    return raw if raw else f"{item.get('role')}={item.get('value_mm')}"


def _normalize(items: Any, kind: str, roles: Tuple[str, ...]):
    """Validate one callout list. Returns (by_role, refusal|None)."""
    if items is None:
        items = []
    if not isinstance(items, list):
        return None, _refuse(
            "malformed_input",
            f"The {kind} callouts were not a list; please re-supply the "
            f"bound {kind} dimensions with their roles?")
    by_role: Dict[str, Dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            return None, _refuse(
                "malformed_input",
                f"A {kind} callout was not a structured item; please "
                f"re-supply it with role, value, confidence and raw text?")
        role = item.get("role")
        if role not in roles:
            return None, _refuse(
                "unconsumed_dimension",
                f"Dimension '{_label(item)}' has role '{role}', which this "
                f"ring/hub class cannot model; what feature does it "
                f"describe, or should it be excluded?",
                offending=[_label(item)], unconsumed=[_label(item)])
        if role in by_role:
            return None, _refuse(
                "duplicate_role",
                f"Two {kind} dimensions claim the '{role}' role "
                f"('{_label(by_role[role])}' and '{_label(item)}'); which "
                f"one is the {role}, or are they the same callout read "
                f"twice?",
                offending=[_label(by_role[role]), _label(item)],
                unconsumed=[_label(by_role[role]), _label(item)])
        value = item.get("value_mm")
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(float(value)) or float(value) <= 0):
            return None, _refuse(
                "invalid_value",
                f"Dimension '{_label(item)}' ({role}) has no positive "
                f"millimetre value; what is its value?",
                offending=[_label(item)], unconsumed=[_label(item)])
        conf = item.get("confidence")
        if (not isinstance(conf, (int, float)) or isinstance(conf, bool)
                or not math.isfinite(float(conf))
                or float(conf) < CONFIDENCE_MIN):
            shown = "missing" if conf is None else f"{float(conf):.2f}" \
                if isinstance(conf, (int, float)) else str(conf)
            return None, _refuse(
                "low_confidence",
                f"Dimension '{_label(item)}' ({role} = {float(value):g} mm) "
                f"was read with confidence {shown}, below the "
                f"{CONFIDENCE_MIN:.2f} gate; please confirm its value and "
                f"role before it is modeled?",
                offending=[_label(item)], unconsumed=[_label(item)])
        datum = item.get("datum")
        if datum is not None and datum not in _DATUMS:
            return None, _refuse(
                "invalid_datum",
                f"Dimension '{_label(item)}' ({role}) has datum "
                f"'{datum}'; is it measured from the top face or the "
                f"bottom face?",
                offending=[_label(item)], unconsumed=[_label(item)])
        by_role[role] = {
            "kind": kind, "role": role, "value_mm": float(value),
            "confidence": float(conf),
            "raw_text": str(item.get("raw_text") or ""),
            "datum": datum,
        }
    return by_role, None


def _span_from_datum(depth: float, datum: str, height: float):
    """Axial interval [x0, x1] (x=0 bottom) for a depth from a face."""
    if datum == "bottom":
        return (0.0, depth)
    return (height - depth, height)


def build_revolved_ring(payload: Any) -> Dict[str, Any]:
    """Decide buildable stepped profile vs one clarification question."""
    if not isinstance(payload, dict):
        return _refuse("malformed_input",
                       "No structured bound callouts were supplied; "
                       "please supply diameters, axials and evidence?")
    dias, refusal = _normalize(payload.get("diameters"), "diameter",
                               DIAMETER_ROLES)
    if refusal:
        return refusal
    axials, refusal = _normalize(payload.get("axials"), "axial",
                                 AXIAL_ROLES)
    if refusal:
        return refusal

    # --- evidence gate -------------------------------------------------
    evidence = payload.get("evidence") or {}
    if not isinstance(evidence, dict):
        evidence = {}
    circles = evidence.get("concentric_circles")
    section = evidence.get("section_view") is True
    if circles is not None and (not isinstance(circles, int)
                                or isinstance(circles, bool) or circles < 0):
        return _refuse("malformed_input",
                       "The concentric-circle count was not a "
                       "non-negative integer; how many concentric "
                       "circles does the end view show?")
    if circles is not None and circles > len(dias):
        return _refuse(
            "unexplained_circle",
            f"The end view shows {circles} concentric circles but only "
            f"{len(dias)} diameter(s) are bound; what diameter/feature "
            f"is the extra circle?",
            unconsumed=[f"{circles - len(dias)} unexplained concentric "
                        f"circle(s)"])
    if not section and not (circles is not None and circles >= 2):
        return _refuse(
            "insufficient_evidence",
            "Neither a section view nor at least two concentric circles "
            "support an axisymmetric ring/hub; which view establishes "
            "that this part is revolved about one axis?")

    # --- required minimum ----------------------------------------------
    for role, kind, pool in (("outer", "diameter", dias),
                             ("bore", "diameter", dias),
                             ("height", "axial", axials)):
        if role not in pool:
            return _refuse(
                "missing_dimension",
                f"The {role} {kind} is not bound; what is the {role} "
                f"{kind} in millimetres?",
                unconsumed=[_label(i) for i in
                            list(dias.values()) + list(axials.values())])

    od = dias["outer"]["value_mm"]
    bore = dias["bore"]["value_mm"]
    height = axials["height"]["value_mm"]

    # --- companion-dimension completeness (nothing half-specified) -----
    # (diameter role, required axials) and the reverse direction, so a
    # depth/width without its diameter is unconsumed, never ignored.
    companions = [
        ("counterbore", ("counterbore_depth",)),
        ("groove", ("groove_width", "groove_position")),
    ]
    for dia_role, needed in companions:
        if dia_role in dias:
            for ax_role in needed:
                if ax_role not in axials:
                    return _refuse(
                        "missing_dimension",
                        f"The {dia_role} diameter "
                        f"'{_label(dias[dia_role])}' is bound but its "
                        f"{ax_role.replace('_', ' ')} is not; what is "
                        f"the {ax_role.replace('_', ' ')} in millimetres "
                        f"and from which face is it measured?",
                        offending=[_label(dias[dia_role])],
                        unconsumed=[_label(dias[dia_role])])
        else:
            for ax_role in needed:
                if ax_role in axials:
                    return _refuse(
                        "unconsumed_dimension",
                        f"Axial dimension '{_label(axials[ax_role])}' "
                        f"({ax_role}) is bound but no {dia_role} diameter "
                        f"is; what is the {dia_role} diameter, or does "
                        f"this dimension belong to another feature?",
                        offending=[_label(axials[ax_role])],
                        unconsumed=[_label(axials[ax_role])])
    if "opening_depth" in axials and "opening" not in dias:
        return _refuse(
            "unconsumed_dimension",
            f"Axial dimension '{_label(axials['opening_depth'])}' "
            f"(opening_depth) is bound but no opening diameter is; what "
            f"is the opening diameter, or does this dimension belong to "
            f"another feature?",
            offending=[_label(axials["opening_depth"])],
            unconsumed=[_label(axials["opening_depth"])])

    # --- datum required on every depth/position ------------------------
    for ax_role in ("bore_depth", "counterbore_depth", "opening_depth",
                    "groove_position"):
        if ax_role in axials and axials[ax_role]["datum"] is None:
            return _refuse(
                "missing_datum",
                f"Axial dimension '{_label(axials[ax_role])}' "
                f"({ax_role} = {axials[ax_role]['value_mm']:g} mm) has "
                f"no datum face; is it measured from the top face or "
                f"the bottom face?",
                offending=[_label(axials[ax_role])],
                unconsumed=[_label(axials[ax_role])])

    # --- ordering sanity ------------------------------------------------
    def _order(msg: str, *items: Dict[str, Any]):
        return _refuse("ordering_violation", msg,
                       offending=[_label(i) for i in items],
                       unconsumed=[_label(i) for i in items])

    if bore >= od - TOL_MM:
        return _order(
            f"The bore '{_label(dias['bore'])}' ({bore:g} mm) is not "
            f"smaller than the outer diameter '{_label(dias['outer'])}' "
            f"({od:g} mm) by more than {TOL_MM:g} mm; which value or "
            f"role assignment is wrong?",
            dias["bore"], dias["outer"])
    for role, lo_name, lo in (("counterbore", "bore", bore),
                              ("groove", "bore", bore)):
        if role in dias:
            v = dias[role]["value_mm"]
            if v <= lo + TOL_MM or v >= od - TOL_MM:
                return _order(
                    f"The {role} diameter '{_label(dias[role])}' "
                    f"({v:g} mm) must lie between the {lo_name} "
                    f"({lo:g} mm) and the outer diameter ({od:g} mm); "
                    f"which value or role assignment is wrong?",
                    dias[role])
    if "opening" in dias:
        v = dias["opening"]["value_mm"]
        if v >= bore - TOL_MM:
            return _order(
                f"The opening diameter '{_label(dias['opening'])}' "
                f"({v:g} mm) is not smaller than the bore ({bore:g} mm) "
                f"by more than {TOL_MM:g} mm, so it is not a reduced "
                f"opening step; is it a counterbore instead, or is a "
                f"value wrong?",
                dias["opening"], dias["bore"])
    if ("groove" in dias and "counterbore" in dias
            and abs(dias["groove"]["value_mm"]
                    - dias["counterbore"]["value_mm"]) <= TOL_MM):
        return _order(
            f"The groove diameter '{_label(dias['groove'])}' equals the "
            f"counterbore diameter '{_label(dias['counterbore'])}' "
            f"within {TOL_MM:g} mm, so the two features cannot be told "
            f"apart in the profile; which value or role is wrong?",
            dias["groove"], dias["counterbore"])
    for ax_role in ("bore_depth", "counterbore_depth", "opening_depth",
                    "groove_width", "groove_position"):
        if ax_role in axials and axials[ax_role]["value_mm"] > height + TOL_MM:
            return _order(
                f"Axial dimension '{_label(axials[ax_role])}' "
                f"({ax_role} = {axials[ax_role]['value_mm']:g} mm) "
                f"exceeds the overall height ({height:g} mm); which "
                f"value is wrong?",
                axials[ax_role], axials["height"])

    # --- inner profile intervals: list of [x0, x1, diameter, role] -----
    derived: List[Dict[str, Any]] = []
    if "bore_depth" in axials:
        bd_item = axials["bore_depth"]
        if bd_item["value_mm"] >= height - TOL_MM:
            return _order(
                f"The bore depth '{_label(bd_item)}' "
                f"({bd_item['value_mm']:g} mm) reaches the full height "
                f"({height:g} mm); is the bore through, with no "
                f"remaining step?",
                bd_item, axials["height"])
        bore_span = _span_from_datum(bd_item["value_mm"],
                                     bd_item["datum"], height)
    else:
        bore_span = (0.0, height)
    profile: List[List[Any]] = [[bore_span[0], bore_span[1], bore, "bore"]]

    # Opening: remainder opposite a depth-limited bore, or a step into
    # a through bore.  Anything else leaves a gap/overlap unexplained.
    if "opening" in dias:
        opening = dias["opening"]["value_mm"]
        if "bore_depth" in axials:
            remainder = height - axials["bore_depth"]["value_mm"]
            if "opening_depth" in axials:
                od_item = axials["opening_depth"]
                if abs(od_item["value_mm"] - remainder) > TOL_MM:
                    return _order(
                        f"The bore depth "
                        f"('{_label(axials['bore_depth'])}', "
                        f"{axials['bore_depth']['value_mm']:g} mm) and "
                        f"opening depth ('{_label(od_item)}', "
                        f"{od_item['value_mm']:g} mm) do not add up to "
                        f"the height ({height:g} mm), leaving an "
                        f"unexplained axial span; which value is wrong?",
                        axials["bore_depth"], od_item, axials["height"])
                if od_item["datum"] == axials["bore_depth"]["datum"]:
                    return _order(
                        f"The bore depth and opening depth are both "
                        f"measured from the {od_item['datum']} face, so "
                        f"they overlap instead of tiling the height; "
                        f"from which face is each measured?",
                        axials["bore_depth"], od_item)
            else:
                derived.append({
                    "role": "opening_depth", "value_mm": remainder,
                    "derivation": "height - bore_depth"})
            if bore_span[0] <= TOL_MM:      # bore from bottom
                profile.append([bore_span[1], height, opening, "opening"])
            else:                            # bore from top
                profile.append([0.0, bore_span[0], opening, "opening"])
        elif "opening_depth" in axials:
            od_item = axials["opening_depth"]
            if od_item["value_mm"] >= height - TOL_MM:
                return _order(
                    f"The opening depth '{_label(od_item)}' "
                    f"({od_item['value_mm']:g} mm) reaches the full "
                    f"height ({height:g} mm), leaving no bore region; "
                    f"which value or role is wrong?",
                    od_item, axials["height"])
            span = _span_from_datum(od_item["value_mm"], od_item["datum"],
                                    height)
            profile = _override(profile, span, opening, "opening")
        else:
            return _refuse(
                "missing_dimension",
                f"The opening diameter '{_label(dias['opening'])}' is "
                f"bound but neither an opening depth nor a bore depth "
                f"locates its step; how deep is the opening and from "
                f"which face?",
                offending=[_label(dias["opening"])],
                unconsumed=[_label(dias["opening"])])
    elif "bore_depth" in axials:
        remainder = height - axials["bore_depth"]["value_mm"]
        return _refuse(
            "missing_dimension",
            f"The bore depth '{_label(axials['bore_depth'])}' leaves "
            f"{remainder:g} mm of the {height:g} mm height with no "
            f"bound inner diameter; what diameter is the remaining "
            f"span (opening/step)?",
            offending=[_label(axials["bore_depth"])],
            unconsumed=[_label(axials["bore_depth"])])

    # Counterbore: override inside the bore span only.
    if "counterbore" in dias:
        cb_item = axials["counterbore_depth"]
        if cb_item["value_mm"] >= height - TOL_MM:
            return _order(
                f"The counterbore depth '{_label(cb_item)}' "
                f"({cb_item['value_mm']:g} mm) reaches the full height "
                f"({height:g} mm), leaving no bore region; which value "
                f"or role is wrong?",
                cb_item, axials["height"])
        span = _span_from_datum(cb_item["value_mm"], cb_item["datum"],
                                height)
        if span[0] < bore_span[0] - TOL_MM or span[1] > bore_span[1] + TOL_MM:
            return _order(
                f"The counterbore '{_label(dias['counterbore'])}' "
                f"(depth {_label(cb_item)} from the {cb_item['datum']} "
                f"face) extends beyond the bore span "
                f"[{bore_span[0]:g}, {bore_span[1]:g}] mm into a "
                f"different-diameter region; which depth, datum or "
                f"role is wrong?",
                dias["counterbore"], cb_item)
        profile = _override(profile, span,
                            dias["counterbore"]["value_mm"], "counterbore")

    # Groove: strictly inside a bore-diameter region.
    if "groove" in dias:
        gw = axials["groove_width"]["value_mm"]
        gp_item = axials["groove_position"]
        gp = gp_item["value_mm"]
        if gp_item["datum"] == "bottom":
            span = (gp, gp + gw)
        else:
            span = (height - gp - gw, height - gp)
        if span[0] <= TOL_MM or span[1] >= height - TOL_MM:
            return _order(
                f"The groove (width '{_label(axials['groove_width'])}', "
                f"position '{_label(gp_item)}' from the "
                f"{gp_item['datum']} face) reaches a face of the "
                f"{height:g} mm height, so it is not an internal "
                f"groove; which value or datum is wrong?",
                axials["groove_width"], gp_item)
        host = [seg for seg in profile
                if seg[3] == "bore"
                and seg[0] + TOL_MM < span[0]
                and span[1] < seg[1] - TOL_MM]
        if not host:
            return _order(
                f"The groove (width '{_label(axials['groove_width'])}', "
                f"position '{_label(gp_item)}' from the "
                f"{gp_item['datum']} face, spanning "
                f"[{span[0]:g}, {span[1]:g}] mm from the bottom) does "
                f"not lie strictly inside the bore-diameter region, so "
                f"it would cut a step/counterbore/opening wall instead "
                f"of the bore wall; which value or datum is wrong?",
                dias["groove"], axials["groove_width"], gp_item)
        profile = _override(profile, span, dias["groove"]["value_mm"],
                            "groove")

    # --- segments --------------------------------------------------------
    profile.sort(key=lambda s: s[0])
    segments: List[Dict[str, float]] = []
    for x0, x1, dia, _role in profile:
        seg = {"x0": float(x0), "x1": float(x1),
               "r_in": dia / 2.0, "r_out": od / 2.0}
        if (segments and abs(segments[-1]["x1"] - seg["x0"]) <= 1e-9
                and abs(segments[-1]["r_in"] - seg["r_in"]) <= 1e-9):
            segments[-1]["x1"] = seg["x1"]
        else:
            segments.append(seg)
    # Coverage / contiguity / sliver guards (never silently dropped).
    cursor = 0.0
    for seg in segments:
        if abs(seg["x0"] - cursor) > TOL_MM:
            return _refuse(
                "unexplained_span",
                f"The inner profile has an unexplained axial gap "
                f"between {cursor:g} mm and {seg['x0']:g} mm from the "
                f"bottom face; what diameter occupies that span?")
        if seg["x1"] - seg["x0"] <= MIN_SEGMENT_WIDTH_MM:
            return _refuse(
                "segment_too_thin",
                f"A profile step is only {seg['x1'] - seg['x0']:g} mm "
                f"wide (at {seg['x0']:g} mm from the bottom), at/below "
                f"the {MIN_SEGMENT_WIDTH_MM:g} mm modelling floor, so "
                f"it would be dropped silently; please confirm the "
                f"depths that create this step?")
        cursor = seg["x1"]
    if abs(cursor - height) > TOL_MM:
        return _refuse(
            "unexplained_span",
            f"The inner profile covers {cursor:g} mm of the "
            f"{height:g} mm height; what diameter occupies the "
            f"remaining span?")

    bound: List[Dict[str, Any]] = []
    for pool in (dias, axials):
        for item in pool.values():
            bound.append({**item, "modeled_value_mm": item["value_mm"]})

    checks = verify_segments(segments, bound)
    failed = [c for c in checks if c["status"] != "pass"]
    if failed:
        first = failed[0]
        return _refuse(
            "verification_failed",
            f"Internal verification failed for '{first['raw_text']}' "
            f"({first['role']}): bound {first['expected_mm']} mm vs "
            f"modeled {first['modeled_mm']} mm; please confirm this "
            f"dimension before modelling?",
            offending=[first["raw_text"] or first["role"]],
            unconsumed=[first["raw_text"] or first["role"]])

    feature_count = 2 + sum(1 for r in ("counterbore", "opening", "groove")
                            if r in dias)
    return {
        "status": "buildable",
        "feature_graph": {
            "source": "revolved_ring_section",
            "revolve_axis": "Z",
            "revolve_segments": segments,
        },
        "bound_dimensions": bound,
        "derived_dimensions": derived,
        "feature_count": feature_count,
        "segment_count": len(segments),
        "envelope": {"outer_diameter_mm": od, "height_mm": height},
        "checks": checks,
        "spec_hint": {
            "part_type": "multiview_feature_graph",
            "length": od, "width": od, "height": height,
            "outer_diameter": od, "inner_diameter": bore,
        },
    }


def _override(profile: List[List[Any]], span: Tuple[float, float],
              dia: float, role: str) -> List[List[Any]]:
    """Replace inner diameter over ``span``; keep the pieces outside."""
    out: List[List[Any]] = []
    for x0, x1, d, r in profile:
        if x1 <= span[0] + 1e-9 or x0 >= span[1] - 1e-9:
            out.append([x0, x1, d, r])
            continue
        if x0 < span[0] - 1e-9:
            out.append([x0, span[0], d, r])
        if x1 > span[1] + 1e-9:
            out.append([span[1], x1, d, r])
    out.append([span[0], span[1], dia, role])
    out.sort(key=lambda s: s[0])
    return out


def verify_segments(segments: Any,
                    bound_dimensions: Any) -> List[Dict[str, Any]]:
    """Re-derive each bound dimension from segment geometry alone.

    Returns one check per bound dimension plus structural checks
    (contiguous coverage, r_in < r_out, constant r_out).  A dimension
    that cannot be found in the segments fails; nothing is assumed.
    """
    checks: List[Dict[str, Any]] = []

    def add(name, role, raw, expected, modeled):
        delta = (None if modeled is None
                 else abs(float(modeled) - float(expected)))
        checks.append({
            "name": name, "role": role, "raw_text": raw or "",
            "expected_mm": expected, "modeled_mm": modeled,
            "delta_mm": delta, "tolerance_mm": TOL_MM,
            "status": "pass" if delta is not None and delta <= TOL_MM
                      else "fail",
        })

    segs: List[Dict[str, float]] = []
    if isinstance(segments, list):
        for s in segments:
            if isinstance(s, dict):
                try:
                    segs.append({k: float(s[k])
                                 for k in ("x0", "x1", "r_in", "r_out")})
                except (KeyError, TypeError, ValueError):
                    pass
    segs.sort(key=lambda s: s["x0"])
    if not segs:
        add("segments_present", "structure", "", 1, 0)
        return checks

    x_lo = min(s["x0"] for s in segs)
    x_hi = max(s["x1"] for s in segs)
    height = x_hi - x_lo
    cursor = x_lo
    contiguous = True
    for s in segs:
        if abs(s["x0"] - cursor) > TOL_MM or s["x1"] <= s["x0"]:
            contiguous = False
        cursor = max(cursor, s["x1"])
    add("contiguous_coverage", "structure", "", height,
        (cursor - x_lo) if contiguous else None)
    add("inner_below_outer", "structure", "", 1,
        1 if all(0 <= s["r_in"] < s["r_out"] for s in segs) else 0)
    r_outs = [s["r_out"] for s in segs]
    add("constant_outer_radius", "structure", "", max(r_outs),
        min(r_outs))

    bound = bound_dimensions if isinstance(bound_dimensions, list) else []
    dia_by_role = {b.get("role"): float(b["value_mm"]) for b in bound
                   if isinstance(b, dict) and b.get("kind") == "diameter"
                   and isinstance(b.get("value_mm"), (int, float))}
    # Every segment's inner diameter must be a bound diameter: an
    # unexplained step diameter fails even if each bound diameter
    # also appears somewhere else in the profile.
    inner_bound = [v for r, v in dia_by_role.items() if r != "outer"]
    explained = sum(
        1 for s in segs
        if any(abs(2 * s["r_in"] - v) <= TOL_MM for v in inner_bound))
    add("all_segment_diameters_bound", "structure", "",
        len(segs), explained)

    def extent_of_dia(dia: float):
        """(total width, spans) of segments at this inner diameter."""
        spans = [(s["x0"], s["x1"]) for s in segs
                 if abs(2 * s["r_in"] - dia) <= TOL_MM]
        return sum(b - a for a, b in spans), spans

    for b in bound:
        if not isinstance(b, dict):
            continue
        role, raw = b.get("role"), b.get("raw_text") or ""
        value = b.get("value_mm")
        if not isinstance(value, (int, float)):
            add(f"bound_{role}", role, raw, value, None)
            continue
        value = float(value)
        modeled: Optional[float] = None
        if b.get("kind") == "diameter":
            if role == "outer":
                modeled = 2 * max(r_outs)
            else:
                _w, spans = extent_of_dia(value)
                modeled = value if spans else None
                if spans:  # report the actual segment diameter
                    modeled = 2 * next(
                        s["r_in"] for s in segs
                        if abs(2 * s["r_in"] - value) <= TOL_MM)
        elif role == "height":
            modeled = height
        elif role in ("counterbore_depth", "opening_depth",
                      "groove_width"):
            dia_role = {"counterbore_depth": "counterbore",
                        "opening_depth": "opening",
                        "groove_width": "groove"}[role]
            dia = dia_by_role.get(dia_role)
            if dia is not None:
                width, spans = extent_of_dia(dia)
                modeled = width if spans else None
        elif role == "bore_depth":
            # Bore span including counterbore/groove overrides between
            # the datum face and the far edge of the bore region.
            bore = dia_by_role.get("bore")
            datum = b.get("datum")
            if bore is not None and datum in _DATUMS:
                _w, spans = extent_of_dia(bore)
                if spans:
                    if datum == "bottom":
                        modeled = max(s[1] for s in spans) - x_lo
                        # extend over overrides touching the datum side
                        inner = [s for s in segs if s["x0"] < modeled + x_lo]
                        modeled = max([modeled] + [s["x1"] - x_lo
                                                   for s in inner
                                                   if s["x0"] <= x_lo + TOL_MM])
                    else:
                        modeled = x_hi - min(s[0] for s in spans)
                        inner = [s for s in segs
                                 if s["x1"] > x_hi - modeled]
                        modeled = max([modeled] + [x_hi - s["x0"]
                                                   for s in inner
                                                   if s["x1"] >= x_hi - TOL_MM])
        elif role == "groove_position":
            groove = dia_by_role.get("groove")
            datum = b.get("datum")
            if groove is not None and datum in _DATUMS:
                _w, spans = extent_of_dia(groove)
                if spans:
                    modeled = (min(s[0] for s in spans) - x_lo
                               if datum == "bottom"
                               else x_hi - max(s[1] for s in spans))
        add(f"bound_{role}", role, raw, value, modeled)
    return checks
