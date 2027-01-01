"""Phase 31 catalog-class builders from bound variant rows.

A parametric catalog sheet (flange unit, pillow block, hub, bracket,
linear block) dimensioned by symbols keyed to a size table used to
route to a seeded 100x60x12 plate placeholder even after the engineer
selected a variant row: envelope roles were never tagged from the
row, so no builder could bind.

This module is a pure, generic role solver. Inputs are the bound
row values (mm, engineer-confirmed variant), the depiction evidence
already extracted (symbol dimension spans with axis/view, diameter
leaders, quantity callouts, sheet texts) and the recognized catalog
class. Roles bind only on corroborated evidence:

- envelope length/width/height: standard envelope symbols (L/W/H,
  a/b oval pair, A/B/C bracket legs, D hub OD + L axial) whose
  values satisfy the class value relations (spacing inside
  envelope, thickness below envelope, hole diameter below spacing);
  span axis/view evidence is recorded when present and a symbol
  whose span evidence contradicts the role (e.g. an "L" dimensioned
  only as a short vertical span in a side view) does not bind.
- hole pattern: quantity callout (``4-N``, ``4xN``, ``4-Mxl``) or
  class hole-count evidence (square flange 4, oval/two-bolt 2)
  plus a spacing symbol and a hole-diameter symbol.
- bore/boss: diameter-leader symbol or bore symbol; boss height
  only as total-height minus flange-thickness when both bind.

Every symbol not modeled exactly stays in ``remaining_symbols``
and in the one precise blocking question -- nothing is consumed by
name alone, and a candidate with no unique envelope returns None
(the seeded placeholder + its question stand).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# Standard catalog symbol conventions per role. A name is a
# candidate only; value relations + span evidence decide.
_ENVELOPE_NAMES = {
    "length": ("L", "a", "A"),
    "width": ("W", "b", "B"),
    "height": ("H",),
}
_THICKNESS_NAMES = ("A1", "t", "T", "g", "s1", "T1", "H1", "th")
_SPACING_NAMES = ("J", "e", "C", "B", "E")
_HOLE_DIA_NAMES = ("N", "s", "S", "d1", "d")
_BORE_NAMES = ("d", "d1", "D1")
_TOTAL_HEIGHT_NAMES = ("A", "Z", "A0")


def _span_evidence(dims: List[Dict[str, Any]],
                   values: Optional[Dict[str, float]] = None
                   ) -> Dict[str, List[Dict[str, Any]]]:
    """Symbol -> depiction span records (axis/view/kind/endpoints).

    Phase 38: quantity/diameter/fit/confusable label forms resolve
    to the bound row symbol, and span endpoints (tip1/tip2) ride
    along so target geometry can identify the dimensioned feature.
    """
    out: Dict[str, List[Dict[str, Any]]] = {}
    for d in dims or []:
        raw = str(d.get("raw_text") or "").strip()
        sym = str(d.get("symbol") or "").strip()
        if values:
            from app.services.symbol_span_binding import (
                parse_symbol_label)
            parsed = parse_symbol_label(sym or raw, values)
            if parsed:
                sym = parsed["symbol"]
            elif sym not in values:
                continue
        elif not sym:
            sym = raw.lstrip("Øø∅φΦ⌀").strip()
        if not sym or len(sym) > 3:
            continue
        out.setdefault(sym, []).append({
            "axis": d.get("axis"), "view": d.get("view_type"),
            "kind": d.get("kind"), "value": d.get("value"),
            "quantity": d.get("quantity"),
            "tip1": d.get("tip1"), "tip2": d.get("tip2"),
            "measured_span_pt": d.get("measured_span_pt"),
            "span_arbitration": d.get("span_arbitration"),
        })
    return out


def _span_targets(spans: Dict[str, List[Dict[str, Any]]],
                  depiction: Optional[Dict[str, Any]]
                  ) -> Dict[str, List[Dict[str, Any]]]:
    """Phase 38: symbol -> span-endpoint target classifications."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    views = (depiction or {}).get("views") or []
    if not views:
        return out
    from app.services.symbol_span_binding import classify_span_target
    for sym, recs in spans.items():
        for rec in recs:
            if not rec.get("tip1") or not rec.get("tip2"):
                continue
            for view in views:
                hit = classify_span_target(
                    rec["tip1"], rec["tip2"],
                    circles=view.get("circles") or [],
                    view_bbox=view.get("bbox"))
                if hit:
                    out.setdefault(sym, []).append(
                        {**hit, "view": view.get("view_type")})
                    break
    return out


def _quantity_callouts(texts: List[str],
                       values: Dict[str, float]) -> Dict[str, int]:
    """Hole quantity per symbol from ``4-N`` / ``4xN`` / ``4-Mxl``."""
    out: Dict[str, int] = {}
    joined = " ".join(str(t) for t in texts or [])
    for m in re.finditer(r"\b([2-9]|1[0-2])\s*[-x×]\s*([A-Za-z][A-Za-z0-9]*)",
                         joined):
        sym = m.group(2)
        if sym in values:
            out[sym] = int(m.group(1))
    # Threaded-hole quantity: 4-Mxl / 4-Mx l (M = thread size symbol
    # or literal metric thread, l = thread depth symbol).
    m = re.search(r"\b([2-9])\s*[-x×]\s*M\s*[x×]\s*([A-Za-z])\b", joined)
    if m and "M" not in out:
        out["M"] = int(m.group(1))
    return out


def build_catalog_candidate(
    symbol_values: Optional[Dict[str, float]],
    dims: Optional[List[Dict[str, Any]]] = None,
    texts: Optional[List[str]] = None,
    recognized_class: Optional[str] = None,
    variant: Optional[str] = None,
    depiction: Optional[Dict[str, Any]] = None,
    confirmed_candidates: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    # Phase 34: engineer-confirmed depiction candidates.  Each entry
    # {candidate_id, role, value_mm, symbol?} must match a depiction
    # candidate generated in THIS run (same role, measured value or
    # symbol corroborating); the engineer may correct value_mm.
    # Confirmed geometry models feature-linked; everything else
    # stays blocking.  Auto runs pass nothing and are unchanged.
    values = {str(k): float(v) for k, v in (symbol_values or {}).items()
              if isinstance(v, (int, float)) and float(v) > 0}
    if len(values) < 3:
        return None
    texts = [str(t) for t in (texts or [])]
    joined = " ".join(texts).lower()
    spans = _span_evidence(dims or [], values)
    span_targets = _span_targets(spans, depiction)
    qty = _quantity_callouts(texts, values)
    roles: Dict[str, Tuple[str, float, str]] = {}
    consumed: set = set()

    def take(role: str, sym: str, evidence: str) -> float:
        roles[role] = (sym, values[sym], evidence)
        consumed.add(sym)
        return values[sym]

    def pick(names: Tuple[str, ...],
             exclude: Tuple[str, ...] = ()) -> Optional[str]:
        for n in names:
            if n in values and n not in consumed and n not in exclude:
                return n
        return None

    def span_note(sym: str) -> str:
        recs = spans.get(sym) or []
        if not recs:
            return "symbol-table role (no depiction span paired)"
        axes = sorted({str(r["axis"]) for r in recs if r.get("axis")})
        views = sorted({str(r["view"]) for r in recs if r.get("view")})
        targets = sorted({str(t.get("target"))
                          for t in span_targets.get(sym) or []})
        return (f"depiction span axis {','.join(axes) or '?'} "
                f"view {','.join(views) or '?'}"
                + (f" target {','.join(targets)}" if targets
                   else ""))

    cls = recognized_class or ""
    if not cls:
        if re.search(r"pillow|plummer|bearing unit|mounted bearing", joined):
            cls = "pillow_block"
        elif re.search(r"flange", joined):
            cls = "flange_unit"
        elif re.search(r"\b(bushing|hub|collar|coupling)\b", joined):
            cls = "hub_bushing"
        elif re.search(r"\b(bracket|angle)\b", joined):
            cls = "bracket"
        elif re.search(r"\b(block|support|guideway|linear)\b", joined):
            cls = "block"

    part_type = "plate_with_holes"
    length = width = height = None
    wall = None

    # --- envelope by class shape -------------------------------------
    if cls == "bracket" and all(k in values for k in ("A", "B", "C", "t")):
        # Angle bracket: legs A/B, width C, thickness t.
        if values["t"] < min(values["A"], values["B"], values["C"]) / 3.0:
            length = take("length", "A", span_note("A"))
            width = take("width", "C", span_note("C"))
            height = take("height", "B", span_note("B"))
            wall = take("wall_thickness", "t", span_note("t"))
            part_type = "l_bracket"
    if length is None and cls in ("flange_unit", "flange") \
            and all(k in values for k in ("L", "M", "N", "R")) \
            and values["M"] > values["R"] > values["L"] > values["N"] \
            and spans.get("M") and spans.get("L"):
        # One-piece round flange: OD M, hub dia R, overall length
        # L, flange thickness N (span evidence required for M/L).
        od = take("outer_diameter", "M", span_note("M"))
        length = width = od
        height = take("thickness", "N", span_note("N"))
        part_type = "cylinder_flange"
        _round_flange = True
    else:
        _round_flange = False
    if length is None and cls == "hub_bushing" and "D" in values \
            and "L" in values and values["D"] > values["L"]:
        # Hub/collar: OD D, axial length L.
        od = take("outer_diameter", "D", span_note("D"))
        length = width = od
        height = take("height", "L", span_note("L"))
        part_type = "cylinder_flange"
    if length is None and cls in ("flange_unit", "flange") \
            and "H" in values and "L" in values \
            and values["H"] > values["L"] \
            and pick(_THICKNESS_NAMES):
        # Oval/rhombus flange: H is the long envelope axis, L the
        # short axis (spacing J sits between them).
        length = take("length", "H", span_note("H"))
        width = take("width", "L", span_note("L"))
        _t = pick(_THICKNESS_NAMES)
        height = take("thickness", _t, span_note(_t))
    if length is None and cls != "hub_bushing":
        l_sym = pick(("L", "a"))
        w_sym = pick(("W", "b"))
        h_sym = pick(("H",))
        t_sym = pick(_THICKNESS_NAMES)
        if l_sym and w_sym:
            length = take("length", l_sym, span_note(l_sym))
            width = take("width", w_sym, span_note(w_sym))
            if h_sym and values[h_sym] < max(length, width):
                height = take("height", h_sym, span_note(h_sym))
                part_type = "block" if cls in (
                    "pillow_block", "block") else "plate_with_holes"
            elif t_sym and values[t_sym] < min(length, width) / 2.0:
                height = take("thickness", t_sym, span_note(t_sym))
        elif l_sym and t_sym:
            # Square flange: one envelope symbol, face is square.
            length = width = take("length", l_sym, span_note(l_sym))
            roles["width"] = (l_sym, length, "square face (single "
                              "envelope symbol)")
            if values[t_sym] < length / 2.0:
                height = take("thickness", t_sym, span_note(t_sym))
            else:
                return None
        elif l_sym and h_sym and w_sym is None and "B" in values:
            length = take("length", l_sym, span_note(l_sym))
            height = take("height", h_sym, span_note(h_sym))
            width = take("width", "B", span_note("B"))
            part_type = "block"
    if length is None and span_targets:
        # Phase 38: nonstandard symbol names bind envelope roles
        # from span-endpoint target geometry alone: exactly one
        # H-axis and one V-axis envelope-target symbol in a plan
        # view, plus a thickness symbol below both.
        _env_h = [s_ for s_, ts in span_targets.items()
                  if s_ not in consumed and any(
                      t.get("target") == "envelope"
                      and t.get("axis") == "H" for t in ts)]
        _env_v = [s_ for s_, ts in span_targets.items()
                  if s_ not in consumed and any(
                      t.get("target") == "envelope"
                      and t.get("axis") == "V" for t in ts)]
        _t38 = pick(_THICKNESS_NAMES)
        if len(_env_h) == 1 and len(_env_v) == 1 \
                and _env_h[0] != _env_v[0] and _t38 \
                and values[_t38] < min(values[_env_h[0]],
                                       values[_env_v[0]]) / 2.0:
            length = take("length", _env_h[0], span_note(_env_h[0]))
            width = take("width", _env_v[0], span_note(_env_v[0]))
            height = take("thickness", _t38, span_note(_t38))
    if length is None and all(k in values for k in ("X", "Y", "Z")) \
            and values["Z"] < min(values["X"], values["Y"]) / 2.0 \
            and qty:
        # X/Y/Z catalog triple: envelope axes + thickness, only with
        # a quantity hole callout corroborating the plate reading.
        length = take("length", "X", span_note("X"))
        width = take("width", "Y", span_note("Y"))
        height = take("thickness", "Z", span_note("Z"))
    if length is None and spans:
        # Phase 40: nonstandard symbol names bind envelope roles from
        # depiction span axes + value relations: exactly one H-axis
        # and one V-axis symbol dimensioned in a plan/top view, both
        # among the largest row values (nothing unexplained larger),
        # plus a thickness symbol below both (named, or the unique
        # remaining small symbol with a front/side-view span). A
        # second H/V symbol or a larger unexplained symbol refuses.
        def _axis_syms(axis):
            out = []
            for sym, recs in spans.items():
                if sym in consumed or sym in qty:
                    continue
                if any(r.get("axis") == axis
                       and str(r.get("view") or "").lower()
                       in ("top", "plan", "") for r in recs):
                    out.append(sym)
            return out
        _h40, _v40 = _axis_syms("H"), _axis_syms("V")
        if len(_h40) == 1 and len(_v40) == 1 and _h40[0] != _v40[0]:
            _env40 = {_h40[0], _v40[0]}
            _env_min = min(values[s_] for s_ in _env40)
            _larger = [s_ for s_ in values
                       if s_ not in _env40 and s_ not in consumed
                       and values[s_] > max(values[s_] for s_ in _env40)]
            _t40 = pick(_THICKNESS_NAMES)
            if _t40 is None or values[_t40] >= _env_min / 2.0:
                _small = [s_ for s_ in values
                          if s_ not in _env40 and s_ not in consumed
                          and s_ not in qty
                          and values[s_] < _env_min / 2.0
                          and any(str(r.get("view") or "").lower()
                                  in ("front", "side", "elevation")
                                  for r in spans.get(s_) or [])]
                _t40 = _small[0] if len(_small) == 1 else None
            if _t40 and not _larger \
                    and values[_t40] < _env_min / 2.0:
                length = take("length", _h40[0],
                              span_note(_h40[0])
                              + "; span-axis envelope (Phase 40)")
                width = take("width", _v40[0],
                             span_note(_v40[0])
                             + "; span-axis envelope (Phase 40)")
                height = take("thickness", _t40, span_note(_t40))
    if length is None or width is None or height is None:
        return None
    if not (0 < height <= max(length, width) * 1.5):
        return None

    # --- hole pattern -------------------------------------------------
    holes: List[Dict[str, Any]] = []
    hole_sym = None
    hole_qty = None
    for sym, q in qty.items():
        if sym in values and sym not in consumed:
            hole_sym, hole_qty = sym, q
            break
    if hole_sym is None and cls in ("flange_unit", "flange"):
        cand = pick(("N", "s"))
        if cand:
            hole_sym = cand
            square = abs(length - width) <= 0.1
            hole_qty = 4 if square else 2
            if re.search(r"two[- ]bolt|2[- ]bolt", joined):
                hole_qty = 2
            elif re.search(r"four[- ]bolt|4[- ]bolt", joined):
                hole_qty = 4
    spacing_sym = None
    spacing = None
    spacing_y = None
    if hole_sym is not None:
        hole_dia = values[hole_sym]
        # Spacing: named symbol strictly inside the envelope and
        # larger than the hole diameter; two spacings (block pattern
        # C x B) when both bind inside their envelope axis.
        cands = []
        for n in _SPACING_NAMES:
            if n in values and n not in consumed and n != hole_sym \
                    and hole_dia < values[n] < max(length, width):
                cands.append(n)
        # Phase 40: a unique hole-spacing span target (endpoints at
        # equal-circle centers) is spacing evidence for any name.
        _sp40 = [s_ for s_, ts in span_targets.items()
                 if s_ not in consumed and s_ != hole_sym
                 and s_ not in cands
                 and hole_dia < values[s_] < max(length, width)
                 and any(t.get("target") == "hole_spacing"
                         for t in ts)]
        if len(_sp40) == 1:
            cands.insert(0, _sp40[0])
        if part_type == "block" and len(cands) >= 2:
            sx = next((n for n in cands if values[n] < length), None)
            sy = next((n for n in cands
                       if n != sx and values[n] < width), None)
            if sx and sy:
                spacing_sym = sx
                spacing = take("hole_spacing_x", sx, span_note(sx))
                spacing_y = take("hole_spacing_y", sy, span_note(sy))
        if spacing is None and cands:
            # Prefer the spacing whose span axis matches the long axis.
            spacing_sym = cands[0]
            spacing = take("hole_spacing", spacing_sym,
                           span_note(spacing_sym))
        if spacing is not None and hole_dia < spacing / 2.0:
            take("hole_diameter", hole_sym,
                 f"quantity {hole_qty}x{hole_sym} callout"
                 if hole_sym in qty else
                 f"{cls} hole-count evidence ({hole_qty}x)")
            if hole_qty == 4:
                sy = spacing_y if spacing_y is not None else spacing
                if spacing < length and sy < width or spacing_y is not None:
                    holes = [{"id": f"catalog_hole_{i + 1}",
                              "label": f"Catalog hole {hole_sym}",
                              "position_source": "engineer-confirmed",
                              "x": sx * spacing / 2.0,
                              "y": sy_ * sy / 2.0,
                              "diameter": hole_dia, "depth": None}
                             for i, (sx, sy_) in enumerate(
                                 [(a, b) for a in (-1, 1)
                                  for b in (-1, 1)])]
            elif hole_qty == 2 and spacing < length:
                holes = [{"id": f"catalog_hole_{i + 1}",
                          "label": f"Catalog hole {hole_sym}",
                          "position_source": "engineer-confirmed",
                          "x": sx * spacing / 2.0, "y": 0.0,
                          "diameter": hole_dia, "depth": None}
                         for i, sx in enumerate((-1, 1))]
            if not holes:
                # Pattern does not fit the envelope: unbind, keep
                # blocking rather than guessing positions.
                for role in ("hole_diameter", "hole_spacing",
                             "hole_spacing_x", "hole_spacing_y"):
                    if role in roles:
                        consumed.discard(roles[role][0])
                        del roles[role]
                hole_sym = None

    # --- bore / boss ---------------------------------------------------
    operations: List[Dict[str, Any]] = []
    bore_sym = None
    for n in _BORE_NAMES:
        if n in values and n not in consumed and n != hole_sym:
            # Diameter-leader evidence or bore-name with value below
            # the envelope; a plain linear symbol of the same name in
            # a block table is not a bore without leader evidence.
            recs = spans.get(n) or []
            if any(r.get("kind") == "diameter" for r in recs) \
                    or cls in ("hub_bushing", "pillow_block", "flange_unit"):
                if values[n] < min(length, width):
                    bore_sym = n
                    break
    if bore_sym is None and span_targets:
        # Diameter-target span (endpoints across a depicted
        # circle) identifies a bore symbol regardless of name;
        # unique smallest such symbol inside the envelope only.
        _dia38 = [s_ for s_, ts in span_targets.items()
                  if s_ not in consumed and s_ != hole_sym
                  and values[s_] < min(length, width)
                  and any(t.get("target") == "diameter"
                          for t in ts)]
        if len(_dia38) == 1:
            bore_sym = _dia38[0]
    boss_dia = boss_h = None
    if part_type == "plate_with_holes":
        # Raised hub boss: total height A/Z above flange thickness,
        # boss diameter from the remaining diameter-leader symbol
        # larger than the bore and below the hole spacing.
        total_sym = pick(_TOTAL_HEIGHT_NAMES)
        thick = roles.get("thickness", (None, height, ""))[1]
        if total_sym and values[total_sym] > thick + 0.1 \
                and values[total_sym] < max(length, width):
            dia_cands = [n for n in values
                         if n not in consumed and n != total_sym
                         and n != bore_sym
                         and any(r.get("kind") == "diameter"
                                 for r in spans.get(n) or [])
                         and values[n] < min(length, width)]
            if len(dia_cands) == 1:
                boss_dia = take("boss_diameter", dia_cands[0],
                                span_note(dia_cands[0]))
                total = take("total_height", total_sym,
                             span_note(total_sym))
                boss_h = round(total - thick, 4)
                operations.append({
                    "id": "catalog_boss", "name": "Catalog hub boss",
                    "op_type": "extrude_boss",
                    "sketch_plane": {"kind": "plane", "plane": "XY",
                                     "offset": thick / 2.0,
                                     "origin": [0.0, 0.0, thick / 2.0],
                                     "normal": [0.0, 0.0, 1.0],
                                     "x_dir": [1.0, 0.0, 0.0]},
                    "entities": [{"id": "catalog_boss_c", "kind": "circle",
                                  "cx": 0.0, "cy": 0.0, "r": boss_dia / 2.0}],
                    "constraints": [],
                    "params": {"depth": boss_h, "direction": "+",
                               "both": False},
                })
    if bore_sym is not None:
        bore = take("bore_diameter", bore_sym, span_note(bore_sym))
        if part_type == "cylinder_flange":
            pass  # inner_diameter below
        else:
            holes.append({"id": "catalog_bore", "label": "Catalog bore",
                          "position_source": "engineer-confirmed",
                          "x": 0.0, "y": 0.0, "diameter": bore,
                          "depth": None})
    else:
        bore = None

    remaining = sorted(s for s in values if s not in consumed)
    spec: Dict[str, Any] = {
        "part_type": part_type,
        "part_name": (f"Catalog {cls or 'part'} variant {variant or ''} "
                      f"({length:g}x{width:g}x{height:g} mm)").strip(),
        "length": length, "width": width, "height": height,
        "hole_pattern_type": "none", "hole_pattern_count": 0,
        "holes": holes, "operations": operations,
        "classification_note": (
            "Catalog variant-row binding: "
            + ", ".join(f"{r}={s}={v:g} mm ({e})"
                        for r, (s, v, e) in sorted(roles.items()))
            + (f"; remaining symbol(s) {', '.join(remaining)} "
               "unmodeled (see question)." if remaining else
               "; every row symbol modeled.")),
    }
    if wall is not None:
        spec["wall_thickness"] = wall
    if part_type == "cylinder_flange":
        spec["outer_diameter"] = length
        spec["inner_diameter"] = bore or 0.0
        spec["boss_diameter"] = 0.0
        spec["boss_height"] = 0.0
        if _round_flange:
            spec["boss_diameter"] = take("boss_diameter", "R",
                                         span_note("R"))
            _overall = take("total_height", "L", span_note("L"))
            spec["boss_height"] = round(_overall - height, 4)
            remaining = sorted(s for s in values if s not in consumed)
            spec["classification_note"] = (
                "Catalog variant-row binding: "
                + ", ".join(f"{r}={s}={v:g} mm ({e})"
                            for r, (s, v, e) in sorted(roles.items()))
                + "; bore/thread and bolt-hole pattern are not row "
                  "symbols (see question).")
    # --- Phase 32: remaining-symbol taxonomy -------------------------
    # Every leftover row symbol is categorized by class + value
    # relations + depiction/text evidence. Dispositions:
    #   assembly      separate part (insert bearing, grease fitting):
    #                 explicit dimension, but not housing geometry;
    #                 consumed as assembly, never modeled as solid.
    #   non_geometric load rating: consumed, no geometry exists.
    #   coincident    axial plane equal to a modeled plane.
    #   datum         position of a modeled feature (center height).
    #   blocking      housing geometry whose mate dimension (seat
    #                 diameter, hole diameter/depth, groove dia...)
    #                 is missing/ambiguous: stays remaining, named
    #                 with the exact missing piece. Never consumed
    #                 by symbol name alone.
    taxonomy: Dict[str, Dict[str, str]] = {}
    thick_v = roles.get("thickness", (None, height, ""))[1]
    env_max = max(length, width)
    mounted = cls in ("flange_unit", "flange", "pillow_block")
    grease_text = bool(re.search(r"grease|lubricat|nipple", joined))
    snap_text = bool(re.search(r"snap ring|circlip|retaining ring",
                               joined))
    cover_text = bool(re.search(r"\bcover\b|end cap|seal", joined))

    def classify(sym: str, category: str, disposition: str,
                 evidence: str, missing: str = "") -> None:
        taxonomy[sym] = {"category": category,
                         "disposition": disposition,
                         "evidence": evidence, "missing": missing}
        if disposition != "blocking":
            consumed.add(sym)
            roles.setdefault(category, (sym, values[sym], evidence))

    def dia_span(sym: str) -> bool:
        return any(r.get("kind") == "diameter"
                   for r in spans.get(sym) or [])

    left = [s for s in values if s not in consumed]
    # Non-geometric load ratings: known rating names whose value
    # cannot be a length inside this envelope.
    for s in list(left):
        if s in ("Co", "Cor", "Cr", "C0", "Cu", "Pu") \
                and values[s] > env_max:
            classify(s, "load_rating", "non_geometric",
                     f"rating symbol value {values[s]:g} exceeds "
                     f"envelope {env_max:g} mm; no geometry")
            left.remove(s)
    # Assembly insert bearing: inner-ring width B/Bi on a mounted
    # unit, axial value above flange thickness, inside envelope,
    # not dimensioned as a diameter. The bearing is a separate
    # part; its seat in the housing is the geometry that matters
    # and stays blocking below when unbound.
    insert_sym = None
    if mounted:
        for s in ("Bi", "B"):
            if s in left and thick_v < values[s] < env_max \
                    and not dia_span(s):
                insert_sym = s
                classify(s, "assembly_insert_width", "assembly",
                         "mounted-unit inner-ring width (axial, "
                         "above flange thickness, inside envelope); "
                         "bearing itself is not housing geometry")
                left.remove(s)
                break
    # Overall unit height A0 above housing height A: the excess is
    # insert protrusion (assembly), only with insert evidence.
    if insert_sym and "A" in left and "A0" in left \
            and values["A0"] > values["A"] > thick_v:
        classify("A0", "assembly_overall_height", "assembly",
                 "overall height above housing height A with "
                 "insert-width evidence; excess is bearing "
                 "protrusion, not housing geometry")
        left.remove("A0")
    # Set-screw / inner-ring offset S below the insert width.
    if insert_sym and "S" in left \
            and 0 < values["S"] < values[insert_sym] \
            and not dia_span("S"):
        classify("S", "assembly_insert_offset", "assembly",
                 "axial offset below insert width on mounted "
                 "unit; set-screw/inner-ring position, not "
                 "housing geometry")
        left.remove("S")
    # Grease fitting: separate part, only on explicit text.
    if grease_text:
        for s in list(left):
            if s in ("G", "GN", "g1") and values[s] < thick_v + 0.1:
                classify(s, "assembly_grease_fitting", "assembly",
                         "grease/lubrication text on sheet; "
                         "fitting is a separate part")
                left.remove(s)
    # Coincident axial plane: A2 equal to flange thickness.
    if "A2" in left and abs(values["A2"] - thick_v) <= 0.1 \
            and mounted:
        classify("A2", "coincident_axial_plane", "coincident",
                 "axial value equals modeled flange thickness; "
                 "same plane, no additional geometry")
        left.remove("A2")
    # Center height datum for a modeled bore (pillow/block).
    if bore_sym is not None and cls in ("pillow_block", "block"):
        for s in ("h", "H1"):
            if s in left and height / 3.0 < values[s] < height:
                classify(s, "bore_center_height", "datum",
                         "sub-height datum with modeled bore; "
                         "bore axis position, no extra solid")
                left.remove(s)
                break
    # Blocking categories: name the exact missing mate.
    total_cands = [s for s in left if s in ("A", "Z", "A0")
                   and thick_v + 0.1 < values[s] < env_max]
    for s in list(left):
        v = values[s]
        if s in total_cands:
            classify(s, "housing_total_height", "blocking",
                     "axial total above flange thickness",
                     "boss/seat diameter (height alone cannot "
                     "build the raised hub without guessing its "
                     "diameter)")
        elif s == "A2" and mounted and v > thick_v:
            classify(s, "seat_or_spigot_depth", "blocking",
                     "axial depth between flange thickness and "
                     "total height",
                     "seat/spigot diameter")
        elif mounted and s in ("A4", "A5", "D", "E") \
                and thick_v < v < env_max and s != bore_sym:
            classify(s, "seat_diameter_candidate", "blocking",
                     "diameter-scale value inside envelope on "
                     "mounted unit",
                     "confirmation which candidate is the bearing "
                     "seat vs cover/grease recess, and its depth")
        elif cls == "hub_bushing" and s == "P" \
                and 0.8 * length < v < length:
            classify(s, "bolt_circle_diameter", "blocking",
                     "diameter-scale value just inside hub OD",
                     "bolt-hole count and hole diameter")
        elif s in ("J", "e", "C", "B") and v < env_max \
                and not holes:
            classify(s, "hole_spacing", "blocking",
                     "spacing-scale value inside envelope",
                     "hole diameter/depth (spacing alone does "
                     "not build holes)")
        elif snap_text and v <= thick_v:
            classify(s, "snap_ring_groove", "blocking",
                     "snap-ring text with small axial width",
                     "groove diameter and axial position")
        elif cover_text and s in ("C", "A6", "A7") and v < thick_v:
            classify(s, "cover_recess", "blocking",
                     "cover/seal text with small axial value",
                     "cover recess diameter")
        elif s in ("A6", "A7") and mounted and v < thick_v:
            classify(s, "grease_or_cover_recess_depth", "blocking",
                     "small axial value below flange thickness "
                     "on mounted unit",
                     "recess diameter and whether it is grease "
                     "groove, cover or snap-ring seat")
        elif cls in ("block", "pillow_block") and s in (
                "H1", "H2", "H3", "h") and v < height:
            classify(s, "sub_height_datum", "blocking",
                     "sub-height inside block envelope",
                     "which rail/seat/bore plane it positions")
        elif cls in ("block", "pillow_block") and s in (
                "L1", "l", "K1", "K2", "G", "T", "WR", "N", "d",
                "b", "g") and v < env_max:
            classify(s, "block_internal_feature", "blocking",
                     "internal-scale value inside block envelope",
                     "feature identity (bore/rail/grease/thread/"
                     "counterbore) and its mate diameter/depth")
        elif v > env_max:
            classify(s, "exceeds_envelope", "blocking",
                     "value exceeds modeled envelope; cannot be "
                     "a length on this part",
                     "confirmation whether it is a load rating, "
                     "mass, or a different variant's dimension")
        else:
            classify(s, "unresolved_feature", "blocking",
                     span_note(s),
                     "feature identity and mate dimension")
    # --- Phase 33: boss/seat diameter from depiction evidence -------
    # Concentric companion circles + leader targets, scale-calibrated
    # from bound-role anchors.  Insides model ONLY on exact evidence
    # (depicted diameter matches an explicit remaining symbol/leader
    # value <=0.1 mm, scale anchors agree <=0.5%, clear margin);
    # otherwise the measured candidates sharpen the blocking
    # question.  A depiction-measured diameter is never modeled at
    # its measured value.
    depiction_record = None
    confirmable_candidates: List[Dict[str, Any]] = []
    confirmed_applied: List[Dict[str, Any]] = []
    if depiction and depiction.get("views"):
        try:
            from app.services.depiction_assignment import (
                assign_depiction)
            _known33 = {"length": length, "width": width}
            for _r33, _k33 in (("hole_spacing", "hole_spacing"),
                               ("hole_diameter", "hole_diameter"),
                               ("bore_diameter", "bore_diameter")):
                if _r33 in roles:
                    _known33[_k33] = roles[_r33][1]
            _rem33 = {s: values[s] for s in left}
            # Phase 38: symbol-span scale anchors (bound row
            # value / measured span) -- exact anchors beside the
            # approximate view-extent anchor.  Duplicate spans of
            # one symbol count once (median ratio per symbol).
            _anchors38 = []
            for _sym38, _recs38 in spans.items():
                _ratios38 = sorted(
                    values[_sym38] / float(r["measured_span_pt"])
                    for r in _recs38
                    if float(r.get("measured_span_pt") or 0) > 3.0)
                if _ratios38:
                    _anchors38.append((
                        f"symbol_span_{_sym38}",
                        _ratios38[len(_ratios38) // 2]))
            _assign33 = assign_depiction(
                depiction.get("views") or [], _known33, _rem33,
                leaders=depiction.get("leaders"),
                arrow_tips=depiction.get("arrow_tips"),
                thin_segs=depiction.get("thin_segs"),
                scale_anchors=_anchors38)
            depiction_record = _assign33
            _bi33 = _assign33.get("best_view_index")
            _bv33 = (_assign33["views"][_bi33]
                     if _bi33 is not None else {})
            _conc33 = _bv33.get("concentric") or []
            # Exact diameter evidence per depicted circle.
            _exact33 = []  # (dia_mm, symbol_or_None, evidence)
            for _c33 in _conc33:
                _ld33 = _c33.get("leader") or {}
                if _ld33.get("symbol") in left:
                    _sym33 = _ld33["symbol"]
                    _exact33.append((values[_sym33], _sym33,
                                     "leader arrow tip on depicted "
                                     "circle circumference, chained "
                                     "to symbol label"))
                elif _ld33.get("value_mm"):
                    _exact33.append((float(_ld33["value_mm"]), None,
                                     "diameter leader targeted at "
                                     "depicted circle"))
                elif _c33.get("exact_symbol") in left:
                    _sym33 = _c33["exact_symbol"]
                    _exact33.append((values[_sym33], _sym33,
                                     f"depicted concentric circle "
                                     f"{_c33['diameter_mm']:g} mm at "
                                     f"calibrated scale "
                                     f"{_bv33.get('scale_mm_per_unit')} "
                                     f"mm/unit (anchors "
                                     f"{', '.join(_bv33.get('anchors') or [])}, "
                                     f"spread "
                                     f"{(_bv33.get('scale_spread_rel') or 0) * 100:.2f}%) "
                                     f"matches symbol within 0.1 mm, "
                                     f"margin {_c33.get('margin_mm')}"))
            _exact33 = sorted({round(d, 4): (d, s, e)
                               for d, s, e in _exact33}.values(),
                              key=lambda t: -t[0])
            _bore33 = roles.get("bore_diameter", (None, 0.0, ""))[1]
            _total33 = next((s for s in ("A", "Z", "A0") if s in left
                             and thick_v + 0.1 < values[s] < env_max),
                            None)
            def _model33(sym, role, evidence):
                if sym:
                    consumed.add(sym)
                    if sym in left:
                        left.remove(sym)
                    if sym in taxonomy:
                        taxonomy[sym] = {
                            **taxonomy[sym],
                            "disposition": "modeled_depiction",
                            "evidence": evidence, "missing": ""}
                    roles[role] = (sym, values[sym], evidence)
            # Boss: total height + exactly one largest exact dia.
            if _total33 and boss_dia is None and _exact33:
                _dia33, _dsym33, _dev33 = _exact33[0]
                if _bore33 < _dia33 < min(length, width):
                    boss_dia = _dia33
                    _tot33 = values[_total33]
                    boss_h = round(_tot33 - thick_v, 4)
                    operations.append({
                        "id": "catalog_boss",
                        "name": "Catalog hub boss (depiction)",
                        "op_type": "extrude_boss",
                        "sketch_plane": {
                            "kind": "plane", "plane": "XY",
                            "offset": thick_v / 2.0,
                            "origin": [0.0, 0.0, thick_v / 2.0],
                            "normal": [0.0, 0.0, 1.0],
                            "x_dir": [1.0, 0.0, 0.0]},
                        "entities": [{"id": "catalog_boss_c",
                                      "kind": "circle", "cx": 0.0,
                                      "cy": 0.0, "r": boss_dia / 2.0}],
                        "constraints": [],
                        "params": {"depth": boss_h, "direction": "+",
                                   "both": False},
                    })
                    _model33(_dsym33, "boss_diameter", _dev33)
                    if not _dsym33:
                        roles["boss_diameter"] = (
                            "leader", boss_dia, _dev33)
                    _model33(_total33, "total_height",
                             "housing total height; boss diameter "
                             "from depiction evidence")
                    # Seat recess: A2 shoulder plane + smaller
                    # exact seat diameter -> cut from A2 to total.
                    _seat33 = [t for t in _exact33[1:]
                               if _bore33 < t[0] < boss_dia]
                    if "A2" in left and len(_seat33) == 1 \
                            and thick_v < values["A2"] < _tot33:
                        _sd33, _ssym33, _sev33 = _seat33[0]
                        operations.append({
                            "id": "catalog_seat",
                            "name": "Catalog bearing seat (depiction)",
                            "op_type": "extrude_cut",
                            "sketch_plane": {
                                "kind": "plane", "plane": "XY",
                                "offset": values["A2"] - thick_v / 2.0,
                                "origin": [0.0, 0.0,
                                           values["A2"] - thick_v / 2.0],
                                "normal": [0.0, 0.0, 1.0],
                                "x_dir": [1.0, 0.0, 0.0]},
                            "entities": [{"id": "catalog_seat_c",
                                          "kind": "circle", "cx": 0.0,
                                          "cy": 0.0, "r": _sd33 / 2.0}],
                            "constraints": [],
                            "params": {"depth": round(
                                _tot33 - values["A2"], 4),
                                "direction": "+", "both": False},
                        })
                        _model33(_ssym33, "seat_diameter", _sev33)
                        _model33("A2", "seat_depth",
                                 "seat shoulder plane; seat diameter "
                                 "from depiction evidence")
            # Bolt-circle / spacing holes from depicted pattern.
            _holes33 = _bv33.get("holes") or {}
            _centers33 = _holes33.get("centers_rel_mm")
            if _centers33 and _bv33.get("exact_scale") and not holes:
                _hd33 = None
                for _s33 in list(left):
                    if abs(values[_s33]
                           - (_holes33.get("diameter_mm") or -1)) <= 0.1:
                        _hd33 = _s33
                        break
                _p33 = "P" if "P" in left and _holes33.get(
                    "bolt_circle_mm") and abs(
                        values["P"] - _holes33["bolt_circle_mm"]) <= 0.1 \
                    else None
                _sp33 = next((s for s in ("J", "e", "C", "B")
                              if s in left and _holes33.get("spacing_mm")
                              and abs(values[s]
                                      - _holes33["spacing_mm"]) <= 0.1),
                             None)
                if _hd33 and (_p33 or _sp33):
                    for _i33, (_x33, _y33) in enumerate(_centers33):
                        holes.append({
                            "id": f"catalog_hole_{_i33 + 1}",
                            "label": f"Catalog hole {_hd33}",
                            "position_source": "engineer-confirmed",
                            "x": _x33, "y": _y33,
                            "diameter": values[_hd33], "depth": None})
                    _model33(_hd33, "hole_diameter",
                             "depicted hole circles match symbol "
                             "diameter at calibrated scale")
                    if _p33:
                        _model33(_p33, "bolt_circle_diameter",
                                 f"{_holes33['count']} depicted holes "
                                 "on bolt circle matching P within "
                                 "0.1 mm at calibrated scale")
                    if _sp33:
                        _model33(_sp33, "hole_spacing",
                                 "depicted hole spacing matches "
                                 "symbol within 0.1 mm at "
                                 "calibrated scale")
            # Candidate sharpening for still-blocking symbols.
            _cand33 = [c for c in _conc33
                       if c["diameter_mm"] > _bore33]
            _known_anchor33 = any(
                n.startswith("extent_") or n in (
                    "hole_diameter", "hole_spacing", "bolt_circle")
                or n.startswith("bore_candidate")
                for n in _bv33.get("anchors") or [])
            if _cand33 and _bv33.get("scale_mm_per_unit") \
                    and _known_anchor33:
                _txt33 = ("depiction candidates at scale "
                          f"{_bv33['scale_mm_per_unit']} mm/unit "
                          f"(anchors {', '.join(_bv33.get('anchors') or [])}, "
                          f"spread {(_bv33.get('scale_spread_rel') or 0) * 100:.2f}%"
                          f"{'' if _bv33.get('exact_scale') else ', NOT exact-scale'}): "
                          + "; ".join(
                              f"Ø{c['diameter_mm']:g} mm"
                              + ("~" + "/".join(
                                  f"{m['symbol']}={m['value_mm']:g}"
                                  f"(Δ{m['residual_mm']:g})"
                                  for m in c["matches"])
                                 if c.get("matches")
                                 else " (no row symbol)")
                              for c in _cand33))
                for _s33 in list(left):
                    if _s33 in taxonomy and taxonomy[_s33][
                            "category"] in (
                            "housing_total_height",
                            "seat_or_spigot_depth",
                            "seat_diameter_candidate",
                            "bolt_circle_diameter", "hole_spacing"):
                        taxonomy[_s33]["missing"] = (
                            taxonomy[_s33]["missing"] + "; " + _txt33
                            + " — confirm which depicted circle is "
                              "the boss/seat (exact modeling needs "
                              "≤0.1 mm match at ≤0.5% scale spread "
                              "with clear margin)")
            if _holes33 and ("P" in left or any(
                    s in left for s in ("J", "e", "C", "B"))):
                _htxt33 = (f"depicted hole pattern: "
                           f"{_holes33.get('count')}x "
                           f"Ø{_holes33.get('diameter_mm')} mm"
                           + (f" on bolt circle "
                              f"Ø{_holes33['bolt_circle_mm']} mm"
                              if _holes33.get("bolt_circle_mm")
                              else "")
                           + (f", spacing {_holes33['spacing_mm']} mm"
                              if _holes33.get("spacing_mm") else "")
                           + " — confirm hole diameter/depth symbol")
                for _s33 in list(left):
                    if _s33 in taxonomy and taxonomy[_s33][
                            "category"] in ("bolt_circle_diameter",
                                            "hole_spacing"):
                        taxonomy[_s33]["missing"] += "; " + _htxt33
            # --- Phase 34: confirmable depiction candidates -------
            # Structured candidates for the NEEDS question / UI:
            # value/residual/margin/role per depicted circle or hole
            # pattern.  Presenting a candidate changes nothing auto;
            # only an engineer confirmation (below) models it.
            _total_left34 = next(
                (s for s in ("A", "Z", "A0") if s in left
                 and thick_v + 0.1 < values[s] < env_max), None)
            _conc34 = sorted(
                [c for c in _conc33 if c["diameter_mm"] > _bore33],
                key=lambda c: -c["diameter_mm"])
            # Seat candidate choice: a depicted circle matching a
            # seat-diameter candidate symbol (A4/A5/D/E taxonomy)
            # beats merely the second-largest circle, which may be
            # a cover/seal OD.  Fallback: largest circle below boss.
            _seat_syms34 = {
                s for s in left
                if (taxonomy.get(s) or {}).get("category")
                == "seat_diameter_candidate"}
            _elig34 = [c for c in _conc34
                       if not (boss_dia is not None and abs(
                           c["diameter_mm"] - boss_dia)
                           <= max(1.0, 0.02 * boss_dia))
                       and (boss_dia is None
                            or c["diameter_mm"] < boss_dia)]
            if boss_dia is None and _elig34:
                _elig34 = _elig34[1:]  # largest is the boss candidate
            if len(_conc34) > 2 and _elig34:
                # Smallest concentric circle is bore/inner feature,
                # never a seat candidate.
                _small34 = min(c["diameter_mm"] for c in _conc34)
                _elig34 = [c for c in _elig34
                           if c["diameter_mm"] > _small34 + 0.001]
            _seat_pick34 = None
            if _elig34:
                _pref34 = [c for c in _elig34
                           if (c.get("matches") or [{}])[0].get(
                               "symbol") in _seat_syms34]
                _seat_pick34 = (
                    min(_pref34, key=lambda c: c["matches"][0][
                        "residual_mm"]) if _pref34
                    else _elig34[0])["diameter_mm"]
            _seat_offered34 = False
            for _i34, _c34 in enumerate(_conc34):
                _meas34 = float(_c34["diameter_mm"])
                if boss_dia is not None and abs(
                        _meas34 - boss_dia) <= max(1.0, 0.02 * boss_dia):
                    continue  # already-modeled boss circle
                if _i34 == 0 and boss_dia is None and _total_left34:
                    _role34 = "boss_diameter"
                elif not _seat_offered34 and "A2" in left and (
                        _total_left34 or boss_dia is not None) \
                        and _seat_pick34 is not None and abs(
                            _meas34 - _seat_pick34) <= 0.001:
                    # One seat candidate only (see pick above).
                    # Smaller concentric circles are bore/inner
                    # features, not seat candidates.
                    _role34 = "seat_diameter"
                    _seat_offered34 = True
                else:
                    continue
                _ld34 = _c34.get("leader") or {}
                _best34 = (_c34.get("matches") or [None])[0]
                _sym34 = _ld34.get("symbol") or (
                    _best34["symbol"] if _best34 else None)
                _val34 = float(_ld34.get("value_mm") or (
                    _best34["value_mm"] if _best34 else _meas34))
                _res34 = (round(abs(_meas34 - _val34), 3)
                          if _sym34 or _ld34.get("value_mm")
                          else None)
                confirmable_candidates.append({
                    "candidate_id": f"dep_{_role34}_{_meas34:g}",
                    "role": _role34,
                    "value_mm": round(_val34, 3),
                    "measured_mm": round(_meas34, 3),
                    "symbol": _sym34,
                    "residual_mm": _res34,
                    "margin_mm": _c34.get("margin_mm"),
                    "scale_mm_per_unit": _bv33.get("scale_mm_per_unit"),
                    "scale_spread_rel": _bv33.get("scale_spread_rel"),
                    "exact_scale": bool(_bv33.get("exact_scale")),
                    "anchors": _bv33.get("anchors") or [],
                    "source": "depiction",
                    "status": "confirmable",
                    "blocking_symbols": sorted(
                        s for s in left if s in (
                            _total_left34, "A2", _sym34) if s),
                })
            _holes34 = _bv33.get("holes") or {}
            if _holes34.get("centers_rel_mm") and not holes and (
                    "P" in left or any(s in left for s in
                                       ("J", "e", "C", "B"))):
                _bolt34 = _holes34.get("bolt_circle_mm")
                _sp34 = _holes34.get("spacing_mm")
                _meas34 = float(_bolt34 or _sp34 or 0.0)
                _sym34 = "P" if ("P" in left and _bolt34) else next(
                    (s for s in ("J", "e", "C", "B") if s in left), None)
                _hd_meas34 = float(_holes34.get("diameter_mm") or 0.0)
                _hd_sym34 = next(
                    (s for s in left
                     if abs(values[s] - _hd_meas34)
                     <= max(1.0, 0.06 * values[s])), None)
                if _meas34 > 0 and _hd_meas34 > 0:
                    confirmable_candidates.append({
                        "candidate_id": f"dep_hole_pattern_{_meas34:g}",
                        "role": "hole_pattern",
                        "value_mm": round(
                            values[_sym34] if _sym34 else _meas34, 3),
                        "measured_mm": round(_meas34, 3),
                        "symbol": _sym34,
                        "residual_mm": (round(abs(
                            _meas34 - values[_sym34]), 3)
                            if _sym34 else None),
                        "margin_mm": None,
                        "scale_mm_per_unit": _bv33.get(
                            "scale_mm_per_unit"),
                        "scale_spread_rel": _bv33.get(
                            "scale_spread_rel"),
                        "exact_scale": bool(_bv33.get("exact_scale")),
                        "anchors": _bv33.get("anchors") or [],
                        "source": "depiction",
                        "status": "confirmable",
                        "hole_count": _holes34.get("count"),
                        "hole_diameter_mm": round(
                            values[_hd_sym34] if _hd_sym34
                            else _hd_meas34, 3),
                        "hole_diameter_measured_mm": round(
                            _hd_meas34, 3),
                        "hole_symbol": _hd_sym34,
                        "centers_rel_mm": _holes34["centers_rel_mm"],
                        "blocking_symbols": sorted(
                            s for s in (_sym34, _hd_sym34) if s),
                    })
            # --- Phase 34: apply engineer-confirmed candidates ----
            def _consume34(sym, role, evidence):
                if sym and sym in values:
                    consumed.add(sym)
                    if sym in left:
                        left.remove(sym)
                    if sym in taxonomy:
                        taxonomy[sym] = {
                            **taxonomy[sym],
                            "disposition": "modeled_confirmed",
                            "evidence": evidence, "missing": ""}
                    roles[role] = (sym, values[sym], evidence)

            _order34 = {"boss_diameter": 0, "seat_diameter": 1,
                        "hole_pattern": 2}
            for _conf34 in sorted(
                    confirmed_candidates or [],
                    key=lambda c: _order34.get(
                        str((c or {}).get("role")), 9)):
                if not isinstance(_conf34, dict):
                    continue
                _role34 = str(_conf34.get("role") or "")
                _cid34 = str(_conf34.get("candidate_id") or "")
                _match34 = next(
                    (c for c in confirmable_candidates
                     if c["role"] == _role34 and (
                         c["candidate_id"] == _cid34
                         or (c.get("symbol")
                             and c["symbol"] == _conf34.get("symbol"))
                         or (_conf34.get("measured_mm") is not None
                             and abs(c["measured_mm"] - float(
                                 _conf34["measured_mm"])) <= 1.0))),
                    None)
                _rec34 = {"candidate_id": _cid34, "role": _role34,
                          "applied": False}
                if _match34 is None:
                    _rec34["reason"] = (
                        "no depiction-derived candidate with this "
                        "id/role in the current analysis; not modeled")
                    confirmed_applied.append(_rec34)
                    continue
                try:
                    _val34 = float(_conf34.get("value_mm")
                                   or _match34["value_mm"])
                except (TypeError, ValueError):
                    _val34 = 0.0
                _ev34 = (
                    f"engineer-confirmed depiction candidate "
                    f"{_match34['candidate_id']} (measured "
                    f"Ø{_match34['measured_mm']:g} mm"
                    + (f", symbol {_match34['symbol']}"
                       if _match34.get("symbol") else "")
                    + (f", residual {_match34['residual_mm']:g} mm"
                       if _match34.get("residual_mm") is not None
                       else "")
                    + (f", margin {_match34['margin_mm']:g} mm"
                       if _match34.get("margin_mm") is not None
                       else "")
                    + f"); confirmed value Ø{_val34:g} mm")
                _sym34 = _match34.get("symbol")
                _sym_ok34 = _sym34 if (
                    _sym34 in left
                    and abs(values[_sym34] - _val34) <= 0.1) else None
                if _role34 == "boss_diameter":
                    _tot34 = next(
                        (s for s in ("A", "Z", "A0") if s in left
                         and thick_v + 0.1 < values[s] < env_max), None)
                    if boss_dia is None and _tot34 and \
                            _bore33 < _val34 < min(length, width):
                        boss_dia = round(_val34, 4)
                        boss_h = round(values[_tot34] - thick_v, 4)
                        operations.append({
                            "id": "catalog_boss",
                            "name": "Catalog hub boss (confirmed)",
                            "op_type": "extrude_boss",
                            "sketch_plane": {
                                "kind": "plane", "plane": "XY",
                                "offset": thick_v / 2.0,
                                "origin": [0.0, 0.0, thick_v / 2.0],
                                "normal": [0.0, 0.0, 1.0],
                                "x_dir": [1.0, 0.0, 0.0]},
                            "entities": [{
                                "id": "catalog_boss_c", "kind": "circle",
                                "cx": 0.0, "cy": 0.0,
                                "r": boss_dia / 2.0}],
                            "constraints": [],
                            "params": {"depth": boss_h,
                                       "direction": "+",
                                       "both": False}})
                        _consume34(_sym_ok34, "boss_diameter", _ev34)
                        if not _sym_ok34:
                            roles["boss_diameter"] = (
                                "engineer_confirmed", boss_dia, _ev34)
                        _consume34(_tot34, "total_height",
                                   "housing total height; boss "
                                   "diameter engineer-confirmed "
                                   "from depiction candidate")
                        _rec34["applied"] = True
                    else:
                        _rec34["reason"] = (
                            "boss value/total height does not satisfy "
                            "bore < boss < envelope with a blocking "
                            "total-height symbol; stays NEEDS")
                elif _role34 == "seat_diameter":
                    _tot_v34 = roles.get(
                        "total_height", (None, None, ""))[1]
                    if _tot_v34 is None and _total_left34:
                        _tot_v34 = values[_total_left34]
                    if boss_dia is not None and "A2" in left \
                            and _tot_v34 and _bore33 < _val34 < boss_dia \
                            and thick_v < values["A2"] < _tot_v34:
                        operations.append({
                            "id": "catalog_seat",
                            "name": "Catalog bearing seat (confirmed)",
                            "op_type": "extrude_cut",
                            "sketch_plane": {
                                "kind": "plane", "plane": "XY",
                                "offset": values["A2"] - thick_v / 2.0,
                                "origin": [0.0, 0.0,
                                           values["A2"] - thick_v / 2.0],
                                "normal": [0.0, 0.0, 1.0],
                                "x_dir": [1.0, 0.0, 0.0]},
                            "entities": [{
                                "id": "catalog_seat_c", "kind": "circle",
                                "cx": 0.0, "cy": 0.0,
                                "r": round(_val34, 4) / 2.0}],
                            "constraints": [],
                            "params": {"depth": round(
                                _tot_v34 - values["A2"], 4),
                                "direction": "+", "both": False}})
                        _consume34(_sym_ok34, "seat_diameter", _ev34)
                        if not _sym_ok34:
                            roles["seat_diameter"] = (
                                "engineer_confirmed",
                                round(_val34, 4), _ev34)
                        _consume34("A2", "seat_depth",
                                   "seat shoulder plane; seat "
                                   "diameter engineer-confirmed "
                                   "from depiction candidate")
                        _rec34["applied"] = True
                    else:
                        _rec34["reason"] = (
                            "seat needs modeled/confirmed boss, A2 "
                            "shoulder and bore < seat < boss; "
                            "stays NEEDS")
                elif _role34 == "hole_pattern":
                    _hd34 = float(_conf34.get("hole_diameter_mm")
                                  or _match34.get("hole_diameter_mm")
                                  or 0.0)
                    _cent34 = _match34.get("centers_rel_mm") or []
                    if _hd34 > 0 and _val34 > _hd34 and _cent34 \
                            and not holes:
                        _k34 = _val34 / _match34["measured_mm"]
                        for _i34, (_x34, _y34) in enumerate(_cent34):
                            holes.append({
                                "id": f"catalog_hole_{_i34 + 1}",
                                "label": "Catalog hole (confirmed)",
                                "position_source": "engineer-confirmed",
                                "x": round(_x34 * _k34, 4),
                                "y": round(_y34 * _k34, 4),
                                "diameter": round(_hd34, 4),
                                "depth": None})
                        _consume34(_sym_ok34, "bolt_circle_diameter",
                                   _ev34)
                        _hd_sym34 = _match34.get("hole_symbol")
                        if _hd_sym34 in left and abs(
                                values[_hd_sym34] - _hd34) <= 0.1:
                            _consume34(_hd_sym34, "hole_diameter",
                                       _ev34)
                        if not _sym_ok34:
                            roles["bolt_circle_diameter"] = (
                                "engineer_confirmed",
                                round(_val34, 4), _ev34)
                        _rec34["applied"] = True
                    else:
                        _rec34["reason"] = (
                            "hole pattern value/diameter/centers do "
                            "not satisfy pattern relations; "
                            "stays NEEDS")
                else:
                    _rec34["reason"] = f"unknown candidate role {_role34}"
                _rec34["value_mm"] = round(_val34, 4) if _val34 else None
                _rec34["symbol"] = _sym34
                _rec34["measured_mm"] = _match34["measured_mm"]
                _rec34["residual_mm"] = _match34.get("residual_mm")
                _rec34["margin_mm"] = _match34.get("margin_mm")
                if _rec34["applied"]:
                    _match34["status"] = "confirmed"
                confirmed_applied.append(_rec34)
        except Exception as _exc33:  # depiction never breaks catalog
            depiction_record = {"error": f"{type(_exc33).__name__}: "
                                         f"{_exc33}"}
    remaining = sorted(s for s in values if s not in consumed)
    if taxonomy:
        spec["classification_note"] = (
            "Catalog variant-row binding: "
            + ", ".join(f"{r}={s}={v:g} mm ({e})"
                        for r, (s, v, e) in sorted(roles.items()))
            + "; taxonomy: " + ", ".join(
                f"{s}={values[s]:g} {t['category']}/"
                f"{t['disposition']}"
                for s, t in sorted(taxonomy.items()))
            + (f"; remaining {', '.join(remaining)} blocking."
               if remaining else "; every row symbol modeled "
               "or accounted as assembly/non-geometric."))

    question = None
    if _round_flange and not remaining:
        question = (
            f"Catalog variant {variant or ''} round flange bound "
            f"(OD {length:g} mm, hub Ø{spec['boss_diameter']:g} mm, "
            f"flange thickness {height:g} mm, overall "
            f"{height + spec['boss_height']:g} mm); bore/thread "
            "diameter and bolt-hole count/diameter/bolt-circle are "
            "not row symbols — confirm them before VERIFIED; no "
            "bore or hole pattern was guessed.")
    if remaining:
        _accounted = [s for s, t in sorted(taxonomy.items())
                      if t["disposition"] not in (
                          "blocking", "modeled_depiction")]
        question = (
            f"Catalog variant {variant or ''} bound "
            f"({length:g}x{width:g}x{height:g} mm"
            + (f", {len(holes)} modeled hole(s)/bore" if holes else "")
            + (f", boss Ø{boss_dia:g}x{boss_h:g} mm" if boss_dia else "")
            + ")"
            + (f"; accounted without housing geometry: "
               + ", ".join(
                   f"{s}={values[s]:g} "
                   f"({taxonomy[s]['category']})"
                   for s in _accounted) if _accounted else "")
            + "; blocking row symbol(s): "
            + "; ".join(
                f"{s}={values[s]:g} "
                f"{taxonomy.get(s, {}).get('category', 'unresolved')}"
                f" — missing "
                f"{taxonomy.get(s, {}).get('missing') or 'mate'}"
                for s in remaining)
            + ". Confirm the missing mate(s) before VERIFIED; "
            "no housing geometry was guessed from a symbol name.")
    _open34 = [c for c in confirmable_candidates
               if c.get("status") == "confirmable"]
    if question and _open34:
        question += (
            " Confirmable depiction candidate(s) — confirm or "
            "correct one (auto verdict unchanged until you do): "
            + "; ".join(
                f"[{c['candidate_id']}] {c['role']} "
                f"Ø{c['value_mm']:g} mm (measured "
                f"Ø{c['measured_mm']:g} mm"
                + (f", symbol {c['symbol']}" if c.get("symbol")
                   else ", no row symbol")
                + (f", residual {c['residual_mm']:g} mm"
                   if c.get("residual_mm") is not None else "")
                + (f", margin {c['margin_mm']:g} mm"
                   if c.get("margin_mm") is not None else "")
                + ")" for c in _open34)
            + ". Confirming binds the dimension feature-linked, "
              "rebuilds and re-verifies; VERIFIED still requires "
              "every explicit/confirmed dimension consumed and "
              "checks A-F PASS.")
    spec["holes"] = holes
    spec["operations"] = operations
    if holes:
        spec["hole_pattern_count"] = len(holes)
    return {
        "class": cls, "spec": spec, "roles": {
            r: {"symbol": s, "value_mm": v, "evidence": e}
            for r, (s, v, e) in roles.items()},
        "consumed_symbols": sorted(consumed),
        "remaining_symbols": remaining,
        "taxonomy": taxonomy,
        "depiction": depiction_record,
        "confirmable_candidates": confirmable_candidates,
        "confirmed_candidates_applied": confirmed_applied,
        "question": question,
        "hole_count": len(holes),
        "symbol_span_targets": span_targets,
    }
