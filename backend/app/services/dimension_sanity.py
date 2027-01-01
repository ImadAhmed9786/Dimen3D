"""Phase 9 Step 1 — dimension sanity bounds: no crashes, ever.

Stray catalog numbers multiplied by 25.4 produced length=25400/61010 mm on
held-out sheets and the schema rejected them with HTTP 422. A pipeline error
on a customer upload is the worst verdict, so every extracted dimension is
sanity-bounded BEFORE schema validation:

  - implausible values (non-finite, > 10000 mm, or <= 0 / tiny for known
    dimension-like keys) are replaced with a safe placeholder, recorded as
    suspects, marked in ``_assumed_defaults_used`` (which blocks VERIFIED),
    and named in a NEEDS CLARIFICATION missing-info message.
  - never a silent clamp to a guessed value, never an exception: garbage
    input (strings, None, nested junk, bools) yields suspects, not raises.

Stdlib only, so this module is importable and testable without the heavy
CAD/ML stack. The coordinator wires these helpers into the pipeline; this
module only transforms data.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Tuple

MAX_PLAUSIBLE_MM = 10000.0
# Schema primary dims are gt=0.1; a dimension at/below this is not a real
# machined feature, it is unit confusion or a stray token.
TINY_MM = 0.1
# Envelope length/width/height spanning more than this ratio is treated as
# scale inconsistency (e.g. one axis read in inches, another in mm).
ENVELOPE_RATIO_LIMIT = 1000.0

# Safe placeholders mirror ParametricModelSpec defaults where known, so the
# cleaned params always pass schema validation and reach the verifier,
# which blocks VERIFIED via _assumed_defaults_used + missing messages.
_PLACEHOLDERS: Dict[str, float] = {
    "length": 100.0,
    "width": 60.0,
    "height": 12.0,
    "outer_diameter": 80.0,
    "inner_diameter": 30.0,
    "boss_diameter": 44.0,
    "boss_height": 18.0,
    "wall_thickness": 4.0,
    "step_height": 20.0,
    "step_length": 40.0,
    "slot_length": 108.0,
    "base_outer_radius": 34.0,
    "slot_inner_radius": 15.0,
    "boss_offset_y": 76.0,
    "boss_outer_radius": 25.0,
    "boss_hole_diameter": 18.0,
    "boss_depth": 34.0,
    "rib_depth": 22.0,
    "overall_height": 214.5,
    "body_length": 111.0,
    "foot_length": 162.0,
    "bore_rear_d": 98.0,
    "bore_mid_d": 106.0,
    "bore_front_d": 150.0,
    "rear_wall_len": 20.0,
    "cavity_len": 94.0,
    "groove_width": 1.0,
    "step_width": 3.0,
    "fillet_radius": 0.0,
    "chamfer_size": 0.0,
    "hole_pattern_diameter": 8.0,
    "hole_pattern_pcd": 58.0,
    "hole_margin": 0.0,
    "diameter": 10.0,
    "radius": 5.0,
    "thickness": 4.0,
    "depth": 10.0,
}
_GENERIC_PLACEHOLDER = 10.0

# Dimension-like keys where 0 is a legitimate schema value (feature absent).
# Negative is still suspect; tiny-positive is left alone.
_ZERO_ALLOWED = {
    "inner_diameter", "boss_diameter", "boss_height", "step_height",
    "step_length", "fillet_radius", "chamfer_size", "hole_margin",
}

# Strict top-level schema keys: None / non-numeric here would fail schema
# validation, so it is a suspect. (Nested optional dims such as a hole's
# depth=None meaning through-hole are legitimate and left alone.)
_STRICT_KEYS = set(_PLACEHOLDERS) - {"diameter", "radius", "thickness", "depth"}

# Key fragments that make a key dimension-like (checked on the leaf key).
_DIM_FRAGMENTS = (
    "length", "width", "height", "diameter", "radius", "thickness",
    "depth", "bore", "pcd", "_mm", "chamfer", "fillet",
)
# Fragments that disqualify a key from dimension-like treatment even if it
# also contains a dimension fragment: deltas/tolerances are legitimately
# tiny or negative, counts/angles/ratios are not lengths.
_NON_DIM_FRAGMENTS = (
    "delta", "tolerance", "deviation", "confidence", "ratio", "scale",
    "angle", "deg", "count", "qty", "quantity", "percent", "score",
    "position", "offset", "center", "centre", "origin", "bbox", "bounds",
)
_COORD_KEYS = {"x", "y", "z", "cx", "cy", "cz"}
_COUNT_FRAGMENTS = ("count", "qty", "quantity")


def _is_dimension_like(key: str) -> bool:
    k = key.lower()
    if k.endswith(("_start", "_end", "_start_mm", "_end_mm",
                   "_lo_mm", "_hi_mm")) \
            or k in ("start_mm", "end_mm", "axial_mm"):
        # Axial/interval endpoints are coordinates along an axis
        # (e.g. hex_prism axial_start_mm=0 at the part face), not
        # lengths: zero and negative are legitimate.  Non-finite /
        # implausibly huge values are still flagged in
        # _suspect_reason before this check matters.
        return False
    if k in _COORD_KEYS or k.endswith(("_x", "_y", "_z")):
        # Coordinates may be zero/negative; boss_offset_y is the one
        # schema exception and is handled via _STRICT_KEYS.
        return k in _STRICT_KEYS
    if any(f in k for f in _NON_DIM_FRAGMENTS):
        return False
    if k in _PLACEHOLDERS:
        return True
    return any(f in k for f in _DIM_FRAGMENTS)


def _placeholder_for(key: str) -> float:
    k = key.lower()
    if k in _PLACEHOLDERS:
        return _PLACEHOLDERS[k]
    if any(f in k for f in _COUNT_FRAGMENTS):
        return 0.0
    if k in _COORD_KEYS or k.endswith(("_x", "_y", "_z")):
        return 0.0
    if any(f in k for f in ("polygon", "coord", "point")):
        return 0.0
    if "angle" in k or "deg" in k:
        return 0.0
    return _GENERIC_PLACEHOLDER


def _coerce_number(value: Any) -> float | None:
    """Return float(value) for real numbers / numeric strings, else None.

    Bools are not numbers here (True in a length field is garbage, not 1mm).
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip().replace(",", "")
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _suspect_reason(key: str, value: Any, num: float | None,
                    top_level: bool = True) -> str | None:
    """Why this value is implausible, or None if it is acceptable."""
    k = key.lower()
    if k == "id" or k.endswith("_id"):
        # Identifier strings (e.g. hex dim_id "6453e241") are not
        # dimensions; float() would parse them as scientific notation
        # and fabricate a suspect that blocks VERIFIED nondeterministically.
        return None
    dim_like = _is_dimension_like(k)
    if num is None:
        # Non-numeric garbage only matters where a dimension is expected
        # (strict schema keys, top level only). Nested optional dims
        # (operations entities length=None etc.) are legitimate.
        if top_level and k in _STRICT_KEYS:
            return f"non-numeric value {value!r} for dimension '{key}'"
        return None
    if not math.isfinite(num):
        return f"non-finite value {value!r} for '{key}'"
    if num > MAX_PLAUSIBLE_MM:
        return (
            f"value {num:g} for '{key}' exceeds the plausible maximum "
            f"{MAX_PLAUSIBLE_MM:g} mm (possible unit/catalog-number confusion)"
        )
    if dim_like:
        if k in _ZERO_ALLOWED or k.endswith("_radius"):
            if num < 0:
                return f"negative dimension {num:g} for '{key}'"
        elif num <= 0:
            return f"non-positive dimension {num:g} for '{key}'"
        elif num <= TINY_MM:
            return (
                f"implausibly tiny dimension {num:g} mm for '{key}' "
                f"(<= {TINY_MM:g} mm; possible unit confusion)"
            )
    return None


def sanitize_suggested_params(
    params: dict,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[str]]:
    """Sanity-bound suggested_params before schema validation.

    Returns ``(clean_params, suspects, missing_messages)``:

    - ``clean_params``: a new dict (input never mutated) where every suspect
      numeric value — recursively, including feature_graph / holes / slots /
      profile polygons — is replaced with a safe placeholder. Suspect keys
      are added to ``_assumed_defaults_used`` (leaf path, plus the top-level
      key for nested suspects) so VERIFIED stays blocked.
    - ``suspects``: ``[{key, value, reason}, ...]`` with dotted/indexed key
      paths, e.g. ``feature_graph.holes[2].diameter``.
    - ``missing_messages``: NEEDS CLARIFICATION wording naming each suspect
      value, ready to merge into missing_info. Never a silent clamp.

    Envelope scale inconsistency (length/width/height ratio > 1000x) is
    flagged as a suspect and marked assumed, but the individually plausible
    values are left in place for the engineer to confirm.
    """
    suspects: List[Dict[str, Any]] = []
    missing: List[str] = []
    assumed: List[str] = []

    if not isinstance(params, dict):
        suspects.append({
            "key": "suggested_params",
            "value": params,
            "reason": f"suggested_params is not a dict ({type(params).__name__})",
        })
        missing.append(
            "NEEDS CLARIFICATION: suggested parameters were unreadable "
            f"({params!r}); please confirm the part dimensions."
        )
        return {"_assumed_defaults_used": ["suggested_params"]}, suspects, missing

    existing_assumed = params.get("_assumed_defaults_used")
    if isinstance(existing_assumed, (list, tuple, set)):
        for a in existing_assumed:
            if isinstance(a, str) and a not in assumed:
                assumed.append(a)

    def flag(path: str, root_key: str, value: Any, reason: str) -> None:
        suspects.append({"key": path, "value": value, "reason": reason})
        missing.append(
            f"NEEDS CLARIFICATION: suspect dimension '{path}' = {value!r} "
            f"({reason}). A placeholder was substituted and export is "
            f"blocked until the true value is confirmed."
        )
        for name in (path, root_key):
            if name not in assumed:
                assumed.append(name)

    def walk(node: Any, path: str, root_key: str, leaf_key: str) -> Any:
        if isinstance(node, dict):
            return {
                k: walk(v, f"{path}.{k}" if path else str(k), root_key or str(k), str(k))
                for k, v in node.items()
            }
        if isinstance(node, (list, tuple)):
            return [
                walk(v, f"{path}[{i}]", root_key, leaf_key)
                for i, v in enumerate(node)
            ]
        # Leaf: check numerics everywhere, garbage only for strict keys.
        if isinstance(node, (int, float, str)) or node is None:
            num = _coerce_number(node)
            reason = _suspect_reason(leaf_key, node, num, top_level=("." not in path and "[" not in path))
            if reason is not None:
                flag(path, root_key, node, reason)
                return _placeholder_for(leaf_key)
            # Numeric string in a dimension-like key that is plausible:
            # normalize to float so downstream float() calls never choke.
            if isinstance(node, str) and num is not None and _is_dimension_like(leaf_key):
                return num
        return node

    clean: Dict[str, Any] = {}
    for k, v in params.items():
        if k == "_assumed_defaults_used":
            continue
        clean[k] = walk(v, str(k), str(k), str(k))

    # Envelope scale inconsistency: individually plausible, jointly absurd.
    env = {}
    for k in ("length", "width", "height"):
        n = _coerce_number(clean.get(k))
        if n is not None and math.isfinite(n) and n > 0:
            env[k] = n
    if len(env) >= 2:
        hi_k = max(env, key=env.get)
        lo_k = min(env, key=env.get)
        ratio = env[hi_k] / env[lo_k]
        if ratio > ENVELOPE_RATIO_LIMIT:
            reason = (
                f"envelope scale inconsistency: {hi_k}={env[hi_k]:g} mm vs "
                f"{lo_k}={env[lo_k]:g} mm is a {ratio:g}x ratio "
                f"(> {ENVELOPE_RATIO_LIMIT:g}x; possible unit confusion)"
            )
            suspects.append({"key": hi_k, "value": env[hi_k], "reason": reason})
            missing.append(
                f"NEEDS CLARIFICATION: {reason}. Please confirm the true "
                f"envelope dimensions; export is blocked until confirmed."
            )
            for name in (hi_k, lo_k):
                if name not in assumed:
                    assumed.append(name)

    if assumed:
        clean["_assumed_defaults_used"] = assumed
    return clean, suspects, missing


_VALUE_FIELDS = ("value_mm", "value", "value_raw", "diameter_mm", "length_mm")


def sanitize_dims(dims: list) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """Drop implausible extracted dimensions, naming each suspect value.

    Accepts dim dicts (``value_mm`` preferred, then ``value``/``value_raw``)
    or bare numbers/numeric strings. A dim is dropped when its value is
    non-finite, > 10000, <= 0, or unreadable garbage. Clean entries are
    returned as copies, unchanged. Never raises.
    """
    clean: List[Any] = []
    suspects: List[Dict[str, Any]] = []

    if not isinstance(dims, (list, tuple)):
        if dims is None:
            return [], []
        return [], [{
            "key": "dims",
            "value": dims,
            "reason": f"dims is not a list ({type(dims).__name__})",
        }]

    for i, entry in enumerate(dims):
        if isinstance(entry, dict):
            field = next((f for f in _VALUE_FIELDS if f in entry), None)
            if field is None:
                suspects.append({
                    "key": f"dims[{i}]",
                    "value": entry,
                    "reason": "dimension entry has no numeric value field",
                })
                continue
            raw = entry.get(field)
            key = f"dims[{i}].{field}"
        else:
            raw = entry
            key = f"dims[{i}]"

        # Phase 29: catalog/part numbers (R123456789, 7+ digit
        # integers in raw text) are not dimensions and not suspects:
        # drop without a blocking clarification (the callout
        # classifier records them as catalog_meta).
        _raw_text = str(entry.get("raw_text") or "") \
            if isinstance(entry, dict) else ""
        if re.search(r"\b[A-Za-z]{1,3}\d{6,}\b|\b\d{7,}\b",
                     _raw_text):
            continue
        num = _coerce_number(raw)
        if num is None:
            reason = f"non-numeric dimension value {raw!r}"
        elif not math.isfinite(num):
            reason = f"non-finite dimension value {raw!r}"
        elif num > MAX_PLAUSIBLE_MM:
            reason = (
                f"dimension value {num:g} mm exceeds the plausible maximum "
                f"{MAX_PLAUSIBLE_MM:g} mm (possible unit/catalog-number confusion)"
            )
        elif num <= 0:
            reason = f"non-positive dimension value {num:g} mm"
        else:
            reason = None

        if reason is not None:
            suspects.append({"key": key, "value": raw, "reason": reason})
        else:
            clean.append(dict(entry) if isinstance(entry, dict) else entry)

    return clean, suspects
