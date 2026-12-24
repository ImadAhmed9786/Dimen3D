"""Automated SolidWorks-style AI CAD Coder: Drawing Image -> Parametric build123d (OpenCASCADE) Script.

Converts ANY engineering drawing (image or PDF page) into a genuine, parametric, AST-validated
build123d / OpenCASCADE B-Rep solid using Gemini Vision with automatic execution & self-repair.
"""
from __future__ import annotations

import ast
import base64
import concurrent.futures
import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

_ALLOWED_IMPORTS = {"math", "build123d"}
_FORBIDDEN_NAMES = {
    "__import__", "open", "eval", "exec", "compile", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
    "os", "sys", "subprocess", "shutil", "pathlib", "socket", "urllib",
    "http", "requests", "httpx", "ctypes", "pickle", "tempfile", "glob",
}


class CadScriptError(Exception):
    """Raised when an AI/user CAD script fails safety validation or geometry execution."""


def _as_solid(obj: Any) -> Any:
    if hasattr(obj, "part") and hasattr(obj.part, "bounding_box"):
        obj = obj.part
    if hasattr(obj, "solids"):
        try:
            solids = list(obj.solids())
            if len(solids) == 1:
                return solids[0]
            if len(solids) > 1:
                return obj
        except Exception:
            pass
    if isinstance(obj, (list, tuple)) and obj:
        return max(obj, key=lambda s: float(getattr(s, "volume", 0.0)))
    return obj


def validate_cad_script(code: str) -> None:
    """Strictly verify a generated/edited CAD script using Python AST allow-listing."""
    if not code or not code.strip():
        raise CadScriptError("CAD script is empty.")
    if len(code) > 40000:
        raise CadScriptError("CAD script exceeds maximum allowed size (40 KB).")

    try:
        tree = ast.parse(code, filename="<cad_script>")
    except SyntaxError as exc:
        raise CadScriptError(f"Python syntax error on line {exc.lineno}: {exc.msg}") from exc

    has_build_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    raise CadScriptError(f"Disallowed import '{alias.name}'. Only 'math' and 'build123d' are permitted.")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _ALLOWED_IMPORTS:
                raise CadScriptError(f"Disallowed import from '{node.module}'. Only 'math' and 'build123d' are permitted.")
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES:
                raise CadScriptError(f"Disallowed symbol '{node.id}' in CAD script.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                raise CadScriptError(f"Disallowed dunder attribute '{node.attr}' in CAD script.")
        elif isinstance(node, ast.FunctionDef) and node.name == "build_part":
            has_build_fn = True

    if not has_build_fn:
        raise CadScriptError("CAD script must define `def build_part(params):` returning a build123d solid.")


def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    root = name.split(".")[0]
    if root not in _ALLOWED_IMPORTS:
        raise ImportError(f"Import '{name}' is blocked in CAD sandbox.")
    return __import__(name, globals_, locals_, fromlist, level)


def _safe_builtins() -> Dict[str, Any]:
    return {
        "__import__": _safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "pow": pow,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "ZeroDivisionError": ZeroDivisionError,
        "True": True,
        "False": False,
        "None": None,
    }


def _execute_in_namespace(code: str, param_overrides: Optional[Dict[str, Any]]) -> Tuple[Any, Dict[str, float]]:
    import build123d as bd

    ns: Dict[str, Any] = {
        "__builtins__": _safe_builtins(),
        "__name__": "<cad_script>",
        "bd": bd,
        "math": math,
    }
    compiled = compile(code, "<cad_script>", "exec")
    exec(compiled, ns, ns)  # noqa: S102 — strictly AST-validated and sandboxed above

    base_params = ns.get("PARAMS", {})
    if not isinstance(base_params, dict):
        base_params = {}
    merged: Dict[str, float] = {}
    for k, v in base_params.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            merged[str(k)] = float(v)
    if param_overrides:
        for k, v in param_overrides.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                merged[str(k)] = float(v)

    build_fn = ns["build_part"]
    result = build_fn(dict(merged))
    if result is None:
        raise CadScriptError("`build_part(params)` returned None instead of a build123d solid.")
    solid = _as_solid(result)
    return solid, merged


def execute_cad_script(
    code: str,
    param_overrides: Optional[Dict[str, Any]] = None,
    timeout_sec: float = 20.0,
) -> Tuple[Any, List[Dict[str, Any]], Dict[str, float]]:
    """Validate, safely execute, and geometrically verify a parametric build123d script."""
    validate_cad_script(code)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_execute_in_namespace, code, param_overrides)
        try:
            solid, merged_params = future.result(timeout=timeout_sec)
        except concurrent.futures.TimeoutError as exc:
            raise CadScriptError(f"CAD script execution exceeded {timeout_sec:.0f}s timeout.") from exc
        except CadScriptError:
            raise
        except Exception as exc:
            raise CadScriptError(f"CAD script failed during execution: {type(exc).__name__}: {exc}") from exc

    # Verify genuine OpenCASCADE solid geometry
    if not hasattr(solid, "bounding_box"):
        raise CadScriptError("Returned object is not a valid OpenCASCADE shape.")
    vol = float(getattr(solid, "volume", 0.0) or 0.0)
    if not math.isfinite(vol) or vol <= 0.01:
        raise CadScriptError(f"Generated shape has invalid volume ({vol:.4f} mm³). Ensure closed sketches and solid operations.")
    is_valid = bool(solid.is_valid()) if callable(getattr(solid, "is_valid", None)) else bool(getattr(solid, "is_valid", True))
    if not is_valid:
        raise CadScriptError("OpenCASCADE reported invalid B-Rep topology (is_valid() == False).")

    bb = solid.bounding_box()
    if not all(math.isfinite(v) for v in (bb.size.X, bb.size.Y, bb.size.Z)):
        raise CadScriptError("Generated solid has non-finite bounding box.")

    feature_log: List[Dict[str, Any]] = [
        {
            "id": "ai_script_build",
            "name": f"AI Parametric Script ({bb.size.X:.1f}×{bb.size.Y:.1f}×{bb.size.Z:.1f} mm)",
            "type": "script",
            "parameters": merged_params,
            "status": "ok",
        },
        {
            "id": "ai_script_valid",
            "name": f"OpenCASCADE Solid Check (V={vol:,.0f} mm³)",
            "type": "validation",
            "parameters": {"volume_mm3": round(vol, 2), "is_valid": is_valid},
            "status": "ok",
        },
    ]
    return solid, feature_log, merged_params


def _build_gemini_prompt(
    extracted_dims: List[Dict[str, Any]],
    raw_texts: List[str],
    units: str,
    projection: str,
    feedback_error: Optional[str] = None,
    previous_code: Optional[str] = None,
) -> str:
    dims_preview = [
        f"{d.get('raw_text') or d.get('value')} ({d.get('kind', 'unknown')}, {d.get('unit', units)})"
        for d in extracted_dims[:40]
    ]
    base = f"""You are a principal mechanical CAD engineer specializing in SolidWorks and OpenCASCADE (`build123d` v0.9.1).
Carefully inspect EVERY view in this 2D engineering drawing (Front, Top, Side, Section A-A, Isometric, title block, BOM, notes).

Units hint: {units} (CONVERT ALL dimensions to millimetres inside the code!).
Projection standard hint: {projection}.
OCR text found (may contain errors/omissions — trust the drawing image itself first!): {raw_texts[:60]}
Extracted dimensions hint: {dims_preview}

Write a genuine, accurate, parametric `build123d` v0.9.1 script that reconstructs this EXACT mechanical part as a watertight 3D B-Rep solid (NOT a flat bounding box or traced silhouette!).
Model every real visible feature: cylindrical shells, flanges, stepped bores, conical reducers, keyways, wrench flats, holes, bolt circles, obround slots, mounting feet, ribs/gussets, hollow square tubing, chamfers, fillets, lugs, etc.

CRITICAL `build123d` v0.9.1 API RULES (follow strictly so the code executes on the first try!):
1. Only import `math` and `import build123d as bd`. No other imports, no file I/O.
2. Define a top-level dict `PARAMS = {{...}}` containing the key numeric dimensions in mm (e.g. `"length": 120.0`, `"bore_d": 30.0`, etc.).
3. Define `def build_part(params):` that reads from `params.get(...)` and returns a single valid `bd.Part` / `bd.Solid`.
4. NEVER call `.rotated(...)` — the method in build123d 0.9.1 is `.rotate(bd.Axis.X, angle_deg)`!
5. `bd.Polyline(...)`, `bd.Line(...)`, and `bd.ThreePointArc(...)` go inside `with bd.BuildLine():`, then call `bd.make_face()` on the next line inside `with bd.BuildSketch():` (AFTER exiting `BuildLine`). NEVER call `bd.make_face()` after `bd.Polygon`, `bd.Circle`, `bd.Rectangle`, or `bd.SlotOverall` — those already create faces!
6. When revolving around `bd.Axis.Z`, sketch on `bd.Plane.XZ` (NEVER `Plane.XY`) with `(radius, z)` points! When revolving around `bd.Axis.X`, sketch on `bd.Plane.XY` with `(x, radius)` points!
7. Avoid risky global `fillet()`/`chamfer()` calls that can throw OpenCASCADE topology errors unless strictly scoped; prefer explicit profile chamfers/arcs/RectangleRounded/SlotOverall!
8. Boolean operations (`+`, `-`) can occasionally return a ShapeList — unwrap with `part = part.solids()[0]` only if needed, and ensure every sketch is closed and positive volume. NEVER pass a Solid/Compound/Face into `bd.BuildSketch(...)` — always pass a `bd.Plane` (`bd.Plane.XY`, `bd.Plane.XZ`, `bd.Plane.YZ`, or `bd.Plane.XY.offset(z)`).
9. Prefer simple reliable algebra primitives (`bd.Box`, `bd.Cylinder`, `bd.revolve` of a closed `bd.Polygon` on `bd.Plane.XZ`/`bd.Plane.XY`, `bd.extrude`) over fragile loft/sweep/multi-face operations that throw `StdFail_NotDone`. Do NOT add `if __name__ == "__main__":`.
10. Be 100% honest: list any unannotated/unclear dimensions you had to infer in `assumptions` and `missing_dimensions`.

Return ONLY valid JSON (no markdown fences) with this exact schema:
{{
  "part_name": "concise descriptive name (include drawing no if visible)",
  "reasoning": "clear summary of views and features reconstructed",
  "assumptions": ["list of any inferred/assumed minor dimensions"],
  "missing_dimensions": ["list of dimensions not readable on drawing"],
  "section_plane": "YZ" | "XZ" | "XY",
  "params": {{ "length": 100.0, ... }},
  "cad_script": "import math\\nimport build123d as bd\\n\\nPARAMS = {{...}}\\n\\ndef build_part(params):\\n    ...\\n    return part"
}}"""

    if feedback_error and previous_code:
        base += f"""

PREVIOUS ATTEMPT FAILED! Fix the bug cleanly and return the corrected JSON.
Error message:
{feedback_error}

Previous script:
{previous_code[:6000]}"""
    return base


def _extract_json(text: str) -> Dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        cleaned = cleaned[start:end + 1]
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Strict=False tolerates raw control chars/newlines inside generated Python code strings
        return json.loads(cleaned, strict=False)


def _encode_image_part(image_path: Path, max_dim: int = 1280) -> Dict[str, Any]:
    """Encode image compactly (JPEG q=88) for fast, reliable Gemini Vision uploads without losing legible dims."""
    from io import BytesIO
    from PIL import Image

    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        if max(rgb.width, rgb.height) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=88, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {"inline_data": {"mime_type": "image/jpeg", "data": b64}}


def _call_gemini_vision(image_path: Path, api_key: str, prompt: str, model: str = "gemini-3-flash-preview") -> Dict[str, Any]:
    from app.services.gemini_client import call_gemini_generate

    text, used_model = call_gemini_generate(
        api_key=api_key,
        parts=[{"text": prompt}, _encode_image_part(image_path)],
        temperature=0.15,
        timeout_sec=55.0,
        json_mode=True,
    )
    logger.info("AI CAD coder used Gemini model: %s", used_model)
    return _extract_json(text)


def _build_critic_prompt(
    iteration: int,
    max_iterations: int,
    current_code: str,
    verification: Dict[str, Any],
    units: str,
    projection: str,
) -> str:
    chk = verification.get("checks", {})
    integ = chk.get("CHECK_F_SOLID_INTEGRITY", {})
    sec = chk.get("CHECK_D_SECTION_CUT", {})
    dimc = chk.get("CHECK_E_DIMENSIONS", {})
    front = chk.get("CHECK_A_FRONT_PROJECTION", {})
    contour = front.get("contour_metrics", {})

    return f"""You are an INDEPENDENT principal mechanical CAD verification & repair engineer.
Compare Image 1 (ORIGINAL 2D engineering drawing) against Image 2 (our generated 6-panel CAD verification sheet: Original | FRONT X-Z | TOP X-Y | SIDE Y-Z | SECTION Cut | 3D Isometric).

Iteration: {iteration} / {max_iterations} | Units: {units} | Projection: {projection}

MEASURED OPENCASCADE B-REP FACTS (trust these exact numbers, NOT visual guesses):
- Valid solid: {integ.get('is_valid_solid')} | BRepCheck: {integ.get('brep_check_valid')} | Solid count: {integ.get('solid_count')} (MUST be 1 connected body!)
- Integrity issues: {integ.get('issues')}
- Bounding box (X, Y, Z mm): Front={front.get('model_extents_mm')}, Side(Y,Z)={chk.get('CHECK_B_SIDE_PROJECTION', {}).get('model_extents_mm')}, Top(X,Y)={chk.get('CHECK_C_TOP_PROJECTION', {}).get('model_extents_mm')}
- Volume: {integ.get('volume_mm3')} mm³ | Cylinders detected in B-Rep (Ø mm): {integ.get('detected_cyl_diameters_mm')}
- Section cut ({sec.get('plane')} @ {sec.get('offset_mm')} mm): status={sec.get('status')}, area={sec.get('section_area_mm2')} mm², loops={sec.get('loop_count')}, internal_cavity={sec.get('has_internal_cavity')}
- Explicit dimension checks: {dimc.get('checks')}
- Separate contour/aspect metric: model_H/W={contour.get('model_front_aspect_h_over_w')}, drawing_H/W={contour.get('drawing_front_aspect_h_over_w')}, IoU={contour.get('silhouette_iou')}

CURRENT `build123d` SCRIPT:
```python
{current_code[:7000]}
```

AUDIT EVERY SINGLE VIEW CAREFULLY:
1. FRONT vs original front: outer contour, circular profiles/flanges, holes, bolt circles, mounting feet, ribs, lugs, overall proportions.
2. TOP vs original top: width, depth, symmetry, hole positions, mounting foot span, ribs.
3. SIDE vs original side: depth/length, flange thickness, steps, rear housing/extension.
4. SECTION vs original section A-A: hollow bores, stepped internal diameters, internal shoulders, recesses, wall thickness, axial lengths.
5. ISO vs original isometric reference(s).
6. EXPLICIT DIMENSIONS vs measured bbox & cylinder diameters.

BE STRICT AND HONEST:
- Mark `"VERIFIED"` ONLY if all major visible features, mounting structures, internal stepped bores/cavities, hole patterns, orientations, and explicit dimensions genuinely match the original drawing with NO major discrepancy and solid_count == 1!
- Mark `"INSUFFICIENT_INFO"` ONLY if critical dimensions cannot be read from the drawing AND the visible geometry already matches everything verifiable.
- Otherwise mark `"NEEDS_CORRECTION"`, list EVERY specific discrepancy with root-cause category, and provide a CORRECTED parametric `build123d` v0.9.1 script fixing those exact discrepancies!
- Follow build123d v0.9.1 rules: only `math` and `import build123d as bd`, NO `.rotated()` (use `.rotate(axis, deg)`), `Polyline`/`Line`/`ThreePointArc` inside `with bd.BuildLine():`, `Plane.XZ` for `Axis.Z` revolve `(r, z)`, `Plane.XY` for `Axis.X` revolve `(x, r)`, fuse feet/ribs/bosses so `solid_count == 1`!

Return ONLY valid JSON (no markdown fences):
{{
  "verdict": "VERIFIED" | "NEEDS_CORRECTION" | "INSUFFICIENT_INFO",
  "discrepancies": [
    {{
      "view": "front|top|side|section|iso|dims",
      "category": "dimension_extraction|feature_recognition|coordinate_alignment|modelling_operation|missing_geometry|feature_positioning",
      "severity": "major|minor",
      "description": "specific measurable discrepancy"
    }}
  ],
  "missing_dimensions": ["unreadable or missing dims"],
  "assumptions": ["any minor unannotated features inferred"],
  "fix_plan": "exact geometric changes made to resolve discrepancies (empty if VERIFIED)",
  "section_plane": "YZ" | "XZ" | "XY",
  "params": {{ "length": 100.0, ... }},
  "cad_script": "corrected full Python script (omit or repeat current if VERIFIED)"
}}"""


def _call_gemini_critic_and_repair(
    original_image_path: Path,
    verification_image_path: Path,
    api_key: str,
    prompt: str,
) -> Dict[str, Any]:
    from app.services.gemini_client import call_gemini_generate

    text, used_model = call_gemini_generate(
        api_key=api_key,
        parts=[
            {"text": prompt},
            {"text": "IMAGE 1 — ORIGINAL 2D ENGINEERING DRAWING:"},
            _encode_image_part(original_image_path, max_dim=1280),
            {"text": "IMAGE 2 — GENERATED 6-PANEL CAD VERIFICATION SHEET:"},
            _encode_image_part(verification_image_path, max_dim=1280),
        ],
        temperature=0.15,
        timeout_sec=65.0,
        json_mode=True,
    )
    logger.info("AI CAD critic/repair used Gemini model: %s", used_model)
    return _extract_json(text)


def generate_and_verify_cad_script(
    image_path: Path,
    api_key: str,
    extracted_dims: List[Dict[str, Any]],
    raw_texts: List[str],
    units: str = "mm",
    projection: str = "third_angle",
    max_attempts: int = 10,
    verification_image_path: Optional[Path] = None,
    front_view_bounds: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate parametric build123d code, render Front/Top/Side/Section/Iso projections,
    independently audit against the original drawing, and iteratively self-repair up to max_attempts!
    """
    from app.services.cad_engine import tessellate_solid
    from app.services.cad_verifier import verify_cad_against_drawing

    out_png = verification_image_path or image_path.with_name(f"{image_path.stem}_verification.png")
    tmp_png = out_png.with_name(f"{out_png.stem}_iter_tmp.png")

    last_error: Optional[str] = None
    last_code: Optional[str] = None
    section_plane = "YZ"
    part_name = "AI Reconstructed Part"
    reasoning = ""
    assumptions: List[str] = []
    missing_dims: List[str] = []

    iteration_history: List[Dict[str, Any]] = []
    best_rank: Optional[Tuple[int, int, int, int, int]] = None
    best_bundle: Optional[Dict[str, Any]] = None
    current_code = ""
    current_params: Dict[str, float] = {}
    current_dims = list(extracted_dims)

    # Step 1: Obtain initial valid OpenCASCADE solid (up to 5 syntax/runtime retries before visual loop)
    for boot in range(1, 6):
        prompt = _build_gemini_prompt(
            extracted_dims=extracted_dims,
            raw_texts=raw_texts,
            units=units,
            projection=projection,
            feedback_error=last_error,
            previous_code=last_code,
        )
        try:
            ai_data = _call_gemini_vision(image_path, api_key, prompt)
        except Exception as exc:
            logger.warning("Initial CAD bootstrap %d/3 JSON/API error: %s", boot, exc)
            last_error = f"Previous response was invalid JSON or API failed: {exc}"
            continue
        cad_script = str(ai_data.get("cad_script") or "").strip()
        ai_params = ai_data.get("params") if isinstance(ai_data.get("params"), dict) else None
        last_code = cad_script
        part_name = str(ai_data.get("part_name") or part_name)[:80]
        reasoning = str(ai_data.get("reasoning") or reasoning)
        assumptions = list(ai_data.get("assumptions") or [])
        missing_dims = list(ai_data.get("missing_dimensions") or [])
        if str(ai_data.get("section_plane", "")).upper() in ("YZ", "XZ", "XY"):
            section_plane = str(ai_data["section_plane"]).upper()

        try:
            solid, feature_log, merged_params = execute_cad_script(cad_script, ai_params)
            current_code = cad_script
            current_params = merged_params
            break
        except CadScriptError as exc:
            logger.warning("Initial CAD bootstrap %d/3 failed: %s", boot, exc)
            last_error = str(exc)
    else:
        raise CadScriptError(
            f"AI CAD coder failed to produce an executable OpenCASCADE solid after 5 bootstrap attempts. Last error: {last_error}"
        )

    # Step 2: Mandatory visual + geometric CHECK A–F verification & iterative self-repair loop!
    max_iters = max(1, min(10, int(max_attempts)))
    for it in range(1, max_iters + 1):
        tess = tessellate_solid(solid)
        cad_result = {
            "kernel": "build123d / OpenCASCADE (OCP)",
            "part_name": part_name,
            "part_type": "custom_script",
            "feature_tree": feature_log,
            "mesh": tess["mesh"],
            "properties": tess["properties"],
        }

        # Pre-critic verification (generates the 6-panel Front/Top/Side/Section/Iso PNG!)
        verification = verify_cad_against_drawing(
            part=solid,
            cad_result=cad_result,
            original_image_path=image_path,
            explicit_dims=current_dims,
            front_view_bounds=front_view_bounds,
            out_image_path=tmp_png,
            title=part_name,
            section_plane=section_plane,
            iteration=it,
            critic_verdict=None,
            missing_dimensions=missing_dims,
        )

        # Call independent multimodal critic + repair engineer comparing Original vs 6-Panel PNG
        critic_prompt = _build_critic_prompt(
            iteration=it,
            max_iterations=max_iters,
            current_code=current_code,
            verification=verification,
            units=units,
            projection=projection,
        )
        try:
            crit = _call_gemini_critic_and_repair(image_path, tmp_png, api_key, critic_prompt)
        except Exception as exc:
            logger.warning("Critic call failed on iter %d: %s", it, exc)
            crit = {
                "verdict": "NEEDS_CORRECTION",
                "discrepancies": [{"view": "all", "category": "modelling_operation", "severity": "major", "description": f"Critic error: {exc}"}],
                "missing_dimensions": missing_dims,
                "assumptions": assumptions,
                "fix_plan": "",
            }

        verdict = str(crit.get("verdict") or "NEEDS_CORRECTION").upper()
        if verdict not in ("VERIFIED", "NEEDS_CORRECTION", "INSUFFICIENT_INFO"):
            verdict = "NEEDS_CORRECTION"
        discrepancies = list(crit.get("discrepancies") or [])
        missing_dims = list(crit.get("missing_dimensions") or missing_dims)
        assumptions = list(crit.get("assumptions") or assumptions)
        fix_plan = str(crit.get("fix_plan") or "")
        if str(crit.get("section_plane", "")).upper() in ("YZ", "XZ", "XY"):
            section_plane = str(crit["section_plane"]).upper()

        # Re-render status badge honestly with critic verdict
        verification = verify_cad_against_drawing(
            part=solid,
            cad_result=cad_result,
            original_image_path=image_path,
            explicit_dims=current_dims,
            front_view_bounds=front_view_bounds,
            out_image_path=tmp_png,
            title=part_name,
            section_plane=section_plane,
            iteration=it,
            critic_verdict=verdict,
            missing_dimensions=missing_dims,
        )

        final_status = verification["accuracy_status"]
        integ = verification["checks"]["CHECK_F_SOLID_INTEGRITY"]
        dim_failed = int(verification["checks"]["CHECK_E_DIMENSIONS"]["failed_count"])
        major_cnt = sum(1 for d in discrepancies if str(d.get("severity", "major")).lower() == "major")
        minor_cnt = len(discrepancies) - major_cnt

        iteration_history.append({
            "iteration": it,
            "critic_verdict": verdict,
            "accuracy_status": final_status,
            "solid_valid": integ["is_valid_solid"] and integ["brep_check_valid"],
            "solid_count": integ["solid_count"],
            "volume_mm3": integ["volume_mm3"],
            "bbox_mm": [
                cad_result["properties"]["bounding_box"]["size_x"],
                cad_result["properties"]["bounding_box"]["size_y"],
                cad_result["properties"]["bounding_box"]["size_z"],
            ],
            "section_area_mm2": verification["checks"]["CHECK_D_SECTION_CUT"]["section_area_mm2"],
            "dim_failed": dim_failed,
            "major_discrepancies": major_cnt,
            "minor_discrepancies": minor_cnt,
            "discrepancies": discrepancies,
            "fix_plan": fix_plan,
        })

        # Keep BEST validated iteration (never blindly overwrite with a worse regression!)
        rank = (
            0 if final_status == "VERIFIED" else (1 if final_status == "INSUFFICIENT_INFO" else 2),
            0 if integ["status"] == "PASS" else 1,
            dim_failed,
            major_cnt,
            minor_cnt,
        )
        if best_rank is None or rank <= best_rank:
            best_rank = rank
            if tmp_png.exists():
                out_png.write_bytes(tmp_png.read_bytes())
            best_bundle = {
                "part_name": part_name,
                "reasoning": reasoning,
                "assumptions": assumptions,
                "missing_dimensions": missing_dims,
                "discrepancies": discrepancies,
                "cad_script": current_code,
                "script_params": dict(current_params),
                "feature_log": feature_log,
                "attempts": it,
                "accuracy_status": final_status,
                "verification": {**verification, "verification_image_path": str(out_png)},
                "section_plane": section_plane,
            }

        # Stop early ONLY if genuinely verified OR blocked by missing unrecoverable drawing dimensions!
        if final_status == "VERIFIED" or verdict == "INSUFFICIENT_INFO":
            break

        if it >= max_iters:
            break

        # Apply the critic's corrected script for the next iteration (skip if empty/unchanged)
        next_code = str(crit.get("cad_script") or "").strip()
        next_params = crit.get("params") if isinstance(crit.get("params"), dict) else current_params
        if not next_code:
            break
        try:
            next_solid, next_log, next_merged = execute_cad_script(next_code, next_params)
            solid, feature_log, current_code, current_params = next_solid, next_log, next_code, next_merged
        except CadScriptError as exc:
            logger.warning("Repair iter %d script failed execution: %s — asking Gemini to fix syntax.", it, exc)
            # Quick runtime repair without wasting remaining visual iterations
            try:
                fix_prompt = _build_gemini_prompt(
                    extracted_dims=current_dims,
                    raw_texts=raw_texts,
                    units=units,
                    projection=projection,
                    feedback_error=str(exc),
                    previous_code=next_code,
                )
                repaired = _call_gemini_vision(image_path, api_key, fix_prompt)
                r_code = str(repaired.get("cad_script") or "").strip()
                r_params = repaired.get("params") if isinstance(repaired.get("params"), dict) else next_params
                next_solid, next_log, next_merged = execute_cad_script(r_code, r_params)
                solid, feature_log, current_code, current_params = next_solid, next_log, r_code, next_merged
            except Exception as exc2:
                logger.warning("Runtime repair also failed on iter %d: %s — stopping with best solid.", it, exc2)
                break

    try:
        tmp_png.unlink(missing_ok=True)
    except Exception:
        pass

    assert best_bundle is not None
    best_bundle["iteration_history"] = iteration_history
    return best_bundle
