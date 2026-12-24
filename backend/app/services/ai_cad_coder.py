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
5. `bd.Polyline(...)` and `bd.Line(...)` and `bd.ThreePointArc(...)` MUST be called inside `with bd.BuildLine():` followed by `bd.make_face()`.
6. When revolving around `bd.Axis.Z`, sketch on `bd.Plane.XZ` (NEVER `Plane.XY`) with `(radius, z)` points! When revolving around `bd.Axis.X`, sketch on `bd.Plane.XY` with `(x, radius)` points!
7. Avoid risky global `fillet()`/`chamfer()` calls that can throw OpenCASCADE topology errors unless strictly scoped; prefer explicit profile chamfers/arcs/RectangleRounded/SlotOverall!
8. Boolean operations (`+`, `-`) can occasionally return a ShapeList — unwrap with `part = part.solids()[0]` only if needed, and ensure every sketch is closed and positive volume.
9. Be 100% honest: list any unannotated/unclear dimensions you had to infer in `assumptions` and `missing_dimensions`.

Return ONLY valid JSON (no markdown fences) with this exact schema:
{{
  "part_name": "concise descriptive name (include drawing no if visible)",
  "reasoning": "clear summary of views and features reconstructed",
  "assumptions": ["list of any inferred/assumed minor dimensions"],
  "missing_dimensions": ["list of dimensions not readable on drawing"],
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


def _call_gemini_vision(image_path: Path, api_key: str, prompt: str, model: str = "gemini-2.5-flash") -> Dict[str, Any]:
    img_bytes = image_path.read_bytes()
    b64 = base64.b64encode(img_bytes).decode("ascii")
    mime = "image/jpeg" if image_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime, "data": b64}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.15},
    }
    with httpx.Client(timeout=90.0) as client:
        resp = client.post(url, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini Vision API returned HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()

    text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # Extract outermost JSON object if the model added prose
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        text = text[start:end + 1]
    return json.loads(text)


def generate_and_verify_cad_script(
    image_path: Path,
    api_key: str,
    extracted_dims: List[Dict[str, Any]],
    raw_texts: List[str],
    units: str = "mm",
    projection: str = "third_angle",
    max_attempts: int = 3,
) -> Dict[str, Any]:
    """Generate a parametric build123d script via Gemini Vision and self-repair until OpenCASCADE passes."""
    last_error: Optional[str] = None
    last_code: Optional[str] = None

    for attempt in range(1, max_attempts + 1):
        prompt = _build_gemini_prompt(
            extracted_dims=extracted_dims,
            raw_texts=raw_texts,
            units=units,
            projection=projection,
            feedback_error=last_error,
            previous_code=last_code,
        )
        ai_data = _call_gemini_vision(image_path, api_key, prompt)
        cad_script = str(ai_data.get("cad_script") or "").strip()
        ai_params = ai_data.get("params") if isinstance(ai_data.get("params"), dict) else None
        last_code = cad_script

        try:
            _, feature_log, merged_params = execute_cad_script(cad_script, ai_params)
            return {
                "part_name": str(ai_data.get("part_name") or "AI Reconstructed Part")[:80],
                "reasoning": str(ai_data.get("reasoning") or ""),
                "assumptions": list(ai_data.get("assumptions") or []),
                "missing_dimensions": list(ai_data.get("missing_dimensions") or []),
                "cad_script": cad_script,
                "script_params": merged_params,
                "feature_log": feature_log,
                "attempts": attempt,
            }
        except CadScriptError as exc:
            logger.warning("AI CAD script attempt %d/%d failed: %s", attempt, max_attempts, exc)
            last_error = str(exc)

    raise CadScriptError(
        f"AI CAD coder failed to produce a valid OpenCASCADE solid after {max_attempts} attempts. Last error: {last_error}"
    )
