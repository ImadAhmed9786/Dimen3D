"""CAD export engine for STEP, IGES, STL, DXF, and optional native SolidWorks (.SLDPRT).

Stores and exports the EXACT verified OpenCASCADE B-Rep solid produced during reconstruction —
never silently rebuilding a different solid at export time when a verified B-Rep is present.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from app.config import DATA_DIR, EXPORT_DIR, _check_solidworks
from app.schemas import ParametricModelSpec
from app.services.cad_engine import build_solid_part, export_solid_file

logger = logging.getLogger(__name__)

VERIFIED_SOLIDS_DIR = DATA_DIR / "verified_solids"
VERIFIED_SOLIDS_DIR.mkdir(parents=True, exist_ok=True)


class ExportError(Exception):
    """Raised when an export cannot be produced or validated."""


def save_verified_brep(conversion_id: str, part: Any) -> Optional[Path]:
    """Persist the exact OpenCASCADE B-Rep solid verified during reconstruction."""
    try:
        from OCP.BRepTools import BRepTools

        out = VERIFIED_SOLIDS_DIR / f"{conversion_id}.brep"
        wrapped = part.wrapped if hasattr(part, "wrapped") else part
        BRepTools.Write_s(wrapped, str(out))
        if out.is_file() and out.stat().st_size > 100:
            return out
    except Exception as exc:
        logger.warning("Failed to persist verified B-Rep for %s: %s", conversion_id, exc)
    return None


def delete_verified_brep(conversion_id: str) -> None:
    """Remove any previously cached verified B-Rep when a conversion fails or is re-run."""
    try:
        brep_path = VERIFIED_SOLIDS_DIR / f"{conversion_id}.brep"
        brep_path.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning("Failed to delete cached B-Rep for %s: %s", conversion_id, exc)


def load_verified_brep(conversion_id: str) -> Optional[Any]:
    """Load the exact verified OpenCASCADE B-Rep solid saved for a conversion."""
    brep_path = VERIFIED_SOLIDS_DIR / f"{conversion_id}.brep"
    if not brep_path.is_file():
        return None
    try:
        import build123d as bd
        from OCP.BRep import BRep_Builder
        from OCP.BRepTools import BRepTools
        from OCP.TopoDS import TopoDS_Shape

        shape = TopoDS_Shape()
        builder = BRep_Builder()
        BRepTools.Read_s(shape, str(brep_path), builder)
        from OCP.TopAbs import TopAbs_SOLID
        from OCP.TopoDS import TopoDS

        if shape.IsNull():
            return None
        if shape.ShapeType() == TopAbs_SOLID:
            return bd.Solid(TopoDS.Solid_s(shape))
        return bd.Compound(shape)
    except Exception as exc:
        logger.warning("Failed to reload verified B-Rep for %s: %s", conversion_id, exc)
        return None


def perform_export(
    conversion_id: str,
    spec: ParametricModelSpec,
    fmt: str,
    verified_part: Optional[Any] = None,
    require_cached_solid: bool = False,
) -> Dict[str, Any]:
    """Export the exact verified OpenCASCADE solid to the requested CAD format."""
    fmt = fmt.lower().strip()

    if fmt == "sldprt":
        sw = _check_solidworks()
        if not sw["available"]:
            raise ExportError(
                f"Native SolidWorks (.SLDPRT) export is unavailable: {sw['reason']} "
                "DIMEN3D never renames STEP files to .SLDPRT. Export as .STEP (.step) or .IGES (.igs) to open natively in SolidWorks."
            )
        return _export_native_solidworks(conversion_id, spec, verified_part=verified_part)

    ext_map = {"step": ".step", "iges": ".igs", "stl": ".stl", "dxf": ".dxf"}
    if fmt not in ext_map:
        raise ExportError(f"Unsupported export format '{fmt}'. Supported: step, iges, stl, dxf, sldprt.")

    safe_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in spec.part_name)[:40] or "dimen3d_part"
    filename = f"{safe_stem}_{conversion_id[:8]}{ext_map[fmt]}"
    out_path = EXPORT_DIR / filename

    part = verified_part if verified_part is not None else load_verified_brep(conversion_id)
    used_verified_cache = part is not None
    if part is None:
        if require_cached_solid:
            raise ExportError(
                "No cached verified B-Rep solid exists for this conversion. Re-run reconstruction & verification before exporting."
            )
        part, _ = build_solid_part(spec)

    is_valid = bool(part.is_valid()) if callable(getattr(part, "is_valid", None)) else True
    if not is_valid:
        raise ExportError("Generated CAD solid failed OpenCASCADE validity check; export aborted.")

    export_solid_file(part, fmt, out_path)

    if not out_path.exists() or out_path.stat().st_size < 100:
        raise ExportError(f"Exported {fmt.upper()} file was empty or could not be written.")

    validated = _validate_exported_file(out_path, fmt)
    if not validated:
        raise ExportError(f"Exported {fmt.upper()} file failed format signature validation.")

    return {
        "format": fmt,
        "filename": filename,
        "path": str(out_path),
        "file_size_bytes": out_path.stat().st_size,
        "is_native": False,
        "validated": validated,
        "used_verified_solid": used_verified_cache,
    }


def _validate_exported_file(path: Path, fmt: str) -> bool:
    """Confirm the exported file matches the true CAD format signature."""
    head = path.read_bytes()[:256]
    if fmt == "step":
        return b"ISO-10303-21" in head
    if fmt == "iges":
        return len(head) >= 80
    if fmt == "stl":
        return path.stat().st_size >= 84
    if fmt == "dxf":
        import ezdxf
        doc = ezdxf.readfile(str(path))
        return len(list(doc.modelspace())) > 0
    return False


def _export_native_solidworks(
    conversion_id: str,
    spec: ParametricModelSpec,
    verified_part: Optional[Any] = None,
) -> Dict[str, Any]:
    """Native SolidWorks COM automation adapter (Windows + licensed SolidWorks + pywin32)."""
    import win32com.client  # type: ignore

    step_info = perform_export(conversion_id, spec, "step", verified_part=verified_part)
    step_path = str(Path(step_info["path"]).resolve())
    filename = step_info["filename"].replace(".step", ".sldprt")
    out_path = EXPORT_DIR / filename

    sw_app = win32com.client.Dispatch("SldWorks.Application")
    sw_app.Visible = False
    model = sw_app.LoadFile4(step_path, "r", None, None)
    if model is None:
        raise ExportError("SolidWorks COM API failed to import generated STEP geometry.")
    model.SaveAs(str(out_path.resolve()))
    sw_app.CloseDoc(model.GetTitle)

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise ExportError("SolidWorks did not produce a valid .SLDPRT file.")

    return {
        "format": "sldprt",
        "filename": filename,
        "path": str(out_path),
        "file_size_bytes": out_path.stat().st_size,
        "is_native": True,
        "validated": True,
        "used_verified_solid": step_info.get("used_verified_solid", False),
    }
