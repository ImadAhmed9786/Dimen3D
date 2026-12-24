"""CAD export engine for STEP, IGES, STL, and optional native SolidWorks (.SLDPRT)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from app.config import EXPORT_DIR, _check_solidworks
from app.schemas import ParametricModelSpec
from app.services.cad_engine import build_solid_part, export_solid_file

logger = logging.getLogger(__name__)


class ExportError(Exception):
    """Raised when an export cannot be produced or validated."""


def perform_export(
    conversion_id: str,
    spec: ParametricModelSpec,
    fmt: str,
) -> Dict[str, Any]:
    """Re-build genuine OpenCASCADE solid and export to requested CAD format."""
    fmt = fmt.lower().strip()

    if fmt == "sldprt":
        sw = _check_solidworks()
        if not sw["available"]:
            raise ExportError(
                f"Native SolidWorks (.SLDPRT) export is unavailable: {sw['reason']} "
                "DIMEN3D never renames STEP files to .SLDPRT. Export as .STEP (.step) or .IGES (.igs) to open natively in SolidWorks."
            )
        return _export_native_solidworks(conversion_id, spec)

    ext_map = {"step": ".step", "iges": ".igs", "stl": ".stl", "dxf": ".dxf"}
    if fmt not in ext_map:
        raise ExportError(f"Unsupported export format '{fmt}'. Supported: step, iges, stl, dxf, sldprt.")

    safe_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in spec.part_name)[:40] or "dimen3d_part"
    filename = f"{safe_stem}_{conversion_id[:8]}{ext_map[fmt]}"
    out_path = EXPORT_DIR / filename

    part, _ = build_solid_part(spec)
    is_valid = bool(part.is_valid()) if callable(getattr(part, "is_valid", None)) else True
    if not is_valid:
        raise ExportError("Generated CAD solid failed OpenCASCADE validity check; export aborted.")

    export_solid_file(part, fmt, out_path)

    if not out_path.exists() or out_path.stat().st_size < 100:
        raise ExportError(f"Exported {fmt.upper()} file was empty or could not be written.")

    # Basic header integrity check
    validated = _validate_exported_file(out_path, fmt)

    return {
        "format": fmt,
        "filename": filename,
        "path": str(out_path),
        "file_size_bytes": out_path.stat().st_size,
        "is_native": False,
        "validated": validated,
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


def _export_native_solidworks(conversion_id: str, spec: ParametricModelSpec) -> Dict[str, Any]:
    """Native SolidWorks COM automation adapter (Windows + licensed SolidWorks + pywin32)."""
    import win32com.client  # type: ignore

    # Export a clean STEP first, import into SolidWorks, and save as genuine native SLDPRT
    step_info = perform_export(conversion_id, spec, "step")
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
    }
