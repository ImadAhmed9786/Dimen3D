"""DIMEN3D backend configuration and runtime environment detection."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Dict, Any

from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parent.parent  # d:\Models\Dimen3D\backend
WORKSPACE_DIR = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
PREVIEW_DIR = DATA_DIR / "previews"
EXPORT_DIR = DATA_DIR / "exports"
TEMP_DIR = DATA_DIR / "temp"
DB_PATH = DATA_DIR / "dimen3d.db"

for _d in (DATA_DIR, UPLOAD_DIR, PREVIEW_DIR, EXPORT_DIR, TEMP_DIR):
    _d.mkdir(parents=True, exist_ok=True)


ALLOWED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif",
    ".pdf", ".dxf", ".dwg", ".svg",
}

RASTER_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}
VECTOR_EXTENSIONS = {".dxf", ".svg"}


class Settings(BaseSettings):
    app_name: str = "DIMEN3D"
    app_version: str = "1.0.0"
    tagline: str = "From Dimensions to Dimensions in 3D."
    max_upload_bytes: int = 50 * 1024 * 1024  # 50 MB
    default_units: str = "mm"
    default_projection: str = "third_angle"  # first_angle | third_angle
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ]
    database_url: str = f"sqlite:///{DB_PATH.as_posix()}"
    jwt_secret: str | None = None
    jwt_expire_hours: int = 72
    free_signup_credits: int = 3

    class Config:
        env_prefix = "DIMEN3D_"


settings = Settings()


def _find_oda_converter() -> str | None:
    candidates = [
        shutil.which("ODAFileConverter"),
        shutil.which("ODAFileConverter.exe"),
    ]
    oda_root = Path(r"C:\Program Files\ODA")
    if oda_root.exists():
        for exe in oda_root.rglob("ODAFileConverter.exe"):
            candidates.append(str(exe))
    for c in candidates:
        if c and Path(c).exists():
            return c
    return None


def _find_libredwg() -> str | None:
    for name in ("dwg2dxf", "dwg2dxf.exe"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _find_tesseract() -> str | None:
    found = shutil.which("tesseract")
    if found:
        return found
    default_win = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if default_win.exists():
        return str(default_win)
    return None


def _check_solidworks() -> Dict[str, Any]:
    if sys.platform != "win32":
        return {
            "available": False,
            "reason": "Native SolidWorks COM API is only supported on Windows.",
            "path": None,
        }
    sw_dir = Path(r"C:\Program Files\SOLIDWORKS Corp")
    found_exe = None
    if sw_dir.exists():
        for exe in sw_dir.rglob("SLDWORKS.exe"):
            found_exe = str(exe)
            break
    if not found_exe:
        return {
            "available": False,
            "reason": "SolidWorks installation not detected in standard path. Use STEP (.step) or IGES (.igs) export for SolidWorks import.",
            "path": None,
        }
    try:
        import win32com.client  # noqa: F401
        return {
            "available": True,
            "reason": "SolidWorks installation and pywin32 COM bridge available.",
            "path": found_exe,
        }
    except ImportError:
        return {
            "available": False,
            "reason": f"SolidWorks found at {found_exe}, but pywin32 is not installed.",
            "path": found_exe,
        }


def _check_freecad() -> Dict[str, Any]:
    candidates = [Path(r"C:\Program Files")]
    for root in candidates:
        if root.exists():
            for d in root.glob("*FreeCAD*"):
                exe = d / "bin" / "freecadcmd.exe"
                if exe.exists():
                    return {"available": True, "path": str(exe)}
    return {"available": False, "path": None}


def detect_capabilities() -> Dict[str, Any]:
    """Inspect runtime dependencies and return honest capability statuses."""
    cad_kernel = {"available": False, "engine": None, "version": None}
    try:
        import build123d  # noqa: F401
        ver = getattr(build123d, "__version__", "installed")
        cad_kernel = {"available": True, "engine": "build123d / OpenCASCADE (OCP)", "version": str(ver)}
    except Exception as exc:
        cad_kernel = {"available": False, "engine": None, "error": str(exc)}

    cv_info = {"available": False, "version": None}
    try:
        import cv2
        cv_info = {"available": True, "version": cv2.__version__}
    except Exception as exc:
        cv_info = {"available": False, "error": str(exc)}

    pdf_info = {"available": False, "version": None}
    try:
        import fitz
        pdf_info = {"available": True, "version": fitz.__doc__.split()[1] if fitz.__doc__ else "installed"}
    except Exception:
        pass

    dxf_info = {"available": False, "version": None}
    try:
        import ezdxf
        dxf_info = {"available": True, "version": ezdxf.__version__}
    except Exception:
        pass

    tesseract_path = _find_tesseract()
    rapidocr_available = False
    try:
        import rapidocr_onnxruntime  # noqa: F401
        rapidocr_available = True
    except Exception:
        pass
    oda_path = _find_oda_converter()
    libredwg_path = _find_libredwg()

    ocr_note = (
        "Tesseract OCR detected for raster drawings."
        if tesseract_path
        else "RapidOCR offline neural engine active for raster dimension extraction (horizontal & 90° vertical text)."
        if rapidocr_available
        else "No raster OCR engine installed; vector PDF/DXF/SVG text extraction remains active."
    )

    return {
        "os": sys.platform,
        "python_version": sys.version.split()[0],
        "cad_kernel": cad_kernel,
        "opencv": cv_info,
        "pymupdf": pdf_info,
        "ezdxf": dxf_info,
        "ocr": {
            "tesseract_available": bool(tesseract_path or rapidocr_available),
            "tesseract_path": tesseract_path or ("rapidocr-onnxruntime (embedded)" if rapidocr_available else None),
            "vector_text_extraction": dxf_info["available"] or pdf_info["available"],
            "note": ocr_note,
        },
        "dwg_converter": {
            "available": bool(oda_path or libredwg_path),
            "oda_path": oda_path,
            "libredwg_path": libredwg_path,
            "note": (
                f"DWG conversion enabled via {oda_path or libredwg_path}."
                if (oda_path or libredwg_path)
                else "No DWG converter installed (ODA File Converter or LibreDWG required for proprietary .dwg files). Export drawings to .DXF or .PDF as an alternative."
            ),
        },
        "solidworks": _check_solidworks(),
        "freecad": _check_freecad(),
        "export_formats": {
            "step": cad_kernel["available"],
            "iges": cad_kernel["available"],
            "stl": cad_kernel["available"],
            "sldprt": _check_solidworks()["available"],
        },
    }
