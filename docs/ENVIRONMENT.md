# DIMEN3D Environment Report

Detected on initial inspection:

| Tool | Status | Notes |
|---|---|---|
| OS | Windows | Required for optional native SolidWorks COM API |
| Python | 3.12.10 | `C:\Users\Imad Ahmed\AppData\Local\Programs\Python\Python312\python.exe` |
| Node.js | v26.13.1 | `C:\Program Files\nodejs\node.exe` |
| npm | 11.20.0 | Frontend package manager |
| Git | 2.55.0 | Version control |
| SolidWorks | Not installed | Native `.SLDPRT` generation unavailable; use `.STEP` / `.IGES` export for SolidWorks import |
| FreeCAD | Not installed | Optional secondary CAD backend |
| Tesseract OCR | Not installed | Python OCR fallback supported; optional Tesseract improves raster text accuracy |
| ODA File Converter | Not installed | Required for native `.DWG` to `.DXF` conversion (proprietary freeware license from Open Design Alliance) |
| LibreCAD | Not installed | Optional alternative CAD viewer/converter |

## Python Dependencies

Core stack installed in `backend/.venv`:
- `fastapi`, `uvicorn[standard]`, `python-multipart`, `pydantic`, `pydantic-settings`, `sqlalchemy`
- `pillow`, `numpy`, `opencv-python-headless`, `pymupdf`, `ezdxf`, `svgpathtools`
- `cadquery` / `build123d` (OpenCASCADE `OCP` kernel)
- `pytesseract` (optional binding when Tesseract binary is present)
- `pytest`, `httpx`

## DWG Conversion Notes

DWG is a proprietary binary format owned by Autodesk. Reliable server-side conversion options:
1. **ODA File Converter** (recommended, freeware from Open Design Alliance, CLI batch conversion `DWG -> DXF`).
2. **LibreDWG** (GPLv3 open-source CLI `dwg2dxf`).
3. **Export as DXF/PDF from AutoCAD/SolidWorks/DraftSight**.

DIMEN3D checks for ODA File Converter and LibreDWG at runtime and reports the exact status and installation guidance instead of failing silently.

## Native SolidWorks (.SLDPRT) Notes

Native `.SLDPRT` creation requires:
- Windows OS
- A licensed local installation of SolidWorks
- `pywin32` (`win32com.client`)

When SolidWorks is unavailable, DIMEN3D clearly marks `.SLDPRT` as unavailable and provides validated ISO 10303 `.STEP` and `.IGES` files, which SolidWorks opens natively with full B-Rep solid geometry. **DIMEN3D never renames a STEP file to `.SLDPRT`.**
