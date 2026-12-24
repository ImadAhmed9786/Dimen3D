# DIMEN3D Architecture

> "From Dimensions to Dimensions in 3D."

## High-Level Pipeline

```
2D Drawing (PNG/JPG/BMP/TIFF/PDF/DXF/DWG/SVG)
   │
   ▼
File Processor (PyMuPDF / ezdxf / Pillow / svgpathtools / ODA DWG check)
   │
   ├── Vector Path (DXF / SVG / Vector PDF) ──► Exact geometric entities + text annotations
   └── Raster Path (PNG / JPG / TIFF / BMP / Scanned PDF) ──► OpenCV preprocessing + Hough/Contour recognition + OCR
   │
   ▼
Dimension Extraction Engine (mm/in, Ø, R, ×, °, chamfer, fillet, tolerance, depth)
   │   (Prioritizes explicit dimensions; flags missing/ambiguous values)
   ▼
Multi-View Reconstruction Engine
   │   (Front / Top / Side / Isometric / Section views; 1st-angle & 3rd-angle projection)
   │   (Inconsistency detection & missing-view uncertainty reporting)
   ▼
User Dimension Verification Gate
   │   (Engineers review, confirm, or correct extracted dimensions & parameters)
   ▼
Genuine CAD Geometry Kernel (build123d / OpenCASCADE OCP)
   │   (Solid extrusion, revolution, loft, sweep, holes, slots, fillets, chamfers, shells, patterns, mirrors, booleans)
   │   (Never substitutes polygon meshes for parametric CAD solids)
   ▼
Validation & Comparison Engine
   │   (Is-valid-solid check, bounding box vs explicit dimensions, volume, surface area, confidence score)
   ▼
Interactive 3D Workspace (Three.js / React Three Fiber) + Export Engine
       ├── STEP (.step / .stp) — ISO 10303 B-Rep solid
       ├── IGES (.igs / .iges) — NURBS/B-Rep exchange
       ├── STL  (.stl)         — Tessellated mesh for printing/inspection
       └── SLDPRT              — Native SolidWorks COM API only when SolidWorks is installed on Windows
```

## Module Separation

| Layer | Directory | Responsibility |
|---|---|---|
| API | `backend/app/routers/` | FastAPI HTTP endpoints, validation, error handling |
| Persistence | `backend/app/database.py`, `models.py` | SQLite metadata, projects, conversions, exports |
| File Processing | `backend/app/services/file_processor.py` | Format validation, rendering previews, vector parsing |
| Computer Vision | `backend/app/services/vision_engine.py` | OpenCV edge/line/circle/arc/contour & line-type detection |
| OCR & Parsing | `backend/app/services/ocr_engine.py` | Text extraction & engineering dimension regex/unit parser |
| Multi-View | `backend/app/services/multiview_engine.py` | Orthographic view segmentation & 1st/3rd-angle correlation |
| CAD Kernel | `backend/app/services/cad_engine.py` | Genuine OpenCASCADE B-Rep solid modeling & tessellation |
| Export | `backend/app/services/export_engine.py` | STEP, IGES, STL export & SolidWorks COM detection |
| Validation | `backend/app/services/validation_engine.py` | Solid integrity & dimensional accuracy report |
| Frontend | `frontend/src/` | React + TypeScript + Tailwind + React Three Fiber UI |

## Security & Reliability

- Strict file extension whitelist and configurable max upload size (default 50 MB).
- UUID-based server storage filenames to prevent path traversal.
- Explicit validation errors when optional external tools (ODA File Converter, SolidWorks, Tesseract) are missing.
- Never renames STEP to SLDPRT; clearly differentiates exchange formats from native SolidWorks parts.
- Never reports a conversion as succeeded unless the CAD solid was built and validated by OpenCASCADE.
