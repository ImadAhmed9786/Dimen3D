# DIMEN3D — 2D Engineering Drawing → 3D CAD

**AI-powered conversion of 2D engineering drawings into genuine, editable, validated B-Rep 3D CAD solids.**

*"From Dimensions to Dimensions in 3D."*

DIMEN3D takes engineering drawings (`DXF`, `SVG`, vector/scanned `PDF`, `PNG`, `JPG`, `TIFF`, `BMP`, `DWG*`), extracts their geometry and dimension annotations, reconstructs the part across orthographic views, and builds a real parametric solid with **build123d / OpenCASCADE (OCP)** — never a polygon-mesh substitute. Results open in an interactive **Three.js / React Three Fiber** workspace and export to SolidWorks-compatible `.STEP`, `.IGES`, and `.STL`.

## Why

Most 2D→3D tools either fake it with meshes or demand a fully constrained sketch. DIMEN3D works from the drawing you already have: explicit dimensions are extracted and prioritized, missing or ambiguous values are flagged instead of guessed silently, and an engineer verifies dimensions before the solid is built. A conversion is only reported as successful after OpenCASCADE validates the resulting solid.

## How it works

```
2D Drawing (DXF / SVG / PDF / PNG / JPG / TIFF / BMP / DWG*)
   │
   ├─ Vector path  → exact geometric entities + text annotations (ezdxf, svgpathtools, PyMuPDF)
   └─ Raster path  → OpenCV preprocessing, Hough/contour recognition, OCR (RapidOCR / Tesseract)
   │
Dimension extraction (mm/in, Ø, R, ×, °, chamfers, fillets, tolerances, depth)
   │
Multi-view reconstruction (front / top / side / isometric / section, 1st- & 3rd-angle)
   │   └─ inconsistency detection + missing-view uncertainty reporting
   │
Engineer verification gate (review / confirm / correct extracted dimensions)
   │
CAD kernel — build123d / OpenCASCADE B-Rep
   │   extrude · revolve · loft · sweep · holes · slots · fillets · chamfers · shells · patterns · booleans
   │
Validation (is-valid-solid, bounding box vs. explicit dimensions, volume, surface area, confidence)
   │
Interactive 3D workspace + export (STEP · IGES · STL · native SLDPRT when SolidWorks is present)
```

Full details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)

## Features

- **Blind reconstruction** from both DXF/vector and raster drawings, with feature–dimension association
- **Parametric editing** in a SolidWorks-style workspace: sketcher, topology picking, undo/redo, DXF export
- **Mandatory CAD verification** (checks A–F): true orthographic projections, OpenCASCADE section cuts, `BRepCheck`, cylinder-diameter checks, with an honest VERIFIED / NEEDS-REVIEW verdict
- **27-part benchmark** comparing reconstructions against reference parts
- **Fast PDF pipeline**: ~22× faster OpenCV sheet analysis (59.6 s → 2.7 s), parallel sheet processing, SQLite WAL
- **Honest exports**: native `.SLDPRT` only via a real SolidWorks installation — a STEP file is never renamed to `.SLDPRT`

## Tech stack

| Layer | Tools |
|---|---|
| Backend | FastAPI, SQLAlchemy (SQLite), Pydantic |
| Vision / parsing | OpenCV, PyMuPDF, ezdxf, svgpathtools, RapidOCR, pytesseract |
| CAD kernel | build123d / OpenCASCADE (OCP) |
| Frontend | React, TypeScript, Tailwind CSS, Three.js, React Three Fiber, Drei |

## Quick start

### Backend

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8001
```

API docs: `http://127.0.0.1:8001/docs`

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. On Windows, `.\start.ps1` from the repo root launches both.

### Tests

```bash
cd backend
python -m pytest -v
```

## Optional dependencies

- **DWG input** — [ODA File Converter](https://www.opendesign.com/guestfiles/oda_file_converter) (freeware) or LibreDWG (`dwg2dxf`)
- **Raster OCR** — [Tesseract-OCR](https://github.com/UB-Mannheim/tesseract/wiki) for scanned drawings
- **Native `.SLDPRT` export** — Windows + licensed SolidWorks + `pywin32`. Without it, DIMEN3D exports validated ISO 10303 `.STEP` / `.IGES` for native SolidWorks import.

## Limitations

- Reconstruction quality depends on drawing clarity; ambiguous or missing dimensions are flagged for engineer review rather than invented.
- Complex freeform surfaces are out of scope — DIMEN3D targets prismatic/revolved mechanical parts.

## Author

**Imad Ahmed** — CSE (AI & ML), IIIT Nagpur · [GitHub](https://github.com/ImadAhmed9786)
