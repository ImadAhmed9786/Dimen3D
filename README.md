# DIMEN3D

**AI-Powered 2D Drawing to 3D CAD Conversion Platform**  
*"From Dimensions to Dimensions in 3D."*

DIMEN3D transforms 2D engineering drawings (`PNG`, `JPG`, `JPEG`, `PDF`, `DXF`, `DWG*`, `SVG`, `TIFF`, `BMP`) into genuine, editable, validated B-Rep 3D CAD solids using **build123d / OpenCASCADE (OCP)**, with an interactive **Three.js / React Three Fiber** CAD workspace and **SolidWorks-compatible** `.STEP`, `.IGES`, and `.STL` exports.

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).

- **Backend**: FastAPI, SQLAlchemy (SQLite), Pydantic, OpenCV, PyMuPDF, ezdxf, svgpathtools, build123d / OpenCASCADE (OCP)
- **Frontend**: React, TypeScript, Tailwind CSS, Three.js, React Three Fiber, Drei, Lucide Icons

## Quick Start

### 1. Start the Backend API

```powershell
cd d:\Models\Dimen3D\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8001
```

API Docs: `http://127.0.0.1:8001/docs`

### 2. Start the Frontend UI

Open a **second** PowerShell window:

```powershell
cd d:\Models\Dimen3D\frontend
npm run dev
```

Open: `http://localhost:5173`

Or launch both in separate windows automatically:

```powershell
cd d:\Models\Dimen3D
.\start.ps1
```

### 3. Run Automated Tests

```powershell
cd d:\Models\Dimen3D\backend
.\.venv\Scripts\pytest.exe -v
```

## Optional External Dependencies

- **DWG files**: Install [ODA File Converter](https://www.opendesign.com/guestfiles/oda_file_converter) (freeware) or LibreDWG (`dwg2dxf`).
- **Raster OCR**: Install [Tesseract-OCR](https://github.com/UB-Mannheim/tesseract/wiki) for text extraction from scanned PNG/JPG drawings.
- **Native `.SLDPRT` export**: Requires Windows, a licensed SolidWorks installation, and `pywin32`. When unavailable, DIMEN3D exports validated ISO 10303 `.STEP` and `.IGES` files for native SolidWorks import and **never** renames a STEP file to `.SLDPRT`.
