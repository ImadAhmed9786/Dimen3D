"""File processing service for PNG/JPG/BMP/TIFF, PDF, DXF, SVG, and DWG drawings."""
from __future__ import annotations

import logging
import math
import subprocess
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from app.config import (
    ALLOWED_EXTENSIONS,
    PREVIEW_DIR,
    RASTER_EXTENSIONS,
    TEMP_DIR,
    _find_libredwg,
    _find_oda_converter,
)

logger = logging.getLogger(__name__)


class FileProcessingError(Exception):
    """Raised when an uploaded engineering drawing cannot be parsed."""


def validate_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise FileProcessingError(
            f"Unsupported file format '{ext}'. Supported formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
    return ext


def _convert_dwg_to_dxf(dwg_path: Path) -> Path:
    """Convert proprietary DWG to DXF using ODA File Converter or LibreDWG if installed."""
    oda = _find_oda_converter()
    out_dir = TEMP_DIR / f"dwg_{uuid.uuid4().hex[:8]}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if oda:
        in_dir = out_dir / "in"
        res_dir = out_dir / "out"
        in_dir.mkdir(exist_ok=True)
        res_dir.mkdir(exist_ok=True)
        temp_dwg = in_dir / dwg_path.name
        temp_dwg.write_bytes(dwg_path.read_bytes())
        cmd = [oda, str(in_dir), str(res_dir), "ACAD2018", "DXF", "0", "1", dwg_path.name]
        try:
            subprocess.run(cmd, check=True, timeout=60, capture_output=True, text=True)
            dxf_files = list(res_dir.glob("*.dxf"))
            if dxf_files:
                return dxf_files[0]
        except Exception as exc:
            raise FileProcessingError(f"ODA File Converter failed: {exc}") from exc

    libredwg = _find_libredwg()
    if libredwg:
        out_dxf = out_dir / f"{dwg_path.stem}.dxf"
        try:
            subprocess.run(
                [libredwg, str(dwg_path), "-o", str(out_dxf)],
                check=True,
                timeout=60,
                capture_output=True,
                text=True,
            )
            if out_dxf.exists():
                return out_dxf
        except Exception as exc:
            raise FileProcessingError(f"LibreDWG dwg2dxf conversion failed: {exc}") from exc

    raise FileProcessingError(
        "DWG conversion requires an external converter (ODA File Converter or LibreDWG dwg2dxf). "
        "Neither is installed on this machine. Please install ODA File Converter (freeware from Open Design Alliance) "
        "or export the drawing as .DXF or .PDF."
    )


def _render_dxf_preview(
    doc: Any,
    out_path: Path,
    width: int = 1400,
    height: int = 980,
    out_transform: Optional[Dict[str, float]] = None,
) -> Tuple[int, int]:
    """Render a clean dark-blueprint style preview PNG from an ezdxf document."""
    msp = doc.modelspace()
    pts: List[Tuple[float, float]] = []

    def add_pt(x: float, y: float) -> None:
        if np.isfinite(x) and np.isfinite(y):
            pts.append((float(x), float(y)))

    for e in msp:
        t = e.dxftype()
        try:
            if t == "LINE":
                add_pt(e.dxf.start.x, e.dxf.start.y)
                add_pt(e.dxf.end.x, e.dxf.end.y)
            elif t == "CIRCLE":
                cx, cy, r = e.dxf.center.x, e.dxf.center.y, e.dxf.radius
                add_pt(cx - r, cy - r)
                add_pt(cx + r, cy + r)
            elif t == "ARC":
                cx, cy, r = e.dxf.center.x, e.dxf.center.y, e.dxf.radius
                add_pt(cx - r, cy - r)
                add_pt(cx + r, cy + r)
            elif t in ("LWPOLYLINE", "POLYLINE"):
                for p in e.get_points("xy") if t == "LWPOLYLINE" else [(v.dxf.location.x, v.dxf.location.y) for v in e.vertices]:
                    add_pt(p[0], p[1])
            elif t in ("TEXT", "MTEXT"):
                ins = e.dxf.insert
                add_pt(ins.x, ins.y)
        except Exception:
            continue

    img = Image.new("RGB", (width, height), (14, 19, 28))
    draw = ImageDraw.Draw(img)

    # Subtle engineering grid
    for x in range(0, width, 40):
        draw.line([(x, 0), (x, height)], fill=(23, 31, 44), width=1)
    for y in range(0, height, 40):
        draw.line([(0, y), (width, y)], fill=(23, 31, 44), width=1)

    if not pts:
        draw.text((40, 40), "Empty DXF drawing", fill=(180, 195, 215))
        img.save(out_path)
        return width, height

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1e-3)
    span_y = max(max_y - min_y, 1e-3)
    pad = 70
    scale = min((width - 2 * pad) / span_x, (height - 2 * pad) / span_y)
    ox = (width - span_x * scale) / 2.0
    oy = (height - span_y * scale) / 2.0
    if out_transform is not None:
        out_transform.update({
            "min_x": float(min_x),
            "min_y": float(min_y),
            "scale": float(scale),
            "ox": float(ox),
            "oy": float(oy),
            "width": float(width),
            "height": float(height),
        })

    def tx(x: float, y: float) -> Tuple[float, float]:
        return (ox + (x - min_x) * scale, height - (oy + (y - min_y) * scale))

    for e in msp:
        t = e.dxftype()
        layer = (e.dxf.layer or "").lower()
        color = (226, 234, 245)
        if "dim" in layer or "anno" in layer or "text" in layer:
            color = (76, 158, 255)
        elif "center" in layer or "centre" in layer:
            color = (245, 158, 11)
        elif "hid" in layer or "dash" in layer:
            color = (130, 148, 175)
        elif "sec" in layer or "hatch" in layer:
            color = (56, 189, 248)

        try:
            if t == "LINE":
                p1 = tx(e.dxf.start.x, e.dxf.start.y)
                p2 = tx(e.dxf.end.x, e.dxf.end.y)
                draw.line([p1, p2], fill=color, width=2)
            elif t == "CIRCLE":
                cx, cy, r = e.dxf.center.x, e.dxf.center.y, e.dxf.radius
                p1 = tx(cx - r, cy + r)
                p2 = tx(cx + r, cy - r)
                draw.ellipse([p1, p2], outline=color, width=2)
            elif t == "ARC":
                cx, cy, r = e.dxf.center.x, e.dxf.center.y, e.dxf.radius
                p1 = tx(cx - r, cy + r)
                p2 = tx(cx + r, cy - r)
                # PIL uses clockwise degrees from 3 o'clock with y-down
                start = -e.dxf.end_angle
                end = -e.dxf.start_angle
                draw.arc([p1, p2], start=start, end=end, fill=color, width=2)
            elif t == "LWPOLYLINE":
                poly = [tx(p[0], p[1]) for p in e.get_points("xy")]
                if len(poly) >= 2:
                    if e.closed:
                        poly.append(poly[0])
                    draw.line(poly, fill=color, width=2)
            elif t == "DIMENSION":
                pass
            elif t in ("TEXT", "MTEXT"):
                raw = e.dxf.text if t == "TEXT" else e.text
                pos = tx(e.dxf.insert.x, e.dxf.insert.y)
                draw.text(pos, str(raw).replace("\\P", " ")[:40], fill=(96, 175, 255))
        except Exception:
            continue

    img.save(out_path)
    return width, height


def parse_dxf_entities(dxf_path: Path, preview_filename: str) -> Dict[str, Any]:
    """Extract exact vector geometry and text annotations from a DXF file."""
    import ezdxf

    doc = ezdxf.readfile(str(dxf_path))
    msp = doc.modelspace()

    lines: List[Dict[str, Any]] = []
    circles: List[Dict[str, Any]] = []
    arcs: List[Dict[str, Any]] = []
    polylines: List[Dict[str, Any]] = []
    texts: List[Dict[str, Any]] = []
    dimensions: List[Dict[str, Any]] = []
    layers: set[str] = set()

    for e in msp:
        t = e.dxftype()
        layer = getattr(e.dxf, "layer", "0") or "0"
        layers.add(layer)
        ltype = (getattr(e.dxf, "linetype", "") or "").lower()
        layer_l = layer.lower()

        if "hid" in layer_l or "hid" in ltype or "dash" in ltype:
            semantic = "hidden"
        elif "center" in layer_l or "centre" in layer_l or "center" in ltype:
            semantic = "center"
        elif "dim" in layer_l or "anno" in layer_l:
            semantic = "dimension"
        elif "sec" in layer_l or "hatch" in layer_l:
            semantic = "section"
        else:
            semantic = "visible"

        try:
            if t == "LINE":
                s, en = e.dxf.start, e.dxf.end
                lines.append({
                    "x1": round(float(s.x), 4),
                    "y1": round(float(s.y), 4),
                    "x2": round(float(en.x), 4),
                    "y2": round(float(en.y), 4),
                    "length": round(float(((en.x - s.x) ** 2 + (en.y - s.y) ** 2) ** 0.5), 4),
                    "layer": layer,
                    "line_type": semantic,
                })
            elif t == "CIRCLE":
                circles.append({
                    "cx": round(float(e.dxf.center.x), 4),
                    "cy": round(float(e.dxf.center.y), 4),
                    "radius": round(float(e.dxf.radius), 4),
                    "diameter": round(float(e.dxf.radius * 2.0), 4),
                    "layer": layer,
                    "line_type": semantic,
                })
            elif t == "ARC":
                arcs.append({
                    "cx": round(float(e.dxf.center.x), 4),
                    "cy": round(float(e.dxf.center.y), 4),
                    "radius": round(float(e.dxf.radius), 4),
                    "start_angle": round(float(e.dxf.start_angle), 2),
                    "end_angle": round(float(e.dxf.end_angle), 2),
                    "layer": layer,
                    "line_type": semantic,
                })
            elif t == "LWPOLYLINE":
                pts = [(round(float(p[0]), 4), round(float(p[1]), 4)) for p in e.get_points("xy")]
                polylines.append({
                    "points": pts,
                    "closed": bool(e.closed),
                    "layer": layer,
                    "line_type": semantic,
                })
            elif t == "TEXT":
                txt = str(e.dxf.text).strip()
                if txt:
                    texts.append({
                        "text": txt,
                        "x": round(float(e.dxf.insert.x), 4),
                        "y": round(float(e.dxf.insert.y), 4),
                        "layer": layer,
                    })
            elif t == "MTEXT":
                txt = str(e.text).replace("\\P", " ").strip()
                if txt:
                    texts.append({
                        "text": txt,
                        "x": round(float(e.dxf.insert.x), 4),
                        "y": round(float(e.dxf.insert.y), 4),
                        "layer": layer,
                    })
            elif t == "DIMENSION":
                val = None
                try:
                    val = float(e.dxf.actual_measurement)
                except Exception:
                    pass
                txt = str(getattr(e.dxf, "text", "") or "").strip()
                dimensions.append({
                    "text": txt,
                    "measurement": round(val, 4) if val is not None else None,
                    "layer": layer,
                })
        except Exception:
            continue

    preview_path = PREVIEW_DIR / preview_filename
    render_tx: Dict[str, float] = {}
    pw, ph = _render_dxf_preview(doc, preview_path, out_transform=render_tx)

    # Calculate bounding box of visible geometry
    xs, ys = [], []
    for ln in lines:
        if ln["line_type"] == "visible":
            xs.extend([ln["x1"], ln["x2"]])
            ys.extend([ln["y1"], ln["y2"]])
    for c in circles:
        if c["line_type"] == "visible":
            xs.extend([c["cx"] - c["radius"], c["cx"] + c["radius"]])
            ys.extend([c["cy"] - c["radius"], c["cy"] + c["radius"]])
    for pl in polylines:
        if pl["line_type"] == "visible":
            for px, py in pl["points"]:
                xs.append(px)
                ys.append(py)

    bbox = None
    if xs and ys:
        bbox = {
            "min_x": round(min(xs), 3),
            "min_y": round(min(ys), 3),
            "max_x": round(max(xs), 3),
            "max_y": round(max(ys), 3),
            "width": round(max(xs) - min(xs), 3),
            "height": round(max(ys) - min(ys), 3),
        }

    insunits_map = {1: "in", 4: "mm", 5: "mm", 6: "mm"}
    insunits = doc.header.get("$INSUNITS", 4)
    detected_unit = insunits_map.get(insunits, "mm")

    return {
        "source_type": "vector_dxf",
        "detected_unit": detected_unit,
        "preview_width_px": pw,
        "preview_height_px": ph,
        "dxf_render_transform": render_tx if render_tx else None,
        "layers": sorted(layers),
        "lines": lines,
        "circles": circles,
        "arcs": arcs,
        "polylines": polylines,
        "texts": texts,
        "dxf_dimensions": dimensions,
        "bbox": bbox,
        "counts": {
            "lines": len(lines),
            "circles": len(circles),
            "arcs": len(arcs),
            "polylines": len(polylines),
            "texts": len(texts),
            "dimensions": len(dimensions),
        },
    }


def parse_svg_entities(svg_path: Path, preview_filename: str) -> Dict[str, Any]:
    """Extract paths, basic shapes, and text annotations from an SVG file."""
    tree = ET.parse(str(svg_path))
    root = tree.getroot()
    ns = {"svg": "http://www.w3.org/2000/svg"}

    lines: List[Dict[str, Any]] = []
    circles: List[Dict[str, Any]] = []
    texts: List[Dict[str, Any]] = []
    polylines: List[Dict[str, Any]] = []

    def strip_ns(tag: str) -> str:
        return tag.split("}")[-1]

    for elem in root.iter():
        tag = strip_ns(elem.tag)
        try:
            if tag == "line":
                x1, y1 = float(elem.attrib.get("x1", 0)), float(elem.attrib.get("y1", 0))
                x2, y2 = float(elem.attrib.get("x2", 0)), float(elem.attrib.get("y2", 0))
                lines.append({
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "length": round(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5, 4),
                    "layer": "svg", "line_type": "visible",
                })
            elif tag == "circle":
                cx, cy = float(elem.attrib.get("cx", 0)), float(elem.attrib.get("cy", 0))
                r = float(elem.attrib.get("r", 0))
                circles.append({
                    "cx": cx, "cy": cy, "radius": r, "diameter": r * 2.0,
                    "layer": "svg", "line_type": "visible",
                })
            elif tag == "rect":
                x = float(elem.attrib.get("x", 0))
                y = float(elem.attrib.get("y", 0))
                w = float(elem.attrib.get("width", 0))
                h = float(elem.attrib.get("height", 0))
                polylines.append({
                    "points": [(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
                    "closed": True, "layer": "svg", "line_type": "visible",
                })
            elif tag == "text":
                t = (elem.text or "").strip()
                if t:
                    texts.append({
                        "text": t,
                        "x": float(elem.attrib.get("x", 0)),
                        "y": float(elem.attrib.get("y", 0)),
                        "layer": "svg_text",
                    })
        except Exception:
            continue

    # Render preview PNG from extracted primitives
    width, height = 1400, 980
    img = Image.new("RGB", (width, height), (14, 19, 28))
    draw = ImageDraw.Draw(img)
    pts: List[Tuple[float, float]] = []
    for ln in lines:
        pts.extend([(ln["x1"], ln["y1"]), (ln["x2"], ln["y2"])])
    for c in circles:
        pts.extend([(c["cx"] - c["radius"], c["cy"] - c["radius"]), (c["cx"] + c["radius"], c["cy"] + c["radius"])])
    for pl in polylines:
        pts.extend(pl["points"])

    if pts:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        sx, sy = max(max_x - min_x, 1e-3), max(max_y - min_y, 1e-3)
        pad = 70
        scale = min((width - 2 * pad) / sx, (height - 2 * pad) / sy)
        ox = (width - sx * scale) / 2.0
        oy = (height - sy * scale) / 2.0
        tx = lambda x, y: (ox + (x - min_x) * scale, oy + (y - min_y) * scale)
        for ln in lines:
            draw.line([tx(ln["x1"], ln["y1"]), tx(ln["x2"], ln["y2"])], fill=(226, 234, 245), width=2)
        for c in circles:
            p1 = tx(c["cx"] - c["radius"], c["cy"] - c["radius"])
            p2 = tx(c["cx"] + c["radius"], c["cy"] + c["radius"])
            draw.ellipse([p1, p2], outline=(226, 234, 245), width=2)
        for pl in polylines:
            p = [tx(px, py) for px, py in pl["points"]]
            if pl["closed"] and p:
                p.append(p[0])
            if len(p) >= 2:
                draw.line(p, fill=(226, 234, 245), width=2)
        for t in texts:
            draw.text(tx(t["x"], t["y"]), t["text"], fill=(96, 175, 255))
    else:
        draw.text((40, 40), "SVG preview (no simple primitives detected)", fill=(180, 195, 215))

    img.save(PREVIEW_DIR / preview_filename)

    bbox = None
    if pts:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        bbox = {
            "min_x": round(min(xs), 3), "min_y": round(min(ys), 3),
            "max_x": round(max(xs), 3), "max_y": round(max(ys), 3),
            "width": round(max(xs) - min(xs), 3), "height": round(max(ys) - min(ys), 3),
        }

    return {
        "source_type": "vector_svg",
        "detected_unit": "mm",
        "preview_width_px": width,
        "preview_height_px": height,
        "layers": ["svg"],
        "lines": lines,
        "circles": circles,
        "arcs": [],
        "polylines": polylines,
        "texts": texts,
        "dxf_dimensions": [],
        "bbox": bbox,
        "counts": {
            "lines": len(lines),
            "circles": len(circles),
            "arcs": 0,
            "polylines": len(polylines),
            "texts": len(texts),
            "dimensions": 0,
        },
    }


def _extract_pdf_vector_primitives(page: Any, zoom: float = 2.0) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract exact vector lines, rectangles, and cubic-Bézier circles from PyMuPDF `get_drawings()`.

    All coordinates are converted to preview-PNG pixel space (`* zoom`).
    """
    lines: List[Dict[str, Any]] = []
    rects: List[Dict[str, Any]] = []
    circles: List[Dict[str, Any]] = []

    def _pt(p: Any) -> Tuple[float, float]:
        return (float(p.x) * zoom, float(p.y) * zoom)

    for dr in page.get_drawings() or []:
        items = dr.get("items") or []
        i = 0
        while i < len(items):
            it = items[i]
            kind = it[0]
            if kind == "re":
                r = it[1]
                x0, y0 = float(r.x0) * zoom, float(r.y0) * zoom
                x1, y1 = float(r.x1) * zoom, float(r.y1) * zoom
                if abs(x1 - x0) >= 2.0 and abs(y1 - y0) >= 2.0:
                    rects.append({
                        "x": min(x0, x1),
                        "y": min(y0, y1),
                        "w": abs(x1 - x0),
                        "h": abs(y1 - y0),
                        "cx": 0.5 * (x0 + x1),
                        "cy": 0.5 * (y0 + y1),
                    })
                i += 1
            elif kind == "l":
                p0 = _pt(it[1])
                p1 = _pt(it[2])
                lines.append({"x1": p0[0], "y1": p0[1], "x2": p1[0], "y2": p1[1], "line_type": "visible", "layer": "pdf_vector"})
                i += 1
            elif kind == "c":
                # Collect contiguous cubic Bézier chain and detect exact closed circles (typically 4 segments)
                chain_pts: List[Tuple[float, float]] = []
                start_pt = _pt(it[1])
                j = i
                closed = False
                while j < len(items) and items[j][0] == "c":
                    seg = items[j]
                    p1, p2, p3, p4 = _pt(seg[1]), _pt(seg[2]), _pt(seg[3]), _pt(seg[4])
                    chain_pts.extend([p1, p2, p3, p4])
                    j += 1
                    if math.hypot(p4[0] - start_pt[0], p4[1] - start_pt[1]) < 1.5 and (j - i) >= 2:
                        closed = True
                        break
                if closed and (j - i) >= 2:
                    # Exact circle center from curve endpoints/bbox (symmetric for 4-segment circle Béziers)
                    xs = [p[0] for p in chain_pts]
                    ys = [p[1] for p in chain_pts]
                    # Also collect true on-curve endpoints (every 4th pair start/end)
                    ep_pts = [_pt(items[k][1]) for k in range(i, j)]
                    ex = [p[0] for p in ep_pts]
                    ey = [p[1] for p in ep_pts]
                    bw = max(xs) - min(xs)
                    bh = max(ys) - min(ys)
                    cx = 0.5 * (min(ex) + max(ex)) if (j - i) == 4 else 0.5 * (min(xs) + max(xs))
                    cy = 0.5 * (min(ey) + max(ey)) if (j - i) == 4 else 0.5 * (min(ys) + max(ys))
                    radii = [math.hypot(p[0] - cx, p[1] - cy) for p in ep_pts]
                    r_mean = sum(radii) / max(len(radii), 1)
                    r_spread = max(radii) - min(radii) if radii else 999.0
                    # For 4-segment cubic circle, endpoints sit at ±r on cardinal/45° axes so spread ~ 0
                    if r_mean >= 1.5 and r_spread <= max(1.0, r_mean * 0.06) and abs(bw - bh) <= max(2.0, max(bw, bh) * 0.08):
                        circles.append({
                            "cx": round(cx, 4),
                            "cy": round(cy, 4),
                            "radius": round(r_mean, 4),
                            "diameter": round(r_mean * 2.0, 4),
                            "layer": "pdf_vector",
                            "line_type": "visible",
                            "source": "vector",
                        })
                i = j if j > i else i + 1
            else:
                i += 1
    return lines, rects, circles


def process_pdf(
    pdf_path: Path,
    preview_filename: str,
    page_index: int = 0,
    rotate_deg: int = 0,
) -> Dict[str, Any]:
    """Render selected page of PDF to PNG (auto-correcting sideways rotation if needed) and extract embedded text & vector geometry."""
    import fitz

    doc = fitz.open(str(pdf_path))
    if len(doc) == 0:
        raise FileProcessingError("PDF contains no pages.")
    page_count = len(doc)
    safe_idx = max(0, min(int(page_index), page_count - 1))
    page = doc[safe_idx]

    # Extract embedded text with coordinates
    texts: List[Dict[str, Any]] = []
    for block in page.get_text("words"):
        x0, y0, x1, y1, word = block[0], block[1], block[2], block[3], block[4]
        w_str = str(word).strip()
        if w_str:
            texts.append({"text": w_str, "x": round(float(x0), 2), "y": round(float(y0), 2), "layer": "pdf_text"})

    # Render high-res preview for OpenCV & OCR analysis
    zoom = 2.0
    vec_lines, vec_rects, vec_circles = _extract_pdf_vector_primitives(page, zoom=zoom)
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    preview_path = PREVIEW_DIR / preview_filename
    pix.save(str(preview_path))
    pw, ph = pix.width, pix.height
    doc.close()

    # Auto-rotate sideways portrait scans of landscape engineering sheets (common CAD PDF exports!)
    auto_rotated = False
    if rotate_deg % 360 == 0 and not texts and ph > pw * 1.15:
        try:
            with Image.open(preview_path) as im:
                rotated = im.rotate(90, expand=True)
                rotated.save(preview_path, format="PNG")
                pw, ph = rotated.size
                auto_rotated = True
        except Exception:
            pass
    elif rotate_deg % 360 != 0:
        try:
            with Image.open(preview_path) as im:
                rotated = im.rotate(-int(rotate_deg % 360), expand=True)
                rotated.save(preview_path, format="PNG")
                pw, ph = rotated.size
        except Exception:
            pass

    return {
        "source_type": "pdf",
        "page_count": page_count,
        "page_index": safe_idx,
        "auto_rotated": auto_rotated,
        "preview_path": str(preview_path),
        "preview_width_px": pw,
        "preview_height_px": ph,
        "texts": texts,
        "pdf_vector_lines": vec_lines if not auto_rotated and rotate_deg % 360 == 0 else [],
        "pdf_vector_rects": vec_rects if not auto_rotated and rotate_deg % 360 == 0 else [],
        "pdf_vector_circles": vec_circles if not auto_rotated and rotate_deg % 360 == 0 else [],
        "is_vector_pdf": bool(vec_rects or vec_circles or len(vec_lines) >= 4) and not auto_rotated and rotate_deg % 360 == 0,
    }


def _guess_page_label(text: str, page_number: int) -> Tuple[Optional[str], Optional[str]]:
    """Extract likely drawing number (e.g. 4339-1-15) and short part title from raw page text."""
    import re

    clean = re.sub(r"\s+", " ", text or "").strip()
    if not clean:
        return None, None
    dwg_match = re.search(r"\b(\d{3,6}-\d{1,3}(?:-\d{1,3})?)\b", clean)
    dwg_no = dwg_match.group(1) if dwg_match else None
    # Heuristic title keywords common on mechanical engineering drawings
    title_match = re.search(
        r"(rotate\s+drum|cover\s+lid|cover\s+collar|drum\s+sleeve|guide\s+shaft|"
        r"bearing\s+housing|brg\.?\s*housing|pillow\s+block|bottom\s+shaft|spacer|"
        r"sprocket|washer|roller|swing\s+frame|l[- ]?bracket|connecting\s+shaft|"
        r"crank\s+plate(?:[- ]?\d)?|main\s+frame|tube\s+frame|gearbox\s+plate|"
        r"general\s+assembly|mounting\s+plate|flange|housing|bracket|shaft|pulley|gear)",
        clean,
        re.IGNORECASE,
    )
    title = title_match.group(1).title() if title_match else None
    if not title:
        words = [w for w in clean.split(" ") if len(w) >= 3 and any(ch.isalpha() for ch in w)]
        title = " ".join(words[:5])[:48] if words else None
    return dwg_no, title


def inspect_pdf_pages(
    pdf_path: Path,
    conversion_id: str,
    max_pages: int = 60,
    scan_titles: bool = False,
) -> Dict[str, Any]:
    """Inspect all pages of a PDF, generate compact upright thumbnails, and detect part hints."""
    import fitz

    doc = fitz.open(str(pdf_path))
    total_pages = len(doc)
    limit = min(total_pages, max_pages)
    pages: List[Dict[str, Any]] = []

    for idx in range(limit):
        page = doc[idx]
        raw_text = (page.get_text("text") or "").strip()
        is_scanned = len(raw_text) < 20
        thumb_name = f"{conversion_id}_p{idx + 1}_thumb.png"
        thumb_path = PREVIEW_DIR / thumb_name

        if not thumb_path.exists():
            pix = page.get_pixmap(matrix=fitz.Matrix(0.45, 0.45), alpha=False)
            pix.save(str(thumb_path))
            if is_scanned and pix.height > pix.width * 1.15:
                try:
                    with Image.open(thumb_path) as im:
                        im.rotate(90, expand=True).save(thumb_path, format="PNG")
                except Exception:
                    pass

        dwg_no, title = _guess_page_label(raw_text, idx + 1)

        # Optional title-block OCR on scanned pages (renders bottom-right corner only for speed)
        if scan_titles and is_scanned:
            try:
                from app.services.ocr_engine import _get_rapid_ocr

                ocr = _get_rapid_ocr()
                if ocr is not None:
                    hi_path = PREVIEW_DIR / f"{conversion_id}_p{idx + 1}_title_tmp.png"
                    pix_hi = page.get_pixmap(matrix=fitz.Matrix(1.2, 1.2), alpha=False)
                    pix_hi.save(str(hi_path))
                    with Image.open(hi_path) as im:
                        if im.height > im.width * 1.15:
                            im = im.rotate(90, expand=True)
                        w, h = im.size
                        # Crop lower-right title block where drawing number & part name typically live
                        crop = im.crop((int(w * 0.48), int(h * 0.68), w, h))
                        arr = np.array(crop)
                    try:
                        hi_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                    res, _ = ocr(arr)
                    if res:
                        ocr_txt = " ".join(str(item[1]) for item in res if item and len(item) >= 2)
                        raw_text = ocr_txt[:240]
                        dwg_no, title = _guess_page_label(ocr_txt, idx + 1)
            except Exception as exc:
                logger.debug("Title OCR failed for PDF page %d: %s", idx + 1, exc)

        pages.append({
            "page_index": idx,
            "page_number": idx + 1,
            "is_scanned": is_scanned,
            "drawing_number": dwg_no,
            "title_hint": title or f"Sheet {idx + 1}",
            "text_snippet": raw_text[:180],
            "thumb_url": f"/api/conversions/{conversion_id}/pdf-pages/{idx}/thumb",
        })

    doc.close()
    return {
        "page_count": total_pages,
        "inspected_count": len(pages),
        "truncated": total_pages > limit,
        "pages": pages,
    }


def extract_pdf_page_to_file(pdf_path: Path, page_index: int, out_pdf_path: Path) -> None:
    """Extract a single page from a multi-page PDF into its own standalone PDF file."""
    import fitz

    src = fitz.open(str(pdf_path))
    if page_index < 0 or page_index >= len(src):
        src.close()
        raise FileProcessingError(f"Page index {page_index} out of range (PDF has {len(src)} pages).")
    dst = fitz.open()
    dst.insert_pdf(src, from_page=page_index, to_page=page_index)
    dst.save(str(out_pdf_path))
    dst.close()
    src.close()


def rotate_preview_image(preview_path: Path, degrees_cw: int = 90) -> Tuple[int, int]:
    """Rotate a saved PNG preview image clockwise in-place (90/180/270)."""
    deg = int(degrees_cw) % 360
    if deg == 0:
        with Image.open(preview_path) as im:
            return im.size
    with Image.open(preview_path) as im:
        rotated = im.rotate(-deg, expand=True)
        rotated.save(preview_path, format="PNG")
        return rotated.size


def process_raster(image_path: Path, preview_filename: str) -> Dict[str, Any]:
    """Load raster drawing (PNG/JPG/BMP/TIFF) and normalize preview PNG."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        # Limit excessively huge images for responsive analysis while preserving detail
        max_dim = 2200
        if max(rgb.width, rgb.height) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        preview_path = PREVIEW_DIR / preview_filename
        rgb.save(preview_path, format="PNG")
        return {
            "source_type": "raster",
            "preview_path": str(preview_path),
            "preview_width_px": rgb.width,
            "preview_height_px": rgb.height,
            "texts": [],
        }


def prepare_drawing(
    file_path: Path,
    ext: str,
    conversion_id: str,
    page_index: int = 0,
    rotate_deg: int = 0,
) -> Dict[str, Any]:
    """Unified entry point: validate, convert if needed, render preview, and extract raw data."""
    preview_filename = f"{conversion_id}_preview.png"
    ext = ext.lower()

    if ext == ".dwg":
        dxf_path = _convert_dwg_to_dxf(file_path)
        data = parse_dxf_entities(dxf_path, preview_filename)
        data["converted_from_dwg"] = True
        data["preview_filename"] = preview_filename
        return data

    if ext == ".dxf":
        data = parse_dxf_entities(file_path, preview_filename)
        data["preview_filename"] = preview_filename
        return data

    if ext == ".svg":
        data = parse_svg_entities(file_path, preview_filename)
        data["preview_filename"] = preview_filename
        return data

    if ext == ".pdf":
        data = process_pdf(file_path, preview_filename, page_index=page_index, rotate_deg=rotate_deg)
        data["preview_filename"] = preview_filename
        return data

    if ext in RASTER_EXTENSIONS:
        data = process_raster(file_path, preview_filename)
        if rotate_deg % 360 != 0:
            pw, ph = rotate_preview_image(PREVIEW_DIR / preview_filename, rotate_deg)
            data["preview_width_px"] = pw
            data["preview_height_px"] = ph
        data["preview_filename"] = preview_filename
        return data

    raise FileProcessingError(f"Unsupported extension: {ext}")
