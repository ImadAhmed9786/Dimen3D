"""Generate real sample engineering DXF drawings for testing and demonstrations."""
from __future__ import annotations

from pathlib import Path
import ezdxf


def create_mounting_plate_dxf(out_path: Path) -> Path:
    """Create a dimensioned 120×80×12 mm mounting plate DXF with 4× Ø10 corner holes."""
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 4  # mm
    msp = doc.modelspace()

    doc.layers.add("GEOMETRY", color=7)
    doc.layers.add("CENTER", color=2)
    doc.layers.add("DIMENSIONS", color=5)

    # Plate outline 120 x 80 centered at (0, 0)
    msp.add_lwpolyline(
        [(-60, -40), (60, -40), (60, 40), (-60, 40)],
        close=True,
        dxfattribs={"layer": "GEOMETRY"},
    )

    # 4 corner mounting holes Ø10 (r=5)
    for hx, hy in [(-46, -26), (46, -26), (46, 26), (-46, 26)]:
        msp.add_circle((hx, hy), radius=5.0, dxfattribs={"layer": "GEOMETRY"})
        msp.add_line((hx - 8, hy), (hx + 8, hy), dxfattribs={"layer": "CENTER"})
        msp.add_line((hx, hy - 8), (hx, hy + 8), dxfattribs={"layer": "CENTER"})

    # Center bore Ø24
    msp.add_circle((0, 0), radius=12.0, dxfattribs={"layer": "GEOMETRY"})

    # Explicit engineering annotations
    msp.add_text("120 mm LENGTH", height=4.5, dxfattribs={"layer": "DIMENSIONS", "insert": (-18, -50)})
    msp.add_text("80 mm WIDTH", height=4.5, dxfattribs={"layer": "DIMENSIONS", "insert": (65, 0)})
    msp.add_text("12 mm THICKNESS", height=4.5, dxfattribs={"layer": "DIMENSIONS", "insert": (-60, 47)})
    msp.add_text("4xØ10 THRU", height=4.0, dxfattribs={"layer": "DIMENSIONS", "insert": (28, 47)})
    msp.add_text("Ø24", height=4.0, dxfattribs={"layer": "DIMENSIONS", "insert": (14, 14)})
    msp.add_text("R4", height=4.0, dxfattribs={"layer": "DIMENSIONS", "insert": (-66, -42)})
    msp.add_text("TOP VIEW", height=4.0, dxfattribs={"layer": "DIMENSIONS", "insert": (-12, -59)})

    doc.saveas(str(out_path))
    return out_path
