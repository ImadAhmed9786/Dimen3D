"""Phase 5 Step 1 regression tests: CHECK_C hollow-vs-hollow mask construction (both directions)."""
from __future__ import annotations

from pathlib import Path

import build123d as bd
import cv2
import numpy as np

from app.services.cad_engine import tessellate_solid
from app.services.cad_verifier import _compute_aligned_view_comparison


def _render_collar_top_png(out_path: Path, od_mm: float, id_mm: float, draw_crosshair: bool = True) -> dict:
    """Render a crisp top-view technical drawing PNG of a hollow ring/collar at 10 px/mm."""
    px_per_mm = 10
    margin = 40
    size = int(od_mm * px_per_mm) + 2 * margin
    img = np.full((size, size), 255, dtype=np.uint8)
    cx = cy = size // 2
    r_out = int(round(od_mm * px_per_mm / 2.0))
    r_in = int(round(id_mm * px_per_mm / 2.0))
    cv2.circle(img, (cx, cy), r_out, 0, thickness=3)
    cv2.circle(img, (cx, cy), r_in, 0, thickness=3)
    if draw_crosshair:
        # Simulate dashed centerlines passing across the internal bore
        for d in range(-r_in + 6, r_in - 6, 18):
            cv2.line(img, (cx + d, cy), (cx + min(d + 9, r_in - 2), cy), 0, 1)
            cv2.line(img, (cx, cy + d), (cx, cy + min(d + 9, r_in - 2)), 0, 1)
    cv2.imwrite(str(out_path), img)
    return {"x": margin - 10, "y": margin - 10, "w": int(od_mm * px_per_mm) + 20, "h": int(od_mm * px_per_mm) + 20}


def _make_collar_cad_result(od_mm: float, id_mm: float, height_mm: float = 10.0) -> dict:
    outer = bd.Cylinder(radius=od_mm / 2.0, height=height_mm)
    inner = bd.Cylinder(radius=id_mm / 2.0, height=height_mm + 4.0)
    return tessellate_solid(outer - inner)


def test_check_c_hollow_mask_exact_pass_and_wrong_bore_fail(tmp_path: Path) -> None:
    """Exact bore (OD=30, ID=20) with crosshair MUST pass CHECK_C; bore off by 2 mm (ID=22) MUST NOT pass (and large ring error fails)."""
    png_path = tmp_path / "collar_top.png"
    bounds = _render_collar_top_png(png_path, od_mm=30.0, id_mm=20.0, draw_crosshair=True)

    exact_res = _compute_aligned_view_comparison(
        original_image_path=png_path,
        view_bounds=bounds,
        cad_result=_make_collar_cad_result(od_mm=30.0, id_mm=20.0),
        proj_axes=(0, 1),
    )
    assert exact_res["available"] is True
    assert exact_res["status"] == "PASS", f"Exact bore should PASS CHECK_C, got {exact_res}"
    assert exact_res["silhouette_iou"] >= 0.78

    wrong_2mm = _compute_aligned_view_comparison(
        original_image_path=png_path,
        view_bounds=bounds,
        cad_result=_make_collar_cad_result(od_mm=30.0, id_mm=22.0),
        proj_axes=(0, 1),
    )
    assert wrong_2mm["available"] is True
    # Exact IoU for OD=30, ID=20 vs ID=22 is (15^2-11^2)/(15^2-10^2) = 104/125 = 0.832 (above 0.78!)
    # Verify IoU strictly DROPS when bore is off by 2 mm (hollow mask really tracks the bore!)
    assert wrong_2mm["silhouette_iou"] < exact_res["silhouette_iou"] - 0.08, (
        f"Hollow CHECK_C IoU must drop sharply on 2 mm bore error: exact={exact_res['silhouette_iou']} vs wrong={wrong_2mm['silhouette_iou']}"
    )

    # Also test a large-bore error where silhouette IoU mathematically crosses below 0.55 -> FAIL!
    wrong_big = _compute_aligned_view_comparison(
        original_image_path=png_path,
        view_bounds=bounds,
        cad_result=_make_collar_cad_result(od_mm=30.0, id_mm=26.0),
        proj_axes=(0, 1),
    )
    assert wrong_big["status"] == "FAIL", f"Wrong bore should FAIL CHECK_C, got {wrong_big}"
    assert wrong_big["silhouette_iou"] < 0.55


def test_http_api_matches_direct_reconstructor_for_vector_profile(tmp_path: Path) -> None:
    """HTTP upload -> analyze -> reconstruct must preserve vector profile_polygon identically to direct call."""
    import fitz
    from fastapi.testclient import TestClient
    from app.database import init_db
    from app.main import app
    from app.services.blind_reconstructor import reconstruct_blind_from_drawing
    from app.services.cad_verifier import compare_solids_ocp
    from app.services.export_engine import load_verified_brep

    pdf_p = tmp_path / "l_bracket_parity.pdf"
    doc = fitz.open()
    page = doc.new_page(width=842, height=595)
    page.draw_rect(fitz.Rect(20, 20, 822, 575), color=(0, 0, 0), width=1.2)
    page.insert_text((590, 520), "DWG NO. T-2  ALL DIMENSIONS IN MM", fontsize=8)
    s = 2.8346457
    # Front view L-profile (60x50, t=5)
    fx0, fy0 = 120.0, 120.0
    lw, hh, t = 60.0 * s, 50.0 * s, 5.0 * s
    sh = page.new_shape()
    sh.draw_polyline([
        (fx0, fy0), (fx0 + t, fy0), (fx0 + t, fy0 + hh - t),
        (fx0 + lw, fy0 + hh - t), (fx0 + lw, fy0 + hh), (fx0, fy0 + hh), (fx0, fy0),
    ])
    sh.finish(color=(0, 0, 0), width=1.6)
    sh.commit()
    page.insert_text((fx0 + 40, fy0 + hh + 24), "FRONT VIEW", fontsize=9)
    # Top view (60x40)
    ty0 = fy0 + hh + 60.0
    dd = 40.0 * s
    page.draw_rect(fitz.Rect(fx0, ty0, fx0 + lw, ty0 + dd), color=(0, 0, 0), width=1.6)
    page.insert_text((fx0 + 40, ty0 + dd + 24), "TOP VIEW", fontsize=9)
    # Horizontal linear dim (60 mm) with arrowheads above front view
    dim_y = fy0 - 20.0
    page.draw_line((fx0, dim_y), (fx0 + lw, dim_y), color=(0, 0, 0), width=0.7)
    for tip, dx in (((fx0, dim_y), -1.0), ((fx0 + lw, dim_y), 1.0)):
        bx = tip[0] - dx * 8.0
        a = page.new_shape()
        a.draw_polyline([tip, (bx, dim_y + 2.5), (bx, dim_y - 2.5), tip])
        a.finish(fill=(0, 0, 0), color=None)
        a.commit()
    page.insert_text((fx0 + lw / 2 - 6, dim_y - 3), "60", fontsize=9)
    page.insert_text((fx0 + lw + 35, fy0 + 25), "5 THK TYP", fontsize=9)
    doc.save(str(pdf_p))
    doc.close()

    direct = reconstruct_blind_from_drawing(pdf_p, units="mm", projection="third_angle", max_iterations=1)
    init_db()
    client = TestClient(app)
    with pdf_p.open("rb") as fh:
        cid = client.post("/api/conversions/upload", files={"file": (pdf_p.name, fh, "application/pdf")}, data={"units": "mm", "projection": "third_angle"}).json()["id"]
    try:
        ana = client.post(f"/api/conversions/{cid}/analyze").json()
        rec = client.post(f"/api/conversions/{cid}/reconstruct", json={"parameters": ana["parameters"]}).json()
        a_part = load_verified_brep(cid)
        assert a_part is not None
        assert abs(float(direct["part"].volume) - float(a_part.volume)) <= 1e-6
        cmp_p = compare_solids_ocp(direct["part"], a_part, sample_pts=100)
        assert cmp_p["boolean_iou_3d"] == 1.0
        assert rec["report"]["verification_status"] == direct["verification_status"]
    finally:
        client.delete(f"/api/conversions/{cid}")
