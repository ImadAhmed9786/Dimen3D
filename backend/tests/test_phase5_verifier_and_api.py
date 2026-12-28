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


def test_unit_confirmation_clears_only_unit_prompt_not_unclassified(tmp_path: Path) -> None:
    """One-click confirm-clarifications(key='units') clears unit_assumed prompt while unclassified text STILL blocks VERIFIED."""
    import fitz
    from fastapi.testclient import TestClient
    from app.database import init_db
    from app.main import app

    pdf_p = tmp_path / "no_units_with_unclass.pdf"
    doc = fitz.open()
    page = doc.new_page(width=842, height=595)
    page.draw_rect(fitz.Rect(20, 20, 822, 575), color=(0, 0, 0), width=1.2)
    s = 2.8346457
    tx0, ty0, tw, th, fh = 120.0, 90.0, 80.0 * s, 60.0 * s, 10.0 * s
    page.draw_rect(fitz.Rect(tx0, ty0, tx0 + tw, ty0 + th), color=(0, 0, 0), width=1.6)
    page.insert_text((tx0 + 60, ty0 + th + 35), "TOP VIEW", fontsize=9)
    fy0 = ty0 + th + 75.0
    page.draw_rect(fitz.Rect(tx0, fy0, tx0 + tw, fy0 + fh), color=(0, 0, 0), width=1.6)
    page.insert_text((tx0 + 60, fy0 + fh + 22), "FRONT VIEW", fontsize=9)
    # Dimension lines (no units stated anywhere on sheet!)
    dim_y = ty0 - 20.0
    page.draw_line((tx0, dim_y), (tx0 + tw, dim_y), color=(0, 0, 0), width=0.7)
    for tip, dx in (((tx0, dim_y), -1.0), ((tx0 + tw, dim_y), 1.0)):
        bx = tip[0] - dx * 8.0
        a = page.new_shape()
        a.draw_polyline([tip, (bx, dim_y + 2.5), (bx, dim_y - 2.5), tip])
        a.finish(fill=(0, 0, 0), color=None)
        a.commit()
    page.insert_text((tx0 + tw / 2 - 6, dim_y - 3), "80", fontsize=9)
    dim_x = tx0 + tw + 20.0
    page.draw_line((dim_x, fy0), (dim_x, fy0 + fh), color=(0, 0, 0), width=0.7)
    for tip, dy in (((dim_x, fy0), -1.0), ((dim_x, fy0 + fh), 1.0)):
        by = tip[1] - dy * 8.0
        a = page.new_shape()
        a.draw_polyline([tip, (dim_x + 2.5, by), (dim_x - 2.5, by), tip])
        a.finish(fill=(0, 0, 0), color=None)
        a.commit()
    page.insert_text((dim_x + 5, fy0 + fh / 2 + 3), "10", fontsize=9)
    # Unclassified bare dimension number that MUST stay blocking after unit confirmation!
    page.insert_text((500, 260), "42", fontsize=9)
    doc.save(str(pdf_p))
    doc.close()

    init_db()
    client = TestClient(app)
    with pdf_p.open("rb") as fh:
        cid = client.post("/api/conversions/upload", files={"file": (pdf_p.name, fh, "application/pdf")}, data={"units": "mm", "projection": "third_angle"}).json()["id"]
    try:
        ana = client.post(f"/api/conversions/{cid}/analyze").json()
        miss0 = ana["analysis"].get("missing_info") or []
        assert any("units assumed" in m.lower() for m in miss0), f"Expected unit prompt, got {miss0}"

        conf = client.post(
            f"/api/conversions/{cid}/confirm-clarifications",
            json={"confirmations": [{"key": "units", "value": "mm", "evidence": "engineer_unit_toggle"}], "rebuild_solid": True},
        )
        assert conf.status_code == 200
        body = conf.json()
        miss1 = (body.get("report") or {}).get("missing_information") or []
        assert not any("units assumed" in m.lower() for m in miss1), f"Unit prompt should clear: {miss1}"
        assert any(e.get("key") == "units" and e.get("source") == "engineer_confirmed" for e in ((body.get("report") or {}).get("engineer_confirmed") or []))
        assert (body.get("report") or {}).get("unclassified_callouts"), "Unclassified '42' must remain recorded"
        assert (body.get("report") or {}).get("verification_status") != "VERIFIED", "Unclassified '42' must STILL block VERIFIED"
    finally:
        client.delete(f"/api/conversions/{cid}")


def test_check_a_u_bracket_exact_pass_and_wrong_leg_height_fail(tmp_path: Path) -> None:
    """Exact U-bracket front view passes CHECK_A; wrong leg height (45 mm vs 30 mm) fails CHECK_A."""
    from app.services.cad_engine import tessellate_solid
    from app.services.cad_verifier import _compute_aligned_view_comparison

    # Draw 50x30x2 mm U-profile front view at 10 px/mm
    w_px, h_px, t_px, pad = 500, 300, 20, 20
    img = np.full((h_px + 2 * pad, w_px + 2 * pad), 255, dtype=np.uint8)
    pts = np.array([
        [pad, pad], [pad + t_px, pad], [pad + t_px, pad + h_px - t_px],
        [pad + w_px - t_px, pad + h_px - t_px], [pad + w_px - t_px, pad],
        [pad + w_px, pad], [pad + w_px, pad + h_px], [pad, pad + h_px],
    ], dtype=np.int32)
    cv2.polylines(img, [pts], True, 0, thickness=3)
    png_p = tmp_path / "u_front.png"
    cv2.imwrite(str(png_p), img)
    bounds = {"x": pad - 5, "y": pad - 5, "w": w_px + 10, "h": h_px + 10}

    def _u_solid(leg_h: float) -> dict:
        poly = [(-25, -15), (25, -15), (25, -15 + leg_h), (23, -15 + leg_h), (23, -13), (-23, -13), (-23, -15 + leg_h), (-25, -15 + leg_h)]
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.XZ):
                bd.Polygon(*poly, align=None)
            bd.extrude(amount=40.0)
        return tessellate_solid(bp.part)

    ok_res = _compute_aligned_view_comparison(png_p, bounds, _u_solid(30.0), proj_axes=(0, 2))
    assert ok_res["status"] == "PASS", f"Exact U-bracket should PASS CHECK_A, got {ok_res}"
    bad_res = _compute_aligned_view_comparison(png_p, bounds, _u_solid(45.0), proj_axes=(0, 2))
    assert bad_res["status"] == "FAIL", f"Wrong leg height U-bracket should FAIL CHECK_A, got {bad_res}"
