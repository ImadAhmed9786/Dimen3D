"""Synthetic regression tests for Phase 7 general CAD family builders (NO real benchmark PDFs used).

Each test creates a clean, synthetic CAD-style vector PDF using PyMuPDF (`fitz`) with opposing filled
arrowheads, thick visible geometry strokes, thin extension/dim lines, and leader callouts — then verifies:
  1. Complete dimensions with explicit units -> VERIFIED / PARTIALLY VERIFIED + exact B-Rep solid (CHECK_E/F PASS).
  2. Missing units (no title-block unit declaration) -> NEVER VERIFIED silently.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import fitz
from fastapi.testclient import TestClient

from app.main import app


def _draw_arrow(page: fitz.Page, tip: Tuple[float, float], dx: float, dy: float, length: float = 7.0, half_w: float = 2.2) -> None:
    n = math.hypot(dx, dy) or 1.0
    ux, uy = dx / n, dy / n
    bx, by = tip[0] - ux * length, tip[1] - uy * length
    px, py = -uy * half_w, ux * half_w
    sh = page.new_shape()
    sh.draw_polyline([tip, (bx + px, by + py), (bx - px, by - py), tip])
    sh.finish(fill=(0, 0, 0), color=None)
    sh.commit()


def _draw_h_dim(page: fitz.Page, x0: float, x1: float, y_line: float, y_ext_from: float, label: str) -> None:
    sh = page.new_shape()
    sh.draw_line((x0, y_ext_from), (x0, y_line - 3 if y_line < y_ext_from else y_line + 3))
    sh.draw_line((x1, y_ext_from), (x1, y_line - 3 if y_line < y_ext_from else y_line + 3))
    sh.draw_line((x0, y_line), (x1, y_line))
    sh.finish(color=(0, 0, 0), width=0.65)
    sh.commit()
    _draw_arrow(page, (x0, y_line), -1, 0)
    _draw_arrow(page, (x1, y_line), 1, 0)
    page.insert_text((0.5 * (x0 + x1) - 8.0, y_line - 3.0), label, fontsize=8.5, color=(0, 0, 0))


def _draw_v_dim(page: fitz.Page, y0: float, y1: float, x_line: float, x_ext_from: float, label: str) -> None:
    sh = page.new_shape()
    sh.draw_line((x_ext_from, y0), (x_line + 3 if x_line > x_ext_from else x_line - 3, y0))
    sh.draw_line((x_ext_from, y1), (x_line + 3 if x_line > x_ext_from else x_line - 3, y1))
    sh.draw_line((x_line, y0), (x_line, y1))
    sh.finish(color=(0, 0, 0), width=0.65)
    sh.commit()
    _draw_arrow(page, (x_line, y0), 0, -1)
    _draw_arrow(page, (x_line, y1), 0, 1)
    page.insert_text((x_line + 4.0, 0.5 * (y0 + y1) + 3.0), label, fontsize=8.5, color=(0, 0, 0))


def _draw_circle_poly(sh: fitz.Shape, cx: float, cy: float, r: float, segs: int = 32) -> None:
    pts = [(cx + r * math.cos(2.0 * math.pi * i / segs), cy + r * math.sin(2.0 * math.pi * i / segs)) for i in range(segs + 1)]
    for a, b in zip(pts, pts[1:]):
        sh.draw_line(a, b)


def _draw_leader(page: fitz.Page, tip: Tuple[float, float], elbow: Tuple[float, float], label: str) -> None:
    sh = page.new_shape()
    sh.draw_line(tip, elbow)
    end_x = elbow[0] + (36.0 if elbow[0] >= tip[0] else -36.0)
    sh.draw_line(elbow, (end_x, elbow[1]))
    sh.finish(color=(0, 0, 0), width=0.65)
    sh.commit()
    _draw_arrow(page, tip, tip[0] - elbow[0], tip[1] - elbow[1])
    tx = elbow[0] + 2.0 if elbow[0] >= tip[0] else end_x + 2.0
    page.insert_text((tx, elbow[1] - 2.5), label, fontsize=8.5, color=(0, 0, 0))


def _make_pipe_flange_pdf(path: Path, explicit_units: bool = True) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    s = 2.0
    fx, fy = 280.0, 200.0
    sh = page.new_shape()
    pts = [
        (fx - 50 * s, fy), (fx + 50 * s, fy),
        (fx + 50 * s, fy - 12 * s), (fx + 32 * s, fy - 12 * s),
        (fx + 32 * s, fy - 14 * s), (fx - 32 * s, fy - 14 * s),
        (fx - 32 * s, fy - 12 * s), (fx - 50 * s, fy - 12 * s),
        (fx - 50 * s, fy),
    ]
    for a, b in zip(pts, pts[1:]):
        sh.draw_line(a, b)
    sh.draw_line((fx - 18 * s, fy), (fx - 18 * s, fy - 14 * s))
    sh.draw_line((fx + 18 * s, fy), (fx + 18 * s, fy - 14 * s))
    sh.finish(color=(0, 0, 0), width=1.6)
    sh.commit()
    page.insert_text((fx - 26, fy - 14 * s - 14), "SECTION VIEW", fontsize=9, color=(0, 0, 0))
    _draw_h_dim(page, fx - 50 * s, fx + 50 * s, fy + 24, fy, "Ø100")
    _draw_v_dim(page, fy - 14 * s, fy, fx + 50 * s + 24, fx + 50 * s, "14")
    _draw_h_dim(page, fx - 32 * s, fx + 32 * s, fy - 14 * s - 32, fy - 14 * s, "Ø64")
    _draw_h_dim(page, fx - 18 * s, fx + 18 * s, fy + 44, fy, "Ø36")

    tcx, tcy = 280.0, 440.0
    sh2 = page.new_shape()
    _draw_circle_poly(sh2, tcx, tcy, 50 * s, 48)
    _draw_circle_poly(sh2, tcx, tcy, 32 * s, 40)
    _draw_circle_poly(sh2, tcx, tcy, 18 * s, 32)
    for ang_d in (45, 135, 225, 315):
        ang = math.radians(ang_d)
        _draw_circle_poly(sh2, tcx + 40 * s * math.cos(ang), tcy - 40 * s * math.sin(ang), 6 * s, 24)
    sh2.finish(color=(0, 0, 0), width=1.6)
    sh2.commit()
    page.insert_text((tcx - 20, tcy + 50 * s + 18), "TOP VIEW", fontsize=9, color=(0, 0, 0))
    bx, by = tcx + 40 * s * math.cos(math.radians(45)), tcy - 40 * s * math.sin(math.radians(45))
    _draw_leader(page, (bx + 6 * s, by), (bx + 36, by - 36), "4× Ø12")
    _draw_leader(page, (tcx - 40 * s, tcy), (tcx - 125, tcy - 40), "Ø80")
    if explicit_units:
        page.insert_text((400, 810), "ALL DIMENSIONS IN mm", fontsize=8, color=(0, 0, 0))
    doc.save(str(path))
    doc.close()


def _make_clevis_pdf(path: Path, explicit_units: bool = True) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    s = 2.0
    fx, fy = 120.0, 320.0
    sh = page.new_shape()
    pts = [
        (fx, fy), (fx + 44 * s, fy),
        (fx + 44 * s, fy - 48 * s), (fx + 31 * s, fy - 48 * s),
        (fx + 31 * s, fy - 20 * s), (fx + 13 * s, fy - 20 * s),
        (fx + 13 * s, fy - 48 * s), (fx, fy - 48 * s),
        (fx, fy),
    ]
    for a, b in zip(pts, pts[1:]):
        sh.draw_line(a, b)
    sh.finish(color=(0, 0, 0), width=1.6)
    sh.commit()
    page.insert_text((fx + 10, fy - 48 * s - 12), "SECTION VIEW", fontsize=9, color=(0, 0, 0))
    _draw_h_dim(page, fx, fx + 44 * s, fy + 24, fy, "44")
    _draw_h_dim(page, fx + 13 * s, fx + 31 * s, fy - 48 * s - 32, fy - 48 * s, "18")
    _draw_v_dim(page, fy - 48 * s, fy, fx + 44 * s + 22, fx + 44 * s, "48")
    _draw_v_dim(page, fy - 48 * s, fy - 20 * s, fx + 44 * s + 46, fx + 31 * s, "28")

    sx, sy = 360.0, 320.0
    sh2 = page.new_shape()
    rect = [(sx, sy), (sx + 30 * s, sy), (sx + 30 * s, sy - 48 * s), (sx, sy - 48 * s), (sx, sy)]
    for a, b in zip(rect, rect[1:]):
        sh2.draw_line(a, b)
    _draw_circle_poly(sh2, sx + 15 * s, sy - 34 * s, 5 * s, 28)
    sh2.finish(color=(0, 0, 0), width=1.6)
    sh2.commit()
    page.insert_text((sx + 6, sy - 48 * s - 12), "LEFT VIEW", fontsize=9, color=(0, 0, 0))
    _draw_h_dim(page, sx, sx + 30 * s, sy + 24, sy, "30")
    _draw_leader(page, (sx + 15 * s + 5 * s, sy - 34 * s), (sx + 30 * s + 26, sy - 34 * s - 20), "Ø10")
    if explicit_units:
        page.insert_text((400, 810), "ALL DIMENSIONS IN mm", fontsize=8, color=(0, 0, 0))
    doc.save(str(path))
    doc.close()


def _make_pillow_block_pdf(path: Path, explicit_units: bool = True) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    s = 2.0
    fx, fy = 280.0, 280.0
    sh = page.new_shape()
    pts = [
        (fx - 60 * s, fy), (fx + 60 * s, fy),
        (fx + 60 * s, fy - 14 * s), (fx + 24 * s, fy - 14 * s),
        (fx + 24 * s, fy - 44 * s),
    ]
    for i in range(1, 20):
        ang = math.pi * i / 20
        pts.append((fx + 24 * s * math.cos(ang), fy - 44 * s - 24 * s * math.sin(ang)))
    pts.extend([(fx - 24 * s, fy - 44 * s), (fx - 24 * s, fy - 14 * s), (fx - 60 * s, fy - 14 * s), (fx - 60 * s, fy)])
    for a, b in zip(pts, pts[1:]):
        sh.draw_line(a, b)
    _draw_circle_poly(sh, fx, fy - 44 * s, 15 * s, 32)
    sh.finish(color=(0, 0, 0), width=1.6)
    sh.commit()
    page.insert_text((fx - 24, fy - 68 * s - 16), "FRONT VIEW", fontsize=9, color=(0, 0, 0))
    _draw_h_dim(page, fx - 60 * s, fx + 60 * s, fy + 22, fy, "120")
    _draw_v_dim(page, fy - 14 * s, fy, fx + 60 * s + 22, fx + 60 * s, "14")
    _draw_v_dim(page, fy - 44 * s, fy, fx - 60 * s - 24, fx - 60 * s, "44")
    _draw_leader(page, (fx + 15 * s, fy - 44 * s), (fx + 35 * s, fy - 56 * s), "Ø30")
    _draw_leader(page, (fx + 24 * s * math.cos(math.pi / 4), fy - 44 * s - 24 * s * math.sin(math.pi / 4)), (fx + 48 * s, fy - 68 * s), "R24")

    tx, ty = 280.0, 440.0
    sh2 = page.new_shape()
    rect = [(tx - 60 * s, ty - 20 * s), (tx + 60 * s, ty - 20 * s), (tx + 60 * s, ty + 20 * s), (tx - 60 * s, ty + 20 * s), (tx - 60 * s, ty - 20 * s)]
    for a, b in zip(rect, rect[1:]):
        sh2.draw_line(a, b)
    _draw_circle_poly(sh2, tx - 44 * s, ty, 5 * s, 24)
    _draw_circle_poly(sh2, tx + 44 * s, ty, 5 * s, 24)
    _draw_circle_poly(sh2, tx, ty, 2.5 * s, 20)
    sh2.finish(color=(0, 0, 0), width=1.6)
    sh2.commit()
    page.insert_text((tx - 20, ty + 20 * s + 18), "TOP VIEW", fontsize=9, color=(0, 0, 0))
    _draw_v_dim(page, ty - 20 * s, ty + 20 * s, tx + 60 * s + 22, tx + 60 * s, "40")
    _draw_h_dim(page, tx - 44 * s, tx + 44 * s, ty + 20 * s + 26, ty, "88")
    _draw_leader(page, (tx - 44 * s - 5 * s, ty), (tx - 60 * s - 24, ty + 24), "2× Ø10")
    _draw_leader(page, (tx + 2.5 * s, ty), (tx + 18 * s, ty + 24), "Ø5")
    if explicit_units:
        page.insert_text((400, 810), "ALL DIMENSIONS IN mm", fontsize=8, color=(0, 0, 0))
    doc.save(str(path))
    doc.close()


def _make_stepped_block_pdf(path: Path, explicit_units: bool = True) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    s = 2.0
    fx, fy = 100.0, 260.0
    sh = page.new_shape()
    pts = [
        (fx, fy), (fx + 70 * s, fy),
        (fx + 70 * s, fy - 36 * s), (fx + 30 * s, fy - 36 * s),
        (fx + 30 * s, fy - 18 * s), (fx, fy - 18 * s),
        (fx, fy),
    ]
    for a, b in zip(pts, pts[1:]):
        sh.draw_line(a, b)
    sh.finish(color=(0, 0, 0), width=1.6)
    sh.commit()
    page.insert_text((fx + 10, fy - 36 * s - 12), "FRONT VIEW", fontsize=9, color=(0, 0, 0))
    _draw_h_dim(page, fx, fx + 70 * s, fy - 36 * s - 28, fy - 36 * s, "70")
    _draw_h_dim(page, fx, fx + 30 * s, fy + 22, fy, "30")
    _draw_v_dim(page, fy - 36 * s, fy, fx + 70 * s + 22, fx + 70 * s, "36")
    _draw_v_dim(page, fy - 18 * s, fy, fx - 24, fx, "18")

    tx, ty = 100.0, 380.0
    sh2 = page.new_shape()
    rect = [(tx, ty), (tx + 70 * s, ty), (tx + 70 * s, ty + 40 * s), (tx, ty + 40 * s), (tx, ty)]
    for a, b in zip(rect, rect[1:]):
        sh2.draw_line(a, b)
    sh2.draw_line((tx + 30 * s, ty), (tx + 30 * s, ty + 40 * s))
    _draw_circle_poly(sh2, tx + 15 * s, ty + 10 * s, 4 * s, 24)
    _draw_circle_poly(sh2, tx + 15 * s, ty + 30 * s, 4 * s, 24)
    sh2.finish(color=(0, 0, 0), width=1.6)
    sh2.commit()
    page.insert_text((tx + 12, ty + 40 * s + 18), "TOP VIEW", fontsize=9, color=(0, 0, 0))
    _draw_v_dim(page, ty, ty + 40 * s, tx + 70 * s + 22, tx + 70 * s, "40")
    _draw_leader(page, (tx + 15 * s - 4 * s, ty + 10 * s), (tx - 24, ty - 14), "2× Ø8")

    sx, sy = 360.0, 260.0
    sh3 = page.new_shape()
    sr = [(sx, sy), (sx + 40 * s, sy), (sx + 40 * s, sy - 36 * s), (sx, sy - 36 * s), (sx, sy)]
    for a, b in zip(sr, sr[1:]):
        sh3.draw_line(a, b)
    sh3.draw_line((sx, sy - 18 * s), (sx + 40 * s, sy - 18 * s))
    _draw_circle_poly(sh3, sx + 20 * s, sy - 27 * s, 3 * s, 24)
    sh3.finish(color=(0, 0, 0), width=1.6)
    sh3.commit()
    page.insert_text((sx + 6, sy - 36 * s - 12), "LEFT VIEW", fontsize=9, color=(0, 0, 0))
    _draw_leader(page, (sx + 20 * s + 3 * s, sy - 27 * s), (sx + 40 * s + 22, sy - 27 * s - 16), "Ø6")
    if explicit_units:
        page.insert_text((400, 810), "ALL DIMENSIONS IN mm", fontsize=8, color=(0, 0, 0))
    doc.save(str(path))
    doc.close()


def _make_column_base_pdf(path: Path, explicit_units: bool = True) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    s = 2.0
    fx, fy = 280.0, 240.0
    sh = page.new_shape()
    pts = [
        (fx - 45 * s, fy), (fx + 45 * s, fy),
        (fx + 45 * s, fy - 10 * s), (fx + 18 * s, fy - 10 * s),
        (fx + 18 * s, fy - 38 * s), (fx - 18 * s, fy - 38 * s),
        (fx - 18 * s, fy - 10 * s), (fx - 45 * s, fy - 10 * s),
        (fx - 45 * s, fy),
    ]
    for a, b in zip(pts, pts[1:]):
        sh.draw_line(a, b)
    sh.draw_line((fx - 10 * s, fy - 38 * s), (fx - 10 * s, fy - 8 * s))
    sh.draw_line((fx + 10 * s, fy - 38 * s), (fx + 10 * s, fy - 8 * s))
    sh.draw_line((fx - 10 * s, fy - 8 * s), (fx + 10 * s, fy - 8 * s))
    sh.finish(color=(0, 0, 0), width=1.6)
    sh.commit()
    page.insert_text((fx - 28, fy - 38 * s - 14), "SECTION VIEW", fontsize=9, color=(0, 0, 0))
    _draw_h_dim(page, fx - 18 * s, fx + 18 * s, fy - 38 * s - 32, fy - 38 * s, "Ø36")
    _draw_v_dim(page, fy - 38 * s, fy, fx + 45 * s + 22, fx + 45 * s, "38")
    _draw_v_dim(page, fy - 10 * s, fy, fx - 45 * s - 24, fx - 45 * s, "10")
    _draw_v_dim(page, fy - 38 * s, fy - 8 * s, fx + 45 * s + 48, fx + 10 * s, "30")

    tx, ty = 280.0, 420.0
    sh2 = page.new_shape()
    rect = [(tx - 45 * s, ty - 27 * s), (tx + 45 * s, ty - 27 * s), (tx + 45 * s, ty + 27 * s), (tx - 45 * s, ty + 27 * s), (tx - 45 * s, ty - 27 * s)]
    for a, b in zip(rect, rect[1:]):
        sh2.draw_line(a, b)
    _draw_circle_poly(sh2, tx, ty, 18 * s, 32)
    _draw_circle_poly(sh2, tx, ty, 10 * s, 28)
    _draw_circle_poly(sh2, tx - 34 * s, ty, 4 * s, 24)
    _draw_circle_poly(sh2, tx + 34 * s, ty, 4 * s, 24)
    sh2.finish(color=(0, 0, 0), width=1.6)
    sh2.commit()
    page.insert_text((tx - 20, ty + 27 * s + 18), "TOP VIEW", fontsize=9, color=(0, 0, 0))
    _draw_h_dim(page, tx - 45 * s, tx + 45 * s, ty + 27 * s + 26, ty + 27 * s, "90")
    _draw_v_dim(page, ty - 27 * s, ty + 27 * s, tx + 45 * s + 22, tx + 45 * s, "54")
    _draw_leader(page, (tx + 10 * s, ty), (tx + 26 * s, ty - 38), "Ø20")
    _draw_leader(page, (tx - 34 * s - 4 * s, ty), (tx - 45 * s - 28, ty + 22), "2× Ø8")
    if explicit_units:
        page.insert_text((400, 810), "ALL DIMENSIONS IN mm", fontsize=8, color=(0, 0, 0))
    doc.save(str(path))
    doc.close()


def _run_api(client: TestClient, pdf_path: Path) -> dict:
    r = client.post("/api/conversions/upload", files={"file": (pdf_path.name, pdf_path.read_bytes(), "application/pdf")})
    assert r.status_code in (200, 201), r.text
    cid = r.json()["id"]
    try:
        a = client.post(f"/api/conversions/{cid}/analyze")
        assert a.status_code == 200, a.text
        spec = a.json().get("parameters")
        rc = client.post(f"/api/conversions/{cid}/reconstruct", json={"parameters": spec})
        assert rc.status_code == 200, rc.text
        return {"http": 200, "body": rc.json(), "cid": cid}
    finally:
        client.delete(f"/api/conversions/{cid}")


def _assert_family_ok_and_gated(tmp_path: Path, maker, stem: str) -> None:
    client = TestClient(app)
    p_ok = tmp_path / f"{stem}_mm.pdf"
    maker(p_ok, explicit_units=True)
    res_ok = _run_api(client, p_ok)
    rep = res_ok["body"].get("report") or {}
    assert rep.get("verification_status") in ("VERIFIED", "PARTIALLY VERIFIED"), rep
    assert rep["checks"]["CHECK_E_DIMENSIONS"]["status"] == "PASS", rep["checks"]["CHECK_E_DIMENSIONS"]
    assert rep["checks"]["CHECK_F_SOLID_INTEGRITY"]["status"] == "PASS"
    assert not rep.get("orphan_features"), rep.get("orphan_features")
    assert not rep.get("unconsumed_callouts"), rep.get("unconsumed_callouts")

    p_no_u = tmp_path / f"{stem}_nounit.pdf"
    maker(p_no_u, explicit_units=False)
    res_nu = _run_api(client, p_no_u)
    assert (res_nu["body"].get("report") or {}).get("verification_status") != "VERIFIED", f"{stem}: missing units must NEVER verify silently!"


def test_synthetic_pipe_flange_verified_and_unit_gate(tmp_path: Path) -> None:
    _assert_family_ok_and_gated(tmp_path, _make_pipe_flange_pdf, "syn_flange")


def test_synthetic_clevis_verified_and_unit_gate(tmp_path: Path) -> None:
    _assert_family_ok_and_gated(tmp_path, _make_clevis_pdf, "syn_clevis")


def test_synthetic_pillow_block_verified_and_unit_gate(tmp_path: Path) -> None:
    _assert_family_ok_and_gated(tmp_path, _make_pillow_block_pdf, "syn_pillow")


def test_synthetic_stepped_block_verified_and_unit_gate(tmp_path: Path) -> None:
    _assert_family_ok_and_gated(tmp_path, _make_stepped_block_pdf, "syn_step")


def test_synthetic_column_base_blind_bore_and_unit_gate(tmp_path: Path) -> None:
    _assert_family_ok_and_gated(tmp_path, _make_column_base_pdf, "syn_colbase")
