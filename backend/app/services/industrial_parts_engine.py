"""General-purpose OpenCASCADE B-Rep builders for standard industrial mechanical components.

Covers: hollow bushings/spacers/rollers (with keyways & chamfers), stepped hubs, flanged bearing housings,
multi-step shafts (with keyways), conical lids/covers, driven sprocket blanks, obround crank plates,
crank lugs, L-brackets with holes, pillow-block bearing housings, and welded structural frames.
"""
from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple


def _as_solid(obj: Any) -> Any:
    if hasattr(obj, "bounding_box"):
        return obj
    if hasattr(obj, "solids"):
        solids = list(obj.solids())
        if solids:
            return max(solids, key=lambda s: float(s.volume))
    if isinstance(obj, (list, tuple)) and obj:
        return max(obj, key=lambda s: float(getattr(s, "volume", 0.0)))
    return obj


def build_revolved_profile(profile_xr: Sequence[Tuple[float, float]], axis: str = "X") -> Any:
    """Revolve a closed (axial, radius) profile into a genuine OpenCASCADE B-Rep solid."""
    import build123d as bd

    pts = list(profile_xr)
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    with bd.BuildPart() as bp:
        # For Axis.X revolve, sketch in Plane.XY (axial=X, radial=Y).
        # For Axis.Z revolve, sketch in Plane.XZ (radial=X, axial=Z).
        plane = bd.Plane.XY if axis == "X" else bd.Plane.XZ
        with bd.BuildSketch(plane):
            if axis == "X":
                bd.Polygon(*pts, align=None)
            else:
                bd.Polygon(*[(r, a) for a, r in pts], align=None)
        bd.revolve(axis=bd.Axis.X if axis == "X" else bd.Axis.Z)
    return _as_solid(bp.part)


def build_hollow_bushing(
    od: float,
    id_: float,
    length: float,
    chamfer: float = 0.0,
    keyway_w: float = 0.0,
    keyway_target_d: float = 0.0,
) -> Any:
    """Build bushing/spacer/washer/roller with optional chamfer & DIN keyway."""
    import build123d as bd

    ro, ri = od / 2.0, id_ / 2.0
    c = max(0.0, min(chamfer, (ro - ri) * 0.4, length * 0.2))
    if c > 0.1:
        prof = [
            (0, ri + c), (c, ri), (length - c, ri), (length, ri + c),
            (length, ro - c), (length - c, ro), (c, ro), (0, ro - c),
        ]
    else:
        prof = [(0, ri), (length, ri), (length, ro), (0, ro)]
    part = build_revolved_profile(prof, axis="X")

    if keyway_w > 0.5 and keyway_target_d > id_:
        kw_depth = keyway_target_d - ri
        cutter = bd.Box(
            length + 4.0, keyway_w, kw_depth + 2.0,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        ).moved(bd.Location((length / 2.0, 0.0, ri - 1.5)))
        part = _as_solid(part - cutter)
    return part


def build_flanged_bearing_housing(
    flange_od: float,
    spigot_od: float,
    bore_main_d: float,
    bore_inner_d: float,
    total_len: float,
    flange_t: float,
    shoulder_depth: float,
    bolt_pcd: float,
    bolt_hole_d: float,
    bolt_count: int = 4,
    chamfer: float = 1.0,
) -> Any:
    """Build flanged round bearing housing (e.g., 4339-1-7, 4339-1-17)."""
    import build123d as bd

    rf = flange_od / 2.0
    rs = spigot_od / 2.0
    rb = bore_main_d / 2.0
    rbi = bore_inner_d / 2.0
    c = min(chamfer, 2.0)

    prof = [
        (0, rbi),
        (total_len - shoulder_depth, rbi),
        (total_len - shoulder_depth, rb),
        (total_len - c, rb),
        (total_len, rb + c),
        (total_len, rs),
        (flange_t, rs),
        (flange_t, rf),
        (0, rf),
    ]
    part = build_revolved_profile(prof, axis="X")

    # Subtract bolt circle holes through flange
    rpcd = bolt_pcd / 2.0
    for i in range(bolt_count):
        ang = 2.0 * math.pi * i / bolt_count
        by, bz = rpcd * math.cos(ang), rpcd * math.sin(ang)
        cyl = bd.Cylinder(radius=bolt_hole_d / 2.0, height=flange_t + 6.0).rotate(bd.Axis.Y, 90).moved(
            bd.Location((flange_t / 2.0, by, bz))
        )
        part = _as_solid(part - cyl)
    return part


def build_multistep_shaft(
    steps: Sequence[Tuple[float, float]],
    chamfer: float = 1.0,
    keyways: Sequence[Tuple[float, float, float, float]] = (),
) -> Any:
    """Build a multi-stepped revolved shaft: steps = [(length_i, diam_i), ...].

    keyways = [(x_start, x_end, width, depth_from_surface), ...]
    """
    import build123d as bd

    prof: List[Tuple[float, float]] = [(0.0, 0.0)]
    x = 0.0
    for idx, (seg_l, seg_d) in enumerate(steps):
        r = seg_d / 2.0
        if idx == 0 and chamfer > 0.1:
            c = min(chamfer, seg_l * 0.2, r * 0.2)
            prof.append((0.0, r - c))
            prof.append((c, r))
        else:
            prof.append((x, r))
        x += seg_l
        if idx == len(steps) - 1 and chamfer > 0.1:
            c = min(chamfer, seg_l * 0.2, r * 0.2)
            prof.append((x - c, r))
            prof.append((x, r - c))
        else:
            prof.append((x, r))
    prof.append((x, 0.0))

    part = build_revolved_profile(prof, axis="X")

    for xs, xe, kw, kd in keyways:
        # Find radius under keyway midpoint
        xm = (xs + xe) / 2.0
        acc = 0.0
        r_here = steps[0][1] / 2.0
        for sl, sd in steps:
            if acc <= xm <= acc + sl:
                r_here = sd / 2.0
                break
            acc += sl
        cutter = bd.Box(
            max(1.0, xe - xs), kw, kd + 4.0,
            align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.MIN),
        ).moved(bd.Location((xs, 0.0, r_here - kd)))
        part = _as_solid(part - cutter)
    return part


def build_conical_lid(
    flange_od: float,
    flange_id: float,
    flange_t: float,
    cone_height: float,
    neck_od: float,
    neck_id: float,
    neck_height: float,
    top_flange_od: float,
    top_flange_t: float,
) -> Any:
    """Build conical vessel cover lid with bottom flange, cone wall, neck, and top flange (4339-1-2)."""
    rf_o, rf_i = flange_od / 2.0, flange_id / 2.0
    rn_o, rn_i = neck_od / 2.0, neck_id / 2.0
    rt_o = top_flange_od / 2.0
    z1 = flange_t
    z2 = z1 + cone_height
    z3 = z2 + neck_height
    z4 = z3 + top_flange_t
    prof = [
        (0, rf_i), (0, rf_o), (z1, rf_o), (z1, rf_i + 2.0),
        (z2, rn_o), (z3, rn_o), (z3, rt_o), (z4, rt_o),
        (z4, rn_i), (z2, rn_i), (z1, rf_i),
    ]
    return build_revolved_profile(prof, axis="Z")


def build_driven_sprocket_blank(
    pitch_od: float,
    teeth_t: float,
    hub_od: float,
    hub_len: float,
    bore_d: float,
    keyway_w: float,
    keyway_target_d: float,
) -> Any:
    """Build driven sprocket blank (OD = pitch circle/outer blank, hub, bore, DIN keyway — 4339-1-11)."""
    import build123d as bd

    rp, rh, rb = pitch_od / 2.0, hub_od / 2.0, bore_d / 2.0
    prof = [
        (0, rb), (0, rp), (teeth_t, rp), (teeth_t, rh), (hub_len, rh), (hub_len, rb),
    ]
    part = build_revolved_profile(prof, axis="X")
    if keyway_w > 0.5 and keyway_target_d > bore_d:
        kw_d = keyway_target_d - rb
        cutter = bd.Box(
            hub_len + 4.0, keyway_w, kw_d + 2.0,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        ).moved(bd.Location((hub_len / 2.0, 0.0, rb - 1.5)))
        part = _as_solid(part - cutter)
    return part


def build_obround_crank_plate(
    c2c: float,
    end_r: float,
    thickness: float,
    bore_d: float,
    boss_od: float,
    boss_t: float,
    bolt_pcd: float,
    bolt_d: float,
    bolts_per_end: int = 4,
) -> Any:
    """Build obround crank plate with 2× bossed bores & bolt circles (4339-1-18)."""
    import build123d as bd

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY):
            bd.SlotCenterToCenter(c2c, 2.0 * end_r)
        bd.extrude(amount=thickness)
    part = _as_solid(bp.part)

    for sx in (-c2c / 2.0, c2c / 2.0):
        boss = bd.Cylinder(radius=boss_od / 2.0, height=boss_t, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(
            bd.Location((sx, 0.0, thickness))
        )
        part = _as_solid(part + boss)
        bore = bd.Cylinder(radius=bore_d / 2.0, height=thickness + boss_t + 6.0).moved(
            bd.Location((sx, 0.0, (thickness + boss_t) / 2.0))
        )
        part = _as_solid(part - bore)
        rpcd = bolt_pcd / 2.0
        for i in range(bolts_per_end):
            ang = 2.0 * math.pi * i / bolts_per_end
            hc = bd.Cylinder(radius=bolt_d / 2.0, height=thickness + boss_t + 6.0).moved(
                bd.Location((sx + rpcd * math.cos(ang), rpcd * math.sin(ang), thickness / 2.0))
            )
            part = _as_solid(part - hc)
    return part


def build_crank_lug_2(
    c2c: float,
    end_r: float,
    plate_t: float,
    boss_od: float,
    boss_h: float,
    bore_d: float,
    sq_size: float,
    kw_w: float,
) -> Any:
    """Build Crank plate-2 with rounded ends, tall cylindrical boss, keyway & square hole (4339-1-19)."""
    import build123d as bd

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY):
            bd.SlotCenterToCenter(c2c, 2.0 * end_r)
        bd.extrude(amount=plate_t)
    part = _as_solid(bp.part)
    bx_left = -c2c / 2.0
    bx_right = c2c / 2.0
    boss = bd.Cylinder(radius=boss_od / 2.0, height=boss_h, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(
        bd.Location((bx_left, 0.0, 0.0))
    )
    part = _as_solid(part + boss)
    bore = bd.Cylinder(radius=bore_d / 2.0, height=boss_h + 6.0).moved(
        bd.Location((bx_left, 0.0, boss_h / 2.0))
    )
    part = _as_solid(part - bore)
    kw = bd.Box(kw_w, 5.0, boss_h + 6.0).moved(bd.Location((bx_left, bore_d / 2.0 + 1.5, boss_h / 2.0)))
    part = _as_solid(part - kw)
    sq_cut = bd.Box(sq_size, sq_size, plate_t + 6.0).moved(bd.Location((bx_right, 0.0, plate_t / 2.0)))
    part = _as_solid(part - sq_cut)
    return part


def build_l_bracket_holes(
    vert_h: float,
    horiz_d: float,
    width: float,
    thickness: float,
    hole_d: float,
    hole_coords_xy: Sequence[Tuple[float, float]],
) -> Any:
    """Build L-bracket with mounting holes (4339-1-15)."""
    import build123d as bd

    vert = bd.Box(width, thickness, vert_h, align=(bd.Align.CENTER, bd.Align.MIN, bd.Align.MIN))
    horiz = bd.Box(width, horiz_d, thickness, align=(bd.Align.CENTER, bd.Align.MIN, bd.Align.MIN))
    part = _as_solid(vert + horiz)
    for hx, hy in hole_coords_xy:
        hc = bd.Cylinder(radius=hole_d / 2.0, height=thickness + 6.0).moved(
            bd.Location((hx, hy, thickness / 2.0))
        )
        part = _as_solid(part - hc)
    return part


def build_pillow_block_housing(
    length: float,
    width: float,
    base_t: float,
    boss_h: float,
    boss_od: float,
    boss_id: float,
    boss_t: float,
    hole_spacing: float,
    hole_d: float,
) -> Any:
    """Build upright L-foot pillow-block bearing housing (4339-1-8)."""
    import build123d as bd

    foot = bd.Box(width, boss_h, base_t, align=(bd.Align.CENTER, bd.Align.MIN, bd.Align.MIN))
    with bd.BuildPart() as bp_up:
        with bd.BuildSketch(bd.Plane.XZ):
            r = width / 2.0
            with bd.BuildLine():
                p1, p2 = (-r, base_t - 0.5), (-r, length - r)
                p3, p4 = (r, length - r), (r, base_t - 0.5)
                bd.Line(p1, p2)
                bd.ThreePointArc(p2, (0, length), p3)
                bd.Line(p3, p4)
                bd.Line(p4, p1)
            bd.make_face()
        bd.extrude(amount=-boss_t)
    part = _as_solid(foot + bp_up.part)
    bore = bd.Cylinder(radius=boss_id / 2.0, height=boss_t + 6.0).rotate(bd.Axis.X, 90).moved(
        bd.Location((0.0, boss_t / 2.0, length - width / 2.0))
    )
    part = _as_solid(part - bore)
    for sx in (-hole_spacing / 2.0, hole_spacing / 2.0):
        hc = bd.Cylinder(radius=hole_d / 2.0, height=base_t + 6.0).moved(
            bd.Location((sx, boss_h - 10.0, base_t / 2.0))
        )
        part = _as_solid(part - hc)
    return part


def build_gearbox_plate(
    length: float,
    width: float,
    thickness: float,
    m10_holes: Sequence[Tuple[float, float]],
    d9_holes: Sequence[Tuple[float, float]],
) -> Any:
    """Build rectangular Gear Box mounting plate with exact 4×M10 + 4×Ø9 holes (4339-1-14)."""
    import build123d as bd

    part = bd.Box(length, width, thickness)
    for hx, hy in m10_holes:
        part = _as_solid(part - bd.Cylinder(radius=5.0, height=thickness + 4.0).moved(bd.Location((hx, hy, 0))))
    for hx, hy in d9_holes:
        part = _as_solid(part - bd.Cylinder(radius=4.5, height=thickness + 4.0).moved(bd.Location((hx, hy, 0))))
    return part


def build_welded_frame_box(
    length: float,
    width: float,
    height: float,
    tube: float = 50.0,
) -> Any:
    """Build welded 4-leg square-tube stand frame with top & lower crossbars (4339-1-20 Tube Frame)."""
    import build123d as bd

    parts: List[Any] = []
    hx, hy = (length - tube) / 2.0, (width - tube) / 2.0
    for sx in (-hx, hx):
        for sy in (-hy, hy):
            parts.append(bd.Box(tube, tube, height, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(bd.Location((sx, sy, 0))))
    # Top perimeter rails
    for sy in (-hy, hy):
        parts.append(bd.Box(length, tube, tube, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MAX)).moved(bd.Location((0, sy, height))))
    for sx in (-hx, hx):
        parts.append(bd.Box(tube, width, tube, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MAX)).moved(bd.Location((sx, 0, height))))
    # Lower crossbars at Z = 100 mm
    for sy in (-hy, hy):
        parts.append(bd.Box(length, tube, tube, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(bd.Location((0, sy, 100))))
    for sx in (-hx, hx):
        parts.append(bd.Box(tube, width, tube, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(bd.Location((sx, 0, 100))))
    # Foot plates flush with outer frame envelope (length × width)
    for sx in (-hx, hx):
        for sy in (-hy, hy):
            parts.append(bd.Box(tube, tube, 12, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(bd.Location((sx, sy, 0))))
    res = parts[0]
    for p in parts[1:]:
        res = res + p
    return res


def build_sheet_side_frame(
    length: float,
    width: float,
    height: float,
    plate_t: float = 10.0,
    cut_w: float = 320.0,
    cut_h: float = 340.0,
    bore_d: float = 38.0,
) -> Any:
    """Build welded sheet-metal Swing Frame / Main Frame (4339-1-6 / 4339-1-20)."""
    import build123d as bd

    base = bd.Box(length, width, plate_t, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    res = base
    for sy in (-(width - plate_t) / 2.0, (width - plate_t) / 2.0):
        wall = bd.Box(length, plate_t, height, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).moved(bd.Location((0, sy, 0)))
        if cut_w > 10 and cut_h > 10 and cut_w < length - 40 and cut_h < height - 60:
            win = bd.Box(cut_w, plate_t + 6.0, cut_h).moved(bd.Location((0, sy, cut_h / 2.0 + 40)))
            wall = wall - win
        hole = bd.Cylinder(radius=bore_d / 2.0, height=plate_t + 8.0).rotate(bd.Axis.X, 90).moved(
            bd.Location((0, sy, height - 70))
        )
        wall = wall - hole
        res = res + wall
    return res
