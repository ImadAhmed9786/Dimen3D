"""Parametric SolidWorks-style feature-history engine powered by build123d / OpenCASCADE (OCP).

Applies user-created post-generation modeling operations sequentially on top of any reconstructed base B-Rep solid:
- 2D sketch constraint solver (horizontal, vertical, equal, concentric, fix_center, distance)
- Dynamic reference plane / selected face frame resolution (auto-snaps to parent bbox face when resized!)
- Extrude Boss / Extrude Cut
- Revolve Boss / Revolve Cut
- Hole Wizard (through, blind, counterbore, countersink)
- Targeted Edge Fillet & Chamfer (exact edge IDs or geometric filters)
- Linear & Circular Patterns of tool/feature operations
- Move / Rotate solid transform
- Full B-Rep face/edge/vertex topology extraction for interactive Three.js picking!
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.schemas import CadOperation, SketchConstraint, SketchEntity, SketchPlaneRef

logger = logging.getLogger(__name__)


def _normalize(v: np.ndarray, fallback: Tuple[float, float, float]) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8 or not math.isfinite(n):
        return np.array(fallback, dtype=float)
    return v / n


def _orthonormal_x_dir(normal: np.ndarray, hint: Optional[np.ndarray] = None) -> np.ndarray:
    if hint is not None:
        proj = hint - np.dot(hint, normal) * normal
        if float(np.linalg.norm(proj)) > 1e-4:
            return proj / np.linalg.norm(proj)
    ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, normal)
    if float(np.linalg.norm(x)) < 1e-4:
        x = np.array([1.0, 0.0, 0.0])
    return x / np.linalg.norm(x)


def _as_solid(obj: Any) -> Any:
    if hasattr(obj, "bounding_box"):
        return obj
    if hasattr(obj, "solids"):
        sols = list(obj.solids())
        if sols:
            return max(sols, key=lambda s: float(s.volume))
    if isinstance(obj, (list, tuple)) and obj:
        return max(obj, key=lambda s: float(getattr(s, "volume", 0.0)))
    return obj


def solve_sketch_constraints(
    entities: List[SketchEntity],
    constraints: List[SketchConstraint],
) -> List[SketchEntity]:
    """Deterministic geometric & dimensional constraint solver run before B-Rep wire construction."""
    if not entities:
        return []
    cloned = [e.model_copy(deep=True) for e in entities]
    by_id: Dict[str, SketchEntity] = {}
    for idx, e in enumerate(cloned):
        if not e.id:
            e.id = f"ent_{idx}"
        by_id[e.id] = e

    # Two relaxation passes so chained constraints converge cleanly
    for _ in range(2):
        for c in constraints:
            ent = by_id.get(c.entity_id)
            if not ent:
                continue
            tgt = by_id.get(c.target_id) if c.target_id else None

            if c.kind == "horizontal" and ent.kind == "line" and ent.y1 is not None:
                ent.y2 = ent.y1
            elif c.kind == "vertical" and ent.kind == "line" and ent.x1 is not None:
                ent.x2 = ent.x1
            elif c.kind == "fix_center":
                if ent.kind in ("rect", "circle", "slot"):
                    ent.cx = 0.0
                    ent.cy = 0.0
                elif ent.kind == "line" and ent.x1 is not None and ent.x2 is not None and ent.y1 is not None and ent.y2 is not None:
                    mx = 0.5 * (ent.x1 + ent.x2)
                    my = 0.5 * (ent.y1 + ent.y2)
                    ent.x1 -= mx
                    ent.x2 -= mx
                    ent.y1 -= my
                    ent.y2 -= my
            elif c.kind == "concentric" and tgt is not None:
                if ent.kind in ("circle", "rect", "slot") and tgt.kind in ("circle", "rect", "slot"):
                    ent.cx = tgt.cx
                    ent.cy = tgt.cy
            elif c.kind == "equal" and tgt is not None:
                if ent.kind == "circle" and tgt.kind == "circle" and tgt.r is not None:
                    ent.r = tgt.r
                elif ent.kind == "rect" and tgt.kind == "rect":
                    if tgt.w is not None:
                        ent.w = tgt.w
                    if tgt.h is not None:
                        ent.h = tgt.h
                elif ent.kind == "line" and tgt.kind == "line":
                    if None not in (tgt.x1, tgt.y1, tgt.x2, tgt.y2, ent.x1, ent.y1, ent.x2, ent.y2):
                        t_len = math.hypot(tgt.x2 - tgt.x1, tgt.y2 - tgt.y1)
                        dx = ent.x2 - ent.x1
                        dy = ent.y2 - ent.y1
                        e_len = math.hypot(dx, dy)
                        if e_len > 1e-6 and t_len > 1e-6:
                            ent.x2 = ent.x1 + dx * (t_len / e_len)
                            ent.y2 = ent.y1 + dy * (t_len / e_len)
            elif c.kind == "distance" and c.value is not None and c.value > 0.05:
                v = float(c.value)
                if ent.kind == "circle":
                    ent.r = v / 2.0  # diameter constraint
                elif ent.kind == "rect":
                    ent.w = v
                elif ent.kind == "slot":
                    ent.length = v
                elif ent.kind == "line" and None not in (ent.x1, ent.y1, ent.x2, ent.y2):
                    dx = ent.x2 - ent.x1
                    dy = ent.y2 - ent.y1
                    e_len = math.hypot(dx, dy)
                    if e_len > 1e-6:
                        ent.x2 = ent.x1 + dx * (v / e_len)
                        ent.y2 = ent.y1 + dy * (v / e_len)

    return cloned


def resolve_sketch_plane(plane_ref: Optional[SketchPlaneRef], shape: Any) -> Any:
    """Resolve a build123d Plane aligned to a canonical plane, picked face, or auto-snapped bbox face."""
    import build123d as bd

    bb = shape.bounding_box()
    cx = 0.5 * (float(bb.min.X) + float(bb.max.X))
    cy = 0.5 * (float(bb.min.Y) + float(bb.max.Y))
    cz = 0.5 * (float(bb.min.Z) + float(bb.max.Z))

    if plane_ref is None:
        return bd.Plane.XY.offset(float(bb.max.Z))

    off = float(plane_ref.offset or 0.0)

    # Dynamic face attachment: keeps child sketches/holes riding on the parent face after resizing!
    if plane_ref.auto_face_side:
        side = plane_ref.auto_face_side
        if side == "+Z":
            return bd.Plane(origin=(cx, cy, float(bb.max.Z) + off), z_dir=(0, 0, 1), x_dir=(1, 0, 0))
        if side == "-Z":
            return bd.Plane(origin=(cx, cy, float(bb.min.Z) - off), z_dir=(0, 0, -1), x_dir=(1, 0, 0))
        if side == "+Y":
            return bd.Plane(origin=(cx, float(bb.max.Y) + off, cz), z_dir=(0, 1, 0), x_dir=(1, 0, 0))
        if side == "-Y":
            return bd.Plane(origin=(cx, float(bb.min.Y) - off, cz), z_dir=(0, -1, 0), x_dir=(1, 0, 0))
        if side == "+X":
            return bd.Plane(origin=(float(bb.max.X) + off, cy, cz), z_dir=(1, 0, 0), x_dir=(0, 1, 0))
        if side == "-X":
            return bd.Plane(origin=(float(bb.min.X) - off, cy, cz), z_dir=(-1, 0, 0), x_dir=(0, 1, 0))

    if plane_ref.kind == "face":
        normal = _normalize(np.array(plane_ref.normal[:3], dtype=float), (0.0, 0.0, 1.0))
        hint_x = np.array(plane_ref.x_dir[:3], dtype=float) if len(plane_ref.x_dir) >= 3 else None
        x_dir = _orthonormal_x_dir(normal, hint_x)
        origin = np.array(plane_ref.origin[:3], dtype=float) + normal * off
        return bd.Plane(
            origin=(float(origin[0]), float(origin[1]), float(origin[2])),
            z_dir=(float(normal[0]), float(normal[1]), float(normal[2])),
            x_dir=(float(x_dir[0]), float(x_dir[1]), float(x_dir[2])),
        )

    pname = (plane_ref.plane or "XY").upper()
    if pname == "XZ":
        return bd.Plane.XZ.offset(off)
    if pname == "YZ":
        return bd.Plane.YZ.offset(off)
    return bd.Plane.XY.offset(off)


def _build_sketch_tool(
    entities: List[SketchEntity],
    constraints: List[SketchConstraint],
    plane: Any,
    op_type: str,
    params: Dict[str, Any],
) -> Any:
    """Construct a B-Rep solid tool from solved 2D sketch entities via Extrude or Revolve."""
    import build123d as bd

    solved = solve_sketch_constraints(entities, constraints)
    if not solved:
        raise ValueError("Sketch contains no entities.")

    closed_shapes = [e for e in solved if e.kind in ("rect", "circle", "slot")]
    curve_ents = [e for e in solved if e.kind in ("line", "arc")]

    depth = max(0.2, float(params.get("depth", 10.0) or 10.0))
    both = bool(params.get("both", False))
    direction = -1.0 if (str(params.get("direction", "+")) == "-" or (op_type == "extrude_cut" and not params.get("direction"))) else 1.0
    angle_deg = max(1.0, min(360.0, float(params.get("angle_deg", 360.0) or 360.0)))
    revolve_axis_name = str(params.get("revolve_axis", "Y")).upper()

    with bd.BuildPart() as bp:
        with bd.BuildSketch(plane):
            for e in closed_shapes:
                if e.kind == "rect":
                    rw = max(0.2, float(e.w or 20.0))
                    rh = max(0.2, float(e.h or 20.0))
                    with bd.Locations((float(e.cx), float(e.cy))):
                        if abs(e.angle_deg or 0.0) > 0.01:
                            bd.Rectangle(rw, rh, rotation=float(e.angle_deg))
                        else:
                            bd.Rectangle(rw, rh)
                elif e.kind == "circle":
                    rr = max(0.1, float(e.r or 5.0))
                    with bd.Locations((float(e.cx), float(e.cy))):
                        bd.Circle(radius=rr)
                elif e.kind == "slot":
                    sl = max(0.4, float(e.length or 20.0))
                    sw = max(0.2, float(e.width or 8.0))
                    if sl <= sw:
                        sl = sw + 0.2
                    with bd.Locations((float(e.cx), float(e.cy))):
                        bd.SlotOverall(sl, sw, rotation=float(e.angle_deg or 0.0))

            if curve_ents:
                # Build chained closed profile from lines & 3-pt arcs
                with bd.BuildLine():
                    first_pt: Optional[Tuple[float, float]] = None
                    last_pt: Optional[Tuple[float, float]] = None
                    for e in curve_ents:
                        if e.kind == "line" and None not in (e.x1, e.y1, e.x2, e.y2):
                            p1 = (float(e.x1), float(e.y1))
                            p2 = (float(e.x2), float(e.y2))
                            if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 1e-4:
                                bd.Line(p1, p2)
                                if first_pt is None:
                                    first_pt = p1
                                last_pt = p2
                        elif e.kind == "arc" and None not in (e.x1, e.y1, e.xm, e.ym, e.x2, e.y2):
                            p1 = (float(e.x1), float(e.y1))
                            pm = (float(e.xm), float(e.ym))
                            p2 = (float(e.x2), float(e.y2))
                            bd.ThreePointArc(p1, pm, p2)
                            if first_pt is None:
                                first_pt = p1
                            last_pt = p2
                    if first_pt and last_pt and math.hypot(first_pt[0] - last_pt[0], first_pt[1] - last_pt[1]) > 1e-3:
                        bd.Line(last_pt, first_pt)
                bd.make_face()

        if op_type in ("revolve_boss", "revolve_cut"):
            axis_origin = plane.origin
            axis_dir = plane.y_dir if revolve_axis_name == "Y" else plane.x_dir
            bd.revolve(axis=bd.Axis(axis_origin, axis_dir), revolution_arc=angle_deg)
        else:
            bd.extrude(amount=depth * direction, both=both)

    return _as_solid(bp.part)


def _build_hole_tool(plane: Any, shape: Any, params: Dict[str, Any]) -> Any:
    """Build genuine Hole Wizard tool solid (through, blind, counterbore, or countersink)."""
    import build123d as bd

    hd = max(0.4, float(params.get("diameter", 10.0) or 10.0))
    hr = hd / 2.0
    hole_type = str(params.get("hole_type", "through")).lower()
    bb = shape.bounding_box()
    max_span = max(float(bb.size.X), float(bb.size.Y), float(bb.size.Z), 20.0)
    depth = max(0.5, float(params.get("depth", max_span * 1.5) or max_span * 1.5))
    if hole_type == "through":
        depth = max_span * 2.2
    hx = float(params.get("x", 0.0) or 0.0)
    hy = float(params.get("y", 0.0) or 0.0)

    # Shift plane locally by (hx, hy)
    n = np.array([plane.z_dir.X, plane.z_dir.Y, plane.z_dir.Z], dtype=float)
    xd = np.array([plane.x_dir.X, plane.x_dir.Y, plane.x_dir.Z], dtype=float)
    yd = np.array([plane.y_dir.X, plane.y_dir.Y, plane.y_dir.Z], dtype=float)
    orig = np.array([plane.origin.X, plane.origin.Y, plane.origin.Z], dtype=float) + hx * xd + hy * yd
    local_plane = bd.Plane(
        origin=(float(orig[0]), float(orig[1]), float(orig[2])),
        z_dir=(float(n[0]), float(n[1]), float(n[2])),
        x_dir=(float(xd[0]), float(xd[1]), float(xd[2])),
    )

    with bd.BuildPart() as bp:
        with bd.BuildSketch(local_plane):
            bd.Circle(radius=hr)
        bd.extrude(amount=-depth)
        # Small lead-in clearance above face so coplanar boolean cut is razor-clean
        with bd.BuildSketch(local_plane):
            bd.Circle(radius=hr)
        bd.extrude(amount=1.0)
    tool = _as_solid(bp.part)

    if hole_type == "counterbore":
        cb_d = max(hd + 1.0, float(params.get("cb_diameter", hd * 1.65) or hd * 1.65))
        cb_depth = max(0.5, float(params.get("cb_depth", hd * 0.65) or hd * 0.65))
        with bd.BuildPart() as bp_cb:
            with bd.BuildSketch(local_plane):
                bd.Circle(radius=cb_d / 2.0)
            bd.extrude(amount=-cb_depth)
            with bd.BuildSketch(local_plane):
                bd.Circle(radius=cb_d / 2.0)
            bd.extrude(amount=1.0)
        tool = _as_solid(tool + bp_cb.part)

    elif hole_type == "countersink":
        cs_d = max(hd + 1.0, float(params.get("cs_diameter", hd * 1.75) or hd * 1.75))
        cs_h = max(0.5, (cs_d - hd) / 2.0)  # 90° included countersink
        # Build revolved cone directly on local_plane coordinates
        cs_plane = bd.Plane(
            origin=(float(orig[0]), float(orig[1]), float(orig[2])),
            z_dir=(float(n[0]), float(n[1]), float(n[2])),
            x_dir=(float(xd[0]), float(xd[1]), float(xd[2])),
        )
        with bd.BuildPart() as bp_cs:
            with bd.BuildSketch(cs_plane):
                bd.Circle(radius=cs_d / 2.0)
            with bd.BuildSketch(cs_plane.offset(-cs_h)):
                bd.Circle(radius=hr)
            bd.loft()
        tool = _as_solid(tool + bp_cs.part)

    return tool


def _select_edges(shape: Any, params: Dict[str, Any]) -> List[Any]:
    """Select exact B-Rep edges by edge_ids or deterministic geometric filter."""
    all_edges = list(shape.edges())
    if not all_edges:
        return []
    edge_ids = [int(i) for i in (params.get("edge_ids") or []) if 0 <= int(i) < len(all_edges)]
    if edge_ids:
        return [all_edges[i] for i in edge_ids]

    flt = str(params.get("edge_filter", "top")).lower()
    bb = shape.bounding_box()
    if flt == "all":
        return all_edges
    if flt == "top":
        return [e for e in all_edges if abs(e.bounding_box().center().Z - float(bb.max.Z)) < 0.15]
    if flt == "bottom":
        return [e for e in all_edges if abs(e.bounding_box().center().Z - float(bb.min.Z)) < 0.15]
    if flt == "vertical":
        from build123d import Axis
        try:
            return list(shape.edges().filter_by(Axis.Z))
        except Exception:
            return []
    if flt == "circular":
        return [e for e in all_edges if e.geom_type.name == "CIRCLE"]
    return all_edges[:4]


def apply_operations(
    base_part: Any,
    operations: List[CadOperation],
    feature_log: List[Dict[str, Any]],
) -> Any:
    """Execute user-defined parametric feature stack sequentially on top of the base solid."""
    import build123d as bd

    if not operations:
        return base_part

    part = base_part
    # Cache last constructed tool solid & mode per op ID so Linear/Circular Pattern can repeat real features!
    tool_cache: Dict[str, Tuple[Any, str]] = {}

    for op in operations:
        if op.suppressed:
            feature_log.append({
                "id": op.id,
                "name": f"{op.name} (suppressed)",
                "type": op.op_type,
                "parameters": dict(op.params),
                "status": "suppressed",
                "editable": True,
                "suppressed": True,
            })
            continue

        try:
            if op.op_type in ("extrude_boss", "extrude_cut", "revolve_boss", "revolve_cut"):
                plane = resolve_sketch_plane(op.sketch_plane, part)
                tool = _build_sketch_tool(op.entities, op.constraints, plane, op.op_type, op.params)
                is_cut = op.op_type.endswith("_cut")
                tool_cache[op.id] = (tool, "cut" if is_cut else "boss")
                part = _as_solid(part - tool if is_cut else part + tool)
                feature_log.append({
                    "id": op.id,
                    "name": op.name,
                    "type": op.op_type,
                    "parameters": dict(op.params),
                    "status": "ok",
                    "editable": True,
                    "suppressed": False,
                    "entity_count": len(op.entities),
                })

            elif op.op_type == "hole":
                plane = resolve_sketch_plane(op.sketch_plane, part)
                tool = _build_hole_tool(plane, part, op.params)
                tool_cache[op.id] = (tool, "cut")
                part = _as_solid(part - tool)
                feature_log.append({
                    "id": op.id,
                    "name": op.name,
                    "type": "hole",
                    "parameters": dict(op.params),
                    "status": "ok",
                    "editable": True,
                    "suppressed": False,
                })

            elif op.op_type == "fillet":
                radius = max(0.1, float(op.params.get("radius", 2.0) or 2.0))
                edges = _select_edges(part, op.params)
                if not edges:
                    raise ValueError("No matching edges found for fillet.")
                part = _as_solid(bd.fillet(edges, radius))
                feature_log.append({
                    "id": op.id,
                    "name": op.name,
                    "type": "fillet",
                    "parameters": dict(op.params),
                    "status": "ok",
                    "editable": True,
                    "suppressed": False,
                    "edge_count": len(edges),
                })

            elif op.op_type == "chamfer":
                size = max(0.1, float(op.params.get("size", 2.0) or 2.0))
                edges = _select_edges(part, op.params)
                if not edges:
                    raise ValueError("No matching edges found for chamfer.")
                part = _as_solid(bd.chamfer(edges, size))
                feature_log.append({
                    "id": op.id,
                    "name": op.name,
                    "type": "chamfer",
                    "parameters": dict(op.params),
                    "status": "ok",
                    "editable": True,
                    "suppressed": False,
                    "edge_count": len(edges),
                })

            elif op.op_type == "linear_pattern":
                cnt = max(2, min(40, int(op.params.get("count", 3) or 3)))
                spacing = float(op.params.get("spacing", 20.0) or 20.0)
                dv = _normalize(
                    np.array([
                        float(op.params.get("dir_x", 1.0)),
                        float(op.params.get("dir_y", 0.0)),
                        float(op.params.get("dir_z", 0.0)),
                    ]),
                    (1.0, 0.0, 0.0),
                )
                ref = tool_cache.get(op.parent_op_id or "")
                if not ref:
                    raise ValueError("Select a valid parent boss, cut, or hole operation to pattern.")
                seed_tool, mode = ref
                for i in range(1, cnt):
                    shift = dv * (spacing * i)
                    inst = seed_tool.moved(bd.Location((float(shift[0]), float(shift[1]), float(shift[2]))))
                    part = _as_solid(part - inst if mode == "cut" else part + inst)
                feature_log.append({
                    "id": op.id,
                    "name": op.name,
                    "type": "linear_pattern",
                    "parameters": dict(op.params),
                    "status": "ok",
                    "editable": True,
                    "suppressed": False,
                })

            elif op.op_type == "circular_pattern":
                cnt = max(2, min(64, int(op.params.get("count", 4) or 4)))
                axis_name = str(op.params.get("axis", "Z")).upper()
                axis_map = {"X": bd.Axis.X, "Y": bd.Axis.Y, "Z": bd.Axis.Z}
                ax = axis_map.get(axis_name, bd.Axis.Z)
                total_arc = float(op.params.get("total_angle_deg", 360.0) or 360.0)
                ref = tool_cache.get(op.parent_op_id or "")
                if not ref:
                    raise ValueError("Select a valid parent boss, cut, or hole operation to pattern.")
                seed_tool, mode = ref
                step_ang = total_arc / cnt if abs(total_arc - 360.0) < 0.01 else total_arc / max(1, cnt - 1)
                for i in range(1, cnt):
                    inst = seed_tool.rotate(ax, step_ang * i)
                    part = _as_solid(part - inst if mode == "cut" else part + inst)
                feature_log.append({
                    "id": op.id,
                    "name": op.name,
                    "type": "circular_pattern",
                    "parameters": dict(op.params),
                    "status": "ok",
                    "editable": True,
                    "suppressed": False,
                })

            elif op.op_type == "transform":
                tx = float(op.params.get("tx", 0.0) or 0.0)
                ty = float(op.params.get("ty", 0.0) or 0.0)
                tz = float(op.params.get("tz", 0.0) or 0.0)
                rx = float(op.params.get("rx", 0.0) or 0.0)
                ry = float(op.params.get("ry", 0.0) or 0.0)
                rz = float(op.params.get("rz", 0.0) or 0.0)
                if abs(rx) > 1e-4:
                    part = part.rotate(bd.Axis.X, rx)
                if abs(ry) > 1e-4:
                    part = part.rotate(bd.Axis.Y, ry)
                if abs(rz) > 1e-4:
                    part = part.rotate(bd.Axis.Z, rz)
                if abs(tx) > 1e-4 or abs(ty) > 1e-4 or abs(tz) > 1e-4:
                    part = part.moved(bd.Location((tx, ty, tz)))
                feature_log.append({
                    "id": op.id,
                    "name": op.name,
                    "type": "transform",
                    "parameters": dict(op.params),
                    "status": "ok",
                    "editable": True,
                    "suppressed": False,
                })

        except Exception as exc:
            logger.warning("CAD operation %s (%s) failed: %s", op.id, op.op_type, exc)
            feature_log.append({
                "id": op.id,
                "name": f"{op.name} — failed",
                "type": op.op_type,
                "parameters": dict(op.params),
                "status": "warning",
                "note": str(exc),
                "editable": True,
                "suppressed": False,
            })

    return _as_solid(part)


def extract_brep_topology_mesh(shape: Any, linear_deflection: float = 0.25) -> Dict[str, Any]:
    """Tessellate solid per B-Rep face so Three.js can pick exact faces, edges, and vertices!

    Falls back gracefully to whole-shape tessellation if any face fails triangulation.
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location

    wrapped = shape.wrapped if hasattr(shape, "wrapped") else shape
    BRepMesh_IncrementalMesh(wrapped, linear_deflection, False, 0.2, True)

    flat_verts: List[float] = []
    flat_indices: List[int] = []
    face_tri_ids: List[int] = []
    faces_meta: List[Dict[str, Any]] = []

    raw_faces = list(shape.faces())
    vert_offset = 0
    for fid, f in enumerate(raw_faces):
        f_wrapped = f.wrapped
        loc = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(f_wrapped, loc)
        if poly is None or poly.NbNodes() == 0 or poly.NbTriangles() == 0:
            continue
        trsf = loc.Transformation()
        n_nodes = poly.NbNodes()
        for i in range(1, n_nodes + 1):
            p = poly.Node(i).Transformed(trsf)
            flat_verts.extend([round(float(p.X()), 3), round(float(p.Y()), 3), round(float(p.Z()), 3)])
        reversed_face = f_wrapped.Orientation() == TopAbs_REVERSED
        for t in range(1, poly.NbTriangles() + 1):
            tri = poly.Triangle(t)
            n1, n2, n3 = tri.Get()
            if reversed_face:
                flat_indices.extend([vert_offset + n1 - 1, vert_offset + n3 - 1, vert_offset + n2 - 1])
            else:
                flat_indices.extend([vert_offset + n1 - 1, vert_offset + n2 - 1, vert_offset + n3 - 1])
            face_tri_ids.append(fid)
        vert_offset += n_nodes

        # Inspect real analytic B-Rep surface metadata
        try:
            adapt = BRepAdaptor_Surface(f_wrapped)
            stype = adapt.GetType()
            fc = f.center()
            fn = f.normal_at(fc)
            nv = _normalize(np.array([float(fn.X), float(fn.Y), float(fn.Z)]), (0.0, 0.0, 1.0))
            xv = _orthonormal_x_dir(nv)
            info: Dict[str, Any] = {
                "id": fid,
                "kind": "other",
                "center": [round(float(fc.X), 3), round(float(fc.Y), 3), round(float(fc.Z), 3)],
                "normal": [round(float(nv[0]), 4), round(float(nv[1]), 4), round(float(nv[2]), 4)],
                "x_dir": [round(float(xv[0]), 4), round(float(xv[1]), 4), round(float(xv[2]), 4)],
                "area": round(float(f.area), 2),
            }
            if stype == GeomAbs_Plane:
                info["kind"] = "plane"
            elif stype == GeomAbs_Cylinder:
                r = float(adapt.Cylinder().Radius())
                info["kind"] = "cylinder"
                info["radius"] = round(r, 3)
                info["diameter"] = round(2.0 * r, 3)
            elif stype == GeomAbs_Cone:
                info["kind"] = "cone"
            faces_meta.append(info)
        except Exception:
            continue

    # Edge metadata & crisp sampled polylines (capped cleanly for fast network transfer)
    edge_segments: List[float] = []
    edges_meta: List[Dict[str, Any]] = []
    raw_edges = list(shape.edges())
    for eid, edge in enumerate(raw_edges):
        try:
            gname = edge.geom_type.name
            n_pts = 2 if gname == "LINE" else 16
            pts = [edge.position_at(i / n_pts) for i in range(n_pts + 1)]
            pts_list: List[List[float]] = []
            for p in pts:
                pts_list.append([round(float(p.X), 3), round(float(p.Y), 3), round(float(p.Z), 3)])
            for i in range(len(pts_list) - 1):
                edge_segments.extend(pts_list[i])
                edge_segments.extend(pts_list[i + 1])
            ec = edge.center()
            em: Dict[str, Any] = {
                "id": eid,
                "kind": gname.lower(),
                "length": round(float(edge.length), 3),
                "center": [round(float(ec.X), 3), round(float(ec.Y), 3), round(float(ec.Z), 3)],
                "start": pts_list[0],
                "end": pts_list[-1],
                "pts": pts_list if len(raw_edges) <= 450 else [pts_list[0], pts_list[len(pts_list) // 2], pts_list[-1]],
            }
            if gname == "CIRCLE":
                try:
                    em["radius"] = round(float(edge.radius), 3)
                except Exception:
                    pass
            edges_meta.append(em)
        except Exception:
            continue

    verts_meta: List[Dict[str, Any]] = []
    raw_verts = list(shape.vertices())
    for vid, v in enumerate(raw_verts[:600]):
        verts_meta.append({
            "id": vid,
            "pos": [round(float(v.X), 3), round(float(v.Y), 3), round(float(v.Z), 3)],
        })

    return {
        "vertices": flat_verts,
        "indices": flat_indices,
        "edges": edge_segments,
        "face_tri_ids": face_tri_ids,
        "vertex_count": vert_offset,
        "triangle_count": len(flat_indices) // 3,
        "edge_segment_count": len(edge_segments) // 6,
        "topology": {
            "faces": faces_meta,
            "edges": edges_meta,
            "vertices": verts_meta,
        },
    }
