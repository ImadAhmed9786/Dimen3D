import React, { useState } from 'react';
import { X } from 'lucide-react';
import type { CadOperation, SketchPlaneRef } from '../types';

export type QuickOpKind =
  | 'hole'
  | 'fillet'
  | 'chamfer'
  | 'linear_pattern'
  | 'circular_pattern'
  | 'transform';

interface Props {
  kind: QuickOpKind;
  initialOp?: CadOperation | null;
  defaultPlane?: SketchPlaneRef;
  selectedEdgeIds?: number[];
  parentCandidates: CadOperation[];
  busy?: boolean;
  onCancel: () => void;
  onSubmit: (op: CadOperation) => void;
}

const DEFAULT_PLANE: SketchPlaneRef = {
  kind: 'plane',
  plane: 'XY',
  offset: 0,
  auto_face_side: '+Z',
  origin: [0, 0, 0],
  normal: [0, 0, 1],
  x_dir: [1, 0, 0],
};

const TITLES: Record<QuickOpKind, string> = {
  hole: 'Hole Wizard (B-Rep Cut)',
  fillet: 'Fillet Edges',
  chamfer: 'Chamfer Edges',
  linear_pattern: 'Linear Feature Pattern',
  circular_pattern: 'Circular Feature Pattern',
  transform: 'Move / Rotate Body',
};

export const FeatureOpModal: React.FC<Props> = ({
  kind,
  initialOp,
  defaultPlane,
  selectedEdgeIds = [],
  parentCandidates,
  busy = false,
  onCancel,
  onSubmit,
}) => {
  const p0 = initialOp?.params || {};
  const [name, setName] = useState(initialOp?.name || TITLES[kind].split(' (')[0]);
  const [planeRef, setPlaneRef] = useState<SketchPlaneRef>(initialOp?.sketch_plane || defaultPlane || DEFAULT_PLANE);

  // Hole params
  const [holeType, setHoleType] = useState(String(p0.hole_type || 'through'));
  const [diameter, setDiameter] = useState(Number(p0.diameter ?? 10));
  const [depth, setDepth] = useState(Number(p0.depth ?? 15));
  const [hx, setHx] = useState(Number(p0.x ?? 0));
  const [hy, setHy] = useState(Number(p0.y ?? 0));
  const [cbDiameter, setCbDiameter] = useState(Number(p0.cb_diameter ?? 16));
  const [cbDepth, setCbDepth] = useState(Number(p0.cb_depth ?? 6));
  const [csDiameter, setCsDiameter] = useState(Number(p0.cs_diameter ?? 18));

  // Fillet / Chamfer params
  const [radius, setRadius] = useState(Number(p0.radius ?? 2));
  const [size, setSize] = useState(Number(p0.size ?? 2));
  const [edgeFilter, setEdgeFilter] = useState(
    String(p0.edge_filter || (selectedEdgeIds.length > 0 ? 'selected' : 'top')),
  );

  // Pattern params
  const [parentOpId, setParentOpId] = useState(
    initialOp?.parent_op_id || parentCandidates[parentCandidates.length - 1]?.id || '',
  );
  const [count, setCount] = useState(Number(p0.count ?? 4));
  const [spacing, setSpacing] = useState(Number(p0.spacing ?? 20));
  const [dirX, setDirX] = useState(Number(p0.dir_x ?? 1));
  const [dirY, setDirY] = useState(Number(p0.dir_y ?? 0));
  const [dirZ, setDirZ] = useState(Number(p0.dir_z ?? 0));
  const [axis, setAxis] = useState(String(p0.axis || 'Z'));
  const [totalAngle, setTotalAngle] = useState(Number(p0.total_angle_deg ?? 360));

  // Transform params
  const [tx, setTx] = useState(Number(p0.tx ?? 0));
  const [ty, setTy] = useState(Number(p0.ty ?? 0));
  const [tz, setTz] = useState(Number(p0.tz ?? 0));
  const [rx, setRx] = useState(Number(p0.rx ?? 0));
  const [ry, setRy] = useState(Number(p0.ry ?? 0));
  const [rz, setRz] = useState(Number(p0.rz ?? 0));

  const handleApply = () => {
    const id = initialOp?.id || `op_${Date.now().toString(36)}`;
    let params: Record<string, unknown> = {};
    let opPlane: SketchPlaneRef | null = null;
    let pOpId: string | null = null;

    if (kind === 'hole') {
      opPlane = planeRef;
      params = {
        hole_type: holeType,
        diameter,
        depth,
        x: hx,
        y: hy,
        cb_diameter: cbDiameter,
        cb_depth: cbDepth,
        cs_diameter: csDiameter,
      };
    } else if (kind === 'fillet') {
      params = {
        radius,
        edge_filter: edgeFilter,
        edge_ids: edgeFilter === 'selected' ? selectedEdgeIds : [],
      };
    } else if (kind === 'chamfer') {
      params = {
        size,
        edge_filter: edgeFilter,
        edge_ids: edgeFilter === 'selected' ? selectedEdgeIds : [],
      };
    } else if (kind === 'linear_pattern') {
      pOpId = parentOpId;
      params = { count, spacing, dir_x: dirX, dir_y: dirY, dir_z: dirZ };
    } else if (kind === 'circular_pattern') {
      pOpId = parentOpId;
      params = { count, axis, total_angle_deg: totalAngle };
    } else if (kind === 'transform') {
      params = { tx, ty, tz, rx, ry, rz };
    }

    onSubmit({
      id,
      name: name.trim() || TITLES[kind],
      op_type: kind,
      suppressed: initialOp?.suppressed ?? false,
      sketch_plane: opPlane,
      parent_op_id: pOpId,
      entities: [],
      constraints: [],
      params,
    });
  };

  const numCls = 'w-full bg-obsidian border border-border rounded px-2.5 py-1.5 text-xs font-mono text-white';

  return (
    <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-md bg-surface border border-border rounded-xl shadow-2xl overflow-hidden">
        <div className="px-4 py-3 bg-navy border-b border-border flex items-center justify-between">
          <span className="text-sm font-semibold text-white">{TITLES[kind]}</span>
          <button type="button" onClick={onCancel} className="text-slate-400 hover:text-white p-1">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-3 text-xs">
          <label className="block">
            <span className="text-[11px] text-slate-400 block mb-1">Feature Name</span>
            <input type="text" value={name} onChange={(e) => setName(e.target.value)} className="w-full bg-obsidian border border-border rounded px-2.5 py-1.5 text-xs text-white" />
          </label>

          {kind === 'hole' && (
            <>
              <div className="grid grid-cols-2 gap-2.5">
                <label>
                  <span className="text-[11px] text-slate-400 block mb-1">Hole Type</span>
                  <select value={holeType} onChange={(e) => setHoleType(e.target.value)} className={numCls}>
                    <option value="through">Through All</option>
                    <option value="blind">Blind Depth</option>
                    <option value="counterbore">Counterbore</option>
                    <option value="countersink">Countersink (90°)</option>
                  </select>
                </label>
                <label>
                  <span className="text-[11px] text-slate-400 block mb-1">Attach Face</span>
                  <select
                    value={planeRef.auto_face_side || 'custom'}
                    onChange={(e) => setPlaneRef({ ...planeRef, auto_face_side: e.target.value === 'custom' ? null : (e.target.value as SketchPlaneRef['auto_face_side']) })}
                    className={numCls}
                  >
                    <option value="+Z">Top (+Z)</option>
                    <option value="-Z">Bottom (-Z)</option>
                    <option value="+Y">Front (+Y)</option>
                    <option value="-Y">Rear (-Y)</option>
                    <option value="+X">Right (+X)</option>
                    <option value="-X">Left (-X)</option>
                    <option value="custom">Picked Face</option>
                  </select>
                </label>
                <label>
                  <span className="text-[11px] text-slate-400 block mb-1">Diameter Ø (mm)</span>
                  <input type="number" min={0.5} step={0.5} value={diameter} onChange={(e) => setDiameter(parseFloat(e.target.value) || 1)} className={numCls} />
                </label>
                {holeType !== 'through' && (
                  <label>
                    <span className="text-[11px] text-slate-400 block mb-1">Depth (mm)</span>
                    <input type="number" min={0.5} step={0.5} value={depth} onChange={(e) => setDepth(parseFloat(e.target.value) || 1)} className={numCls} />
                  </label>
                )}
                <label>
                  <span className="text-[11px] text-slate-400 block mb-1">Local X (mm)</span>
                  <input type="number" step={1} value={hx} onChange={(e) => setHx(parseFloat(e.target.value) || 0)} className={numCls} />
                </label>
                <label>
                  <span className="text-[11px] text-slate-400 block mb-1">Local Y (mm)</span>
                  <input type="number" step={1} value={hy} onChange={(e) => setHy(parseFloat(e.target.value) || 0)} className={numCls} />
                </label>
                {holeType === 'counterbore' && (
                  <>
                    <label>
                      <span className="text-[11px] text-slate-400 block mb-1">CBore Ø (mm)</span>
                      <input type="number" min={1} value={cbDiameter} onChange={(e) => setCbDiameter(parseFloat(e.target.value) || 1)} className={numCls} />
                    </label>
                    <label>
                      <span className="text-[11px] text-slate-400 block mb-1">CBore Depth</span>
                      <input type="number" min={0.5} value={cbDepth} onChange={(e) => setCbDepth(parseFloat(e.target.value) || 1)} className={numCls} />
                    </label>
                  </>
                )}
                {holeType === 'countersink' && (
                  <label className="col-span-2">
                    <span className="text-[11px] text-slate-400 block mb-1">CSink Outer Ø (mm)</span>
                    <input type="number" min={1} value={csDiameter} onChange={(e) => setCsDiameter(parseFloat(e.target.value) || 1)} className={numCls} />
                  </label>
                )}
              </div>
            </>
          )}

          {(kind === 'fillet' || kind === 'chamfer') && (
            <div className="grid grid-cols-2 gap-2.5">
              <label>
                <span className="text-[11px] text-slate-400 block mb-1">
                  {kind === 'fillet' ? 'Radius (mm)' : 'Chamfer Size (mm)'}
                </span>
                <input
                  type="number"
                  min={0.1}
                  step={0.5}
                  value={kind === 'fillet' ? radius : size}
                  onChange={(e) => (kind === 'fillet' ? setRadius : setSize)(parseFloat(e.target.value) || 0.5)}
                  className={numCls}
                />
              </label>
              <label>
                <span className="text-[11px] text-slate-400 block mb-1">Edge Selection</span>
                <select value={edgeFilter} onChange={(e) => setEdgeFilter(e.target.value)} className={numCls}>
                  {selectedEdgeIds.length > 0 && <option value="selected">Picked ({selectedEdgeIds.length} edges)</option>}
                  <option value="top">Top Edges</option>
                  <option value="bottom">Bottom Edges</option>
                  <option value="vertical">Vertical (Z) Edges</option>
                  <option value="circular">Circular Edges</option>
                  <option value="all">All Edges</option>
                </select>
              </label>
            </div>
          )}

          {(kind === 'linear_pattern' || kind === 'circular_pattern') && (
            <div className="space-y-2.5">
              <label className="block">
                <span className="text-[11px] text-slate-400 block mb-1">Feature to Pattern</span>
                <select value={parentOpId} onChange={(e) => setParentOpId(e.target.value)} className={numCls}>
                  {parentCandidates.length === 0 && <option value="">No boss/cut/hole feature yet</option>}
                  {parentCandidates.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name} ({c.op_type})
                    </option>
                  ))}
                </select>
              </label>
              <div className="grid grid-cols-2 gap-2.5">
                <label>
                  <span className="text-[11px] text-slate-400 block mb-1">Instance Count</span>
                  <input type="number" min={2} max={40} value={count} onChange={(e) => setCount(Math.max(2, Math.round(parseFloat(e.target.value) || 2)))} className={numCls} />
                </label>
                {kind === 'linear_pattern' ? (
                  <>
                    <label>
                      <span className="text-[11px] text-slate-400 block mb-1">Spacing (mm)</span>
                      <input type="number" step={1} value={spacing} onChange={(e) => setSpacing(parseFloat(e.target.value) || 10)} className={numCls} />
                    </label>
                    <label className="col-span-2">
                      <span className="text-[11px] text-slate-400 block mb-1">Direction Vector (X, Y, Z)</span>
                      <div className="grid grid-cols-3 gap-1.5">
                        <input type="number" step={0.1} value={dirX} onChange={(e) => setDirX(parseFloat(e.target.value) || 0)} className={numCls} />
                        <input type="number" step={0.1} value={dirY} onChange={(e) => setDirY(parseFloat(e.target.value) || 0)} className={numCls} />
                        <input type="number" step={0.1} value={dirZ} onChange={(e) => setDirZ(parseFloat(e.target.value) || 0)} className={numCls} />
                      </div>
                    </label>
                  </>
                ) : (
                  <>
                    <label>
                      <span className="text-[11px] text-slate-400 block mb-1">Axis</span>
                      <select value={axis} onChange={(e) => setAxis(e.target.value)} className={numCls}>
                        <option value="Z">Z Axis</option>
                        <option value="Y">Y Axis</option>
                        <option value="X">X Axis</option>
                      </select>
                    </label>
                    <label className="col-span-2">
                      <span className="text-[11px] text-slate-400 block mb-1">Total Angle (deg)</span>
                      <input type="number" min={10} max={360} value={totalAngle} onChange={(e) => setTotalAngle(parseFloat(e.target.value) || 360)} className={numCls} />
                    </label>
                  </>
                )}
              </div>
            </div>
          )}

          {kind === 'transform' && (
            <div className="grid grid-cols-3 gap-2">
              <label><span className="text-[10px] text-slate-500">Move X</span><input type="number" value={tx} onChange={(e) => setTx(parseFloat(e.target.value) || 0)} className={numCls} /></label>
              <label><span className="text-[10px] text-slate-500">Move Y</span><input type="number" value={ty} onChange={(e) => setTy(parseFloat(e.target.value) || 0)} className={numCls} /></label>
              <label><span className="text-[10px] text-slate-500">Move Z</span><input type="number" value={tz} onChange={(e) => setTz(parseFloat(e.target.value) || 0)} className={numCls} /></label>
              <label><span className="text-[10px] text-slate-500">Rot X°</span><input type="number" value={rx} onChange={(e) => setRx(parseFloat(e.target.value) || 0)} className={numCls} /></label>
              <label><span className="text-[10px] text-slate-500">Rot Y°</span><input type="number" value={ry} onChange={(e) => setRy(parseFloat(e.target.value) || 0)} className={numCls} /></label>
              <label><span className="text-[10px] text-slate-500">Rot Z°</span><input type="number" value={rz} onChange={(e) => setRz(parseFloat(e.target.value) || 0)} className={numCls} /></label>
            </div>
          )}
        </div>

        <div className="px-4 py-3 bg-navy border-t border-border flex justify-end gap-2">
          <button type="button" onClick={onCancel} className="px-3 py-1.5 rounded border border-border text-xs text-slate-300 hover:bg-panel">
            Cancel
          </button>
          <button
            type="button"
            disabled={busy || ((kind === 'linear_pattern' || kind === 'circular_pattern') && !parentOpId)}
            onClick={handleApply}
            className="px-4 py-1.5 rounded bg-electric hover:bg-electric-hover disabled:opacity-50 text-white text-xs font-semibold"
          >
            {busy ? 'Rebuilding...' : initialOp ? 'Update Feature' : 'Apply Feature'}
          </button>
        </div>
      </div>
    </div>
  );
};
