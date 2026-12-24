import React, { useMemo, useState } from 'react';
import {
  Circle as CircleIcon,
  Minus,
  MousePointer2,
  Plus,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import type {
  CadOpType,
  CadOperation,
  SketchConstraint,
  SketchEntity,
  SketchPlaneRef,
} from '../types';

type DrawTool = 'select' | 'rect' | 'circle' | 'slot' | 'line';

interface Props {
  initialOp?: CadOperation | null;
  defaultOpType?: 'extrude_boss' | 'extrude_cut' | 'revolve_boss' | 'revolve_cut';
  defaultPlane?: SketchPlaneRef;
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

export const SketchEditorModal: React.FC<Props> = ({
  initialOp,
  defaultOpType = 'extrude_boss',
  defaultPlane,
  busy = false,
  onCancel,
  onSubmit,
}) => {
  const [name, setName] = useState(
    initialOp?.name || (defaultOpType === 'extrude_cut' ? 'Sketch Cut' : defaultOpType.startsWith('revolve') ? 'Sketch Revolve' : 'Sketch Extrude'),
  );
  const [opType, setOpType] = useState<CadOpType>(initialOp?.op_type || defaultOpType);
  const [planeRef, setPlaneRef] = useState<SketchPlaneRef>(initialOp?.sketch_plane || defaultPlane || DEFAULT_PLANE);
  const [tool, setTool] = useState<DrawTool>('rect');
  const [entities, setEntities] = useState<SketchEntity[]>(
    initialOp?.entities?.length
      ? initialOp.entities
      : [{ id: 'e_1', kind: 'rect', cx: 0, cy: 0, w: 30, h: 20 }],
  );
  const [constraints, setConstraints] = useState<SketchConstraint[]>(initialOp?.constraints || []);
  const [selectedId, setSelectedId] = useState<string | null>(entities[0]?.id || null);

  const [depth, setDepth] = useState(Number(initialOp?.params?.depth ?? 15));
  const [both, setBoth] = useState(Boolean(initialOp?.params?.both ?? false));
  const [direction, setDirection] = useState<'+' | '-'>(
    (initialOp?.params?.direction as '+' | '-') || (defaultOpType === 'extrude_cut' ? '-' : '+'),
  );
  const [angleDeg, setAngleDeg] = useState(Number(initialOp?.params?.angle_deg ?? 360));
  const [revolveAxis, setRevolveAxis] = useState<'X' | 'Y'>(
    (initialOp?.params?.revolve_axis as 'X' | 'Y') || 'Y',
  );

  // Canvas viewBox coordinates (mm centered at 0,0)
  const viewHalf = 70;
  const svgSize = 360;
  const toSvg = (x: number, y: number) => [
    ((x + viewHalf) / (2 * viewHalf)) * svgSize,
    ((viewHalf - y) / (2 * viewHalf)) * svgSize,
  ];
  const fromSvg = (sx: number, sy: number) => [
    Math.round(((sx / svgSize) * 2 * viewHalf - viewHalf) * 2) / 2,
    Math.round((viewHalf - (sy / svgSize) * 2 * viewHalf) * 2) / 2,
  ];

  const selectedEnt = useMemo(
    () => entities.find((e) => e.id === selectedId) || null,
    [entities, selectedId],
  );

  const addPrimitive = (kind: SketchEntity['kind'], cx = 0, cy = 0) => {
    const id = `e_${Date.now().toString(36).slice(-4)}_${entities.length + 1}`;
    const ent: SketchEntity =
      kind === 'circle'
        ? { id, kind: 'circle', cx, cy, r: 8 }
        : kind === 'slot'
        ? { id, kind: 'slot', cx, cy, length: 28, width: 10, angle_deg: 0 }
        : kind === 'line'
        ? { id, kind: 'line', cx: 0, cy: 0, x1: cx - 15, y1: cy, x2: cx + 15, y2: cy }
        : { id, kind: 'rect', cx, cy, w: 28, h: 18 };
    setEntities((prev) => [...prev, ent]);
    setSelectedId(id);
  };

  const updateEnt = (id: string, patch: Partial<SketchEntity>) => {
    setEntities((prev) => prev.map((e) => (e.id === id ? { ...e, ...patch } : e)));
  };

  const addConstraint = (kind: SketchConstraint['kind']) => {
    if (!selectedEnt) return;
    const cid = `c_${constraints.length + 1}_${Date.now().toString(36).slice(-3)}`;
    let targetId: string | undefined;
    if (kind === 'concentric' || kind === 'equal') {
      const other = entities.find((e) => e.id !== selectedEnt.id && e.kind === selectedEnt.kind);
      if (other) targetId = other.id;
    }
    setConstraints((prev) => [...prev, { id: cid, kind, entity_id: selectedEnt.id, target_id: targetId }]);
    // Immediate visual snap mirroring backend solver
    if (kind === 'horizontal' && selectedEnt.kind === 'line') {
      updateEnt(selectedEnt.id, { y2: selectedEnt.y1 });
    } else if (kind === 'vertical' && selectedEnt.kind === 'line') {
      updateEnt(selectedEnt.id, { x2: selectedEnt.x1 });
    } else if (kind === 'fix_center' && selectedEnt.kind !== 'line') {
      updateEnt(selectedEnt.id, { cx: 0, cy: 0 });
    } else if (kind === 'concentric' && targetId) {
      const tgt = entities.find((e) => e.id === targetId);
      if (tgt) updateEnt(selectedEnt.id, { cx: tgt.cx, cy: tgt.cy });
    } else if (kind === 'equal' && targetId) {
      const tgt = entities.find((e) => e.id === targetId);
      if (tgt?.kind === 'circle' && tgt.r) updateEnt(selectedEnt.id, { r: tgt.r });
      if (tgt?.kind === 'rect') updateEnt(selectedEnt.id, { w: tgt.w, h: tgt.h });
    }
  };

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (tool === 'select') return;
    const rect = e.currentTarget.getBoundingClientRect();
    const [mx, my] = fromSvg(e.clientX - rect.left, e.clientY - rect.top);
    addPrimitive(tool, mx, my);
    setTool('select');
  };

  const handleApply = () => {
    if (entities.length === 0) return;
    onSubmit({
      id: initialOp?.id || `op_${Date.now().toString(36)}`,
      name: name.trim() || 'Sketch Feature',
      op_type: opType,
      suppressed: initialOp?.suppressed ?? false,
      sketch_plane: planeRef,
      entities,
      constraints,
      params:
        opType === 'revolve_boss' || opType === 'revolve_cut'
          ? { angle_deg: angleDeg, revolve_axis: revolveAxis }
          : { depth, both, direction },
    });
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-4xl bg-surface border border-border rounded-xl shadow-2xl overflow-hidden flex flex-col max-h-[92vh]">
        {/* Header */}
        <div className="px-4 py-3 bg-navy border-b border-border flex items-center justify-between">
          <div className="flex items-center gap-3">
            <span className="text-sm font-semibold text-white">
              {initialOp ? 'Edit Parametric Sketch' : '2D Sketch & Feature Builder'}
            </span>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="bg-obsidian border border-border rounded px-2.5 py-1 text-xs text-white w-48"
            />
          </div>
          <button type="button" onClick={onCancel} className="text-slate-400 hover:text-white p-1">
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-4 grid grid-cols-1 md:grid-cols-12 gap-4">
          {/* Left: SVG Sketch Canvas */}
          <div className="md:col-span-6 space-y-2.5">
            <div className="flex flex-wrap items-center gap-1 bg-obsidian border border-border rounded-md p-1">
              {([
                { id: 'select', label: 'Select', icon: MousePointer2 },
                { id: 'rect', label: 'Rect', icon: Square },
                { id: 'circle', label: 'Circle', icon: CircleIcon },
                { id: 'slot', label: 'Slot', icon: Plus },
                { id: 'line', label: 'Line', icon: Minus },
              ] as const).map(({ id, label, icon: Icon }) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setTool(id)}
                  className={`px-2 py-1 text-[11px] rounded flex items-center gap-1 ${
                    tool === id ? 'bg-electric text-white' : 'text-slate-300 hover:bg-panel'
                  }`}
                >
                  <Icon className="w-3 h-3" /> {label}
                </button>
              ))}
            </div>

            <div className="rounded-lg border border-border bg-[#0b1220] p-2 flex flex-col items-center">
              <svg
                width={svgSize}
                height={svgSize}
                viewBox={`0 0 ${svgSize} ${svgSize}`}
                onClick={handleSvgClick}
                className={tool === 'select' ? 'cursor-default' : 'cursor-crosshair'}
              >
                {/* Minor 10mm grid */}
                {Array.from({ length: 15 }, (_, i) => -70 + i * 10).map((g) => {
                  const [x0, y0] = toSvg(g, -70);
                  const [x1, y1] = toSvg(g, 70);
                  const [hx0, hy0] = toSvg(-70, g);
                  const [hx1, hy1] = toSvg(70, g);
                  const isAxis = g === 0;
                  return (
                    <g key={g}>
                      <line x1={x0} y1={y0} x2={x1} y2={y1} stroke={isAxis ? '#ef444466' : '#1e293b'} strokeWidth={isAxis ? 1.2 : 0.7} />
                      <line x1={hx0} y1={hy0} x2={hx1} y2={hy1} stroke={isAxis ? '#22c55e66' : '#1e293b'} strokeWidth={isAxis ? 1.2 : 0.7} />
                    </g>
                  );
                })}

                {/* Sketch primitives */}
                {entities.map((e) => {
                  const sel = e.id === selectedId;
                  const stroke = sel ? '#f59e0b' : '#38bdf8';
                  const scale = svgSize / (2 * viewHalf);
                  if (e.kind === 'rect') {
                    const rw = (e.w || 20) * scale;
                    const rh = (e.h || 20) * scale;
                    const [sx, sy] = toSvg(e.cx, e.cy);
                    return (
                      <rect
                        key={e.id}
                        x={sx - rw / 2}
                        y={sy - rh / 2}
                        width={rw}
                        height={rh}
                        fill={sel ? '#f59e0b22' : '#38bdf822'}
                        stroke={stroke}
                        strokeWidth={sel ? 2.2 : 1.5}
                        onClick={(ev) => {
                          ev.stopPropagation();
                          setSelectedId(e.id);
                        }}
                      />
                    );
                  }
                  if (e.kind === 'circle') {
                    const [sx, sy] = toSvg(e.cx, e.cy);
                    return (
                      <circle
                        key={e.id}
                        cx={sx}
                        cy={sy}
                        r={(e.r || 8) * scale}
                        fill={sel ? '#f59e0b22' : '#38bdf822'}
                        stroke={stroke}
                        strokeWidth={sel ? 2.2 : 1.5}
                        onClick={(ev) => {
                          ev.stopPropagation();
                          setSelectedId(e.id);
                        }}
                      />
                    );
                  }
                  if (e.kind === 'slot') {
                    const rw = (e.length || 20) * scale;
                    const rh = (e.width || 8) * scale;
                    const [sx, sy] = toSvg(e.cx, e.cy);
                    return (
                      <rect
                        key={e.id}
                        x={sx - rw / 2}
                        y={sy - rh / 2}
                        width={rw}
                        height={rh}
                        rx={rh / 2}
                        ry={rh / 2}
                        fill={sel ? '#f59e0b22' : '#38bdf822'}
                        stroke={stroke}
                        strokeWidth={sel ? 2.2 : 1.5}
                        onClick={(ev) => {
                          ev.stopPropagation();
                          setSelectedId(e.id);
                        }}
                      />
                    );
                  }
                  if (e.kind === 'line') {
                    const [ax, ay] = toSvg(e.x1 ?? -10, e.y1 ?? 0);
                    const [bx, by] = toSvg(e.x2 ?? 10, e.y2 ?? 0);
                    return (
                      <line
                        key={e.id}
                        x1={ax}
                        y1={ay}
                        x2={bx}
                        y2={by}
                        stroke={stroke}
                        strokeWidth={sel ? 2.6 : 1.8}
                        onClick={(ev) => {
                          ev.stopPropagation();
                          setSelectedId(e.id);
                        }}
                      />
                    );
                  }
                  return null;
                })}
              </svg>
              <div className="w-full flex justify-between text-[10px] text-slate-500 mt-1 px-1 font-mono">
                <span>Grid: 10 mm · Range: ±{viewHalf} mm</span>
                <span>{tool === 'select' ? 'Click entity to edit' : `Click canvas to place ${tool}`}</span>
              </div>
            </div>
          </div>

          {/* Right: Plane, Dimensions, Constraints & Feature Params */}
          <div className="md:col-span-6 space-y-3 text-xs">
            {/* Plane / Face Reference */}
            <div className="p-3 rounded bg-obsidian border border-border space-y-2">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">Sketch Plane / Face Attachment</div>
              <div className="grid grid-cols-3 gap-2">
                <label>
                  <span className="text-[10px] text-slate-500 block mb-0.5">Snap Face</span>
                  <select
                    value={planeRef.auto_face_side || 'custom'}
                    onChange={(e) => {
                      const val = e.target.value;
                      if (val === 'custom') {
                        setPlaneRef({ ...planeRef, auto_face_side: null });
                      } else {
                        setPlaneRef({ ...planeRef, auto_face_side: val as SketchPlaneRef['auto_face_side'] });
                      }
                    }}
                    className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] text-white"
                  >
                    <option value="+Z">Top (+Z)</option>
                    <option value="-Z">Bottom (-Z)</option>
                    <option value="+Y">Front (+Y)</option>
                    <option value="-Y">Rear (-Y)</option>
                    <option value="+X">Right (+X)</option>
                    <option value="-X">Left (-X)</option>
                    <option value="custom">Base Plane / Picked Face</option>
                  </select>
                </label>
                <label>
                  <span className="text-[10px] text-slate-500 block mb-0.5">Plane</span>
                  <select
                    value={planeRef.plane}
                    disabled={Boolean(planeRef.auto_face_side)}
                    onChange={(e) => setPlaneRef({ ...planeRef, kind: 'plane', plane: e.target.value as 'XY' | 'XZ' | 'YZ' })}
                    className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] text-white disabled:opacity-40"
                  >
                    <option value="XY">XY</option>
                    <option value="XZ">XZ</option>
                    <option value="YZ">YZ</option>
                  </select>
                </label>
                <label>
                  <span className="text-[10px] text-slate-500 block mb-0.5">Offset (mm)</span>
                  <input
                    type="number"
                    step={1}
                    value={planeRef.offset}
                    onChange={(e) => setPlaneRef({ ...planeRef, offset: parseFloat(e.target.value) || 0 })}
                    className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] font-mono text-white"
                  />
                </label>
              </div>
              {planeRef.kind === 'face' && planeRef.face_id !== null && (
                <div className="text-[10px] text-sky-300 font-mono">
                  Attached to picked Face #{planeRef.face_id} (origin {planeRef.origin.map((v) => v.toFixed(1)).join(', ')})
                </div>
              )}
            </div>

            {/* Entities & Numeric Dimensions */}
            <div className="p-3 rounded bg-obsidian border border-border space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[10px] uppercase tracking-wider text-slate-400">
                  Entities ({entities.length})
                </span>
                <div className="flex gap-1">
                  <button type="button" onClick={() => addPrimitive('rect')} className="px-1.5 py-0.5 rounded bg-panel text-[10px] text-slate-200 hover:bg-border">+ Rect</button>
                  <button type="button" onClick={() => addPrimitive('circle')} className="px-1.5 py-0.5 rounded bg-panel text-[10px] text-slate-200 hover:bg-border">+ Circle</button>
                  <button type="button" onClick={() => addPrimitive('slot')} className="px-1.5 py-0.5 rounded bg-panel text-[10px] text-slate-200 hover:bg-border">+ Slot</button>
                </div>
              </div>

              <div className="flex flex-wrap gap-1">
                {entities.map((e) => (
                  <button
                    key={e.id}
                    type="button"
                    onClick={() => setSelectedId(e.id)}
                    className={`px-2 py-0.5 rounded text-[10px] font-mono border ${
                      e.id === selectedId
                        ? 'bg-amber-500/20 border-amber-500/50 text-amber-200'
                        : 'border-border text-slate-400 hover:text-white'
                    }`}
                  >
                    {e.kind} ({e.id})
                  </button>
                ))}
              </div>

              {selectedEnt && (
                <div className="pt-2 border-t border-border/60 space-y-2">
                  <div className="grid grid-cols-2 gap-2">
                    {selectedEnt.kind !== 'line' ? (
                      <>
                        <label>
                          <span className="text-[10px] text-slate-500">Center X (mm)</span>
                          <input type="number" step={1} value={selectedEnt.cx} onChange={(e) => updateEnt(selectedEnt.id, { cx: parseFloat(e.target.value) || 0 })} className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] font-mono text-white" />
                        </label>
                        <label>
                          <span className="text-[10px] text-slate-500">Center Y (mm)</span>
                          <input type="number" step={1} value={selectedEnt.cy} onChange={(e) => updateEnt(selectedEnt.id, { cy: parseFloat(e.target.value) || 0 })} className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] font-mono text-white" />
                        </label>
                      </>
                    ) : (
                      <>
                        <label>
                          <span className="text-[10px] text-slate-500">X1 / Y1</span>
                          <div className="flex gap-1">
                            <input type="number" value={selectedEnt.x1 ?? 0} onChange={(e) => updateEnt(selectedEnt.id, { x1: parseFloat(e.target.value) || 0 })} className="w-1/2 bg-surface border border-border rounded px-1.5 py-1 text-[11px] font-mono text-white" />
                            <input type="number" value={selectedEnt.y1 ?? 0} onChange={(e) => updateEnt(selectedEnt.id, { y1: parseFloat(e.target.value) || 0 })} className="w-1/2 bg-surface border border-border rounded px-1.5 py-1 text-[11px] font-mono text-white" />
                          </div>
                        </label>
                        <label>
                          <span className="text-[10px] text-slate-500">X2 / Y2</span>
                          <div className="flex gap-1">
                            <input type="number" value={selectedEnt.x2 ?? 0} onChange={(e) => updateEnt(selectedEnt.id, { x2: parseFloat(e.target.value) || 0 })} className="w-1/2 bg-surface border border-border rounded px-1.5 py-1 text-[11px] font-mono text-white" />
                            <input type="number" value={selectedEnt.y2 ?? 0} onChange={(e) => updateEnt(selectedEnt.id, { y2: parseFloat(e.target.value) || 0 })} className="w-1/2 bg-surface border border-border rounded px-1.5 py-1 text-[11px] font-mono text-white" />
                          </div>
                        </label>
                      </>
                    )}
                    {selectedEnt.kind === 'rect' && (
                      <>
                        <label>
                          <span className="text-[10px] text-slate-500">Width (mm)</span>
                          <input type="number" min={0.5} step={1} value={selectedEnt.w ?? 20} onChange={(e) => updateEnt(selectedEnt.id, { w: parseFloat(e.target.value) || 1 })} className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] font-mono text-white" />
                        </label>
                        <label>
                          <span className="text-[10px] text-slate-500">Height (mm)</span>
                          <input type="number" min={0.5} step={1} value={selectedEnt.h ?? 20} onChange={(e) => updateEnt(selectedEnt.id, { h: parseFloat(e.target.value) || 1 })} className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] font-mono text-white" />
                        </label>
                      </>
                    )}
                    {selectedEnt.kind === 'circle' && (
                      <label className="col-span-2">
                        <span className="text-[10px] text-slate-500">Radius (mm) · Ø={((selectedEnt.r ?? 8) * 2).toFixed(1)}</span>
                        <input type="number" min={0.2} step={0.5} value={selectedEnt.r ?? 8} onChange={(e) => updateEnt(selectedEnt.id, { r: parseFloat(e.target.value) || 1 })} className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] font-mono text-white" />
                      </label>
                    )}
                    {selectedEnt.kind === 'slot' && (
                      <>
                        <label>
                          <span className="text-[10px] text-slate-500">Length (mm)</span>
                          <input type="number" min={1} value={selectedEnt.length ?? 20} onChange={(e) => updateEnt(selectedEnt.id, { length: parseFloat(e.target.value) || 2 })} className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] font-mono text-white" />
                        </label>
                        <label>
                          <span className="text-[10px] text-slate-500">Width (mm)</span>
                          <input type="number" min={0.5} value={selectedEnt.width ?? 8} onChange={(e) => updateEnt(selectedEnt.id, { width: parseFloat(e.target.value) || 1 })} className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] font-mono text-white" />
                        </label>
                      </>
                    )}
                  </div>

                  {/* Constraints */}
                  <div className="flex flex-wrap items-center justify-between gap-1 pt-1">
                    <div className="flex flex-wrap gap-1">
                      <button type="button" onClick={() => addConstraint('fix_center')} className="px-1.5 py-0.5 rounded border border-border text-[10px] text-slate-300 hover:bg-panel">Center 0,0</button>
                      <button type="button" onClick={() => addConstraint('horizontal')} className="px-1.5 py-0.5 rounded border border-border text-[10px] text-slate-300 hover:bg-panel">Horiz</button>
                      <button type="button" onClick={() => addConstraint('vertical')} className="px-1.5 py-0.5 rounded border border-border text-[10px] text-slate-300 hover:bg-panel">Vert</button>
                      <button type="button" onClick={() => addConstraint('equal')} className="px-1.5 py-0.5 rounded border border-border text-[10px] text-slate-300 hover:bg-panel">Equal</button>
                      <button type="button" onClick={() => addConstraint('concentric')} className="px-1.5 py-0.5 rounded border border-border text-[10px] text-slate-300 hover:bg-panel">Concentric</button>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        setEntities((prev) => prev.filter((x) => x.id !== selectedEnt.id));
                        setSelectedId(null);
                      }}
                      className="text-red-400 hover:text-red-300 p-1"
                      title="Delete Entity"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* 3D Feature Operation */}
            <div className="p-3 rounded bg-obsidian border border-border space-y-2">
              <div className="text-[10px] uppercase tracking-wider text-slate-400">3D Feature Operation</div>
              <div className="grid grid-cols-2 gap-2">
                <label>
                  <span className="text-[10px] text-slate-500">Operation</span>
                  <select
                    value={opType}
                    onChange={(e) => {
                      const nt = e.target.value as CadOpType;
                      setOpType(nt);
                      if (nt === 'extrude_cut') setDirection('-');
                      if (nt === 'extrude_boss') setDirection('+');
                    }}
                    className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] text-white"
                  >
                    <option value="extrude_boss">Extrude Boss (Add)</option>
                    <option value="extrude_cut">Extrude Cut (Subtract)</option>
                    <option value="revolve_boss">Revolve Boss (Add)</option>
                    <option value="revolve_cut">Revolve Cut (Subtract)</option>
                  </select>
                </label>

                {opType === 'revolve_boss' || opType === 'revolve_cut' ? (
                  <>
                    <label>
                      <span className="text-[10px] text-slate-500">Angle (deg)</span>
                      <input type="number" min={1} max={360} value={angleDeg} onChange={(e) => setAngleDeg(parseFloat(e.target.value) || 360)} className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] font-mono text-white" />
                    </label>
                    <label>
                      <span className="text-[10px] text-slate-500">Revolve Axis</span>
                      <select value={revolveAxis} onChange={(e) => setRevolveAxis(e.target.value as 'X' | 'Y')} className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] text-white">
                        <option value="Y">Local Y Axis</option>
                        <option value="X">Local X Axis</option>
                      </select>
                    </label>
                  </>
                ) : (
                  <>
                    <label>
                      <span className="text-[10px] text-slate-500">Depth (mm)</span>
                      <input type="number" min={0.5} step={1} value={depth} onChange={(e) => setDepth(parseFloat(e.target.value) || 10)} className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] font-mono text-white" />
                    </label>
                    <label>
                      <span className="text-[10px] text-slate-500">Direction</span>
                      <select value={direction} onChange={(e) => setDirection(e.target.value as '+' | '-')} className="w-full bg-surface border border-border rounded px-2 py-1 text-[11px] text-white">
                        <option value="+">+ Normal (Outward)</option>
                        <option value="-">- Normal (Into Part)</option>
                      </select>
                    </label>
                    <label className="flex items-center gap-1.5 text-[11px] text-slate-300 mt-4 cursor-pointer">
                      <input type="checkbox" checked={both} onChange={(e) => setBoth(e.target.checked)} />
                      Mid-plane (Symmetric)
                    </label>
                  </>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="px-4 py-3 bg-navy border-t border-border flex justify-end gap-2">
          <button type="button" onClick={onCancel} className="px-3 py-1.5 rounded border border-border text-xs text-slate-300 hover:bg-panel">
            Cancel
          </button>
          <button
            type="button"
            disabled={busy || entities.length === 0}
            onClick={handleApply}
            className="px-4 py-1.5 rounded bg-electric hover:bg-electric-hover disabled:opacity-50 text-white text-xs font-semibold"
          >
            {busy ? 'Rebuilding Solid...' : initialOp ? 'Update Feature' : 'Apply Feature'}
          </button>
        </div>
      </div>
    </div>
  );
};
