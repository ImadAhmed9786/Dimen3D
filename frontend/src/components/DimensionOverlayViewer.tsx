import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  GitBranch,
  HelpCircle,
  Link2,
  RefreshCw,
  X,
  XCircle,
} from 'lucide-react';
import type { DimensionOverlay, OverlayAnnotation } from '../types';

type FilterMode = 'all' | 'explicit' | 'inferred' | 'needs_input';

const DIM_KINDS = [
  'diameter',
  'inner_diameter',
  'outer_diameter',
  'radius',
  'fillet_radius',
  'length',
  'width',
  'height',
  'thickness',
  'slot_width',
  'slot_length',
  'pocket_depth',
  'hole_depth',
  'chamfer',
  'thread',
  'angle',
  'unknown',
];

const ORIGIN_STYLE: Record<
  OverlayAnnotation['origin_status'],
  { label: string; stroke: string; fill: string; badge: string; dash?: string }
> = {
  explicit: {
    label: 'Explicit',
    stroke: '#10b981',
    fill: 'rgba(16,185,129,0.14)',
    badge: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40',
  },
  user_supplied: {
    label: 'User Confirmed',
    stroke: '#22c55e',
    fill: 'rgba(34,197,94,0.16)',
    badge: 'bg-emerald-500/25 text-emerald-200 border-emerald-400/50',
  },
  inferred: {
    label: 'Inferred',
    stroke: '#38bdf8',
    fill: 'rgba(56,189,248,0.14)',
    badge: 'bg-sky-500/20 text-sky-300 border-sky-500/40',
    dash: '6 3',
  },
  assumed: {
    label: 'Assumed',
    stroke: '#f59e0b',
    fill: 'rgba(245,158,11,0.16)',
    badge: 'bg-amber-500/20 text-amber-300 border-amber-500/40',
    dash: '4 3',
  },
  needs_input: {
    label: 'NEEDS INPUT',
    stroke: '#f43f5e',
    fill: 'rgba(244,63,94,0.20)',
    badge: 'bg-rose-500/25 text-rose-200 border-rose-500/50',
  },
};

interface Props {
  previewUrl: string;
  filename: string;
  overlay: DimensionOverlay;
  busy?: boolean;
  onUpdateAnnotation: (payload: {
    annotation_id: string;
    action: 'update' | 'confirm' | 'reject_inference' | 'add_missing';
    value?: number;
    unit?: 'mm' | 'in' | 'deg';
    kind?: string;
    feature_id?: string | null;
    raw_text?: string;
    rebuild_solid?: boolean;
  }) => Promise<void>;
}

export const DimensionOverlayViewer: React.FC<Props> = ({
  previewUrl,
  filename,
  overlay,
  busy = false,
  onUpdateAnnotation,
}) => {
  const [filter, setFilter] = useState<FilterMode>('all');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [editVal, setEditVal] = useState<string>('');
  const [editKind, setEditKind] = useState<string>('diameter');
  const [editUnit, setEditUnit] = useState<'mm' | 'in' | 'deg'>('mm');
  const [editFeat, setEditFeat] = useState<string>('');
  const [missingVals, setMissingVals] = useState<Record<string, string>>({});

  const imgW = overlay.image_width_px || 1000;
  const imgH = overlay.image_height_px || 700;

  const visibleAnns = useMemo(() => {
    return overlay.annotations.filter((a) => {
      if (filter === 'all') return true;
      if (filter === 'explicit') return a.origin_status === 'explicit' || a.origin_status === 'user_supplied';
      if (filter === 'inferred') return a.origin_status === 'inferred';
      return a.needs_input || a.origin_status === 'needs_input';
    });
  }, [overlay.annotations, filter]);

  const selectedAnn = useMemo(
    () => overlay.annotations.find((a) => a.id === selectedId) || null,
    [overlay.annotations, selectedId],
  );

  const openInspector = (a: OverlayAnnotation) => {
    setSelectedId(a.id);
    setEditVal(a.value !== null && a.value !== undefined ? String(a.value) : '');
    setEditKind(a.kind || 'diameter');
    setEditUnit((a.unit as 'mm' | 'in' | 'deg') || 'mm');
    setEditFeat(a.feature_id || '');
  };

  const handleSave = async () => {
    if (!selectedAnn) return;
    const num = parseFloat(editVal);
    if (!Number.isFinite(num) || num <= 0) return;
    await onUpdateAnnotation({
      annotation_id: selectedAnn.id,
      action: 'update',
      value: num,
      unit: editUnit,
      kind: editKind,
      feature_id: editFeat || null,
      raw_text: selectedAnn.raw_text,
      rebuild_solid: true,
    });
  };

  return (
    <div className="space-y-3 text-xs">
      {/* Filter chips + Summary Counts */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          {([
            { k: 'all', lbl: `All (${overlay.summary.total})` },
            { k: 'explicit', lbl: `Explicit (${overlay.summary.explicit + overlay.summary.user_supplied})` },
            { k: 'inferred', lbl: `Inferred (${overlay.summary.inferred})` },
            { k: 'needs_input', lbl: `Needs Input (${overlay.summary.needs_input})` },
          ] as const).map(({ k, lbl }) => (
            <button
              key={k}
              type="button"
              onClick={() => setFilter(k)}
              className={`px-2 py-1 rounded text-[10px] font-medium border transition-colors ${
                filter === k
                  ? 'bg-electric/20 border-electric text-white'
                  : 'bg-obsidian border-border text-slate-400 hover:text-slate-200'
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2 text-[10px] text-slate-400">
          <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-emerald-400" /> Explicit</span>
          <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-sky-400" /> Inferred</span>
          <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-rose-400" /> Needs Input</span>
        </div>
      </div>

      {/* Conflicts Banner */}
      {overlay.conflicts.length > 0 && (
        <div className="p-2.5 rounded border border-red-500/40 bg-red-500/10 space-y-1">
          <div className="text-[11px] font-semibold text-red-300 flex items-center gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5" />
            {overlay.conflicts.length} Conflicting Dimension Callout(s) Detected
          </div>
          {overlay.conflicts.map((cf, i) => (
            <div key={i} className="text-[11px] text-red-200/90">• {cf.message}</div>
          ))}
        </div>
      )}

      {/* Interactive Blueprint + Exact SVG Annotation Boxes */}
      <div className="relative rounded border border-border bg-obsidian overflow-hidden">
        <div className="relative w-full">
          <img src={previewUrl} alt={filename} className="w-full h-auto block select-none" />
          <svg
            viewBox={`0 0 ${imgW} ${imgH}`}
            className="absolute inset-0 w-full h-full"
            style={{ pointerEvents: 'none' }}
          >
            {visibleAnns.map((a) => {
              const st = ORIGIN_STYLE[a.origin_status] || ORIGIN_STYLE.explicit;
              const isSel = selectedId === a.id;
              const box = a.bbox_px || (a.x != null && a.y != null ? { x: a.x - 28, y: a.y - 12, w: 56, h: 24 } : null);
              if (!box) return null;
              const pillTxt = a.needs_input ? 'NEEDS INPUT' : `${a.value ?? '?'}${a.unit === 'deg' ? '°' : ''} · ${st.label}`;
              return (
                <g
                  key={a.id}
                  style={{ pointerEvents: 'all', cursor: 'pointer' }}
                  onClick={() => openInspector(a)}
                >
                  <rect
                    x={box.x - 3}
                    y={box.y - 3}
                    width={box.w + 6}
                    height={box.h + 6}
                    rx={4}
                    fill={st.fill}
                    stroke={isSel ? '#ffffff' : st.stroke}
                    strokeWidth={isSel ? 3.5 : 2}
                    strokeDasharray={st.dash}
                  />
                  <rect
                    x={box.x - 3}
                    y={Math.max(0, box.y - 20)}
                    width={Math.min(180, Math.max(58, pillTxt.length * 6.8))}
                    height={16}
                    rx={3}
                    fill="#0b0f17"
                    fillOpacity={0.88}
                    stroke={st.stroke}
                    strokeWidth={1}
                  />
                  <text
                    x={box.x + 2}
                    y={Math.max(11, box.y - 8)}
                    fill={st.stroke}
                    fontSize={10}
                    fontFamily="ui-monospace, monospace"
                    fontWeight={600}
                  >
                    {pillTxt}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      </div>

      {/* Selected Annotation Inspector */}
      {selectedAnn && (
        <div className="p-3 rounded border border-electric/50 bg-surface space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              <span className={`px-1.5 py-0.5 rounded border text-[10px] font-semibold ${ORIGIN_STYLE[selectedAnn.origin_status].badge}`}>
                {ORIGIN_STYLE[selectedAnn.origin_status].label}
              </span>
              <span className="font-mono text-white truncate">{selectedAnn.raw_text || '(no text)'}</span>
            </div>
            <button type="button" onClick={() => setSelectedId(null)} className="text-slate-400 hover:text-white">
              <X className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="grid grid-cols-2 gap-1.5 text-[10px] text-slate-400">
            <div>View: <span className="text-slate-200">{selectedAnn.view}</span></div>
            <div>Confidence: <span className="text-slate-200 font-mono">{Math.round(selectedAnn.confidence * 100)}%</span></div>
            <div>Feature: <span className="text-slate-200 font-mono">{selectedAnn.feature_id || 'Unassigned'}</span></div>
            <div>Location: <span className="text-slate-200 font-mono">{selectedAnn.feature_location ? selectedAnn.feature_location.map((v) => v.toFixed(1)).join(', ') : '—'}</span></div>
          </div>

          {selectedAnn.note && (
            <div className="text-[10px] text-slate-300 bg-obsidian rounded p-2 border border-border">
              {selectedAnn.note}
            </div>
          )}

          <div className="grid grid-cols-3 gap-2">
            <label className="block">
              <span className="text-[10px] text-slate-400 block mb-0.5">Value</span>
              <input
                type="number"
                step="0.5"
                value={editVal}
                onChange={(e) => setEditVal(e.target.value)}
                className="w-full bg-obsidian border border-border rounded px-2 py-1 text-xs font-mono text-white"
              />
            </label>
            <label className="block">
              <span className="text-[10px] text-slate-400 block mb-0.5">Unit</span>
              <select
                value={editUnit}
                onChange={(e) => setEditUnit(e.target.value as 'mm' | 'in' | 'deg')}
                className="w-full bg-obsidian border border-border rounded px-2 py-1 text-xs text-white"
              >
                <option value="mm">mm</option>
                <option value="in">in</option>
                <option value="deg">deg</option>
              </select>
            </label>
            <label className="block">
              <span className="text-[10px] text-slate-400 block mb-0.5">Type</span>
              <select
                value={editKind}
                onChange={(e) => setEditKind(e.target.value)}
                className="w-full bg-obsidian border border-border rounded px-2 py-1 text-xs text-white"
              >
                {DIM_KINDS.map((k) => <option key={k} value={k}>{k}</option>)}
              </select>
            </label>
          </div>

          <label className="block">
            <span className="text-[10px] text-slate-400 block mb-0.5 flex items-center gap-1">
              <Link2 className="w-3 h-3" /> Associated Feature
            </span>
            <select
              value={editFeat}
              onChange={(e) => setEditFeat(e.target.value)}
              className="w-full bg-obsidian border border-border rounded px-2 py-1 text-xs text-white"
            >
              <option value="">Unassigned</option>
              {overlay.available_features.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.id} ({f.feature_type} · {f.source_view})
                </option>
              ))}
            </select>
          </label>

          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              disabled={busy || !editVal}
              onClick={handleSave}
              className="flex-1 py-1.5 px-2 rounded bg-electric hover:bg-electric-hover text-white font-semibold flex items-center justify-center gap-1 disabled:opacity-50"
            >
              <RefreshCw className={`w-3 h-3 ${busy ? 'animate-spin' : ''}`} />
              Save &amp; Rebuild CAD
            </button>
            {selectedAnn.origin_status === 'inferred' && (
              <>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => onUpdateAnnotation({ annotation_id: selectedAnn.id, action: 'confirm', feature_id: selectedAnn.feature_id, rebuild_solid: false })}
                  className="py-1.5 px-2 rounded bg-emerald-600/20 border border-emerald-500/40 text-emerald-300 font-medium flex items-center gap-1"
                >
                  <CheckCircle2 className="w-3 h-3" /> Confirm
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => onUpdateAnnotation({ annotation_id: selectedAnn.id, action: 'reject_inference', feature_id: selectedAnn.feature_id, rebuild_solid: false })}
                  className="py-1.5 px-2 rounded bg-red-500/15 border border-red-500/40 text-red-300 font-medium flex items-center gap-1"
                >
                  <XCircle className="w-3 h-3" /> Reject
                </button>
              </>
            )}
          </div>
        </div>
      )}

      {/* Repeated Feature Equality Groups */}
      {overlay.groups.length > 0 && (
        <div className="p-2.5 rounded bg-obsidian border border-border space-y-1.5">
          <div className="text-[10px] uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
            <GitBranch className="w-3 h-3 text-sky-400" />
            Detected Repeated Feature Groups ({overlay.groups.length})
          </div>
          {overlay.groups.map((g) => (
            <div key={g.group_id} className="p-2 rounded bg-surface border border-border/60 text-[11px] flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="text-white font-medium truncate">
                  {g.member_count}× {g.feature_type} · <span className="text-slate-400 font-normal">{g.pattern_type.replace(/_/g, ' ')}</span>
                </div>
                <div className="text-[10px] text-slate-400 truncate">
                  {g.propagated_roles.length > 0
                    ? g.propagated_roles.map((r) => `${r.role}=${r.value_mm} mm (${r.source_feature_id} → ${r.propagated_to.length} inferred)`).join(' · ')
                    : g.has_conflict
                    ? 'Conflict detected — propagation blocked'
                    : `Members: ${g.member_ids.join(', ')}`}
                </div>
              </div>
              <span className={`text-[9px] font-mono px-1.5 py-0.5 rounded border shrink-0 ${g.has_conflict ? 'border-red-500/40 text-red-300' : 'border-sky-500/40 text-sky-300'}`}>
                {Math.round(g.confidence * 100)}%
              </span>
            </div>
          ))}
        </div>
      )}

      {/* Missing Feature Dimensions (quick user fill!) */}
      {overlay.missing_dimensions.length > 0 && (
        <div className="p-2.5 rounded bg-amber-500/10 border border-amber-500/40 space-y-1.5">
          <div className="text-[10px] uppercase tracking-wider text-amber-300 flex items-center gap-1.5">
            <HelpCircle className="w-3 h-3" />
            Missing Feature Dimensions ({overlay.missing_dimensions.length})
          </div>
          {overlay.missing_dimensions.map((m) => {
            const key = `${m.feature_id}:${m.missing_role}`;
            return (
              <div key={key} className="flex items-center gap-2 text-[11px]">
                <span className="flex-1 text-amber-100 truncate">{m.prompt}</span>
                <input
                  type="number"
                  step="0.5"
                  placeholder="mm"
                  value={missingVals[key] || ''}
                  onChange={(e) => setMissingVals((p) => ({ ...p, [key]: e.target.value }))}
                  className="w-16 bg-obsidian border border-amber-500/40 rounded px-1.5 py-0.5 text-[11px] font-mono text-white"
                />
                <button
                  type="button"
                  disabled={busy || !missingVals[key]}
                  onClick={() =>
                    onUpdateAnnotation({
                      annotation_id: `miss_${m.feature_id}_${m.missing_role}`,
                      action: 'add_missing',
                      value: parseFloat(missingVals[key]),
                      unit: 'mm',
                      kind: m.missing_role,
                      feature_id: m.feature_id,
                      rebuild_solid: true,
                    })
                  }
                  className="px-2 py-0.5 rounded bg-amber-500 text-black font-semibold text-[10px] disabled:opacity-40"
                >
                  Apply
                </button>
              </div>
            );
          })}
        </div>
      )}

      {/* Compact Clickable Annotations List */}
      <div className="space-y-1 max-h-44 overflow-y-auto pr-1">
        {visibleAnns.map((a) => {
          const st = ORIGIN_STYLE[a.origin_status] || ORIGIN_STYLE.explicit;
          return (
            <button
              key={a.id}
              type="button"
              onClick={() => openInspector(a)}
              className={`w-full text-left px-2 py-1.5 rounded border text-[11px] flex items-center justify-between gap-2 transition-colors ${
                selectedId === a.id ? 'border-electric bg-electric/10' : 'border-border bg-obsidian hover:bg-panel'
              }`}
            >
              <span className="truncate text-slate-200">
                {a.raw_text || a.kind}{' '}
                {a.feature_id && <span className="text-slate-500">→ {a.feature_id}</span>}
              </span>
              <span className={`text-[9px] px-1.5 py-0.5 rounded border shrink-0 font-mono ${st.badge}`}>
                {a.needs_input ? 'INPUT' : `${a.value ?? '?'}${a.unit === 'deg' ? '°' : ''} · ${st.label}`}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
};
