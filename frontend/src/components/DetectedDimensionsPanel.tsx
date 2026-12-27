import React, { useMemo, useState } from 'react';
import { AlertTriangle, Code2, RefreshCw } from 'lucide-react';
import type { DetectedDimensionItem, ParametricModelSpec } from '../types';

interface Props {
  items: DetectedDimensionItem[];
  spec: ParametricModelSpec;
  onChangeSpec: (next: ParametricModelSpec) => void;
  onRebuild: () => void;
  busy?: boolean;
}

export const DetectedDimensionsPanel: React.FC<Props> = ({
  items,
  spec,
  onChangeSpec,
  onRebuild,
  busy = false,
}) => {
  const [showJson, setShowJson] = useState(false);

  // Sync displayed values live with the active editable spec object
  const liveItems = useMemo(() => {
    return items.map((it) => {
      let cur = it.value;
      if (it.scope === 'param' && it.key in spec) {
        const v = (spec as unknown as Record<string, unknown>)[it.key];
        if (typeof v === 'number') cur = v;
      } else if (it.scope === 'hole_diameter' && typeof it.index === 'number' && spec.holes[it.index]) {
        cur = spec.holes[it.index].diameter;
      } else if (it.scope === 'hole_depth' && typeof it.index === 'number' && spec.holes[it.index]) {
        cur = spec.holes[it.index].depth ?? cur;
      } else if (it.scope === 'slot_depth' && typeof it.index === 'number' && spec.slots[it.index]) {
        cur = spec.slots[it.index].depth ?? cur;
      }
      return { ...it, value: cur };
    });
  }, [items, spec]);

  const updateItem = (item: DetectedDimensionItem, rawVal: string) => {
    const num = parseFloat(rawVal);
    if (!Number.isFinite(num) || num < 0) return;

    if (item.scope === 'param') {
      onChangeSpec({ ...spec, [item.key]: num });
    } else if (item.scope === 'hole_diameter' && typeof item.index === 'number') {
      const nextHoles = spec.holes.map((h, i) => (i === item.index ? { ...h, diameter: Math.max(0.2, num) } : h));
      onChangeSpec({ ...spec, holes: nextHoles });
    } else if (item.scope === 'hole_depth' && typeof item.index === 'number') {
      const nextHoles = spec.holes.map((h, i) => (i === item.index ? { ...h, depth: num > 0 ? num : null } : h));
      onChangeSpec({ ...spec, holes: nextHoles });
    } else if (item.scope === 'slot_depth' && typeof item.index === 'number') {
      const nextSlots = spec.slots.map((s, i) => (i === item.index ? { ...s, depth: num > 0 ? num : null } : s));
      onChangeSpec({ ...spec, slots: nextSlots });
    }
  };

  return (
    <div className="space-y-2.5 text-xs">
      <div className="flex items-center justify-between">
        <span className="text-[10px] uppercase tracking-wider text-slate-400">
          Detected Dimensions ({liveItems.length})
        </span>
        <button
          type="button"
          onClick={() => setShowJson((v) => !v)}
          className="text-[10px] text-slate-400 hover:text-electric flex items-center gap-1"
        >
          <Code2 className="w-3 h-3" />
          {showJson ? 'Hide JSON' : 'JSON'}
        </button>
      </div>

      {showJson ? (
        <pre className="p-2.5 rounded bg-obsidian border border-border text-[10px] font-mono text-slate-300 overflow-x-auto max-h-64">
          {JSON.stringify(liveItems, null, 2)}
        </pre>
      ) : (
        <div className="space-y-1.5">
          {liveItems.length === 0 ? (
            <div className="p-2.5 rounded bg-obsidian border border-border text-[11px] text-slate-400">
              No structured dimensions parsed yet. Switch to Properties to edit manually.
            </div>
          ) : (
            liveItems.map((it) => (
              <div
                key={it.key}
                className={`p-2 rounded bg-obsidian border ${
                  it.source === 'estimated' || it.warning ? 'border-amber-500/40' : 'border-border'
                } space-y-1`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] text-slate-200 truncate">{it.label}</span>
                  <span
                    className={`text-[9px] px-1.5 py-0.5 rounded font-mono shrink-0 ${
                      it.source === 'estimated'
                        ? 'bg-amber-500/15 text-amber-300'
                        : 'bg-emerald-500/10 text-emerald-300'
                    }`}
                  >
                    {it.source === 'estimated' ? 'est' : 'ok'} {Math.round(it.confidence * 100)}%
                  </span>
                </div>
                <div className="relative">
                  <input
                    type="number"
                    step={it.category === 'fillet_radius' || it.category === 'chamfer' ? '0.5' : '1'}
                    min={0}
                    value={it.value}
                    onChange={(e) => updateItem(it, e.target.value)}
                    className="w-full bg-surface border border-border rounded px-2 py-1 pr-9 text-xs font-mono tabular-nums text-white focus:outline-none focus:border-electric"
                  />
                  <span className="absolute right-2 top-1/2 -translate-y-1/2 text-[10px] text-slate-500">
                    {it.unit}
                  </span>
                </div>
                {it.warning && (
                  <div className="flex items-start gap-1 text-[10px] text-amber-300/90">
                    <AlertTriangle className="w-3 h-3 shrink-0 mt-0.5" />
                    <span>{it.warning}</span>
                  </div>
                )}
              </div>
            ))
          )}
        </div>
      )}

      <button
        type="button"
        disabled={busy}
        onClick={onRebuild}
        className="w-full py-2 rounded bg-electric hover:bg-electric-hover text-white font-semibold text-xs flex items-center justify-center gap-1.5 disabled:opacity-50"
      >
        <RefreshCw className={`w-3.5 h-3.5 ${busy ? 'animate-spin' : ''}`} />
        {busy ? 'Rebuilding Solid...' : 'Rebuild Solid'}
      </button>
    </div>
  );
};
