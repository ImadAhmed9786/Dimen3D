import React from 'react';
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  Box,
  CheckCircle2,
  Circle,
  Eye,
  EyeOff,
  FlipHorizontal,
  GitBranch,
  Layers,
  Move,
  Pencil,
  Scissors,
  Sparkles,
  Trash2,
} from 'lucide-react';
import type { CadFeatureNode } from '../types';

const ICON_MAP: Record<string, React.FC<{ className?: string }>> = {
  extrude: Box,
  extrude_boss: Box,
  extrude_cut: Scissors,
  revolve: Circle,
  revolve_boss: Circle,
  revolve_cut: Scissors,
  shell: Layers,
  hole: Scissors,
  pattern_hole: GitBranch,
  linear_pattern: GitBranch,
  circular_pattern: GitBranch,
  slot: Scissors,
  mirror: FlipHorizontal,
  boolean_union: Box,
  fillet: Sparkles,
  chamfer: Sparkles,
  transform: Move,
};

interface Props {
  features: CadFeatureNode[];
  partName: string;
  selectedId?: string | null;
  busy?: boolean;
  onSelect?: (id: string) => void;
  onEdit?: (id: string) => void;
  onToggle?: (id: string) => void;
  onMove?: (id: string, dir: 'up' | 'down') => void;
  onDelete?: (id: string) => void;
}

export const FeatureTree: React.FC<Props> = ({
  features,
  partName,
  selectedId,
  busy = false,
  onSelect,
  onEdit,
  onToggle,
  onMove,
  onDelete,
}) => {
  const editableIds = features.filter((f) => f.editable).map((f) => f.id);

  return (
    <div className="space-y-1.5">
      <div className="flex items-center gap-2 px-2 py-1.5 rounded bg-panel/80 text-xs font-semibold text-white border border-border/60">
        <Box className="w-3.5 h-3.5 text-electric shrink-0" />
        <span className="truncate">{partName}</span>
      </div>

      {/* Reference planes summary */}
      <div className="ml-2.5 pl-2 border-l border-border/60 space-y-0.5 text-[10px] text-slate-500">
        <div className="px-1.5 py-0.5">Origin · Planes: XY / XZ / YZ</div>
      </div>

      <div className="ml-2.5 border-l border-border pl-2 space-y-1">
        {features.length === 0 ? (
          <div className="text-xs text-slate-500 py-2 px-2">No features built yet.</div>
        ) : (
          features.map((f) => {
            const Icon = ICON_MAP[f.type] || Box;
            const isSelected = selectedId === f.id;
            const editIdx = editableIds.indexOf(f.id);
            return (
              <div
                key={f.id}
                onClick={() => onSelect?.(f.id)}
                className={`group rounded px-2 py-1.5 text-[11px] transition-colors border ${
                  isSelected
                    ? 'bg-electric/15 border-electric/50 text-white'
                    : 'border-transparent hover:bg-panel/60 text-slate-200'
                } ${f.suppressed ? 'opacity-50 line-through' : ''} ${onSelect ? 'cursor-pointer' : ''}`}
                title={f.note || f.name}
              >
                <div className="flex items-start justify-between gap-1.5">
                  <div className="flex items-start gap-1.5 min-w-0">
                    <Icon className="w-3.5 h-3.5 mt-0.5 text-slate-400 shrink-0" />
                    <span className="leading-snug break-words">{f.name}</span>
                  </div>
                  {f.status === 'ok' ? (
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
                  ) : f.status === 'suppressed' ? (
                    <EyeOff className="w-3.5 h-3.5 text-slate-500 shrink-0 mt-0.5" />
                  ) : (
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                  )}
                </div>

                {f.editable && (
                  <div
                    className="mt-1 flex items-center justify-end gap-0.5 opacity-80 group-hover:opacity-100"
                    onClick={(e) => e.stopPropagation()}
                  >
                    {onEdit && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => onEdit(f.id)}
                        className="p-1 rounded hover:bg-obsidian text-blue-300 disabled:opacity-40"
                        title="Edit Sketch / Operation"
                      >
                        <Pencil className="w-3 h-3" />
                      </button>
                    )}
                    {onToggle && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => onToggle(f.id)}
                        className="p-1 rounded hover:bg-obsidian text-slate-300 disabled:opacity-40"
                        title={f.suppressed ? 'Unsuppress Feature' : 'Suppress Feature'}
                      >
                        {f.suppressed ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
                      </button>
                    )}
                    {onMove && (
                      <>
                        <button
                          type="button"
                          disabled={busy || editIdx <= 0}
                          onClick={() => onMove(f.id, 'up')}
                          className="p-1 rounded hover:bg-obsidian text-slate-300 disabled:opacity-30"
                          title="Move Up"
                        >
                          <ArrowUp className="w-3 h-3" />
                        </button>
                        <button
                          type="button"
                          disabled={busy || editIdx >= editableIds.length - 1}
                          onClick={() => onMove(f.id, 'down')}
                          className="p-1 rounded hover:bg-obsidian text-slate-300 disabled:opacity-30"
                          title="Move Down"
                        >
                          <ArrowDown className="w-3 h-3" />
                        </button>
                      </>
                    )}
                    {onDelete && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => onDelete(f.id)}
                        className="p-1 rounded hover:bg-red-500/20 text-red-400 disabled:opacity-40"
                        title="Delete Feature"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
