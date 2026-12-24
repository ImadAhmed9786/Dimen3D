import React from 'react';
import {
  Box,
  Circle,
  Layers,
  AlertTriangle,
  CheckCircle2,
  FlipHorizontal,
  Scissors,
  GitBranch,
} from 'lucide-react';
import type { CadFeatureNode } from '../types';

const ICON_MAP: Record<string, React.FC<{ className?: string }>> = {
  extrude: Box,
  revolve: Circle,
  shell: Layers,
  hole: Scissors,
  pattern_hole: GitBranch,
  slot: Scissors,
  mirror: FlipHorizontal,
  boolean_union: Box,
};

export const FeatureTree: React.FC<{ features: CadFeatureNode[]; partName: string }> = ({
  features,
  partName,
}) => {
  return (
    <div className="space-y-1">
      <div className="flex items-center gap-2 px-2 py-1.5 rounded bg-panel/80 text-xs font-semibold text-white">
        <Box className="w-3.5 h-3.5 text-electric" />
        <span className="truncate">{partName}</span>
      </div>
      <div className="ml-3 border-l border-border pl-2 space-y-1">
        {features.length === 0 ? (
          <div className="text-xs text-slate-500 py-2 px-2">No features built yet.</div>
        ) : (
          features.map((f) => {
            const Icon = ICON_MAP[f.type] || Box;
            return (
              <div
                key={f.id}
                className="flex items-start justify-between gap-2 px-2 py-1.5 rounded hover:bg-panel/60 text-xs"
                title={f.note || f.name}
              >
                <div className="flex items-start gap-2 min-w-0">
                  <Icon className="w-3.5 h-3.5 mt-0.5 text-slate-400 shrink-0" />
                  <span className="text-slate-200 leading-snug break-words">{f.name}</span>
                </div>
                {f.status === 'ok' ? (
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
                ) : (
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
