import React from 'react';
import { CheckCircle2, Plus, Trash2 } from 'lucide-react';
import type { DimensionKind, ExtractedDimension } from '../types';

const KINDS: Array<{ value: DimensionKind; label: string }> = [
  { value: 'length', label: 'Length' },
  { value: 'width', label: 'Width' },
  { value: 'height', label: 'Height' },
  { value: 'diameter', label: 'Diameter (Ø)' },
  { value: 'radius', label: 'Radius (R)' },
  { value: 'fillet_radius', label: 'Fillet Radius' },
  { value: 'chamfer', label: 'Chamfer' },
  { value: 'hole_depth', label: 'Hole Depth' },
  { value: 'hole_spacing', label: 'Hole Spacing' },
  { value: 'wall_thickness', label: 'Wall Thickness' },
  { value: 'angle', label: 'Angle (°)' },
  { value: 'thread', label: 'Thread' },
  { value: 'unknown', label: 'Unassigned' },
];

interface Props {
  dimensions: ExtractedDimension[];
  onChange: (dims: ExtractedDimension[]) => void;
}

export const DimensionTable: React.FC<Props> = ({ dimensions, onChange }) => {
  const updateRow = (idx: number, patch: Partial<ExtractedDimension>) => {
    const next = dimensions.map((d, i) => (i === idx ? { ...d, ...patch } : d));
    onChange(next);
  };

  const removeRow = (idx: number) => {
    onChange(dimensions.filter((_, i) => i !== idx));
  };

  const addRow = () => {
    const id = `usr_${Math.random().toString(36).slice(2, 8)}`;
    onChange([
      ...dimensions,
      {
        id,
        label: 'Custom Dimension',
        kind: 'length',
        value: 50,
        unit: 'mm',
        raw_text: 'Manual',
        source: 'user_defined',
        confidence: 1.0,
        tolerance: null,
        verified: true,
      },
    ]);
  };

  const verifyAll = () => {
    onChange(dimensions.map((d) => ({ ...d, verified: true })));
  };

  return (
    <div className="bg-surface border border-border rounded-lg overflow-hidden">
      <div className="px-4 py-3 border-b border-border flex items-center justify-between">
        <div>
          <h3 className="text-sm font-semibold text-white">Dimension Verification Table</h3>
          <p className="text-xs text-slate-400">
            Explicit dimensions override pixel estimates. Review and verify before generating the 3D solid.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {dimensions.length > 0 && (
            <button
              type="button"
              onClick={verifyAll}
              className="px-2.5 py-1.5 text-xs font-medium rounded border border-emerald-500/40 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20 flex items-center gap-1.5"
            >
              <CheckCircle2 className="w-3.5 h-3.5" />
              Verify All
            </button>
          )}
          <button
            type="button"
            onClick={addRow}
            className="px-2.5 py-1.5 text-xs font-medium rounded border border-electric/40 bg-electric/15 text-blue-200 hover:bg-electric/25 flex items-center gap-1.5"
          >
            <Plus className="w-3.5 h-3.5" />
            Add Dimension
          </button>
        </div>
      </div>

      {dimensions.length === 0 ? (
        <div className="p-6 text-center text-sm text-slate-400">
          No explicit dimensions extracted yet. Add manual dimensions or edit parameters directly before reconstructing.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="bg-navy text-slate-400 uppercase tracking-wider text-[10px]">
              <tr>
                <th className="py-2.5 px-3">OK</th>
                <th className="py-2.5 px-3">Label</th>
                <th className="py-2.5 px-3">Role</th>
                <th className="py-2.5 px-3">Value</th>
                <th className="py-2.5 px-3">Unit</th>
                <th className="py-2.5 px-3">Tolerance</th>
                <th className="py-2.5 px-3">Source</th>
                <th className="py-2.5 px-3">Conf.</th>
                <th className="py-2.5 px-3"></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {dimensions.map((d, idx) => (
                <tr key={d.id} className="hover:bg-panel/60">
                  <td className="py-2 px-3">
                    <input
                      type="checkbox"
                      checked={d.verified}
                      onChange={(e) => updateRow(idx, { verified: e.target.checked })}
                      className="rounded border-border bg-obsidian text-electric focus:ring-electric"
                    />
                  </td>
                  <td className="py-2 px-3">
                    <input
                      type="text"
                      value={d.label}
                      onChange={(e) => updateRow(idx, { label: e.target.value })}
                      className="w-36 bg-obsidian border border-border rounded px-2 py-1 text-slate-100 focus:outline-none focus:border-electric"
                    />
                  </td>
                  <td className="py-2 px-3">
                    <select
                      value={d.kind}
                      onChange={(e) => updateRow(idx, { kind: e.target.value as DimensionKind })}
                      className="bg-obsidian border border-border rounded px-2 py-1 text-slate-100 focus:outline-none focus:border-electric"
                    >
                      {KINDS.map((k) => (
                        <option key={k.value} value={k.value}>
                          {k.label}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td className="py-2 px-3">
                    <input
                      type="number"
                      step="0.1"
                      value={d.value}
                      onChange={(e) => updateRow(idx, { value: parseFloat(e.target.value) || 0 })}
                      className="w-20 bg-obsidian border border-border rounded px-2 py-1 font-mono tabular-nums text-white focus:outline-none focus:border-electric"
                    />
                  </td>
                  <td className="py-2 px-3">
                    <select
                      value={d.unit}
                      onChange={(e) => updateRow(idx, { unit: e.target.value as 'mm' | 'in' | 'deg' })}
                      className="bg-obsidian border border-border rounded px-1.5 py-1 text-slate-200 focus:outline-none focus:border-electric"
                    >
                      <option value="mm">mm</option>
                      <option value="in">in</option>
                      <option value="deg">deg</option>
                    </select>
                  </td>
                  <td className="py-2 px-3">
                    <input
                      type="text"
                      placeholder="±0.1"
                      value={d.tolerance || ''}
                      onChange={(e) => updateRow(idx, { tolerance: e.target.value || null })}
                      className="w-16 bg-obsidian border border-border rounded px-2 py-1 font-mono text-slate-200 focus:outline-none focus:border-electric"
                    />
                  </td>
                  <td className="py-2 px-3 text-slate-400">
                    {d.source.replace('_', ' ')}
                  </td>
                  <td className="py-2 px-3 font-mono tabular-nums text-slate-300">
                    {Math.round(d.confidence * 100)}%
                  </td>
                  <td className="py-2 px-3 text-right">
                    <button
                      type="button"
                      onClick={() => removeRow(idx)}
                      className="text-slate-500 hover:text-red-400 p-1"
                      title="Remove dimension"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
