import React, { useState } from 'react';
import { CheckCircle2, Ruler } from 'lucide-react';
import { api } from '../api/client';
import type { DepictionCandidate } from '../types';

interface Props {
  conversionId: string;
  candidates?: DepictionCandidate[] | null;
  onUpdated: () => void;
}

/**
 * Phase 34: NEEDS question presents depiction candidates
 * (value/residual/margin/role); the engineer confirms or corrects
 * one value, which binds feature-linked, rebuilds and re-verifies.
 * Nothing models before confirmation — auto verdict is unchanged.
 */
export const DepictionCandidatePanel: React.FC<Props> = ({
  conversionId,
  candidates,
  onUpdated,
}) => {
  const open = (candidates ?? []).filter((c) => c.status === 'confirmable');
  const [values, setValues] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  if (!open.length) return null;

  const confirm = async (c: DepictionCandidate) => {
    const raw = values[c.candidate_id];
    const valueMm = raw === undefined || raw === '' ? c.value_mm : Number(raw);
    if (!Number.isFinite(valueMm) || valueMm <= 0) {
      setError(`Enter a value > 0 mm for ${c.role}.`);
      return;
    }
    setBusy(c.candidate_id);
    setError(null);
    try {
      await api.confirmClarifications(conversionId, {
        confirmations: [
          {
            key: 'depiction_candidate',
            candidate_id: c.candidate_id,
            role: c.role,
            value_mm: valueMm,
            evidence: 'depiction_candidate_panel_confirm',
          },
        ],
        rebuild_solid: true,
      });
      onUpdated();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="bg-surface border border-amber-500/40 rounded-lg overflow-hidden">
      <div className="px-4 py-3 border-b border-border">
        <h3 className="text-sm font-semibold text-white flex items-center gap-2">
          <Ruler className="w-4 h-4 text-amber-300" />
          Confirm a depicted dimension
        </h3>
        <p className="text-xs text-slate-400 mt-1">
          These diameters are drawn but not dimensioned exactly enough to
          model automatically. Confirm (or correct) one value — it binds to
          the feature, rebuilds and re-verifies. VERIFIED still requires
          every dimension consumed and checks A–F passing.
        </p>
      </div>
      <div className="divide-y divide-border">
        {open.map((c) => (
          <div key={c.candidate_id} className="px-4 py-3 flex flex-wrap items-center gap-3">
            <div className="min-w-[220px] flex-1">
              <div className="text-sm text-slate-100 font-medium">
                {c.role.replace(/_/g, ' ')} — Ø{c.value_mm} mm
                {c.symbol ? ` (${c.symbol})` : ' (no row symbol)'}
              </div>
              <div className="text-[11px] text-slate-400">
                measured Ø{c.measured_mm} mm from depiction
                {c.residual_mm !== null ? `, residual ${c.residual_mm} mm` : ''}
                {c.margin_mm !== null ? `, margin ${c.margin_mm} mm` : ''}
                {c.hole_count ? `, ${c.hole_count} holes Ø${c.hole_diameter_mm} mm` : ''}
                {c.exact_scale ? ', exact scale' : ', scale not exact'}
              </div>
            </div>
            <label className="text-[11px] text-slate-400">
              value mm
              <input
                type="number"
                step="0.1"
                min="0"
                defaultValue={c.value_mm}
                onChange={(e) =>
                  setValues((v) => ({ ...v, [c.candidate_id]: e.target.value }))
                }
                className="ml-2 w-24 rounded border border-border bg-obsidian px-2 py-1.5 text-sm text-slate-100"
              />
            </label>
            <button
              type="button"
              disabled={Boolean(busy)}
              onClick={() => confirm(c)}
              className="px-3 py-1.5 text-xs font-semibold rounded bg-amber-500/20 border border-amber-500/50 text-amber-100 hover:bg-amber-500/30 disabled:opacity-50 flex items-center gap-1.5"
            >
              <CheckCircle2 className="w-3.5 h-3.5" />
              {busy === c.candidate_id ? 'Rebuilding…' : 'Confirm & rebuild'}
            </button>
          </div>
        ))}
      </div>
      {error && (
        <div className="px-4 py-2 text-xs text-red-300 border-t border-border">{error}</div>
      )}
    </div>
  );
};
