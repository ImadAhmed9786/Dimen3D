import React, { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, Ruler, Sparkles, Box } from 'lucide-react';
import { api } from '../api/client';
import type { EstimateMissingResult, EvidenceGuard, MissingDimEntry, ParametricModelSpec } from '../types';

const EVIDENCE_GUARD_BLOCKED_REASON =
  'Blocked: classification evidence too weak — aspect-ratio fill would fabricate dimensions. Enter/confirm dimensions manually.';

interface Props {
  conversionId: string;
  spec: ParametricModelSpec;
  evidenceGuard?: EvidenceGuard | null;
  initialReport?: {
    part_type: ParametricModelSpec['part_type'];
    anchor_mm: number;
    anchor_axis: string;
    mm_per_px: number | null;
    missing_count: number;
    resolution: MissingDimEntry[];
  };
  onApplySpec: (next: ParametricModelSpec) => void;
  onBuildWithSpec?: (next: ParametricModelSpec) => void;
  onAiDimensionsUpdated?: () => void;
}

export const MissingDimensionPanel: React.FC<Props> = ({
  conversionId,
  spec,
  evidenceGuard,
  initialReport,
  onApplySpec,
  onBuildWithSpec,
  onAiDimensionsUpdated,
}) => {
  const [anchorMm, setAnchorMm] = useState<number>(initialReport?.anchor_mm || spec.length || 100);
  const [anchorAxis, setAnchorAxis] = useState<'front_w' | 'front_h' | 'side_w' | 'top_h'>('front_w');
  const [result, setResult] = useState<EstimateMissingResult | null>(
    initialReport
      ? {
          ...initialReport,
          updated_parameters: spec,
          ai_vision_used: false,
          ai_reasoning: null,
        }
      : null,
  );
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const guardWeak = Boolean(evidenceGuard?.weak);

  // Sync automatically whenever a new analysis report arrives
  useEffect(() => {
    if (initialReport) {
      setAnchorMm(initialReport.anchor_mm || spec.length || 100);
      setResult({
        ...initialReport,
        updated_parameters: spec,
        ai_vision_used: false,
        ai_reasoning: null,
      });
    }
  }, [conversionId, initialReport]);

  const runCheck = async (opts: { apply_aspect_ratio?: boolean; use_ai_vision?: boolean; build_after?: boolean }) => {
    setBusy(opts.build_after ? 'build' : opts.use_ai_vision ? 'ai' : opts.apply_aspect_ratio ? 'ratio' : 'audit');
    setError(null);
    try {
      const res = await api.estimateMissing(conversionId, {
        parameters: spec,
        anchor_mm: anchorMm > 0 ? anchorMm : undefined,
        anchor_axis: anchorAxis,
        apply_aspect_ratio: Boolean(opts.apply_aspect_ratio),
        use_ai_vision: Boolean(opts.use_ai_vision),
      });
      setResult(res);
      if (res.evidence_guard_blocked) {
        // Backend refused aspect-ratio fill: surface its question, apply/build nothing.
        setError(res.evidence_guard_question || EVIDENCE_GUARD_BLOCKED_REASON);
        return;
      }
      if (opts.apply_aspect_ratio || opts.use_ai_vision) {
        onApplySpec(res.updated_parameters);
      }
      if (opts.use_ai_vision && onAiDimensionsUpdated) {
        onAiDimensionsUpdated();
      }
      if (opts.build_after && onBuildWithSpec) {
        onBuildWithSpec(res.updated_parameters);
      }
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const applyManualValue = (key: string, val: number) => {
    onApplySpec({ ...spec, [key]: val } as ParametricModelSpec);
  };

  const confirmRowOneClick = async (row: MissingDimEntry, valueMm: number, evidence: string) => {
    setBusy(`confirm_${row.key}`);
    setError(null);
    try {
      const updated = await api.confirmClarifications(conversionId, {
        confirmations: [
          {
            key: row.key,
            value_mm: valueMm,
            role: row.key === 'height' ? 'thickness' : row.key,
            evidence,
          },
        ],
        rebuild_solid: true,
      });
      if (updated.parameters) {
        onApplySpec(updated.parameters);
      }
      if (onAiDimensionsUpdated) {
        onAiDimensionsUpdated();
      }
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const missingRows = result?.resolution.filter((r) => r.status === 'missing') ?? [];

  return (
    <div className="bg-surface border border-border rounded-lg overflow-hidden">
      <div className="px-4 py-3 border-b border-border flex flex-col gap-2">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              Missing Dimension Assistant (Aspect Ratio &amp; AI Vision)
              {missingRows.length > 0 && (
                <span className="text-[10px] px-2 py-0.5 rounded-full bg-red-500/15 border border-red-500/40 text-red-300 font-medium">
                  {missingRows.length} missing
                </span>
              )}
            </h3>
            <p className="text-xs text-slate-400">
              {guardWeak ? (
                <>Enter/confirm missing dimensions manually inline below — aspect-ratio auto-fill is blocked (see warning).</>
              ) : (
                <>
                  Enter any missing dimensions inline below, or click <strong className="text-amber-300">Auto-Fill &amp; Build 3D</strong> to derive them proportionally from the drawing's aspect ratio.
                </>
              )}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={Boolean(busy)}
              onClick={() => runCheck({})}
              className="px-2.5 py-1.5 text-xs font-medium rounded border border-border bg-panel hover:bg-obsidian text-slate-200 disabled:opacity-50"
            >
              {busy === 'audit' ? 'Checking...' : 'Re-Check'}
            </button>
            <button
              type="button"
              disabled={Boolean(busy) || guardWeak}
              title={guardWeak ? EVIDENCE_GUARD_BLOCKED_REASON : undefined}
              onClick={() => runCheck({ apply_aspect_ratio: true })}
              className="px-2.5 py-1.5 text-xs font-medium rounded border border-amber-500/40 bg-amber-500/15 hover:bg-amber-500/25 text-amber-200 flex items-center gap-1.5 disabled:opacity-50 disabled:cursor-not-allowed"
            >
              <Ruler className="w-3.5 h-3.5" />
              {busy === 'ratio' ? 'Estimating...' : 'Fill by Aspect Ratio'}
            </button>
            {onBuildWithSpec && (
              <button
                type="button"
                disabled={Boolean(busy) || guardWeak}
                title={guardWeak ? EVIDENCE_GUARD_BLOCKED_REASON : undefined}
                onClick={() => runCheck({ apply_aspect_ratio: true, build_after: true })}
                className="px-2.5 py-1.5 text-xs font-semibold rounded bg-electric hover:bg-electric-hover text-white flex items-center gap-1.5 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                <Box className="w-3.5 h-3.5" />
                {busy === 'build' ? 'Building...' : 'Auto-Fill & Build 3D'}
              </button>
            )}
            <button
              type="button"
              disabled={Boolean(busy)}
              onClick={() => runCheck({ use_ai_vision: true })}
              className="px-2.5 py-1.5 text-xs font-medium rounded border border-electric/50 bg-electric/15 hover:bg-electric/25 text-blue-200 flex items-center gap-1.5 disabled:opacity-50"
            >
              <Sparkles className="w-3.5 h-3.5" />
              {busy === 'ai' ? 'Analyzing...' : 'AI Vision'}
            </button>
          </div>
        </div>

        {/* Evidence guard: classification too weak to fabricate dims by aspect ratio */}
        {guardWeak && (
          <div className="p-3 rounded bg-red-500/10 border border-red-500/50 text-xs text-red-100 space-y-1.5" role="alert">
            <div className="flex items-start gap-2 font-semibold text-red-200">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-red-400" />
              <span>{evidenceGuard?.question || 'Classification evidence is too weak to build this part automatically.'}</span>
            </div>
            {evidenceGuard?.reasons && evidenceGuard.reasons.length > 0 && (
              <ul className="list-disc pl-9 space-y-0.5 text-red-200/90">
                {evidenceGuard.reasons.map((reason, i) => (
                  <li key={i}>{reason}</li>
                ))}
              </ul>
            )}
            <p className="pl-6 text-amber-200">{EVIDENCE_GUARD_BLOCKED_REASON}</p>
          </div>
        )}

        {/* Classification rationale banner */}
        {spec.classification_note && (
          <div className="p-2.5 rounded bg-obsidian border border-border text-[11px] text-slate-300">
            <span className="text-electric font-semibold uppercase tracking-wider mr-1.5">
              Detected: {spec.part_type.replace(/_/g, ' ')}
            </span>
            — {spec.classification_note}
          </div>
        )}
      </div>

      {/* Anchor calibration row */}
      <div className="px-4 py-2.5 bg-navy/50 border-b border-border flex flex-wrap items-center gap-3 text-xs">
        <span className="text-slate-400">Aspect-Ratio Scale Anchor:</span>
        <select
          value={anchorAxis}
          onChange={(e) => setAnchorAxis(e.target.value as typeof anchorAxis)}
          className="bg-obsidian border border-border rounded px-2 py-1 text-slate-200"
        >
          <option value="front_w">Front View Width (X)</option>
          <option value="front_h">Front View Height (Z)</option>
          <option value="side_w">Side View Depth (Y)</option>
          <option value="top_h">Top View Depth (Y)</option>
        </select>
        <span className="text-slate-400">=</span>
        <input
          type="number"
          step="0.5"
          value={anchorMm}
          onChange={(e) => setAnchorMm(parseFloat(e.target.value) || 0)}
          className="w-20 bg-obsidian border border-border rounded px-2 py-1 font-mono text-white"
        />
        <span className="text-slate-400">mm</span>
        {result?.mm_per_px && (
          <span className="ml-auto font-mono text-[11px] text-emerald-300">
            Scale: {result.mm_per_px.toFixed(4)} mm/px
          </span>
        )}
      </div>

      {error && (
        <div className="m-3 p-2.5 rounded bg-red-500/10 border border-red-500/30 text-xs text-red-200">
          {error}
        </div>
      )}

      {result?.ai_reasoning && (
        <div className="m-3 p-3 rounded bg-electric/10 border border-electric/30 text-xs text-blue-100">
          <strong className="text-blue-300">Vision AI Summary:</strong> {result.ai_reasoning}
        </div>
      )}

      {result && (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead className="bg-navy text-slate-400 uppercase tracking-wider text-[10px]">
              <tr>
                <th className="py-2 px-3">Parameter</th>
                <th className="py-2 px-3">Status</th>
                <th className="py-2 px-3">Value (Enter Here)</th>
                <th className="py-2 px-3">Aspect-Ratio Est.</th>
                <th className="py-2 px-3">Source / Formula</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {result.resolution.map((row) => (
                <tr
                  key={row.key}
                  className={row.status === 'missing' ? 'bg-red-500/5 hover:bg-red-500/10' : 'hover:bg-panel/40'}
                >
                  <td className="py-2 px-3 font-medium text-white">{row.label}</td>
                  <td className="py-2 px-3">
                    {row.status === 'explicit' ? (
                      <span className="inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                        <CheckCircle2 className="w-3 h-3" /> Explicit
                      </span>
                    ) : row.status === 'aspect_ratio_estimated' ? (
                      <span className="inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30">
                        <Ruler className="w-3 h-3" /> Aspect Ratio
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded bg-red-500/15 text-red-300 border border-red-500/30">
                        <AlertTriangle className="w-3 h-3" /> Missing
                      </span>
                    )}
                  </td>
                  <td className="py-2 px-3">
                    <input
                      type="number"
                      step="0.5"
                      value={Number((spec as unknown as Record<string, unknown>)[row.key] ?? row.value)}
                      onChange={(e) => applyManualValue(row.key, parseFloat(e.target.value) || 0)}
                      className={`w-20 bg-obsidian border rounded px-2 py-1 font-mono text-white ${
                        row.status === 'missing' ? 'border-red-500/60 focus:border-electric' : 'border-border'
                      }`}
                    />
                    <span className="ml-1 text-slate-500">mm</span>
                  </td>
                  <td className="py-2 px-3 font-mono text-amber-200">
                    {row.suggested_by_aspect_ratio != null ? `${row.suggested_by_aspect_ratio} mm` : '—'}
                  </td>
                  <td className="py-2 px-3 text-[11px] text-slate-400">
                    <div className="flex flex-wrap items-center gap-2">
                      <span>{row.note}</span>
                      {row.status === 'missing' && (
                        <>
                          {row.suggested_by_aspect_ratio != null && (
                            <button
                              type="button"
                              disabled={Boolean(busy) || guardWeak}
                              onClick={() =>
                                confirmRowOneClick(row, row.suggested_by_aspect_ratio!, 'aspect_ratio_candidate')
                              }
                              className="px-2 py-0.5 rounded bg-amber-500/20 border border-amber-500/40 text-amber-200 hover:bg-amber-500/30 font-mono text-[10px] disabled:opacity-50 disabled:cursor-not-allowed"
                              title={guardWeak ? EVIDENCE_GUARD_BLOCKED_REASON : 'One-click confirm aspect-ratio candidate (marked engineer_confirmed)'}
                            >
                              Use {row.suggested_by_aspect_ratio} mm
                            </button>
                          )}
                          <button
                            type="button"
                            disabled={Boolean(busy)}
                            onClick={() =>
                              confirmRowOneClick(
                                row,
                                Number((spec as unknown as Record<string, unknown>)[row.key] ?? row.value),
                                'engineer_manual_confirm',
                              )
                            }
                            className="px-2 py-0.5 rounded bg-emerald-500/20 border border-emerald-500/40 text-emerald-200 hover:bg-emerald-500/30 text-[10px] font-medium"
                            title="One-click confirm entered value (marked engineer_confirmed)"
                          >
                            {busy === `confirm_${row.key}` ? 'Saving…' : 'Confirm'}
                          </button>
                        </>
                      )}
                    </div>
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
