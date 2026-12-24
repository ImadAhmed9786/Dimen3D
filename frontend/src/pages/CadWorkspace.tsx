import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  AlertTriangle,
  CheckCircle2,
  Columns2,
  Download,
  FileCheck2,
  Sliders,
  GitBranch,
  ShieldAlert,
} from 'lucide-react';
import { api } from '../api/client';
import type { ConversionDetail, ConversionSummary, ParametricModelSpec, SystemCapabilities } from '../types';
import { CadViewer } from '../components/CadViewer';
import { FeatureTree } from '../components/FeatureTree';
import { ParameterPanel } from '../components/ParameterPanel';
import { StatusBadge } from '../components/StatusBadge';

type LeftTab = 'params' | 'tree' | 'report' | 'export';

export const CadWorkspace: React.FC = () => {
  const { id } = useParams<{ id?: string }>();
  const navigate = useNavigate();

  const [list, setList] = useState<ConversionSummary[]>([]);
  const [conv, setConv] = useState<ConversionDetail | null>(null);
  const [spec, setSpec] = useState<ParametricModelSpec | null>(null);
  const [caps, setCaps] = useState<SystemCapabilities | null>(null);

  const [tab, setTab] = useState<LeftTab>('params');
  const [compareMode, setCompareMode] = useState(false);
  const [busy, setBusy] = useState(false);
  const [exportBusy, setExportBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    api.getCapabilities().then(setCaps).catch(() => {});
    api.listConversions().then((rows) => {
      setList(rows);
      if (!id && rows.length > 0) {
        const firstDone = rows.find((r) => r.status === 'completed') || rows[0];
        navigate(`/workspace/${firstDone.id}`, { replace: true });
      }
    });
  }, [id, navigate]);

  useEffect(() => {
    if (!id) return;
    setError(null);
    api
      .getConversion(id)
      .then((c) => {
        setConv(c);
        setSpec(c.parameters || null);
      })
      .catch((e) => setError(e.message));
  }, [id]);

  const handleRegenerate = async () => {
    if (!conv || !spec) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const updated = await api.reconstruct(conv.id, { parameters: spec });
      setConv(updated);
      setSpec(updated.parameters || spec);
      // Keep top selector status in sync with reconstructed solid status
      setList((prev) =>
        prev.map((item) =>
          item.id === updated.id
            ? { ...item, status: updated.status, is_solid_valid: updated.is_solid_valid }
            : item,
        ),
      );
      setNotice('Solid regenerated and validated by OpenCASCADE.');
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleExport = async (fmt: 'step' | 'iges' | 'stl' | 'sldprt') => {
    if (!conv) return;
    setExportBusy(fmt);
    setError(null);
    setNotice(null);
    try {
      const rec = await api.exportModel(conv.id, fmt);
      setConv((prev) => (prev ? { ...prev, exports: [rec, ...prev.exports] } : prev));
      setNotice(`Exported validated ${rec.format.toUpperCase()} (${rec.filename}).`);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setExportBusy(null);
    }
  };

  return (
    <div className="h-screen flex flex-col bg-obsidian overflow-hidden">
      {/* Workspace Topbar */}
      <header className="h-12 shrink-0 bg-navy border-b border-border px-4 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            CAD Workspace
          </span>
          <select
            value={id || ''}
            onChange={(e) => navigate(`/workspace/${e.target.value}`)}
            className="bg-obsidian border border-border rounded px-2.5 py-1 text-xs text-white max-w-xs truncate"
          >
            {list.length === 0 && <option value="">No models available</option>}
            {list.map((r) => (
              <option key={r.id} value={r.id}>
                {r.original_filename} ({r.status})
              </option>
            ))}
          </select>
          {conv && <StatusBadge status={conv.status} />}
          {conv?.report?.accuracy_status ? (
            <span
              className={`hidden md:inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-semibold border ${
                conv.report.accuracy_status === 'VERIFIED'
                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                  : conv.report.accuracy_status === 'INSUFFICIENT_INFO'
                  ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                  : 'border-red-500/40 bg-red-500/15 text-red-300'
              }`}
            >
              {conv.report.accuracy_status === 'VERIFIED' ? (
                <CheckCircle2 className="w-3.5 h-3.5" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5" />
              )}
              {conv.report.accuracy_status.replace(/_/g, ' ')}
            </span>
          ) : (
            conv?.is_solid_valid && (
              <span className="hidden md:inline-flex items-center gap-1 text-[11px] text-amber-300 font-medium">
                <AlertTriangle className="w-3.5 h-3.5" /> Unverified Solid
              </span>
            )
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setCompareMode((m) => !m)}
            className={`px-2.5 py-1 rounded text-xs font-medium border flex items-center gap-1.5 transition-colors ${
              compareMode
                ? 'bg-electric/15 border-electric/50 text-blue-200'
                : 'border-border text-slate-300 hover:bg-panel'
            }`}
          >
            <Columns2 className="w-3.5 h-3.5" />
            Compare 2D / 3D
          </button>
          <button
            type="button"
            onClick={() => setTab('export')}
            className="px-3 py-1 rounded bg-electric hover:bg-electric-hover text-white text-xs font-semibold flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            Export CAD
          </button>
        </div>
      </header>

      {/* Body */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {/* Left Inspector Rail */}
        <aside className="w-80 shrink-0 bg-surface border-r border-border flex flex-col overflow-hidden">
          <div className="grid grid-cols-4 border-b border-border bg-navy/60 text-[11px] font-medium">
            {([
              { key: 'params', label: 'Params', icon: Sliders },
              { key: 'tree', label: 'Tree', icon: GitBranch },
              { key: 'report', label: 'Report', icon: FileCheck2 },
              { key: 'export', label: 'Export', icon: Download },
            ] as const).map(({ key, label, icon: Icon }) => (
              <button
                key={key}
                type="button"
                onClick={() => setTab(key)}
                className={`py-2.5 flex flex-col items-center gap-1 border-b-2 transition-colors ${
                  tab === key
                    ? 'border-electric text-white bg-surface'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </button>
            ))}
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            {error && (
              <div className="p-2.5 rounded bg-red-500/10 border border-red-500/30 text-[11px] text-red-200">
                {error}
              </div>
            )}
            {notice && (
              <div className="p-2.5 rounded bg-emerald-500/10 border border-emerald-500/30 text-[11px] text-emerald-200">
                {notice}
              </div>
            )}

            {!conv ? (
              <div className="text-xs text-slate-400 space-y-3">
                <p>No drawing selected.</p>
                <Link
                  to="/convert"
                  className="inline-block px-3 py-1.5 rounded bg-electric text-white font-semibold"
                >
                  Upload Drawing
                </Link>
              </div>
            ) : tab === 'params' ? (
              spec ? (
                <ParameterPanel
                  spec={spec}
                  onChange={setSpec}
                  onRegenerate={handleRegenerate}
                  busy={busy}
                />
              ) : (
                <div className="text-xs text-slate-400">
                  Run analysis on this drawing first to generate editable parameters.
                  <Link
                    to={`/convert?id=${conv.id}`}
                    className="block mt-3 text-center py-2 rounded bg-electric text-white font-semibold"
                  >
                    Open Conversion Pipeline
                  </Link>
                </div>
              )
            ) : tab === 'tree' ? (
              <FeatureTree
                partName={conv.cad_result?.part_name || conv.original_filename}
                features={conv.cad_result?.feature_tree || []}
              />
            ) : tab === 'report' ? (
              conv.report ? (
                <div className="space-y-3 text-xs">
                  <div className="p-3 rounded bg-obsidian border border-border space-y-1">
                    <div className="flex justify-between">
                      <span className="text-slate-400">Accuracy Status</span>
                      <span
                        className={
                          conv.report.accuracy_status === 'VERIFIED'
                            ? 'text-emerald-400 font-semibold'
                            : conv.report.accuracy_status === 'INSUFFICIENT_INFO'
                            ? 'text-amber-300 font-semibold'
                            : 'text-red-400 font-semibold'
                        }
                      >
                        {(conv.report.accuracy_status || 'NEEDS_CORRECTION').replace(/_/g, ' ')}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">B-Rep Topology / Solids</span>
                      <span className="font-mono text-white">
                        {conv.report.is_valid_solid ? 'Valid' : 'Invalid'} · {conv.report.solid_properties.solid_count ?? 1} solid
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Volume</span>
                      <span className="font-mono text-white">
                        {conv.report.solid_properties.volume_mm3.toLocaleString()} mm³
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Surface Area</span>
                      <span className="font-mono text-white">
                        {conv.report.solid_properties.surface_area_mm2.toLocaleString()} mm²
                      </span>
                    </div>
                  </div>

                  {conv.report.verification_image_url && (
                    <div className="space-y-1">
                      <div className="text-[10px] uppercase tracking-wider text-slate-400">
                        6-Panel Projection &amp; Section Check
                      </div>
                      <a href={conv.report.verification_image_url} target="_blank" rel="noreferrer">
                        <img
                          src={conv.report.verification_image_url}
                          alt="Orthographic & Section verification sheet"
                          className="w-full rounded border border-border hover:border-electric transition-colors"
                        />
                      </a>
                    </div>
                  )}

                  {conv.report.discrepancies && conv.report.discrepancies.length > 0 && (
                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-red-400 mb-1">
                        Detected Discrepancies
                      </div>
                      {conv.report.discrepancies.map((d, i) => (
                        <div key={i} className="text-[11px] text-red-200 mb-1">• {d}</div>
                      ))}
                    </div>
                  )}

                  {conv.report.iteration_history && conv.report.iteration_history.length > 0 && (
                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-slate-400 mb-1">
                        Repair Iteration History ({conv.report.iteration_history.length})
                      </div>
                      <div className="space-y-1">
                        {conv.report.iteration_history.map((it) => (
                          <div key={it.iteration} className="p-2 rounded bg-obsidian border border-border text-[10px] font-mono">
                            <div className="flex justify-between">
                              <span className="text-white">Iter {it.iteration} ({it.solid_count} solid)</span>
                              <span className={it.accuracy_status === 'VERIFIED' ? 'text-emerald-400' : 'text-amber-300'}>
                                {it.accuracy_status}
                              </span>
                            </div>
                            <div className="text-slate-400">
                              maj={it.major_discrepancies} min={it.minor_discrepancies} dimFail={it.dim_failed} sec={it.section_area_mm2} mm²
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  <div>
                    <div className="text-[10px] uppercase tracking-wider text-slate-400 mb-1.5">
                      Dimensional Checks
                    </div>
                    <div className="space-y-1">
                      {conv.report.dimensional_checks.map((chk, i) => (
                        <div key={i} className="p-2 rounded bg-obsidian border border-border flex justify-between font-mono text-[11px]">
                          <span className="text-slate-300">{chk.parameter}</span>
                          <span className={chk.status === 'pass' ? 'text-emerald-400' : 'text-amber-300'}>
                            {chk.actual_mm.toFixed(1)} / {chk.expected_mm.toFixed(1)} mm
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  {conv.report.assumptions.length > 0 && (
                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-slate-400 mb-1">
                        Assumptions
                      </div>
                      {conv.report.assumptions.map((a, i) => (
                        <div key={i} className="text-[11px] text-slate-300 mb-1">• {a}</div>
                      ))}
                    </div>
                  )}

                  {conv.report.missing_information.length > 0 && (
                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-amber-400 mb-1">
                        Missing Information
                      </div>
                      {conv.report.missing_information.map((m, i) => (
                        <div key={i} className="text-[11px] text-amber-200 mb-1 flex gap-1.5">
                          <AlertTriangle className="w-3 h-3 shrink-0 mt-0.5" />
                          <span>{m}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <div className="text-xs text-slate-500">Generate a 3D solid to view the validation report.</div>
              )
            ) : (
              /* Export Tab */
              <div className="space-y-4 text-xs">
                <div className="space-y-2">
                  <div className="text-[10px] uppercase tracking-wider text-slate-400">
                    Open Exchange CAD Formats
                  </div>
                  {[
                    { fmt: 'step' as const, title: 'STEP (.step)', desc: 'ISO 10303 B-Rep solid. Opens natively in SolidWorks, Fusion 360, Onshape, FreeCAD.' },
                    { fmt: 'iges' as const, title: 'IGES (.igs)', desc: 'Industry NURBS/B-Rep exchange format compatible with legacy CAD.' },
                    { fmt: 'stl' as const, title: 'STL (.stl)', desc: 'Watertight triangle mesh for 3D printing & visualization.' },
                  ].map(({ fmt, title, desc }) => (
                    <div key={fmt} className="p-3 rounded bg-obsidian border border-border space-y-2">
                      <div>
                        <div className="font-semibold text-white">{title}</div>
                        <div className="text-[11px] text-slate-400 mt-0.5">{desc}</div>
                      </div>
                      <button
                        type="button"
                        disabled={!conv.parameters || exportBusy === fmt}
                        onClick={() => handleExport(fmt)}
                        className="w-full py-1.5 rounded bg-electric hover:bg-electric-hover disabled:opacity-50 text-white font-semibold"
                      >
                        {exportBusy === fmt ? `Exporting ${fmt.toUpperCase()}...` : `Generate ${fmt.toUpperCase()}`}
                      </button>
                    </div>
                  ))}
                </div>

                {/* Native SolidWorks */}
                <div className="p-3 rounded bg-obsidian border border-border space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-white">SolidWorks (.SLDPRT)</span>
                    <span
                      className={`text-[10px] px-1.5 py-0.5 rounded border ${
                        caps?.solidworks.available
                          ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                          : 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                      }`}
                    >
                      {caps?.solidworks.available ? 'Native Ready' : 'Unavailable'}
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-400">
                    {caps?.solidworks.reason || 'Checking local SolidWorks installation...'}
                  </p>
                  <div className="flex items-start gap-1.5 text-[10px] text-slate-500">
                    <ShieldAlert className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-500/70" />
                    <span>DIMEN3D never renames STEP files to .SLDPRT.</span>
                  </div>
                  <button
                    type="button"
                    disabled={!caps?.solidworks.available || exportBusy === 'sldprt'}
                    onClick={() => handleExport('sldprt')}
                    className="w-full py-1.5 rounded border border-border text-slate-300 disabled:opacity-40 disabled:cursor-not-allowed hover:bg-panel"
                  >
                    Generate Native SLDPRT
                  </button>
                </div>

                {/* Download list */}
                {conv.exports.length > 0 && (
                  <div className="space-y-1.5 pt-2 border-t border-border">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">
                      Generated Files
                    </div>
                    {conv.exports.map((ex) => (
                      <a
                        key={ex.id}
                        href={ex.download_url}
                        className="flex items-center justify-between p-2 rounded bg-panel hover:bg-panel/80 border border-border text-[11px]"
                      >
                        <div className="min-w-0 pr-2">
                          <div className="text-white font-medium truncate">{ex.filename}</div>
                          <div className="text-[10px] text-slate-400 font-mono">
                            {ex.format.toUpperCase()} · {(ex.file_size_bytes / 1024).toFixed(1)} KB
                            {ex.validated ? ' · Verified' : ''}
                          </div>
                        </div>
                        <Download className="w-3.5 h-3.5 text-electric shrink-0" />
                      </a>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </aside>

        {/* Main Viewport / Side-by-Side Comparison */}
        <div className="flex-1 min-w-0 flex overflow-hidden">
          {compareMode && conv?.preview_url && (
            <div className="w-1/2 border-r border-border bg-obsidian flex flex-col">
              <div className="px-3 py-1.5 bg-navy/80 border-b border-border text-[11px] font-medium text-slate-300 flex justify-between">
                <span>Original 2D Drawing</span>
                <span className="font-mono text-slate-500">{conv.original_filename}</span>
              </div>
              <div className="flex-1 p-4 flex items-center justify-center overflow-auto">
                <img
                  src={conv.preview_url}
                  alt={conv.original_filename}
                  className="max-w-full max-h-full object-contain rounded border border-border"
                />
              </div>
            </div>
          )}
          <div className={compareMode && conv?.preview_url ? 'w-1/2 h-full' : 'w-full h-full'}>
            <CadViewer cad={conv?.cad_result || null} />
          </div>
        </div>
      </div>
    </div>
  );
};
