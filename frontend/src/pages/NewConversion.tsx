import React, { useEffect, useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import {
  AlertTriangle,
  Box,
  Cpu,
  FileUp,
  Sparkles,
  CheckCircle2,
  Eye,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  ConversionDetail,
  ExtractedDimension,
  ParametricModelSpec,
  Project,
  Projection,
  Units,
} from '../types';
import { DimensionTable } from '../components/DimensionTable';
import { MissingDimensionPanel } from '../components/MissingDimensionPanel';
import { ParameterPanel } from '../components/ParameterPanel';
import { StatusBadge } from '../components/StatusBadge';

export const NewConversion: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();

  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState<string>('');
  const [units, setUnits] = useState<Units>('mm');
  const [projection, setProjection] = useState<Projection>('third_angle');

  const [conversion, setConversion] = useState<ConversionDetail | null>(null);
  const [dimensions, setDimensions] = useState<ExtractedDimension[]>([]);
  const [spec, setSpec] = useState<ParametricModelSpec | null>(null);

  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);

  const convIdParam = searchParams.get('id');

  useEffect(() => {
    api.listProjects().then(setProjects).catch(() => {});
  }, []);

  useEffect(() => {
    if (!convIdParam) return;
    api
      .getConversion(convIdParam)
      .then((c) => {
        setConversion(c);
        setDimensions(c.dimensions || []);
        setSpec(c.parameters || null);
        setUnits(c.units);
        setProjection(c.projection);
      })
      .catch((e) => setError(e.message));
  }, [convIdParam]);

  const handleFile = async (file: File) => {
    setBusy('Uploading & preparing drawing...');
    setError(null);
    try {
      const c = await api.uploadDrawing(file, {
        project_id: projectId || undefined,
        units,
        projection,
      });
      setConversion(c);
      setDimensions(c.dimensions || []);
      setSpec(c.parameters || null);
      setSearchParams({ id: c.id });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const handleSample = async () => {
    setBusy('Generating sample DXF engineering drawing...');
    setError(null);
    try {
      const c = await api.createSample(projectId || undefined);
      setConversion(c);
      setDimensions([]);
      setSpec(null);
      setSearchParams({ id: c.id });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const handleAnalyze = async () => {
    if (!conversion) return;
    setBusy('Running CV / vector parsing, OCR & multi-view analysis...');
    setError(null);
    try {
      const c = await api.analyzeConversion(conversion.id);
      setConversion(c);
      setDimensions(c.dimensions || []);
      setSpec(c.parameters || null);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const handleReconstruct = async () => {
    if (!conversion || !spec) return;
    setBusy('Building genuine OpenCASCADE B-Rep 3D solid...');
    setError(null);
    try {
      const c = await api.reconstruct(conversion.id, { parameters: spec, dimensions });
      setConversion(c);
      navigate(`/workspace/${c.id}`);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="p-6 lg:p-8 max-w-7xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-white tracking-tight">New Conversion</h1>
          <p className="text-sm text-slate-400 mt-1">
            Upload a 2D drawing, inspect extracted geometry and dimensions, verify values, and reconstruct a genuine 3D solid.
          </p>
        </div>
        {conversion && (
          <div className="flex items-center gap-2.5">
            <StatusBadge status={conversion.status} />
            <button
              type="button"
              onClick={() => {
                setConversion(null);
                setDimensions([]);
                setSpec(null);
                setSearchParams({});
              }}
              className="px-3 py-1.5 text-xs rounded border border-border hover:bg-panel text-slate-300"
            >
              Upload Another
            </button>
          </div>
        )}
      </div>

      {error && (
        <div className="p-3.5 rounded-md bg-red-500/10 border border-red-500/30 text-xs text-red-200 flex items-start gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-red-400" />
          <span>{error}</span>
        </div>
      )}

      {!conversion ? (
        <div className="grid lg:grid-cols-3 gap-6">
          {/* Upload Dropzone */}
          <div className="lg:col-span-2">
            <label
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                const f = e.dataTransfer.files?.[0];
                if (f) handleFile(f);
              }}
              className={`block cursor-pointer border-2 border-dashed rounded-xl p-12 text-center transition-colors blueprint-grid ${
                dragOver
                  ? 'border-electric bg-electric/10'
                  : 'border-border bg-surface/60 hover:border-electric/60'
              }`}
            >
              <input
                type="file"
                className="hidden"
                accept=".png,.jpg,.jpeg,.bmp,.tiff,.tif,.pdf,.dxf,.dwg,.svg"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleFile(f);
                }}
              />
              <div className="w-12 h-12 rounded-lg bg-electric/15 border border-electric/40 flex items-center justify-center mx-auto mb-4">
                <FileUp className="w-6 h-6 text-electric" />
              </div>
              <div className="text-base font-medium text-white">
                Drop your 2D engineering drawing here
              </div>
              <p className="text-xs text-slate-400 mt-1.5">
                Supports PNG, JPG, JPEG, PDF, DXF, DWG*, SVG, TIFF, BMP (up to 50 MB)
              </p>
              <div className="mt-5 inline-flex items-center px-4 py-2 rounded-md bg-electric hover:bg-electric-hover text-white text-xs font-semibold">
                {busy || 'Browse Files'}
              </div>
              <p className="text-[11px] text-slate-500 mt-4">
                *DWG conversion requires ODA File Converter or LibreDWG installed locally.
              </p>
            </label>
          </div>

          {/* Drawing Options */}
          <div className="bg-surface border border-border rounded-xl p-5 space-y-4">
            <h2 className="text-sm font-semibold text-white">Drawing Settings</h2>
            <label className="block">
              <span className="text-[11px] text-slate-400 block mb-1">Assign to Project (optional)</span>
              <select
                value={projectId}
                onChange={(e) => setProjectId(e.target.value)}
                className="w-full bg-obsidian border border-border rounded px-2.5 py-2 text-xs text-white"
              >
                <option value="">No Project</option>
                {projects.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="text-[11px] text-slate-400 block mb-1">Default Units</span>
              <select
                value={units}
                onChange={(e) => setUnits(e.target.value as Units)}
                className="w-full bg-obsidian border border-border rounded px-2.5 py-2 text-xs text-white"
              >
                <option value="mm">Millimetres (mm)</option>
                <option value="in">Inches (in)</option>
              </select>
            </label>

            <label className="block">
              <span className="text-[11px] text-slate-400 block mb-1">Projection Standard</span>
              <select
                value={projection}
                onChange={(e) => setProjection(e.target.value as Projection)}
                className="w-full bg-obsidian border border-border rounded px-2.5 py-2 text-xs text-white"
              >
                <option value="third_angle">Third-Angle (ISO / ASME)</option>
                <option value="first_angle">First-Angle (ISO)</option>
              </select>
            </label>

            <div className="pt-3 border-t border-border">
              <button
                type="button"
                onClick={handleSample}
                disabled={Boolean(busy)}
                className="w-full py-2.5 rounded-md border border-electric/40 bg-electric/10 hover:bg-electric/20 text-blue-200 text-xs font-semibold flex items-center justify-center gap-2 transition-colors disabled:opacity-60"
              >
                <Sparkles className="w-3.5 h-3.5" />
                Load Sample DXF Plate (120×80×12)
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-6">
          {/* Preview + Analysis summary */}
          <div className="grid lg:grid-cols-3 gap-6">
            <div className="lg:col-span-2 bg-surface border border-border rounded-lg overflow-hidden">
              <div className="px-4 py-3 border-b border-border flex items-center justify-between">
                <div className="flex items-center gap-2 text-sm font-medium text-white">
                  <Eye className="w-4 h-4 text-electric" />
                  <span className="truncate">{conversion.original_filename}</span>
                </div>
                <span className="text-[11px] font-mono text-slate-400">
                  {(conversion.file_size_bytes / 1024).toFixed(1)} KB · {conversion.units} ·{' '}
                  {conversion.projection === 'third_angle' ? '3rd Angle' : '1st Angle'}
                </span>
              </div>
              <div className="bg-obsidian p-4 flex items-center justify-center min-h-[340px]">
                {conversion.preview_url ? (
                  <img
                    src={conversion.preview_url}
                    alt={conversion.original_filename}
                    className="max-h-[420px] w-auto object-contain rounded border border-border"
                  />
                ) : (
                  <span className="text-xs text-slate-500">Preview unavailable</span>
                )}
              </div>
            </div>

            <div className="bg-surface border border-border rounded-lg p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-white">Pipeline Control</h2>
                {conversion.confidence_score != null && (
                  <span className="text-xs font-mono text-emerald-300">
                    Conf: {Math.round(conversion.confidence_score * 100)}%
                  </span>
                )}
              </div>

              <button
                type="button"
                disabled={Boolean(busy)}
                onClick={handleAnalyze}
                className="w-full py-2.5 px-4 rounded-md bg-electric hover:bg-electric-hover disabled:opacity-60 text-white text-xs font-semibold flex items-center justify-center gap-2"
              >
                <Cpu className="w-3.5 h-3.5" />
                {busy && busy.includes('analysis')
                  ? 'Analyzing...'
                  : conversion.analysis
                  ? 'Re-run AI / CV Analysis'
                  : '1. Analyze Drawing'}
              </button>

              {conversion.analysis && (
                <div className="space-y-3 pt-2 border-t border-border text-xs">
                  <div className="grid grid-cols-2 gap-2">
                    <div className="bg-obsidian border border-border rounded p-2.5">
                      <div className="text-[10px] text-slate-500 uppercase">Source</div>
                      <div className="font-mono text-slate-200 mt-0.5">{conversion.analysis.source_type}</div>
                    </div>
                    <div className="bg-obsidian border border-border rounded p-2.5">
                      <div className="text-[10px] text-slate-500 uppercase">Views</div>
                      <div className="font-mono text-slate-200 mt-0.5">
                        {conversion.analysis.multiview.view_count} detected
                      </div>
                    </div>
                    <div className="bg-obsidian border border-border rounded p-2.5">
                      <div className="text-[10px] text-slate-500 uppercase">Lines</div>
                      <div className="font-mono text-slate-200 mt-0.5">
                        {conversion.analysis.counts?.lines ?? 0}
                      </div>
                    </div>
                    <div className="bg-obsidian border border-border rounded p-2.5">
                      <div className="text-[10px] text-slate-500 uppercase">Circles / Holes</div>
                      <div className="font-mono text-slate-200 mt-0.5">
                        {conversion.analysis.circle_count}
                      </div>
                    </div>
                  </div>

                  {conversion.analysis.multiview.warnings.map((w, i) => (
                    <div key={i} className="p-2.5 rounded bg-amber-500/10 border border-amber-500/30 text-[11px] text-amber-200 flex gap-2">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                      <span>{w}</span>
                    </div>
                  ))}
                  {conversion.analysis.multiview.inconsistencies.map((inc, i) => (
                    <div key={i} className="p-2.5 rounded bg-red-500/10 border border-red-500/30 text-[11px] text-red-200 flex gap-2">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                      <span>{inc}</span>
                    </div>
                  ))}
                  {conversion.analysis.multiview.missing_info.length > 0 && (
                    <div className="space-y-1">
                      <div className="text-[10px] uppercase text-slate-400">Needs Verification</div>
                      {conversion.analysis.multiview.missing_info.map((m, i) => (
                        <div key={i} className="text-[11px] text-slate-300">• {m}</div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {conversion.status === 'completed' && (
                <button
                  type="button"
                  onClick={() => navigate(`/workspace/${conversion.id}`)}
                  className="w-full py-2 rounded-md border border-emerald-500/40 bg-emerald-500/15 text-emerald-200 text-xs font-semibold flex items-center justify-center gap-2"
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  Open in 3D CAD Workspace
                </button>
              )}

              {busy && (
                <div className="text-[11px] text-blue-300 font-mono text-center pt-1">{busy}</div>
              )}
            </div>
          </div>

          {/* Step 2 & 3: Dimension Verification + Missing-Dim Estimator + Parametric Spec */}
          {spec && (
            <div className="grid lg:grid-cols-3 gap-6">
              <div className="lg:col-span-2 space-y-6">
                <MissingDimensionPanel
                  conversionId={conversion.id}
                  spec={spec}
                  initialReport={conversion.analysis?.missing_dimension_report}
                  onApplySpec={setSpec}
                  onBuildWithSpec={async (nextSpec) => {
                    setSpec(nextSpec);
                    setBusy('Building genuine OpenCASCADE B-Rep 3D solid...');
                    setError(null);
                    try {
                      const c = await api.reconstruct(conversion.id, { parameters: nextSpec, dimensions });
                      setConversion(c);
                      navigate(`/workspace/${c.id}`);
                    } catch (e) {
                      setError((e as Error).message);
                    } finally {
                      setBusy(null);
                    }
                  }}
                  onAiDimensionsUpdated={() => {
                    api.getConversion(conversion.id).then((c) => {
                      setConversion(c);
                      setDimensions(c.dimensions || []);
                    }).catch(() => {});
                  }}
                />
                <DimensionTable dimensions={dimensions} onChange={setDimensions} />
              </div>
              <div className="bg-surface border border-border rounded-lg p-5">
                <div className="flex items-center gap-2 mb-3">
                  <Box className="w-4 h-4 text-electric" />
                  <h3 className="text-sm font-semibold text-white">2. Reconstruction Parameters</h3>
                </div>
                <ParameterPanel
                  spec={spec}
                  onChange={setSpec}
                  onRegenerate={handleReconstruct}
                  busy={Boolean(busy && busy.includes('OpenCASCADE'))}
                  submitLabel="Build Genuine 3D Solid"
                />
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
