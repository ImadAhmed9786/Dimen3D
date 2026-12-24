import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileText,
  Layers,
  ScanText,
  Sparkles,
  Box,
} from 'lucide-react';
import { api } from '../api/client';
import type { PdfBreakdownResponse, PdfPageInfo } from '../types';

interface Props {
  conversionId: string;
  filename: string;
  geminiConfigured: boolean;
  onSelectSinglePage: (pageIndex: number) => void;
}

export const PdfBreakdownPanel: React.FC<Props> = ({
  conversionId,
  filename,
  geminiConfigured,
  onSelectSinglePage,
}) => {
  const [pages, setPages] = useState<PdfPageInfo[]>([]);
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [loading, setLoading] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [breaking, setBreaking] = useState(false);
  const [useAiCoder, setUseAiCoder] = useState(false);
  const [projectName, setProjectName] = useState(filename.replace(/\.pdf$/i, '') + ' (Parts)');
  const [result, setResult] = useState<PdfBreakdownResponse | null>(null);
  const [progress, setProgress] = useState<{ done: number; total: number; currentPage: number; startedAt: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const stopRef = React.useRef(false);

  const loadPages = async (scanTitles = false) => {
    if (scanTitles) setScanning(true);
    else setLoading(true);
    setError(null);
    try {
      const res = await api.listPdfPages(conversionId, scanTitles);
      setPages(res.pages);
      if (!scanTitles && res.pages.length > 0 && selected.size === 0) {
        // Pre-select all detail sheets (skip page 1 only when > 1 page so user can toggle freely)
        const defaults =
          res.pages.length > 1
            ? res.pages.slice(1).map((p) => p.page_index)
            : [0];
        setSelected(new Set(defaults));
      }
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
      setScanning(false);
    }
  };

  useEffect(() => {
    setResult(null);
    setSelected(new Set());
    loadPages(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [conversionId]);

  const toggle = (idx: number) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(idx)) next.delete(idx);
      else next.add(idx);
      return next;
    });
  };

  const handleBreakdown = async () => {
    if (selected.size === 0) return;
    const indices = Array.from(selected).sort((a, b) => a - b);
    stopRef.current = false;
    setBreaking(true);
    setError(null);
    setProgress({ done: 0, total: indices.length, currentPage: indices[0] + 1, startedAt: Date.now() });

    const desiredName = projectName.trim() || `${filename.replace(/\.pdf$/i, '')} (Parts)`;
    const collected: PdfBreakdownResponse['parts'] = [];
    let okCount = 0;
    let failCount = 0;
    let doneCount = 0;

    try {
      // Create project ONCE upfront so parallel workers all belong to the same STEP pack
      const proj = await api.createProject({
        name: desiredName,
        description: `Auto-extracted from multi-page PDF '${filename}'.`,
        units: 'mm',
        projection: 'third_angle',
      });
      const projId = proj.id;
      const projName = proj.name;
      const zipUrl = `/api/projects/${projId}/export-zip`;

      // Process up to 3 sheets concurrently (safe with SQLite WAL + multi-core CPU!)
      const concurrency = Math.min(3, indices.length);
      let cursor = 0;

      const worker = async () => {
        while (!stopRef.current) {
          const pos = cursor++;
          if (pos >= indices.length) break;
          const pageIdx = indices[pos];
          setProgress((prev) => ({
            done: doneCount,
            total: indices.length,
            currentPage: pageIdx + 1,
            startedAt: prev?.startedAt ?? Date.now(),
          }));
          try {
            const resp = await api.breakdownPdfPage(conversionId, {
              page_index: pageIdx,
              project_id: projId,
              project_name: projName,
              auto_analyze: true,
              auto_build: true,
              use_ai_coder: useAiCoder && geminiConfigured,
            });
            collected.push(resp.part);
            if (resp.part.status === 'failed') failCount++;
            else okCount++;
          } catch (pageErr) {
            failCount++;
            collected.push({
              page_index: pageIdx,
              page_number: pageIdx + 1,
              conversion_id: null,
              filename: `${filename}_P${String(pageIdx + 1).padStart(2, '0')}.pdf`,
              status: 'failed',
              is_solid_valid: false,
              part_type: null,
              bbox: null,
              error: (pageErr as Error).message,
            });
          }
          doneCount++;
          collected.sort((a, b) => a.page_index - b.page_index);
          setProgress((prev) => ({
            done: doneCount,
            total: indices.length,
            currentPage: pageIdx + 1,
            startedAt: prev?.startedAt ?? Date.now(),
          }));
          setResult({
            project_id: projId,
            project_name: projName,
            total_requested: indices.length,
            succeeded: okCount,
            failed: failCount,
            parts: [...collected],
            zip_download_url: zipUrl,
          });
        }
      };

      await Promise.all(Array.from({ length: concurrency }, () => worker()));
      setProgress(null);
    } catch (e) {
      setError((e as Error).message);
      setProgress(null);
    } finally {
      setBreaking(false);
    }
  };

  return (
    <div className="bg-surface border border-border rounded-lg overflow-hidden">
      <div className="px-4 py-3 border-b border-border flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <Layers className="w-4 h-4 text-electric" />
            Multi-Page PDF Breakdown ({pages.length} sheets detected)
          </h3>
          <p className="text-xs text-slate-400 mt-0.5">
            Select the detail drawing pages below to automatically split each sheet into its own part, analyze dimensions, and build valid 3D solids.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={scanning || loading || breaking}
            onClick={() => loadPages(true)}
            className="px-2.5 py-1.5 text-xs font-medium rounded border border-border bg-panel hover:bg-obsidian text-slate-200 flex items-center gap-1.5 disabled:opacity-50"
          >
            <ScanText className="w-3.5 h-3.5 text-electric" />
            {scanning ? 'Scanning Titles...' : 'Scan Part Titles (OCR)'}
          </button>
          <button
            type="button"
            onClick={() => setSelected(new Set(pages.map((p) => p.page_index)))}
            className="px-2 py-1.5 text-[11px] rounded border border-border text-slate-300 hover:bg-panel"
          >
            Select All
          </button>
          {pages.length > 1 && (
            <button
              type="button"
              onClick={() => setSelected(new Set(pages.slice(1).map((p) => p.page_index)))}
              className="px-2 py-1.5 text-[11px] rounded border border-border text-slate-300 hover:bg-panel"
            >
              Skip P01 (GA)
            </button>
          )}
          <button
            type="button"
            onClick={() => setSelected(new Set())}
            className="px-2 py-1.5 text-[11px] rounded border border-border text-slate-400 hover:bg-panel"
          >
            Clear
          </button>
        </div>
      </div>

      {/* Controls bar */}
      <div className="px-4 py-3 bg-navy/50 border-b border-border flex flex-col md:flex-row md:items-center justify-between gap-3 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-2">
            <span className="text-slate-400">Project Pack:</span>
            <input
              type="text"
              value={projectName}
              onChange={(e) => setProjectName(e.target.value)}
              className="w-60 bg-obsidian border border-border rounded px-2.5 py-1 text-xs text-white"
            />
          </label>
          <label
            className={`flex items-center gap-1.5 cursor-pointer ${
              geminiConfigured ? 'text-blue-200' : 'text-slate-500'
            }`}
            title={
              geminiConfigured
                ? 'Gemini Vision writes parametric build123d CAD code per sheet'
                : 'Add a Gemini API key in Settings to enable AI CAD Coder'
            }
          >
            <input
              type="checkbox"
              disabled={!geminiConfigured}
              checked={useAiCoder && geminiConfigured}
              onChange={(e) => setUseAiCoder(e.target.checked)}
              className="rounded border-border bg-obsidian text-electric"
            />
            <Sparkles className="w-3.5 h-3.5" />
            AI Auto-Build (Gemini CAD Coder)
            {!geminiConfigured && (
              <Link to="/settings" className="text-electric underline ml-1">
                Configure key
              </Link>
            )}
          </label>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {breaking && (
            <button
              type="button"
              onClick={() => {
                stopRef.current = true;
              }}
              className="px-3 py-2 rounded-md border border-red-500/40 bg-red-500/15 hover:bg-red-500/25 text-red-200 text-xs font-semibold"
            >
              Stop
            </button>
          )}
          <button
            type="button"
            disabled={selected.size === 0 || breaking || loading}
            onClick={handleBreakdown}
            className="px-4 py-2 rounded-md bg-electric hover:bg-electric-hover disabled:opacity-50 text-white text-xs font-semibold flex items-center justify-center gap-2 shrink-0"
          >
            <Box className="w-3.5 h-3.5" />
            {breaking && progress
              ? `Sheet ${progress.done + 1}/${progress.total} (P${String(progress.currentPage).padStart(2, '0')})...`
              : `Break Down & Build ${selected.size} Selected Part${selected.size === 1 ? '' : 's'}`}
          </button>
        </div>
      </div>

      {progress && (
        <div className="px-4 py-2.5 bg-electric/10 border-b border-electric/30 space-y-1.5">
          <div className="flex items-center justify-between text-[11px] text-blue-200 font-mono">
            <span>Processing sheet P{String(progress.currentPage).padStart(2, '0')} ({progress.done}/{progress.total} finished)</span>
            <span>{Math.round((progress.done / Math.max(1, progress.total)) * 100)}%</span>
          </div>
          <div className="h-1.5 rounded-full bg-obsidian overflow-hidden">
            <div
              className="h-full bg-electric transition-all duration-300"
              style={{ width: `${Math.max(4, Math.round((progress.done / Math.max(1, progress.total)) * 100))}%` }}
            />
          </div>
        </div>
      )}

      {error && (
        <div className="m-4 p-3 rounded bg-red-500/10 border border-red-500/30 text-xs text-red-200 flex gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-red-400" />
          <span>{error}</span>
        </div>
      )}

      {/* Results table after breakdown */}
      {result && (
        <div className="p-4 border-b border-border bg-emerald-500/5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs text-emerald-200 font-medium flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 text-emerald-400" />
              Project <strong className="text-white">{result.project_name}</strong>: {result.succeeded}/{result.total_requested} parts extracted &amp; processed
              {result.failed > 0 && <span className="text-amber-300">({result.failed} failed)</span>}
            </div>
            <a
              href={result.zip_download_url}
              className="px-3 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5" />
              Download All STEP (.ZIP)
            </a>
          </div>
          <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-2">
            {result.parts.map((pt) => (
              <div
                key={pt.page_index}
                className="p-2.5 rounded bg-obsidian border border-border text-[11px] flex items-center justify-between gap-2"
              >
                <div className="min-w-0">
                  <div className="font-medium text-white truncate">
                    P{String(pt.page_number).padStart(2, '0')} · {pt.part_type || pt.status}
                  </div>
                  <div className="text-slate-400 font-mono text-[10px]">
                    {pt.bbox
                      ? `${pt.bbox.size_x.toFixed(0)}×${pt.bbox.size_y.toFixed(0)}×${pt.bbox.size_z.toFixed(0)} mm`
                      : pt.error || pt.status}
                  </div>
                </div>
                {pt.conversion_id && pt.is_solid_valid && (
                  <Link
                    to={`/workspace/${pt.conversion_id}`}
                    className="px-2 py-1 rounded bg-electric/15 border border-electric/40 text-blue-200 hover:bg-electric/25 shrink-0 font-medium"
                  >
                    Open 3D
                  </Link>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Thumbnails grid */}
      <div className="p-4">
        {loading ? (
          <div className="text-xs text-slate-400 py-8 text-center">Rendering upright PDF sheet thumbnails...</div>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3">
            {pages.map((p) => {
              const isChecked = selected.has(p.page_index);
              return (
                <div
                  key={p.page_index}
                  className={`rounded-lg border transition-colors overflow-hidden bg-obsidian ${
                    isChecked ? 'border-electric ring-1 ring-electric/40' : 'border-border hover:border-slate-600'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => toggle(p.page_index)}
                    className="w-full text-left block"
                  >
                    <div className="relative bg-white/95 aspect-[4/3] overflow-hidden flex items-center justify-center">
                      <img
                        src={p.thumb_url}
                        alt={`Page ${p.page_number}`}
                        className="w-full h-full object-contain"
                      />
                      <span className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded bg-obsidian/85 text-[10px] font-mono text-white">
                        P{String(p.page_number).padStart(2, '0')}
                      </span>
                      <input
                        type="checkbox"
                        readOnly
                        checked={isChecked}
                        className="absolute top-1.5 right-1.5 w-3.5 h-3.5 accent-blue-500"
                      />
                    </div>
                  </button>
                  <div className="p-2 space-y-1">
                    <div className="text-[11px] font-medium text-white truncate" title={p.title_hint}>
                      {p.drawing_number ? `${p.drawing_number} · ` : ''}
                      {p.title_hint}
                    </div>
                    <div className="flex items-center justify-between text-[10px]">
                      <span className={p.is_scanned ? 'text-amber-300 flex items-center gap-1' : 'text-emerald-300 flex items-center gap-1'}>
                        <FileText className="w-2.5 h-2.5" />
                        {p.is_scanned ? 'Scanned' : 'Vector'}
                      </span>
                      <button
                        type="button"
                        onClick={() => onSelectSinglePage(p.page_index)}
                        className="text-electric hover:underline"
                      >
                        Preview
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
