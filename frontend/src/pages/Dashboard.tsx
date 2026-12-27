import React, { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  ArrowRight,
  Box,
  CheckCircle2,
  Download,
  FileCode2,
  FolderKanban,
  Upload,
  Sparkles,
} from 'lucide-react';
import { api } from '../api/client';
import type { DashboardData } from '../types';
import { StatusBadge } from '../components/StatusBadge';

export const Dashboard: React.FC = () => {
  const [data, setData] = useState<DashboardData | null>(null);
  const [loading, setLoading] = useState(true);
  const [creatingSample, setCreatingSample] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const navigate = useNavigate();

  useEffect(() => {
    api
      .getDashboard()
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  const handleLoadSample = async () => {
    setCreatingSample(true);
    setError(null);
    try {
      const conv = await api.createSample();
      navigate(`/convert?id=${conv.id}`);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setCreatingSample(false);
    }
  };

  const stats = data?.stats;

  return (
    <div className="p-6 lg:p-8 max-w-7xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <div className="text-[11px] uppercase tracking-widest text-electric font-semibold mb-1">
            Engineering Conversion Platform
          </div>
          <h1 className="text-2xl font-semibold text-white tracking-tight">DIMEN3D Dashboard</h1>
          <p className="text-sm text-slate-400 mt-1">
            Transform 2D engineering drawings into verified, editable OpenCASCADE 3D solids.
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={handleLoadSample}
            disabled={creatingSample}
            className="px-3.5 py-2 rounded-md border border-border bg-surface hover:bg-panel text-slate-200 text-xs font-medium flex items-center gap-2 transition-colors disabled:opacity-60"
          >
            <Sparkles className="w-3.5 h-3.5 text-electric" />
            {creatingSample ? 'Generating Sample...' : 'Try Sample DXF'}
          </button>
          <Link
            to="/convert"
            className="px-4 py-2 rounded-md bg-electric hover:bg-electric-hover text-white text-xs font-semibold flex items-center gap-2 transition-colors"
          >
            <Upload className="w-3.5 h-3.5" />
            New Conversion
          </Link>
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-md bg-red-500/10 border border-red-500/30 text-xs text-red-300">
          {error}
        </div>
      )}

      {/* Stats Grid */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          { label: 'Projects', value: stats?.total_projects ?? '—', icon: FolderKanban, accent: 'text-blue-400' },
          { label: 'Drawings Uploaded', value: stats?.total_conversions ?? '—', icon: FileCode2, accent: 'text-cyan-400' },
          { label: 'Validated 3D Solids', value: stats?.valid_solids ?? '—', icon: CheckCircle2, accent: 'text-emerald-400' },
          { label: 'CAD Exports', value: stats?.total_exports ?? '—', icon: Download, accent: 'text-amber-400' },
        ].map(({ label, value, icon: Icon, accent }) => (
          <div key={label} className="bg-surface border border-border rounded-lg p-4">
            <div className="flex items-center justify-between">
              <span className="text-xs text-slate-400">{label}</span>
              <Icon className={`w-4 h-4 ${accent}`} />
            </div>
            <div className="mt-2 text-2xl font-semibold text-white font-mono tabular-nums">
              {loading ? '—' : value}
            </div>
          </div>
        ))}
      </div>

      {/* Main Grid */}
      <div className="grid lg:grid-cols-3 gap-6">
        {/* Recent Conversions */}
        <div className="lg:col-span-2 bg-surface border border-border rounded-lg overflow-hidden">
          <div className="px-4 py-3 border-b border-border flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">Recent Drawings & Conversions</h2>
            <Link to="/history" className="text-xs text-electric hover:text-electric-hover flex items-center gap-1">
              View all <ArrowRight className="w-3 h-3" />
            </Link>
          </div>
          {!data || data.recent_conversions.length === 0 ? (
            <div className="p-10 text-center">
              <Box className="w-8 h-8 text-slate-600 mx-auto mb-2" />
              <div className="text-sm text-slate-300">No conversions yet</div>
              <p className="text-xs text-slate-500 mt-1">
                Upload a DXF, PDF, PNG, JPG, SVG, TIFF, or BMP drawing—or generate a sample DXF plate to test the full pipeline.
              </p>
            </div>
          ) : (
            <div className="divide-y divide-border">
              {data.recent_conversions.map((c) => (
                <div
                  key={c.id}
                  className="px-4 py-3 flex items-center justify-between gap-4 hover:bg-panel/50 transition-colors"
                >
                  <div className="flex items-center gap-3 min-w-0">
                    {c.preview_url ? (
                      <img
                        src={c.preview_url}
                        alt={c.original_filename}
                        className="w-12 h-9 object-cover rounded border border-border bg-obsidian shrink-0"
                      />
                    ) : (
                      <div className="w-12 h-9 rounded border border-border bg-obsidian flex items-center justify-center text-[10px] font-mono text-slate-500 shrink-0">
                        {c.file_extension}
                      </div>
                    )}
                    <div className="min-w-0">
                      <div className="text-sm font-medium text-white truncate">{c.original_filename}</div>
                      <div className="text-[11px] text-slate-400 font-mono">
                        {c.file_extension.toUpperCase()}
                        {c.confidence_score != null &&
                          ` · Evidence: ${c.confidence_score >= 0.78 ? 'High' : c.confidence_score >= 0.55 ? 'Moderate' : 'Low'}`}
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center gap-3 shrink-0">
                    <StatusBadge status={c.status} />
                    <Link
                      to={c.status === 'completed' ? `/workspace/${c.id}` : `/convert?id=${c.id}`}
                      className="text-xs text-electric hover:text-electric-hover font-medium"
                    >
                      {c.status === 'completed' ? 'Open 3D' : 'Continue'}
                    </Link>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Recent Exports & Projects */}
        <div className="space-y-6">
          <div className="bg-surface border border-border rounded-lg overflow-hidden">
            <div className="px-4 py-3 border-b border-border flex items-center justify-between">
              <h2 className="text-sm font-semibold text-white">Recent CAD Exports</h2>
            </div>
            {!data || data.recent_exports.length === 0 ? (
              <div className="p-6 text-center text-xs text-slate-500">
                No STEP / IGES / STL exports generated yet.
              </div>
            ) : (
              <div className="divide-y divide-border">
                {data.recent_exports.slice(0, 5).map((e) => (
                  <div key={e.id} className="px-4 py-2.5 flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-xs font-medium text-slate-200 truncate">{e.filename}</div>
                      <div className="text-[10px] text-slate-500 font-mono uppercase">
                        {e.format} · {(e.file_size_bytes / 1024).toFixed(1)} KB
                      </div>
                    </div>
                    <a
                      href={e.download_url}
                      className="p-1.5 rounded border border-border hover:border-electric text-slate-300 hover:text-white"
                      title="Download"
                    >
                      <Download className="w-3.5 h-3.5" />
                    </a>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="bg-surface border border-border rounded-lg overflow-hidden">
            <div className="px-4 py-3 border-b border-border flex items-center justify-between">
              <h2 className="text-sm font-semibold text-white">Recent Projects</h2>
              <Link to="/projects" className="text-xs text-electric hover:text-electric-hover">
                Manage
              </Link>
            </div>
            {!data || data.recent_projects.length === 0 ? (
              <div className="p-6 text-center text-xs text-slate-500">No projects created yet.</div>
            ) : (
              <div className="divide-y divide-border">
                {data.recent_projects.map((p) => (
                  <div key={p.id} className="px-4 py-2.5 flex items-center justify-between">
                    <span className="text-xs font-medium text-slate-200 truncate">{p.name}</span>
                    <span className="text-[10px] font-mono text-slate-400">
                      {p.conversion_count} dwg
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
