import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Trash2 } from 'lucide-react';
import { api } from '../api/client';
import type { ConversionSummary } from '../types';
import { StatusBadge } from '../components/StatusBadge';

export const History: React.FC = () => {
  const [rows, setRows] = useState<ConversionSummary[]>([]);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    api.listConversions().then(setRows).catch((e) => setError(e.message));
  };

  useEffect(load, []);

  const handleDelete = async (id: string) => {
    try {
      await api.deleteConversion(id);
      load();
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <div className="p-6 lg:p-8 max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-white">Conversion History</h1>
        <p className="text-sm text-slate-400 mt-1">All uploaded drawings, analysis states, and validated 3D solids.</p>
      </div>

      {error && (
        <div className="p-3 rounded bg-red-500/10 border border-red-500/30 text-xs text-red-300">{error}</div>
      )}

      <div className="bg-surface border border-border rounded-lg overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-navy text-slate-400 uppercase tracking-wider text-[10px]">
              <tr>
                <th className="py-3 px-4">Drawing File</th>
                <th className="py-3 px-4">Format</th>
                <th className="py-3 px-4">Units</th>
                <th className="py-3 px-4">Status</th>
                <th className="py-3 px-4">Solid Valid</th>
                <th className="py-3 px-4">Evidence</th>
                <th className="py-3 px-4 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {rows.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-10 text-center text-slate-500">
                    No conversion records yet.
                  </td>
                </tr>
              ) : (
                rows.map((r) => (
                  <tr key={r.id} className="hover:bg-panel/50">
                    <td className="py-3 px-4 font-medium text-white">{r.original_filename}</td>
                    <td className="py-3 px-4 font-mono text-slate-300 uppercase">{r.file_extension}</td>
                    <td className="py-3 px-4 font-mono text-slate-300">{r.units}</td>
                    <td className="py-3 px-4"><StatusBadge status={r.status} /></td>
                    <td className="py-3 px-4">
                      {r.is_solid_valid ? (
                        <span className="text-emerald-400 font-medium">Valid B-Rep</span>
                      ) : (
                        <span className="text-slate-500">—</span>
                      )}
                    </td>
                    <td className="py-3 px-4 font-mono tabular-nums text-slate-300" title="Qualitative evidence completeness (not a calibrated accuracy percentage)">
                      {r.confidence_score != null
                        ? r.confidence_score >= 0.78
                          ? 'High'
                          : r.confidence_score >= 0.55
                          ? 'Moderate'
                          : 'Low'
                        : '—'}
                    </td>
                    <td className="py-3 px-4 text-right space-x-3">
                      <Link
                        to={r.status === 'completed' ? `/workspace/${r.id}` : `/convert?id=${r.id}`}
                        className="text-electric hover:text-electric-hover font-medium"
                      >
                        {r.status === 'completed' ? 'Open CAD' : 'Continue'}
                      </Link>
                      <button
                        type="button"
                        onClick={() => handleDelete(r.id)}
                        className="text-slate-500 hover:text-red-400 align-middle"
                        title="Delete"
                      >
                        <Trash2 className="w-3.5 h-3.5 inline" />
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
