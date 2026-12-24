import React, { useEffect, useState } from 'react';
import { FolderKanban, Plus, Trash2 } from 'lucide-react';
import { api } from '../api/client';
import type { Project, Projection, Units } from '../types';

export const Projects: React.FC = () => {
  const [projects, setProjects] = useState<Project[]>([]);
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [units, setUnits] = useState<Units>('mm');
  const [projection, setProjection] = useState<Projection>('third_angle');
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    api.listProjects().then(setProjects).catch((e) => setError(e.message));
  };

  useEffect(load, []);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    setError(null);
    try {
      await api.createProject({ name, description, units, projection });
      setName('');
      setDescription('');
      load();
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteProject(id);
      load();
    } catch (err) {
      setError((err as Error).message);
    }
  };

  return (
    <div className="p-6 lg:p-8 max-w-6xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-white">Projects</h1>
        <p className="text-sm text-slate-400 mt-1">Organize engineering drawings, assemblies, and CAD exports by project.</p>
      </div>

      {error && (
        <div className="p-3 rounded bg-red-500/10 border border-red-500/30 text-xs text-red-300">{error}</div>
      )}

      <form onSubmit={handleCreate} className="bg-surface border border-border rounded-lg p-5 grid sm:grid-cols-5 gap-3 items-end">
        <label className="sm:col-span-2 block">
          <span className="text-[11px] text-slate-400 block mb-1">Project Name</span>
          <input
            type="text"
            required
            placeholder="e.g. Gearbox Housing Rev B"
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="w-full bg-obsidian border border-border rounded px-3 py-2 text-xs text-white"
          />
        </label>
        <label className="block">
          <span className="text-[11px] text-slate-400 block mb-1">Units</span>
          <select
            value={units}
            onChange={(e) => setUnits(e.target.value as Units)}
            className="w-full bg-obsidian border border-border rounded px-2.5 py-2 text-xs text-white"
          >
            <option value="mm">mm</option>
            <option value="in">in</option>
          </select>
        </label>
        <label className="block">
          <span className="text-[11px] text-slate-400 block mb-1">Projection</span>
          <select
            value={projection}
            onChange={(e) => setProjection(e.target.value as Projection)}
            className="w-full bg-obsidian border border-border rounded px-2.5 py-2 text-xs text-white"
          >
            <option value="third_angle">3rd Angle</option>
            <option value="first_angle">1st Angle</option>
          </select>
        </label>
        <button
          type="submit"
          className="py-2 px-4 rounded bg-electric hover:bg-electric-hover text-white text-xs font-semibold flex items-center justify-center gap-1.5"
        >
          <Plus className="w-3.5 h-3.5" /> Create
        </button>
      </form>

      <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {projects.map((p) => (
          <div key={p.id} className="bg-surface border border-border rounded-lg p-5 flex flex-col justify-between gap-4">
            <div>
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2">
                  <FolderKanban className="w-4 h-4 text-electric" />
                  <h3 className="text-sm font-semibold text-white">{p.name}</h3>
                </div>
                <button
                  type="button"
                  onClick={() => handleDelete(p.id)}
                  className="text-slate-500 hover:text-red-400"
                  title="Delete project"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
              {p.description && <p className="text-xs text-slate-400 mt-2">{p.description}</p>}
            </div>
            <div className="flex items-center justify-between text-[11px] text-slate-400 font-mono pt-3 border-t border-border">
              <span>{p.units} · {p.projection === 'third_angle' ? '3rd' : '1st'} angle</span>
              <span>{p.conversion_count} drawings</span>
            </div>
          </div>
        ))}
        {projects.length === 0 && (
          <div className="col-span-full text-center py-10 text-sm text-slate-500 bg-surface border border-border rounded-lg">
            No projects yet. Create one above to organize your CAD conversions.
          </div>
        )}
      </div>
    </div>
  );
};
