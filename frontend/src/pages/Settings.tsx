import React, { useEffect, useState } from 'react';
import { CheckCircle2, XCircle, Cpu } from 'lucide-react';
import { api } from '../api/client';
import type { Projection, SystemCapabilities, Units } from '../types';

export const Settings: React.FC = () => {
  const [caps, setCaps] = useState<SystemCapabilities | null>(null);
  const [units, setUnits] = useState<Units>('mm');
  const [projection, setProjection] = useState<Projection>('third_angle');
  const [geminiKey, setGeminiKey] = useState('');
  const [geminiConfigured, setGeminiConfigured] = useState(false);
  const [geminiTest, setGeminiTest] = useState<{ ok: boolean; message: string } | null>(null);
  const [testingKey, setTestingKey] = useState(false);
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    api.getCapabilities().then(setCaps).catch(() => {});
    api.getSettings().then((s) => {
      setUnits(s.default_units);
      setProjection(s.default_projection);
      setGeminiConfigured(Boolean(s.gemini_configured));
    }).catch(() => {});
  }, []);

  const handleSave = async () => {
    const res = await api.updateSettings({
      default_units: units,
      default_projection: projection,
      ...(geminiKey.trim() ? { gemini_api_key: geminiKey.trim() } : {}),
    });
    setGeminiConfigured(Boolean(res.gemini_configured));
    setGeminiKey('');
    setGeminiTest(null);
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  const handleTestKey = async () => {
    setTestingKey(true);
    setGeminiTest(null);
    try {
      if (geminiKey.trim()) {
        const res = await api.updateSettings({
          default_units: units,
          default_projection: projection,
          gemini_api_key: geminiKey.trim(),
        });
        setGeminiConfigured(Boolean(res.gemini_configured));
        setGeminiKey('');
      }
      const testRes = await api.testGeminiKey();
      setGeminiTest(testRes);
    } catch (e) {
      setGeminiTest({ ok: false, message: (e as Error).message });
    } finally {
      setTestingKey(false);
    }
  };

  const StatusRow: React.FC<{ label: string; ok: boolean; detail: string }> = ({ label, ok, detail }) => (
    <div className="py-3 border-b border-border last:border-b-0 flex items-start justify-between gap-4">
      <div>
        <div className="text-sm font-medium text-white">{label}</div>
        <div className="text-xs text-slate-400 mt-0.5">{detail}</div>
      </div>
      {ok ? (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] bg-emerald-500/15 text-emerald-300 border border-emerald-500/40 shrink-0">
          <CheckCircle2 className="w-3.5 h-3.5" /> Active
        </span>
      ) : (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] bg-amber-500/15 text-amber-300 border border-amber-500/40 shrink-0">
          <XCircle className="w-3.5 h-3.5" /> Unavailable
        </span>
      )}
    </div>
  );

  return (
    <div className="p-6 lg:p-8 max-w-5xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-white">Settings & Engine Diagnostics</h1>
        <p className="text-sm text-slate-400 mt-1">
          Configure defaults and inspect installed CAD kernels, OCR engines, and SolidWorks integration.
        </p>
      </div>

      {/* Defaults */}
      <div className="bg-surface border border-border rounded-lg p-5 space-y-4">
        <h2 className="text-sm font-semibold text-white">Default Engineering Preferences</h2>
        <div className="grid sm:grid-cols-2 gap-4">
          <label className="block">
            <span className="text-[11px] text-slate-400 block mb-1">Default Units</span>
            <select
              value={units}
              onChange={(e) => setUnits(e.target.value as Units)}
              className="w-full bg-obsidian border border-border rounded px-3 py-2 text-xs text-white"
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
              className="w-full bg-obsidian border border-border rounded px-3 py-2 text-xs text-white"
            >
              <option value="third_angle">Third-Angle (ISO / ASME)</option>
              <option value="first_angle">First-Angle (ISO)</option>
            </select>
          </label>
        </div>
        <div className="pt-3 border-t border-border">
          <label className="block">
            <span className="text-[11px] text-slate-400 flex items-center justify-between mb-1">
              <span>Optional Gemini Vision API Key (Unlocks AI Auto-Build / Automated CAD Coder)</span>
              <span className={geminiConfigured ? 'text-emerald-400 font-medium' : 'text-slate-500'}>
                {geminiConfigured ? 'Configured' : 'Not set (offline OCR + aspect ratio active)'}
              </span>
            </span>
            <input
              type="password"
              placeholder={geminiConfigured ? '•••••••• (enter new key to replace)' : 'AIza... (stored locally in SQLite)'}
              value={geminiKey}
              onChange={(e) => setGeminiKey(e.target.value)}
              className="w-full bg-obsidian border border-border rounded px-3 py-2 text-xs font-mono text-white"
            />
          </label>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={handleSave}
            className="px-4 py-2 rounded bg-electric hover:bg-electric-hover text-white text-xs font-semibold"
          >
            Save Preferences
          </button>
          <button
            type="button"
            disabled={testingKey || (!geminiConfigured && !geminiKey.trim())}
            onClick={handleTestKey}
            className="px-4 py-2 rounded border border-border bg-panel hover:bg-obsidian disabled:opacity-50 text-slate-200 text-xs font-semibold"
          >
            {testingKey ? 'Testing Key...' : 'Save & Test Gemini Key'}
          </button>
          <a
            href="https://aistudio.google.com/apikey"
            target="_blank"
            rel="noreferrer"
            className="text-xs text-electric hover:underline"
          >
            Get free Gemini API key →
          </a>
          {saved && <span className="text-xs text-emerald-400">Saved.</span>}
        </div>
        {geminiTest && (
          <div
            className={`p-2.5 rounded text-xs border ${
              geminiTest.ok
                ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-200'
                : 'bg-red-500/10 border-red-500/30 text-red-200'
            }`}
          >
            {geminiTest.message}
          </div>
        )}
      </div>

      {/* Capabilities */}
      <div className="bg-surface border border-border rounded-lg p-5">
        <div className="flex items-center gap-2 mb-3">
          <Cpu className="w-4 h-4 text-electric" />
          <h2 className="text-sm font-semibold text-white">Live Runtime Capabilities</h2>
        </div>

        {!caps ? (
          <div className="text-xs text-slate-500">Checking backend environment...</div>
        ) : (
          <div>
            <StatusRow
              label="CAD Geometry Kernel"
              ok={caps.cad_kernel.available}
              detail={caps.cad_kernel.available ? `${caps.cad_kernel.engine} v${caps.cad_kernel.version}` : caps.cad_kernel.error || 'Not installed'}
            />
            <StatusRow
              label="OpenCV Vision Pipeline"
              ok={caps.opencv.available}
              detail={caps.opencv.available ? `OpenCV v${caps.opencv.version}` : 'Not installed'}
            />
            <StatusRow
              label="PDF Vector & Raster Parser (PyMuPDF)"
              ok={caps.pymupdf.available}
              detail={caps.pymupdf.available ? `PyMuPDF ${caps.pymupdf.version}` : 'Not installed'}
            />
            <StatusRow
              label="DXF Parser (ezdxf)"
              ok={caps.ezdxf.available}
              detail={caps.ezdxf.available ? `ezdxf v${caps.ezdxf.version}` : 'Not installed'}
            />
            <StatusRow
              label="OCR (Tesseract)"
              ok={caps.ocr.tesseract_available}
              detail={caps.ocr.note}
            />
            <StatusRow
              label="DWG Converter (ODA / LibreDWG)"
              ok={caps.dwg_converter.available}
              detail={caps.dwg_converter.note}
            />
            <StatusRow
              label="Native SolidWorks (.SLDPRT) COM API"
              ok={caps.solidworks.available}
              detail={caps.solidworks.reason}
            />
            <StatusRow
              label="FreeCAD Integration"
              ok={caps.freecad.available}
              detail={caps.freecad.available ? `Found at ${caps.freecad.path}` : 'Optional secondary CAD backend not installed.'}
            />
          </div>
        )}
      </div>
    </div>
  );
};
