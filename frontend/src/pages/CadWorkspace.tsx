import React, { useCallback, useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  AlertTriangle,
  Box,
  CheckCircle2,
  Circle,
  Columns2,
  Download,
  FileCheck2,
  GitBranch,
  Layers,
  Move,
  PenTool,
  Redo2,
  RefreshCw,
  Ruler,
  Scissors,
  ShieldAlert,
  Sliders,
  Sparkles,
  Undo2,
} from 'lucide-react';
import { api, ApiError, downloadProtectedFile } from '../api/client';
import { useAuth } from '../context/AuthContext';
import type {
  CadOperation,
  ConversionDetail,
  ConversionSummary,
  ParametricModelSpec,
  SketchPlaneRef,
  SystemCapabilities,
  TopologyFace,
} from '../types';
import { CadViewer, type CadSelection, type SelectionMode } from '../components/CadViewer';
import { FeatureTree } from '../components/FeatureTree';
import { ParameterPanel } from '../components/ParameterPanel';
import { DetectedDimensionsPanel } from '../components/DetectedDimensionsPanel';
import { DimensionOverlayViewer } from '../components/DimensionOverlayViewer';
import { SketchEditorModal } from '../components/SketchEditorModal';
import { FeatureOpModal, type QuickOpKind } from '../components/FeatureOpModal';
import { StatusBadge } from '../components/StatusBadge';

type RightTab = 'dims' | 'params' | 'report' | 'export';
type CompareMode = 'off' | 'split' | 'overlay';

function faceToPlaneRef(face: TopologyFace): SketchPlaneRef {
  return {
    kind: 'face',
    plane: 'XY',
    offset: 0,
    auto_face_side: null,
    origin: face.center,
    normal: face.normal,
    x_dir: face.x_dir,
    face_id: face.id,
  };
}

export const CadWorkspace: React.FC = () => {
  const { id } = useParams<{ id?: string }>();
  const navigate = useNavigate();
  const { user, credits, openAuthModal, setCreditsLocal } = useAuth();

  const [list, setList] = useState<ConversionSummary[]>([]);
  const [conv, setConv] = useState<ConversionDetail | null>(null);
  const [spec, setSpec] = useState<ParametricModelSpec | null>(null);
  const [caps, setCaps] = useState<SystemCapabilities | null>(null);

  const [rightTab, setRightTab] = useState<RightTab>('dims');
  const [compareMode, setCompareMode] = useState<CompareMode>('off');
  const [overlayOpacity, setOverlayOpacity] = useState<number>(0.42);
  const [busy, setBusy] = useState(false);
  const [exportBusy, setExportBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Interactive selection state
  const [selectionMode, setSelectionMode] = useState<SelectionMode>('body');
  const [selection, setSelection] = useState<CadSelection>({ kind: null });
  const [selectedFeatureId, setSelectedFeatureId] = useState<string | null>(null);

  // Modals for creating / editing sketches & operations
  const [sketchModal, setSketchModal] = useState<{
    open: boolean;
    defaultOpType: 'extrude_boss' | 'extrude_cut' | 'revolve_boss' | 'revolve_cut';
    defaultPlane?: SketchPlaneRef;
    initialOp?: CadOperation | null;
  }>({ open: false, defaultOpType: 'extrude_boss' });

  const [opModal, setOpModal] = useState<{
    open: boolean;
    kind: QuickOpKind;
    defaultPlane?: SketchPlaneRef;
    edgeIds?: number[];
    initialOp?: CadOperation | null;
  }>({ open: false, kind: 'hole' });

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
    setSelection({ kind: null });
    setSelectedFeatureId(null);
    api
      .getConversion(id)
      .then((c) => {
        setConv(c);
        setSpec(c.parameters || null);
      })
      .catch((e) => setError(e.message));
  }, [id]);

  const applyUpdated = useCallback((updated: ConversionDetail, msg?: string) => {
    setConv(updated);
    setSpec(updated.parameters || null);
    setList((prev) =>
      prev.map((item) =>
        item.id === updated.id
          ? { ...item, status: updated.status, is_solid_valid: updated.is_solid_valid }
          : item,
      ),
    );
    if (msg) setNotice(msg);
  }, []);

  const handleRegenerate = async () => {
    if (!conv || !spec) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const updated = await api.reconstruct(conv.id, { parameters: spec });
      applyUpdated(updated, 'Solid regenerated and verified by OpenCASCADE.');
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleUndo = useCallback(async () => {
    if (!conv || !conv.undo_count || busy) return;
    setBusy(true);
    setError(null);
    try {
      const updated = await api.undoChange(conv.id);
      applyUpdated(updated, 'Undid last CAD change.');
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }, [conv, busy, applyUpdated]);

  const handleRedo = useCallback(async () => {
    if (!conv || !conv.redo_count || busy) return;
    setBusy(true);
    setError(null);
    try {
      const updated = await api.redoChange(conv.id);
      applyUpdated(updated, 'Redid CAD change.');
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }, [conv, busy, applyUpdated]);

  // Ctrl+Z / Ctrl+Y hotkeys for SolidWorks-style undo/redo
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !e.shiftKey) {
        e.preventDefault();
        handleUndo();
      } else if (
        (e.ctrlKey || e.metaKey) &&
        (e.key.toLowerCase() === 'y' || (e.shiftKey && e.key.toLowerCase() === 'z'))
      ) {
        e.preventDefault();
        handleRedo();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [handleUndo, handleRedo]);

  const handleSaveOperation = async (op: CadOperation, isEdit: boolean) => {
    if (!conv) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const updated = isEdit
        ? await api.updateOperation(conv.id, op.id, op)
        : await api.addOperation(conv.id, op);
      applyUpdated(updated, isEdit ? `Updated feature "${op.name}".` : `Applied feature "${op.name}".`);
      setSketchModal((m) => ({ ...m, open: false, initialOp: null }));
      setOpModal((m) => ({ ...m, open: false, initialOp: null }));
      setSelectedFeatureId(op.id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleEditFeature = (opId: string) => {
    const op = spec?.operations?.find((o) => o.id === opId);
    if (!op) return;
    if (
      op.op_type === 'extrude_boss' ||
      op.op_type === 'extrude_cut' ||
      op.op_type === 'revolve_boss' ||
      op.op_type === 'revolve_cut'
    ) {
      setSketchModal({ open: true, defaultOpType: op.op_type, initialOp: op });
    } else {
      setOpModal({
        open: true,
        kind: op.op_type as QuickOpKind,
        initialOp: op,
        edgeIds: (op.params?.edge_ids as number[]) || [],
      });
    }
  };

  const handleToggleFeature = async (opId: string) => {
    if (!conv) return;
    setBusy(true);
    setError(null);
    try {
      const updated = await api.toggleOperation(conv.id, opId);
      applyUpdated(updated, 'Updated feature suppression state.');
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleMoveFeature = async (opId: string, dir: 'up' | 'down') => {
    if (!conv) return;
    setBusy(true);
    setError(null);
    try {
      const updated = await api.moveOperation(conv.id, opId, dir);
      applyUpdated(updated, `Reordered feature ${dir}.`);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteFeature = async (opId: string) => {
    if (!conv) return;
    setBusy(true);
    setError(null);
    try {
      const updated = await api.deleteOperation(conv.id, opId);
      applyUpdated(updated, 'Deleted feature and rebuilt solid.');
      if (selectedFeatureId === opId) setSelectedFeatureId(null);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleRunVerify = async () => {
    if (!conv) return;
    setBusy(true);
    setError(null);
    setRightTab('report');
    try {
      const updated = await api.autoVerify(conv.id);
      applyUpdated(updated, `Verification finished (${updated.report?.accuracy_status || 'checked'}).`);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  // Evidence guard / placeholder + export verdict (defensive: fields may be absent on old payloads)
  const evidenceGuard = conv?.analysis?.evidence_guard;
  const isPlaceholderPreview = Boolean(
    conv?.report?.preview_is_placeholder || conv?.cad_result?.is_placeholder || evidenceGuard?.weak,
  );
  const placeholderQuestion = evidenceGuard?.question || conv?.report?.placeholder_reason || null;
  const rawVerificationStatus = conv?.report?.verification_status
    ?.trim()
    .toUpperCase()
    .replace(/_/g, ' ');
  const verdictLabel =
    rawVerificationStatus ||
    (conv?.report?.accuracy_status === 'VERIFIED'
      ? 'VERIFIED'
      : conv?.report?.accuracy_status === 'INSUFFICIENT_INFO'
        ? 'NEEDS CLARIFICATION'
        : conv?.report?.accuracy_status === 'NEEDS_CORRECTION'
          ? 'FAILED'
          : conv?.report?.accuracy_status
            ? String(conv.report.accuracy_status).replace(/_/g, ' ')
            : 'MISSING REPORT');
  const verdictAllowsExport =
    verdictLabel === 'VERIFIED' || verdictLabel === 'PARTIALLY VERIFIED' || verdictLabel === 'PARTIALLY';
  const exportBlocked = !verdictAllowsExport || isPlaceholderPreview;
  const exportBlockedReason = !verdictAllowsExport
    ? `Export blocked: verdict is ${verdictLabel} — only VERIFIED (or PARTIALLY with logged override) can export.`
    : 'Export blocked: preview is an UNVERIFIED PLACEHOLDER — not the part. Only VERIFIED (or PARTIALLY with logged override) can export.';

  const handleExport = async (
    fmt: 'step' | 'iges' | 'stl' | 'dxf' | 'sldprt',
    override = false,
  ) => {
    if (!conv) return;
    if (exportBlocked) {
      setError(exportBlockedReason);
      return;
    }
    if (!user) {
      openAuthModal('signup', 'Create a free account to claim 3 CAD export credits (previewing 3D is always free).');
      return;
    }
    setExportBusy(fmt);
    setError(null);
    setNotice(null);
    try {
      const rec = await api.exportModel(conv.id, fmt, override ? { override: true, override_reason: 'Engineer confirmed partial verification in UI' } : undefined);
      setConv((prev) => (prev ? { ...prev, exports: [rec, ...prev.exports] } : prev));
      if (typeof rec.credits_remaining === 'number') {
        setCreditsLocal(rec.credits_remaining);
      }
      setNotice(
        `Exported validated ${rec.format.toUpperCase()} (${rec.filename}).` +
          (override ? ' (Logged override on PARTIALLY VERIFIED solid.)' : '') +
          (typeof rec.credits_remaining === 'number' ? ` ${rec.credits_remaining} credit(s) left.` : ''),
      );
      await downloadProtectedFile(rec.download_url, rec.filename);
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) {
        openAuthModal('login', 'Please sign in to export clean CAD files.');
      } else if (e instanceof ApiError && e.status === 402) {
        openAuthModal('credits', 'You have 0 export credits left. Add credits or upgrade to download CAD files.');
      } else if (e instanceof ApiError && e.status === 409 && e.message.includes('EXPORT_REQUIRES_OVERRIDE') && !override) {
        if (window.confirm('This solid is PARTIALLY VERIFIED (some checks remain unverified). Log an explicit override and export anyway?')) {
          setExportBusy(null);
          await handleExport(fmt, true);
          return;
        }
        setError('Export canceled: solid is PARTIALLY VERIFIED.');
      } else {
        setError((e as Error).message);
      }
    } finally {
      setExportBusy(null);
    }
  };

  const handleDownloadExisting = async (url: string, filename: string) => {
    setError(null);
    try {
      await downloadProtectedFile(url, filename);
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) {
        openAuthModal('login', 'Sign in to download your exported CAD files.');
      } else {
        setError((e as Error).message);
      }
    }
  };

  const handleUpdateAnnotation = async (payload: {
    annotation_id: string;
    action: 'update' | 'confirm' | 'reject_inference' | 'add_missing';
    value?: number;
    unit?: 'mm' | 'in' | 'deg';
    kind?: string;
    feature_id?: string | null;
    raw_text?: string;
    rebuild_solid?: boolean;
  }) => {
    if (!conv) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const updated = await api.updateAnnotation(conv.id, payload);
      applyUpdated(updated, 'Dimension annotation synchronized with feature graph & CAD solid.');
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const parentCandidates = (spec?.operations || []).filter((o) =>
    ['extrude_boss', 'extrude_cut', 'revolve_boss', 'revolve_cut', 'hole'].includes(o.op_type),
  );
  const canEdit = Boolean(conv && spec);
  const toolBtn =
    'px-2 py-1 rounded text-[11px] font-medium flex items-center gap-1 border border-border/80 bg-obsidian/70 hover:bg-panel text-slate-200 disabled:opacity-35 disabled:cursor-not-allowed transition-colors whitespace-nowrap';

  return (
    <div className="h-screen flex flex-col bg-obsidian overflow-hidden">
      {/* Row 1: App Header + Model Selector + Status + Compare/Export */}
      <header className="h-11 shrink-0 bg-navy border-b border-border px-3 flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            CAD Workspace
          </span>
          <select
            value={id || ''}
            onChange={(e) => navigate(`/workspace/${e.target.value}`)}
            className="bg-obsidian border border-border rounded px-2 py-1 text-xs text-white max-w-[260px] truncate"
          >
            {list.length === 0 && <option value="">No models available</option>}
            {list.map((r) => (
              <option key={r.id} value={r.id}>
                {r.original_filename} ({r.status})
              </option>
            ))}
          </select>
          {conv && <StatusBadge status={conv.status} />}
          {conv?.report?.accuracy_status && (
            <span
              className={`hidden lg:inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-semibold border ${
                conv.report.accuracy_status === 'VERIFIED'
                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                  : conv.report.accuracy_status === 'INSUFFICIENT_INFO'
                  ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                  : 'border-red-500/40 bg-red-500/15 text-red-300'
              }`}
            >
              {conv.report.accuracy_status === 'VERIFIED' ? (
                <CheckCircle2 className="w-3 h-3" />
              ) : (
                <AlertTriangle className="w-3 h-3" />
              )}
              {conv.report.accuracy_status.replace(/_/g, ' ')}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <div className="flex items-center rounded border border-border overflow-hidden text-[11px]">
            <button
              type="button"
              onClick={() => setCompareMode((m) => (m === 'split' ? 'off' : 'split'))}
              className={`px-2 py-1 flex items-center gap-1 transition-colors ${
                compareMode === 'split' ? 'bg-electric/20 text-blue-200' : 'text-slate-300 hover:bg-panel'
              }`}
              title="Side-by-side 2D drawing vs 3D solid"
            >
              <Columns2 className="w-3.5 h-3.5" />
              Split
            </button>
            <button
              type="button"
              onClick={() => setCompareMode((m) => (m === 'overlay' ? 'off' : 'overlay'))}
              className={`px-2 py-1 border-l border-border flex items-center gap-1 transition-colors ${
                compareMode === 'overlay' ? 'bg-electric/20 text-blue-200' : 'text-slate-300 hover:bg-panel'
              }`}
              title="Overlay original 2D blueprint over live 3D solid"
            >
              <Layers className="w-3.5 h-3.5" />
              Overlay
            </button>
          </div>
          <button
            type="button"
            onClick={() => setRightTab('export')}
            className="px-2.5 py-1 rounded bg-electric hover:bg-electric-hover text-white text-[11px] font-semibold flex items-center gap-1"
          >
            <Download className="w-3.5 h-3.5" />
            Export
          </button>
        </div>
      </header>

      {isPlaceholderPreview && (
        <div className="shrink-0 px-3 py-2 bg-red-500/15 border-b-2 border-red-500/60 text-red-100" role="alert">
          <div className="flex items-start gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-red-400" />
            <div className="min-w-0 text-xs space-y-0.5">
              <span className="font-bold tracking-wide text-red-200">UNVERIFIED PLACEHOLDER — not the part</span>
              {placeholderQuestion && <span className="block">{placeholderQuestion}</span>}
              {evidenceGuard?.weak && evidenceGuard.reasons.length > 0 && (
                <span className="block text-red-200/90">{evidenceGuard.reasons.join(' · ')}</span>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Row 2: SolidWorks-Style CAD Operations Toolbar */}
      <div className="h-10 shrink-0 bg-surface border-b border-border px-3 flex items-center gap-1.5 overflow-x-auto">
        <button
          type="button"
          disabled={!conv?.undo_count || busy}
          onClick={handleUndo}
          className={toolBtn}
          title="Undo (Ctrl+Z)"
        >
          <Undo2 className="w-3.5 h-3.5" /> Undo
          {conv?.undo_count ? <span className="text-[10px] text-slate-400">({conv.undo_count})</span> : null}
        </button>
        <button
          type="button"
          disabled={!conv?.redo_count || busy}
          onClick={handleRedo}
          className={toolBtn}
          title="Redo (Ctrl+Y)"
        >
          <Redo2 className="w-3.5 h-3.5" /> Redo
          {conv?.redo_count ? <span className="text-[10px] text-slate-400">({conv.redo_count})</span> : null}
        </button>

        <div className="w-px h-5 bg-border mx-1" />

        <button
          type="button"
          disabled={!canEdit || busy}
          onClick={() =>
            setSketchModal({
              open: true,
              defaultOpType: 'extrude_boss',
              defaultPlane: selection.kind === 'face' && selection.face?.kind === 'plane' ? faceToPlaneRef(selection.face) : undefined,
              initialOp: null,
            })
          }
          className={toolBtn}
        >
          <PenTool className="w-3.5 h-3.5 text-sky-400" /> Sketch
        </button>
        <button
          type="button"
          disabled={!canEdit || busy}
          onClick={() => setSketchModal({ open: true, defaultOpType: 'extrude_boss', initialOp: null })}
          className={toolBtn}
        >
          <Box className="w-3.5 h-3.5 text-blue-400" /> Extrude
        </button>
        <button
          type="button"
          disabled={!canEdit || busy}
          onClick={() => setSketchModal({ open: true, defaultOpType: 'extrude_cut', initialOp: null })}
          className={toolBtn}
        >
          <Scissors className="w-3.5 h-3.5 text-rose-400" /> Cut
        </button>
        <button
          type="button"
          disabled={!canEdit || busy}
          onClick={() => setSketchModal({ open: true, defaultOpType: 'revolve_boss', initialOp: null })}
          className={toolBtn}
        >
          <Circle className="w-3.5 h-3.5 text-indigo-400" /> Revolve
        </button>
        <button
          type="button"
          disabled={!canEdit || busy}
          onClick={() =>
            setOpModal({
              open: true,
              kind: 'hole',
              defaultPlane: selection.kind === 'face' && selection.face?.kind === 'plane' ? faceToPlaneRef(selection.face) : undefined,
              initialOp: null,
            })
          }
          className={toolBtn}
        >
          <Scissors className="w-3.5 h-3.5 text-amber-400" /> Hole
        </button>
        <button
          type="button"
          disabled={!canEdit || busy}
          onClick={() =>
            setOpModal({
              open: true,
              kind: 'fillet',
              edgeIds: selection.kind === 'edge' && selection.edges ? selection.edges.map((e) => e.id) : [],
              initialOp: null,
            })
          }
          className={toolBtn}
        >
          <Sparkles className="w-3.5 h-3.5 text-emerald-400" /> Fillet
        </button>
        <button
          type="button"
          disabled={!canEdit || busy}
          onClick={() =>
            setOpModal({
              open: true,
              kind: 'chamfer',
              edgeIds: selection.kind === 'edge' && selection.edges ? selection.edges.map((e) => e.id) : [],
              initialOp: null,
            })
          }
          className={toolBtn}
        >
          <Sparkles className="w-3.5 h-3.5 text-teal-400" /> Chamfer
        </button>

        <div className="w-px h-5 bg-border mx-1" />

        <button
          type="button"
          disabled={!canEdit || busy || parentCandidates.length === 0}
          onClick={() => setOpModal({ open: true, kind: 'linear_pattern', initialOp: null })}
          className={toolBtn}
          title={parentCandidates.length === 0 ? 'Create a sketch boss/cut/hole first to pattern it' : 'Linear Pattern'}
        >
          <GitBranch className="w-3.5 h-3.5 text-slate-300" /> Lin.Pat
        </button>
        <button
          type="button"
          disabled={!canEdit || busy || parentCandidates.length === 0}
          onClick={() => setOpModal({ open: true, kind: 'circular_pattern', initialOp: null })}
          className={toolBtn}
          title={parentCandidates.length === 0 ? 'Create a sketch boss/cut/hole first to pattern it' : 'Circular Pattern'}
        >
          <GitBranch className="w-3.5 h-3.5 text-violet-300" /> Cir.Pat
        </button>
        <button
          type="button"
          disabled={!canEdit || busy}
          onClick={() => setOpModal({ open: true, kind: 'transform', initialOp: null })}
          className={toolBtn}
        >
          <Move className="w-3.5 h-3.5 text-slate-300" /> Move
        </button>

        <div className="flex-1" />

        <button
          type="button"
          disabled={!canEdit || busy}
          onClick={handleRunVerify}
          className="px-2.5 py-1 rounded text-[11px] font-semibold bg-panel hover:bg-border border border-border text-emerald-300 flex items-center gap-1 disabled:opacity-40 whitespace-nowrap"
        >
          <FileCheck2 className="w-3.5 h-3.5" /> Verify Model
        </button>
      </div>

      {/* Row 3: True 3-Pane SolidWorks Workspace (Left Tree | Center 3D | Right Inspector) */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {/* LEFT: Feature Manager Tree */}
        <aside className="w-60 shrink-0 bg-surface border-r border-border flex flex-col overflow-hidden hidden md:flex">
          <div className="px-3 py-2 border-b border-border bg-navy/50 flex items-center justify-between">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Feature Manager
            </span>
            <span className="text-[10px] font-mono text-slate-500">
              {conv?.cad_result?.feature_tree?.length || 0}
            </span>
          </div>
          <div className="flex-1 overflow-y-auto p-2.5">
            {conv ? (
              <FeatureTree
                partName={conv.cad_result?.part_name || conv.original_filename}
                features={conv.cad_result?.feature_tree || []}
                selectedId={selectedFeatureId}
                busy={busy}
                onSelect={setSelectedFeatureId}
                onEdit={handleEditFeature}
                onToggle={handleToggleFeature}
                onMove={handleMoveFeature}
                onDelete={handleDeleteFeature}
              />
            ) : (
              <div className="text-xs text-slate-500 p-2">Select a drawing to inspect its feature tree.</div>
            )}
          </div>
        </aside>

        {/* CENTER: 3D CAD Viewport / Side-by-Side Split / Opacity Overlay */}
        <main className="flex-1 min-w-0 flex overflow-hidden relative">
          {compareMode === 'split' && conv?.preview_url && (
            <div className="w-1/2 border-r border-border bg-obsidian flex flex-col overflow-hidden">
              <div className="px-3 py-1.5 bg-navy/80 border-b border-border text-[11px] font-medium text-slate-300 flex justify-between shrink-0">
                <span>Original 2D Drawing &amp; Recognised Dimensions</span>
                <span className="font-mono text-slate-500 truncate ml-2">{conv.original_filename}</span>
              </div>
              <div className="flex-1 p-3 overflow-y-auto">
                {conv.dimension_overlay ? (
                  <DimensionOverlayViewer
                    previewUrl={conv.preview_url}
                    filename={conv.original_filename}
                    overlay={conv.dimension_overlay}
                    busy={busy}
                    onUpdateAnnotation={handleUpdateAnnotation}
                  />
                ) : (
                  <img
                    src={conv.preview_url}
                    alt={conv.original_filename}
                    className="max-w-full max-h-full object-contain rounded border border-border mx-auto"
                  />
                )}
              </div>
            </div>
          )}
          <div className={`${compareMode === 'split' && conv?.preview_url ? 'w-1/2' : 'w-full'} h-full relative`}>
            <CadViewer
              cad={conv?.cad_result || null}
              selectionMode={selectionMode}
              onSelectionModeChange={setSelectionMode}
              selection={selection}
              onSelectionChange={setSelection}
              onQuickSketchOnFace={(face) =>
                setSketchModal({ open: true, defaultOpType: 'extrude_boss', defaultPlane: faceToPlaneRef(face), initialOp: null })
              }
              onQuickHoleOnFace={(face) =>
                setOpModal({ open: true, kind: 'hole', defaultPlane: faceToPlaneRef(face), initialOp: null })
              }
              onQuickFilletEdges={(edgeIds) =>
                setOpModal({ open: true, kind: 'fillet', edgeIds, initialOp: null })
              }
              onQuickChamferEdges={(edgeIds) =>
                setOpModal({ open: true, kind: 'chamfer', edgeIds, initialOp: null })
              }
            />
            {compareMode === 'overlay' && conv?.preview_url && (
              <>
                <img
                  src={conv.preview_url}
                  alt="2D blueprint overlay"
                  style={{ opacity: overlayOpacity }}
                  className="pointer-events-none absolute inset-0 w-full h-full object-contain p-8 mix-blend-screen"
                />
                <div className="absolute bottom-3 left-1/2 -translate-x-1/2 px-3 py-1.5 rounded-full bg-navy/90 border border-border flex items-center gap-2.5 text-[11px] text-slate-200 shadow-lg z-20">
                  <span>Blueprint Overlay</span>
                  <input
                    type="range"
                    min={0.05}
                    max={0.9}
                    step={0.05}
                    value={overlayOpacity}
                    onChange={(e) => setOverlayOpacity(parseFloat(e.target.value))}
                    className="w-24 accent-blue-500"
                  />
                  <span className="font-mono text-[10px] text-slate-400 w-7">
                    {Math.round(overlayOpacity * 100)}%
                  </span>
                </div>
              </>
            )}
          </div>
        </main>

        {/* RIGHT: Detected Dimensions / Properties / Verification / Export */}
        <aside className="w-80 shrink-0 bg-surface border-l border-border flex flex-col overflow-hidden">
          <div className="grid grid-cols-4 border-b border-border bg-navy/60 text-[10px] font-medium">
            {([
              { key: 'dims', label: 'Dims', icon: Ruler },
              { key: 'params', label: 'Props', icon: Sliders },
              { key: 'report', label: 'Verify', icon: FileCheck2 },
              { key: 'export', label: 'Export', icon: Download },
            ] as const).map(({ key, label, icon: Icon }) => (
              <button
                key={key}
                type="button"
                onClick={() => setRightTab(key)}
                className={`py-2 flex items-center justify-center gap-1 border-b-2 transition-colors ${
                  rightTab === key
                    ? 'border-electric text-white bg-surface'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className="w-3 h-3" />
                {label}
              </button>
            ))}
          </div>

          <div className="flex-1 overflow-y-auto p-3.5 space-y-3">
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
            ) : rightTab === 'dims' ? (
              spec ? (
                <DetectedDimensionsPanel
                  items={conv.detected_dimensions || []}
                  spec={spec}
                  onChangeSpec={setSpec}
                  onRebuild={handleRegenerate}
                  busy={busy}
                />
              ) : (
                <div className="text-xs text-slate-400">
                  Run analysis on this drawing first to inspect detected dimensions.
                </div>
              )
            ) : rightTab === 'params' ? (
              spec ? (
                <>
                  {selectedFeatureId && spec.operations?.some((o) => o.id === selectedFeatureId) && (
                    <div className="p-2.5 rounded bg-electric/10 border border-electric/40 text-[11px] flex items-center justify-between">
                      <span className="text-blue-200 truncate mr-2">
                        Selected: {spec.operations.find((o) => o.id === selectedFeatureId)?.name}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleEditFeature(selectedFeatureId)}
                        className="px-2 py-0.5 rounded bg-electric text-white font-semibold shrink-0"
                      >
                        Edit
                      </button>
                    </div>
                  )}
                  <ParameterPanel
                    spec={spec}
                    onChange={setSpec}
                    onRegenerate={handleRegenerate}
                    busy={busy}
                  />
                </>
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
            ) : rightTab === 'report' ? (
              conv.report ? (
                <div className="space-y-3 text-xs">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={handleRunVerify}
                    className="w-full py-1.5 rounded bg-panel hover:bg-border border border-border text-emerald-300 font-semibold flex items-center justify-center gap-1.5 disabled:opacity-50"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${busy ? 'animate-spin' : ''}`} />
                    Re-run Projection &amp; Solid Verification
                  </button>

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
                        Orthographic &amp; Section Overlay Check
                      </div>
                      <a href={conv.report.verification_image_url} target="_blank" rel="noreferrer">
                        <img
                          src={`${conv.report.verification_image_url}?t=${encodeURIComponent(conv.updated_at)}`}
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

                  <div>
                    <div className="text-[10px] uppercase tracking-wider text-slate-400 mb-1.5">
                      Dimensional Checks
                    </div>
                    <div className="space-y-1">
                      {conv.report.dimensional_checks.map((chk, i) => (
                        <div key={i} className="p-2 rounded bg-obsidian border border-border flex justify-between font-mono text-[11px]">
                          <span className="text-slate-300 truncate mr-2">{chk.parameter}</span>
                          <span className={chk.status === 'pass' || chk.status === 'PASS' ? 'text-emerald-400' : 'text-amber-300'}>
                            {chk.actual_mm.toFixed(1)} / {chk.expected_mm.toFixed(1)} mm
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  {conv.report.missing_information.length > 0 && (
                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-amber-400 mb-1">
                        Uncertain / Missing Information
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
              <div className="space-y-3 text-xs">
                {exportBlocked && (
                  <div className="p-2.5 rounded bg-red-500/10 border border-red-500/50 text-[11px] text-red-200 flex items-start gap-1.5" role="alert">
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-red-400" />
                    <span>{exportBlockedReason}</span>
                  </div>
                )}
                {/* B-Rep Mass & Volume Summary */}
                {conv.cad_result?.properties && (() => {
                  const props = conv.cad_result.properties;
                  const bb = props.bounding_box;
                  const volCm3 = props.mass_properties?.volume_cm3 ?? (props.volume_mm3 / 1000);
                  const alKg = props.mass_properties?.aluminum_6061_kg ?? (volCm3 * 0.00270);
                  const steelKg = props.mass_properties?.mild_steel_kg ?? (volCm3 * 0.00785);
                  return (
                    <div className="p-2.5 rounded bg-obsidian border border-border space-y-1.5">
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] uppercase tracking-wider text-slate-400">
                          B-Rep Mass &amp; Volume Summary
                        </span>
                        <span className="text-[10px] font-mono text-emerald-400">
                          {props.is_valid_solid ? 'Valid Solid' : 'Check'}
                        </span>
                      </div>
                      <div className="grid grid-cols-2 gap-1.5 text-[11px]">
                        <div className="p-1.5 rounded bg-surface border border-border/60">
                          <div className="text-[10px] text-slate-400">Volume</div>
                          <div className="font-mono text-white font-semibold tabular-nums">
                            {volCm3.toFixed(2)} cm³
                          </div>
                        </div>
                        <div className="p-1.5 rounded bg-surface border border-border/60">
                          <div className="text-[10px] text-slate-400">Bounding Box</div>
                          <div className="font-mono text-white font-semibold tabular-nums text-[10px]">
                            {bb.size_x.toFixed(1)}×{bb.size_y.toFixed(1)}×{bb.size_z.toFixed(1)} mm
                          </div>
                        </div>
                        <div className="p-1.5 rounded bg-surface border border-border/60">
                          <div className="text-[10px] text-slate-400">Al 6061 (2.70 g/cm³)</div>
                          <div className="font-mono text-sky-300 font-semibold tabular-nums">
                            {alKg.toFixed(3)} kg
                          </div>
                        </div>
                        <div className="p-1.5 rounded bg-surface border border-border/60">
                          <div className="text-[10px] text-slate-400">Mild Steel (7.85 g/cm³)</div>
                          <div className="font-mono text-amber-300 font-semibold tabular-nums">
                            {steelKg.toFixed(3)} kg
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })()}

                {/* Credit Status Banner */}
                <div className="p-2 rounded bg-navy/70 border border-border flex items-center justify-between text-[11px]">
                  <span className="text-slate-300">
                    {user ? `${credits ?? 0} export credit${credits === 1 ? '' : 's'} left` : 'Sign in for 3 free exports'}
                  </span>
                  <button
                    type="button"
                    onClick={() => openAuthModal(user ? 'credits' : 'signup')}
                    className="text-electric hover:underline font-medium text-[10px]"
                  >
                    {user ? 'Add Credits' : 'Sign Up'}
                  </button>
                </div>

                <div className="space-y-2">
                  <div className="text-[10px] uppercase tracking-wider text-slate-400">
                    Open Exchange CAD Formats (1 credit each)
                  </div>
                  {[
                    { fmt: 'step' as const, title: 'STEP (.step)', desc: 'ISO 10303 B-Rep solid. Opens cleanly in SolidWorks, Fusion 360, Onshape, FreeCAD.' },
                    { fmt: 'iges' as const, title: 'IGES (.igs)', desc: 'NURBS/B-Rep exchange format for legacy CAD systems.' },
                    { fmt: 'dxf' as const, title: 'DXF 2D Drawing (.dxf)', desc: '1:1 mm orthographic Front / Top / Side HLR projections for AutoCAD/drafting.' },
                    { fmt: 'stl' as const, title: 'STL Mesh (.stl)', desc: 'Watertight triangle mesh for 3D printing & visualization.' },
                  ].map(({ fmt, title, desc }) => (
                    <div key={fmt} className="p-2.5 rounded bg-obsidian border border-border space-y-1.5">
                      <div>
                        <div className="font-semibold text-white">{title}</div>
                        <div className="text-[10px] text-slate-400 mt-0.5">{desc}</div>
                      </div>
                      <button
                        type="button"
                        disabled={!conv.parameters || exportBusy === fmt || exportBlocked}
                        title={exportBlocked ? exportBlockedReason : undefined}
                        onClick={() => handleExport(fmt)}
                        className="w-full py-1.5 rounded bg-electric hover:bg-electric-hover disabled:opacity-50 disabled:cursor-not-allowed text-white font-semibold"
                      >
                        {exportBusy === fmt ? `Exporting ${fmt.toUpperCase()}...` : `Generate ${fmt.toUpperCase()}`}
                      </button>
                    </div>
                  ))}
                </div>

                {/* Honest Native SolidWorks status */}
                <div className="p-2.5 rounded bg-obsidian border border-border space-y-1.5">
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
                  <p className="text-[10px] text-slate-400">
                    {caps?.solidworks.reason || 'Checking local SolidWorks installation...'}
                  </p>
                  <div className="flex items-start gap-1.5 text-[10px] text-slate-500">
                    <ShieldAlert className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-500/70" />
                    <span>DIMEN3D never renames STEP files to .SLDPRT.</span>
                  </div>
                  <button
                    type="button"
                    disabled={!caps?.solidworks.available || exportBusy === 'sldprt' || exportBlocked}
                    title={exportBlocked ? exportBlockedReason : undefined}
                    onClick={() => handleExport('sldprt')}
                    className="w-full py-1.5 rounded border border-border text-slate-300 disabled:opacity-40 disabled:cursor-not-allowed hover:bg-panel"
                  >
                    Generate Native SLDPRT
                  </button>
                </div>

                {conv.exports.length > 0 && (
                  <div className="space-y-1.5 pt-2 border-t border-border">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">
                      Generated Files
                    </div>
                    {conv.exports.map((ex) => (
                      <button
                        key={ex.id}
                        type="button"
                        onClick={() => handleDownloadExisting(ex.download_url, ex.filename)}
                        className="w-full text-left flex items-center justify-between p-2 rounded bg-panel hover:bg-panel/80 border border-border text-[11px]"
                      >
                        <div className="min-w-0 pr-2">
                          <div className="text-white font-medium truncate">{ex.filename}</div>
                          <div className="text-[10px] text-slate-400 font-mono">
                            {ex.format.toUpperCase()} · {(ex.file_size_bytes / 1024).toFixed(1)} KB
                            {ex.validated ? ' · Verified' : ''}
                          </div>
                        </div>
                        <Download className="w-3.5 h-3.5 text-electric shrink-0" />
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </aside>
      </div>

      {/* Sketcher Modal */}
      {sketchModal.open && (
        <SketchEditorModal
          initialOp={sketchModal.initialOp}
          defaultOpType={sketchModal.defaultOpType}
          defaultPlane={sketchModal.defaultPlane}
          busy={busy}
          onCancel={() => setSketchModal((m) => ({ ...m, open: false, initialOp: null }))}
          onSubmit={(op) => handleSaveOperation(op, Boolean(sketchModal.initialOp))}
        />
      )}

      {/* Quick Feature Op Modal (Hole / Fillet / Chamfer / Pattern / Transform) */}
      {opModal.open && (
        <FeatureOpModal
          kind={opModal.kind}
          initialOp={opModal.initialOp}
          defaultPlane={opModal.defaultPlane}
          selectedEdgeIds={opModal.edgeIds}
          parentCandidates={parentCandidates}
          busy={busy}
          onCancel={() => setOpModal((m) => ({ ...m, open: false, initialOp: null }))}
          onSubmit={(op) => handleSaveOperation(op, Boolean(opModal.initialOp))}
        />
      )}
    </div>
  );
};
