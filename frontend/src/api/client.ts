import type {
  AuthResponse,
  CadOperation,
  ConversionDetail,
  ConversionSummary,
  DashboardData,
  EstimateMissingResult,
  ExportRecord,
  ExtractedDimension,
  ParametricModelSpec,
  PdfBreakdownResponse,
  PdfPagesResponse,
  Project,
  Projection,
  SystemCapabilities,
  Units,
  UserProfile,
} from '../types';

export const TOKEN_STORAGE_KEY = 'dimen3d_jwt';

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

export function getStoredToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const token = getStoredToken();
  const headers = new Headers(init?.headers || {});
  if (token && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${token}`);
  }
  const res = await fetch(url, { ...init, headers });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) msg = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
    } catch {
      /* ignore */
    }
    throw new ApiError(msg, res.status);
  }
  return res.json() as Promise<T>;
}

export async function downloadProtectedFile(url: string, filename: string): Promise<void> {
  const token = getStoredToken();
  const headers = new Headers();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  const res = await fetch(url, { headers });
  if (!res.ok) {
    let msg = `Download failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) msg = String(data.detail);
    } catch {
      /* ignore */
    }
    throw new ApiError(msg, res.status);
  }
  const blob = await res.blob();
  const objUrl = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = objUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(objUrl), 5000);
}

export const api = {
  getDashboard: () => request<DashboardData>('/api/dashboard'),
  getCapabilities: () => request<SystemCapabilities>('/api/health/capabilities'),
  signup: (payload: { email: string; password: string; full_name?: string }) =>
    request<AuthResponse>('/api/auth/signup', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  login: (payload: { email: string; password: string }) =>
    request<AuthResponse>('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getMe: () => request<UserProfile>('/api/auth/me'),
  addCredits: (pack_id: 'starter_10' | 'pro_50') =>
    request<UserProfile>('/api/auth/credits/add', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pack_id }),
    }),
  getSettings: () =>
    request<{ default_units: Units; default_projection: Projection; gemini_configured?: boolean }>('/api/system/settings'),
  updateSettings: (payload: { default_units?: Units; default_projection?: Projection; gemini_api_key?: string }) =>
    request<{ default_units: Units; default_projection: Projection; gemini_configured?: boolean }>('/api/system/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  testGeminiKey: () =>
    request<{ ok: boolean; message: string }>('/api/system/test-gemini', { method: 'POST' }),

  listProjects: () => request<Project[]>('/api/projects'),
  createProject: (payload: { name: string; description: string; units: Units; projection: Projection }) =>
    request<Project>('/api/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  deleteProject: (id: string) => request<{ deleted: boolean }>(`/api/projects/${id}`, { method: 'DELETE' }),

  listConversions: (projectId?: string) =>
    request<ConversionSummary[]>(projectId ? `/api/conversions?project_id=${projectId}` : '/api/conversions'),
  getConversion: (id: string) => request<ConversionDetail>(`/api/conversions/${id}`),
  uploadDrawing: (file: File, opts: { project_id?: string; units: Units; projection: Projection }) => {
    const fd = new FormData();
    fd.append('file', file);
    if (opts.project_id) fd.append('project_id', opts.project_id);
    fd.append('units', opts.units);
    fd.append('projection', opts.projection);
    return request<ConversionDetail>('/api/conversions/upload', { method: 'POST', body: fd });
  },
  createSample: (projectId?: string) =>
    request<ConversionDetail>(
      projectId ? `/api/conversions/sample?project_id=${projectId}` : '/api/conversions/sample',
      { method: 'POST' },
    ),
  analyzeConversion: (id: string, pageIndex = 0) =>
    request<ConversionDetail>(`/api/conversions/${id}/analyze?page_index=${pageIndex}`, { method: 'POST' }),
  rotateConversion: (id: string, degrees: 90 | 180 | 270 = 90) =>
    request<ConversionDetail>(`/api/conversions/${id}/rotate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ degrees }),
    }),
  confirmClarifications: (
    id: string,
    payload: {
      confirmations: Array<{
        key: string;
        value_mm?: number;
        value?: string;
        candidate_id?: string;
        feature_id?: string;
        role?: string;
        evidence?: string;
      }>;
      rebuild_solid?: boolean;
    },
  ) =>
    request<ConversionDetail>(`/api/conversions/${id}/confirm-clarifications`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  listPdfPages: (id: string, scanTitles = false) =>
    request<PdfPagesResponse>(`/api/conversions/${id}/pdf-pages?scan_titles=${scanTitles ? 'true' : 'false'}`),
  breakdownPdfPage: (
    id: string,
    payload: {
      page_index: number;
      project_id?: string;
      project_name?: string;
      auto_analyze?: boolean;
      auto_build?: boolean;
      use_ai_coder?: boolean;
    },
  ) =>
    request<{
      project_id: string;
      project_name: string;
      zip_download_url: string;
      part: PdfBreakdownResponse['parts'][number];
    }>(`/api/conversions/${id}/pdf-breakdown-page`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  breakdownPdf: (
    id: string,
    payload: {
      page_indices: number[];
      project_name?: string;
      auto_analyze?: boolean;
      auto_build?: boolean;
      use_ai_coder?: boolean;
    },
  ) =>
    request<PdfBreakdownResponse>(`/api/conversions/${id}/pdf-breakdown`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  aiAutoBuild: (id: string) =>
    request<ConversionDetail>(`/api/conversions/${id}/ai-build`, { method: 'POST' }),
  verifyDimensions: (
    id: string,
    payload: { dimensions: ExtractedDimension[]; units?: Units; projection?: Projection; parameters?: ParametricModelSpec },
  ) =>
    request<ConversionDetail>(`/api/conversions/${id}/dimensions`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  reconstruct: (id: string, payload: { parameters: ParametricModelSpec; dimensions?: ExtractedDimension[] }) =>
    request<ConversionDetail>(`/api/conversions/${id}/reconstruct`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  estimateMissing: (
    id: string,
    payload: {
      parameters: ParametricModelSpec;
      anchor_mm?: number;
      anchor_axis?: 'front_w' | 'front_h' | 'top_w' | 'top_h' | 'side_w' | 'side_h';
      apply_aspect_ratio?: boolean;
      use_ai_vision?: boolean;
    },
  ) =>
    request<EstimateMissingResult>(`/api/conversions/${id}/estimate-missing`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  deleteConversion: (id: string) =>
    request<{ deleted: boolean }>(`/api/conversions/${id}`, { method: 'DELETE' }),

  addOperation: (id: string, op: CadOperation) =>
    request<ConversionDetail>(`/api/conversions/${id}/operations`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(op),
    }),
  updateOperation: (id: string, opId: string, op: CadOperation) =>
    request<ConversionDetail>(`/api/conversions/${id}/operations/${opId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(op),
    }),
  deleteOperation: (id: string, opId: string) =>
    request<ConversionDetail>(`/api/conversions/${id}/operations/${opId}`, { method: 'DELETE' }),
  toggleOperation: (id: string, opId: string) =>
    request<ConversionDetail>(`/api/conversions/${id}/operations/${opId}/toggle`, { method: 'POST' }),
  moveOperation: (id: string, opId: string, direction: 'up' | 'down') =>
    request<ConversionDetail>(`/api/conversions/${id}/operations/${opId}/move`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ direction }),
    }),
  undoChange: (id: string) =>
    request<ConversionDetail>(`/api/conversions/${id}/undo`, { method: 'POST' }),
  redoChange: (id: string) =>
    request<ConversionDetail>(`/api/conversions/${id}/redo`, { method: 'POST' }),
  autoVerify: (id: string) =>
    request<ConversionDetail>(`/api/conversions/${id}/auto-verify`, { method: 'POST' }),
  updateAnnotation: (
    id: string,
    payload: {
      annotation_id: string;
      action: 'update' | 'confirm' | 'reject_inference' | 'add_missing';
      value?: number;
      unit?: 'mm' | 'in' | 'deg';
      kind?: string;
      feature_id?: string | null;
      raw_text?: string;
      rebuild_solid?: boolean;
    },
  ) =>
    request<ConversionDetail>(`/api/conversions/${id}/annotations/update`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  exportModel: (
    conversionId: string,
    format: 'step' | 'iges' | 'stl' | 'dxf' | 'sldprt',
    opts?: { override?: boolean; override_reason?: string },
  ) =>
    request<ExportRecord>(`/api/exports/${conversionId}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ format, ...(opts || {}) }),
    }),
  listExports: () => request<ExportRecord[]>('/api/exports'),
};
