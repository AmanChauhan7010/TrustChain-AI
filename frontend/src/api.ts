import type {
  CaseBundle,
  CaseSummary,
  DecisionAuditRecord,
  DecisionSummary,
  DecisionType,
  DocumentBundleUploadResponse,
  DocumentUploadResponse,
  EvidenceGraphData,
  FeedbackRecordResponse,
  IntegrityVerifyResponse,
  MetricsOverview,
  PolicyRule,
  RecalibrateResponse,
  SensitivityOverride,
  WorkspaceFilter,
} from "./types";

const API_BASE = import.meta.env.VITE_API_BASE || "/api";
const TOKEN_STORAGE_KEY = "tc_auth_token";

// Lightweight TTL + inflight request cache for static benchmark & dataset payloads
const _GET_CACHE = new Map<string, { ts: number; data: unknown }>();
const _INFLIGHT = new Map<string, Promise<unknown>>();
const STATIC_TTL_MS = 60_000;

function cachedGet<T>(key: string, fetcher: () => Promise<T>, ttlMs = STATIC_TTL_MS): Promise<T> {
  const hit = _GET_CACHE.get(key);
  if (hit && Date.now() - hit.ts < ttlMs) {
    return Promise.resolve(hit.data as T);
  }
  const existing = _INFLIGHT.get(key);
  if (existing) return existing as Promise<T>;
  const p = fetcher()
    .then((data) => {
      _GET_CACHE.set(key, { ts: Date.now(), data });
      _INFLIGHT.delete(key);
      return data;
    })
    .catch((err) => {
      _INFLIGHT.delete(key);
      throw err;
    });
  _INFLIGHT.set(key, p);
  return p;
}

export function getAuthToken(): string | null {
  try {
    return window.sessionStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setAuthToken(token: string | null): void {
  try {
    if (token) window.sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
    else window.sessionStorage.removeItem(TOKEN_STORAGE_KEY);
  } catch {
    // ignore storage restriction
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const token = getAuthToken();
  const res = await fetch(`${API_BASE}${path}`, {
    credentials: "include",
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(init?.headers || {}),
    },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    let msg = text;
    try {
      const parsed = JSON.parse(text);
      msg = parsed.detail || text;
    } catch {
      // keep raw
    }
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  baseUrl: API_BASE,
  health: () => request<Record<string, unknown>>("/health"),
  getAuthMe: () =>
    request<{
      authenticated: boolean;
      auth_enforced: boolean;
      local_demo_mode: boolean;
      user: { username: string; role: string; auth_mode: string } | null;
    }>("/auth/me"),
  login: async (username: string, password: string) => {
    const res = await request<{
      access_token: string;
      token_type: string;
      user: { username: string; role: string; auth_mode: string };
    }>("/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    });
    setAuthToken(res.access_token);
    return res;
  },
  logout: async () => {
    await request<{ status: string }>("/auth/logout", { method: "POST" }).catch(() => {});
    setAuthToken(null);
  },
  switchDemoRole: async (role: "analyst" | "auditor" | "admin") => {
    const res = await request<{
      access_token: string;
      token_type: string;
      user: { username: string; role: string; auth_mode: string };
    }>("/auth/demo-role", {
      method: "POST",
      body: JSON.stringify({ role }),
    });
    setAuthToken(res.access_token);
    return res;
  },
  getMetrics: (workspaceType: WorkspaceFilter = "all") =>
    request<MetricsOverview>(`/metrics?workspace_type=${encodeURIComponent(workspaceType)}`),
  getCases: (limit = 60, environment?: string) =>
    request<CaseSummary[]>(
      `/cases?limit=${limit}${environment ? `&environment=${encodeURIComponent(environment)}` : ""}`
    ),
  getDatasetSummary: () =>
    cachedGet<Record<string, unknown>>("dataset_summary", () => request<Record<string, unknown>>("/dataset/summary")),
  getCase: (caseId: string) => request<CaseBundle>(`/cases/${encodeURIComponent(caseId)}`),
  evaluateDecision: (payload: {
    case_id?: string;
    case_bundle?: CaseBundle;
    overrides?: SensitivityOverride;
    use_llm_extraction?: boolean;
    persist?: boolean;
    inject_fault_mode?: string | null;
    workspace_type?: string;
  }) =>
    request<DecisionAuditRecord>("/decisions/evaluate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  uploadDocument: (file: File, documentRole = "invoice") => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("document_role", documentRole);
    return request<DocumentUploadResponse>("/documents/upload", {
      method: "POST",
      body: fd,
    });
  },
  uploadDocumentBundle: (items: { file: File; role: string }[]) => {
    const fd = new FormData();
    const roles: string[] = [];
    for (const it of items) {
      fd.append("files", it.file);
      roles.push(it.role);
    }
    fd.append("roles_json", JSON.stringify(roles));
    return request<DocumentBundleUploadResponse>("/documents/upload-bundle", {
      method: "POST",
      body: fd,
    });
  },
  getDecisions: (limit = 100, workspaceType: WorkspaceFilter = "all") =>
    request<DecisionSummary[]>(
      `/decisions?limit=${limit}&workspace_type=${encodeURIComponent(workspaceType)}`
    ),
  getDecision: (id: string) => request<DecisionAuditRecord>(`/decisions/${encodeURIComponent(id)}`),
  getDecisionGraph: (id: string) => request<EvidenceGraphData>(`/decisions/${encodeURIComponent(id)}/graph`),
  verifyIntegrity: () => request<IntegrityVerifyResponse>("/audit/verify", { method: "POST" }),
  resetDemoWorkspace: () =>
    request<{ removed_demo_records: number; seeded_demo_records: number; preserved_live_records: number }>(
      "/workspace/reset-demo",
      { method: "POST" }
    ),
  submitFeedback: (
    decisionId: string,
    payload: {
      actual_invoice_validity: boolean;
      confirmed_fraud?: boolean | null;
      actual_policy_compliance: boolean;
      recommendation_appropriate?: boolean;
      corrected_decision: DecisionType;
      auditor_notes: string;
      verified_error_category?: string | null;
    }
  ) =>
    request<FeedbackRecordResponse>(`/decisions/${encodeURIComponent(decisionId)}/feedback`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getFeedback: (workspaceType: WorkspaceFilter = "all") =>
    request<Record<string, unknown>[]>(`/feedback?workspace_type=${encodeURIComponent(workspaceType)}`),
  runDemoFeedbackBatch: () =>
    request<{ newly_verified_count: number; recalibration: RecalibrateResponse }>("/feedback/demo-batch", {
      method: "POST",
    }),
  recalibrate: () => request<RecalibrateResponse>("/models/recalibrate", { method: "POST" }),
  getModelVersions: () => request<Record<string, unknown>>("/models/versions"),
  getExperiments: () =>
    cachedGet<Record<string, unknown>>("experiments", () => request<Record<string, unknown>>("/experiments/results")),
  getPolicies: () => request<{ config_version: string; policies: PolicyRule[] }>("/policies"),
  updatePolicy: (policyId: string, patch: Record<string, unknown>) =>
    request<PolicyRule>(`/policies/${encodeURIComponent(policyId)}`, {
      method: "PUT",
      body: JSON.stringify(patch),
    }),
};
