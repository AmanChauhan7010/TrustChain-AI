import React, { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  FilePlus2,
  GitBranch,
  LayoutDashboard,
  Menu,
  MessageSquare,
  RotateCcw,
  Scale,
  ShieldCheck,
  Sparkles,
  UserCheck,
  X,
} from "lucide-react";
import { api } from "./api";
import { GUIDED_DEMO_STEPS, GuidedDemoDrawer, type DemoStep, type PageKey } from "./components/GuidedDemoDrawer";
import { AuditCenterPage } from "./pages/AuditCenterPage";
import { DecisionIntelligencePage } from "./pages/DecisionIntelligencePage";
import { EvidenceExplorerPage } from "./pages/EvidenceExplorerPage";
import { ModelPerformancePage } from "./pages/ModelPerformancePage";
import { NewDecisionPage } from "./pages/NewDecisionPage";
import { OutcomeFeedbackPage } from "./pages/OutcomeFeedbackPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PolicyManagementPage } from "./pages/PolicyManagementPage";
import type { DecisionAuditRecord, WorkspaceFilter } from "./types";

interface NavGroup {
  section: string;
  items: { key: PageKey; label: string; icon: React.ReactNode }[];
}

const NAV_GROUPS: NavGroup[] = [
  {
    section: "WORKSPACE",
    items: [
      { key: "overview", label: "Overview", icon: <LayoutDashboard className="w-4 h-4" /> },
      { key: "new", label: "Evaluate Invoice", icon: <FilePlus2 className="w-4 h-4" /> },
      { key: "intelligence", label: "Decision Intelligence", icon: <Activity className="w-4 h-4" /> },
      { key: "graph", label: "Evidence Explorer", icon: <GitBranch className="w-4 h-4" /> },
    ],
  },
  {
    section: "GOVERNANCE",
    items: [
      { key: "audit", label: "Audit Center", icon: <ShieldCheck className="w-4 h-4" /> },
      { key: "policies", label: "Policy Rules", icon: <Scale className="w-4 h-4" /> },
      { key: "feedback", label: "Outcome Feedback", icon: <MessageSquare className="w-4 h-4" /> },
    ],
  },
  {
    section: "AI ANALYTICS",
    items: [
      { key: "performance", label: "Model Performance", icon: <BarChart3 className="w-4 h-4" /> },
    ],
  },
];

const PAGE_TITLES: Record<PageKey, { title: string; subtitle: string }> = {
  overview: {
    title: "Executive Decision Overview",
    subtitle: "Live audit KPIs, verification coverage, and tamper-evident decision stream",
  },
  new: {
    title: "Evaluate Invoice & Bundles",
    subtitle: "Multi-document procurement ingestion without fabricated defaults & What-If sandbox",
  },
  intelligence: {
    title: "Decision Intelligence Trace",
    subtitle: "Evidence provenance, policy compliance, DeBERTa NLI conflicts, SHAP & Self-Audit",
  },
  graph: {
    title: "Hierarchical Evidence Explorer",
    subtitle: "Interactive left-to-right provenance DAG linking SHA-256 sources to final verdicts",
  },
  audit: {
    title: "Audit & Tamper Integrity Center",
    subtitle: "Schema v2.0 SHA-256 hash-chain verification and independent evidence hash validation",
  },
  policies: {
    title: "Enterprise Policy Rules",
    subtitle: "Versioned YAML compliance controls governing approval, rejection, and escalation",
  },
  feedback: {
    title: "Outcome Feedback & Calibration",
    subtitle: "Post-decision error attribution and 5-gate validation-locked model promotion",
  },
  performance: {
    title: "Scientific Model Performance",
    subtitle: "Held-out evaluation, calibration curves, ablation, fault injection & external benchmarks",
  },
};

export default function App() {
  const [page, setPage] = useState<PageKey>("overview");
  const [selectedDecisionId, setSelectedDecisionId] = useState<string | null>(null);
  const [workspaceFilter, setWorkspaceFilter] = useState<WorkspaceFilter>("all");
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [demoOpen, setDemoOpen] = useState(false);
  const [demoStepIdx, setDemoStepIdx] = useState(0);
  const [health, setHealth] = useState<Record<string, unknown> | null>(null);
  const [preselectCaseId, setPreselectCaseId] = useState<string | null>(null);
  const [resetBusy, setResetBusy] = useState(false);
  const [refreshTick, setRefreshTick] = useState(0);
  const [authInfo, setAuthInfo] = useState<{
    authenticated: boolean;
    auth_enforced: boolean;
    local_demo_mode: boolean;
    user: { username: string; role: string; auth_mode: string } | null;
  } | null>(null);
  const [loginOpen, setLoginOpen] = useState(false);
  const [loginUser, setLoginUser] = useState("");
  const [loginPass, setLoginPass] = useState("");
  const [loginErr, setLoginErr] = useState<string | null>(null);

  const loadAuth = () => {
    api
      .getAuthMe()
      .then((res) => {
        setAuthInfo(res);
        if (res.auth_enforced && !res.authenticated) {
          setLoginOpen(true);
        }
      })
      .catch(() => {});
  };

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
    loadAuth();
  }, []);

  const handleLoginSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoginErr(null);
    try {
      await api.login(loginUser, loginPass);
      setLoginUser("");
      setLoginPass("");
      setLoginOpen(false);
      loadAuth();
      setRefreshTick((t) => t + 1);
    } catch (err: unknown) {
      setLoginErr(err instanceof Error ? err.message : "Authentication failed");
    }
  };

  const handleLogout = async () => {
    await api.logout();
    loadAuth();
    setRefreshTick((t) => t + 1);
  };

  const handleSwitchDemoRole = async (role: "analyst" | "auditor" | "admin") => {
    await api.switchDemoRole(role);
    loadAuth();
    setRefreshTick((t) => t + 1);
  };

  const handleSelectDecision = (id: string) => {
    setSelectedDecisionId(id);
    setPage("intelligence");
  };

  const handleEvaluated = (rec: DecisionAuditRecord) => {
    setSelectedDecisionId(rec.decision_id);
    setRefreshTick((t) => t + 1);
  };

  const handleDemoStep = async (step: DemoStep) => {
    const idx = GUIDED_DEMO_STEPS.findIndex((s) => s.step === step.step);
    if (idx >= 0) setDemoStepIdx(idx);
    if (step.caseId) {
      try {
        const list = await api.getDecisions(100, "all");
        const existing = list.find((d) => d.case_id === step.caseId);
        if (existing) {
          setSelectedDecisionId(existing.decision_id);
        } else {
          const rec = await api.evaluateDecision({ case_id: step.caseId, persist: true });
          setSelectedDecisionId(rec.decision_id);
        }
      } catch {
        // fallback cleanly to page navigation
      }
    }
    if (step.step === 5) {
      setPreselectCaseId("DEMO-002");
    }
    setPage(step.page);
    setMobileNavOpen(false);
  };

  const handleResetDemo = async () => {
    setResetBusy(true);
    try {
      await api.resetDemoWorkspace();
      setRefreshTick((t) => t + 1);
    } finally {
      setResetBusy(false);
    }
  };

  const pageMeta = PAGE_TITLES[page];

  const SidebarContent = (
    <div className="flex flex-col h-full bg-white border-r border-[#E2E8F0]">
      <div className="px-5 py-4 border-b border-[#E2E8F0] flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-[#2563EB] flex items-center justify-center shadow-xs">
            <ShieldCheck className="w-4 h-4 text-white" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-[#0F172A]">TrustChain AI</div>
            <div className="text-[10px] font-medium text-[#64748B]">Decision Intelligence</div>
          </div>
        </div>
        <button
          type="button"
          onClick={() => setMobileNavOpen(false)}
          className="md:hidden p-1.5 rounded-lg text-slate-500 hover:bg-slate-100"
          aria-label="Close navigation"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <nav className="p-3 space-y-5 flex-1 overflow-y-auto">
        {NAV_GROUPS.map((group) => (
          <div key={group.section}>
            <div className="px-3 mb-1.5 text-[10px] font-bold tracking-wider uppercase text-[#64748B]">
              {group.section}
            </div>
            <div className="space-y-0.5">
              {group.items.map((item) => {
                const active = page === item.key;
                return (
                  <button
                    key={item.key}
                    type="button"
                    onClick={() => {
                      setPage(item.key);
                      setMobileNavOpen(false);
                    }}
                    className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-[13px] font-medium transition-colors ${
                      active
                        ? "bg-blue-50 text-[#2563EB] border border-blue-200/80 shadow-2xs"
                        : "text-[#475569] hover:text-[#0F172A] hover:bg-slate-100/80 border border-transparent"
                    }`}
                  >
                    <span className={active ? "text-[#2563EB]" : "text-[#64748B]"}>{item.icon}</span>
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      <div className="p-4 border-t border-[#E2E8F0] space-y-2 bg-slate-50/70">
        <div className="flex items-center justify-between text-[11px]">
          <span className="font-semibold text-[#0F172A]">Runtime Engine</span>
          <span
            className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10px] font-semibold ${
              health?.status === "healthy"
                ? "bg-[#ECFDF5] text-[#15803D]"
                : "bg-slate-200 text-slate-600"
            }`}
          >
            <span className="w-1.5 h-1.5 rounded-full bg-current" />
            {health?.status === "healthy" ? "Online" : "Checking"}
          </span>
        </div>
        <div className="text-[11px] text-[#64748B]">
          Mode: {health?.offline_mode ? "Local Offline" : String(health?.llm_provider || "Local")}
        </div>
        {health && (
          <div
            className={`text-[10px] font-medium px-2 py-0.5 rounded ${
              health.nli_status === "DEGRADED_HEURISTIC_FALLBACK"
                ? "bg-[#FFFBEB] text-[#B45309] border border-[#FDE68A]"
                : "bg-slate-100 text-[#475569]"
            }`}
          >
            NLI: {health.nli_status === "DEGRADED_HEURISTIC_FALLBACK" ? "Fallback Heuristic Active" : "DeBERTa NLI Ready"}
          </div>
        )}
        <div className="text-[10px] text-[#94A3B8]">TrustChain AI · Decision Support</div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#0F172A] flex">
      {/* Desktop Sidebar */}
      <aside className="hidden md:block w-62 shrink-0 sticky top-0 h-screen">{SidebarContent}</aside>

      {/* Mobile Drawer Sidebar */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 md:hidden flex">
          <div className="w-64 h-full shadow-xl">{SidebarContent}</div>
          <div className="flex-1 bg-slate-900/30 backdrop-blur-xs" onClick={() => setMobileNavOpen(false)} />
        </div>
      )}

      {/* Main Content Shell */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Sticky Clean White Top Bar */}
        <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-[#E2E8F0] px-4 sm:px-6 lg:px-8 h-14 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              className="md:hidden p-1.5 rounded-lg border border-[#E2E8F0] text-slate-600 hover:bg-slate-50"
              aria-label="Open menu"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="min-w-0">
              <h1 className="text-sm sm:text-base font-semibold text-[#0F172A] truncate">
                {pageMeta.title}
              </h1>
              <p className="hidden sm:block text-[11px] text-[#64748B] truncate">{pageMeta.subtitle}</p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {/* Workspace Filter (All / BPI 2019 / Sandbox / Live) */}
            <div
              className="hidden sm:inline-flex items-center bg-[#F1F5F9] p-0.5 rounded-lg border border-[#E2E8F0] text-xs"
              title="Filter records by dataset & workspace environment"
            >
              {(
                [
                  { id: "all", label: "All" },
                  { id: "real_world", label: "BPI 2019" },
                  { id: "demo", label: "Sandbox" },
                  { id: "live", label: "Live" },
                ] as { id: WorkspaceFilter; label: string }[]
              ).map((w) => (
                <button
                  key={w.id}
                  type="button"
                  onClick={() => setWorkspaceFilter(w.id)}
                  className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${
                    workspaceFilter === w.id
                      ? "bg-white text-[#0F172A] shadow-2xs"
                      : "text-[#64748B] hover:text-[#0F172A]"
                  }`}
                >
                  {w.label}
                </button>
              ))}
            </div>

            {workspaceFilter === "demo" && (
              <button
                type="button"
                disabled={resetBusy}
                onClick={handleResetDemo}
                className="hidden md:inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[#E2E8F0] bg-white hover:bg-slate-50 text-xs font-medium text-[#475569]"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>{resetBusy ? "Resetting..." : "Reset Demo"}</span>
              </button>
            )}

            <button
              type="button"
              onClick={() => setDemoOpen((o) => !o)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-indigo-50 hover:bg-indigo-100 text-[#4F46E5] border border-indigo-200 text-xs font-semibold transition-colors"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Guided Demo</span>
              <span className="sm:hidden">Tour</span>
            </button>

            <button
              type="button"
              onClick={() => setPage("new")}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#2563EB] hover:bg-blue-700 text-white text-xs font-semibold shadow-2xs transition-colors"
            >
              <FilePlus2 className="w-3.5 h-3.5" />
              <span className="hidden md:inline">Evaluate Invoice</span>
            </button>

            {authInfo?.local_demo_mode && (
              <select
                aria-label="Demo Role Switcher"
                value={authInfo.user?.role || "admin"}
                onChange={(e) => handleSwitchDemoRole(e.target.value as "analyst" | "auditor" | "admin")}
                className="hidden lg:inline-block text-[11px] font-medium border border-[#E2E8F0] rounded-lg px-2 py-1.5 bg-[#FFFBEB] text-[#B45309]"
                title="Local Demo Mode Persona Switcher (disabled in production)"
              >
                <option value="analyst">Demo: Analyst</option>
                <option value="auditor">Demo: Auditor</option>
                <option value="admin">Demo: Admin</option>
              </select>
            )}

            {authInfo?.authenticated ? (
              <button
                type="button"
                onClick={handleLogout}
                className="hidden sm:inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] hover:bg-slate-100 text-[11px] font-medium text-[#0F172A]"
                title={`Signed in as ${authInfo.user?.username} (${authInfo.user?.role}) — click to sign out`}
              >
                <UserCheck className="w-3.5 h-3.5 text-[#15803D]" />
                <span className="capitalize">{authInfo.user?.role}</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => setLoginOpen(true)}
                className="hidden sm:inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[#E2E8F0] bg-white hover:bg-slate-50 text-[11px] font-medium text-[#475569]"
              >
                Sign In
              </button>
            )}
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1440px] w-full mx-auto">
          {page === "overview" && (
            <OverviewPage
              workspaceFilter={workspaceFilter}
              refreshTick={refreshTick}
              onSelectDecision={handleSelectDecision}
              onNavigateNew={() => setPage("new")}
            />
          )}
          {page === "new" && (
            <NewDecisionPage
              preselectCaseId={preselectCaseId}
              onEvaluated={handleEvaluated}
              onOpenIntelligence={(id) => {
                setSelectedDecisionId(id);
                setPage("intelligence");
              }}
            />
          )}
          {page === "intelligence" && (
            <DecisionIntelligencePage
              decisionId={selectedDecisionId}
              workspaceFilter={workspaceFilter}
              onSelectDecision={setSelectedDecisionId}
              onOpenGraph={(id) => {
                setSelectedDecisionId(id);
                setPage("graph");
              }}
            />
          )}
          {page === "graph" && (
            <EvidenceExplorerPage
              decisionId={selectedDecisionId}
              workspaceFilter={workspaceFilter}
              onSelectDecision={setSelectedDecisionId}
            />
          )}
          {page === "audit" && (
            <AuditCenterPage
              workspaceFilter={workspaceFilter}
              onSelectDecision={handleSelectDecision}
            />
          )}
          {page === "feedback" && (
            <OutcomeFeedbackPage
              selectedDecisionId={selectedDecisionId}
              workspaceFilter={workspaceFilter}
              onSelectDecision={setSelectedDecisionId}
            />
          )}
          {page === "performance" && <ModelPerformancePage />}
          {page === "policies" && <PolicyManagementPage />}
        </main>
      </div>

      <GuidedDemoDrawer
        open={demoOpen}
        currentStep={demoStepIdx}
        onClose={() => setDemoOpen(false)}
        onSelectStep={handleDemoStep}
      />

      {loginOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 backdrop-blur-xs p-4">
          <form
            onSubmit={handleLoginSubmit}
            className="w-full max-w-sm bg-white border border-[#E2E8F0] rounded-2xl p-6 shadow-xl space-y-4"
          >
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-bold text-[#0F172A]">Sign In to TrustChain AI</h2>
              {!authInfo?.auth_enforced && (
                <button
                  type="button"
                  onClick={() => setLoginOpen(false)}
                  className="p-1 rounded-lg text-slate-400 hover:bg-slate-100"
                >
                  <X className="w-4 h-4" />
                </button>
              )}
            </div>
            {loginErr && (
              <div className="p-2.5 rounded-lg bg-[#FEF2F2] border border-[#FECACA] text-xs text-[#B91C1C]">
                {loginErr}
              </div>
            )}
            <label className="block space-y-1 text-xs">
              <span className="font-semibold text-[#0F172A]">Username</span>
              <input
                type="text"
                required
                value={loginUser}
                onChange={(e) => setLoginUser(e.target.value)}
                className="w-full px-3 py-2 border border-[#E2E8F0] rounded-lg bg-[#F8FAFC]"
              />
            </label>
            <label className="block space-y-1 text-xs">
              <span className="font-semibold text-[#0F172A]">Password</span>
              <input
                type="password"
                required
                value={loginPass}
                onChange={(e) => setLoginPass(e.target.value)}
                className="w-full px-3 py-2 border border-[#E2E8F0] rounded-lg bg-[#F8FAFC]"
              />
            </label>
            <button
              type="submit"
              className="w-full py-2 rounded-lg bg-[#2563EB] hover:bg-blue-700 text-white text-xs font-semibold"
            >
              Authenticate
            </button>
          </form>
        </div>
      )}
    </div>
  );
}
