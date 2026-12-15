import React, { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  Clock,
  FileCheck2,
  Search,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { DecisionBadge, KpiCard, SectionCard } from "../components/Badges";
import type { DecisionType, MetricsOverview, WorkspaceFilter } from "../types";

export const OverviewPage: React.FC<{
  workspaceFilter: WorkspaceFilter;
  refreshTick?: number;
  onSelectDecision: (id: string) => void;
  onNavigateNew: () => void;
}> = ({ workspaceFilter, refreshTick = 0, onSelectDecision, onNavigateNew }) => {
  const [metrics, setMetrics] = useState<MetricsOverview | null>(null);
  const [datasetMeta, setDatasetMeta] = useState<Record<string, any> | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState<"ALL" | DecisionType>("ALL");
  const [search, setSearch] = useState("");

  useEffect(() => {
    setLoading(true);
    Promise.all([
      api.getMetrics(workspaceFilter),
      api.getDatasetSummary().catch(() => null),
    ])
      .then(([d, ds]) => {
        setMetrics(d);
        if (ds) setDatasetMeta(ds);
        setErr(null);
      })
      .catch((e) => setErr(e.message))
      .finally(() => setLoading(false));
  }, [workspaceFilter, refreshTick]);

  const filteredDecisions = useMemo(() => {
    const rows = metrics?.recent_decisions || [];
    return rows.filter((d) => {
      if (statusFilter !== "ALL" && d.final_decision !== statusFilter) return false;
      if (search.trim()) {
        const q = search.trim().toLowerCase();
        return (
          d.decision_id.toLowerCase().includes(q) ||
          d.invoice_id.toLowerCase().includes(q) ||
          d.vendor_id.toLowerCase().includes(q) ||
          d.case_id.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [metrics, statusFilter, search]);

  if (loading && !metrics) {
    return (
      <div className="bg-white border border-[#E2E8F0] rounded-xl p-10 text-center text-sm text-[#64748B]">
        Loading live decision telemetry...
      </div>
    );
  }

  if (err || !metrics) {
    return (
      <div className="bg-[#FEF2F2] border border-[#FECACA] rounded-xl p-6 text-sm text-[#B91C1C]">
        Failed to load dashboard overview: {err || "Backend API unreachable"}
      </div>
    );
  }

  const decColors: Record<string, string> = {
    APPROVE: "#16A34A",
    REJECT: "#DC2626",
    MANUAL_REVIEW: "#D97706",
  };

  const autoRate =
    metrics.total_decisions > 0 ? ((1 - metrics.manual_review_rate) * 100).toFixed(1) : "0.0";

  const bpiSummary = (datasetMeta?.summary || {}) as Record<string, any>;

  return (
    <div className="space-y-6">
      {/* Real-World Dataset Provenance Banner */}
      {bpiSummary.total_traces && (
        <div className="bg-white border border-[#E2E8F0] rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className="px-2 py-0.5 rounded-md bg-blue-50 text-[#2563EB] border border-blue-200 font-semibold">
              BPI Challenge 2019 (CC BY 4.0)
            </span>
            <span className="text-[#475569]">
              Primary training & evaluation corpus:{" "}
              <strong className="text-[#0F172A] tabular-nums">
                {Number(bpiSummary.total_traces).toLocaleString()}
              </strong>{" "}
              SAP PO line items ·{" "}
              <strong className="text-[#0F172A] tabular-nums">
                {Number(bpiSummary.total_events).toLocaleString()}
              </strong>{" "}
              events ·{" "}
              <strong className="text-[#0F172A] tabular-nums">
                {Number(bpiSummary.unique_vendors).toLocaleString()}
              </strong>{" "}
              vendors
            </span>
          </div>
          <span className="font-mono-code text-[11px] text-[#64748B]">
            DOI: 10.4121/uuid:d06aff4b · Active Model: XGBoost-Isotonic
          </span>
        </div>
      )}

      {/* 4 Primary KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <KpiCard
          label="Audited Decisions"
          value={metrics.total_decisions}
          sublabel={`${metrics.unique_cases_count ?? metrics.total_decisions} unique cases · ${metrics.approved_count} approved · ${metrics.rejected_count} rejected`}
          accent="blue"
          icon={<FileCheck2 className="w-4 h-4" />}
        />
        <KpiCard
          label="Automation Coverage"
          value={`${autoRate}%`}
          sublabel={`Avg calibrated conf ${(metrics.avg_confidence * 100).toFixed(1)}%`}
          accent="green"
          icon={<CheckCircle2 className="w-4 h-4" />}
        />
        <KpiCard
          label="Manual Review Escalations"
          value={metrics.manual_review_count}
          sublabel={`${(metrics.manual_review_rate * 100).toFixed(1)}% held for human audit`}
          accent="amber"
          icon={<Clock className="w-4 h-4" />}
        />
        <KpiCard
          label="Audit Chain Integrity"
          value={metrics.audit_integrity_valid ? "Verified" : "Tamper Alert"}
          sublabel={
            metrics.decision_accuracy_on_verified != null
              ? `Verified outcome accuracy ${(metrics.decision_accuracy_on_verified * 100).toFixed(1)}%`
              : `${metrics.verified_outcomes_count} verified post-audit outcomes`
          }
          accent={metrics.audit_integrity_valid ? "indigo" : "red"}
          icon={metrics.audit_integrity_valid ? <ShieldCheck className="w-4 h-4" /> : <XCircle className="w-4 h-4" />}
        />
      </div>

      {/* Subtle Secondary Governance Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 bg-white border border-[#E2E8F0] rounded-xl px-5 py-3.5 text-xs">
        <div>
          <span className="text-[#64748B]">Avg Risk Score</span>
          <div className="font-semibold text-[#0F172A] mt-0.5 tabular-nums">
            {(metrics.avg_risk_probability * 100).toFixed(1)}%
          </div>
        </div>
        <div>
          <span className="text-[#64748B]">Conflicts Intercepted</span>
          <div className="font-semibold text-[#0F172A] mt-0.5 tabular-nums">
            {metrics.total_contradictions_detected}
          </div>
        </div>
        <div>
          <span className="text-[#64748B]">Policy Violations</span>
          <div className="font-semibold text-[#0F172A] mt-0.5 tabular-nums">
            {metrics.total_policy_violations}
          </div>
        </div>
        <div>
          <span className="text-[#64748B]">Outcome Verification</span>
          <div className="font-semibold text-[#0F172A] mt-0.5 tabular-nums">
            {metrics.verified_outcomes_count} / {metrics.total_decisions}
          </div>
        </div>
      </div>

      {/* 2 Clean Side-by-Side Analytics Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <SectionCard
          title="Decision Distribution"
          subtitle="Final self-audited routing across active workspace"
        >
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={metrics.decision_distribution} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                <XAxis dataKey="name" tick={{ fill: "#475569", fontSize: 11 }} axisLine={{ stroke: "#E2E8F0" }} tickLine={false} />
                <YAxis tick={{ fill: "#64748B", fontSize: 11 }} axisLine={false} tickLine={false} allowDecimals={false} />
                <Tooltip
                  cursor={{ fill: "#F1F5F9" }}
                  contentStyle={{
                    backgroundColor: "#FFFFFF",
                    borderColor: "#E2E8F0",
                    borderRadius: "8px",
                    fontSize: "12px",
                    color: "#0F172A",
                    boxShadow: "0 4px 12px rgba(15,23,42,0.08)",
                  }}
                />
                <Bar dataKey="value" radius={[6, 6, 0, 0]} maxBarSize={56}>
                  {metrics.decision_distribution.map((entry) => (
                    <Cell key={entry.name} fill={decColors[entry.name] || "#2563EB"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard
          title="Calibrated ML Risk Score Distribution"
          subtitle="Predicted invalid-invoice probability buckets"
        >
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={metrics.risk_distribution} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                <XAxis dataKey="bucket" tick={{ fill: "#475569", fontSize: 11 }} axisLine={{ stroke: "#E2E8F0" }} tickLine={false} />
                <YAxis tick={{ fill: "#64748B", fontSize: 11 }} axisLine={false} tickLine={false} allowDecimals={false} />
                <Tooltip
                  cursor={{ fill: "#F1F5F9" }}
                  contentStyle={{
                    backgroundColor: "#FFFFFF",
                    borderColor: "#E2E8F0",
                    borderRadius: "8px",
                    fontSize: "12px",
                    color: "#0F172A",
                    boxShadow: "0 4px 12px rgba(15,23,42,0.08)",
                  }}
                />
                <Bar dataKey="count" fill="#2563EB" radius={[6, 6, 0, 0]} maxBarSize={48} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>
      </div>

      {/* Filterable Recent Decisions Table */}
      <SectionCard
        title="Recent Evaluated Invoices"
        subtitle="Click any record to inspect evidence provenance, NLI conflicts, SHAP features, and self-audit checks"
        rightAction={
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[#94A3B8] absolute left-2.5 top-2" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search ID or vendor..."
                className="pl-8 pr-3 py-1 text-xs border border-[#E2E8F0] rounded-lg bg-[#F8FAFC] text-[#0F172A] focus:outline-none focus:border-[#2563EB]"
              />
            </div>
            <div className="inline-flex bg-[#F1F5F9] p-0.5 rounded-lg border border-[#E2E8F0] text-[11px]">
              {(["ALL", "APPROVE", "MANUAL_REVIEW", "REJECT"] as const).map((st) => (
                <button
                  key={st}
                  type="button"
                  onClick={() => setStatusFilter(st)}
                  className={`px-2 py-1 rounded-md font-medium transition-colors ${
                    statusFilter === st ? "bg-white text-[#0F172A] shadow-2xs" : "text-[#64748B] hover:text-[#0F172A]"
                  }`}
                >
                  {st === "ALL" ? "All" : st}
                </button>
              ))}
            </div>
          </div>
        }
      >
        {filteredDecisions.length === 0 ? (
          <div className="py-8 text-center space-y-2">
            <AlertTriangle className="w-6 h-6 text-[#D97706] mx-auto" />
            <p className="text-sm text-[#475569]">No decisions match the current filter.</p>
            <button
              type="button"
              onClick={onNavigateNew}
              className="text-xs font-semibold text-[#2563EB] hover:underline"
            >
              Evaluate a new invoice bundle →
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto -mx-5 px-5">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-[#E2E8F0] text-[#64748B] uppercase text-[11px]">
                  <th className="py-2.5 pr-4 font-semibold">Decision ID</th>
                  <th className="py-2.5 pr-4 font-semibold">Invoice / Case</th>
                  <th className="py-2.5 pr-4 font-semibold">Vendor</th>
                  <th className="py-2.5 pr-4 font-semibold text-right">Amount</th>
                  <th className="py-2.5 pr-4 font-semibold text-right">Risk</th>
                  <th className="py-2.5 pr-4 font-semibold text-right">Confidence</th>
                  <th className="py-2.5 pr-4 font-semibold">Final Decision</th>
                  <th className="py-2.5 pr-4 font-semibold">Outcome</th>
                  <th className="py-2.5 text-right font-semibold">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F1F5F9]">
                {filteredDecisions.map((d) => (
                  <tr
                    key={d.decision_id}
                    onClick={() => onSelectDecision(d.decision_id)}
                    className="hover:bg-[#F8FAFC] cursor-pointer transition-colors"
                  >
                    <td className="py-3 pr-4 font-mono-code text-[11px] font-medium text-[#2563EB]">
                      {d.decision_id}
                    </td>
                    <td className="py-3 pr-4">
                      <div className="flex items-center gap-1.5">
                        <span className="font-semibold text-[#0F172A]">{d.invoice_id}</span>
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-semibold border ${
                            d.workspace_type === "real_world"
                              ? "bg-blue-50 text-[#2563EB] border-blue-200"
                              : d.workspace_type === "live"
                              ? "bg-emerald-50 text-[#15803D] border-emerald-200"
                              : "bg-slate-100 text-[#475569] border-slate-200"
                          }`}
                        >
                          {d.workspace_type === "real_world"
                            ? "BPI 2019"
                            : d.workspace_type === "live"
                            ? "Live"
                            : d.workspace_type === "simulation"
                            ? "What-If"
                            : "Sandbox"}
                        </span>
                      </div>
                      <div className="text-[11px] text-[#64748B]">{d.case_id}</div>
                    </td>
                    <td className="py-3 pr-4 text-[#475569]">{d.vendor_id}</td>
                    <td className="py-3 pr-4 text-right font-medium text-[#0F172A] tabular-nums">
                      {d.invoice_amount.toLocaleString(undefined, { maximumFractionDigits: 2 })}
                    </td>
                    <td className="py-3 pr-4 text-right tabular-nums text-[#475569]">
                      {(d.risk_probability * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 pr-4 text-right tabular-nums font-medium text-[#0F172A]">
                      {(d.decision_confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 pr-4">
                      <DecisionBadge decision={d.final_decision} />
                    </td>
                    <td className="py-3 pr-4">
                      <span
                        className={`text-[11px] font-medium px-2 py-0.5 rounded-md ${
                          d.outcome_status === "VERIFIED"
                            ? "bg-[#ECFDF5] text-[#15803D]"
                            : "bg-slate-100 text-[#64748B]"
                        }`}
                      >
                        {d.outcome_status === "VERIFIED" ? "Verified" : "Pending"}
                      </span>
                    </td>
                    <td className="py-3 text-right">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelectDecision(d.decision_id);
                        }}
                        className="inline-flex items-center gap-1 text-xs font-semibold text-[#2563EB] hover:text-blue-800"
                      >
                        <span>Trace</span>
                        <ArrowUpRight className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </SectionCard>
    </div>
  );
};
