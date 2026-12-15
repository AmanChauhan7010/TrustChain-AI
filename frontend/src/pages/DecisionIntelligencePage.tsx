import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Copy,
  Download,
  FileText,
  GitBranch,
  Info,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import {
  DecisionBadge,
  OriginBadge,
  PolicyStatusBadge,
  SectionCard,
  SeverityBadge,
} from "../components/Badges";
import type { DecisionAuditRecord, DecisionSummary, WorkspaceFilter } from "../types";

type DetailTab = "summary" | "policies" | "conflicts" | "shap" | "audit";

export const DecisionIntelligencePage: React.FC<{
  decisionId: string | null;
  workspaceFilter: WorkspaceFilter;
  onSelectDecision: (id: string) => void;
  onOpenGraph: (id: string) => void;
}> = ({ decisionId, workspaceFilter, onSelectDecision, onOpenGraph }) => {
  const [decisions, setDecisions] = useState<DecisionSummary[]>([]);
  const [record, setRecord] = useState<DecisionAuditRecord | null>(null);
  const [tab, setTab] = useState<DetailTab>("summary");
  const [loading, setLoading] = useState(true);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    api
      .getDecisions(60, workspaceFilter)
      .then((list) => {
        setDecisions(list);
        if (!decisionId && list.length > 0) {
          onSelectDecision(list[0].decision_id);
        }
      })
      .catch(() => {});
  }, [workspaceFilter]);

  useEffect(() => {
    if (!decisionId) {
      setLoading(false);
      return;
    }
    setLoading(true);
    api
      .getDecision(decisionId)
      .then(setRecord)
      .finally(() => setLoading(false));
  }, [decisionId]);

  const copyJson = () => {
    if (!record) return;
    navigator.clipboard.writeText(JSON.stringify(record, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  if (loading) {
    return (
      <div className="bg-white border border-[#E2E8F0] rounded-xl p-10 text-center text-sm text-[#64748B]">
        Loading decision trace...
      </div>
    );
  }

  if (!record) {
    return (
      <div className="bg-white border border-[#E2E8F0] rounded-xl p-10 text-center text-sm text-[#64748B]">
        Select a decision record to inspect its provenance, policy compliance, and audit trace.
      </div>
    );
  }

  const shapData = record.risk_prediction.top_features.slice(0, 10).map((f) => ({
    feature: f.feature.replace(/_/g, " "),
    shap_value: Number(f.shap_value.toFixed(4)),
    rawValue: f.value,
  }));

  const isAbstentionScope = record.confidence_estimate.components?.abstention_scope_flag === 1;

  return (
    <div className="space-y-6">
      {/* Decision Selector + Export Controls */}
      <div className="bg-white border border-[#E2E8F0] rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <span className="text-xs font-semibold text-[#64748B] shrink-0">Active Record:</span>
          <select
            value={record.decision_id}
            onChange={(e) => onSelectDecision(e.target.value)}
            className="text-xs font-medium border border-[#E2E8F0] rounded-lg px-3 py-1.5 bg-[#F8FAFC] text-[#0F172A] max-w-xs sm:max-w-md"
          >
            {decisions.map((d) => (
              <option key={d.decision_id} value={d.decision_id}>
                {d.decision_id} · {d.invoice_id} ({d.final_decision})
              </option>
            ))}
          </select>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => onOpenGraph(record.decision_id)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#2563EB] hover:bg-blue-700 text-white text-xs font-semibold"
          >
            <GitBranch className="w-3.5 h-3.5" />
            <span>View Evidence Graph</span>
          </button>
          <a
            href={`${api.baseUrl}/decisions/${encodeURIComponent(record.decision_id)}/export?format=json`}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[#E2E8F0] bg-white hover:bg-slate-50 text-xs font-medium text-[#0F172A]"
          >
            <Download className="w-3.5 h-3.5" />
            <span>JSON</span>
          </a>
          <a
            href={`${api.baseUrl}/decisions/${encodeURIComponent(record.decision_id)}/export?format=report`}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[#E2E8F0] bg-white hover:bg-slate-50 text-xs font-medium text-[#0F172A]"
          >
            <FileText className="w-3.5 h-3.5" />
            <span>Report</span>
          </a>
        </div>
      </div>

      {/* Decision Hero Banner */}
      <div className="bg-white border border-[#E2E8F0] rounded-xl p-5 shadow-2xs space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono-code text-xs font-semibold text-[#2563EB]">{record.decision_id}</span>
              <span className="text-xs text-[#94A3B8]">•</span>
              <span className="text-xs text-[#64748B]">Case {record.case_id}</span>
              <span className="text-xs px-2 py-0.5 rounded bg-slate-100 text-[#475569] font-medium">
                Schema v{record.hash_schema_version || "2.0"}
              </span>
              <span
                className={`text-xs px-2 py-0.5 rounded font-semibold border ${
                  record.workspace_type === "real_world"
                    ? "bg-blue-50 text-[#2563EB] border-blue-200"
                    : record.workspace_type === "live"
                    ? "bg-emerald-50 text-[#15803D] border-emerald-200"
                    : "bg-slate-100 text-[#475569] border-slate-200"
                }`}
              >
                {record.workspace_type === "real_world"
                  ? "Real BPI Challenge 2019"
                  : record.workspace_type === "live"
                  ? "User-Submitted Live"
                  : record.workspace_type === "simulation"
                  ? "Simulation Sandbox"
                  : "Synthetic Testing Sandbox"}
              </span>
            </div>
            <div className="pt-1 flex flex-wrap items-center gap-3">
              <DecisionBadge decision={record.final_decision} size="lg" />
              <span className="text-xs text-[#475569]">
                Evaluated in <strong className="text-[#0F172A] tabular-nums">{record.inference_latency_ms} ms</strong>
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div className="px-3.5 py-2.5 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0]">
              <div className="text-[11px] text-[#64748B]" title="Calibrated P(Invalid/Fraud Invoice)">
                ML Risk Prob
              </div>
              <div className="text-base font-bold text-[#0F172A] tabular-nums mt-0.5">
                {(record.risk_prediction.invalid_invoice_probability * 100).toFixed(1)}%
              </div>
              <div className="text-[10px] text-[#64748B]">{record.risk_prediction.predicted_risk_band} (Invalid risk)</div>
            </div>
            <div className="px-3.5 py-2.5 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0]">
              <div
                className="text-[11px] text-[#64748B]"
                title={
                  isAbstentionScope
                    ? "Calibrated readiness to escalate vs auto-decide (not approval accuracy probability)"
                    : "Calibrated decision reliability estimate"
                }
              >
                {isAbstentionScope ? "Abstention Readiness" : "Decision Confidence"}
              </div>
              <div className="text-base font-bold text-[#0F172A] tabular-nums mt-0.5">
                {(record.confidence_estimate.decision_confidence * 100).toFixed(1)}%
              </div>
              <div className="text-[10px] text-[#64748B]">
                {record.confidence_estimate.confidence_band}
                {isAbstentionScope ? " · Escalate check" : ""}
              </div>
            </div>
            <div className="px-3.5 py-2.5 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0]">
              <div className="text-[11px] text-[#64748B]">Completeness</div>
              <div className="text-base font-bold text-[#0F172A] tabular-nums mt-0.5">
                {(record.confidence_estimate.evidence_completeness * 100).toFixed(0)}%
              </div>
              <div className="text-[10px] text-[#64748B]">{record.missing_information.length} missing</div>
            </div>
            <div className="px-3.5 py-2.5 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0]">
              <div className="text-[11px] text-[#64748B]">Self-Audit Gate</div>
              <div className="text-base font-bold mt-0.5 flex items-center gap-1">
                {record.audit_findings.audit_passed ? (
                  <span className="text-[#15803D]">PASSED</span>
                ) : (
                  <span className="text-[#B45309]">INTERVENED</span>
                )}
              </div>
              <div className="text-[10px] text-[#64748B]">{record.audit_findings.checks.length} checks</div>
            </div>
          </div>
        </div>

        {/* Provisional -> Self-Audit -> Final Decision Strip */}
        <div className="p-3.5 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] flex flex-wrap items-center justify-between gap-3 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[#64748B] font-medium">Audit Journey:</span>
            <span className="font-semibold text-[#0F172A]">Provisional:</span>
            <DecisionBadge decision={record.provisional_decision} />
            <span className="text-[#94A3B8]">→</span>
            <span className="font-semibold text-[#4F46E5]">Independent Self-Auditor ({record.audit_findings.checks.length} checks)</span>
            <span className="text-[#94A3B8]">→</span>
            <span className="font-semibold text-[#0F172A]">Final:</span>
            <DecisionBadge decision={record.final_decision} />
          </div>
          {record.audit_findings.override_applied && (
            <span className="text-xs font-semibold text-[#B45309]">
              Override: {record.audit_findings.override_reason}
            </span>
          )}
        </div>
      </div>

      {/* 5 Sub-Tabs */}
      <div className="flex flex-wrap gap-1.5 border-b border-[#E2E8F0] pb-2">
        {(
          [
            { key: "summary", label: "Summary & Rationale" },
            { key: "policies", label: `Policy Rules (${record.policy_evaluations.length})` },
            { key: "conflicts", label: `Contradictions & NLI (${record.contradictions.length})` },
            { key: "shap", label: "Risk & SHAP Attribution" },
            { key: "audit", label: `Self-Audit & Trace (${record.audit_findings.checks.length})` },
          ] as { key: DetailTab; label: string }[]
        ).map((t) => (
          <button
            key={t.key}
            type="button"
            onClick={() => setTab(t.key)}
            className={`px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors ${
              tab === t.key
                ? "bg-[#2563EB] text-white shadow-2xs"
                : "bg-white border border-[#E2E8F0] text-[#475569] hover:text-[#0F172A]"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {tab === "summary" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <SectionCard title="Decision Rationale & Required Actions">
            <div className="space-y-3 text-xs">
              {record.decision_rationale.map((line, i) => (
                <div key={i} className="flex items-start gap-2.5 p-2.5 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0]">
                  <CheckCircle2 className="w-4 h-4 text-[#2563EB] shrink-0 mt-0.5" />
                  <span className="text-[#0F172A] leading-relaxed">{line}</span>
                </div>
              ))}
              {record.required_human_actions.length > 0 && (
                <div className="pt-2 space-y-2">
                  <div className="font-semibold text-[#B45309] uppercase text-[11px] tracking-wider">
                    Required Human Actions
                  </div>
                  {record.required_human_actions.map((act, i) => (
                    <div key={i} className="p-2.5 rounded-lg bg-[#FFFBEB] border border-[#FDE68A] text-[#92400E]">
                      {act}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </SectionCard>

          <SectionCard title="Missing Information & Source Provenance">
            <div className="space-y-4 text-xs">
              {record.missing_information.length === 0 ? (
                <div className="p-3 rounded-lg bg-[#ECFDF5] border border-[#BBF7D0] text-[#15803D] font-medium">
                  All mandatory supporting records verified (no missing critical slots).
                </div>
              ) : (
                <div className="space-y-2">
                  {record.missing_information.map((m, i) => (
                    <div key={i} className="p-2.5 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] flex items-start justify-between gap-2">
                      <div>
                        <div className="font-semibold text-[#0F172A]">{m.field_name}</div>
                        <p className="text-[#475569] mt-0.5">{m.explanation}</p>
                      </div>
                      <SeverityBadge severity={m.severity} />
                    </div>
                  ))}
                </div>
              )}

              <div className="pt-2 border-t border-[#E2E8F0]">
                <div className="font-semibold text-[#0F172A] mb-2">Evidence Claims Sample ({record.evidence_objects.length} total)</div>
                <div className="max-h-56 overflow-y-auto space-y-1.5">
                  {record.evidence_objects.slice(0, 12).map((ev) => (
                    <div
                      key={ev.evidence_id}
                      className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded bg-white border border-[#E2E8F0]"
                    >
                      <div className="min-w-0">
                        <span className="font-mono-code text-[11px] font-medium text-[#0F172A]">
                          {ev.field_name}
                        </span>
                        <span className="text-[#64748B] ml-2 truncate">{String(ev.extracted_value)}</span>
                      </div>
                      <OriginBadge origin={ev.evidence_origin} verificationStatus={ev.verification_status} />
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </SectionCard>
        </div>
      )}

      {tab === "policies" && (
        <SectionCard title="Enterprise Policy Compliance Matrix" subtitle={`Config Version v${record.policy_config_version}`}>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-[#E2E8F0] text-[#64748B] uppercase text-[11px]">
                  <th className="py-2 pr-3">Policy</th>
                  <th className="py-2 pr-3">Version</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">Type</th>
                  <th className="py-2">Evaluation Detail</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F1F5F9]">
                {record.policy_evaluations.map((p) => (
                  <tr key={p.policy_id} className="hover:bg-[#F8FAFC]">
                    <td className="py-2.5 pr-3">
                      <div className="font-semibold text-[#0F172A]">{p.policy_id}</div>
                      <div className="text-[11px] text-[#64748B]">{p.policy_name}</div>
                    </td>
                    <td className="py-2.5 pr-3 font-mono-code text-[11px] text-[#64748B]">v{p.version}</td>
                    <td className="py-2.5 pr-3">
                      <PolicyStatusBadge status={p.status} />
                    </td>
                    <td className="py-2.5 pr-3">
                      <span className="text-[11px] font-medium text-[#475569]">
                        {p.is_hard_block ? "Hard Block" : "Escalation Rule"}
                      </span>
                    </td>
                    <td className="py-2.5 text-[#475569]">{p.explanation}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      )}

      {tab === "conflicts" && (
        <SectionCard
          title="Detected Contradictions & 3-Way Accounting Mismatches"
          subtitle="Layer 1 deterministic validation, accounting math verification, and Layer 2 DeBERTa NLI"
        >
          {record.contradictions.length === 0 ? (
            <div className="p-6 text-center text-xs text-[#15803D] bg-[#ECFDF5] rounded-xl border border-[#BBF7D0]">
              No deterministic, multi-document, or semantic contradictions detected across verified evidence.
            </div>
          ) : (
            <div className="space-y-3">
              {record.contradictions.map((c) => (
                <div key={c.conflict_id} className="p-4 rounded-xl border border-[#FECACA] bg-[#FEF2F2]/50 space-y-1.5 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <AlertTriangle className="w-4 h-4 text-[#DC2626]" />
                      <span className="font-semibold text-[#0F172A]">{c.field_name}</span>
                      <span className="px-2 py-0.5 rounded bg-white border border-[#E2E8F0] text-[10px] font-mono-code text-[#475569]">
                        {c.detection_layer}
                      </span>
                    </div>
                    <SeverityBadge severity={c.severity} />
                  </div>
                  <p className="text-[#0F172A]">{c.explanation}</p>
                  <div className="text-[11px] text-[#64748B] font-mono-code">
                    Evidence Links: {c.evidence_a_id} ↔ {c.evidence_b_id} · Score {(c.model_confidence * 100).toFixed(1)}%
                  </div>
                </div>
              ))}
            </div>
          )}
        </SectionCard>
      )}

      {tab === "shap" && (
        <SectionCard
          title="Local SHAP Feature Associations"
          subtitle={`${record.risk_prediction.model_name} (${record.risk_prediction.model_version}) · calibrated probability ${(record.risk_prediction.invalid_invoice_probability * 100).toFixed(1)}%`}
        >
          <div className="mb-4 p-3 rounded-lg bg-blue-50/70 border border-blue-200 text-xs text-blue-900 flex items-start gap-2">
            <Info className="w-4 h-4 text-[#2563EB] shrink-0 mt-0.5" />
            <span>
              <strong>Methodological Note:</strong> SHAP values reflect statistical feature associations inside the local predictive model and do not establish causal proof.
            </span>
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={shapData} layout="vertical" margin={{ top: 4, right: 24, left: 40, bottom: 4 }}>
                <XAxis type="number" tick={{ fill: "#64748B", fontSize: 11 }} axisLine={{ stroke: "#E2E8F0" }} />
                <YAxis
                  dataKey="feature"
                  type="category"
                  width={185}
                  tick={{ fill: "#0F172A", fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#FFFFFF",
                    borderColor: "#E2E8F0",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                />
                <Bar dataKey="shap_value" radius={[0, 4, 4, 0]} maxBarSize={22}>
                  {shapData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.shap_value >= 0 ? "#DC2626" : "#16A34A"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>
      )}

      {tab === "audit" && (
        <div className="space-y-6">
          <SectionCard
            title="Independent Self-Auditor Verification Checks"
            subtitle="12 orthogonal verification gates covering provenance, policy versions, model bounds, freshness & anti-leakage"
          >
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
              {record.audit_findings.checks.map((chk) => (
                <div
                  key={chk.check_name}
                  className={`p-3 rounded-xl border flex items-start gap-2.5 ${
                    chk.passed
                      ? "bg-[#F8FAFC] border-[#E2E8F0]"
                      : "bg-[#FEF2F2] border-[#FECACA]"
                  }`}
                >
                  {chk.passed ? (
                    <ShieldCheck className="w-4 h-4 text-[#16A34A] shrink-0 mt-0.5" />
                  ) : (
                    <XCircle className="w-4 h-4 text-[#DC2626] shrink-0 mt-0.5" />
                  )}
                  <div className="min-w-0">
                    <div className="font-semibold text-[#0F172A]">{chk.check_name.replace(/_/g, " ")}</div>
                    <p className="text-[#475569] mt-0.5">{chk.details}</p>
                  </div>
                </div>
              ))}
            </div>
          </SectionCard>

          <SectionCard
            title="Machine-Readable Decision Audit Record (JSON)"
            rightAction={
              <button
                type="button"
                onClick={copyJson}
                className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] hover:bg-slate-100 text-xs font-medium text-[#0F172A]"
              >
                <Copy className="w-3.5 h-3.5" />
                <span>{copied ? "Copied!" : "Copy JSON"}</span>
              </button>
            }
          >
            <pre className="p-4 rounded-xl bg-[#0F172A] text-slate-100 text-[11px] font-mono-code overflow-x-auto max-h-96">
              {JSON.stringify(record, null, 2)}
            </pre>
          </SectionCard>
        </div>
      )}
    </div>
  );
};
