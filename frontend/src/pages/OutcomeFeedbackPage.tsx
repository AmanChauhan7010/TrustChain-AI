import React, { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Play, RefreshCw, ShieldCheck, XCircle } from "lucide-react";
import { Bar, BarChart, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { DecisionBadge, SectionCard } from "../components/Badges";
import type { DecisionSummary, DecisionType, RecalibrateResponse, WorkspaceFilter } from "../types";

export const OutcomeFeedbackPage: React.FC<{
  selectedDecisionId: string | null;
  workspaceFilter: WorkspaceFilter;
  onSelectDecision: (id: string) => void;
}> = ({ selectedDecisionId, workspaceFilter, onSelectDecision }) => {
  const [decisions, setDecisions] = useState<DecisionSummary[]>([]);
  const [feedbackList, setFeedbackList] = useState<Record<string, unknown>[]>([]);
  const [targetId, setTargetId] = useState<string>(selectedDecisionId || "");
  const [validity, setValidity] = useState(true);
  const [fraud, setFraud] = useState(false);
  const [compliance, setCompliance] = useState(true);
  const [corrected, setCorrected] = useState<DecisionType>("APPROVE");
  const [notes, setNotes] = useState("Auditor verified supporting documents.");
  const [recalResult, setRecalResult] = useState<RecalibrateResponse | null>(null);
  const [msg, setMsg] = useState<{ type: "ok" | "err"; text: string } | null>(null);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    const [decs, fbs] = await Promise.all([api.getDecisions(100, workspaceFilter), api.getFeedback(workspaceFilter)]);
    setDecisions(decs);
    setFeedbackList(fbs);
    if ((!targetId || !decs.some((d) => d.decision_id === targetId)) && decs.length > 0) {
      setTargetId(decs[0].decision_id);
    }
  };

  useEffect(() => {
    load();
  }, [workspaceFilter]);

  useEffect(() => {
    if (selectedDecisionId) setTargetId(selectedDecisionId);
  }, [selectedDecisionId]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!targetId) return;
    setBusy(true);
    setMsg(null);
    try {
      await api.submitFeedback(targetId, {
        actual_invoice_validity: validity,
        confirmed_fraud: fraud,
        actual_policy_compliance: compliance,
        corrected_decision: corrected,
        auditor_notes: notes,
      });
      await load();
      setMsg({ type: "ok", text: `Feedback recorded for ${targetId} without modifying immutable record hash.` });
    } catch (err: unknown) {
      setMsg({ type: "err", text: err instanceof Error ? err.message : "Failed to record feedback." });
    } finally {
      setBusy(false);
    }
  };

  const handleRecalibrate = async () => {
    setBusy(true);
    setMsg(null);
    try {
      const res = await api.recalibrate();
      setRecalResult(res);
    } catch (err: unknown) {
      setMsg({ type: "err", text: err instanceof Error ? err.message : "Recalibration error" });
    } finally {
      setBusy(false);
    }
  };

  const handleBatchDemo = async () => {
    setBusy(true);
    setMsg(null);
    try {
      const res = await api.runDemoFeedbackBatch();
      setRecalResult(res.recalibration);
      await load();
      setMsg({
        type: "ok",
        text: `Batch verified ${res.newly_verified_count} demo outcomes and ran 5-gate validation evaluation.`,
      });
    } catch (err: unknown) {
      setMsg({ type: "err", text: err instanceof Error ? err.message : "Batch run error" });
    } finally {
      setBusy(false);
    }
  };

  const selectedSummary = decisions.find((d) => d.decision_id === targetId);
  const chartData = recalResult
    ? [
        { metric: "Brier Score", Before: recalResult.before_brier_score, After: recalResult.after_brier_score },
        { metric: "ECE", Before: recalResult.before_ece, After: recalResult.after_ece },
        {
          metric: "FA / Invalid",
          Before: recalResult.before_fa_per_invalid ?? 0,
          After: recalResult.after_fa_per_invalid ?? 0,
        },
      ]
    : [];

  return (
    <div className="space-y-6">
      {msg && (
        <div
          className={`rounded-xl px-4 py-3 text-xs flex items-center gap-2 border ${
            msg.type === "ok"
              ? "bg-[#ECFDF5] border-[#BBF7D0] text-[#15803D]"
              : "bg-[#FEF2F2] border-[#FECACA] text-[#B91C1C]"
          }`}
        >
          {msg.type === "ok" ? <CheckCircle2 className="w-4 h-4 shrink-0" /> : <AlertCircle className="w-4 h-4 shrink-0" />}
          <span>{msg.text}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Post-Decision Feedback Form */}
        <div className="lg:col-span-5">
          <SectionCard
            title="Submit Auditor Outcome Feedback"
            subtitle="Record verified real-world outcomes cleanly (duplicate feedback is prevented per decision)"
          >
            <form onSubmit={handleSubmit} className="space-y-4 text-xs">
              <label className="block space-y-1">
                <span className="font-semibold text-[#0F172A]">Decision Record</span>
                <select
                  value={targetId}
                  onChange={(e) => {
                    setTargetId(e.target.value);
                    onSelectDecision(e.target.value);
                  }}
                  className="w-full px-3 py-2 border border-[#E2E8F0] rounded-lg bg-[#F8FAFC] text-[#0F172A]"
                >
                  {decisions.map((d) => (
                    <option key={d.decision_id} value={d.decision_id}>
                      {d.invoice_id} · {d.final_decision} ({d.outcome_status})
                    </option>
                  ))}
                </select>
              </label>

              {selectedSummary?.outcome_status === "VERIFIED" && (
                <div className="p-2.5 rounded-lg bg-[#FFFBEB] border border-[#FDE68A] text-[#B45309] text-[11px]">
                  This decision already has verified outcome feedback; duplicate submissions return HTTP 409.
                </div>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                <label className="flex items-center gap-2 p-2.5 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC]">
                  <input type="checkbox" checked={validity} onChange={(e) => setValidity(e.target.checked)} />
                  <span>Valid Invoice</span>
                </label>
                <label className="flex items-center gap-2 p-2.5 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC]">
                  <input type="checkbox" checked={compliance} onChange={(e) => setCompliance(e.target.checked)} />
                  <span>Policy Compliant</span>
                </label>
                <label className="flex items-center gap-2 p-2.5 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC]">
                  <input type="checkbox" checked={fraud} onChange={(e) => setFraud(e.target.checked)} />
                  <span>Confirmed Fraud</span>
                </label>
              </div>

              <label className="block space-y-1">
                <span className="font-semibold text-[#0F172A]">Corrected Ground-Truth Decision</span>
                <select
                  value={corrected}
                  onChange={(e) => setCorrected(e.target.value as DecisionType)}
                  className="w-full px-3 py-2 border border-[#E2E8F0] rounded-lg bg-[#F8FAFC]"
                >
                  <option value="APPROVE">APPROVE</option>
                  <option value="REJECT">REJECT</option>
                  <option value="MANUAL_REVIEW">MANUAL_REVIEW</option>
                </select>
              </label>

              <label className="block space-y-1">
                <span className="font-semibold text-[#0F172A]">Auditor Notes</span>
                <textarea
                  rows={3}
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  className="w-full px-3 py-2 border border-[#E2E8F0] rounded-lg bg-[#F8FAFC]"
                />
              </label>

              <button
                type="submit"
                disabled={busy || !targetId}
                className="w-full py-2.5 rounded-lg bg-[#2563EB] hover:bg-blue-700 text-white font-semibold transition-colors disabled:opacity-50"
              >
                Submit Verified Outcome
              </button>
            </form>
          </SectionCard>
        </div>

        {/* Validation-Gated Controlled Recalibration */}
        <div className="lg:col-span-7 space-y-6">
          <SectionCard
            title="Controlled Confidence Recalibration & 5 Safety Gates"
            subtitle="Candidate confidence updates must pass 5 disjoint validation gates (never promoted if false approvals increase)"
            rightAction={
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleBatchDemo}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-indigo-50 text-[#4F46E5] border border-indigo-200 text-xs font-semibold hover:bg-indigo-100"
                >
                  <Play className="w-3.5 h-3.5" />
                  <span>Verify Demo Batch & Evaluate</span>
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleRecalibrate}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0F172A] text-white text-xs font-semibold hover:bg-slate-800"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>Run Recalibration Gate</span>
                </button>
              </div>
            }
          >
            {!recalResult ? (
              <div className="py-10 text-center text-xs text-[#64748B]">
                Run validation-gated recalibration to inspect Calibration, False Approval Risk, Cost, Coverage, and Real Policy Compliance gates.
              </div>
            ) : (
              <div className="space-y-4">
                <div className="p-3.5 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div>
                    <span className="font-bold text-[#0F172A]">Status: {recalResult.status}</span>
                    <span className="text-[#64748B] ml-2">
                      ({recalResult.previous_version} → {recalResult.new_version})
                    </span>
                  </div>
                  <span
                    className={`px-2.5 py-0.5 rounded-full font-semibold ${
                      recalResult.promoted ? "bg-[#ECFDF5] text-[#15803D]" : "bg-[#FFFBEB] text-[#B45309]"
                    }`}
                  >
                    {recalResult.promoted ? "PROMOTED" : "HELD BACK / SKIPPED"}
                  </span>
                </div>

                {recalResult.safety_gates && Object.keys(recalResult.safety_gates).length > 0 && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5 text-xs">
                    {Object.entries(recalResult.safety_gates).map(([gate, passed]) => (
                      <div
                        key={gate}
                        className={`p-2.5 rounded-lg border flex items-center gap-2 ${
                          passed ? "bg-[#ECFDF5]/60 border-[#BBF7D0]" : "bg-[#FEF2F2] border-[#FECACA]"
                        }`}
                      >
                        {passed ? (
                          <ShieldCheck className="w-4 h-4 text-[#16A34A] shrink-0" />
                        ) : (
                          <XCircle className="w-4 h-4 text-[#DC2626] shrink-0" />
                        )}
                        <span className="font-medium text-[#0F172A] capitalize">{gate.replace(/_/g, " ")}</span>
                      </div>
                    ))}
                  </div>
                )}

                {chartData.length > 0 && (
                  <div className="h-48 w-full pt-2">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={chartData}>
                        <XAxis dataKey="metric" tick={{ fill: "#475569", fontSize: 11 }} />
                        <YAxis tick={{ fill: "#64748B", fontSize: 11 }} />
                        <Tooltip />
                        <Legend wrapperStyle={{ fontSize: "11px" }} />
                        <Bar dataKey="Before" fill="#94A3B8" radius={[4, 4, 0, 0]} />
                        <Bar dataKey="After" fill="#2563EB" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                )}

                <p className="text-xs text-[#475569]">{recalResult.notes}</p>
              </div>
            )}
          </SectionCard>
        </div>
      </div>

      {/* Feedback & Error Attribution Ledger */}
      <SectionCard title="Post-Decision Feedback & Error Attribution Ledger">
        {feedbackList.length === 0 ? (
          <p className="text-xs text-[#64748B]">No outcome feedback records submitted yet.</p>
        ) : (
          <div className="overflow-x-auto -mx-5 px-5">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-[#E2E8F0] text-[#64748B] uppercase text-[11px]">
                  <th className="py-2 pr-4">Feedback ID</th>
                  <th className="py-2 pr-4">Decision</th>
                  <th className="py-2 pr-4">Corrected</th>
                  <th className="py-2 pr-4">Match</th>
                  <th className="py-2 pr-4">Root Error Attribution</th>
                  <th className="py-2">Notes</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F1F5F9]">
                {feedbackList.map((f) => {
                  const attr = (f.error_attribution || {}) as Record<string, unknown>;
                  return (
                    <tr key={String(f.feedback_id)} className="hover:bg-[#F8FAFC]">
                      <td className="py-2.5 pr-4 font-mono-code text-[11px]">{String(f.feedback_id)}</td>
                      <td className="py-2.5 pr-4 font-mono-code text-[11px] text-[#2563EB]">{String(f.decision_id)}</td>
                      <td className="py-2.5 pr-4">
                        <DecisionBadge decision={String(f.corrected_decision)} />
                      </td>
                      <td className="py-2.5 pr-4">
                        {f.decision_was_correct ? (
                          <span className="text-[#15803D] font-semibold">Correct</span>
                        ) : (
                          <span className="text-[#B91C1C] font-semibold">Mismatch</span>
                        )}
                      </td>
                      <td className="py-2.5 pr-4 font-medium text-[#0F172A]">
                        {String(attr.primary_error_category || "NONE")}
                      </td>
                      <td className="py-2.5 text-[#475569]">{String(f.auditor_notes || "")}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </SectionCard>
    </div>
  );
};
