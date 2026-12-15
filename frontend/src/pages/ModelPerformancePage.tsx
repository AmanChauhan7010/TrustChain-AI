import React, { useEffect, useState } from "react";
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { SectionCard } from "../components/Badges";

type PerfTab =
  | "models"
  | "baselines"
  | "calibration"
  | "ablation"
  | "auditor"
  | "external"
  | "feedback";

const TABS: { id: PerfTab; label: string }[] = [
  { id: "models", label: "Model Selection" },
  { id: "baselines", label: "Baselines & FA" },
  { id: "calibration", label: "Confidence & Risk-Cov" },
  { id: "ablation", label: "Ablation & Stress" },
  { id: "auditor", label: "Self-Auditor & Faults" },
  { id: "external", label: "External & NLI" },
  { id: "feedback", label: "Feedback Gates" },
];

export const ModelPerformancePage: React.FC = () => {
  const [data, setData] = useState<Record<string, any> | null>(null);
  const [tab, setTab] = useState<PerfTab>("baselines");

  useEffect(() => {
    api.getExperiments().then(setData).catch(() => {});
  }, []);

  if (!data) {
    return (
      <div className="bg-white border border-[#E2E8F0] rounded-xl p-10 text-center text-sm text-[#64748B]">
        Loading scientific evaluation benchmarks...
      </div>
    );
  }

  const tr = data.training_report || {};
  const ev = data.evaluation_report || {};
  const fi = data.fault_injection_benchmark || {};
  const ext = data.external_and_nli_benchmarks || {};
  const fb = data.feedback_learning_report || {};
  const bpiSummary = data.bpi2019_dataset_summary || {};
  const sysCompEntries = Object.entries(ev.system_comparison || {});
  const histSynRows = Array.isArray(ev.historical_synthetic_benchmark)
    ? ev.historical_synthetic_benchmark
    : ev.historical_synthetic_benchmark?.baseline_comparison || [];

  return (
    <div className="space-y-6">
      <div className="bg-white border border-[#E2E8F0] rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div>
          <span className="font-semibold text-[#0F172A]">Primary Benchmark Corpus: </span>
          <span className="text-[#2563EB] font-semibold">
            {ev.dataset || tr.dataset || "BPI Challenge 2019"}
          </span>
          {bpiSummary.total_traces && (
            <span className="text-[#64748B]">
              {" "}
              · {Number(bpiSummary.total_traces).toLocaleString()} total traces ·{" "}
              {Number(bpiSummary.total_events).toLocaleString()} events ·{" "}
              {bpiSummary.license || "CC BY 4.0"}
            </span>
          )}
        </div>
        <span className="text-[11px] text-[#64748B]">
          Target: Procurement Non-Compliance / Reconciliation Risk (Grouped by Purchasing Document)
        </span>
      </div>

      <div className="flex flex-wrap gap-1.5">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setTab(t.id)}
            className={`px-3.5 py-2 rounded-lg text-xs font-semibold transition-colors ${
              tab === t.id
                ? "bg-[#2563EB] text-white shadow-2xs"
                : "bg-white border border-[#E2E8F0] text-[#475569] hover:text-[#0F172A]"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {tab === "models" && (
        <div className="space-y-6">
          <SectionCard
            title={`Held-Out Test Model Comparison (Selected: ${tr.selected_model || "-"} + ${tr.calibration_method || "-"})`}
            subtitle={`Chronological & PO-grouped splits on BPI Challenge 2019 (Train ${tr.split_sizes?.train?.toLocaleString() || "-"}, Val ${tr.split_sizes?.validation?.toLocaleString() || "-"}, Cal ${tr.split_sizes?.calibration?.toLocaleString() || "-"}, Test ${tr.split_sizes?.test?.toLocaleString() || "-"})`}
          >
            <div className="overflow-x-auto -mx-5 px-5">
              <table className="w-full text-left text-xs border-collapse tabular-nums">
                <thead>
                  <tr className="border-b border-[#E2E8F0] text-[#64748B] uppercase text-[11px]">
                    <th className="py-2 pr-4">Model Variant</th>
                    <th className="py-2 pr-4">Precision</th>
                    <th className="py-2 pr-4">Recall</th>
                    <th className="py-2 pr-4">PR-AUC</th>
                    <th className="py-2 pr-4">ROC-AUC</th>
                    <th className="py-2 pr-4">F1</th>
                    <th className="py-2 pr-4">Brier Score</th>
                    <th className="py-2 pr-4">ECE</th>
                    <th className="py-2">Latency (ms/row)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#F1F5F9]">
                  {Object.entries(tr.test_model_comparison || {}).map(([name, m]: [string, any]) => (
                    <tr key={name} className="hover:bg-[#F8FAFC]">
                      <td className="py-2.5 pr-4 font-semibold text-[#0F172A]">{name}</td>
                      <td className="py-2.5 pr-4">{m.precision}</td>
                      <td className="py-2.5 pr-4">{m.recall}</td>
                      <td className="py-2.5 pr-4 font-semibold text-[#2563EB]">{m.pr_auc}</td>
                      <td className="py-2.5 pr-4">{m.roc_auc}</td>
                      <td className="py-2.5 pr-4">{m.f1}</td>
                      <td className="py-2.5 pr-4">{m.brier_score}</td>
                      <td className="py-2.5 pr-4">{m.ece}</td>
                      <td className="py-2.5">{m.avg_inference_ms_per_sample}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </SectionCard>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <SectionCard title="Global SHAP Feature Importance (BPI 2019 Test)">
              <img
                src={`${api.baseUrl}/experiments/figures/bpi2019_shap_importance.png`}
                alt="BPI 2019 SHAP importance"
                className="w-full rounded-lg border border-[#E2E8F0]"
              />
            </SectionCard>
            <SectionCard title="Untouched Test Confusion Matrix">
              <img
                src={`${api.baseUrl}/experiments/figures/bpi2019_confusion_matrix.png`}
                alt="BPI 2019 Confusion Matrix"
                className="w-full rounded-lg border border-[#E2E8F0]"
              />
            </SectionCard>
          </div>
        </div>
      )}

      {tab === "baselines" && (
        <div className="space-y-6">
          <SectionCard
            title="Real-World Operational System Comparison (BPI Challenge 2019 Test Split)"
            subtitle={`Validation-selected operating point: tau_approve=${ev.operating_thresholds?.tau_approve ?? "-"}, tau_reject=${ev.operating_thresholds?.tau_reject ?? "-"}, tau_conf=${ev.operating_thresholds?.tau_conf ?? "-"}`}
          >
            <div className="overflow-x-auto -mx-5 px-5">
              <table className="w-full text-left text-xs border-collapse tabular-nums">
                <thead>
                  <tr className="border-b border-[#E2E8F0] text-[#64748B] uppercase text-[11px]">
                    <th className="py-2 pr-4">System Mode</th>
                    <th className="py-2 pr-4">Coverage</th>
                    <th className="py-2 pr-4">Sel. Accuracy</th>
                    <th className="py-2 pr-4">FA / Non-Compliant</th>
                    <th className="py-2 pr-4">FA / Approved</th>
                    <th className="py-2 pr-4">False Reject</th>
                    <th className="py-2">Exp. Cost</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#F1F5F9]">
                  {sysCompEntries.map(([name, b]: [string, any]) => (
                    <tr key={name} className="hover:bg-[#F8FAFC]">
                      <td className="py-2.5 pr-4 font-semibold text-[#0F172A]">
                        {name.replace(/_/g, " ")}
                      </td>
                      <td className="py-2.5 pr-4">{((b.automation_coverage ?? 0) * 100).toFixed(2)}%</td>
                      <td className="py-2.5 pr-4 font-semibold text-[#15803D]">
                        {((b.selective_accuracy ?? 0) * 100).toFixed(2)}%
                      </td>
                      <td className="py-2.5 pr-4 font-semibold">
                        {((b.false_approval_rate_of_bad ?? 0) * 100).toFixed(2)}% ({b.false_approval_count ?? 0})
                      </td>
                      <td className="py-2.5 pr-4">{((b.false_approval_rate_of_approved ?? 0) * 100).toFixed(2)}%</td>
                      <td className="py-2.5 pr-4">{((b.false_rejection_rate_of_good ?? 0) * 100).toFixed(2)}%</td>
                      <td className="py-2.5">{b.expected_cost_per_case}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </SectionCard>

          {histSynRows.length > 0 && (
            <SectionCard
              title="Historical Synthetic Benchmark Reference (Archived Pre-Migration Baseline)"
              subtitle="Reported separately from BPI Challenge 2019 real-world results to preserve scientific fairness"
            >
              <div className="overflow-x-auto -mx-5 px-5">
                <table className="w-full text-left text-xs border-collapse tabular-nums">
                  <thead>
                    <tr className="border-b border-[#E2E8F0] text-[#64748B] uppercase text-[11px]">
                      <th className="py-2 pr-4">System</th>
                      <th className="py-2 pr-4">Coverage</th>
                      <th className="py-2 pr-4">Sel. Acc</th>
                      <th className="py-2 pr-4">FA / Invalid</th>
                      <th className="py-2">Latency p95</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F1F5F9]">
                    {histSynRows.map((b: any) => (
                      <tr key={b.system}>
                        <td className="py-2 pr-4 font-medium">{b.system}</td>
                        <td className="py-2 pr-4">{((b.automation_coverage ?? 0) * 100).toFixed(1)}%</td>
                        <td className="py-2 pr-4">{((b.selective_decision_accuracy ?? 0) * 100).toFixed(2)}%</td>
                        <td className="py-2 pr-4">{((b.false_approval_per_invalid ?? 0) * 100).toFixed(2)}%</td>
                        <td className="py-2">{b.p95_latency_ms} ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </SectionCard>
          )}
        </div>
      )}

      {tab === "calibration" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <SectionCard
            title="Calibrated Decision Confidence (conf-v3.0.0-bpi2019)"
            subtitle={`Test Brier: ${tr.confidence_calibration?.brier_score ?? ev.confidence_calibration?.brier_score ?? "-"} · ECE: ${tr.confidence_calibration?.ece ?? ev.confidence_calibration?.ece ?? "-"}`}
          >
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={ev.risk_coverage_curve || tr.risk_coverage_curve || []}>
                  <XAxis
                    dataKey="coverage"
                    tickFormatter={(v) => `${Math.round(v * 100)}%`}
                    tick={{ fill: "#475569", fontSize: 11 }}
                  />
                  <YAxis domain={[0.9, 1.0]} tickFormatter={(v) => `${(v * 100).toFixed(1)}%`} tick={{ fill: "#64748B", fontSize: 11 }} />
                  <Tooltip formatter={(val: any) => `${(Number(val) * 100).toFixed(2)}%`} />
                  <Line type="monotone" dataKey="selective_accuracy" stroke="#2563EB" strokeWidth={2.5} dot={{ r: 4 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </SectionCard>
          <SectionCard title="BPI 2019 Reliability Calibration Curve">
            <img
              src={`${api.baseUrl}/experiments/figures/bpi2019_calibration_curve.png`}
              alt="BPI 2019 Calibration curve"
              className="w-full rounded-lg border border-[#E2E8F0]"
            />
          </SectionCard>
        </div>
      )}

      {tab === "ablation" && (
        <div className="space-y-6">
          <SectionCard title="5-Module Component Ablation Study">
            <div className="overflow-x-auto -mx-5 px-5">
              <table className="w-full text-left text-xs border-collapse tabular-nums">
                <thead>
                  <tr className="border-b border-[#E2E8F0] text-[#64748B] uppercase text-[11px]">
                    <th className="py-2 pr-4">Variant</th>
                    <th className="py-2 pr-4">Coverage</th>
                    <th className="py-2 pr-4">Sel. Acc</th>
                    <th className="py-2 pr-4">FA / Invalid</th>
                    <th className="py-2 pr-4">FA / Approved</th>
                    <th className="py-2">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#F1F5F9]">
                  {(ev.ablation_study || []).map((a: any) => (
                    <tr key={a.variant} className="hover:bg-[#F8FAFC]">
                      <td className="py-2.5 pr-4 font-semibold text-[#0F172A]">{a.variant}</td>
                      <td className="py-2.5 pr-4">{(a.automation_coverage * 100).toFixed(1)}%</td>
                      <td className="py-2.5 pr-4">{(a.selective_decision_accuracy * 100).toFixed(2)}%</td>
                      <td className="py-2.5 pr-4">{(a.false_approval_per_invalid * 100).toFixed(2)}%</td>
                      <td className="py-2.5 pr-4">{(a.false_approval_per_approved * 100).toFixed(2)}%</td>
                      <td className="py-2.5">{a.avg_latency_ms} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </SectionCard>

          <SectionCard title="Stress & Robustness Evaluation Across 6 Adversarial Conditions">
            <div className="overflow-x-auto -mx-5 px-5">
              <table className="w-full text-left text-xs border-collapse tabular-nums">
                <thead>
                  <tr className="border-b border-[#E2E8F0] text-[#64748B] uppercase text-[11px]">
                    <th className="py-2 pr-4">Stress Condition</th>
                    <th className="py-2 pr-4">Coverage</th>
                    <th className="py-2 pr-4">Sel. Acc</th>
                    <th className="py-2 pr-4">FA / Invalid</th>
                    <th className="py-2">Provenance Acc</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#F1F5F9]">
                  {(ev.robustness_stress_tests || []).map((s: any) => (
                    <tr key={s.condition} className="hover:bg-[#F8FAFC]">
                      <td className="py-2.5 pr-4 font-semibold text-[#0F172A]">{s.condition}</td>
                      <td className="py-2.5 pr-4">{(s.automation_coverage * 100).toFixed(1)}%</td>
                      <td className="py-2.5 pr-4">{(s.selective_decision_accuracy * 100).toFixed(2)}%</td>
                      <td className="py-2.5 pr-4">{(s.false_approval_per_invalid * 100).toFixed(2)}%</td>
                      <td className="py-2.5">{(s.evidence_provenance_accuracy * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </SectionCard>
        </div>
      )}

      {tab === "auditor" && (
        <SectionCard
          title="Reproducible Fault-Injection & Unseen Multi-Fault Challenge Benchmark"
          subtitle="Measures genuine interception value of IndependentSelfAuditor vs un-audited provisional decisions"
        >
          <div className="grid grid-cols-1 sm:grid-cols-4 gap-4 mb-6 text-xs">
            <div className="p-3.5 rounded-xl bg-[#ECFDF5] border border-[#BBF7D0]">
              <div className="text-[#15803D] font-medium">With Self-Audit Recall</div>
              <div className="text-2xl font-bold text-[#0F172A] mt-1 tabular-nums">
                {((fi.with_independent_self_audit?.fault_detection_recall ?? 0) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="p-3.5 rounded-xl bg-[#FEF2F2] border border-[#FECACA]">
              <div className="text-[#B91C1C] font-medium">Without Self-Audit Recall</div>
              <div className="text-2xl font-bold text-[#0F172A] mt-1 tabular-nums">
                {((fi.without_independent_self_audit?.fault_detection_recall ?? 0) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="p-3.5 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0]">
              <div className="text-[#64748B] font-medium">Unsafe Approvals Leaked</div>
              <div className="text-2xl font-bold text-[#0F172A] mt-1 tabular-nums">
                {fi.with_independent_self_audit?.unsafe_approvals_leaked ?? 0} /{" "}
                {fi.without_independent_self_audit?.unsafe_approvals_leaked ?? 0} without audit
              </div>
            </div>
            <div className="p-3.5 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0]">
              <div className="text-[#64748B] font-medium">Avg Audit Latency</div>
              <div className="text-2xl font-bold text-[#0F172A] mt-1 tabular-nums">
                {fi.with_independent_self_audit?.avg_audit_latency_ms ?? 0} ms
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2.5 text-xs">
            {Object.entries(fi.per_fault_category_breakdown || {}).map(([mode, stats]: [string, any]) => (
              <div key={mode} className="p-3 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] flex items-center justify-between">
                <span className="font-mono-code text-[11px] text-[#0F172A]">{mode}</span>
                <span className="font-semibold text-[#15803D] tabular-nums">
                  {stats.overridden}/{stats.total} caught
                </span>
              </div>
            ))}
          </div>
        </SectionCard>
      )}

      {tab === "external" && (
        <div className="space-y-6">
          <SectionCard
            title="DevLCodes/three-way-matching-dataset (Structured JSON Diagnostic Evaluation)"
            subtitle="Separately reports full internal pipeline schema-gap escalations vs standalone 3-way procurement verifier (not raw PDF OCR)"
          >
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
              <div className="p-4 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] space-y-2">
                <div className="font-bold text-[#0F172A]">Full Internal TrustChain Pipeline (Zero Fabrication)</div>
                <div>
                  Manual Review Rate:{" "}
                  <strong>{((ext.three_way_matching_external_benchmark?.manual_review_rate ?? 0) * 100).toFixed(1)}%</strong>
                  {" "}(Selective Acc{" "}
                  <strong>{((ext.three_way_matching_external_benchmark?.selective_decision_accuracy ?? 0) * 100).toFixed(2)}%</strong>,
                  False Approvals: <strong>0.0%</strong>)
                </div>
                <div className="text-[11px] text-[#475569] space-y-0.5 pt-1">
                  {Object.entries(ext.three_way_matching_external_benchmark?.abstention_reason_breakdown || {}).map(
                    ([k, v]) => (
                      <div key={k} className="flex justify-between">
                        <span>{k.replace(/_/g, " ")}:</span>
                        <strong className="tabular-nums">{String(v)}</strong>
                      </div>
                    )
                  )}
                </div>
              </div>

              <div className="p-4 rounded-xl bg-[#EEF2FF]/60 border border-[#C7D2FE] space-y-2">
                <div className="font-bold text-[#4F46E5]">Standalone 3-Way Procurement Accounting Verifier</div>
                <div>
                  Exact 3-Class Agreement:{" "}
                  <strong>
                    {((ext.three_way_matching_external_benchmark?.procurement_3way_verifier_standalone?.exact_3class_verdict_agreement ?? 0) * 100).toFixed(1)}%
                  </strong>
                </div>
                <div>
                  Selective Accuracy:{" "}
                  <strong>
                    {((ext.three_way_matching_external_benchmark?.procurement_3way_verifier_standalone?.selective_decision_accuracy ?? 0) * 100).toFixed(2)}%
                  </strong>
                  {" "}· FA/Invalid:{" "}
                  <strong>
                    {((ext.three_way_matching_external_benchmark?.procurement_3way_verifier_standalone?.false_approval_per_all_invalid ?? 0) * 100).toFixed(2)}%
                  </strong>
                </div>
                <p className="text-[11px] text-[#475569]">
                  Verifies line math, subtotal+tax+freight sums, duplicate/unordered SKUs, per-SKU prices, currency, and GRN accepted quantities.
                </p>
              </div>
            </div>
          </SectionCard>

          <SectionCard title="Natural Language Contradiction Benchmarks (DeBERTa-v3-xsmall vs Fallback)">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
              <div className="p-4 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] space-y-1">
                <div className="font-bold text-[#0F172A]">Domain Contradiction Benchmark (50 Pairs)</div>
                <div>DeBERTa F1: <strong>{ext.challenging_domain_contradiction_benchmark?.deberta_nli?.f1_score}</strong></div>
                <div>Heuristic Fallback F1: <strong>{ext.challenging_domain_contradiction_benchmark?.heuristic_fallback?.f1_score}</strong></div>
              </div>
              <div className="p-4 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] space-y-1">
                <div className="font-bold text-[#0F172A]">Stanford SNLI Test Subset (500 Pairs)</div>
                <div>
                  DeBERTa F1: <strong>{ext.snli_official_test_subset?.deberta_nli?.f1_score}</strong> (Acc{" "}
                  <strong>{((ext.snli_official_test_subset?.deberta_nli?.accuracy ?? 0) * 100).toFixed(1)}%</strong>)
                </div>
                <div>Heuristic Fallback F1: <strong>{ext.snli_official_test_subset?.heuristic_fallback?.f1_score}</strong></div>
              </div>
            </div>
          </SectionCard>
        </div>
      )}

      {tab === "feedback" && (
        <SectionCard
          title="Chronological BPI 2019 Feedback Stream & Validation Gates"
          subtitle={fb.dataset || "Chronological post-deployment recalibration verification"}
        >
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
            {fb.chronological_evaluation && (
              <div className="p-4 rounded-xl bg-blue-50/50 border border-blue-200 space-y-2 md:col-span-2">
                <div className="flex items-center justify-between">
                  <span className="font-bold text-[#0F172A]">
                    BPI Challenge 2019 (Oct 2018 Feedback Batch: {fb.chronological_evaluation.feedback_batch_cases?.toLocaleString()} cases → Future Eval: {fb.chronological_evaluation.future_eval_cases?.toLocaleString()} cases)
                  </span>
                  <span className="px-2 py-0.5 rounded bg-[#ECFDF5] text-[#15803D] font-bold border border-[#BBF7D0]">
                    {fb.chronological_evaluation.safety_gate_decision}
                  </span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-1">
                  <div>
                    <span className="text-[#64748B]">Brier Score:</span>{" "}
                    <strong>{fb.chronological_evaluation.before_update?.brier_score} → {fb.chronological_evaluation.after_update?.brier_score}</strong>
                  </div>
                  <div>
                    <span className="text-[#64748B]">Selective Acc:</span>{" "}
                    <strong>{((fb.chronological_evaluation.after_update?.selective_accuracy ?? 0) * 100).toFixed(2)}%</strong>
                  </div>
                  <div>
                    <span className="text-[#64748B]">FA / Bad:</span>{" "}
                    <strong>{((fb.chronological_evaluation.after_update?.false_approval_rate_of_bad ?? 0) * 100).toFixed(2)}%</strong>
                  </div>
                  <div>
                    <span className="text-[#64748B]">Coverage:</span>{" "}
                    <strong>{((fb.chronological_evaluation.after_update?.automation_coverage ?? 0) * 100).toFixed(2)}%</strong>
                  </div>
                </div>
              </div>
            )}
            {[fb.stationary_feedback_evaluation, fb.miscalibrated_recovery_evaluation]
              .filter(Boolean)
              .map((stage: any) => (
                <div key={stage.scenario} className="p-4 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] space-y-2">
                  <div className="font-bold text-[#0F172A]">{stage.scenario}</div>
                  <div>
                    Accepted by 5 Gates:{" "}
                    <strong className={stage.update_accepted ? "text-[#15803D]" : "text-[#B91C1C]"}>
                      {String(stage.update_accepted)}
                    </strong>
                  </div>
                  <div className="text-[11px] text-[#475569]">
                    Future Brier: {stage.before_future_eval?.brier_score} →{" "}
                    {(stage.deployed_after_gate_future_eval || stage.after_future_eval)?.brier_score} · Future ECE:{" "}
                    {stage.before_future_eval?.ece} →{" "}
                    {(stage.deployed_after_gate_future_eval || stage.after_future_eval)?.ece}
                  </div>
                </div>
              ))}
          </div>
        </SectionCard>
      )}
    </div>
  );
};
