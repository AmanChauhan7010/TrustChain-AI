import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  Download,
  FileText,
  Link2,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { api } from "../api";
import { DecisionBadge, SectionCard } from "../components/Badges";
import type { DecisionSummary, IntegrityVerifyResponse, WorkspaceFilter } from "../types";

export const AuditCenterPage: React.FC<{
  workspaceFilter: WorkspaceFilter;
  onSelectDecision: (id: string) => void;
}> = ({ workspaceFilter, onSelectDecision }) => {
  const [decisions, setDecisions] = useState<DecisionSummary[]>([]);
  const [verify, setVerify] = useState<IntegrityVerifyResponse | null>(null);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    const list = await api.getDecisions(100, workspaceFilter);
    setDecisions(list);
  };

  useEffect(() => {
    load();
    handleVerify();
  }, [workspaceFilter]);

  const handleVerify = async () => {
    setBusy(true);
    try {
      const res = await api.verifyIntegrity();
      setVerify(res);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Verification Status Hero Banner */}
      <div
        className={`rounded-xl border p-5 flex flex-wrap items-center justify-between gap-4 ${
          verify?.chain_valid
            ? "bg-[#ECFDF5]/60 border-[#BBF7D0]"
            : "bg-[#FEF2F2] border-[#FECACA]"
        }`}
      >
        <div className="flex items-start gap-3">
          <div
            className={`w-10 h-10 rounded-xl flex items-center justify-center shrink-0 ${
              verify?.chain_valid ? "bg-[#16A34A] text-white" : "bg-[#DC2626] text-white"
            }`}
          >
            {verify?.chain_valid ? <ShieldCheck className="w-5 h-5" /> : <ShieldAlert className="w-5 h-5" />}
          </div>
          <div>
            <h2 className="text-sm font-bold text-[#0F172A]">
              {verify
                ? verify.chain_valid
                  ? `Cryptographic Integrity Verified (${verify.verified_records} / ${verify.total_records} records)`
                  : `Tamper Detected on ${verify.corrupted_records.length} record(s)`
                : "Checking audit hash chain..."}
            </h2>
            <p className="text-xs text-[#475569] mt-0.5">
              {verify && (
                <>
                  Independent Provenance Hashes Verified:{" "}
                  <strong className="text-[#0F172A] tabular-nums">
                    {verify.provenance_verified_count ?? 0}
                  </strong>{" "}
                  (Corrupted: {verify.provenance_corrupted_count ?? 0}) · Hash Schema:{" "}
                  <span className="font-mono-code">
                    {(verify.hash_schema_versions || ["2.0"]).join(", ")}
                  </span>
                </>
              )}
            </p>
            <p className="text-[11px] text-[#64748B] mt-1">{verify?.note}</p>
          </div>
        </div>

        <button
          type="button"
          disabled={busy}
          onClick={handleVerify}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-white border border-[#E2E8F0] hover:bg-slate-50 text-xs font-semibold text-[#0F172A] shadow-2xs"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${busy ? "animate-spin" : ""}`} />
          <span>{busy ? "Verifying..." : "Re-Verify Chain"}</span>
        </button>
      </div>

      {/* Visual Hash Chain Preview */}
      <SectionCard
        title="Tamper-Evident Chained Hash Lineage"
        subtitle="Mutable fields (outcome_status, feedback_history, record_hash) are excluded so post-decision feedback never invalidates immutable evidence"
      >
        <div className="flex items-stretch gap-3 overflow-x-auto pb-2">
          {decisions.slice(0, 6).map((d, idx) => (
            <div
              key={d.decision_id}
              onClick={() => onSelectDecision(d.decision_id)}
              className="min-w-[230px] p-3.5 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] hover:border-[#2563EB] cursor-pointer transition-colors space-y-2 shrink-0"
            >
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-mono-code font-semibold text-[#2563EB]">{d.invoice_id}</span>
                <DecisionBadge decision={d.final_decision} />
              </div>
              <div className="text-[11px] text-[#64748B] flex items-center gap-1">
                <Link2 className="w-3 h-3" />
                <span>Block #{decisions.length - idx}</span>
              </div>
              <div className="font-mono-code text-[10px] text-[#0F172A] bg-white px-2 py-1 rounded border border-[#E2E8F0] truncate">
                SHA: {d.record_hash}
              </div>
            </div>
          ))}
        </div>
      </SectionCard>

      {/* Immutable Audit Ledger Table */}
      <SectionCard
        title="Full Decision Audit Ledger"
        subtitle="Export machine-readable JSON records or human compliance reports"
      >
        <div className="overflow-x-auto -mx-5 px-5">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-[#E2E8F0] text-[#64748B] uppercase text-[11px]">
                <th className="py-2 pr-4">Decision ID</th>
                <th className="py-2 pr-4">Invoice / Vendor</th>
                <th className="py-2 pr-4">Provisional</th>
                <th className="py-2 pr-4">Final</th>
                <th className="py-2 pr-4">Outcome</th>
                <th className="py-2 pr-4">Record Hash</th>
                <th className="py-2 text-right">Exports</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F1F5F9]">
              {decisions.map((d) => (
                <tr key={d.decision_id} className="hover:bg-[#F8FAFC]">
                  <td
                    onClick={() => onSelectDecision(d.decision_id)}
                    className="py-2.5 pr-4 font-mono-code text-[11px] font-semibold text-[#2563EB] cursor-pointer hover:underline"
                  >
                    {d.decision_id}
                  </td>
                  <td className="py-2.5 pr-4">
                    <div className="font-medium text-[#0F172A]">{d.invoice_id}</div>
                    <div className="text-[11px] text-[#64748B]">{d.vendor_id}</div>
                  </td>
                  <td className="py-2.5 pr-4">
                    <DecisionBadge decision={d.provisional_decision} />
                  </td>
                  <td className="py-2.5 pr-4">
                    <DecisionBadge decision={d.final_decision} />
                  </td>
                  <td className="py-2.5 pr-4">
                    {d.outcome_status === "VERIFIED" ? (
                      <span className="inline-flex items-center gap-1 text-[11px] font-medium text-[#15803D]">
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        Verified
                      </span>
                    ) : (
                      <span className="text-[11px] text-[#64748B]">Pending</span>
                    )}
                  </td>
                  <td className="py-2.5 pr-4 font-mono-code text-[11px] text-[#64748B]">
                    {d.record_hash.slice(0, 14)}...
                  </td>
                  <td className="py-2.5 text-right space-x-2">
                    <a
                      href={`${api.baseUrl}/decisions/${encodeURIComponent(d.decision_id)}/export?format=json`}
                      className="inline-flex items-center gap-1 px-2 py-1 rounded border border-[#E2E8F0] text-[11px] text-[#0F172A] hover:bg-slate-50"
                    >
                      <Download className="w-3 h-3" /> JSON
                    </a>
                    <a
                      href={`${api.baseUrl}/decisions/${encodeURIComponent(d.decision_id)}/export?format=report`}
                      className="inline-flex items-center gap-1 px-2 py-1 rounded border border-[#E2E8F0] text-[11px] text-[#0F172A] hover:bg-slate-50"
                    >
                      <FileText className="w-3 h-3" /> TXT
                    </a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  );
};
