import React, { useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  FlaskConical,
  Play,
  ShieldAlert,
  Sliders,
  Upload,
  X,
} from "lucide-react";
import { api } from "../api";
import { DecisionBadge, SectionCard } from "../components/Badges";
import type {
  CaseBundle,
  CaseSummary,
  DecisionAuditRecord,
  DocumentBundleUploadResponse,
  SensitivityOverride,
} from "../types";

const DOC_ROLES = [
  { role: "invoice", label: "Invoice Document", hint: "Required primary billing claim (.txt, .pdf, .json, .csv)" },
  { role: "purchase_order", label: "Purchase Order (PO)", hint: "Independent ERP PO approval & budget ceiling" },
  { role: "delivery_receipt", label: "Delivery Receipt (GRN)", hint: "Warehouse received quantities & condition" },
  { role: "inspection_report", label: "Inspection Report", hint: "Quality / damage findings" },
  { role: "vendor_record", label: "Vendor / Approval Record", hint: "Vendor registration status & verified bank" },
];

const PIPELINE_STEPS = [
  "Document Hash & Parsing",
  "Evidence & Provenance",
  "Policy & 3-Way Match",
  "DeBERTa NLI & Missing Info",
  "Risk & Confidence",
  "12-Check Self-Audit",
];

const FAULT_MODES = [
  { value: "", label: "Production Mode (No Fault Injection)" },
  { value: "improper_provisional_approve", label: "Sandbox: Improper Provisional APPROVE" },
  { value: "corrupted_provenance_hash", label: "Sandbox: Corrupted Provenance SHA-256" },
  { value: "contradictory_explanation", label: "Sandbox: Contradictory Rationale vs APPROVE" },
  { value: "policy_version_mismatch", label: "Sandbox: Stale Policy Version Tag" },
  { value: "corrupted_model_output", label: "Sandbox: Corrupted ML Probability (>1.0)" },
  { value: "corrupted_confidence_metadata", label: "Sandbox: Confidence Band Bypass" },
  { value: "decision_time_leakage", label: "Sandbox: Post-Decision Data Leakage" },
];

export const NewDecisionPage: React.FC<{
  preselectCaseId?: string | null;
  onEvaluated: (rec: DecisionAuditRecord) => void;
  onOpenIntelligence: (id: string) => void;
}> = ({ preselectCaseId, onEvaluated, onOpenIntelligence }) => {
  const [sourceTab, setSourceTab] = useState<"upload" | "benchmark">(preselectCaseId ? "benchmark" : "upload");
  const [caseEnv, setCaseEnv] = useState<"real_world" | "synthetic_testing">("real_world");
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [selectedCaseId, setSelectedCaseId] = useState<string>(preselectCaseId || "");
  const [selectedFiles, setSelectedFiles] = useState<Record<string, File | null>>({});
  const [uploadResult, setUploadResult] = useState<DocumentBundleUploadResponse | null>(null);
  const [faultMode, setFaultMode] = useState("");
  const [busy, setBusy] = useState(false);
  const [activeStage, setActiveStage] = useState(-1);
  const [error, setError] = useState<string | null>(null);
  const [latestRecord, setLatestRecord] = useState<DecisionAuditRecord | null>(null);

  // What-If Ephemeral Comparison State
  const [caseDetail, setCaseDetail] = useState<CaseBundle | null>(null);
  const [whatIfResult, setWhatIfResult] = useState<DecisionAuditRecord | null>(null);
  const [ovInvAmt, setOvInvAmt] = useState<string>("");
  const [ovPoAmt, setOvPoAmt] = useState<string>("");
  const [ovDelivQty, setOvDelivQty] = useState<string>("");
  const [ovMgrApproval, setOvMgrApproval] = useState<boolean>(false);

  useEffect(() => {
    api
      .getCases(60, caseEnv)
      .then((list) => {
        setCases(list);
        if (list.length > 0 && (!selectedCaseId || !list.some((c) => c.case_id === selectedCaseId))) {
          setSelectedCaseId(list[0].case_id);
        }
      })
      .catch(() => {});
  }, [caseEnv]);

  useEffect(() => {
    if (preselectCaseId) {
      if (preselectCaseId.startsWith("DEMO-") || preselectCaseId.startsWith("SYN-")) {
        setCaseEnv("synthetic_testing");
      } else if (preselectCaseId.startsWith("BPI-")) {
        setCaseEnv("real_world");
      }
      setSelectedCaseId(preselectCaseId);
      setSourceTab("benchmark");
    }
  }, [preselectCaseId]);

  useEffect(() => {
    if (sourceTab === "benchmark" && selectedCaseId) {
      api
        .getCase(selectedCaseId)
        .then((c) => {
          setCaseDetail(c);
          setOvInvAmt(String(c.invoice.invoice_amount));
          setOvPoAmt(String(c.purchase_order?.approved_amount ?? ""));
          setOvDelivQty(String(c.delivery_receipt?.delivered_quantity ?? ""));
          setOvMgrApproval(Boolean(c.manager_approval?.manager_approval_present));
        })
        .catch(() => {});
    }
  }, [selectedCaseId, sourceTab]);

  const animatePipelineAndRun = async (runner: () => Promise<DecisionAuditRecord>) => {
    setBusy(true);
    setError(null);
    setWhatIfResult(null);
    for (let i = 0; i < PIPELINE_STEPS.length - 1; i++) {
      setActiveStage(i);
      await new Promise((r) => setTimeout(r, 70));
    }
    try {
      const rec = await runner();
      setActiveStage(PIPELINE_STEPS.length - 1);
      setLatestRecord(rec);
      onEvaluated(rec);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Evaluation failed");
    } finally {
      setBusy(false);
    }
  };

  const handleUploadAndIngest = async (items: { file: File; role: string }[]) => {
    setBusy(true);
    setError(null);
    try {
      const res = await api.uploadDocumentBundle(items);
      setUploadResult(res);
      setCaseDetail(res.parsed_case_bundle);
      setOvInvAmt(String(res.parsed_case_bundle.invoice.invoice_amount));
      setOvPoAmt(String(res.parsed_case_bundle.purchase_order?.approved_amount ?? ""));
      setOvDelivQty(String(res.parsed_case_bundle.delivery_receipt?.delivered_quantity ?? ""));
      setOvMgrApproval(Boolean(res.parsed_case_bundle.manager_approval?.manager_approval_present));
      return res;
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Upload failed");
      return null;
    } finally {
      setBusy(false);
    }
  };

  const handleRunSampleIncomplete = async () => {
    const file = new File(
      [
        "Invoice ID: TEST-1\nVendor ID: UNKNOWN\nPurchase Order ID: PO-123\nInvoice Amount: 1000\nInvoice Date: 2026-12-01\nItem Count: 5\nDelivered Quantity: 5\n",
      ],
      "sample_incomplete_test_1.txt",
      { type: "text/plain" }
    );
    setSelectedFiles({ invoice: file });
    const uploaded = await handleUploadAndIngest([{ file, role: "invoice" }]);
    if (uploaded) {
      await animatePipelineAndRun(() =>
        api.evaluateDecision({
          case_bundle: uploaded.parsed_case_bundle,
          persist: true,
          workspace_type: "live",
        })
      );
    }
  };

  const handleRunSampleCompleteBundle = async () => {
    const files = [
      {
        role: "invoice",
        file: new File(
          [
            "Invoice ID: INV-000001\nVendor ID: VND-0337\nPurchase Order ID: PO-000001\nCurrency: INR\nInvoice Amount: 23487.95\nTax Amount: 1174.40\nInvoice Date: 2024-01-01\nItem Count: 15\nBank Account: ACCT-102352\n",
          ],
          "bundle_invoice.txt",
          { type: "text/plain" }
        ),
      },
      {
        role: "purchase_order",
        file: new File(
          [
            "Purchase Order ID: PO-000001\nAuthorized Vendor ID: VND-0337\nCurrency: INR\nPO Approved Amount: 23487.95\nOrdered Quantity: 103\nPO Approval Timestamp: 2023-12-22T00:17:03Z\nPurchase Order Status: APPROVED\n",
          ],
          "bundle_po.txt",
          { type: "text/plain" }
        ),
      },
      {
        role: "delivery_receipt",
        file: new File(
          [
            "Delivery ID: DLV-000001\nPurchase Order ID: PO-000001\nDelivered Quantity: 103\nDelivery Date: 2023-12-23\nDelivery Status: DELIVERED\nDamage Status: NONE\nDelivery Notes: Delivery of 103 units received at primary warehouse.\n",
          ],
          "bundle_grn.txt",
          { type: "text/plain" }
        ),
      },
      {
        role: "vendor_record",
        file: new File(
          [
            "Vendor ID: VND-0337\nVendor Name: Enterprise Supplier 337 Pvt Ltd\nVendor Registration Status: ACTIVE\nVerified Bank Account: true\nRegistered Bank Account: ACCT-102352\nVendor Age Days: 2088\nHistorical Transactions: 22\nHistorical Dispute Rate: 0.1818\nHistorical Invalid Rate: 0.0455\nAverage Invoice Amount: 41156.67\n",
          ],
          "bundle_vendor.txt",
          { type: "text/plain" }
        ),
      },
    ];
    const map: Record<string, File | null> = {};
    for (const f of files) map[f.role] = f.file;
    setSelectedFiles(map);
    const uploaded = await handleUploadAndIngest(files);
    if (uploaded) {
      await animatePipelineAndRun(() =>
        api.evaluateDecision({
          case_bundle: uploaded.parsed_case_bundle,
          persist: true,
          workspace_type: "live",
        })
      );
    }
  };

  const handleEvaluateUploaded = async () => {
    const items = Object.entries(selectedFiles)
      .filter(([, f]) => f !== null)
      .map(([role, f]) => ({ role, file: f as File }));
    if (items.length === 0 && !uploadResult) {
      setError("Attach at least one procurement document or load a sample bundle.");
      return;
    }
    let bundle = uploadResult?.parsed_case_bundle;
    if (items.length > 0 && !uploadResult) {
      const up = await handleUploadAndIngest(items);
      if (!up) return;
      bundle = up.parsed_case_bundle;
    }
    if (!bundle) return;
    await animatePipelineAndRun(() =>
      api.evaluateDecision({
        case_bundle: bundle,
        persist: true,
        workspace_type: "live",
        inject_fault_mode: faultMode || null,
      })
    );
  };

  const handleEvaluateBenchmark = async () => {
    await animatePipelineAndRun(() =>
      api.evaluateDecision({
        case_id: selectedCaseId,
        persist: true,
        inject_fault_mode: faultMode || null,
      })
    );
  };

  const handleRunWhatIf = async () => {
    if (!caseDetail) return;
    const overrides: SensitivityOverride = {
      invoice_amount: ovInvAmt ? Number(ovInvAmt) : undefined,
      po_approved_amount: ovPoAmt ? Number(ovPoAmt) : undefined,
      delivered_quantity: ovDelivQty ? Number(ovDelivQty) : undefined,
      manager_approval_present: ovMgrApproval,
    };
    setBusy(true);
    try {
      const rec = await api.evaluateDecision({
        case_bundle: caseDetail,
        overrides,
        persist: false,
      });
      setWhatIfResult(rec);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "What-If evaluation failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Honest Pipeline Execution Bar */}
      <div className="bg-white border border-[#E2E8F0] rounded-xl p-4">
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
          {PIPELINE_STEPS.map((label, idx) => {
            const done = activeStage >= idx;
            return (
              <div
                key={label}
                className={`flex items-center gap-2 px-3 py-2 rounded-lg border text-xs font-medium transition-colors ${
                  done
                    ? "bg-[#ECFDF5] border-[#BBF7D0] text-[#15803D]"
                    : "bg-[#F8FAFC] border-[#E2E8F0] text-[#64748B]"
                }`}
              >
                <span
                  className={`w-5 h-5 rounded-full flex items-center justify-center text-[10px] font-bold shrink-0 ${
                    done ? "bg-[#16A34A] text-white" : "bg-slate-200 text-slate-600"
                  }`}
                >
                  {idx + 1}
                </span>
                <span className="truncate">{label}</span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Mode Selector Tabs */}
      <div className="inline-flex bg-[#F1F5F9] p-1 rounded-xl border border-[#E2E8F0]">
        <button
          type="button"
          onClick={() => {
            setSourceTab("upload");
            setUploadResult(null);
          }}
          className={`px-4 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
            sourceTab === "upload" ? "bg-white text-[#0F172A] shadow-2xs" : "text-[#64748B] hover:text-[#0F172A]"
          }`}
        >
          1. Upload Procurement Bundle (Live)
        </button>
        <button
          type="button"
          onClick={() => setSourceTab("benchmark")}
          className={`px-4 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
            sourceTab === "benchmark" ? "bg-white text-[#0F172A] shadow-2xs" : "text-[#64748B] hover:text-[#0F172A]"
          }`}
        >
          2. Real BPI 2019 & Sandbox Scenarios
        </button>
      </div>

      {error && (
        <div className="bg-[#FEF2F2] border border-[#FECACA] text-[#B91C1C] rounded-xl px-4 py-3 text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Document Input or Benchmark Picker */}
        <div className="lg:col-span-7 space-y-6">
          {sourceTab === "upload" ? (
            <SectionCard
              title="Multi-Document Procurement Ingestion"
              subtitle="Upload categorized evidence files. Missing documents stay UNVERIFIED — never fabricated."
              rightAction={
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={handleRunSampleIncomplete}
                    className="px-2.5 py-1.5 rounded-lg border border-amber-200 bg-[#FFFBEB] text-[#B45309] text-[11px] font-semibold hover:bg-amber-100"
                  >
                    Try Partial TEST-1 (No PO)
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={handleRunSampleCompleteBundle}
                    className="px-2.5 py-1.5 rounded-lg border border-emerald-200 bg-[#ECFDF5] text-[#15803D] text-[11px] font-semibold hover:bg-emerald-100"
                  >
                    Try 4-Doc Bundle (Approve)
                  </button>
                </div>
              }
            >
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {DOC_ROLES.map((item) => {
                  const chosen = selectedFiles[item.role];
                  return (
                    <div
                      key={item.role}
                      className={`border rounded-xl p-3.5 transition-colors ${
                        chosen
                          ? "border-[#2563EB] bg-blue-50/40"
                          : "border-dashed border-[#CBD5E1] hover:border-[#2563EB] bg-[#F8FAFC]"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-[#0F172A]">{item.label}</span>
                        {chosen ? (
                          <button
                            type="button"
                            aria-label={`Remove ${item.label}`}
                            onClick={() => {
                              setUploadResult(null);
                              setSelectedFiles((prev) => ({ ...prev, [item.role]: null }));
                            }}
                            className="p-0.5 rounded hover:bg-slate-200 text-[#64748B] hover:text-[#DC2626]"
                          >
                            <X className="w-3.5 h-3.5" />
                          </button>
                        ) : (
                          <Upload className="w-3.5 h-3.5 text-[#64748B]" />
                        )}
                      </div>
                      <label className="block cursor-pointer mt-1">
                        <p className="text-[11px] text-[#64748B] truncate">
                          {chosen ? chosen.name : item.hint}
                        </p>
                        <input
                          type="file"
                          accept=".txt,.pdf,.json,.csv"
                          className="hidden"
                          onChange={(e) => {
                            const f = e.target.files?.[0] || null;
                            setUploadResult(null);
                            setSelectedFiles((prev) => ({ ...prev, [item.role]: f }));
                            e.currentTarget.value = "";
                          }}
                        />
                      </label>
                    </div>
                  );
                })}
              </div>

              {uploadResult && (
                <div className="mt-4 p-3.5 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] space-y-2 text-xs">
                  <div className="flex items-center justify-between font-semibold text-[#0F172A]">
                    <span>Ingested Bundle: {uploadResult.bundle_id}</span>
                    <span className="text-[11px] text-[#15803D]">
                      {uploadResult.documents.length} doc(s) SHA-256 hashed
                    </span>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {uploadResult.documents.map((d) => (
                      <span
                        key={d.document_id}
                        className="px-2 py-0.5 rounded bg-white border border-[#E2E8F0] text-[11px] text-[#475569] font-mono-code"
                      >
                        {d.document_role}: {d.sha256.slice(0, 12)}...
                      </span>
                    ))}
                  </div>
                  {uploadResult.documents.some((d) => (d.format_warnings || []).length > 0) && (
                    <div className="text-[11px] text-[#B45309] font-medium">
                      {uploadResult.documents.flatMap((d) => d.format_warnings || []).join(" ")}
                    </div>
                  )}
                  {uploadResult.conflicts.length > 0 && (
                    <div className="text-[11px] text-[#B91C1C] font-medium">
                      Preserved {uploadResult.conflicts.length} cross-document conflict(s) for verification.
                    </div>
                  )}
                </div>
              )}

              <div className="mt-4 pt-4 border-t border-[#E2E8F0] flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <FlaskConical className="w-4 h-4 text-[#4F46E5]" />
                  <select
                    value={faultMode}
                    onChange={(e) => setFaultMode(e.target.value)}
                    className="text-xs border border-[#E2E8F0] rounded-lg px-2.5 py-1.5 bg-white text-[#0F172A]"
                  >
                    {FAULT_MODES.map((m) => (
                      <option key={m.value} value={m.value}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </div>

                <button
                  type="button"
                  disabled={busy}
                  onClick={handleEvaluateUploaded}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#2563EB] hover:bg-blue-700 text-white text-xs font-semibold shadow-2xs disabled:opacity-50"
                >
                  <Play className="w-3.5 h-3.5" />
                  <span>{busy ? "Evaluating..." : "Run Self-Auditing Pipeline"}</span>
                </button>
              </div>
            </SectionCard>
          ) : (
            <SectionCard
              title={caseEnv === "real_world" ? "Real-World BPI Challenge 2019 Procurement Traces" : "Synthetic Testing Sandbox"}
              subtitle={
                caseEnv === "real_world"
                  ? "Held-out SAP procurement cases (EUR, 3-way/2-way/Consignment, non-fabricated fields)"
                  : "Controlled edge cases for fault injection, NLI contradiction, and missing evidence regression"
              }
              rightAction={
                <div className="inline-flex bg-[#F1F5F9] p-0.5 rounded-lg border border-[#E2E8F0] text-[11px] font-semibold">
                  <button
                    type="button"
                    onClick={() => setCaseEnv("real_world")}
                    className={`px-2.5 py-1 rounded-md transition-colors ${
                      caseEnv === "real_world" ? "bg-white text-[#2563EB] shadow-2xs" : "text-[#64748B]"
                    }`}
                  >
                    Real BPI 2019
                  </button>
                  <button
                    type="button"
                    onClick={() => setCaseEnv("synthetic_testing")}
                    className={`px-2.5 py-1 rounded-md transition-colors ${
                      caseEnv === "synthetic_testing" ? "bg-white text-[#0F172A] shadow-2xs" : "text-[#64748B]"
                    }`}
                  >
                    Synthetic Sandbox
                  </button>
                </div>
              }
            >
              <div className="space-y-3">
                <select
                  value={selectedCaseId}
                  onChange={(e) => setSelectedCaseId(e.target.value)}
                  className="w-full text-xs border border-[#E2E8F0] rounded-lg px-3 py-2 bg-white text-[#0F172A] font-medium"
                >
                  {cases.map((c) => (
                    <option key={c.case_id} value={c.case_id}>
                      {c.case_id} — {c.title} ({c.currency} {c.invoice_amount.toLocaleString()})
                    </option>
                  ))}
                </select>

                {caseDetail && (
                  <div className="p-3.5 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] text-xs space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold text-[#0F172A]">{caseDetail.title}</span>
                      <span
                        className={`px-2 py-0.5 rounded text-[10px] font-semibold border ${
                          caseDetail.data_origin === "real_bpi2019"
                            ? "bg-blue-50 text-[#2563EB] border-blue-200"
                            : "bg-slate-100 text-[#475569] border-slate-200"
                        }`}
                      >
                        {caseDetail.data_origin === "real_bpi2019" ? "Real Data · BPI 2019" : "Synthetic Sandbox"}
                      </span>
                    </div>
                    <p className="text-[#475569]">{caseDetail.description}</p>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1 text-[11px]">
                      <div>
                        <span className="text-[#64748B]">Invoice:</span>{" "}
                        <span className="font-semibold">
                          {caseDetail.invoice.currency || "EUR"} {caseDetail.invoice.invoice_amount.toLocaleString()}
                        </span>
                      </div>
                      <div>
                        <span className="text-[#64748B]">PO Cap:</span>{" "}
                        <span className="font-semibold">
                          {caseDetail.purchase_order?.approved_amount?.toLocaleString() ?? "MISSING"}
                        </span>
                      </div>
                      <div>
                        <span className="text-[#64748B]">Ordered/Deliv:</span>{" "}
                        <span className="font-semibold">
                          {caseDetail.purchase_order?.ordered_quantity ?? "?"} /{" "}
                          {caseDetail.delivery_receipt?.delivered_quantity ?? "?"}
                        </span>
                      </div>
                      <div>
                        <span className="text-[#64748B]">Vendor Status:</span>{" "}
                        <span className="font-semibold">
                          {caseDetail.vendor?.registration_status ?? "UNVERIFIED"}
                        </span>
                      </div>
                    </div>
                    {Array.isArray(caseDetail.process_context?.pre_cutoff_timeline) &&
                      (caseDetail.process_context.pre_cutoff_timeline as Record<string, unknown>[]).length > 0 && (
                        <div className="pt-2 border-t border-[#E2E8F0]">
                          <div className="text-[11px] font-semibold text-[#475569] mb-1">
                            Pre-Cutoff SAP Process Events (Zero Future Leakage)
                          </div>
                          <div className="flex flex-wrap gap-1">
                            {(caseDetail.process_context.pre_cutoff_timeline as Record<string, unknown>[]).map(
                              (ev, i) => (
                                <span
                                  key={i}
                                  className="px-1.5 py-0.5 rounded bg-white border border-[#E2E8F0] text-[10px] text-[#334155]"
                                >
                                  #{String(ev.seq)} {String(ev.activity)}
                                </span>
                              )
                            )}
                          </div>
                        </div>
                      )}
                  </div>
                )}

                <div className="pt-3 border-t border-[#E2E8F0] flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2">
                    <span className="px-2 py-0.5 rounded bg-indigo-50 text-[#4F46E5] border border-indigo-200 text-[10px] font-bold">
                      DEV SANDBOX
                    </span>
                    <select
                      value={faultMode}
                      onChange={(e) => setFaultMode(e.target.value)}
                      className="text-xs border border-[#E2E8F0] rounded-lg px-2.5 py-1.5 bg-white text-[#0F172A]"
                    >
                      {FAULT_MODES.map((m) => (
                        <option key={m.value} value={m.value}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <button
                    type="button"
                    disabled={busy}
                    onClick={handleEvaluateBenchmark}
                    className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#2563EB] hover:bg-blue-700 text-white text-xs font-semibold shadow-2xs disabled:opacity-50"
                  >
                    <Play className="w-3.5 h-3.5" />
                    <span>{busy ? "Evaluating..." : "Evaluate Scenario"}</span>
                  </button>
                </div>
              </div>
            </SectionCard>
          )}

          {/* Interactive Ephemeral What-If Sensitivity Comparator */}
          {caseDetail && (
            <SectionCard
              title="Interactive What-If Sensitivity Simulator"
              subtitle="Ephemeral counterfactual check (non-causal sensitivity probe; never alters saved audit logs)"
            >
              <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 text-xs">
                <label className="space-y-1">
                  <span className="text-[#64748B] font-medium">Invoice Amount</span>
                  <input
                    type="number"
                    value={ovInvAmt}
                    onChange={(e) => setOvInvAmt(e.target.value)}
                    className="w-full px-2.5 py-1.5 border border-[#E2E8F0] rounded-lg bg-white"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[#64748B] font-medium">PO Approved Amount</span>
                  <input
                    type="number"
                    value={ovPoAmt}
                    onChange={(e) => setOvPoAmt(e.target.value)}
                    className="w-full px-2.5 py-1.5 border border-[#E2E8F0] rounded-lg bg-white"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[#64748B] font-medium">Delivered Qty</span>
                  <input
                    type="number"
                    value={ovDelivQty}
                    onChange={(e) => setOvDelivQty(e.target.value)}
                    className="w-full px-2.5 py-1.5 border border-[#E2E8F0] rounded-lg bg-white"
                  />
                </label>
                <label className="flex items-end gap-2 pb-2">
                  <input
                    type="checkbox"
                    checked={ovMgrApproval}
                    onChange={(e) => setOvMgrApproval(e.target.checked)}
                    className="rounded border-[#CBD5E1]"
                  />
                  <span className="font-medium text-[#0F172A]">Manager Approved</span>
                </label>
              </div>
              <div className="mt-3 flex items-center justify-between">
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleRunWhatIf}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] hover:bg-slate-100 text-xs font-semibold text-[#0F172A]"
                >
                  <Sliders className="w-3.5 h-3.5 text-[#4F46E5]" />
                  <span>Simulate Sensitivity</span>
                </button>
                {whatIfResult && (
                  <div className="flex items-center gap-2 text-xs">
                    <span className="text-[#64748B]">What-If Outcome:</span>
                    <DecisionBadge decision={whatIfResult.final_decision} />
                    <span className="text-[#475569] tabular-nums">
                      Risk {(whatIfResult.risk_prediction.invalid_invoice_probability * 100).toFixed(1)}%
                    </span>
                  </div>
                )}
              </div>
            </SectionCard>
          )}
        </div>

        {/* Right: Immediate Audit Verdict Preview */}
        <div className="lg:col-span-5 space-y-6">
          <SectionCard
            title="Live Self-Audited Output"
            subtitle="Decision trace & override outcome"
          >
            {!latestRecord ? (
              <div className="py-12 text-center space-y-2 text-xs text-[#64748B]">
                <ShieldAlert className="w-8 h-8 text-[#94A3B8] mx-auto" />
                <p>Run an uploaded bundle or sample scenario to inspect the full technical audit trail.</p>
              </div>
            ) : (
              <div className="space-y-4">
                <div className="p-4 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] flex items-center justify-between gap-3">
                  <div>
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                      Final Audited Decision
                    </div>
                    <div className="mt-1.5">
                      <DecisionBadge decision={latestRecord.final_decision} size="lg" />
                    </div>
                  </div>
                  <div className="text-right text-xs space-y-0.5 tabular-nums">
                    <div>
                      Risk:{" "}
                      <span className="font-bold text-[#0F172A]">
                        {(latestRecord.risk_prediction.invalid_invoice_probability * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div>
                      Confidence:{" "}
                      <span className="font-bold text-[#0F172A]">
                        {(latestRecord.confidence_estimate.decision_confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="text-[11px] text-[#64748B]">
                      Completeness {(latestRecord.confidence_estimate.evidence_completeness * 100).toFixed(0)}%
                    </div>
                  </div>
                </div>

                {latestRecord.audit_findings.override_applied && (
                  <div className="p-3 rounded-xl bg-[#FFFBEB] border border-[#FDE68A] text-xs text-[#B45309] space-y-1">
                    <div className="font-semibold">
                      Self-Audit Override Applied ({latestRecord.provisional_decision} → {latestRecord.final_decision})
                    </div>
                    <p>{latestRecord.audit_findings.override_reason}</p>
                  </div>
                )}

                <div className="space-y-1.5 text-xs">
                  <div className="font-semibold text-[#0F172A]">Primary Decision Rationale</div>
                  {latestRecord.decision_rationale.map((r, i) => (
                    <div key={i} className="flex items-start gap-2 text-[#475569]">
                      <CheckCircle2 className="w-3.5 h-3.5 text-[#2563EB] shrink-0 mt-0.5" />
                      <span>{r}</span>
                    </div>
                  ))}
                </div>

                {latestRecord.missing_information.length > 0 && (
                  <div className="space-y-1.5 text-xs">
                    <div className="font-semibold text-[#B45309]">Missing / Unverified Evidence</div>
                    {latestRecord.missing_information.slice(0, 4).map((m, i) => (
                      <div key={i} className="px-2.5 py-1.5 rounded-lg bg-[#FFFBEB] border border-[#FDE68A] text-[11px] text-[#92400E]">
                        <span className="font-semibold">{m.field_name}:</span> {m.explanation}
                      </div>
                    ))}
                  </div>
                )}

                <button
                  type="button"
                  onClick={() => onOpenIntelligence(latestRecord.decision_id)}
                  className="w-full py-2.5 rounded-lg bg-[#0F172A] hover:bg-slate-800 text-white text-xs font-semibold transition-colors"
                >
                  Open Full Decision Intelligence Trace →
                </button>
              </div>
            )}
          </SectionCard>
        </div>
      </div>
    </div>
  );
};
