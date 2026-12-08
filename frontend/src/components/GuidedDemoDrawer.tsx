import React from "react";
import { ArrowRight, CheckCircle2, Play, Sparkles, X } from "lucide-react";

export type PageKey =
  | "overview"
  | "new"
  | "intelligence"
  | "graph"
  | "audit"
  | "feedback"
  | "performance"
  | "policies";

export interface DemoStep {
  step: number;
  title: string;
  description: string;
  page: PageKey;
  actionLabel: string;
  caseId?: string;
}

export const GUIDED_DEMO_STEPS: DemoStep[] = [
  {
    step: 1,
    title: "Clean Baseline Approval (DEMO-001)",
    description:
      "Inspect a verified invoice matching PO approved amount, 100% GRN receipt, active vendor master, and calibrated low risk.",
    page: "intelligence",
    actionLabel: "Load DEMO-001 Decision",
    caseId: "DEMO-001",
  },
  {
    step: 2,
    title: "Zero Fabricated Evidence Guard (TEST-1)",
    description:
      "Test uploading an incomplete invoice asserting UNKNOWN vendor and PO-123 without documents -> safely escalates to MANUAL_REVIEW.",
    page: "new",
    actionLabel: "Go to Upload Evaluator",
  },
  {
    step: 3,
    title: "Cross-Document NLI Contradiction (DEMO-003)",
    description:
      "Observe DeBERTa NLI detect qualitative delivery/inspection discrepancies even when numeric totals look close.",
    page: "intelligence",
    actionLabel: "Inspect DEMO-003 Conflict",
    caseId: "DEMO-003",
  },
  {
    step: 4,
    title: "Hierarchical Evidence Graph",
    description:
      "Explore Left-to-Right provenance tracing from source SHA-256 document hashes -> claims -> policies -> Self-Audit gate.",
    page: "graph",
    actionLabel: "Open Evidence Explorer",
  },
  {
    step: 5,
    title: "Controlled Self-Auditor Override",
    description:
      "Run fault-injection mode in sandbox to watch the 12-check Independent Self-Auditor intercept an unsafe provisional APPROVE.",
    page: "new",
    actionLabel: "Try Sandbox Fault Mode",
  },
  {
    step: 6,
    title: "Audit Hash Chain & Provenance Check",
    description:
      "Recompute Schema v2.0 SHA-256 decision chain and verify every evidence provenance digest against tampering.",
    page: "audit",
    actionLabel: "Open Audit Center",
  },
  {
    step: 7,
    title: "Outcome Feedback & 5-Gate Safety Promotion",
    description:
      "Record verified outcomes, inspect error attribution, and run 5-gate validation recalibration.",
    page: "feedback",
    actionLabel: "Open Outcome Feedback",
  },
];

export const GuidedDemoDrawer: React.FC<{
  open: boolean;
  currentStep: number;
  onClose: () => void;
  onSelectStep: (step: DemoStep) => void;
}> = ({ open, currentStep, onClose, onSelectStep }) => {
  if (!open) return null;
  const active = GUIDED_DEMO_STEPS[currentStep] || GUIDED_DEMO_STEPS[0];

  return (
    <div className="fixed bottom-4 right-4 z-50 w-[calc(100vw-2rem)] sm:w-[390px] bg-white border border-[#E2E8F0] rounded-2xl shadow-xl overflow-hidden">
      <div className="px-4 py-3 bg-[#4F46E5] text-white flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Sparkles className="w-4 h-4" />
          <span className="text-xs font-semibold tracking-wide uppercase">
            Guided Walkthrough · Step {active.step} / {GUIDED_DEMO_STEPS.length}
          </span>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="p-1 rounded-lg hover:bg-white/15 transition-colors"
          aria-label="Close guided demo"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <div className="p-4 space-y-3">
        <div className="flex gap-1">
          {GUIDED_DEMO_STEPS.map((s, idx) => (
            <button
              key={s.step}
              type="button"
              onClick={() => onSelectStep(s)}
              className={`h-1.5 flex-1 rounded-full transition-colors ${
                idx === currentStep
                  ? "bg-[#4F46E5]"
                  : idx < currentStep
                  ? "bg-[#2563EB]/45"
                  : "bg-slate-200"
              }`}
              title={s.title}
            />
          ))}
        </div>

        <div>
          <h3 className="text-sm font-semibold text-[#0F172A]">{active.title}</h3>
          <p className="text-xs text-[#475569] mt-1 leading-relaxed">{active.description}</p>
        </div>

        <div className="flex items-center justify-between gap-2 pt-1">
          <button
            type="button"
            disabled={currentStep === 0}
            onClick={() => onSelectStep(GUIDED_DEMO_STEPS[currentStep - 1])}
            className="px-2.5 py-1.5 text-xs font-medium text-[#475569] bg-slate-100 hover:bg-slate-200 rounded-lg disabled:opacity-40"
          >
            Previous
          </button>

          <button
            type="button"
            onClick={() => onSelectStep(active)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-white bg-[#2563EB] hover:bg-blue-700 rounded-lg shadow-xs"
          >
            <Play className="w-3.5 h-3.5" />
            <span>{active.actionLabel}</span>
          </button>

          {currentStep < GUIDED_DEMO_STEPS.length - 1 ? (
            <button
              type="button"
              onClick={() => onSelectStep(GUIDED_DEMO_STEPS[currentStep + 1])}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-[#4F46E5] bg-indigo-50 hover:bg-indigo-100 rounded-lg"
            >
              <span>Next</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          ) : (
            <button
              type="button"
              onClick={onClose}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-[#15803D] bg-[#ECFDF5] rounded-lg"
            >
              <CheckCircle2 className="w-3.5 h-3.5" />
              <span>Done</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
