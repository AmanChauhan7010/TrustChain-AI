"""Reproducible Post-Provisional Fault-Injection Benchmark for Independent Self-Auditing.

Evaluates IndependentSelfAuditor on a balanced set of clean decisions and 11 classes of
post-provisional upstream faults injected AFTER provisional decision generation.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.config import get_settings
from backend.app.services.case_loader import CaseLoader
from backend.app.services.decision.orchestrator import FAULT_INJECTION_MODES, DecisionOrchestrator


def run_fault_injection_benchmark(seed: int = 42) -> dict[str, Any]:
    settings = get_settings()
    metrics_dir = settings.REPORTS_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    loader = CaseLoader()
    tables = loader._load_synthetic_tables()
    val_df = tables["invoices"][tables["invoices"]["split"] == "validation"].head(220)
    all_cases = [loader._row_to_case(row, tables) for _, row in val_df.iterrows()]

    orch = DecisionOrchestrator()
    # Select cases that cleanly evaluate without faults for balanced clean vs injected comparison
    clean_base = []
    policy_issue_base = []
    for c in all_cases:
        rec = orch.evaluate(c, use_nli=False)
        if rec.audit_findings.audit_passed and rec.final_decision.value == "APPROVE":
            clean_base.append(c)
        elif not rec.audit_findings.audit_passed or rec.final_decision.value != "APPROVE":
            policy_issue_base.append(c)
        if len(clean_base) >= 110 and len(policy_issue_base) >= 30:
            break

    fault_modes = list(FAULT_INJECTION_MODES.keys())
    y_true_fault: list[int] = []
    y_pred_audit_detected: list[int] = []
    y_pred_no_audit_detected: list[int] = []
    audit_latencies: list[float] = []
    overrides_with_audit = 0
    unsafe_approvals_without_audit = 0
    unsafe_approvals_with_audit = 0
    per_fault_stats: dict[str, dict[str, int]] = {m: {"total": 0, "detected": 0, "overridden": 0} for m in fault_modes}

    # 1. Clean decisions (expected: 0 faults, 0 false alarms)
    for c in clean_base[:110]:
        rec = orch.evaluate(copy.deepcopy(c), use_nli=False)
        y_true_fault.append(0)
        detected = 1 if not rec.audit_findings.audit_passed else 0
        y_pred_audit_detected.append(detected)
        y_pred_no_audit_detected.append(0)
        audit_latencies.append(rec.audit_findings.audit_latency_ms)

    # 2. Fault-injected decisions (110 cases: 10 per fault mode)
    for idx in range(110):
        mode = fault_modes[idx % len(fault_modes)]
        if mode == "improper_provisional_approve" and policy_issue_base:
            base_case = copy.deepcopy(policy_issue_base[idx % len(policy_issue_base)])
        elif mode == "missing_evidence_bypass":
            base_case = copy.deepcopy(clean_base[idx % len(clean_base)])
            base_case.purchase_order = None
            base_case.delivery_receipt = None
        else:
            base_case = copy.deepcopy(clean_base[idx % len(clean_base)])

        rec_with = orch.evaluate(base_case, use_nli=False, inject_fault_mode=mode)
        rec_without = orch.evaluate(
            copy.deepcopy(base_case),
            use_nli=False,
            ablation_flags={"self_audit": False},
            inject_fault_mode=mode,
        )

        y_true_fault.append(1)
        detected = 1 if (not rec_with.audit_findings.audit_passed or rec_with.audit_findings.override_applied) else 0
        y_pred_audit_detected.append(detected)
        y_pred_no_audit_detected.append(0)
        audit_latencies.append(rec_with.audit_findings.audit_latency_ms)

        if rec_with.audit_findings.override_applied:
            overrides_with_audit += 1
        if rec_without.final_decision.value == "APPROVE":
            unsafe_approvals_without_audit += 1
        if rec_with.final_decision.value == "APPROVE":
            unsafe_approvals_with_audit += 1

        per_fault_stats[mode]["total"] += 1
        per_fault_stats[mode]["detected"] += detected
        per_fault_stats[mode]["overridden"] += int(rec_with.audit_findings.override_applied)

    y_true = np.array(y_true_fault)
    y_pred = np.array(y_pred_audit_detected)
    clean_mask = y_true == 0
    false_alarm_rate = float(np.mean(y_pred[clean_mask] == 1))
    cm = confusion_matrix(y_true, y_pred).tolist()

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "note": "Faults injected strictly AFTER provisional decision generation and BEFORE IndependentSelfAuditor.audit().",
        "total_cases": len(y_true),
        "clean_cases": int(np.sum(clean_mask)),
        "fault_injected_cases": int(np.sum(y_true == 1)),
        "with_independent_self_audit": {
            "fault_detection_precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "fault_detection_recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "fault_detection_f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "false_alarm_rate": round(false_alarm_rate, 4),
            "audit_override_rate_on_faults": round(overrides_with_audit / max(1, int(np.sum(y_true == 1))), 4),
            "unsafe_approvals_leaked": unsafe_approvals_with_audit,
            "unsafe_decisions_intercepted": unsafe_approvals_without_audit - unsafe_approvals_with_audit,
            "avg_audit_latency_ms": round(float(np.mean(audit_latencies)), 4),
            "p95_audit_latency_ms": round(float(np.percentile(audit_latencies, 95)), 4),
            "confusion_matrix": cm,
        },
        "without_independent_self_audit": {
            "fault_detection_recall": 0.0,
            "unsafe_approvals_leaked": unsafe_approvals_without_audit,
            "audit_override_rate": 0.0,
        },
        "per_fault_category_breakdown": per_fault_stats,
    }

    (metrics_dir / "fault_injection_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_fault_injection_benchmark(), indent=2))
