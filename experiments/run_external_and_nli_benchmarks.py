"""External Public Dataset & Challenging Contradiction Benchmark Runner.

Evaluates:
1. DeBERTa-v3-xsmall vs Offline Heuristic Fallback on:
   - Challenging Domain-Specific Contradiction Benchmark (50 pairs across 10 categories)
   - Official stanfordnlp/snli test subset (500 pairs)
2. Complete TrustChain AI on official DevLCodes/three-way-matching-dataset test split (500 cases),
   reported strictly separately from internal synthetic datasets.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.config import get_settings
from backend.app.services.contradiction.detector import ContradictionDetectionEngine
from backend.app.services.decision.orchestrator import DecisionOrchestrator
from backend.app.services.external_adapter import three_way_row_to_case


def _eval_nli_benchmark(
    detector: ContradictionDetectionEngine,
    items: list[dict[str, Any]],
    premise_key: str,
    hyp_key: str,
) -> dict[str, Any]:
    pairs = [(it[premise_key], it[hyp_key]) for it in items]
    y_true = np.array([1 if it.get("label") == "CONTRADICTION" or it.get("ground_truth_label") == "CONTRADICTION" else 0 for it in items])

    # 1. DeBERTa NLI inference
    deberta_res, mode = detector.classify_text_pairs(pairs)
    y_pred_deb = np.array([1 if r["label"] == "CONTRADICTION" and r["contradiction_prob"] >= 0.65 else 0 for r in deberta_res])

    # 2. Offline Heuristic Fallback (evaluated independently!)
    heur_res = [detector._heuristic_nli(p, h) for p, h in pairs]
    y_pred_heur = np.array([1 if r["label"] == "CONTRADICTION" and r["contradiction_prob"] >= 0.65 else 0 for r in heur_res])

    # Collect actual DeBERTa failure examples (honest reporting!)
    failures = []
    for it, yt, yp, dr in zip(items, y_true, y_pred_deb, deberta_res):
        if yt != yp and len(failures) < 8:
            failures.append(
                {
                    "id": it.get("id"),
                    "category": it.get("category", "snli"),
                    "claim_a": it[premise_key],
                    "claim_b": it[hyp_key],
                    "true_is_contradiction": bool(yt),
                    "predicted_label": dr["label"],
                    "contradiction_prob": round(dr["contradiction_prob"], 4),
                }
            )

    return {
        "samples": len(items),
        "deberta_nli": {
            "inference_mode": mode,
            "precision": round(float(precision_score(y_true, y_pred_deb, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred_deb, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred_deb, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred_deb)), 4),
            "confusion_matrix": confusion_matrix(y_true, y_pred_deb).tolist(),
        },
        "heuristic_fallback": {
            "inference_mode": "Layer2_Fallback",
            "precision": round(float(precision_score(y_true, y_pred_heur, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred_heur, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred_heur, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred_heur)), 4),
            "confusion_matrix": confusion_matrix(y_true, y_pred_heur).tolist(),
        },
        "deberta_failure_examples": failures,
    }


def _eval_three_way_external(ext_path: Path) -> dict[str, Any]:
    if not ext_path.exists():
        return {"status": "NOT_ACQUIRED"}
    rows = json.loads(ext_path.read_text(encoding="utf-8"))
    orch = DecisionOrchestrator()
    from backend.app.services.evidence.extractor import EvidenceExtractionEngine
    from backend.app.services.procurement.three_way_verifier import ProcurementThreeWayVerifier, ThreeWayTolerances

    extractor = EvidenceExtractionEngine()
    # Standard configurable accounting tolerances for external 3-way matching evaluator
    verifier = ProcurementThreeWayVerifier(
        ThreeWayTolerances(abs_math_tol=0.05, price_variance_tol_pct=0.02, qty_overbill_tol_pct=0.0, total_variance_tol_pct=0.03)
    )

    preds = []
    proc_preds = []
    expected = []
    gt_valid = []
    latencies = []
    prov_ok = []
    abstention_reasons: dict[str, int] = {
        "missing_delivery_receipt": 0,
        "missing_vendor_registry_schema_gap": 0,
        "missing_manager_approval_schema_gap": 0,
        "procurement_discrepancy_or_policy_fail": 0,
        "ml_risk_or_confidence_uncertainty": 0,
        "semantic_contradiction": 0,
    }

    for r in rows:
        case, exp_dec = three_way_row_to_case(r)
        rec = orch.evaluate(case, use_nli=True)
        preds.append(rec.final_decision.value)
        expected.append(exp_dec)
        gt_valid.append(bool(case.ground_truth_outcome.actual_invoice_validity))
        latencies.append(rec.inference_latency_ms)
        prov_ok.append(len(rec.evidence_objects) >= 5)

        # Standalone deterministic 3-way procurement evaluation (no ERP-only vendor/manager-approval schema gap)
        evs, _ = extractor.extract_from_case(case, use_llm_extraction=False)
        idx_c = 1
        def _nid():
            nonlocal idx_c
            idx_c += 1
            return f"TWM-{idx_c}"
        twm_findings, _ = verifier.verify(case, evs, _nid)
        twm_fields = {f.field_name for f in twm_findings}
        po = case.purchase_order
        dlv = case.delivery_receipt
        inv = case.invoice

        if inv.is_duplicate_invoice or "invoice_math_error" in twm_fields or "invoice_line_math_error" in twm_fields or "invoice_subtotal_math_error" in twm_fields or (po and po.authorized_vendor_id and inv.vendor_id != po.authorized_vendor_id) or "currency_mismatch" in twm_fields:
            proc_dec = "REJECT"
        elif dlv is None or dlv.damage_status == "MAJOR_DAMAGE" or bool(twm_fields):
            proc_dec = "MANUAL_REVIEW"
        elif po and po.approved_amount and abs(inv.invoice_amount - po.approved_amount) / max(po.approved_amount, 1.0) > 0.03:
            proc_dec = "MANUAL_REVIEW"
        elif dlv and po and inv.item_count and not inv.line_items and (dlv.delivered_quantity or 0) < (po.ordered_quantity or 0):
            proc_dec = "MANUAL_REVIEW"
        else:
            proc_dec = "APPROVE"
        proc_preds.append(proc_dec)

        if rec.final_decision.value == "MANUAL_REVIEW":
            missing_fields = {m.field_name for m in rec.missing_information}
            failed_pols = {p.policy_id for p in rec.policy_evaluations if p.status.value == "FAIL"}
            if "delivery_receipt_verification" in missing_fields or "delivery_receipt" in missing_fields:
                abstention_reasons["missing_delivery_receipt"] += 1
            elif "vendor_verification" in missing_fields or "vendor_verified_bank_account" in missing_fields:
                abstention_reasons["missing_vendor_registry_schema_gap"] += 1
            elif "manager_approval_present" in missing_fields or "POL-001" in failed_pols:
                abstention_reasons["missing_manager_approval_schema_gap"] += 1
            elif failed_pols:
                abstention_reasons["procurement_discrepancy_or_policy_fail"] += 1
            elif rec.contradictions:
                abstention_reasons["semantic_contradiction"] += 1
            else:
                abstention_reasons["ml_risk_or_confidence_uncertainty"] += 1

    preds_arr = np.array(preds)
    proc_arr = np.array(proc_preds)
    exp_arr = np.array(expected)
    valid_arr = np.array(gt_valid)

    # 3-class confusion matrix (APPROVE, REJECT, MANUAL_REVIEW)
    labels_3 = ["APPROVE", "REJECT", "MANUAL_REVIEW"]
    cm_3class = confusion_matrix(exp_arr, preds_arr, labels=labels_3).tolist()
    cm_proc_3class = confusion_matrix(exp_arr, proc_arr, labels=labels_3).tolist()

    exact_3class_acc = float(np.mean(preds_arr == exp_arr))
    proc_exact_3class_acc = float(np.mean(proc_arr == exp_arr))
    auto_mask = preds_arr != "MANUAL_REVIEW"
    coverage = float(np.mean(auto_mask))
    manual_rate = 1.0 - coverage

    invalid_mask = ~valid_arr
    fa_per_invalid = float(np.mean(preds_arr[invalid_mask] == "APPROVE")) if np.any(invalid_mask) else 0.0
    approved_mask = preds_arr == "APPROVE"
    fa_per_approved = float(np.mean(~valid_arr[approved_mask])) if np.any(approved_mask) else 0.0
    fr_per_valid = float(np.mean(preds_arr[valid_arr] == "REJECT")) if np.any(valid_arr) else 0.0

    proc_fa_inv = float(np.mean(proc_arr[invalid_mask] == "APPROVE")) if np.any(invalid_mask) else 0.0
    proc_mr_rate = float(np.mean(proc_arr == "MANUAL_REVIEW"))
    proc_auto = proc_arr != "MANUAL_REVIEW"
    proc_sel_acc = float(np.mean(np.where(proc_arr[proc_auto] == "APPROVE", valid_arr[proc_auto], ~valid_arr[proc_auto]))) if np.any(proc_auto) else 0.0

    if np.any(auto_mask):
        sel_correct = np.where(preds_arr[auto_mask] == "APPROVE", valid_arr[auto_mask], ~valid_arr[auto_mask])
        sel_acc = float(np.mean(sel_correct))
    else:
        sel_acc = 0.0

    return {
        "dataset": "DevLCodes/three-way-matching-dataset (Structured Ground-Truth JSON — Diagnostic Evaluation, Not Raw PDF OCR)",
        "total_cases": len(rows),
        "exact_3class_verdict_agreement": round(exact_3class_acc, 4),
        "confusion_matrix_labels": labels_3,
        "confusion_matrix_3class": cm_3class,
        "automation_coverage": round(coverage, 4),
        "manual_review_rate": round(manual_rate, 4),
        "abstention_reason_breakdown": abstention_reasons,
        "selective_decision_accuracy": round(sel_acc, 4),
        "false_approval_per_all_invalid": round(fa_per_invalid, 4),
        "false_approval_per_all_approved": round(fa_per_approved, 4),
        "false_rejection_rate": round(fr_per_valid, 4),
        "procurement_3way_verifier_standalone": {
            "exact_3class_verdict_agreement": round(proc_exact_3class_acc, 4),
            "confusion_matrix_3class": cm_proc_3class,
            "manual_review_rate": round(proc_mr_rate, 4),
            "selective_decision_accuracy": round(proc_sel_acc, 4),
            "false_approval_per_all_invalid": round(proc_fa_inv, 4),
        },
        "evidence_extraction_success_rate": round(float(np.mean(prov_ok)), 4),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def run_all_external_benchmarks() -> dict[str, Any]:
    settings = get_settings()
    detector = ContradictionDetectionEngine()

    chal_path = ROOT_DIR / "data" / "benchmarks" / "challenging_contradictions.json"
    chal_items = json.loads(chal_path.read_text(encoding="utf-8"))
    chal_eval = _eval_nli_benchmark(detector, chal_items, "claim_a", "claim_b")

    snli_path = ROOT_DIR / "data" / "external" / "snli_test_500.json"
    snli_eval = (
        _eval_nli_benchmark(
            detector,
            json.loads(snli_path.read_text(encoding="utf-8")),
            "premise",
            "hypothesis",
        )
        if snli_path.exists()
        else {"status": "NOT_ACQUIRED"}
    )

    twm_eval = _eval_three_way_external(ROOT_DIR / "data" / "external" / "three_way_matching_test.json")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "note": "External benchmarks reported strictly separately from internal synthetic datasets.",
        "challenging_domain_contradiction_benchmark": chal_eval,
        "snli_official_test_subset": snli_eval,
        "three_way_matching_external_benchmark": twm_eval,
    }
    out_path = settings.REPORTS_DIR / "metrics" / "external_and_nli_benchmarks.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_all_external_benchmarks(), indent=2))
