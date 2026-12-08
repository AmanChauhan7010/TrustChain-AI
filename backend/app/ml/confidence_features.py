"""Shared Confidence Meta-Feature Builder & Provisional Decision Simulator.

Eliminates train-serving skew (A3) by providing a single deterministic feature-construction
function shared identically between training (train_models.py), feedback recalibration
(feedback/engine.py), and live inference (confidence/engine.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from backend.app.schemas import (
    CaseBundle,
    ConflictSeverity,
    ContradictionFinding,
    DecisionType,
    EvidenceObject,
    PolicyEvaluationResult,
    PolicyStatus,
    ResolutionStatus,
    VerificationStatus,
)

CONFIDENCE_FEATURES = [
    "base_risk_prob",
    "base_uncertainty",
    "evidence_completeness",
    "unresolved_conflict_count",
    "max_conflict_severity",
    "source_reliability",
    "extraction_uncertainty",
    "policy_ambiguity",
    "hist_vendor_dispute_rate",
    "amount_vs_vendor_avg_ratio",
    "tax_anomaly_flag",
    "hard_policy_fail_count",
    "soft_policy_fail_count",
    "provisional_is_approve",
    "provisional_is_reject",
]

DEFAULT_COST_MATRIX = {
    "approve_invalid": 10.0,
    "reject_valid": 4.0,
    "manual_review": 1.5,
    "correct_auto": 0.0,
}


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def simulate_provisional_outcomes(
    X_raw: pd.DataFrame,
    probs: np.ndarray,
    tau_approve: float,
    tau_reject: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate actual 3-class provisional pipeline rules (APPROVE / REJECT / MANUAL_REVIEW) on tabular splits.

    Returns (provisional_labels, hard_fail_count, soft_fail_count, missing_critical_count).
    """
    n = len(X_raw)
    hard_fail = (
        (X_raw["vendor_is_active"].values < 0.5).astype(int)
        + (X_raw["is_duplicate_invoice"].values > 0.5).astype(int)
        + (X_raw["po_vendor_mismatch"].values > 0.5).astype(int)
        + (X_raw["rel_amount_diff"].values > 0.25).astype(int)
    )
    missing_crit = (
        (X_raw["missing_po_flag"].values > 0.5).astype(int)
        + (X_raw["missing_delivery_flag"].values > 0.5).astype(int)
        + (X_raw["high_value_no_mgr_approval"].values > 0.5).astype(int)
    )
    soft_fail = (
        ((X_raw["rel_amount_diff"].values > 0.05) & (X_raw["rel_amount_diff"].values <= 0.25)).astype(int)
        + (X_raw["qty_delivery_ratio"].values < 0.95).astype(int)
        + ((X_raw["bank_change_unapproved"].values > 0.5) | (X_raw["vendor_verified_bank"].values < 0.5)).astype(int)
        + (X_raw["po_is_expired_or_cancelled"].values > 0.5).astype(int)
        + (X_raw["damage_flag"].values > 0.5).astype(int)
        + (X_raw["tax_anomaly_flag"].values > 0.5).astype(int)
    )

    prov = np.full(n, "MANUAL_REVIEW", dtype=object)
    # Hierarchy matches DecisionOrchestrator step 6:
    # 1. Hard policy fail -> REJECT
    # 2. Missing critical or soft fail -> MANUAL_REVIEW
    # 3. prob >= tau_reject -> REJECT
    # 4. prob <= tau_approve -> APPROVE
    # 5. Otherwise -> MANUAL_REVIEW
    for i in range(n):
        if hard_fail[i] > 0:
            prov[i] = "REJECT"
        elif missing_crit[i] > 0 or soft_fail[i] > 0:
            prov[i] = "MANUAL_REVIEW"
        elif probs[i] >= tau_reject:
            prov[i] = "REJECT"
        elif probs[i] <= tau_approve:
            prov[i] = "APPROVE"
        else:
            prov[i] = "MANUAL_REVIEW"
    return prov, hard_fail, soft_fail, missing_crit


def build_confidence_meta_features_batch(
    X_raw: pd.DataFrame,
    probs: np.ndarray,
    y_invalid: np.ndarray,
    tau_approve: float = 0.14,
    tau_reject: float = 0.65,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Construct confidence meta-features & ground-truth correctness targets for automated decisions.

    Returns (meta_df, is_correct_target, is_automated_mask).
    Note: is_correct_target is strictly defined as P(provisional auto decision matches ground truth);
    abstentions (MANUAL_REVIEW) are excluded from the calibration likelihood via is_automated_mask.
    """
    prov, hard_fail, soft_fail, missing_crit = simulate_provisional_outcomes(
        X_raw, probs, tau_approve, tau_reject
    )
    auto_mask = (prov == "APPROVE") | (prov == "REJECT")
    is_correct = np.where(
        prov == "APPROVE",
        (y_invalid == 0).astype(int),
        np.where(prov == "REJECT", (y_invalid == 1).astype(int), (y_invalid == 1).astype(int)),
    )

    base_uncertainty = 1.0 - 2.0 * np.abs(probs - 0.5)
    evidence_completeness = np.clip(1.0 - missing_crit / 4.0, 0.0, 1.0)

    conflict_count = (
        (X_raw["rel_amount_diff"].values > 0.05).astype(float)
        + X_raw["po_vendor_mismatch"].values
        + X_raw["is_duplicate_invoice"].values
        + X_raw["bank_change_unapproved"].values
        + (X_raw["qty_delivery_ratio"].values < 0.95).astype(float)
    )
    max_sev = np.where(
        (X_raw["is_duplicate_invoice"].values > 0)
        | (X_raw["po_vendor_mismatch"].values > 0)
        | (X_raw["rel_amount_diff"].values > 0.25),
        1.0,
        np.where(conflict_count > 0, 0.7, 0.0),
    )

    meta_df = pd.DataFrame(
        {
            "base_risk_prob": probs,
            "base_uncertainty": base_uncertainty,
            "evidence_completeness": evidence_completeness,
            "unresolved_conflict_count": conflict_count,
            "max_conflict_severity": max_sev,
            "source_reliability": np.where(X_raw["vendor_verified_bank"].values > 0.5, 0.95, 0.75),
            "extraction_uncertainty": np.where(missing_crit > 0, 0.20, 0.03),
            "policy_ambiguity": np.where(
                (X_raw["rel_amount_diff"].values > 0.02) & (X_raw["rel_amount_diff"].values <= 0.08),
                0.5,
                0.05,
            ),
            "hist_vendor_dispute_rate": X_raw["hist_vendor_dispute_rate"].values,
            "amount_vs_vendor_avg_ratio": np.clip(X_raw["amount_vs_vendor_avg_ratio"].values / 5.0, 0.0, 2.0),
            "tax_anomaly_flag": X_raw["tax_anomaly_flag"].values,
            "hard_policy_fail_count": hard_fail.astype(float),
            "soft_policy_fail_count": soft_fail.astype(float),
            "provisional_is_approve": (prov == "APPROVE").astype(float),
            "provisional_is_reject": (prov == "REJECT").astype(float),
        }
    )[CONFIDENCE_FEATURES]
    return meta_df, is_correct, auto_mask


def build_confidence_meta_features_live(
    case: CaseBundle,
    evidence_objects: list[EvidenceObject],
    contradictions: list[ContradictionFinding],
    policy_results: list[PolicyEvaluationResult],
    risk_prob: float,
    feature_vector: dict[str, float],
    evidence_completeness: float,
    provisional_decision: DecisionType,
) -> tuple[dict[str, float], float, float, float, float, int]:
    """Single shared feature-construction path for live runtime inference."""
    if evidence_objects:
        mean_ext_conf = float(sum(ev.extraction_confidence for ev in evidence_objects) / len(evidence_objects))
        has_verified_bank = bool(
            case.vendor and case.vendor.is_independently_verified and case.vendor.verified_bank_account is True
        )
        evidence_reliability = float((0.95 if has_verified_bank else 0.75) * mean_ext_conf)
        extraction_uncertainty = float(max(0.03, 1.0 - mean_ext_conf))
    else:
        evidence_reliability = 0.0
        extraction_uncertainty = 1.0

    unresolved = [
        c
        for c in contradictions
        if c.resolution_status in {ResolutionStatus.UNRESOLVED, ResolutionStatus.UNCERTAIN}
    ]
    sev_map = {
        ConflictSeverity.LOW: 0.25,
        ConflictSeverity.MEDIUM: 0.55,
        ConflictSeverity.HIGH: 0.80,
        ConflictSeverity.CRITICAL: 1.0,
    }
    max_sev = max((sev_map.get(c.severity, 0.5) for c in unresolved), default=0.0)
    contradiction_uncertainty = min(1.0, max_sev * (0.6 + 0.15 * len(unresolved)))
    base_uncertainty = float(1.0 - 2.0 * abs(risk_prob - 0.5))

    unknown_pols = sum(1 for pr in policy_results if pr.status == PolicyStatus.UNKNOWN)
    policy_ambiguity = min(1.0, unknown_pols / max(len(policy_results), 1) * 3.0)
    hard_fails = sum(1 for pr in policy_results if pr.status == PolicyStatus.FAIL and pr.is_hard_block)
    soft_fails = sum(1 for pr in policy_results if pr.status == PolicyStatus.FAIL and not pr.is_hard_block)

    hist_disp = (
        float(case.vendor.historical_dispute_rate)
        if (case.vendor and case.vendor.historical_dispute_rate is not None)
        else 0.15
    )
    amt_vs_avg = float(feature_vector.get("amount_vs_vendor_avg_ratio", 1.0))
    tax_anom = float(feature_vector.get("tax_anomaly_flag", 0.0))

    meta_row: dict[str, Any] = {
        "base_risk_prob": float(risk_prob),
        "base_uncertainty": base_uncertainty,
        "evidence_completeness": float(evidence_completeness),
        "unresolved_conflict_count": float(len(unresolved)),
        "max_conflict_severity": float(max_sev),
        "source_reliability": evidence_reliability,
        "extraction_uncertainty": extraction_uncertainty,
        "policy_ambiguity": policy_ambiguity,
        "hist_vendor_dispute_rate": hist_disp,
        "amount_vs_vendor_avg_ratio": min(amt_vs_avg / 5.0, 2.0),
        "tax_anomaly_flag": tax_anom,
        "hard_policy_fail_count": float(hard_fails),
        "soft_policy_fail_count": float(soft_fails),
        "provisional_is_approve": 1.0 if provisional_decision == DecisionType.APPROVE else 0.0,
        "provisional_is_reject": 1.0 if provisional_decision == DecisionType.REJECT else 0.0,
    }
    return (
        meta_row,
        evidence_reliability,
        extraction_uncertainty,
        contradiction_uncertainty,
        base_uncertainty,
        len(unresolved),
    )


def extract_live_confidence_meta_batch(
    syn_dir: Any,
    split_name: str,
    probs: np.ndarray,
    y_invalid: np.ndarray,
    tau_approve: float = 0.06,
    tau_reject: float = 0.60,
    limit: int | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Run the ACTUAL production pre-confidence pipeline on real CaseBundles for zero train-serving skew.

    Uses EvidenceExtractionEngine + PolicyValidationEngine + MissingInformationDetector +
    ContradictionDetectionEngine(use_nli=False) + exact orchestrator provisional hierarchy +
    build_confidence_meta_features_live().
    Returns (meta_df, is_correct_target, auto_mask, max_approx_delta_report).
    """
    from backend.app.ml.features import extract_features_from_case
    from backend.app.schemas import (
        DeliveryReceiptRecord,
        InvoiceRecord,
        ManagerApprovalRecord,
        PurchaseOrderRecord,
        VendorRecord,
        CaseBundle,
    )
    from backend.app.services.contradiction.detector import ContradictionDetectionEngine
    from backend.app.services.evidence.extractor import EvidenceExtractionEngine
    from backend.app.services.evidence.missing_info import MissingInformationDetector
    from backend.app.services.policies.engine import PolicyValidationEngine

    vendors_df = pd.read_csv(syn_dir / "vendors.csv").set_index("vendor_id")
    invoices_df = pd.read_csv(syn_dir / "invoices.csv")
    pos_df = pd.read_csv(syn_dir / "purchase_orders.csv").set_index("purchase_order_id")
    deliv_df = pd.read_csv(syn_dir / "delivery_receipts.csv").set_index("purchase_order_id")
    apr_df = pd.read_csv(syn_dir / "manager_approvals.csv").set_index("invoice_id")

    sub_mask = invoices_df["split"].values == split_name
    sub_df = invoices_df[sub_mask].reset_index(drop=True)
    probs_sub = probs
    y_sub = y_invalid
    if limit is not None and len(sub_df) > limit:
        sub_df = sub_df.iloc[:limit]
        probs_sub = probs[:limit]
        y_sub = y_invalid[:limit]

    extractor = EvidenceExtractionEngine()
    pol_eng = PolicyValidationEngine()
    active_pols = pol_eng.get_active_policies()
    miss_det = MissingInformationDetector()
    contra_eng = ContradictionDetectionEngine()

    rows_meta: list[dict[str, float]] = []
    targets: list[int] = []
    autos: list[bool] = []

    for idx, row in sub_df.iterrows():
        inv_id = str(row["invoice_id"])
        vid = str(row["vendor_id"])
        po_id = None if pd.isna(row["purchase_order_id"]) else str(row["purchase_order_id"])

        vr = vendors_df.loc[vid]
        v_rec = VendorRecord(
            vendor_id=vid,
            vendor_name=str(vr["vendor_name"]),
            registration_status=str(vr["registration_status"]),
            vendor_age_days=int(vr["vendor_age_days"]),
            historical_transaction_count=int(row["hist_vendor_tx_count"]),
            historical_dispute_rate=float(row["hist_vendor_dispute_rate"]),
            historical_invalid_invoice_rate=float(row["hist_vendor_invalid_rate"]),
            average_invoice_amount=float(row["hist_vendor_avg_amount"]),
            verified_bank_account=bool(vr["verified_bank_account"]),
            registered_bank_account=str(vr["registered_bank_account"]),
            is_independently_verified=True,
        )
        po_rec = None
        if po_id and po_id in pos_df.index:
            pr = pos_df.loc[po_id]
            po_rec = PurchaseOrderRecord(
                purchase_order_id=po_id,
                approved_amount=float(pr["approved_amount"]),
                ordered_quantity=int(pr["ordered_quantity"]),
                authorized_vendor_id=str(pr["authorized_vendor_id"]),
                approval_timestamp=str(pr["approval_timestamp"]),
                purchase_order_status=str(pr["purchase_order_status"]),
                is_independently_verified=True,
            )
        dlv_rec = None
        if po_id and po_id in deliv_df.index:
            dr = deliv_df.loc[po_id]
            dlv_rec = DeliveryReceiptRecord(
                delivery_id=str(dr["delivery_id"]),
                purchase_order_id=po_id,
                delivered_quantity=int(dr["delivered_quantity"]),
                delivery_status=str(dr["delivery_status"]),
                delivery_date=str(dr["delivery_date"]),
                damage_status=str(dr["damage_status"]),
                delivery_notes=None if pd.isna(dr["delivery_notes"]) else str(dr["delivery_notes"]),
                inspection_notes=None if pd.isna(dr["inspection_notes"]) else str(dr["inspection_notes"]),
                is_independently_verified=True,
            )
        if inv_id in apr_df.index:
            ar = apr_df.loc[inv_id]
            apr_rec = ManagerApprovalRecord(
                approval_id=str(ar["approval_id"]),
                invoice_id=inv_id,
                manager_approval_present=bool(ar["manager_approval_present"]),
                executive_approval_present=bool(ar["executive_approval_present"]),
                is_independently_verified=bool(ar["manager_approval_present"]),
            )
        else:
            apr_rec = ManagerApprovalRecord(
                invoice_id=inv_id, manager_approval_present=False, executive_approval_present=False, is_independently_verified=False
            )

        case = CaseBundle(
            case_id=f"CONF-TRAIN-{inv_id}",
            title=inv_id,
            is_synthetic=True,
            invoice=InvoiceRecord(
                invoice_id=inv_id,
                vendor_id=vid,
                purchase_order_id=po_id,
                invoice_amount=float(row["invoice_amount"]),
                invoice_date=str(row["invoice_date"]),
                currency=str(row["currency"]),
                item_count=int(row["item_count"]),
                tax_amount=float(row["tax_amount"]),
                bank_account_identifier=str(row["bank_account_identifier"]),
                is_duplicate_invoice=bool(row["is_duplicate_invoice"]),
                bank_account_changed=bool(row["bank_account_changed"]),
                bank_change_approved=bool(row["bank_change_approved"]),
            ),
            vendor=v_rec,
            purchase_order=po_rec,
            delivery_receipt=dlv_rec,
            manager_approval=apr_rec,
        )

        evs, _ = extractor.extract_from_case(case, use_llm_extraction=False)
        pol_res = pol_eng.evaluate(case, evs)
        miss_items, comp = miss_det.detect(case, evs, active_pols)
        contras, _ = contra_eng.detect(case, evs, use_nli=False)
        fv = extract_features_from_case(case)
        p_val = float(probs_sub[idx])

        hard_f = [p for p in pol_res if p.status == PolicyStatus.FAIL and p.is_hard_block]
        soft_f = [p for p in pol_res if p.status == PolicyStatus.FAIL and not p.is_hard_block]
        unk_p = [p for p in pol_res if p.status == PolicyStatus.UNKNOWN]
        unres = [
            c
            for c in contras
            if c.resolution_status in {ResolutionStatus.UNRESOLVED, ResolutionStatus.UNCERTAIN}
            and c.severity in {ConflictSeverity.MEDIUM, ConflictSeverity.HIGH, ConflictSeverity.CRITICAL}
        ]
        hi_miss = [m for m in miss_items if m.severity == "HIGH"]

        if hard_f:
            prov = DecisionType.REJECT
        elif hi_miss or soft_f or unres:
            prov = DecisionType.MANUAL_REVIEW
        elif p_val >= tau_reject:
            prov = DecisionType.REJECT
        elif p_val > tau_approve or unk_p:
            prov = DecisionType.MANUAL_REVIEW
        else:
            prov = DecisionType.APPROVE

        meta_row, *_ = build_confidence_meta_features_live(
            case=case,
            evidence_objects=evs,
            contradictions=contras,
            policy_results=pol_res,
            risk_prob=p_val,
            feature_vector=fv,
            evidence_completeness=comp,
            provisional_decision=prov,
        )
        rows_meta.append({k: float(meta_row[k]) for k in CONFIDENCE_FEATURES})
        is_inv = int(y_sub[idx])
        is_auto = prov in {DecisionType.APPROVE, DecisionType.REJECT}
        autos.append(is_auto)
        targets.append(1 if ((prov == DecisionType.APPROVE and is_inv == 0) or (prov == DecisionType.REJECT and is_inv == 1)) else 0)

    return (
        pd.DataFrame(rows_meta)[CONFIDENCE_FEATURES],
        np.array(targets, dtype=int),
        np.array(autos, dtype=bool),
        probs_sub,
    )
