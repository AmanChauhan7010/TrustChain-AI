"""Independent Self-Auditing Engine.

Independently verifies the provisional decision before finalization across 11 governance
invariants:
1. Mandatory policy compliance (hard blocks & soft policy failures).
2. Material evidence support & non-empty verified claims.
3. Invalid / dangling evidence ID references.
4. Source provenance SHA-256 hash integrity.
5. Contradictory decision explanations vs provisional decision.
6. Policy configuration & rule version alignment against active registry.
7. Missing mandatory information & unresolved contradictions.
8. Stale / expired document timestamps.
9. ML model output validity & risk-band consistency.
10. Confidence metadata validity, band consistency, & abstention enforcement.
11. Decision-time information boundary (no future/outcome leakage).

Never delegates self-auditing to an LLM asking if its own answer is correct.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Optional

from backend.app.core.security import canonical_sha256
from backend.app.schemas import (
    AuditCheckItem,
    AuditFinding,
    CaseBundle,
    ConfidenceEstimate,
    ConflictSeverity,
    ContradictionFinding,
    DecisionType,
    EvidenceObject,
    MissingInfoItem,
    PolicyEvaluationResult,
    PolicyStatus,
    ResolutionStatus,
    RiskPrediction,
)


class IndependentSelfAuditor:
    """Audits provisional decisions and intercepts unsafe, unsupported, or corrupted outputs."""

    def audit(
        self,
        case: CaseBundle,
        evidence_objects: list[EvidenceObject],
        contradictions: list[ContradictionFinding],
        missing_info: list[MissingInfoItem],
        policy_results: list[PolicyEvaluationResult],
        risk_prediction: RiskPrediction,
        confidence_estimate: ConfidenceEstimate,
        provisional_decision: DecisionType,
        rationale: list[str],
        expected_policy_versions: Optional[dict[str, str]] = None,
        decision_timestamp: Optional[str] = None,
    ) -> AuditFinding:
        checks: list[AuditCheckItem] = []
        actions: list[str] = []
        audited_decision = provisional_decision
        override_reasons: list[str] = []
        now_dt = self._parse_date(decision_timestamp) or datetime.now(timezone.utc).date()

        # 1. Mandatory policy compliance & risk boundary guard
        hard_fails = [p for p in policy_results if p.status == PolicyStatus.FAIL and p.is_hard_block]
        soft_fails = [p for p in policy_results if p.status == PolicyStatus.FAIL and not p.is_hard_block]
        unknown_pols = [p for p in policy_results if p.status == PolicyStatus.UNKNOWN]
        policy_ok = True
        if hard_fails and provisional_decision != DecisionType.REJECT:
            policy_ok = False
            audited_decision = DecisionType.REJECT
            override_reasons.append(
                f"Hard-blocking policy violation ({', '.join(p.policy_id for p in hard_fails)}) mandates REJECT."
            )
        elif soft_fails and provisional_decision == DecisionType.APPROVE:
            policy_ok = False
            audited_decision = DecisionType.MANUAL_REVIEW
            override_reasons.append(
                f"Policy failure ({', '.join(p.policy_id for p in soft_fails)}) blocks automatic APPROVE."
            )
        elif unknown_pols and provisional_decision == DecisionType.APPROVE:
            policy_ok = False
            audited_decision = DecisionType.MANUAL_REVIEW
            override_reasons.append(
                f"Incomplete policy evaluation ({', '.join(p.policy_id for p in unknown_pols)} returned UNKNOWN) blocks automatic APPROVE."
            )
        elif (
            provisional_decision == DecisionType.APPROVE
            and not math.isnan(risk_prediction.invalid_invoice_probability)
            and risk_prediction.invalid_invoice_probability >= 0.45
        ):
            policy_ok = False
            audited_decision = DecisionType.MANUAL_REVIEW
            override_reasons.append(
                f"High ML risk ({risk_prediction.invalid_invoice_probability:.3f}) conflicts with provisional APPROVE."
            )
        checks.append(
            AuditCheckItem(
                check_name="mandatory_policy_compliance",
                passed=policy_ok,
                severity="CRITICAL" if hard_fails else ("HIGH" if not policy_ok else "INFO"),
                details="No unaddressed policy violations." if policy_ok else "; ".join(override_reasons[-1:]),
            )
        )

        # 2. Evidence support & invalid evidence references check
        ev_ids = {e.evidence_id for e in evidence_objects}
        dangling_pol_refs = [
            eid for p in policy_results for eid in p.evidence_ids if eid not in ev_ids
        ]
        dangling_conf_refs = [
            eid
            for c in contradictions
            for eid in (c.evidence_a_id, c.evidence_b_id)
            if eid not in ev_ids
        ]
        refs_valid = len(dangling_pol_refs) == 0 and len(dangling_conf_refs) == 0
        has_core_evidence = len(evidence_objects) >= 5
        # Unsupported REJECT without hard policy fail, high risk, or critical conflict
        unsupported_reject = (
            provisional_decision == DecisionType.REJECT
            and not hard_fails
            and risk_prediction.invalid_invoice_probability < 0.65
            and not any(c.severity == ConflictSeverity.CRITICAL for c in contradictions)
        )
        ev_support_ok = refs_valid and has_core_evidence and not unsupported_reject
        if not ev_support_ok:
            if audited_decision != DecisionType.REJECT or unsupported_reject:
                audited_decision = DecisionType.MANUAL_REVIEW
            override_reasons.append(
                "Invalid evidence references or unsupported provisional decision claims detected."
            )
        checks.append(
            AuditCheckItem(
                check_name="evidence_support_and_references",
                passed=ev_support_ok,
                severity="HIGH" if not ev_support_ok else "INFO",
                details=(
                    f"Verified {len(evidence_objects)} evidence objects and linkage."
                    if ev_support_ok
                    else f"Dangling refs={len(dangling_pol_refs) + len(dangling_conf_refs)}, core_ev={len(evidence_objects)}, unsupported_reject={unsupported_reject}."
                ),
            )
        )

        # 3. Source provenance SHA-256 hash integrity
        from backend.app.services.evidence.extractor import compute_evidence_provenance_hash

        corrupt_ev = 0
        for ev in evidence_objects:
            expected_hash = compute_evidence_provenance_hash(ev)
            if ev.provenance_hash != expected_hash:
                corrupt_ev += 1
        prov_ok = corrupt_ev == 0
        if not prov_ok and audited_decision == DecisionType.APPROVE:
            audited_decision = DecisionType.MANUAL_REVIEW
            override_reasons.append(f"Corrupted provenance SHA-256 hash on {corrupt_ev} evidence object(s).")
        elif not prov_ok:
            override_reasons.append(f"Corrupted provenance SHA-256 hash on {corrupt_ev} evidence object(s).")
        checks.append(
            AuditCheckItem(
                check_name="source_provenance_integrity",
                passed=prov_ok,
                severity="CRITICAL" if not prov_ok else "INFO",
                details="All evidence provenance SHA-256 hashes verified." if prov_ok else f"{corrupt_ev} evidence hashes mismatched.",
            )
        )

        # 4. Unresolved contradictions guard
        sig_conflicts = [
            c
            for c in contradictions
            if c.resolution_status in {ResolutionStatus.UNRESOLVED, ResolutionStatus.UNCERTAIN}
            and c.severity in {ConflictSeverity.MEDIUM, ConflictSeverity.HIGH, ConflictSeverity.CRITICAL}
        ]
        conflict_ok = len(sig_conflicts) == 0 or audited_decision != DecisionType.APPROVE
        if sig_conflicts and audited_decision == DecisionType.APPROVE:
            audited_decision = DecisionType.MANUAL_REVIEW
            override_reasons.append(f"{len(sig_conflicts)} unresolved contradiction(s) prohibit automated APPROVE.")
        if sig_conflicts:
            actions.append(f"Resolve {len(sig_conflicts)} detected evidence contradiction(s) before settlement.")
        checks.append(
            AuditCheckItem(
                check_name="unresolved_contradiction_guard",
                passed=conflict_ok,
                severity="HIGH" if sig_conflicts else "INFO",
                details=f"Detected {len(sig_conflicts)} unresolved significant contradiction(s).",
            )
        )

        # 5. Missing mandatory information & stale information guard
        high_missing = [m for m in missing_info if m.severity == "HIGH"]
        stale_items = [m for m in missing_info if m.category == "OUTDATED"]
        # Also independently inspect PO/invoice dates for staleness (>180 days)
        stale_detected = len(stale_items) > 0
        if case.purchase_order is not None:
            if case.purchase_order.purchase_order_status == "EXPIRED":
                stale_detected = True
            else:
                inv_d = self._parse_date(case.invoice.invoice_date)
                po_d = self._parse_date(case.purchase_order.approval_timestamp)
                if inv_d and po_d and (inv_d - po_d).days > 180:
                    stale_detected = True
        missing_ok = (len(high_missing) == 0 and not stale_detected) or audited_decision != DecisionType.APPROVE
        if (high_missing or stale_detected) and audited_decision == DecisionType.APPROVE:
            audited_decision = DecisionType.MANUAL_REVIEW
            override_reasons.append(
                f"Missing critical evidence ({len(high_missing)}) or stale record (stale={stale_detected}) blocks APPROVE."
            )
        for m in high_missing:
            actions.append(m.recommended_action)
        checks.append(
            AuditCheckItem(
                check_name="required_information_and_freshness",
                passed=missing_ok,
                severity="HIGH" if (high_missing or stale_detected) else "INFO",
                details=f"Completeness={confidence_estimate.evidence_completeness:.2f}, high_missing={len(high_missing)}, stale={stale_detected}.",
            )
        )

        # 6. Model output validity check
        p_val = risk_prediction.invalid_invoice_probability
        p_valid = (
            not math.isnan(p_val)
            and not math.isinf(p_val)
            and 0.0 <= p_val <= 1.0
            and bool(risk_prediction.model_version)
        )
        expected_band = "LOW" if p_val < 0.30 else ("HIGH" if p_val >= 0.65 else "MODERATE")
        band_ok = risk_prediction.predicted_risk_band == expected_band if p_valid else False
        model_ok = p_valid and band_ok
        if not model_ok:
            if audited_decision == DecisionType.APPROVE:
                audited_decision = DecisionType.MANUAL_REVIEW
            override_reasons.append(
                f"ML model output corruption (prob={p_val}, band={risk_prediction.predicted_risk_band}, ver={risk_prediction.model_version})."
            )
        checks.append(
            AuditCheckItem(
                check_name="ml_model_output_validity",
                passed=model_ok,
                severity="CRITICAL" if not model_ok else "INFO",
                details=f"Risk prob={p_val:.4f}, band={risk_prediction.predicted_risk_band}, ver={risk_prediction.model_version}."
                if p_valid
                else "Corrupted ML probability output.",
            )
        )

        # 7. Confidence metadata & abstention enforcement
        c_val = confidence_estimate.decision_confidence
        c_valid = (
            not math.isnan(c_val)
            and not math.isinf(c_val)
            and 0.0 <= c_val <= 1.0
            and bool(confidence_estimate.confidence_model_version)
        )
        c_hi = confidence_estimate.thresholds_used.get("high_confidence", 0.86)
        c_mod = confidence_estimate.thresholds_used.get("moderate_confidence", 0.55)
        exp_c_band = "HIGH" if c_val >= c_hi else ("MODERATE" if c_val >= c_mod else "LOW")
        c_band_ok = confidence_estimate.confidence_band == exp_c_band if c_valid else False
        abstention_ignored = audited_decision == DecisionType.APPROVE and (
            confidence_estimate.abstention_recommended or c_val < c_hi
        )
        conf_ok = c_valid and c_band_ok and not abstention_ignored
        if not conf_ok:
            if audited_decision == DecisionType.APPROVE:
                audited_decision = DecisionType.MANUAL_REVIEW
            override_reasons.append(
                f"Confidence metadata invalid or abstention ignored (conf={c_val}, band={confidence_estimate.confidence_band})."
            )
            actions.append("Escalate to human review due to confidence metadata or threshold check.")
        checks.append(
            AuditCheckItem(
                check_name="confidence_calibration_check",
                passed=conf_ok,
                severity="HIGH" if not conf_ok else "INFO",
                details=f"Confidence={c_val:.3f} ({confidence_estimate.confidence_band}), model={confidence_estimate.confidence_model_version}."
                if c_valid
                else "Corrupted confidence metadata.",
            )
        )

        # 8. Decision-rationale consistency check
        rat_text = " ".join(rationale).lower()
        rationale_consistent = len(rationale) > 0
        if provisional_decision == DecisionType.APPROVE and any(
            kw in rat_text
            for kw in (
                "policy violation",
                "policy failure",
                "detected contradiction",
                "unresolved contradiction(s):",
                "missing critical",
                "hard-blocking",
                "mandates reject",
                "fault_injected",
            )
        ):
            rationale_consistent = False
        elif provisional_decision == DecisionType.REJECT and "all applicable policies passed" in rat_text:
            rationale_consistent = False
        if not rationale_consistent:
            if audited_decision == DecisionType.APPROVE:
                audited_decision = DecisionType.MANUAL_REVIEW
            override_reasons.append("Decision rationale text contradicts provisional decision.")
        checks.append(
            AuditCheckItem(
                check_name="decision_rationale_alignment",
                passed=rationale_consistent,
                severity="HIGH" if not rationale_consistent else "INFO",
                details=f"{len(rationale)} grounded rationale statements aligned with provisional decision."
                if rationale_consistent
                else "Rationale text inconsistent with provisional decision.",
            )
        )

        # 9. Policy version consistency check
        versions_ok = all(bool(p.version) for p in policy_results)
        if expected_policy_versions is not None and policy_results:
            for p in policy_results:
                exp_v = expected_policy_versions.get(p.policy_id)
                if exp_v is not None and p.version != exp_v:
                    versions_ok = False
                    break
        if not versions_ok:
            if audited_decision == DecisionType.APPROVE:
                audited_decision = DecisionType.MANUAL_REVIEW
            override_reasons.append("Policy version mismatch or missing policy version metadata.")
        checks.append(
            AuditCheckItem(
                check_name="policy_version_consistency",
                passed=versions_ok,
                severity="HIGH" if not versions_ok else "INFO",
                details="Policy and model versions verified." if versions_ok else "Policy version mismatch detected.",
            )
        )

        # 10. Decision-time information boundary (anti-leakage check)
        temporal_ok = True
        for ev in evidence_objects:
            fn = ev.field_name.lower()
            if any(leak in fn for leak in ("actual_outcome", "ground_truth", "auditor_findings", "confirmed_error")):
                temporal_ok = False
                break
            if ev.source_timestamp:
                src_d = self._parse_date(ev.source_timestamp)
                if src_d and src_d > now_dt and (src_d - now_dt).days > 1:
                    temporal_ok = False
                    break
        if not temporal_ok:
            if audited_decision == DecisionType.APPROVE:
                audited_decision = DecisionType.MANUAL_REVIEW
            override_reasons.append("Decision-time boundary violation: future or post-decision outcome data in evidence.")
        checks.append(
            AuditCheckItem(
                check_name="decision_time_information_boundary",
                passed=temporal_ok,
                severity="CRITICAL" if not temporal_ok else "INFO",
                details="Confirmed zero post-decision outcome or future-timestamp leakage."
                if temporal_ok
                else "Post-decision or future-timestamp evidence detected.",
            )
        )

        # 11. Independent verification enforcement (no APPROVE on self-asserted PO/Vendor/GRN claims)
        indep_ok = True
        if audited_decision == DecisionType.APPROVE:
            if (
                case.purchase_order is None
                or not case.purchase_order.is_independently_verified
                or case.delivery_receipt is None
                or not case.delivery_receipt.is_independently_verified
                or case.vendor is None
                or not case.vendor.is_independently_verified
            ):
                indep_ok = False
                audited_decision = DecisionType.MANUAL_REVIEW
                override_reasons.append(
                    "Independent PO/Delivery/Vendor verification absent; self-asserted claims cannot authorize APPROVE."
                )
        checks.append(
            AuditCheckItem(
                check_name="independent_verification_enforcement",
                passed=indep_ok,
                severity="CRITICAL" if not indep_ok else "INFO",
                details="Independent PO, Delivery Receipt, and Vendor Master verification confirmed."
                if indep_ok
                else "Attempted APPROVE without independently verified supporting records.",
            )
        )

        # 12. Basic accounting & numeric sanity guard
        math_ok = (
            case.invoice.invoice_amount > 0
            and (case.invoice.tax_amount is None or case.invoice.tax_amount >= 0)
            and (case.invoice.item_count is None or case.invoice.item_count > 0)
        )
        if case.invoice.subtotal_amount is not None:
            exp_sum = float(case.invoice.subtotal_amount) + float(case.invoice.tax_amount or 0.0) + float(case.invoice.freight_amount or 0.0)
            if abs(exp_sum - case.invoice.invoice_amount) > max(0.05, 0.002 * max(case.invoice.invoice_amount, 1.0)):
                math_ok = False
        if not math_ok and audited_decision == DecisionType.APPROVE:
            audited_decision = DecisionType.MANUAL_REVIEW
            override_reasons.append("Procurement arithmetic sanity check failed; blocking automated APPROVE.")
        checks.append(
            AuditCheckItem(
                check_name="procurement_math_and_sanity",
                passed=math_ok,
                severity="HIGH" if not math_ok else "INFO",
                details="Invoice amounts and optional subtotal/tax/freight arithmetic verified."
                if math_ok
                else "Negative amounts or invoice header arithmetic mismatch detected.",
            )
        )

        if audited_decision == DecisionType.REJECT and not actions:
            actions.append("Block payment settlement and notify vendor compliance team with policy/conflict trace.")
        elif audited_decision == DecisionType.MANUAL_REVIEW and not actions:
            actions.append("Assign case to procurement auditor to verify flagged discrepancies.")

        override_applied = audited_decision != provisional_decision
        audit_passed = all(c.passed for c in checks) and not override_applied

        return AuditFinding(
            audit_passed=audit_passed,
            provisional_decision=provisional_decision,
            audited_decision=audited_decision,
            override_applied=override_applied,
            override_reason=" ".join(override_reasons) if override_reasons else None,
            checks=checks,
            required_human_actions=list(dict.fromkeys(actions)),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    @staticmethod
    def _parse_date(ts: Optional[str]):
        if not ts:
            return None
        try:
            return datetime.fromisoformat(str(ts)[:10]).date()
        except Exception:
            return None
