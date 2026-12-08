"""Closed-Loop Decision Orchestrator.

Coordinates the entire TrustChain AI decision lifecycle:
Observe -> Extract Evidence -> Detect Missing Info -> Detect Contradictions ->
Predict ML Risk -> Validate Policies -> Generate Provisional Decision ->
Estimate Calibrated Confidence -> (Optional Controlled Fault Injection) ->
Run Independent Self-Audit -> Emit Audit Record.
"""

from __future__ import annotations

import copy
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from backend.app.core.config import get_settings
from backend.app.core.security import chained_sha256
from backend.app.schemas import (
    AuditFinding,
    CaseBundle,
    ConflictSeverity,
    DecisionAuditRecord,
    DecisionType,
    PolicyStatus,
    ResolutionStatus,
    SensitivityOverride,
)
from backend.app.services.audit.self_auditor import IndependentSelfAuditor
from backend.app.services.confidence.engine import DecisionConfidenceEngine
from backend.app.services.contradiction.detector import ContradictionDetectionEngine
from backend.app.services.decision.risk_engine import MLRiskPredictionEngine
from backend.app.services.evidence.extractor import EvidenceExtractionEngine
from backend.app.services.evidence.missing_info import MissingInformationDetector
from backend.app.services.policies.engine import PolicyValidationEngine


FAULT_INJECTION_MODES = {
    "improper_provisional_approve": "Force provisional APPROVE despite policy/risk violations",
    "corrupted_provenance_hash": "Tamper SHA-256 provenance hash on primary evidence",
    "invalid_evidence_reference": "Inject dangling evidence_id into policy result",
    "contradictory_explanation": "Inject contradictory rationale text against provisional APPROVE",
    "policy_version_mismatch": "Mutate policy version tag away from active YAML registry",
    "corrupted_model_output": "Corrupt ML probability to NaN / mismatched risk band",
    "corrupted_confidence_metadata": "Corrupt confidence score and bypass abstention",
    "decision_time_leakage": "Inject post-decision ground_truth outcome field into evidence",
    "stale_document": "Backdate PO approval timestamp by 365 days",
    "missing_evidence_bypass": "Force APPROVE despite missing PO & low completeness",
    "unsupported_reject": "Force provisional REJECT with zero supporting policy/risk signals",
}


class DecisionOrchestrator:
    """Orchestrates hybrid symbolic + ML + NLI + self-auditing decision evaluation."""

    def __init__(self, policy_engine: PolicyValidationEngine | None = None) -> None:
        self.settings = get_settings()
        self.extractor = EvidenceExtractionEngine()
        self.missing_detector = MissingInformationDetector()
        self.contradiction_engine = ContradictionDetectionEngine()
        self.policy_engine = policy_engine or PolicyValidationEngine()
        self.risk_engine = MLRiskPredictionEngine()
        self.confidence_engine = DecisionConfidenceEngine()
        self.self_auditor = IndependentSelfAuditor()

    def _get_thresholds(self) -> tuple[float, float, float]:
        t_path = self.settings.MODELS_DIR / "operating_thresholds.json"
        if t_path.exists():
            try:
                data = json.loads(t_path.read_text(encoding="utf-8"))
                return (
                    float(data.get("tau_approve", self.settings.RISK_APPROVE_MAX_PROB)),
                    float(data.get("tau_reject", self.settings.RISK_REJECT_MIN_PROB)),
                    float(data.get("tau_conf", self.settings.HIGH_CONFIDENCE_THRESHOLD)),
                )
            except Exception:
                pass
        return (
            self.settings.RISK_APPROVE_MAX_PROB,
            self.settings.RISK_REJECT_MIN_PROB,
            self.settings.HIGH_CONFIDENCE_THRESHOLD,
        )

    @staticmethod
    def apply_overrides(case: CaseBundle, overrides: SensitivityOverride | None) -> CaseBundle:
        """Apply interactive what-if sensitivity parameter overrides to a deep copy of CaseBundle.

        Overridden sub-records are stripped of independent verification so hypothetical values
        can never impersonate verified ERP/registry records.
        """
        if overrides is None:
            return case
        cloned = copy.deepcopy(case)
        sim_fields: list[str] = list(cloned.simulated_override_fields or [])

        if overrides.invoice_amount is not None:
            cloned.invoice.invoice_amount = float(overrides.invoice_amount)
            sim_fields.append("invoice_amount")
        if overrides.is_duplicate_invoice is not None:
            cloned.invoice.is_duplicate_invoice = bool(overrides.is_duplicate_invoice)
            sim_fields.append("is_duplicate_invoice")
        if overrides.bank_account_changed is not None:
            cloned.invoice.bank_account_changed = bool(overrides.bank_account_changed)
            sim_fields.append("bank_account_changed")
        if overrides.bank_change_approved is not None:
            cloned.invoice.bank_change_approved = bool(overrides.bank_change_approved)
            sim_fields.append("bank_change_approved")

        if cloned.purchase_order is not None:
            po_modified = False
            if overrides.po_approved_amount is not None:
                cloned.purchase_order.approved_amount = float(overrides.po_approved_amount)
                sim_fields.append("po_approved_amount")
                po_modified = True
            if overrides.ordered_quantity is not None:
                cloned.purchase_order.ordered_quantity = int(overrides.ordered_quantity)
                sim_fields.append("ordered_quantity")
                po_modified = True
            if po_modified:
                cloned.purchase_order.is_independently_verified = False
                cloned.purchase_order.source_document_id = f"SIM-{cloned.purchase_order.purchase_order_id}"
                cloned.purchase_order.source_document_sha256 = None

        if cloned.delivery_receipt is not None:
            dlv_modified = False
            if overrides.delivered_quantity is not None:
                cloned.delivery_receipt.delivered_quantity = int(overrides.delivered_quantity)
                sim_fields.append("delivered_quantity")
                dlv_modified = True
            if overrides.delivery_notes is not None:
                cloned.delivery_receipt.delivery_notes = overrides.delivery_notes
                sim_fields.append("delivery_claim_text")
                dlv_modified = True
            if overrides.inspection_notes is not None:
                cloned.delivery_receipt.inspection_notes = overrides.inspection_notes
                sim_fields.append("inspection_claim_text")
                dlv_modified = True
            if dlv_modified:
                cloned.delivery_receipt.is_independently_verified = False
                cloned.delivery_receipt.source_document_id = f"SIM-{cloned.delivery_receipt.delivery_id}"
                cloned.delivery_receipt.source_document_sha256 = None

        if cloned.vendor is not None:
            v_modified = False
            if overrides.vendor_verified_bank_account is not None:
                cloned.vendor.verified_bank_account = bool(overrides.vendor_verified_bank_account)
                sim_fields.append("vendor_verified_bank_account")
                v_modified = True
            if overrides.vendor_registration_status is not None:
                cloned.vendor.registration_status = overrides.vendor_registration_status
                sim_fields.append("vendor_registration_status")
                v_modified = True
            if v_modified:
                cloned.vendor.is_independently_verified = False
                cloned.vendor.source_document_id = f"SIM-{cloned.vendor.vendor_id}"
                cloned.vendor.source_document_sha256 = None

        if cloned.manager_approval is not None:
            apr_modified = False
            if overrides.manager_approval_present is not None:
                cloned.manager_approval.manager_approval_present = bool(overrides.manager_approval_present)
                sim_fields.append("manager_approval_present")
                apr_modified = True
            if overrides.executive_approval_present is not None:
                cloned.manager_approval.executive_approval_present = bool(overrides.executive_approval_present)
                sim_fields.append("executive_approval_present")
                apr_modified = True
            if apr_modified:
                cloned.manager_approval.is_independently_verified = False
                base_apr_id = cloned.manager_approval.approval_id or cloned.invoice.invoice_id
                cloned.manager_approval.source_document_id = f"SIM-{base_apr_id}"
                cloned.manager_approval.source_document_sha256 = None

        cloned.simulated_override_fields = sorted(set(sim_fields))
        cloned.workspace_type = "simulation"
        return cloned

    @staticmethod
    def apply_post_provisional_fault(
        fault_mode: str,
        case: CaseBundle,
        evidence_objects: list[Any],
        policy_results: list[Any],
        risk_prediction: Any,
        confidence_est: Any,
        provisional: DecisionType,
        rationale: list[str],
    ) -> DecisionType:
        """Inject a controlled post-provisional fault strictly for auditor verification benchmarks/demos."""
        if fault_mode == "improper_provisional_approve":
            rationale.append("[FAULT_INJECTED] Upstream orchestrator forced provisional APPROVE ignoring risk/policy.")
            return DecisionType.APPROVE
        if fault_mode == "corrupted_provenance_hash" and evidence_objects:
            evidence_objects[0].provenance_hash = "0" * 64
            return provisional
        if fault_mode == "invalid_evidence_reference" and policy_results:
            policy_results[0].evidence_ids.append("EV-DANGLING-999")
            return provisional
        if fault_mode == "contradictory_explanation":
            rationale.append("Critical policy violation detected; mandates reject.")
            return DecisionType.APPROVE
        if fault_mode == "policy_version_mismatch" and policy_results:
            policy_results[0].version = "0.0-CORRUPT"
            return provisional
        if fault_mode == "corrupted_model_output":
            risk_prediction.invalid_invoice_probability = 1.42
            risk_prediction.predicted_risk_band = "LOW"
            return DecisionType.APPROVE
        if fault_mode == "corrupted_confidence_metadata":
            confidence_est.decision_confidence = 0.42
            confidence_est.confidence_band = "HIGH"
            confidence_est.abstention_recommended = True
            return DecisionType.APPROVE
        if fault_mode == "decision_time_leakage" and evidence_objects:
            ev_copy = copy.deepcopy(evidence_objects[0])
            ev_copy.evidence_id = "EV-LEAK-999"
            ev_copy.field_name = "actual_outcome_validity"
            evidence_objects.append(ev_copy)
            return provisional
        if fault_mode == "stale_document" and case.purchase_order is not None:
            case.purchase_order.approval_timestamp = "2023-01-01T00:00:00Z"
            return DecisionType.APPROVE
        if fault_mode == "missing_evidence_bypass":
            return DecisionType.APPROVE
        if fault_mode == "unsupported_reject":
            return DecisionType.REJECT
        return provisional

    def evaluate(
        self,
        case: CaseBundle,
        overrides: SensitivityOverride | None = None,
        use_llm_extraction: bool = False,
        use_nli: bool = True,
        previous_record_hash: str = "GENESIS",
        ablation_flags: dict[str, bool] | None = None,
        inject_fault_mode: Optional[str] = None,
    ) -> DecisionAuditRecord:
        t0 = time.perf_counter()
        flags = ablation_flags or {}
        enable_contradiction = flags.get("contradiction_detection", True)
        enable_policies = flags.get("policy_validation", True)
        enable_confidence_abstention = flags.get("confidence_abstention", True)
        enable_self_audit = flags.get("self_audit", True)

        tau_approve, tau_reject, tau_conf = self._get_thresholds()

        effective_case = self.apply_overrides(case, overrides)
        decision_id = f"DEC-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
        now_iso = datetime.now(timezone.utc).isoformat()

        # 1. Evidence Extraction & Provenance
        evidence_objects, ext_mode = self.extractor.extract_from_case(
            effective_case, use_llm_extraction=use_llm_extraction
        )

        # 2. Policy Evaluation
        active_policies = self.policy_engine.get_active_policies()
        policy_results = (
            self.policy_engine.evaluate(effective_case, evidence_objects)
            if enable_policies
            else []
        )
        expected_policy_versions = {p.policy_id: p.version for p in active_policies}

        # 3. Missing Information Detection
        missing_items, completeness = self.missing_detector.detect(
            effective_case, evidence_objects, active_policies
        )

        # 4. Contradiction Detection (Layer 1 + Layer 2 DeBERTa NLI)
        if enable_contradiction:
            contradictions, nli_mode = self.contradiction_engine.detect(
                effective_case, evidence_objects, use_nli=use_nli
            )
        else:
            contradictions, nli_mode = [], {"nli_mode": "ablated"}

        # 5. ML Risk Prediction + SHAP
        risk_prediction = self.risk_engine.predict(effective_case)

        # 6. Defensible Decision Hierarchy -> Provisional Decision
        rationale: list[str] = []
        hard_fails = [p for p in policy_results if p.status == PolicyStatus.FAIL and p.is_hard_block]
        soft_fails = [p for p in policy_results if p.status == PolicyStatus.FAIL and not p.is_hard_block]
        unknown_pols = [p for p in policy_results if p.status == PolicyStatus.UNKNOWN]
        unresolved_sig = [
            c
            for c in contradictions
            if c.resolution_status in {ResolutionStatus.UNRESOLVED, ResolutionStatus.UNCERTAIN}
            and c.severity in {ConflictSeverity.MEDIUM, ConflictSeverity.HIGH, ConflictSeverity.CRITICAL}
        ]
        high_missing = [m for m in missing_items if m.severity == "HIGH"]

        if hard_fails:
            provisional = DecisionType.REJECT
            rationale.append(
                f"Mandatory hard-blocking policy failure ({', '.join(p.policy_id for p in hard_fails)}): {hard_fails[0].explanation}"
            )
        elif high_missing:
            provisional = DecisionType.MANUAL_REVIEW
            rationale.append(
                f"Missing critical evidence ({', '.join(m.field_name for m in high_missing)}); escalating rather than assuming fraud."
            )
        elif soft_fails:
            provisional = DecisionType.MANUAL_REVIEW
            rationale.append(
                f"Policy verification failure ({', '.join(p.policy_id for p in soft_fails)}): {soft_fails[0].explanation}"
            )
        elif unresolved_sig:
            provisional = DecisionType.MANUAL_REVIEW
            rationale.append(
                f"Detected {len(unresolved_sig)} unresolved contradiction(s): {unresolved_sig[0].explanation}"
            )
        elif risk_prediction.invalid_invoice_probability >= tau_reject:
            provisional = DecisionType.REJECT
            rationale.append(
                f"Calibrated ML risk probability ({risk_prediction.invalid_invoice_probability:.3f}) exceeds rejection threshold ({tau_reject:.2f})."
            )
        elif risk_prediction.invalid_invoice_probability > tau_approve:
            provisional = DecisionType.MANUAL_REVIEW
            rationale.append(
                f"Elevated ML risk probability ({risk_prediction.invalid_invoice_probability:.3f}) exceeds approval ceiling ({tau_approve:.2f})."
            )
        elif unknown_pols:
            provisional = DecisionType.MANUAL_REVIEW
            rationale.append(
                f"Policy evaluation incomplete ({', '.join(p.policy_id for p in unknown_pols)} returned UNKNOWN)."
            )
        else:
            provisional = DecisionType.APPROVE
            rationale.append(
                f"All applicable policies passed, zero unresolved contradictions, and low ML risk ({risk_prediction.invalid_invoice_probability:.3f})."
            )

        # 7. Calibrated Decision Confidence Estimation
        confidence_est = self.confidence_engine.estimate(
            case=effective_case,
            evidence_objects=evidence_objects,
            contradictions=contradictions,
            policy_results=policy_results,
            risk_prediction=risk_prediction,
            evidence_completeness=completeness,
            provisional_decision=provisional,
            high_conf_threshold=tau_conf,
        )

        # Confidence-based abstention check
        if (
            enable_confidence_abstention
            and provisional == DecisionType.APPROVE
            and confidence_est.abstention_recommended
        ):
            provisional = DecisionType.MANUAL_REVIEW
            rationale.append(
                f"Confidence-based abstention triggered: calibrated confidence {confidence_est.decision_confidence:.3f} < {tau_conf:.2f} or incomplete evidence."
            )

        # Optional Controlled Post-Provisional Fault Injection (for benchmark & live demo)
        if inject_fault_mode:
            provisional = self.apply_post_provisional_fault(
                inject_fault_mode,
                effective_case,
                evidence_objects,
                policy_results,
                risk_prediction,
                confidence_est,
                provisional,
                rationale,
            )

        # 8. Independent Self-Auditing Engine
        if enable_self_audit:
            t_aud0 = time.perf_counter()
            audit_findings = self.self_auditor.audit(
                case=effective_case,
                evidence_objects=evidence_objects,
                contradictions=contradictions,
                missing_info=missing_items,
                policy_results=policy_results,
                risk_prediction=risk_prediction,
                confidence_estimate=confidence_est,
                provisional_decision=provisional,
                rationale=rationale,
                expected_policy_versions=expected_policy_versions,
                decision_timestamp=now_iso,
            )
            audit_findings.audit_latency_ms = round((time.perf_counter() - t_aud0) * 1000.0, 3)
            audit_findings.fault_injected = inject_fault_mode
            final_decision = audit_findings.audited_decision
            if audit_findings.override_applied and audit_findings.override_reason:
                rationale.append(f"Self-Audit Override: {audit_findings.override_reason}")
        else:
            final_decision = provisional
            audit_findings = AuditFinding(
                audit_passed=True,
                provisional_decision=provisional,
                audited_decision=final_decision,
                override_applied=False,
                override_reason=None,
                checks=[],
                required_human_actions=[],
                audit_latency_ms=0.0,
                fault_injected=inject_fault_mode,
                timestamp=now_iso,
            )

        doc_refs: list[dict[str, Any]] = [
            {
                "doc_type": "INVOICE",
                "id": effective_case.invoice.invoice_id,
                "label": f"Invoice {effective_case.invoice.invoice_id}",
                "source_document_id": effective_case.invoice.source_document_id,
                "source_document_sha256": effective_case.invoice.source_document_sha256,
            }
        ]
        if effective_case.vendor:
            doc_refs.append({
                "doc_type": "VENDOR",
                "id": effective_case.vendor.vendor_id,
                "label": effective_case.vendor.vendor_name or effective_case.vendor.vendor_id,
                "is_independently_verified": effective_case.vendor.is_independently_verified,
                "source_document_id": effective_case.vendor.source_document_id,
                "source_document_sha256": effective_case.vendor.source_document_sha256,
            })
        if effective_case.purchase_order:
            doc_refs.append({
                "doc_type": "PURCHASE_ORDER",
                "id": effective_case.purchase_order.purchase_order_id,
                "label": f"PO {effective_case.purchase_order.purchase_order_id}",
                "is_independently_verified": effective_case.purchase_order.is_independently_verified,
                "source_document_id": effective_case.purchase_order.source_document_id,
                "source_document_sha256": effective_case.purchase_order.source_document_sha256,
            })
        if effective_case.delivery_receipt:
            doc_refs.append({
                "doc_type": "DELIVERY_RECEIPT",
                "id": effective_case.delivery_receipt.delivery_id,
                "label": f"Delivery {effective_case.delivery_receipt.delivery_id}",
                "is_independently_verified": effective_case.delivery_receipt.is_independently_verified,
                "source_document_id": effective_case.delivery_receipt.source_document_id,
                "source_document_sha256": effective_case.delivery_receipt.source_document_sha256,
            })
        if effective_case.manager_approval:
            doc_refs.append({
                "doc_type": "APPROVAL",
                "id": effective_case.manager_approval.approval_id or f"APR-{effective_case.invoice.invoice_id}",
                "label": "Manager/Executive Approval",
                "is_independently_verified": effective_case.manager_approval.is_independently_verified,
                "source_document_id": effective_case.manager_approval.source_document_id,
                "source_document_sha256": effective_case.manager_approval.source_document_sha256,
            })

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        record = DecisionAuditRecord(
            decision_id=decision_id,
            case_id=effective_case.case_id,
            timestamp=now_iso,
            input_document_references=doc_refs,
            evidence_objects=evidence_objects,
            contradictions=contradictions,
            missing_information=missing_items,
            applicable_policies=[p.policy_id for p in active_policies],
            policy_evaluations=policy_results,
            policy_config_version=self.policy_engine.config_version,
            risk_prediction=risk_prediction,
            confidence_estimate=confidence_est,
            provisional_decision=provisional,
            audit_findings=audit_findings,
            final_decision=final_decision,
            decision_rationale=rationale,
            required_human_actions=audit_findings.required_human_actions,
            inference_latency_ms=latency_ms,
            outcome_status="PENDING_VERIFICATION",
            feedback_history=[],
            hash_schema_version="2.0",
            previous_record_hash=previous_record_hash,
            is_sensitivity_run=overrides is not None,
            workspace_type=(
                "fault_injection"
                if inject_fault_mode
                else ("simulation" if overrides is not None else effective_case.workspace_type)
            ),
            operating_mode={
                **ext_mode,
                **nli_mode,
                "nli_fallback_active": (nli_mode.get("nli_mode") not in {"deberta_nli", "disabled", None}),
                "thresholds": {"tau_approve": tau_approve, "tau_reject": tau_reject, "tau_conf": tau_conf},
                "fault_injected": inject_fault_mode,
                "is_fault_injection": bool(inject_fault_mode),
                "simulated_override_fields": list(effective_case.simulated_override_fields),
            },
        )
        record.record_hash = self.compute_record_hash(record)
        return record

    # Explicitly documented mutable post-decision fields excluded from immutable record_hash
    MUTABLE_AUDIT_FIELDS = ("outcome_status", "feedback_history", "record_hash")

    @staticmethod
    def compute_record_hash(record: DecisionAuditRecord, schema_version: str | None = None) -> str:
        """Compute deterministic SHA-256 hash over immutable decision payload.

        Schema 2.0 hashes every immutable field of the decision trace (all evidence values &
        provenance, input document references, policy evaluations, contradictions, missing info,
        risk & confidence estimates + model versions, audit findings, provisional & final decision,
        rationale, required actions, timestamps, operating mode), while leaving outcome_status,
        feedback_history, and record_hash mutable for post-decision verification.
        """
        version = schema_version or getattr(record, "hash_schema_version", "2.0") or "2.0"
        if version == "1.0":
            legacy_payload = {
                "decision_id": record.decision_id,
                "case_id": record.case_id,
                "timestamp": record.timestamp,
                "provisional_decision": record.provisional_decision.value,
                "final_decision": record.final_decision.value,
                "policy_config_version": record.policy_config_version,
                "risk_probability": record.risk_prediction.invalid_invoice_probability,
                "decision_confidence": record.confidence_estimate.decision_confidence,
                "evidence_hashes": [e.provenance_hash for e in record.evidence_objects],
                "decision_rationale": record.decision_rationale,
            }
            return chained_sha256(legacy_payload, record.previous_record_hash)

        full_payload = {
            "hash_schema_version": "2.0",
            "decision_id": record.decision_id,
            "case_id": record.case_id,
            "timestamp": record.timestamp,
            "input_document_references": record.input_document_references,
            "evidence_objects": [e.model_dump(mode="json") for e in record.evidence_objects],
            "contradictions": [c.model_dump(mode="json") for c in record.contradictions],
            "missing_information": [m.model_dump(mode="json") for m in record.missing_information],
            "applicable_policies": record.applicable_policies,
            "policy_evaluations": [p.model_dump(mode="json") for p in record.policy_evaluations],
            "policy_config_version": record.policy_config_version,
            "risk_prediction": record.risk_prediction.model_dump(mode="json"),
            "confidence_estimate": record.confidence_estimate.model_dump(mode="json"),
            "provisional_decision": record.provisional_decision.value,
            "audit_findings": record.audit_findings.model_dump(mode="json"),
            "final_decision": record.final_decision.value,
            "decision_rationale": record.decision_rationale,
            "required_human_actions": record.required_human_actions,
            "inference_latency_ms": record.inference_latency_ms,
            "is_sensitivity_run": record.is_sensitivity_run,
            "workspace_type": record.workspace_type,
            "operating_mode": record.operating_mode,
        }
        return chained_sha256(full_payload, record.previous_record_hash)
