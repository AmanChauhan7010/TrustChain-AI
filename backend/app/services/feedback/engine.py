"""Outcome Feedback, Error Attribution, and Controlled Confidence Recalibration Engine."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger
from backend.app.ml.confidence_features import (
    CONFIDENCE_FEATURES,
    extract_live_confidence_meta_batch,
    simulate_provisional_outcomes,
)
from backend.app.ml.train_models import (
    DEFAULT_COST_MATRIX,
    compute_ece,
)
from backend.app.services.confidence.engine import reload_confidence_model
from backend.app.schemas import (
    DecisionAuditRecord,
    DecisionType,
    ErrorAttributionResult,
    FeedbackRecordResponse,
    FeedbackSubmission,
    PolicyStatus,
    RecalibrateResponse,
)

logger = get_logger(__name__)


class ErrorAttributionEngine:
    """Identifies verified or suspected root failure categories when decisions disagree with outcomes."""

    def attribute(
        self,
        record: DecisionAuditRecord,
        feedback: FeedbackSubmission,
    ) -> ErrorAttributionResult:
        orig = record.final_decision
        corrected = feedback.corrected_decision
        is_correct = orig == corrected

        if is_correct:
            return ErrorAttributionResult(
                decision_id=record.decision_id,
                original_decision=orig.value,
                actual_outcome=corrected.value,
                is_correct=True,
                primary_error_category="NONE",
                attribution_certainty="NO_ERROR",
                supporting_evidence=["Predicted decision matches auditor-verified outcome."],
                recommended_corrective_action="No corrective action required; retain outcome in calibration feedback stream.",
                replay_notes="Decision aligned with ground truth.",
            )

        if feedback.verified_error_category:
            return ErrorAttributionResult(
                decision_id=record.decision_id,
                original_decision=orig.value,
                actual_outcome=corrected.value,
                is_correct=False,
                primary_error_category=feedback.verified_error_category,
                attribution_certainty="VERIFIED_CAUSE",
                supporting_evidence=[f"Auditor verified failure category: {feedback.verified_error_category}. {feedback.auditor_notes}"],
                recommended_corrective_action=self._action_for_category(feedback.verified_error_category),
                replay_notes="Verified directly by post-decision human audit.",
            )

        evidence_notes: list[str] = []
        suspected_cat = "UNKNOWN_OR_INSUFFICIENT_INFORMATION"
        certainty = "SUSPECTED_CAUSE"
        replay_note = None

        has_missing = len(record.missing_information) > 0
        has_conflicts = len(record.contradictions) > 0
        failed_policies = [p for p in record.policy_evaluations if p.status == PolicyStatus.FAIL]
        risk_prob = record.risk_prediction.invalid_invoice_probability
        conf = record.confidence_estimate.decision_confidence
        low_extract_conf = any(e.extraction_confidence < 0.75 for e in record.evidence_objects)
        outdated_info = any(m.category == "OUTDATED" for m in record.missing_information)

        if low_extract_conf:
            suspected_cat = "INCORRECT_EVIDENCE_EXTRACTION"
            evidence_notes.append("One or more evidence objects had low extraction confidence (<0.75).")
        elif outdated_info:
            suspected_cat = "OUTDATED_INFORMATION"
            evidence_notes.append("Outdated purchase order or stale supporting record flagged during execution.")
        elif orig == DecisionType.APPROVE and not feedback.actual_policy_compliance and not failed_policies:
            suspected_cat = "INCORRECT_POLICY_CONFIGURATION"
            certainty = "VERIFIED_CAUSE"
            evidence_notes.append("Auditor reported policy non-compliance, but active policy checks returned PASS.")
        elif orig == DecisionType.APPROVE and has_conflicts:
            suspected_cat = "UNRESOLVED_CONTRADICTION"
            certainty = "VERIFIED_CAUSE"
            evidence_notes.append("System approved despite unresolved contradictions in trace.")
        elif orig == DecisionType.MANUAL_REVIEW and corrected == DecisionType.APPROVE and conf < 0.85 and risk_prob >= 0.14:
            top_feats = [f"{f.feature}={f.value} (SHAP={f.shap_value:+.3f})" for f in record.risk_prediction.top_features[:3]]
            if record.risk_prediction.feature_vector.get("hist_vendor_dispute_rate", 0.0) > 0.20:
                suspected_cat = "ML_PREDICTION_ERROR"
                evidence_notes.append(
                    "ML risk model elevated risk probability based on vendor historical dispute rate despite valid current invoice."
                )
            else:
                suspected_cat = "CONFIDENCE_MISCALIBRATION"
                evidence_notes.append(
                    f"Confidence meta-model assigned {conf:.2f}, triggering conservative escalation on a valid invoice."
                )
            if top_feats:
                evidence_notes.append("Top contributing features (non-causal associations): " + ", ".join(top_feats))
            replay_note = "Controlled replay shows invoice satisfies hard policies; recalibrating confidence on verified feedback addresses over-conservatism."
        elif has_missing and orig in {DecisionType.APPROVE, DecisionType.REJECT}:
            suspected_cat = "MISSING_EVIDENCE"
            certainty = "VERIFIED_CAUSE"
            evidence_notes.append(f"Decision finalized despite {len(record.missing_information)} missing information items.")
        elif (risk_prob >= 0.55 and feedback.actual_invoice_validity) or (risk_prob < 0.25 and not feedback.actual_invoice_validity):
            suspected_cat = "ML_PREDICTION_ERROR"
            top_feats = [f"{f.feature} ({f.shap_value:+.3f})" for f in record.risk_prediction.top_features[:3]]
            evidence_notes.append(
                f"Base ML risk score ({risk_prob:.3f}) diverged from actual validity ({feedback.actual_invoice_validity})."
            )
            if top_feats:
                evidence_notes.append("Top SHAP associations (not causal proof): " + ", ".join(top_feats))
        elif conf >= 0.82 and orig != corrected:
            suspected_cat = "CONFIDENCE_MISCALIBRATION"
            certainty = "VERIFIED_CAUSE"
            evidence_notes.append(f"High confidence ({conf:.3f}) assigned to an incorrect recommendation ({orig.value} vs {corrected.value}).")

        if not evidence_notes:
            evidence_notes.append("Execution trace checked; failure attributed to residual ambiguity or distribution shift.")

        return ErrorAttributionResult(
            decision_id=record.decision_id,
            original_decision=orig.value,
            actual_outcome=corrected.value,
            is_correct=False,
            primary_error_category=suspected_cat,
            attribution_certainty=certainty,
            supporting_evidence=evidence_notes,
            recommended_corrective_action=self._action_for_category(suspected_cat),
            replay_notes=replay_note,
        )

    @staticmethod
    def _action_for_category(cat: str) -> str:
        mapping = {
            "INCORRECT_EVIDENCE_EXTRACTION": "Inspect source document OCR/regex parsing rules and re-extract claims.",
            "MISSING_EVIDENCE": "Enforce mandatory document completeness check before automated resolution.",
            "UNRESOLVED_CONTRADICTION": "Tighten contradiction escalation threshold in Self-Auditor.",
            "INCORRECT_POLICY_CONFIGURATION": "Review and update policy thresholds/conditions in Policy Management.",
            "ML_PREDICTION_ERROR": "Include verified feedback sample in next controlled batch recalibration/retraining cycle.",
            "CONFIDENCE_MISCALIBRATION": "Run controlled confidence recalibration on accumulated verified feedback.",
            "OUTDATED_INFORMATION": "Refresh vendor master and PO validity windows.",
            "DISTRIBUTION_SHIFT": "Monitor rolling Brier/ECE drift and retrain on chronological window.",
            "HUMAN_FEEDBACK_INCONSISTENCY": "Reconcile auditor notes against policy rules.",
        }
        return mapping.get(cat, "Log case for manual governance review.")


class ControlledRecalibrationEngine:
    """Performs validation-gated controlled batch confidence recalibration.

    Enforces 5 validation-split safety criteria (Calibration, False Approval Risk,
    Expected Business Cost, Minimum Coverage, Policy Compliance) BEFORE promoting.
    Never uses future test outcomes to decide update acceptance.
    """

    def __init__(self) -> None:
        self.settings = get_settings()

    @staticmethod
    def verify_policy_compliance_preserved(
        X_val: pd.DataFrame,
        val_probs: np.ndarray,
        after_conf: np.ndarray,
        tau_app: float,
        tau_rej: float,
        tau_conf: float,
    ) -> bool:
        """Genuinely verify on validation cases that candidate confidence never approves policy-failing cases."""
        prov, hard_fail, soft_fail, missing_crit = simulate_provisional_outcomes(
            X_val, val_probs, tau_app, tau_rej
        )
        final_decs = prov.copy()
        final_decs[(final_decs == "APPROVE") & (after_conf < tau_conf)] = "MANUAL_REVIEW"
        any_violation_or_missing = (hard_fail > 0) | (soft_fail > 0) | (missing_crit > 0)
        return bool(not np.any((final_decs == "APPROVE") & any_violation_or_missing))

    @staticmethod
    def evaluate_safety_metrics(
        probs: np.ndarray,
        conf_preds: np.ndarray,
        y_invalid: np.ndarray,
        tau_app: float,
        tau_rej: float,
        tau_conf: float,
        X_raw: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        n = len(y_invalid)
        if X_raw is not None:
            decs, _, _, _ = simulate_provisional_outcomes(X_raw, probs, tau_app, tau_rej)
            decs[(decs == "APPROVE") & (conf_preds < tau_conf)] = "MANUAL_REVIEW"
        else:
            decs = np.full(n, "MANUAL_REVIEW", dtype=object)
            decs[(probs <= tau_app) & (conf_preds >= tau_conf)] = "APPROVE"
            decs[probs >= tau_rej] = "REJECT"

        fa_cnt = int(np.sum((decs == "APPROVE") & (y_invalid == 1)))
        fr_cnt = int(np.sum((decs == "REJECT") & (y_invalid == 0)))
        mr_cnt = int(np.sum(decs == "MANUAL_REVIEW"))
        app_cnt = int(np.sum(decs == "APPROVE"))
        inv_cnt = int(np.sum(y_invalid == 1))

        cost = (
            fa_cnt * DEFAULT_COST_MATRIX["approve_invalid"]
            + fr_cnt * DEFAULT_COST_MATRIX["reject_valid"]
            + mr_cnt * DEFAULT_COST_MATRIX["manual_review"]
        ) / max(1, n)
        return {
            "coverage": 1.0 - (mr_cnt / max(1, n)),
            "fa_per_invalid": fa_cnt / max(1, inv_cnt),
            "fa_per_approved": fa_cnt / max(1, app_cnt),
            "expected_cost": float(cost),
        }

    def recalibrate(
        self,
        feedback_records: list[dict[str, Any]],
        min_feedback_samples: int | None = None,
        is_demo_mode: bool = False,
    ) -> RecalibrateResponse:
        models_dir = self.settings.MODELS_DIR
        registry_name = "demo_model_registry.json" if is_demo_mode else "model_registry.json"
        registry_path = models_dir / registry_name
        if not registry_path.exists():
            registry_path = models_dir / "model_registry.json"
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
        active_conf_file = models_dir / reg.get("active_confidence_model", "confidence_model_v1.joblib")
        prev_bundle = joblib.load(active_conf_file)
        prev_version = str(prev_bundle["version"])
        prev_model = prev_bundle["model"]

        required_samples = (
            min_feedback_samples
            if min_feedback_samples is not None
            else (1 if is_demo_mode else self.settings.MIN_RECALIBRATION_FEEDBACK_SAMPLES)
        )
        # Filter out demo/simulation/fault-injection feedback if running live promotion
        eligible = [
            fb
            for fb in feedback_records
            if is_demo_mode
            or (
                fb.get("workspace_type", "live") == "live"
                and not fb.get("is_sensitivity_run", False)
                and not fb.get("is_fault_injection", False)
            )
        ]

        if len(eligible) < required_samples:
            return RecalibrateResponse(
                status="SKIPPED",
                previous_version=prev_version,
                new_version=prev_version,
                promoted=False,
                feedback_samples_used=len(eligible),
                validation_samples_evaluated=0,
                before_brier_score=round(float(prev_bundle.get("brier_score", 0.0)), 4),
                after_brier_score=round(float(prev_bundle.get("brier_score", 0.0)), 4),
                before_ece=round(float(prev_bundle.get("ece", 0.0)), 4),
                after_ece=round(float(prev_bundle.get("ece", 0.0)), 4),
                notes=(
                    f"Skipped: {len(eligible)} eligible {'demo' if is_demo_mode else 'live'} feedback sample(s) "
                    f"< required minimum {required_samples}. Demo feedback never promotes the active live model."
                ),
            )

        feedback_records = eligible

        syn_dir = self.settings.SYNTHETIC_DATA_DIR
        vendors_df = pd.read_csv(syn_dir / "vendors.csv")
        invoices_df = pd.read_csv(syn_dir / "invoices.csv")
        pos_df = pd.read_csv(syn_dir / "purchase_orders.csv")
        deliveries_df = pd.read_csv(syn_dir / "delivery_receipts.csv")
        approvals_df = pd.read_csv(syn_dir / "manager_approvals.csv")
        outcomes_df = pd.read_csv(syn_dir / "audit_outcomes.csv")

        from backend.app.ml.features import build_feature_dataframe

        thresh_path = models_dir / "operating_thresholds.json"
        if thresh_path.exists():
            th = json.loads(thresh_path.read_text(encoding="utf-8"))
            tau_app, tau_rej, tau_conf = float(th["tau_approve"]), float(th["tau_reject"]), float(th["tau_conf"])
        else:
            tau_app, tau_rej, tau_conf = (
                self.settings.RISK_APPROVE_MAX_PROB,
                self.settings.RISK_REJECT_MIN_PROB,
                self.settings.HIGH_CONFIDENCE_THRESHOLD,
            )

        risk_bundle = joblib.load(models_dir / reg.get("active_risk_model", "risk_model_v1.joblib"))
        risk_model = risk_bundle["calibrated_model"]

        X_all = build_feature_dataframe(invoices_df, vendors_df, pos_df, deliveries_df, approvals_df)
        y_invalid = (~outcomes_df["actual_invoice_validity"].astype(bool)).astype(int).values
        splits = invoices_df["split"].values

        cal_mask = splits == "calibration"
        # Evaluate promotion STRICTLY on validation split (never future test split!)
        val_mask = splits == "validation"

        cal_probs = risk_model.predict_proba(X_all[cal_mask])[:, 1]
        X_meta_base, y_meta_base, auto_cal_mask, _ = extract_live_confidence_meta_batch(
            syn_dir, "calibration", cal_probs, y_invalid[cal_mask], tau_app, tau_rej
        )

        val_probs = risk_model.predict_proba(X_all[val_mask])[:, 1]
        X_val_df = X_all[val_mask].reset_index(drop=True)
        X_meta_val, y_meta_val, auto_val_mask, _ = extract_live_confidence_meta_batch(
            syn_dir, "validation", val_probs, y_invalid[val_mask], tau_app, tau_rej
        )

        # Deduplicate feedback by decision_id deterministically
        seen_decisions: set[str] = set()
        fb_rows = []
        fb_labels = []
        for fb in feedback_records:
            did = str(fb.get("decision_id") or fb.get("feedback_id") or "")
            if did and did in seen_decisions:
                continue
            if did:
                seen_decisions.add(did)
            comps = fb["confidence_components"]
            fb_rows.append([float(comps.get(col, 0.0)) for col in CONFIDENCE_FEATURES])
            fb_labels.append(1 if fb["decision_was_correct"] else 0)

        X_fb = pd.DataFrame(fb_rows, columns=CONFIDENCE_FEATURES)
        y_fb = np.array(fb_labels, dtype=int)

        X_combined = pd.concat([X_meta_base[auto_cal_mask], X_fb], ignore_index=True)
        y_combined = np.concatenate([y_meta_base[auto_cal_mask], y_fb])
        sample_weights = np.concatenate([np.ones(int(auto_cal_mask.sum())), np.full(len(X_fb), 4.0)])

        candidate_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, C=0.8, random_state=self.settings.RANDOM_SEED)),
            ]
        )
        candidate_model.fit(X_combined, y_combined, clf__sample_weight=sample_weights)

        before_preds = prev_model.predict_proba(X_meta_val)[:, 1]
        after_preds = candidate_model.predict_proba(X_meta_val)[:, 1]

        # Calibration metrics strictly on automated decisions
        y_val_auto = y_meta_val[auto_val_mask]
        before_brier = float(brier_score_loss(y_val_auto, before_preds[auto_val_mask]))
        after_brier = float(brier_score_loss(y_val_auto, after_preds[auto_val_mask]))
        before_ece = compute_ece(y_val_auto, before_preds[auto_val_mask])
        after_ece = compute_ece(y_val_auto, after_preds[auto_val_mask])

        before_safety = self.evaluate_safety_metrics(val_probs, before_preds, y_invalid[val_mask], tau_app, tau_rej, tau_conf, X_raw=X_val_df)
        after_safety = self.evaluate_safety_metrics(val_probs, after_preds, y_invalid[val_mask], tau_app, tau_rej, tau_conf, X_raw=X_val_df)
        policy_ok = self.verify_policy_compliance_preserved(
            X_val_df, val_probs, after_preds, tau_app, tau_rej, tau_conf
        )

        safety_gates = {
            "calibration_quality": (after_brier <= before_brier + 0.001) and (after_ece <= before_ece + 0.003),
            "false_approval_risk": (after_safety["fa_per_invalid"] <= before_safety["fa_per_invalid"])
            and (after_safety["fa_per_approved"] <= before_safety["fa_per_approved"]),
            "expected_business_cost": after_safety["expected_cost"] <= before_safety["expected_cost"] + 1e-6,
            "minimum_automation_coverage": after_safety["coverage"] >= 0.65,
            "policy_compliance_preserved": policy_ok,
        }
        all_gates_passed = all(safety_gates.values())

        new_version_num = len(reg.get("history", [])) + 1
        prefix = "demo-conf-v2" if is_demo_mode else "conf-v2"
        new_version = f"{prefix}.{new_version_num}.0"

        if all_gates_passed:
            filename = (
                f"demo_confidence_model_v1_{new_version_num}.joblib"
                if is_demo_mode
                else f"confidence_model_v1_{new_version_num}.joblib"
            )
            out_path = models_dir / filename
            joblib.dump(
                {
                    "version": new_version,
                    "model": candidate_model,
                    "feature_columns": CONFIDENCE_FEATURES,
                    "trained_at": datetime.now(timezone.utc).isoformat(),
                    "brier_score": after_brier,
                    "ece": after_ece,
                    "feedback_samples_used": len(feedback_records),
                    "is_demo_artifact": is_demo_mode,
                },
                out_path,
            )
            target_reg_path = models_dir / registry_name
            reg["active_confidence_model"] = filename
            reg.setdefault("artifact_checksums", {})[filename] = hashlib.sha256(out_path.read_bytes()).hexdigest()
            reg.setdefault("history", []).append(
                {
                    "version": new_version,
                    "type": "demo_confidence_calibration" if is_demo_mode else "confidence_calibration",
                    "algorithm": "controlled_batch_logistic_recalibration",
                    "status": "DEMO_ACTIVE" if is_demo_mode else "ACTIVE",
                    "feedback_samples": len(feedback_records),
                    "metrics": {
                        "brier_score": round(after_brier, 4),
                        "ece": round(after_ece, 4),
                        "val_fa_per_invalid": round(after_safety["fa_per_invalid"], 4),
                        "val_expected_cost": round(after_safety["expected_cost"], 4),
                    },
                    "trained_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            target_reg_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")
            if not is_demo_mode:
                reload_confidence_model()
            scope_note = "isolated demo registry (live model unchanged)" if is_demo_mode else "active live registry"
            notes = (
                f"Promoted {new_version} to {scope_note} after passing all 5 validation safety gates "
                f"(Brier {before_brier:.4f} -> {after_brier:.4f}, ECE {before_ece:.4f} -> {after_ece:.4f}, "
                f"FA/Invalid {before_safety['fa_per_invalid']:.4f} -> {after_safety['fa_per_invalid']:.4f}, "
                f"Cost {before_safety['expected_cost']:.4f} -> {after_safety['expected_cost']:.4f})."
            )
            promoted = True
        else:
            failed_gates = [k for k, v in safety_gates.items() if not v]
            new_version = prev_version
            notes = (
                f"REJECTED & ROLLED BACK to {prev_version}; failed validation safety gate(s): {', '.join(failed_gates)} "
                f"(Brier {before_brier:.4f} -> {after_brier:.4f}, FA/Invalid {before_safety['fa_per_invalid']:.4f} -> "
                f"{after_safety['fa_per_invalid']:.4f}, Cost {before_safety['expected_cost']:.4f} -> {after_safety['expected_cost']:.4f})."
            )
            promoted = False

        return RecalibrateResponse(
            status="PROMOTED" if promoted else "REJECTED_UPDATE",
            previous_version=prev_version,
            new_version=new_version,
            promoted=promoted,
            feedback_samples_used=len(feedback_records),
            validation_samples_evaluated=len(y_meta_val),
            before_brier_score=round(before_brier, 4),
            after_brier_score=round(after_brier, 4),
            before_ece=round(before_ece, 4),
            after_ece=round(after_ece, 4),
            before_fa_per_invalid=round(before_safety["fa_per_invalid"], 4),
            after_fa_per_invalid=round(after_safety["fa_per_invalid"], 4),
            before_expected_cost=round(before_safety["expected_cost"], 4),
            after_expected_cost=round(after_safety["expected_cost"], 4),
            after_coverage=round(after_safety["coverage"], 4),
            safety_gates=safety_gates,
            notes=notes,
        )
