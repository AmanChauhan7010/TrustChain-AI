"""Decision Confidence Estimation Engine.

Separates invoice risk probability from decision correctness confidence, evidence
completeness, evidence reliability, and contradiction uncertainty. Uses a calibrated
Logistic Regression meta-model trained on independent out-of-fold / calibration data.
"""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

import joblib
import pandas as pd

from backend.app.core.config import get_settings
from backend.app.core.exceptions import ModelArtifactIntegrityError
from backend.app.ml.confidence_features import CONFIDENCE_FEATURES, build_confidence_meta_features_live
from backend.app.schemas import (
    CaseBundle,
    ConfidenceEstimate,
    ContradictionFinding,
    DecisionType,
    EvidenceObject,
    PolicyEvaluationResult,
    PolicyStatus,
    RiskPrediction,
)

_CONF_LOCK = threading.Lock()
_CONF_CACHE: dict[str, Any] = {"loaded": False, "bundle": None}


def reload_confidence_model() -> None:
    with _CONF_LOCK:
        _CONF_CACHE["loaded"] = False
        _CONF_CACHE["bundle"] = None


def _verify_and_load_confidence_bundle() -> dict[str, Any]:
    settings = get_settings()
    registry_path = settings.MODELS_DIR / "model_registry.json"
    if not registry_path.exists():
        raise ModelArtifactIntegrityError("Model registry missing: cannot verify active confidence model.")
    try:
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelArtifactIntegrityError(f"Model registry corrupted: {exc}") from exc

    active_name = str(reg.get("active_confidence_model") or "confidence_model_v1.joblib")
    model_file = settings.MODELS_DIR / active_name
    if not model_file.exists():
        raise ModelArtifactIntegrityError(f"Registered confidence model artifact '{active_name}' not found on disk.")

    checksums = reg.get("artifact_checksums") or {}
    expected_sha = checksums.get(active_name)
    if expected_sha:
        actual_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ModelArtifactIntegrityError(
                f"Confidence model '{active_name}' SHA-256 verification failed."
            )

    try:
        bundle = joblib.load(model_file)
    except Exception as exc:
        raise ModelArtifactIntegrityError(f"Failed loading confidence model '{active_name}': {exc}") from exc

    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ModelArtifactIntegrityError(f"Confidence model '{active_name}' has invalid bundle structure.")
    if bundle.get("feature_columns") != CONFIDENCE_FEATURES:
        raise ModelArtifactIntegrityError(
            f"Confidence model '{active_name}' feature schema mismatch against CONFIDENCE_FEATURES."
        )
    return bundle


def _get_confidence_bundle() -> dict[str, Any]:
    if _CONF_CACHE["loaded"] and _CONF_CACHE["bundle"] is not None:
        return _CONF_CACHE["bundle"]
    with _CONF_LOCK:
        if _CONF_CACHE["loaded"] and _CONF_CACHE["bundle"] is not None:
            return _CONF_CACHE["bundle"]
        bundle = _verify_and_load_confidence_bundle()
        _CONF_CACHE["bundle"] = bundle
        _CONF_CACHE["loaded"] = True
        return bundle


class DecisionConfidenceEngine:
    """Computes calibrated decision correctness probability and abstention signals."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def estimate(
        self,
        case: CaseBundle,
        evidence_objects: list[EvidenceObject],
        contradictions: list[ContradictionFinding],
        policy_results: list[PolicyEvaluationResult],
        risk_prediction: RiskPrediction,
        evidence_completeness: float,
        provisional_decision: DecisionType,
        high_conf_threshold: float | None = None,
    ) -> ConfidenceEstimate:
        (
            meta_row,
            evidence_reliability,
            extraction_uncertainty,
            contradiction_uncertainty,
            base_uncertainty,
            unresolved_cnt,
        ) = build_confidence_meta_features_live(
            case=case,
            evidence_objects=evidence_objects,
            contradictions=contradictions,
            policy_results=policy_results,
            risk_prob=risk_prediction.invalid_invoice_probability,
            feature_vector=risk_prediction.feature_vector,
            evidence_completeness=evidence_completeness,
            provisional_decision=provisional_decision,
        )

        bundle = _get_confidence_bundle()
        X_meta = pd.DataFrame([meta_row])[CONFIDENCE_FEATURES]
        raw_conf = float(bundle["model"].predict_proba(X_meta)[0, 1])
        conf_version = str(bundle.get("version", "conf-v2.0.0"))

        # No arbitrary hardcoded 0.90 floors or manual subtraction deductions:
        # calibrated_conf stays the direct meta-model calibrated correctness probability.
        calibrated_conf = float(max(0.001, min(0.999, raw_conf)))
        hard_block_fail = any(pr.status == PolicyStatus.FAIL and pr.is_hard_block for pr in policy_results)

        hi_thresh = high_conf_threshold if high_conf_threshold is not None else self.settings.HIGH_CONFIDENCE_THRESHOLD
        mod_thresh = self.settings.MODERATE_CONFIDENCE_THRESHOLD
        if calibrated_conf >= hi_thresh:
            band = "HIGH"
        elif calibrated_conf >= mod_thresh:
            band = "MODERATE"
        else:
            band = "LOW"

        abstention_rec = (
            calibrated_conf < hi_thresh
            or evidence_completeness < 0.80
            or (unresolved_cnt > 0 and not hard_block_fail)
        )

        comps = {k: round(float(v), 4) for k, v in meta_row.items()}
        comps["raw_calibrated_probability"] = round(calibrated_conf, 4)
        comps["abstention_scope_flag"] = 1.0 if provisional_decision == DecisionType.MANUAL_REVIEW else 0.0
        comps["operational_abstention_triggered"] = 1.0 if abstention_rec else 0.0

        return ConfidenceEstimate(
            decision_confidence=round(calibrated_conf, 4),
            confidence_band=band,
            confidence_model_version=conf_version,
            evidence_completeness=round(evidence_completeness, 4),
            evidence_reliability=round(evidence_reliability, 4),
            contradiction_uncertainty=round(contradiction_uncertainty, 4),
            base_model_uncertainty=round(base_uncertainty, 4),
            abstention_recommended=abstention_rec,
            thresholds_used={
                "high_confidence": hi_thresh,
                "moderate_confidence": mod_thresh,
            },
            components=comps,
        )
