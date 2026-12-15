# TrustChain AI — Self-Auditing Decision Intelligence Platform: Technical Architecture Guide

## 1. Problem Statement & Product Vision
Enterprise AI systems often emit bare recommendations (`Decision: APPROVE`) without revealing evidence provenance, conflicting claims, missing inputs, calibrated uncertainty, policy constraints, or post-decision error attribution. TrustChain AI solves this by embedding an auditable, self-verifying decision architecture around invoice verification and fraud-risk assessment.

## 2. Proposed Solution & Unique Innovation
TrustChain AI integrates deterministic symbolic governance, calibrated machine learning, transformer NLI, and independent self-auditing into a single closed-loop pipeline:
1. **Separated Uncertainty:** Predicts transaction risk `P(invalid)` separately from calibrated decision correctness confidence `P(decision == truth)`.
2. **10-Point Independent Self-Auditor:** Independently validates policy adherence, evidence support, dangling references, SHA-256 provenance, rationale consistency, policy versions, freshness, ML/confidence corruption, and decision-time boundaries *before* finalizing.
3. **Safety-Gated Feedback Learning:** Blocks confidence model updates that improve Brier/ECE if they increase validation false approval risk or expected business cost.

## 3. End-to-End Architecture
```text
Document/Case -> Ingestion & Injection Guard -> Evidence & SHA-256 Provenance
  -> Missing Info Detector + L1/L2 Contradiction Engine (DeBERTa-v3-xsmall)
  -> Calibrated ML Risk + SHAP + 16 YAML Policies
  -> Provisional Decision + Calibrated Confidence Meta-Model
  -> 10-Point Independent Self-Auditor -> NetworkX/React Flow Evidence Graph
  -> SHA-256 Hash-Chained SQLite Audit Log -> Outcome Feedback, Attribution & Gated Recalibration
```

## 4. Core Technical Pillars Explained
- **Evidence Provenance:** Every extracted value produces an `EvidenceObject` containing `document_id`, `source_location`, `extraction_method`, `extraction_confidence`, `verification_status`, and `provenance_hash` (SHA-256).
- **Independent Self-Auditing:** Verified via both a 220-case post-provisional fault-injection benchmark (`1.000` F1, `100/100` unsafe approvals intercepted, `0.0%` false alarms) and a 36-case non-templated challenge set (`1.000` F1, `28/28` unsafe approvals intercepted).
- **ML Risk Prediction:** 28 shared deterministic features trained identically across Logistic Regression, Random Forest, and XGBoost on chronological splits; Logistic Regression + Sigmoid calibration won objectively on validation PR-AUC (`0.6100` val, `0.7045` dev-test, `ECE = 0.0106`).
- **Confidence Calibration:** Logistic Regression meta-calibrator trained on the disjoint `calibration` split (`Brier = 0.0542`, `ECE = 0.0195`, `97.92%` selective accuracy at `80%` coverage).
- **Error Attribution:** Classifies disagreements between predicted decisions and verified outcomes into `VERIFIED_CAUSE` vs `SUSPECTED_CAUSE` across 10 failure categories using trace replay and associational SHAP signals.
- **Feedback Learning:** Validated chronologically (`500` feedback → `1,500` validation gate → `1,000` future unseen). Demonstrates both a **rejected** stationary update (protecting against a future false-approval spike `23.16% → 27.37%`) and an **accepted** recovery from an uncalibrated baseline (`Brier 0.0961 → 0.0510`, `ECE 0.0814 → 0.0164`).
- **Scientific Evaluation:** Locked independent test set (`seed=202612`, `n=600`): TrustChain achieves `12.50%` FA/Invalid (`1.89%` FA/Approved), `0.00%` policy violations, and `94.71%` selective accuracy vs `14.06%` FA/Invalid and `1.60%` policy violations for matched-coverage ML-Only. External public evaluation on `DevLCodes/three-way-matching-dataset` (`500` cases) and `stanfordnlp/snli` (`500` pairs) is reported separately.
- **Known Limitations:** Synthetic internal datasets, Kaggle 404 blocker, local SQLite hash-chaining (not blockchain), and policy/schema mismatch on external USD datasets (`43.4%` manual review).

## 5. Requirement-to-Feature-to-Test Mapping
| Functional Capability | Implemented Feature | Verified Automated Test |
|---|---|---|
| Evidence & Provenance | `EvidenceExtractionEngine` + SHA-256 `provenance_hash` | `test_error_attribution_and_provenance_hash` |
| Contradiction Detection | Layer 1 rules + Layer 2 `DeBERTa-v3-xsmall` NLI | `test_nli_vs_offline_fallback_modes` |
| Calibrated Confidence | Logistic Regression meta-calibrator + risk-coverage | `test_confidence_threshold_boundaries_trigger_abstention` |
| Missing Info != Fraud | `MissingInformationDetector` -> `MANUAL_REVIEW` | `test_missing_information_not_treated_as_fraud` |
| Machine-Readable Audit & Integrity | SQLite immutable JSON + SHA-256 chain + `/audit/verify` | `test_audit_integrity_detects_tampering` |
| Independent Self-Auditing | 10-point `IndependentSelfAuditor` + Inspection Panel | `test_self_auditor_intercepts_all_fault_classes` (11 modes) |
| Evidence Graph | `NetworkX` DAG -> interactive React Flow UI | `test_self_audit_blocks_improper_provisional_approval_and_builds_graph` |
| Outcome Feedback & Attribution | `FeedbackRecordORM` + `ErrorAttributionEngine` | `test_feedback_preserves_immutable_audit_record_and_supports_batch_demo` |
| Controlled Confidence Updates | 5-gate validation-checked `ControlledRecalibrationEngine` | `test_recalibration_rejects_degrading_update` |
| Unseen Document Driven | `_build_case_from_extracted` creates `UPLOAD-` bundles | `test_unseen_uploaded_document_drives_decision_independently` |
