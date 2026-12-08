# SpectoV Requirements Traceability Matrix (SNH-AI-05)

| # | SpectoV Requirement | Implementation Module | API Endpoint | UI Feature | Automated Test | Demo Scenario |
|---|---|---|---|---|---|---|
| 1 | Identify evidence used | `backend/app/services/evidence/extractor.py` | `GET /decisions/{id}/evidence` | Decision Intelligence & Evidence Explorer | `test_core_engines.py` | DEMO-001..007 |
| 2 | Track source provenance | `EvidenceObject.provenance_hash`, `extractor.py` | `GET /decisions/{id}/evidence` | Node & Source Provenance Inspector | `test_error_attribution_and_provenance_hash` | DEMO-001..007 |
| 3 | Detect conflicting evidence | `backend/app/services/contradiction/detector.py` | `POST /decisions/evaluate` | Decision Intelligence & Graph Red Nodes | `test_nli_vs_offline_fallback_modes` | DEMO-002, DEMO-005 |
| 4 | Estimate calibrated confidence | `backend/app/services/confidence/engine.py`, `train_models.py` | `POST /decisions/evaluate` | Decision Intelligence KPI & Overview | `test_confidence_threshold_boundaries_trigger_abstention` | DEMO-001, DEMO-006 |
| 5 | Identify missing information | `backend/app/services/evidence/missing_info.py` | `GET /decisions/{id}/evidence` | Missing Info Panel & Graph Amber Nodes | `test_missing_information_not_treated_as_fraud` | DEMO-003 |
| 6 | Machine-readable audit trail | `DecisionOrchestrator`, `AuditRepository` | `GET /decisions/{id}/audit`, `/export` | Audit Center + JSON/Report Export | `test_api_health_cases_and_decisions` | All scenarios |
| 7 | Compare predicted vs actual outcomes | `AuditRepository.submit_feedback`, `FeedbackRecordORM` | `POST /decisions/{id}/feedback`, `GET /feedback` | Outcome Feedback Page | `test_feedback_preserves_immutable_audit_record_and_supports_batch_demo` | DEMO-006 |
| 8 | Update future decision confidence | `ControlledRecalibrationEngine` (`feedback/engine.py`) | `POST /models/recalibrate`, `POST /feedback/demo-batch` | Outcome Feedback Recalibration Panel | `test_recalibration_rejects_degrading_update` | DEMO-006 |
| 9 | Interactive evidence graph | `EvidenceGraphGenerator` (`graph/builder.py`) | `GET /decisions/{id}/graph` | Evidence Explorer (React Flow) | `test_self_audit_blocks_improper_provisional_approval_and_builds_graph` | All scenarios |
| 10 | Independent self-auditing | `IndependentSelfAuditor` (`audit/self_auditor.py`) | `GET /decisions/{id}/audit`, `POST /decisions/evaluate` (`inject_fault_mode`) | Self-Audit Inspection Panel & Fault-Injection Demo | `test_self_auditor_intercepts_all_fault_classes` (11 parameterized modes) | DEMO-002 + Fault-Injection Demo |
| 11 | Error attribution | `ErrorAttributionEngine` (`feedback/engine.py`) | `POST /decisions/{id}/feedback` | Error Attribution Card | `test_error_attribution_and_provenance_hash` | DEMO-006 |
| 12 | Configurable policy validation | `PolicyValidationEngine` (`policies/engine.py`) | `GET /policies`, `PUT /policies/{id}` | Policy Management Page | `test_api_evaluate_what_if_feedback_recalibrate_and_policies` | DEMO-003, DEMO-004 |
| 13 | Tamper-evident integrity check | `AuditRepository.verify_integrity` | `POST /audit/verify` | Audit Center & Overview Status | `test_audit_integrity_detects_tampering` | All scenarios |
| 14 | Unseen document upload evaluation | `DocumentIngestionEngine._build_case_from_extracted` | `POST /documents/upload` | New Decision Upload Panel | `test_unseen_uploaded_document_drives_decision_independently` | Live Upload |
| 15 | Public benchmark integration | `scripts/acquire_public_datasets.py`, `external_adapter.py` | `GET /experiments/results` | Model Performance External Benchmarks | `test_external_three_way_matching_schema_adapter` | Model Performance |
