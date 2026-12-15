# TrustChain AI — System Architecture

## 1. High-Level Closed-Loop Architecture

```text
  [Documents / Relational CaseBundle]
                  │
                  ▼
  ┌──────────────────────────────────┐
  │ 1. Data & Document Ingestion     │  (PDF/TXT/JSON/CSV, SHA-256, injection guard)
  └───────────────┬──────────────────┘
                  ▼
  ┌──────────────────────────────────┐
  │ 2. Evidence Extraction &         │  (Structured + Rule + Optional Gemini fallback,
  │    Source Provenance Tracker     │   typed EvidenceObjects + provenance hashes)
  └───────┬───────────────┬──────────┘
          │               │
          ▼               ▼
  ┌──────────────┐ ┌──────────────────────────┐
  │ 3. Missing   │ │ 4. Contradiction Engine  │  Layer 1: Deterministic cross-checks
  │    Info      │ │    (Hybrid L1 + L2 NLI)  │  Layer 2: DeBERTa-v3-xsmall NLI
  └──────┬───────┘ └────────────┬─────────────┘
         │                      │
         ▼                      ▼
  ┌──────────────┐ ┌──────────────────────────┐
  │ 5. Policy    │ │ 6. ML Risk Engine        │  Selected calibrated model +
  │    Engine    │ │    (Calibrated + SHAP)   │  local SHAP contributions
  └──────┬───────┘ └────────────┬─────────────┘
         │                      │
         └──────────┬───────────┘
                    ▼
  ┌──────────────────────────────────┐
  │ 7. Provisional Decision +        │  Calibrated Logistic Regression Meta-Model
  │    Confidence Estimation Engine  │  (Risk prob + completeness + conflicts + uncertainty)
  └───────────────┬──────────────────┘
                  ▼
  ┌──────────────────────────────────┐
  │ 8. Independent Self-Auditor      │  9 deterministic governance checks before finalization
  └───────────────┬──────────────────┘
                  ▼
  ┌──────────────────────────────────┐
  │ 9. Dynamic Evidence Graph &      │  NetworkX -> React Flow; SQLite + SHA-256 chain
  │    Tamper-Evident Audit Trail    │
  └───────────────┬──────────────────┘
                  ▼
  ┌──────────────────────────────────┐
  │ 10. Outcome Feedback, Error      │  Post-decision ground truth -> Attribution ->
  │     Attribution & Recalibration  │  Validation-gated batch confidence recalibration
  └──────────────────────────────────┘
```

## 2. Component Responsibilities
- **`backend/app/services/ingestion/`**: File extension/size checks, path-traversal prevention, `pypdf` extraction, prompt-injection pattern detection.
- **`backend/app/services/evidence/`**: Extracts typed `EvidenceObject` claims with `provenance_hash`; `MissingInformationDetector` separates missing info from fraud.
- **`backend/app/services/contradiction/`**: Two-layer detector (Layer 1 deterministic field/amount/vendor/date/bank/duplicate rules; Layer 2 `cross-encoder/nli-deberta-v3-xsmall` NLI with lazy caching and offline lexical fallback).
- **`backend/app/services/policies/`**: Evaluates versioned rules from `configs/policies.yaml` returning `PASS`, `FAIL`, `UNKNOWN`, or `NOT_APPLICABLE`. Mandatory hard blocks cannot be overridden by ML or LLMs.
- **`backend/app/ml/` & `backend/app/services/decision/`**: Shared deterministic feature extractor (`features.py`), model comparison & calibration (`train_models.py`), local SHAP attribution (`risk_engine.py`), and `DecisionOrchestrator`.
- **`backend/app/services/confidence/`**: Separates invoice risk probability from decision correctness confidence (`ConfidenceEstimate`).
- **`backend/app/services/audit/`**: `IndependentSelfAuditor` runs 9 invariant checks; `AuditRepository` persists immutable JSON audit trails with SHA-256 hash chaining in SQLite.
- **`backend/app/services/graph/`**: Dynamically builds a layered `NetworkX` DAG serialized into React Flow nodes/edges.
- **`backend/app/services/feedback/`**: `ErrorAttributionEngine` diagnoses failure categories; `ControlledRecalibrationEngine` updates the confidence calibrator only when held-out validation metrics (Brier/ECE) do not degrade.

## 3. Design Trade-offs
1. **CPU-Friendly DeBERTa-v3-xsmall + Single-Threaded Torch on Apple Silicon**: Avoids heavy multi-GB LLMs and prevents macOS OpenMP thread collisions while delivering real transformer NLI inference in ~13 ms per case after warm-up.
2. **Local SQLite + SHA-256 Hash Chaining**: Lightweight zero-infrastructure persistence suitable for single-node enterprise deployments and self-contained evaluation; explicitly documented as local tamper-evidence rather than distributed blockchain immutability.
3. **Separate Risk Model vs Confidence Meta-Model**: Prevents treating risk probability `P(invalid)` as decision correctness confidence `P(decision == truth)`.
4. **Offline-First Design**: External Gemini API extraction is strictly optional and bounded; all core decisioning, NLI, policies, auditing, and feedback work 100% offline.
