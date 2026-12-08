# TrustChain AI — 12-Slide Presentation Content

### Slide 1: Title & Vision
- **TrustChain AI: Self-Auditing Enterprise Decision Intelligence Platform** (SpectoV SNH-AI-05)
- Evidence-grounded, contradiction-aware, self-auditing AI with calibrated confidence and closed-loop feedback.

### Slide 2: Real-World Enterprise Problem
- Automated invoice approval systems suffer from silent false approvals, policy violations, unverified vendor changes, and zero audit provenance.

### Slide 3: Why Existing AI Systems Fail
- **Rule-only:** Misses semantic text contradictions and statistical vendor anomalies.
- **ML-only:** Violates mandatory compliance rules (`6.10%` policy violations on locked test set; `1.60%` even at matched coverage).
- **LLM-only:** Vulnerable to prompt injection, uncalibrated confidence, and opaque reasoning.

### Slide 4: Closed-Loop Self-Auditing Architecture
- `Observe → Extract Provenance → Missing Info & L1/L2 Contradictions → Calibrated Risk + SHAP → Policy Engine → Calibrated Confidence → 10-Point Independent Self-Auditor → Evidence Graph → Audit Trail → Outcome Feedback & Controlled Recalibration`.

### Slide 5: Modular Engineering & Apple Silicon Efficiency
- FastAPI + SQLite (SHA-256 hash chain) + Pydantic + NetworkX + React/TypeScript/React Flow/Recharts.
- Lightweight CPU-friendly inference (`13.02 ms` P95 latency per invoice).

### Slide 6: Data & ML Methodology (Zero Leakage & Locked Final Set)
- `seed=42` development dataset (`10,000` invoices) + independent `seed=202612` locked final evaluation set (`4,000` records, frozen after thresholds finalized).
- Validation cost-matrix optimization (`C(approve invalid)=10`, `C(reject valid)=4`, `C(manual)=1.5`) -> `tau_approve=0.14`, `tau_reject=0.65`, `tau_conf=0.82`.
- Logistic Regression + Sigmoid calibration (`PR-AUC=0.7045`, `ROC-AUC=0.8992`, `ECE=0.0106`, `Brier=0.0471`).

### Slide 7: Core Innovations
1. Separated Risk vs Confidence Calibration (`conf-v2.0.0`, `ECE=0.0195`).
2. 10-Point Independent Self-Auditor (`1.000` F1 on 11 fault classes, `0.0%` false alarm rate).
3. Hybrid L1 + DeBERTa-v3-xsmall NLI (`0.8444` F1 on challenging procurement pairs vs `0.1538` heuristic).
4. Dynamic NetworkX → React Flow Evidence Graphs & tamper-evident SQLite logs.

### Slide 8: Live Demonstration Highlights
- End-to-end walkthrough including Controlled Fault-Injection Self-Audit interception, unseen document upload evaluation, and live batch feedback recalibration.

### Slide 9: Locked Final Evaluation & Matched-Coverage Results (`seed=202612`, `n=600`)
- **TrustChain AI:** `12.50%` FA/Invalid (`1.89%` FA/Approved), **`0.00%`** Policy Violations, `94.71%` Selective Accuracy at `78.83%` coverage.
- **ML-Only (Matched ~78.5%):** `14.06%` FA/Invalid (`2.06%` FA/Approved), `1.60%` Policy Violations.
- **Rule-Based Only:** `17.19%` FA/Invalid (`2.51%` FA/Approved), `0.00%` Policy Violations.

### Slide 10: External Public Benchmarks & Fault-Injection Results
- `DevLCodes/three-way-matching-dataset` (`500` official test): `96.30%` selective acc, `0.00%` false approvals.
- `stanfordnlp/snli` (`500` test): `0.9607` F1 (`97.4%` acc).
- Post-Provisional Fault-Injection (`220` cases): `100 / 100` unsafe approvals intercepted vs `100` leaked without self-audit.

### Slide 11: Chronological Feedback Learning & Honest Limitations
- Recovery on under-calibrated model (`500` feedback → `700` future unseen): Brier `0.0753 → 0.0543`, ECE `0.0700 → 0.0336` (-52%).
- Limitations: synthetic internal benchmark, local SHA-256 tamper-evidence (not blockchain), Kaggle dataset URL returned HTTP 404.

### Slide 12: Conclusion & Extensibility
- Production-minded, scientifically honest decision governance architecture extensible across procurement, insurance, and compliance.
