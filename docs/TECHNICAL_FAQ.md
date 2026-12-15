# TrustChain AI — Technical Architecture & Engineering FAQ (42 Questions & Answers)

### Machine Learning, Cost Optimization & Feature Engineering
1. **Why did your pipeline select Logistic Regression over XGBoost?**  
   Models are compared identically on the chronological validation split (`n=1,500`). Logistic Regression achieved higher validation PR-AUC (`0.6100` vs `0.5746` for XGBoost and `0.5502` for Random Forest) and test PR-AUC (`0.7045`), because the 28 engineered ratios and interaction features (`amount_x_dispute_interaction`, `new_vendor_spike`, etc.) separate invalid risk cleanly in calibrated log-odds space.
2. **How did you reduce the false approval rate from Phase 1?**  
   Error analysis on validation revealed the Phase 1 generator's baseline intercept (`-2.4`) created ~8.3% pure unobservable coin-flip failures. Replacing that with realistic weak multi-feature anomaly signals, adding 6 interaction features, and running validation-split cost-matrix optimization (`C(approve invalid)=10`, `C(reject valid)=4`, `C(manual)=1.5`) reduced locked-test FA/Invalid to `12.50%` (`1.89%` FA/Approved) at `78.83%` coverage.
3. **Why report both FA/All-Invalid and FA/All-Approved?**  
   `Invalid_Approved / All_Invalid` measures missed-detection recall risk, while `Invalid_Approved / All_Approved` measures operational error rate among settled payments. Both denominators matter in enterprise finance.
4. **How did you avoid tuning on the final test set?**  
   All features, models, and thresholds (`tau_approve=0.14`, `tau_reject=0.65`, `tau_conf=0.82`) were frozen on `seed=42` development splits before generating the independent locked evaluation set (`seed=202612`).
5. **How do you guarantee zero train-serving skew?**  
   Both training (`build_feature_dataframe`) and live inference (`extract_features_from_case`) share `backend/app/ml/features.py` with identical `FEATURE_COLUMNS`.

### Independent Self-Auditing & Fault Injection
6. **Why did Phase 1 ablations show identical scores with and without the self-auditor?**  
   Because on clean, non-corrupted runs, `DecisionOrchestrator` already enforced policy and completeness rules upstream. To genuinely test post-provisional independence, Phase 2 introduced a 220-case fault-injection benchmark injecting 11 faults *after* provisional decision generation.
7. **What faults does `IndependentSelfAuditor` catch?**  
   10 check categories covering 11 fault modes: mandatory policy violations, dangling evidence IDs, unsupported `REJECT`s, corrupted SHA-256 provenance hashes, unresolved contradictions, missing/stale documents, `NaN`/out-of-range ML outputs, corrupted confidence metadata or ignored abstention, contradictory rationale text, policy version mismatches, and decision-time outcome leakage.
8. **What were the fault-injection benchmark results?**  
   On 110 clean + 110 fault-injected cases: `1.000` precision, `1.000` recall, `1.000` F1, `0.0%` false alarm rate, `100` unsafe approvals intercepted (`100` leaked without auditor), at `0.112 ms` average latency.
9. **Why not ask an LLM to audit its own decision?**  
   Self-critique with the same LLM shares identical hallucinations and prompt-injection exposure. Deterministic invariant checking guarantees predictable governance.
10. **How can reviewers observe the self-auditor intercept a decision live?**  
    In `New Decision & What-If`, selecting a Controlled Fault-Injection mode injects a fault post-provisionally, and the **Self-Audit Inspection Panel** on `Decision Intelligence` displays the provisional decision, detected issue, auditor override, final decision, and execution time.

### Natural Language Inference (NLI) & Contradiction Detection
11. **Which NLI model is used and how fast is it?**  
    `cross-encoder/nli-deberta-v3-xsmall`, lazy-loaded and cached with single-threaded PyTorch (`OMP_NUM_THREADS=1`, `TOKENIZERS_PARALLELISM=false`), running in `~5.8 ms` per pair on Apple Silicon CPU.
12. **Why did you create a challenging 50-pair domain NLI benchmark?**  
    Synthetic template pairs yielded `1.000` F1, which hid real linguistic limitations. Our 50-pair benchmark spans negation, numerical inconsistencies, partial delivery, temporal differences, different entities, neutrals, paraphrases, ambiguity, similar-wording-different-meaning, and different-wording-equivalent-meaning.
13. **What did the challenging benchmark reveal?**  
    DeBERTa achieved `0.8444` F1 (`86.0%` acc) vs `0.1538` F1 for the offline heuristic fallback. Its failure cases (`CHAL-08` tax arithmetic, `CHAL-16` date arithmetic, `CHAL-25` distinct entities) proved why Layer 1 deterministic checks and entity alignment before NLI are mandatory.
14. **What were the `stanfordnlp/snli` results?**  
    On 500 official SNLI test pairs: DeBERTa achieved `0.9607` F1 (`97.4%` accuracy) vs `0.000` F1 for the heuristic fallback.
15. **How do you defend against prompt injection in uploaded documents?**  
    `sanitize_untrusted_text` bounds text length, strips control chars, flags injection directives, and never executes document text as instructions.

### Confidence Calibration & Abstention
16. **Why separate risk probability from decision confidence?**  
    Risk probability measures invoice anomaly likelihood `P(invalid)`, while decision confidence measures `P(provisional_decision == ground_truth)` incorporating completeness, conflicts, reliability, and risk uncertainty.
17. **How is the confidence meta-model trained without leakage?**  
    On the disjoint `calibration` split (`n=1,000`), aligned with the actual provisional approval cutoff (`p <= 0.14`).
18. **What were the calibration results?**  
    Risk model sigmoid calibration cut test ECE from `0.2331` to `0.0106` (`Brier=0.0471`). Confidence meta-model achieved test `Brier=0.0542`, `ECE=0.0195`, and `97.92%` selective accuracy at `80%` coverage.
19. **Why did `w/o Confidence Abstention` look close to full TrustChain at `tau_conf=0.82`?**  
    At `tau_approve=0.14`, clean policy-passing cases already receive high confidence (`>=0.85`), so `tau_conf=0.82` primarily acts as a safety net for incomplete/ambiguous cases; stricter thresholds (`0.88–0.95`) trade coverage for higher selective accuracy.
20. **How is `MANUAL_REVIEW` scored during evaluation?**  
    Strictly as abstention: we report automation coverage, manual review rate, selective accuracy among auto-decided cases, and matched-coverage comparisons.

### Public Datasets & External Benchmarks
21. **Which public datasets were acquired and tested?**  
    `DevLCodes/three-way-matching-dataset` (`500` official test cases) and `stanfordnlp/snli` (`500` official test pairs) via Hugging Face.
22. **What happened with the Kaggle procurement fraud dataset?**  
    Probing `https://www.kaggle.com/datasets/tokelomashile2/procurement-invoice-fraud-dataset` returned HTTP `404 Not Found`. We documented the exact blocker in `data/external/dataset_registry.json`.
23. **How did TrustChain AI perform on `DevLCodes/three-way-matching-dataset`?**  
    `96.30%` selective accuracy, `0.00%` false approvals (`0.00%` FA/Invalid and FA/Approved), `1.11%` false rejections, and `89.2%` manual review (due to TrustChain's stricter partial-delivery rule `POL-006`).
24. **Are external datasets mixed with internal synthetic training data?**  
    No. External benchmarks are stored separately in `data/external/` and evaluated independently.

### Feedback Learning, Error Attribution & Audit Trail
25. **How does chronological feedback learning work?**  
    Feedback records from earlier decisions are persisted in `FeedbackRecordORM` without mutating `DecisionRecordORM.record_json`. `ControlledRecalibrationEngine` combines the calibration baseline with verified feedback and checks a held-out validation gate before promoting a new confidence model version.
26. **What happens if a feedback batch degrades validation metrics?**  
    The validation gate rejects the candidate (`REJECTED_UPDATE`) and retains the active model version (tested explicitly in `test_recalibration_rejects_degrading_update`).
27. **What were the chronological feedback evaluation results?**  
    On an initially under-calibrated model (`500` feedback → `700` strictly future unseen cases): Brier improved `0.0753 → 0.0543` (-27.9%), ECE improved `0.0700 → 0.0336` (-52.0%), and FA/Invalid dropped `33.33% → 31.75%`.
28. **How does `ErrorAttributionEngine` distinguish verified vs suspected causes?**  
    Auditor-confirmed categories or deterministic invariant violations are `VERIFIED_CAUSE`; SHAP-associated or heuristic diagnoses are `SUSPECTED_CAUSE`.
29. **Do SHAP values establish causal proof?**  
    No — they measure local associational contributions to the model's prediction.
30. **How does tamper-evident audit logging work?**  
    Every `DecisionAuditRecord` hashes its immutable fields chained with `previous_record_hash` using SHA-256. `POST /audit/verify` recomputes all hashes and detects tampering.
31. **Is local SHA-256 hash chaining equal to blockchain immutability?**  
    No; it detects local DB modification and is explicitly disclosed as local tamper-evidence rather than distributed immutability.
32. **Do uploaded documents actually drive decisions or just select pre-made cases?**  
    `DocumentIngestionEngine._build_case_from_extracted` constructs an independent `CaseBundle` (`UPLOAD-...`) directly from parsed PDF/TXT/JSON/CSV fields and runs the full pipeline on it (verified in `test_unseen_uploaded_document_drives_decision_independently`).
33. **How is SQL injection prevented?**  
    All database queries use SQLAlchemy ORM parameterized statements.
34. **How are file uploads secured?**  
    Extension allowlist (`.pdf`, `.txt`, `.json`, `.csv`), 10 MB size cap, empty-file rejection, `resolve_within_directory` against path traversal, and bounded PDF page reads (≤20 pages).
35. **Can ML or an LLM override mandatory policies?**  
    No. Hard-blocking YAML policies (`is_hard_block: true`) strictly enforce `REJECT`, and soft failures block `APPROVE`.
36. **How is missing information handled differently from fraud?**  
    Missing POs, deliveries, or approvals reduce `evidence_completeness` and route to `MANUAL_REVIEW` with specific collection actions rather than `REJECT`.
37. **How is the interactive Evidence Graph generated?**  
    `EvidenceGraphGenerator` builds a directed `NetworkX` graph dynamically from each `DecisionAuditRecord` and exports semantic React Flow nodes/edges.
38. **What happens when an admin updates a policy in Policy Management?**  
    `PolicyValidationEngine` updates `configs/policies.yaml`, bumps the rule minor version and config patch version, and logs a `POLICY_UPDATED` audit event.
39. **Why compare baselines at matched automation coverage?**  
    Comparing accuracy or false approvals at different coverage rates conflates abstention rate with discrimination quality. Matching coverage (`~78.5%` vs `78.8%`) isolates true risk-control superiority (`12.50%` vs `14.06%` FA/Invalid; `0.00%` vs `1.60%` policy violations).
40. **How is statistical uncertainty quantified?**  
    400-resample bootstrap 95% confidence intervals on selective accuracy across all locked evaluation runs.
41. **What is the measured inference latency on Apple Silicon?**  
    `12.00 ms` average (`13.02 ms` P95) end-to-end including DeBERTa NLI, ML inference, SHAP, policies, confidence, and self-audit.
42. **How does the system generalize beyond invoices?**  
    Replacing `configs/policies.yaml`, `CaseBundle`, and `FEATURE_COLUMNS` adapts the entire pipeline to insurance claims, credit underwriting, or compliance screening.
