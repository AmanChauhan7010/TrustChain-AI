# TrustChain AI — Machine Learning & Experimental Methodology

> **Synthetic Data Disclaimer:** Internal training and locked final evaluations use seeded synthetic procurement simulations (`seed=42` development, `seed=202612` locked final eval). External benchmarks (`DevLCodes/three-way-matching-dataset` and `stanfordnlp/snli`) are reported strictly separately.

## 1. Dataset Engineering & Anti-Leakage
- **Development Set (`data/synthetic/`, `seed=42`):** 400 vendors, 10,000 invoices, 9,895 POs, 9,896 deliveries, 6,875 approvals, 13,702 payments, 10,000 outcomes (`8.62%` invalid rate, `1.35%` fraud rate), 1,200 NLI text pairs.
- **Locked Final Evaluation Set (`data/locked_final_eval/`, `seed=202612`):** Generated once *after* all feature engineering, model weights, and validation thresholds were frozen (`4,000` records, final `600` chronological tail evaluated).
- **Anti-Leakage:** Chronological timestamps (`2024-01-01` to `2026-06-20`), pre-invoice vendor running stats, hidden latent factors discarded before CSV serialization.

## 2. Feature Engineering & Cost-Sensitive Model Selection
28 deterministic shared features ([features.py](file:///Users/amanchauhan/spectoV/backend/app/ml/features.py)), including interaction terms (`amount_x_dispute_interaction`, `new_vendor_spike`, `elevated_vendor_mild_overbill`, `unverified_bank_x_amount`, `vendor_risk_composite`).

### Validation & Dev-Test Comparison (`seed=42`, `n=1,500` per split)
- **Validation Selection (PR-AUC):** Logistic Regression (`0.6100`) > XGBoost (`0.5746`) > Random Forest (`0.5502`).
- **Dev-Test Performance:** Logistic Regression + Sigmoid Calibration achieved `PR-AUC = 0.7045`, `ROC-AUC = 0.8992`, `Precision = 0.8235`, `Brier = 0.0471`, and `ECE = 0.0106` (down **22×** from raw `0.2331`).
- **Validation Cost-Matrix Optimization:** Assigning `C(approve invalid) = 10.0`, `C(reject valid) = 4.0`, `C(manual review) = 1.5` selected `tau_approve = 0.14`, `tau_reject = 0.65`, `tau_conf = 0.82` (`expected_cost = 0.4097`, `coverage = 90.47%`).

## 3. Calibrated Decision Confidence Meta-Model (`conf-v2.0.0`)
- Trained on the disjoint `calibration` split (`n=1,000`) aligned with provisional decision rule (`p <= 0.14` APPROVE).
- **Test Performance:** `Brier = 0.0542`, `ECE = 0.0195`. Selective accuracy rises from `90.47%` (`100%` coverage) to `97.92%` (`80%` coverage, confidence ≥ `0.9509`).

## 4. Locked Final Evaluation (`seed=202612`, `n=600`) & Matched Coverage
| System | Coverage | Selective Acc [95% CI] | FA / All Invalid | FA / All Approved | False Rejection | Policy Viol. | P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline A: Rule-Based | 81.17% | 94.25% [92.40, 96.10] | 17.19% | 2.51% | 3.17% | 0.00% | 0.19 ms |
| Baseline B: ML-Only | 90.33% | 96.86% [95.39, 98.15] | 21.88% | 2.76% | 0.56% | 6.10% | 1.14 ms |
| ML-Only (Matched ~78.5%) | 78.50% | 97.45% [95.97, 98.73] | 14.06% | 2.06% | 0.56% | 1.60% | 1.14 ms |
| **Complete TrustChain AI** | **78.83%** | **94.71% [92.60, 96.62]** | **12.50%** | **1.89%** | 3.17% | **0.00%** | 13.02 ms |

## 5. Independent Self-Auditor Fault-Injection Benchmark (`n=220`)
Injecting 11 fault classes strictly *after* provisional decision generation:
- **Without Self-Audit:** `0.0%` fault detection recall, **`100` unsafe approvals leaked**.
- **With Self-Audit:** `1.000` Precision / Recall / F1, `0.0%` false alarm rate on 110 clean cases, **`100` unsafe decisions intercepted**, `0.112 ms` average audit latency.

## 6. External Public Benchmarks & Challenging NLI
- **`DevLCodes/three-way-matching-dataset` (`n=500` official test):** `96.30%` selective accuracy, `0.00%` false approvals, `1.11%` false rejections, `89.2%` manual review (due to TrustChain's stricter partial-delivery policy `POL-006`).
- **`stanfordnlp/snli` (`n=500` test):** DeBERTa-v3-xsmall `0.9607` F1 (`97.4%` acc) vs Offline Heuristic `0.000` F1.
- **Challenging Domain NLI (`n=50` across 10 linguistic categories):** DeBERTa-v3-xsmall `0.8444` F1 (`86.0%` acc) vs Heuristic `0.1538` F1; arithmetic/temporal failures documented to motivate Layer 1 deterministic checks.
- **Kaggle `procurement-invoice-fraud-dataset`:** Probed and recorded as `UNAVAILABLE_404`.

## 7. Chronological Feedback Learning (`experiments/run_feedback_experiment.py`)
- **Under-Calibrated Model Recovery (`500` feedback → `700` strictly future unseen):** Brier `0.0753 → 0.0543` (-27.9%), ECE `0.0700 → 0.0336` (-52.0%), Selective Accuracy `96.36% → 96.42%`, FA/Invalid `33.33% → 31.75%`.
- **Stationary Model (`conf-v2.0.0 → conf-v2.1.0`):** ECE `0.0282 → 0.0242`, Brier `0.0530 → 0.0529`.
