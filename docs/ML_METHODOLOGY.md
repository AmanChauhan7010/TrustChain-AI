# TrustChain AI — Machine Learning & Experimental Methodology (`BPI Challenge 2019`)

> **Real-World Data Provenance:** Primary training, validation, probability calibration, untouched testing, and chronological feedback verification use **BPI Challenge 2019** (DOI: `10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1`, CC BY 4.0). Target models post-invoice-receipt **procurement non-compliance / reconciliation risk** rather than fabricated fraud labels. Archived historical synthetic results remain separated under `historical_synthetic_benchmark`.

## 1. Real-World Data Engineering & Anti-Leakage
- **Full Corpus (`BPI_Challenge_2019.xes`):** `251,734` traces, `1,595,923` events across `76,349` Purchasing Documents and `1,975` vendors (`211,379` traces contain `Record Invoice Receipt`).
- **Temporal Decision Cutoff:** Prediction features are extracted strictly up to (`seq <= cutoff_seq`) the first `Record Invoice Receipt`. Future cancellations, payment blocks, price/quantity amendments, and clearings (`seq > cutoff_seq`) define the non-circular outcome target.
- **30-Day Lagged Vendor History & PO-Grouped Splits:** Vendor transaction count/average amount use strictly prior arrivals (`ir_ts < now`); prior vendor dispute/non-compliance/rework rates use only outcomes >=30 days old (`ir_ts <= now - 30d`). Splits (`train: 86,706`, `validation: 19,160`, `calibration: 19,582`, `test: 20,044`, `feedback_stream: 18,146`) are grouped strictly by `purchasing_document` (`0` overlapping POs).

## 2. Model Selection, Calibration & Untouched Test Results (`n=20,044`)
39 unified shared features ([features.py](../backend/app/ml/features.py)) trained via `train_bpi2019_models.py`:
- **Logistic Regression (Val-tuned):** PR-AUC `0.6339`, ROC-AUC `0.8590`, F1 `0.4050`, Brier `0.1038`, ECE `0.2374`.
- **Random Forest (Val-tuned):** PR-AUC `0.6601`, ROC-AUC `0.8770`, F1 `0.6527`, Brier `0.0526`, ECE `0.1515`.
- **Selected Primary (`XGBoost + Isotonic`):** PR-AUC `0.6525` (`0.6679` uncalibrated), ROC-AUC `0.8642`, **Precision `0.9703`**, Recall `0.5337`, F1 `0.6886`, **Brier `0.0236`**, **ECE `0.0027`**, Latency `0.00053 ms/sample`.
- **Confidence Meta-Calibrator (`conf-v3.0.0-bpi2019`):** Out-of-fold PO-grouped calibration (`tau_approve=0.14`, `tau_reject=0.55`, `tau_conf=0.86`), test **Brier `0.0172`**, **ECE `0.0029`**.
- **Operational Test Comparison (`n=20,044`):**
  - `ML-Only Baseline`: Coverage `99.67%`, Sel. Acc `97.61%`, **FA/Bad `44.42%` (`462`)**
  - `Rule-Only Baseline`: Coverage `89.95%`, Sel. Acc `98.17%`, FA/Bad `30.00%` (`312`)
  - **TrustChain Full BPI 2019:** Coverage `89.77%`, **Sel. Acc `98.18%`**, **FA/Bad `29.62%` (`308`)**, False Reject **`0.11%`**

---

## Historical Pre-Migration Synthetic Reference (`seed=42` / `seed=202612`)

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
