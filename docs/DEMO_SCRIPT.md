# TrustChain AI — Self-Auditing Decision Intelligence Platform: Live Walkthrough

## 0:00 – 0:30 | Why Normal AI Decisions Are Insufficient
- **Speaker:** "Conventional invoice automation outputs a bare `APPROVE` or opaque risk score. It misses semantic contradictions, violates mandatory compliance rules, and cannot verify whether its own provisional decision is trustworthy."
- **Action:** Show **Executive Overview** (`Page 1`). Point out live SQLite KPIs and `Audit Hash-Chain: VERIFIED`.

## 0:30 – 1:15 | Innovation 1: Evidence-Grounded Decision-Making (`DEMO-001` & `DEMO-005`)
- **Action:** Open **New Decision & What-If** (`Page 2`), run `DEMO-001` (valid INR 38,500 invoice → `APPROVE`, `~2.5%` ML risk, `~98.4%` calibrated confidence, 100% completeness).
- **Action:** Switch to **Decision Intelligence** (`Page 3`) and **Evidence Explorer** (`Page 4`) for `DEMO-005`: structured quantities match (`25`), yet **DeBERTa-v3-xsmall NLI** detects that delivery notes and inspection notes semantically contradict and escalates to `MANUAL_REVIEW`. Click the red Conflict node and source Evidence nodes to inspect exact SHA-256 provenance hashes.

## 1:15 – 2:10 | Innovation 2: Independent Self-Audit Intercepting an Unsafe Decision (Controlled Fault-Injection Demo)
- **Action:** Return to **New Decision & What-If** (`Page 2`), select `DEMO-002` (52,000 vs 45,000 PO), set **Controlled Fault-Injection Demo** to `Inject Improper Provisional APPROVE`, and execute.
- **Highlight:** Open **Decision Intelligence** (`Page 3`) and point directly to the **Independent Self-Audit Inspection Panel** badged `[CONTROLLED FAULT-INJECTION DEMO]`:
  - Provisional Decision: `APPROVE` (corrupted upstream)
  - Auditor Action: **`INTERCEPTED & OVERRIDDEN`**
  - Final Decision: `MANUAL_REVIEW`
  - Audit Execution Time: `< 0.2 ms`

## 2:10 – 2:55 | Innovation 3: Calibrated Confidence, Abstention & Unseen Document Upload
- **Action:** Briefly upload an unseen `.txt`/`.pdf` invoice (`New Decision`), showing it constructs an independent `UPLOAD-...` case bundle (not a pre-saved demo case) and routes missing/contradictory claims to `MANUAL_REVIEW` via calibrated confidence & abstention.

## 2:55 – 3:45 | Innovation 4: Verified Outcome Feedback, Error Attribution & Recalibration
- **Action:** Open **Outcome Feedback** (`Page 6`), submit ground-truth `APPROVE` on conservatively escalated `DEMO-006`, show automated **Error Attribution**, and click **Verify Demo Batch & Recalibrate** to demonstrate validation-gated version progression.

## 3:45 – 4:30 | Scientific Validation & Audit Export
- **Action:** Open **Audit Center** (`Page 5`), verify SHA-256 hash chain, and show **Model Performance** (`Page 7`) with locked test set results (`12.50%` FA/Invalid, `0.00%` policy violations), 220-case fault-injection benchmark (`1.000` F1), and external Hugging Face benchmarks (`DevLCodes/three-way-matching` `96.30%` selective accuracy, `stanfordnlp/snli` `0.9607` F1).
