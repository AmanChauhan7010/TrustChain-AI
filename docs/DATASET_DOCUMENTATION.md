# TrustChain AI — Dataset & Benchmark Documentation

## 1. Synthetic Procurement Datasets (`data/synthetic/`)
- **Version:** `synthetic_enterprise_v2.0`
- Chronologically split tables: `vendors.csv`, `purchase_orders.csv`, `delivery_receipts.csv`, `manager_approvals.csv`, `invoices.csv`, `audit_outcomes.csv`.
- **Important Disclaimer:** Synthetic datasets model controlled invoice-fraud, duplicate-billing, overbilling, bank-tampering, missing-approval, and damage discrepancies for algorithmic validation. Reported metrics on synthetic splits do not represent audited enterprise production fraud prevalence.

## 2. Curated Demonstration Cases (`data/demo_cases/demo_cases.json`)
- Deterministic scenarios (`DEMO-001` through `DEMO-007` plus derived cases) showcasing clean approvals, missing approvals, NLI delivery/inspection contradictions, hard-blocking duplicate/bank violations, and incomplete evidence. Isolated strictly inside `data/trustchain_demo.db`.

## 3. External Benchmark Integration
- **Three-Way Matching External Benchmark (500 cases):** Evaluated via `backend/app/services/external_adapter.py`; reports `96.30%` selective accuracy, `0%` false approvals, and `89.20%` manual review (explicitly broken down into missing vendor/registry/PO metadata under schema mapping).
- **Natural Language Contradiction Benchmarks:**
  - 50 domain procurement contradiction pairs + 500 Stanford SNLI test pairs (`cross-encoder/nli-deberta-v3-xsmall` vs heuristic fallback).
  - 160-case held-out NLI parity evaluation (`reports/metrics/nli_parity_report.json`): NLI-enabled caught 13 contradictions (`3` additional escalation shifts from `APPROVE` -> `MANUAL_REVIEW`, `0` false approvals) vs 9 heuristic contradictions.
