# 🛡️ TrustChain AI — Self-Auditing Decision Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![SQLite](https://img.shields.io/badge/SQLite-WAL-07405E?style=for-the-badge&logo=sqlite&logoColor=white)
![Transformers](https://img.shields.io/badge/DeBERTa--v3-NLI-yellow?style=for-the-badge)


**TrustChain AI** is a self-auditing enterprise decision intelligence platform built for invoice verification and three-way procurement matching (Invoice vs. Purchase Order vs. Goods Receipt). Instead of outputting an opaque verdict, every decision produces a verifiable technical audit trail backed by per-field ERP authentication, transformer-based contradiction detection, YAML policy rules, calibrated ML risk/confidence scoring with SHAP, and an independent self-auditor.

The platform ships with a full-stack **FastAPI + SQLite WAL** backend and an **8-page React TypeScript SaaS dashboard** featuring an interactive Dagre Evidence Explorer, sandbox What-If analysis, and strict Role-Based Access Control (RBAC).

---

## ✨ Key Features

*   **📦 Real-World Procurement Intelligence (`BPI Challenge 2019`)**:
    *   Trained and evaluated on **251,734 SAP ERP purchase-order traces** (**1,595,923** events across **1,975** vendors) under strictly leak-free Purchasing-Document-grouped chronological splits.
    *   Separates environments cleanly into **Real-World BPI 2019**, **Synthetic Testing Sandbox**, and **User-Submitted Live Data**.
*   **🔐 Field-Level ERP Verification & Anti-Bypass**:
    *   Strips client-supplied verification flags and authenticates Vendor, PO, Delivery, and Approval fields individually via `TrustedERPLedger`.
    *   Missing evidence remains `UNVERIFIED` / `UNKNOWN` and routes cleanly to `MANUAL_REVIEW`.
*   **🧠 Hybrid Contradiction Detection (`Rules + NLI`)**: Combines deterministic cross-document checks with `cross-encoder/nli-deberta-v3-xsmall` (pinned commit `a150876415327c80daeff35ca6f68f5ed8cf5c24`) to flag semantic discrepancies in delivery and inspection notes.
*   **📊 Calibrated ML + Independent Self-Auditor**:
    *   `risk-v3.0.0-bpi2019` (39-feature **XGBoost + Isotonic Calibration + SHAP**) paired with `conf-v3.0.0-bpi2019` meta-confidence calibration and SHA-256 `.joblib` integrity checks (`503` on tamper).
    *   12-check `IndependentSelfAuditor` inspects provenance hashes, conflicts, and policy blocks before finalizing any automated approval.
*   **💎 Enterprise SaaS UI (`8` Pages)**:
    *   Interactive **Dagre Evidence Explorer** (`Decision Path`, `Conflicts & Risks`, `Policy Dependencies`, `Full Graph`).
    *   **Audit Center** (SHA-256 live & demo hash-chain verification), **Policy Rules** editor, **What-If Simulator**, and **Outcome Feedback** recalibration gates.

---

## 🏗️ System Architecture

TrustChain AI follows a modular, layered verification pipeline with physically separated live and demo SQLite WAL audit chains.

```mermaid
flowchart TD
    A["Invoice, PO, GRN & Vendor Bundle"]
    B["Per-Field ERP Verification"]
    C{"Hybrid Contradictions: Rules + DeBERTa NLI"}
    D["YAML Policies + Calibrated Risk & Confidence ML"]
    E{"12-Check Independent Self-Auditor"}
    F[("Isolated SQLite WAL Hash Chains")]
    G["FastAPI & React Evidence Explorer UI"]

    A -->|Ingestion & Hygiene| B
    B -->|Evidence Extraction| C
    C -->|Feature & Policy Vectors| D
    D -->|Provisional Decision| E
    E -->|Audit Passed / Escalated| F
    E -->|Lineage & Verdict| G

    classDef input fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef process fill:#E0E7FF,stroke:#4F46E5,color:#312E81
    classDef decision fill:#FEF3C7,stroke:#D97706,color:#78350F
    classDef output fill:#DCFCE7,stroke:#16A34A,color:#14532D

    class A input
    class B,D process
    class C,E decision
    class F,G output
```

### Directory Structure
```text
TrustChain-AI/
├── backend/
│   ├── app/
│   │   ├── api/            # REST routes (dual /api mount)
│   │   ├── core/           # Config, pinned NLI revision, PBKDF2/HMAC RBAC
│   │   ├── database/       # Dual SQLite WAL engines (live + demo)
│   │   ├── ml/             # Model training & calibration pipeline
│   │   └── services/       # Verification, evidence, NLI, policies, auditor, graph, feedback
│   └── tests/              # 72 automated pytest integration & security tests
├── configs/                # Declarative YAML procurement rules (policies.yaml)
├── data/                   # Benchmark fixtures & synthetic ERP CSV tables
├── docs/                   # Architecture, API Reference, ML Methodology, Limitations
├── frontend/               # React TypeScript UI + Dagre Evidence Explorer
├── models/                 # Trained .joblib models, SHA-256 registry, thresholds
├── reports/                # Readiness, security, browser QA & metrics JSONs
└── scripts/                # Setup, tests, backup/restore & verification scripts
```

---

## 📊 Real-World Dataset & Benchmark Statistics

**Primary Real-World Dataset:** **BPI Challenge 2019** (Boudewijn van Dongen, Eindhoven University of Technology · DOI: [`10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1`](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1) · License: **CC BY 4.0**). Target models **post-invoice-receipt SAP procurement non-compliance / reconciliation risk** (no synthetic fraud labels claimed).

| Metric | Value | Details |
| :--- | :--- | :--- |
| **BPI 2019 Corpus** | **251,734 Traces** | **1,595,923** SAP events · **76,349** POs · **1,975** vendors (`211,379` invoiced) |
| **Untouched Test Split** | **20,044 Cases** | Chronological `2018-09` tail across **6,055** non-overlapping POs |
| **Selected Risk Model** | `XGBoost + Isotonic` | `PR-AUC 0.6525` · `ROC-AUC 0.8642` · `Brier 0.0236` · `ECE 0.0027` |
| **Selective Accuracy** | **98.18%** | `89.77%` automation coverage · `0.11%` false reject (`29.62%` vs `44.42%` ML-only FA) |
| **Confidence Calibration** | `conf-v3.0.0-bpi2019` | Test `Brier 0.0172` · `ECE 0.0029` (validation-selected `tau_conf=0.86`) |
| **Self-Auditor Recall** | **100%** | `0` unsafe approvals leaked across `220` fault-injection cases |
| **NLI Model** | `DeBERTa-v3-xsmall` | Pinned offline HuggingFace revision (`a1508764...`) |
| **Backend Verification** | **78 / 78** | All automated `pytest` tests passing · `0` leaked POs across splits |

### Reproducing Real-World Data & Training Pipeline
```bash
# 1. Download official BPI Challenge 2019 XES (~695 MB, CC BY 4.0) with retry/resume & MD5 check
python scripts/download_bpi2019.py

# 2. Stream XES -> compressed Parquet tables & run EDA (~14s)
python scripts/process_bpi2019.py

# 3. Engineer leak-free pre-IR features & Purchasing-Document-grouped chronological splits (~4s)
python scripts/build_bpi2019_features.py

# 4. Retrain Logistic Regression / Random Forest / XGBoost + Confidence Calibrator (~8s)
python backend/app/ml/train_bpi2019_models.py
```

---

## 🚀 Getting Started

### Prerequisites
- Python **3.12+**
- Node.js **18+** and `npm`

### Installation

1.  **Clone the Repository**
    ```bash
    git clone <your-repository-url>
    cd TrustChain-AI
    ```

2.  **Run Automated Setup** *(creates `.venv`, installs dependencies, builds `frontend/dist`, provisions pinned NLI model)*
    ```bash
    bash scripts/setup.sh

    # Or verify strictly offline using existing cache & dependencies:
    bash scripts/setup.sh --offline
    ```

---

## 🚀 Run the Application

### Option 1: Single-Origin Demo Mode
```bash
# Serves built UI + FastAPI API with interactive demo sandbox at http://127.0.0.1:8000
bash scripts/start_demo.sh

# Swagger API Docs:
http://127.0.0.1:8000/docs
```

### Option 2: Production Mode *(Strict RBAC & Demo Lockout)*
```bash
export AUTH_SECRET_KEY="replace-with-random-32-byte-secret"
export ADMIN_BOOTSTRAP_USER="admin"
export ADMIN_BOOTSTRAP_PASSWORD="StrongAdminPassword123!"
bash scripts/start_production.sh
```

### Option 3: Development Split Mode
```bash
make backend   # FastAPI server at http://127.0.0.1:8000
make frontend  # Vite dev server at http://localhost:5173
```

---

## 🛠️ Usage Guide

### 1. Run Verification & Browser QA Suites
```bash
# Runs environment check, 72/72 pytest suite, frontend build, and pip check:
bash scripts/run_all_tests.sh

# Runs headless Chrome E2E workflow & RBAC verification:
node scripts/browser_qa.mjs
```

### 2. Online WAL Backup & Checksum-Verified Restore
```bash
# Create backup (live + demo DBs, policies, ML artifacts, uploads + SHA256SUMS.txt):
bash scripts/backup.sh backups/snapshot_01

# Verify SHA-256 checksums and restore cleanly:
bash scripts/restore.sh backups/snapshot_01 --yes
```

### 3. Docker Deployment *(Unverified Locally)*
```bash
AUTH_SECRET_KEY="replace-with-random-32-byte-secret" \
ADMIN_BOOTSTRAP_USER="admin" \
ADMIN_BOOTSTRAP_PASSWORD="StrongAdminPassword123!" \
docker compose up --build
```

---

## 📚 Documentation

- **Architecture & Design:** [Architecture](docs/ARCHITECTURE.md) · [ML Methodology](docs/ML_METHODOLOGY.md) · [API Reference](docs/API_REFERENCE.md) · [Known Limitations](docs/KNOWN_LIMITATIONS.md)
- **Operations & Governance:** [Deployment Guide](docs/DEPLOYMENT_GUIDE.md) · [Security Model](docs/SECURITY_MODEL.md) · [Operations Guide](docs/OPERATIONS_GUIDE.md) · [Release Manifest](reports/RELEASE_MANIFEST.json)
