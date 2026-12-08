# 🛡️ TrustChain AI — Self-Auditing Decision Intelligence Engine

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![SQLite](https://img.shields.io/badge/SQLite-WAL-07405E?style=for-the-badge&logo=sqlite&logoColor=white)
![Transformers](https://img.shields.io/badge/DeBERTa--v3-NLI-yellow?style=for-the-badge)


**TrustChain AI** is a self-auditing enterprise decision intelligence platform built for invoice verification and three-way procurement matching (Invoice vs. Purchase Order vs. Goods Receipt). Instead of outputting an opaque verdict, every decision produces a verifiable technical audit trail backed by per-field ERP authentication, transformer-based contradiction detection, YAML policy rules, calibrated ML risk/confidence scoring with SHAP, and an independent self-auditor.

The platform ships with a full-stack **FastAPI + SQLite WAL** backend and an **8-page React TypeScript SaaS dashboard** featuring an interactive Dagre Evidence Explorer, sandbox What-If analysis, and strict Role-Based Access Control (RBAC).

---

## ✨ Key Features

*   **🔐 Field-Level ERP Verification & Anti-Bypass**:
    *   Strips client-supplied verification flags and authenticates Vendor, PO, Delivery, and Approval fields individually via `TrustedERPLedger`.
    *   Missing evidence remains `UNVERIFIED` / `UNKNOWN` and routes cleanly to `MANUAL_REVIEW`.
*   **🧠 Hybrid Contradiction Detection (`Rules + NLI`)**: Combines deterministic cross-document checks with `cross-encoder/nli-deberta-v3-xsmall` (pinned commit `a150876415327c80daeff35ca6f68f5ed8cf5c24`) to flag semantic discrepancies in delivery and inspection notes.
*   **📊 Calibrated ML + Independent Self-Auditor**:
    *   `risk-v2.0.0` (28-feature calibrated classifier + SHAP) paired with `conf-v2.0.0` meta-confidence calibration and SHA-256 `.joblib` integrity checks (`503` on tamper).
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
spectoV/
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

## 📊 Data & Benchmark Statistics

| Metric | Value | Details |
| :--- | :--- | :--- |
| **Synthetic Catalog** | **10,000** | Invoices across **400** vendors & **9,895** POs (`synthetic_enterprise_v2.0`) |
| **Policy Rules** | **16** | Declarative compliance checks (`POL-001`..`POL-016`) in `policies.yaml` |
| **Automation Coverage** | **78.50%** | `94.69%` selective accuracy · `0.0%` policy violations (`seed=202612`) |
| **False Approval Rate** | **12.50%** | Per invalid invoice (`1.90%` per approved) vs. `21.88%` ML-Only baseline |
| **Self-Auditor Recall** | **100%** | `0` unsafe approvals leaked across `220` fault-injection cases |
| **NLI Model** | `DeBERTa-v3-xsmall` | Pinned offline HuggingFace revision (`a1508764...`) |
| **Backend Verification** | **72 / 72** | All automated `pytest` tests passing · `0` prod `npm audit` vulnerabilities |

---

## 🚀 Getting Started

### Prerequisites
- Python **3.12+**
- Node.js **18+** and `npm`

### Installation

1.  **Clone the Repository**
    ```bash
    git clone <your-repository-url>
    cd spectoV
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
- **Release `v1.0.1` Audits:** [Production Readiness](reports/PRODUCTION_READINESS_REPORT.md) · [Final Test Results](reports/FINAL_TEST_RESULTS.md) · [Security Audit](reports/SECURITY_AUDIT.md) · [Browser QA Report](reports/BROWSER_TEST_REPORT.md)
