# TrustChain AI — REST API Reference

Base URL: `http://127.0.0.1:8000` (and `/api` prefix for single-origin production SPA builds)

## Authentication & RBAC Endpoints

| Method | Endpoint | Auth / Role | Description |
|---|---|---|---|
| `POST` | `/auth/login` | Public | Verify PBKDF2-HMAC-SHA256 credentials and issue Bearer token + `tc_session` HttpOnly cookie |
| `POST` | `/auth/logout` | Any authenticated | Revoke current `jti` token and clear `tc_session` cookie |
| `GET` | `/auth/me` | Public / Optional | Return authentication status, `auth_enforced`, `local_demo_mode`, and user object |
| `POST` | `/auth/demo-role` | `LOCAL_DEMO_MODE=true` (non-prod only) | Switch demo persona (`analyst`, `auditor`, `admin`); returns `403` in `APP_ENV=production` |
| `GET` | `/auth/users` | `admin` | List provisioned user accounts |
| `POST` | `/auth/users` | `admin` | Create new salted PBKDF2 user (`analyst`, `auditor`, `admin`) |

## Health & Operational Telemetry

| Method | Endpoint | Auth / Role | Description |
|---|---|---|---|
| `GET` | `/health` | Public | Basic runtime configuration, NLI status, and environment flags |
| `GET` | `/health/live` | Public | Fast process liveness probe |
| `GET` | `/health/ready` | Public | Deep readiness probe (live + demo DB `SELECT 1`, model artifact SHA-256 + schema, YAML rules, upload dir; `503` on failure) |
| `GET` | `/monitoring` | `analyst`, `auditor`, `admin` | Latency percentiles (`avg`, `p95`), NLI fallback rate, self-audit override rate, model integrity, guarded drift status (`min_samples_required=30`) |

## Document Ingestion & Decision Evaluation

| Method | Endpoint | Auth / Role | Description |
|---|---|---|---|
| `POST` | `/documents/upload` | `analyst`, `admin` | Upload single document (`.pdf`, `.txt`, `.json`, `.csv`); detects prompt injections and scanned image-only PDFs (`UNSUPPORTED_FORMAT`); returns `400` on malformed JSON/PDF or empty/disallowed types |
| `POST` | `/documents/upload-bundle` | `analyst`, `admin` | Upload multi-document procurement bundle (`invoice`, `purchase_order`, `delivery_receipt`, `inspection_report`, `vendor_record`, `approval`), preserving cross-document conflicts |
| `GET` | `/cases` | `analyst`, `auditor`, `admin` | List benchmark/demo scenarios |
| `GET` | `/cases/{case_id}` | `analyst`, `auditor`, `admin` | Retrieve full `CaseBundle` by ID |
| `POST` | `/decisions/evaluate` | `analyst`, `admin` | Run 8-stage pipeline (`DecisionAuditRecord`). Authoritative workspace routing sends `DEMO-*`, synthetic, `overrides` (`simulation`), and `inject_fault_mode` (`fault_injection`) strictly to `demo_db`; `persist` defaults `false` for simulations; returns `503` if model artifacts fail checksum/schema verification; returns `403` for fault injection in `production` |

## Audit Trail, Graphs & Exports

| Method | Endpoint | Auth / Role | Description |
|---|---|---|---|
| `GET` | `/decisions` | `analyst`, `auditor`, `admin` | List decisions filtered by `workspace_type` (`all`, `live`, `demo`, `simulation`, `fault_injection`) and `final_decision` |
| `GET` | `/decisions/{decision_id}` | `analyst`, `auditor`, `admin` | Full `DecisionAuditRecord` |
| `GET` | `/decisions/{decision_id}/evidence` | `analyst`, `auditor`, `admin` | Evidence objects, contradictions, missing info |
| `GET` | `/decisions/{decision_id}/graph` | `analyst`, `auditor`, `admin` | Hierarchical Dagre provenance graph (`nodes`, `edges`, `stats`) |
| `GET` | `/decisions/{decision_id}/audit` | `analyst`, `auditor`, `admin` | Self-audit findings & SHA-256 chain hashes |
| `GET` | `/decisions/{decision_id}/export?format=json\|report` | `analyst`, `auditor`, `admin` | Download immutable JSON record or formatted text report |
| `POST` | `/audit/verify` | `auditor`, `admin` | Verify live + demo SHA-256 chains, provenance hashes, and disk upload hashes |

## Governance, Feedback & Benchmarks

| Method | Endpoint | Auth / Role | Description |
|---|---|---|---|
| `GET` | `/metrics` | `analyst`, `auditor`, `admin` | Aggregate KPI metrics (`total_decisions`, `unique_cases_count`, distributions) |
| `POST` | `/decisions/{decision_id}/feedback` | `auditor`, `admin` | Submit post-decision outcome feedback (`409` on duplicate) |
| `GET` | `/feedback` | `analyst`, `auditor`, `admin` | List feedback with originating `workspace_type` |
| `POST` | `/models/recalibrate` | `admin` | Controlled live recalibration over eligible live feedback only (requires `MIN_RECALIBRATION_FEEDBACK_SAMPLES=25`) |
| `POST` | `/feedback/demo-batch` | `admin` (non-prod only) | Isolated demo recalibration; `403` in `production` |
| `POST` | `/workspace/reset-demo` | `admin` (non-prod only) | Reset isolated `trustchain_demo.db`; `403` in `production` |
| `GET` | `/policies` | `analyst`, `auditor`, `admin` | Fetch versioned YAML compliance rules |
| `PUT` | `/policies/{policy_id}` | `admin` | Update rule with bounds validation (`400` on negative threshold or out-of-range ratio) |
| `GET` | `/models/versions` | `analyst`, `auditor`, `admin` | Return `models/model_registry.json` |
| `GET` | `/experiments/results` | `analyst`, `auditor`, `admin` | Scientific evaluation & ablation JSON reports |
