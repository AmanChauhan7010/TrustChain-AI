# TrustChain AI — Operations & Maintenance Guide

## 1. Health & Readiness Monitoring
- **Liveness:** `GET /health/live` -> `{"status": "alive"}`
- **Readiness:** `GET /health/ready` -> verifies SQLite live/demo connectivity, SHA-256 checksums & feature schemas for `risk_model_v1.joblib` and `confidence_model_v1.joblib`, YAML policy load count, and `data/uploads/`. Returns `503` if degraded.
- **Operational Telemetry:** `GET /monitoring` -> exposes live & demo decision counts, `avg_latency_ms`, `p95_latency_ms`, NLI fallback rate, self-audit override rate, model artifact integrity status, and guarded drift detection (requires `>= 30` live decisions before raising shift warnings).

## 2. SQLite Concurrency & Hash-Chain Safety
- Both `data/trustchain.db` (live) and `data/trustchain_demo.db` (demo/simulation/fault-injection) configure `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, `PRAGMA busy_timeout=5000`, and `PRAGMA foreign_keys=ON`.
- `AuditRepository.persist_chained_decision` serializes `previous_record_hash` reads, `record_hash` computation, and row insertion inside a per-database mutex + SQLite `BEGIN IMMEDIATE` transaction.

## 3. Backup & Restore Procedures
- **Create WAL-safe online backup with SHA-256 manifest:**
  ```bash
  bash scripts/backup.sh
  ```
- **Verify checksums and restore:**
  ```bash
  bash scripts/restore.sh backups/backup_YYYYMMDD_HHMMSS
  ```

## 4. Audit Verification & Recalibration
- Run `POST /audit/verify` (role: `auditor` or `admin`) periodically to verify SHA-256 chain integrity, evidence provenance hashes, and disk SHA-256 digests of uploaded documents.
- `POST /models/recalibrate` (role: `admin`) strictly ingests eligible `live`, non-simulation, non-fault-injection feedback (`>= 25` samples) and promotes updates only when all 5 validation safety gates pass.
