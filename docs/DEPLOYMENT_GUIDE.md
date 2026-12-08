# TrustChain AI — Deployment Guide

## 1. Local Setup
```bash
bash scripts/setup.sh
```
This initializes `.venv`, installs `requirements.txt`, verifies `pip check`, builds `frontend/dist`, and runs `scripts/check_environment.py`.

## 2. Running Locally (Development & Demo)
- **Development Mode (Vite HMR + FastAPI):**
  ```bash
  bash scripts/start_dev.sh
  ```
- **Single-Origin Demo Mode (`LOCAL_DEMO_MODE=true`, built UI on `:8000`):**
  ```bash
  bash scripts/start_demo.sh
  ```

## 3. Production-Oriented Local Deployment
Production builds serve the compiled static React SPA directly from FastAPI (`frontend/dist`) and enforce RBAC authentication unconditionally (`APP_ENV=production`, `AUTH_REQUIRED=true`, `LOCAL_DEMO_MODE=false`):
```bash
export AUTH_SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export ADMIN_BOOTSTRAP_USER="sec_admin"
export ADMIN_BOOTSTRAP_PASSWORD="YourStrongPassword!23"
bash scripts/start_production.sh
```
Verify readiness at `GET /health/ready` (`200 OK` when DBs, artifact SHA-256 checksums, YAML policies, and upload directory pass).

## 4. Container Deployment (`Dockerfile` & `docker-compose.yml`)
A multi-stage `Dockerfile` (non-root `trustchain` user, production `frontend/dist` build, `/health/ready` `HEALTHCHECK`) and `docker-compose.yml` are included:
```bash
export AUTH_SECRET_KEY="$(openssl rand -hex 32)"
docker compose up --build -d
```
*Note: Container runtime execution was not verified on this build machine because Docker is not installed on the local Apple Silicon host (`docker: command not found`).*
