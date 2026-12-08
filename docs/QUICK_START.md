# TrustChain AI — Quick Start Guide

**Verified Environment:** Python `3.12.12` (Apple Silicon M4 `arm64` / Linux) + Node.js `v20+` (`v26.0.0` verified).

## 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cd frontend && npm install && cd ..
```

## 2. Download / Verify Offline Models & Datasets
```bash
# Download once (online):
.venv/bin/python scripts/download_models_and_datasets.py

# Verify strictly offline readiness:
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 .venv/bin/python scripts/download_models_and_datasets.py --offline-verify-only
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 .venv/bin/python scripts/check_environment.py
```

## 3. Start Backend & Frontend (2 Terminals)
**Terminal 1 — FastAPI Backend (`http://localhost:8000`):**
```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 \
  .venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React SaaS Frontend (`http://localhost:5173`):**
```bash
cd frontend && npm run dev
```

## 4. Run Tests & Reproducible Benchmarks
```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 .venv/bin/pytest -q backend/tests/
```
