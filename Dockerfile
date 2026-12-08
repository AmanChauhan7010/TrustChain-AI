FROM node:22-alpine AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
WORKDIR /app

ARG BUILD_PROVISION_NLI=false
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    AUTH_REQUIRED=true \
    LOCAL_DEMO_MODE=false \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY requirements.txt requirements-full.txt ./
RUN pip install --no-cache-dir -r requirements-full.txt

COPY backend ./backend
COPY configs ./configs
COPY data ./data
COPY models ./models
COPY reports ./reports
COPY scripts ./scripts
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

RUN useradd --create-home --shell /bin/bash trustchain && \
    mkdir -p /app/data /app/data/uploads /app/backups /app/.cache/huggingface && \
    chown -R trustchain:trustchain /app

# Optional build-time pinned NLI model provisioning (when BUILD_PROVISION_NLI=true)
RUN if [ "$BUILD_PROVISION_NLI" = "true" ]; then \
      HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python scripts/download_models_and_datasets.py --models-only; \
    fi

USER trustchain

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live').read()" || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
