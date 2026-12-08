#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ -z "${AUTH_SECRET_KEY:-}" ] || [ "${#AUTH_SECRET_KEY}" -lt 24 ]; then
  echo "Error: export a strong AUTH_SECRET_KEY (at least 24 chars, non-placeholder) before starting in production." >&2
  exit 1
fi

export APP_ENV=production
export AUTH_REQUIRED=true
export LOCAL_DEMO_MODE=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [ ! -f "$ROOT_DIR/frontend/dist/index.html" ]; then
  echo "Building production frontend assets..."
  (cd "$ROOT_DIR/frontend" && npm run build)
fi

PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="$(command -v python3)"

PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
echo "Starting TrustChain AI PRODUCTION server on http://$HOST:$PORT (AUTH_REQUIRED=true, single-origin static SPA)..."
exec "$PYTHON_BIN" -m uvicorn backend.app.main:app --host "$HOST" --port "$PORT"
