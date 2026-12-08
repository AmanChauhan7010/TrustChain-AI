#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export APP_ENV=development
export AUTH_REQUIRED=false
export LOCAL_DEMO_MODE=true
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [ ! -f "$ROOT_DIR/frontend/dist/index.html" ]; then
  (cd "$ROOT_DIR/frontend" && npm run build)
fi

PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="$(command -v python3)"

PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
echo "Starting TrustChain AI DEMO server on http://$HOST:$PORT (LOCAL_DEMO_MODE=true)..."
exec "$PYTHON_BIN" -m uvicorn backend.app.main:app --host "$HOST" --port "$PORT"
