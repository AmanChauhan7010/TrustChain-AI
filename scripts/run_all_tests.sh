#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="$(command -v python3)"

echo "1/4 Environment readiness check..."
"$PYTHON_BIN" scripts/check_environment.py

echo "2/4 Backend test suite..."
"$PYTHON_BIN" -m pytest -q backend/tests/

echo "3/4 Frontend TypeScript & Vite production build..."
(cd "$ROOT_DIR/frontend" && npm run build)

echo "4/4 pip dependency integrity check..."
"$PYTHON_BIN" -m pip check

echo "All checks passed cleanly."
