#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OFFLINE_MODE="${TRUSTCHAIN_OFFLINE:-0}"
for arg in "$@"; do
  if [ "$arg" = "--offline" ]; then
    OFFLINE_MODE="1"
  fi
done

# 1. Validate Python (>= 3.12) & Node (>= 18)
PY_SYS="$(command -v python3 || true)"
if [ -z "$PY_SYS" ]; then
  echo "Error: python3 not found. Python 3.12+ is required." >&2
  exit 1
fi
"$PY_SYS" -c "import sys; assert sys.version_info >= (3, 12), f'Python 3.12+ required, found {sys.version}'"

NODE_BIN="$(command -v node || true)"
if [ -z "$NODE_BIN" ]; then
  echo "Error: node not found. Node.js 18+ is required to build the frontend." >&2
  exit 1
fi
node -e "const maj=parseInt(process.versions.node.split('.')[0],10); if (maj < 18) { console.error('Node 18+ required, found', process.versions.node); process.exit(1); }"

# 2. Virtualenv & Pinned Python Dependencies
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "Creating Python virtual environment in .venv..."
  "$PY_SYS" -m venv "$ROOT_DIR/.venv"
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
fi

if [ "$OFFLINE_MODE" != "1" ]; then
  echo "Installing pinned Python dependencies from requirements-full.txt..."
  "$PYTHON_BIN" -m pip install --upgrade pip >/dev/null
  "$PYTHON_BIN" -m pip install -r requirements-full.txt >/dev/null
fi
"$PYTHON_BIN" -m pip check

# 3. Frontend Lockfile Build
if [ -d "$ROOT_DIR/frontend" ]; then
  echo "Building production frontend from package-lock.json..."
  if [ "$OFFLINE_MODE" = "1" ] && [ -d "$ROOT_DIR/frontend/node_modules" ]; then
    (cd "$ROOT_DIR/frontend" && npm run build)
  else
    (cd "$ROOT_DIR/frontend" && npm ci --silent && npm run build)
  fi
fi

# 4. Provision & Verify Required Models (skip optional benchmark datasets)
if [ "$OFFLINE_MODE" = "1" ]; then
  echo "Verifying ML artifacts & DeBERTa NLI cache in strict offline mode..."
  "$PYTHON_BIN" scripts/download_models_and_datasets.py --offline-verify-only
else
  echo "Provisioning & verifying pinned DeBERTa NLI model (--models-only)..."
  "$PYTHON_BIN" scripts/download_models_and_datasets.py --models-only
fi

# 5. Final Full-AI vs Degraded Check
"$PYTHON_BIN" scripts/check_environment.py
echo "Clean setup completed successfully."
