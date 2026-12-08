#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <backup_directory> [--target-root <dir>] [--yes]" >&2
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKUP_DIR="$1"
shift

TARGET_ROOT="${TRUSTCHAIN_RESTORE_ROOT:-$ROOT_DIR}"
AUTO_YES="0"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --target-root)
      TARGET_ROOT="$2"
      shift 2
      ;;
    --yes|-y)
      AUTO_YES="1"
      shift
      ;;
    *)
      # Support positional second arg as target_data_dir/target_root cleanly
      if [ -z "${POSITIONAL_TARGET:-}" ]; then
        TARGET_ROOT="$1"
        POSITIONAL_TARGET="1"
        shift
      else
        echo "Unknown argument: $1" >&2
        exit 2
      fi
      ;;
  esac
done

if [ ! -d "$BACKUP_DIR" ] || [ ! -f "$BACKUP_DIR/SHA256SUMS.txt" ] || [ ! -f "$BACKUP_DIR/BACKUP_METADATA.json" ]; then
  echo "Error: invalid or incomplete backup directory '$BACKUP_DIR'." >&2
  exit 1
fi

# Prevent restoring over an active running database
if command -v lsof >/dev/null 2>&1; then
  for dbf in "$TARGET_ROOT/data/trustchain.db" "$TARGET_ROOT/data/trustchain_demo.db"; do
    if [ -f "$dbf" ] && lsof -t "$dbf" >/dev/null 2>&1; then
      echo "Error: active process holds an open handle on '$dbf'. Stop the running server before restoring." >&2
      exit 1
    fi
  done
fi

# Require explicit confirmation if existing databases or policies are present
if [ "$AUTO_YES" != "1" ]; then
  if [ -f "$TARGET_ROOT/data/trustchain.db" ] || [ -f "$TARGET_ROOT/data/trustchain_demo.db" ]; then
    echo "Refusing to overwrite existing database in '$TARGET_ROOT/data' without '--yes' confirmation." >&2
    exit 1
  fi
fi

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3)"
fi

"$PYTHON_BIN" - "$ROOT_DIR" "$BACKUP_DIR" "$TARGET_ROOT" <<'PY'
import hashlib
import json
import shutil
import sqlite3
import sys
from pathlib import Path

code_root = Path(sys.argv[1])
backup_dir = Path(sys.argv[2])
target_root = Path(sys.argv[3]).resolve()

if str(code_root) not in sys.path:
    sys.path.insert(0, str(code_root))

# 1. Verify EVERY SHA-256 checksum inside backup BEFORE touching target directory
sums_file = backup_dir / "SHA256SUMS.txt"
expected_map = {}
for line in sums_file.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    expected, rel = line.split("  ", 1)
    fp = (backup_dir / rel).resolve()
    if not fp.exists() or backup_dir.resolve() not in fp.parents:
        raise SystemExit(f"Missing or invalid backup path '{rel}'")
    actual = hashlib.sha256(fp.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"Checksum mismatch for '{rel}': expected {expected}, got {actual}")
    expected_map[rel] = expected

# 2. Restore databases cleanly via sqlite3 backup API & strip stale WAL/SHM sidecars
data_dir = target_root / "data"
uploads_dir = data_dir / "uploads"
configs_dir = target_root / "configs"
models_dir = target_root / "models"
for d in (data_dir, uploads_dir, configs_dir, models_dir):
    d.mkdir(parents=True, exist_ok=True)

for db_name in ("trustchain.db", "trustchain_demo.db"):
    src = backup_dir / "db" / db_name
    if src.exists():
        dst = data_dir / db_name
        for suf in ("-wal", "-shm"):
            sc = Path(str(dst) + suf)
            if sc.exists():
                sc.unlink()
        with sqlite3.connect(str(src)) as src_conn, sqlite3.connect(str(dst)) as dst_conn:
            src_conn.backup(dst_conn)

# 3. Restore policies, model registry, thresholds, and active model artifacts
pol_src = backup_dir / "configs" / "policies.yaml"
if pol_src.exists():
    shutil.copy2(pol_src, configs_dir / "policies.yaml")

b_models = backup_dir / "models"
if b_models.exists():
    for f in b_models.iterdir():
        if f.is_file():
            shutil.copy2(f, models_dir / f.name)

# 4. Restore uploaded source documents
b_uploads = backup_dir / "uploads"
if b_uploads.exists():
    for f in b_uploads.iterdir():
        if f.is_file():
            shutil.copy2(f, uploads_dir / f.name)

# 5. Post-restore verification: model checksums + audit hash chains + uploaded doc hashes
reg_path = models_dir / "model_registry.json"
if reg_path.exists():
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    for fname, exp_sha in (reg.get("artifact_checksums") or {}).items():
        mp = models_dir / fname
        if not mp.exists() or hashlib.sha256(mp.read_bytes()).hexdigest() != exp_sha:
            raise SystemExit(f"Post-restore model checksum verification failed for '{fname}'")

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from backend.app.core.config import get_settings
from backend.app.services.audit.repository import AuditRepository

settings = get_settings()
orig_upload = settings.UPLOAD_DIR
settings.UPLOAD_DIR = uploads_dir
try:
    repo = AuditRepository()
    live_db_path = data_dir / "trustchain.db"
    demo_db_path = data_dir / "trustchain_demo.db"
    live_eng = create_engine(f"sqlite:///{live_db_path}") if live_db_path.exists() else None
    demo_eng = create_engine(f"sqlite:///{demo_db_path}") if demo_db_path.exists() else None
    if live_eng is not None:
        SLive = sessionmaker(bind=live_eng)
        SDemo = sessionmaker(bind=demo_eng) if demo_eng is not None else None
        s_live = SLive()
        s_demo = SDemo() if SDemo is not None else None
        try:
            integrity = repo.verify_integrity(s_live, demo_db=s_demo)
            if not integrity.chain_valid:
                raise SystemExit(f"Post-restore audit chain verification failed: {integrity.corrupted_records}")
        finally:
            s_live.close()
            if s_demo is not None:
                s_demo.close()
finally:
    settings.UPLOAD_DIR = orig_upload

print(f"Complete restore + post-restore audit/model integrity verified in {target_root}")
PY
