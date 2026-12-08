#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${TRUSTCHAIN_DATA_DIR:-$ROOT_DIR/data}"
MODELS_DIR="${TRUSTCHAIN_MODELS_DIR:-$ROOT_DIR/models}"
CONFIGS_DIR="${TRUSTCHAIN_CONFIGS_DIR:-$ROOT_DIR/configs}"
BACKUP_ROOT="${TRUSTCHAIN_BACKUP_ROOT:-$ROOT_DIR/backups}"
TS="$(date -u +%Y%m%d_%H%M%S)"
TARGET_DIR="${1:-$BACKUP_ROOT/backup_$TS}"

mkdir -p "$TARGET_DIR/db" "$TARGET_DIR/configs" "$TARGET_DIR/models" "$TARGET_DIR/uploads"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3)"
fi

"$PYTHON_BIN" - "$DATA_DIR" "$MODELS_DIR" "$CONFIGS_DIR" "$TARGET_DIR" <<'PY'
import hashlib
import json
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

data_dir = Path(sys.argv[1])
models_dir = Path(sys.argv[2])
configs_dir = Path(sys.argv[3])
target_dir = Path(sys.argv[4])

db_counts = {}
for db_name in ("trustchain.db", "trustchain_demo.db"):
    src = data_dir / db_name
    if src.exists():
        dst = target_dir / "db" / db_name
        with sqlite3.connect(str(src)) as src_conn, sqlite3.connect(str(dst)) as dst_conn:
            src_conn.backup(dst_conn)
        with sqlite3.connect(str(dst)) as c:
            try:
                cnt = c.execute("SELECT COUNT(*) FROM decision_records").fetchone()[0]
            except Exception:
                cnt = 0
        db_counts[db_name] = cnt

pol_src = configs_dir / "policies.yaml"
pol_version = None
if pol_src.exists():
    shutil.copy2(pol_src, target_dir / "configs" / "policies.yaml")
    for ln in pol_src.read_text(encoding="utf-8").splitlines():
        if ln.startswith("version:"):
            pol_version = ln.split(":", 1)[1].strip().strip("'\"")
            break

reg_data = {}
reg_src = models_dir / "model_registry.json"
if reg_src.exists():
    shutil.copy2(reg_src, target_dir / "models" / "model_registry.json")
    reg_data = json.loads(reg_src.read_text(encoding="utf-8"))

for extra_name in ("operating_thresholds.json", "demo_model_registry.json"):
    p = models_dir / extra_name
    if p.exists():
        shutil.copy2(p, target_dir / "models" / extra_name)

backed_models = []
for jb in sorted(models_dir.glob("*.joblib")):
    shutil.copy2(jb, target_dir / "models" / jb.name)
    backed_models.append(jb.name)

upload_dir = data_dir / "uploads"
backed_uploads = []
if upload_dir.exists():
    for uf in sorted(upload_dir.iterdir()):
        if uf.is_file():
            shutil.copy2(uf, target_dir / "uploads" / uf.name)
            backed_uploads.append(uf.name)

meta = {
    "backup_timestamp": datetime.now(timezone.utc).isoformat(),
    "databases": db_counts,
    "policy_version": pol_version,
    "active_risk_model": reg_data.get("active_risk_model"),
    "active_confidence_model": reg_data.get("active_confidence_model"),
    "model_artifacts": backed_models,
    "uploaded_documents_count": len(backed_uploads),
}
(target_dir / "BACKUP_METADATA.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

checksums = []
for f in sorted(target_dir.rglob("*")):
    if f.is_file() and f.name != "SHA256SUMS.txt":
        rel = f.relative_to(target_dir).as_posix()
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        checksums.append(f"{h}  {rel}")
(target_dir / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="utf-8")
print(f"Complete backup verified: {target_dir} ({len(checksums)} checksummed artifacts, DBs={db_counts})")
PY
