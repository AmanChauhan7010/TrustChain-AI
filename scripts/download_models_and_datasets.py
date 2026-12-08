"""Reproducible Pretrained Model & Optional External Dataset Acquisition + Verification Script.

Pins Hugging Face NLI model (cross-encoder/nli-deberta-v3-xsmall) to immutable commit
revision `a150876415327c80daeff35ca6f68f5ed8cf5c24`, verifies required cached model
files and ML artifacts offline, and keeps optional benchmark dataset downloads opt-in
(`--include-datasets`) so normal setup/startup never triggers external benchmark downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

NLI_MODEL_ID = "cross-encoder/nli-deberta-v3-xsmall"
NLI_REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_ml_artifacts() -> dict[str, object]:
    from backend.app.services.confidence.engine import _verify_and_load_confidence_bundle
    from backend.app.services.decision.risk_engine import _verify_and_load_risk_bundle

    try:
        _verify_and_load_risk_bundle()
        _verify_and_load_confidence_bundle()
        return {"ok": True, "error": None}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _snapshot_ready() -> bool:
    hf_hub = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
    snap = hf_hub / "models--cross-encoder--nli-deberta-v3-xsmall" / "snapshots" / NLI_REVISION
    return snap.exists() and (snap / "config.json").exists() and (snap / "model.safetensors").exists()


def verify_offline_cache() -> dict[str, object]:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    nli_ok = False
    nli_err = None
    verified_files: list[str] = []
    try:
        tok = AutoTokenizer.from_pretrained(NLI_MODEL_ID, revision=NLI_REVISION, local_files_only=True)
        mod = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_ID, revision=NLI_REVISION, local_files_only=True)
        nli_ok = tok is not None and mod is not None
        hf_hub = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
        snap = hf_hub / "models--cross-encoder--nli-deberta-v3-xsmall" / "snapshots" / NLI_REVISION
        if snap.exists():
            verified_files = sorted(p.name for p in snap.iterdir())
    except Exception as exc:
        nli_err = (
            f"Offline NLI cache unavailable ({exc}). Provision cleanly via "
            f"'python scripts/download_models_and_datasets.py --models-only' with internet access, "
            "or run with explicit degraded heuristic fallback awareness."
        )

    ml_status = verify_ml_artifacts()
    ext_dir = ROOT_DIR / "data" / "external"
    twm_path = ext_dir / "three_way_matching_test.json"

    return {
        "ml_artifacts": ml_status,
        "nli_model": {
            "id": NLI_MODEL_ID,
            "pinned_revision": NLI_REVISION,
            "offline_cache_ready": nli_ok,
            "verified_files": verified_files,
            "error": nli_err,
        },
        "optional_benchmarks": {
            "three_way_matching_test": {
                "exists": twm_path.exists(),
                "sha256": _sha256_file(twm_path),
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Provision and verify TrustChain AI models.")
    parser.add_argument(
        "--offline-verify-only",
        action="store_true",
        help="Verify local ML artifacts and HuggingFace NLI cache strictly offline without downloading.",
    )
    parser.add_argument(
        "--models-only",
        action="store_true",
        help="Provision only the pinned NLI model if missing from local cache (skip optional benchmark datasets).",
    )
    parser.add_argument(
        "--include-datasets",
        action="store_true",
        help="Also download optional external evaluation benchmark datasets.",
    )
    args = parser.parse_args()

    if not args.offline_verify_only:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        # Check disk snapshot BEFORE importing transformers offline so HF_HUB_OFFLINE isn't frozen in-process
        if not _snapshot_ready():
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            print(f"Provisioning {NLI_MODEL_ID} at pinned revision {NLI_REVISION}...")
            AutoTokenizer.from_pretrained(NLI_MODEL_ID, revision=NLI_REVISION)
            AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_ID, revision=NLI_REVISION)

        if args.include_datasets and not args.models_only:
            from scripts.acquire_public_datasets import acquire_all

            acquire_all()

    report = verify_offline_cache()
    print(json.dumps(report, indent=2))
    ok = bool(report["ml_artifacts"]["ok"]) and bool(report["nli_model"]["offline_cache_ready"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
