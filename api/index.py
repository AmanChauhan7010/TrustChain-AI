"""Vercel Serverless FastAPI entrypoint for TrustChain AI."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("VERCEL", "1")
os.environ.setdefault("ENABLE_NLI_MODEL", "false")

# On lean Vercel serverless bundles (without CUDA xgboost bloat), allow joblib to skip the unused
# auxiliary fraud_model XGBClassifier key inside risk_model_v1.joblib while keeping SHA-256 identical.
try:
    import xgboost  # noqa: F401
except ImportError:
    class _UnusedXGBPlaceholder:
        def __setstate__(self, state):
            if isinstance(state, dict):
                self.__dict__.update(state)

    class _StubModule(types.ModuleType):
        def __init__(self, name: str):
            super().__init__(name)
            self.__path__ = []

        def __getattr__(self, item: str):
            if item.startswith("__"):
                raise AttributeError(item)
            sub_name = f"{self.__name__}.{item}"
            if item[0].isupper():
                return _UnusedXGBPlaceholder
            sub = sys.modules.get(sub_name)
            if sub is None:
                sub = _StubModule(sub_name)
                sys.modules[sub_name] = sub
            return sub

    xgb_root = _StubModule("xgboost")
    sys.modules["xgboost"] = xgb_root
    for sub in ("xgboost.sklearn", "xgboost.core", "xgboost.compat"):
        sys.modules[sub] = _StubModule(sub)

from backend.app.main import app  # noqa: E402

__all__ = ["app"]
