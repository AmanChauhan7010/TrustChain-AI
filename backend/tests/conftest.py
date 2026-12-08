"""Pytest fixtures ensuring model_registry.json, settings, and NLI cache remain isolated across tests."""

from __future__ import annotations

from pathlib import Path
import pytest

from backend.app.core.config import get_settings
from backend.app.services.confidence.engine import reload_confidence_model
from backend.app.services.contradiction.detector import reset_nli_cache

ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"


@pytest.fixture(autouse=True)
def reset_nli_and_settings_state():
    """Ensure settings and NLI model caches never leak across tests."""
    get_settings.cache_clear()
    reset_nli_cache()
    yield
    get_settings.cache_clear()
    reset_nli_cache()


@pytest.fixture(autouse=True, scope="session")
def restore_model_registry_after_tests():
    reg_path = MODELS_DIR / "model_registry.json"
    demo_reg_path = MODELS_DIR / "demo_model_registry.json"
    orig_reg = reg_path.read_text(encoding="utf-8") if reg_path.exists() else None
    orig_demo_reg = demo_reg_path.read_text(encoding="utf-8") if demo_reg_path.exists() else None
    existing_joblibs = set(MODELS_DIR.glob("*.joblib"))
    yield
    if orig_reg is not None:
        reg_path.write_text(orig_reg, encoding="utf-8")
    if orig_demo_reg is not None:
        demo_reg_path.write_text(orig_demo_reg, encoding="utf-8")
    elif demo_reg_path.exists():
        demo_reg_path.unlink(missing_ok=True)
    for p in MODELS_DIR.glob("*.joblib"):
        if p not in existing_joblibs:
            p.unlink(missing_ok=True)
    reload_confidence_model()
