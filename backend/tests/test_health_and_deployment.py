"""Tests for /health/live, /health/ready, /api prefix dual mounting, and static production SPA serving."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.app.main import _RATE_WINDOWS, app
from backend.app.services.decision.risk_engine import reload_risk_model


def test_liveness_readiness_and_api_prefix():
    _RATE_WINDOWS.clear()
    with TestClient(app) as client:
        live = client.get("/health/live")
        assert live.status_code == 200
        assert live.json()["status"] == "alive"
        assert "x-request-id" in live.headers

        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"
        assert ready.json()["checks"]["database"]["ok"] is True
        assert ready.json()["checks"]["model_artifacts"]["ok"] is True

        # Built SPA /api prefix also resolves cleanly in single-origin production mode
        api_ready = client.get("/api/health/ready")
        assert api_ready.status_code == 200
        assert api_ready.json()["status"] == "ready"

        # Static SPA index serves cleanly if frontend/dist/index.html is built
        settings = get_settings()
        if (settings.ROOT_PATH / "frontend" / "dist" / "index.html").exists():
            root = client.get("/")
            assert root.status_code == 200
            assert "<!doctype html>" in root.text.lower() or "<html" in root.text.lower()


def test_readiness_returns_503_when_models_missing(monkeypatch, tmp_path):
    settings = get_settings()
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    monkeypatch.setattr(settings, "MODELS_DIR", empty_models)
    reload_risk_model()
    try:
        with TestClient(app) as client:
            ready = client.get("/health/ready")
            assert ready.status_code == 503
            assert ready.json()["status"] == "not_ready"
            assert ready.json()["checks"]["model_artifacts"]["ok"] is False
    finally:
        monkeypatch.undo()
        reload_risk_model()
