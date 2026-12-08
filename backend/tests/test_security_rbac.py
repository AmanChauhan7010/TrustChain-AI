"""Security, RBAC authorization, session revocation, rate limiting, and error sanitization tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.core.auth import create_access_token, hash_password
from backend.app.core.config import get_settings
from backend.app.database.models import UserORM
from backend.app.database.session import SessionLocal
from backend.app.main import _RATE_WINDOWS, app


def _seed_user(username: str, password: str, role: str) -> None:
    db = SessionLocal()
    try:
        row = db.query(UserORM).filter(UserORM.username == username).first()
        if row is None:
            db.add(
                UserORM(
                    username=username,
                    role=role,
                    password_hash=hash_password(password),
                    is_active=True,
                    created_at="2026-12-08T00:00:00Z",
                )
            )
        else:
            row.role = role
            row.password_hash = hash_password(password)
            row.is_active = True
        db.commit()
    finally:
        db.close()


def test_rbac_enforcement_login_revocation_and_production_guards(monkeypatch):
    settings = get_settings()
    _RATE_WINDOWS.clear()

    with TestClient(app) as client:
        _seed_user("sec_analyst", "AnalystPass!23", "analyst")
        _seed_user("sec_auditor", "AuditorPass!23", "auditor")
        _seed_user("sec_admin", "AdminPass!23", "admin")

        # 1. Enforce authentication -> 401 without credentials
        monkeypatch.setattr(settings, "AUTH_REQUIRED", True)
        assert client.get("/decisions").status_code == 401
        assert client.post("/decisions/evaluate", json={"case_id": "DEMO-001"}).status_code == 401
        assert client.put("/policies/POL-013", json={"active": True}).status_code == 401

        # Wrong password -> 401
        bad_login = client.post("/auth/login", json={"username": "sec_admin", "password": "WrongPassword99"})
        assert bad_login.status_code == 401

        # Login each role via PBKDF2-verified /auth/login
        an_tok = client.post("/auth/login", json={"username": "sec_analyst", "password": "AnalystPass!23"}).json()["access_token"]
        au_tok = client.post("/auth/login", json={"username": "sec_auditor", "password": "AuditorPass!23"}).json()["access_token"]
        ad_tok = client.post("/auth/login", json={"username": "sec_admin", "password": "AdminPass!23"}).json()["access_token"]

        an_hdr = {"Authorization": f"Bearer {an_tok}"}
        au_hdr = {"Authorization": f"Bearer {au_tok}"}
        ad_hdr = {"Authorization": f"Bearer {ad_tok}"}

        # 2. Tampered signature rejected
        tampered = an_tok[:-4] + "XXXX"
        assert client.get("/decisions", headers={"Authorization": f"Bearer {tampered}"}).status_code == 401

        # 3. Role matrix checks
        # Analyst can evaluate & read, CANNOT verify audit integrity, recalibrate, or modify policies
        assert client.post("/decisions/evaluate", json={"case_id": "DEMO-001", "persist": True}, headers=an_hdr).status_code == 200
        assert client.post("/audit/verify", headers=an_hdr).status_code == 403
        assert client.put("/policies/POL-013", json={"active": False}, headers=an_hdr).status_code == 403
        assert client.post("/models/recalibrate", headers=an_hdr).status_code == 403
        assert client.get("/auth/users", headers=an_hdr).status_code == 403

        # Auditor CAN verify audit & read decisions, CANNOT evaluate or edit policies
        assert client.post("/audit/verify", headers=au_hdr).status_code == 200
        assert client.post("/decisions/evaluate", json={"case_id": "DEMO-001"}, headers=au_hdr).status_code == 403
        assert client.put("/policies/POL-013", json={"active": False}, headers=au_hdr).status_code == 403

        # Admin CAN read users, modify policies, recalibrate
        assert client.get("/auth/users", headers=ad_hdr).status_code == 200
        assert client.put("/policies/POL-013", json={"active": True}, headers=ad_hdr).status_code == 200
        assert client.post("/models/recalibrate", headers=ad_hdr).status_code == 200

        # 4. Production environment unconditionally blocks demo persona switching & fault injection
        monkeypatch.setattr(settings, "AUTH_SECRET_KEY", "test-production-secret-key-32bytes-minimum")
        prod_ad_tok = client.post("/auth/login", json={"username": "sec_admin", "password": "AdminPass!23"}).json()["access_token"]
        prod_ad_hdr = {"Authorization": f"Bearer {prod_ad_tok}"}
        monkeypatch.setattr(settings, "APP_ENV", "production")
        monkeypatch.setattr(settings, "LOCAL_DEMO_MODE", True)
        assert client.post("/auth/demo-role", json={"role": "admin"}).status_code == 403
        assert client.post("/feedback/demo-batch", headers=prod_ad_hdr).status_code == 403
        assert client.post("/workspace/reset-demo", headers=prod_ad_hdr).status_code == 403
        assert client.post(
            "/decisions/evaluate",
            json={"case_id": "DEMO-001", "inject_fault_mode": "improper_provisional_approve"},
            headers=prod_ad_hdr,
        ).status_code == 403

        # 5. Logout revokes Bearer token
        monkeypatch.setattr(settings, "APP_ENV", "development")
        assert client.post("/auth/logout", headers=prod_ad_hdr).status_code == 200
        assert client.get("/decisions", headers=prod_ad_hdr).status_code == 401


def test_security_headers_body_limit_rate_limit_and_sanitized_errors(monkeypatch):
    settings = get_settings()
    _RATE_WINDOWS.clear()

    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.headers.get("x-content-type-options") == "nosniff"
        assert r.headers.get("x-frame-options") == "DENY"
        assert "no-referrer" in (r.headers.get("referrer-policy") or "")

        auth_me = client.get("/auth/me")
        assert auth_me.status_code == 200
        assert "no-store" in (auth_me.headers.get("cache-control") or "")

        # Content-Length size guard -> 413
        big = client.post(
            "/decisions/evaluate",
            json={"case_id": "DEMO-001"},
            headers={"Content-Length": str(settings.MAX_REQUEST_BODY_BYTES + 1024)},
        )
        assert big.status_code == 413

        # Rate limiter -> 429 once exceeded
        monkeypatch.setattr(settings, "RATE_LIMIT_PER_MINUTE", 3)
        _RATE_WINDOWS.clear()
        assert client.get("/policies").status_code == 200
        assert client.get("/policies").status_code == 200
        assert client.get("/policies").status_code == 200
        limited = client.get("/policies")
        assert limited.status_code == 429
        monkeypatch.setattr(settings, "RATE_LIMIT_PER_MINUTE", 300)
        _RATE_WINDOWS.clear()

        # Expired token fails
        expired = create_access_token("sec_analyst", "analyst", ttl_seconds=-10)
        assert client.get("/policies", headers={"Authorization": f"Bearer {expired}"}).status_code == 401

        # 6. Authoritative DB user & role enforcement: nonexistent user, deactivated user, role downgrade
        _seed_user("sec_mutable", "MutablePass!23", "admin")
        mut_tok = client.post("/auth/login", json={"username": "sec_mutable", "password": "MutablePass!23"}).json()["access_token"]
        mut_hdr = {"Authorization": f"Bearer {mut_tok}"}
        assert client.put("/policies/POL-013", json={"active": True}, headers=mut_hdr).status_code == 200

        # Downgrade role in DB -> stale token must immediately lose admin privileges
        db = SessionLocal()
        try:
            row = db.query(UserORM).filter(UserORM.username == "sec_mutable").first()
            row.role = "analyst"
            db.commit()
        finally:
            db.close()
        demoted = client.put("/policies/POL-013", json={"active": True}, headers=mut_hdr)
        assert demoted.status_code == 403
        assert "Required:" not in demoted.json()["detail"]

        # Deactivate user in DB -> stale token must immediately get 401
        db = SessionLocal()
        try:
            row = db.query(UserORM).filter(UserORM.username == "sec_mutable").first()
            row.is_active = False
            db.commit()
        finally:
            db.close()
        assert client.get("/decisions", headers=mut_hdr).status_code == 401

        # Token for user not present in DB rejected cleanly with 401
        ghost_tok = create_access_token("ghost_user_missing", "admin")
        assert client.get("/decisions", headers={"Authorization": f"Bearer {ghost_tok}"}).status_code == 401

        # Demo persona blocked on /auth/users even in local demo mode
        monkeypatch.setattr(settings, "LOCAL_DEMO_MODE", True)
        demo_tok = client.post("/auth/demo-role", json={"role": "admin"}).json()["access_token"]
        assert client.get("/auth/users", headers={"Authorization": f"Bearer {demo_tok}"}).status_code == 403

        # Production without strong AUTH_SECRET_KEY fails readiness cleanly without exposing paths
        monkeypatch.setattr(settings, "APP_ENV", "production")
        monkeypatch.setattr(settings, "AUTH_SECRET_KEY", "replace-with-random-32-byte-secret-in-production")
        rdy = client.get("/health/ready")
        assert rdy.status_code == 503
        assert rdy.json()["checks"]["security_config"]["ok"] is False
        assert "/Users/" not in rdy.text
