"""Role-Based Access Control (RBAC), PBKDF2 password hashing, and HMAC-SHA256 session tokens."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Optional

from fastapi import Cookie, Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger
from backend.app.database.models import UserORM
from backend.app.database.session import get_db

logger = get_logger(__name__)

VALID_ROLES = {"analyst", "auditor", "admin"}
_EPHEMERAL_RUNTIME_SECRET = secrets.token_urlsafe(48)
_REVOKED_JTIS: set[str] = set()
_DEV_LOCAL_ONLY_SECRET = "trustchain-local-dev-only-key-do-not-use-in-prod"


@dataclass(frozen=True)
class AuthUser:
    username: str
    role: str
    auth_mode: str = "token"  # token | demo_persona | dev_bypass
    jti: Optional[str] = None


_KNOWN_PLACEHOLDER_SECRETS = {
    "",
    "replace-with-random-32-byte-secret-in-production",
    "trustchain-local-dev-only-key-do-not-use-in-prod",
}


def is_strong_secret(secret: str) -> bool:
    s = (secret or "").strip()
    return len(s) >= 24 and s not in _KNOWN_PLACEHOLDER_SECRETS


def _get_signing_key() -> bytes:
    settings = get_settings()
    if settings.APP_ENV.lower() == "production":
        if not is_strong_secret(settings.AUTH_SECRET_KEY):
            raise RuntimeError("Production requires a configured strong AUTH_SECRET_KEY (>= 24 characters).")
        return settings.AUTH_SECRET_KEY.strip().encode("utf-8")
    if settings.AUTH_SECRET_KEY and len(settings.AUTH_SECRET_KEY.strip()) >= 16:
        return settings.AUTH_SECRET_KEY.strip().encode("utf-8")
    return _DEV_LOCAL_ONLY_SECRET.encode("utf-8")


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a cryptographically random 16-byte salt."""
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    actual_salt = salt or os.urandom(16)
    iterations = 310_000
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), actual_salt, iterations)
    return f"pbkdf2_sha256${iterations}${actual_salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against a stored pbkdf2_sha256 credential string."""
    try:
        algo, iter_str, salt_hex, hash_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(val: str) -> bytes:
    pad = "=" * ((4 - len(val) % 4) % 4)
    return base64.urlsafe_b64decode((val + pad).encode("ascii"))


def create_access_token(username: str, role: str, auth_mode: str = "token", ttl_seconds: int | None = None) -> str:
    """Mint a signed HMAC-SHA256 compact bearer/session token."""
    if role not in VALID_ROLES:
        raise ValueError(f"Unsupported role '{role}'.")
    settings = get_settings()
    now = int(time.time())
    ttl = ttl_seconds or settings.AUTH_TOKEN_TTL_SECONDS
    payload = {
        "sub": username,
        "role": role,
        "mode": auth_mode,
        "iat": now,
        "exp": now + ttl,
        "jti": uuid.uuid4().hex,
    }
    body = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = hmac.new(_get_signing_key(), body.encode("ascii"), hashlib.sha256).digest()
    return f"{body}.{_b64url_encode(sig)}"


def decode_access_token(token: str) -> AuthUser:
    """Validate token signature, expiration, revocation status, and role."""
    try:
        parts = token.strip().split(".")
        if len(parts) != 2:
            raise ValueError("Invalid token format.")
        body, sig_b64 = parts
        expected_sig = hmac.new(_get_signing_key(), body.encode("ascii"), hashlib.sha256).digest()
        provided_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            raise ValueError("Invalid token signature.")
        payload = json.loads(_b64url_decode(body).decode("utf-8"))
        exp = int(payload.get("exp", 0))
        if exp <= int(time.time()):
            raise ValueError("Session token expired.")
        jti = str(payload.get("jti", ""))
        if jti and jti in _REVOKED_JTIS:
            raise ValueError("Session token has been revoked.")
        role = str(payload.get("role", ""))
        if role not in VALID_ROLES:
            raise ValueError("Invalid token role.")
        sub = str(payload.get("sub", ""))
        if not sub:
            raise ValueError("Missing subject.")
        return AuthUser(
            username=sub,
            role=role,
            auth_mode=str(payload.get("mode", "token")),
            jti=jti or None,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def revoke_token(jti: Optional[str]) -> None:
    if jti:
        _REVOKED_JTIS.add(jti)


def bootstrap_admin_from_env(db: Session) -> None:
    """Create initial admin user if explicitly configured via env vars and missing from DB.

    Never ships hardcoded plaintext production passwords.
    """
    settings = get_settings()
    if settings.APP_ENV.lower() == "production" and not is_strong_secret(settings.AUTH_SECRET_KEY):
        logger.error("Production mode missing strong configured AUTH_SECRET_KEY.")
    uname = settings.ADMIN_BOOTSTRAP_USER.strip()
    pw = settings.ADMIN_BOOTSTRAP_PASSWORD
    if uname and pw:
        existing = db.query(UserORM).filter(UserORM.username == uname).first()
        if existing is None:
            db.add(
                UserORM(
                    username=uname,
                    role="admin",
                    password_hash=hash_password(pw),
                    is_active=True,
                    created_at=datetime.now(timezone.utc).isoformat(),
                )
            )
            db.commit()
            logger.info("Bootstrapped env-configured administrator user '%s'.", uname)


def _extract_raw_token(
    authorization: Optional[str] = Header(default=None),
    tc_session: Optional[str] = Cookie(default=None),
) -> Optional[str]:
    if authorization:
        if authorization.lower().startswith("bearer "):
            return authorization[7:].strip()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unsupported authorization header scheme; use Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if tc_session:
        return tc_session
    return None


def get_current_user_optional(
    authorization: Optional[str] = Header(default=None),
    tc_session: Optional[str] = Cookie(default=None),
    db: Session = Depends(get_db),
) -> Optional[AuthUser]:
    raw_token = _extract_raw_token(authorization, tc_session)
    if not raw_token:
        return None
    user = decode_access_token(raw_token)
    if user.auth_mode == "demo_persona" and get_settings().APP_ENV.lower() == "production":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Demo persona tokens are rejected in production.",
        )
    if user.auth_mode == "token":
        row = db.query(UserORM).filter(UserORM.username == user.username).first()
        if row is None or not row.is_active or row.role not in VALID_ROLES:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication credentials are invalid or inactive.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        # Always enforce authoritative DB user role (stale tokens cannot keep revoked privileges)
        return AuthUser(
            username=row.username,
            role=row.role,
            auth_mode="token",
            jti=user.jti,
        )
    return user


def require_roles(*allowed_roles: str) -> Callable[..., AuthUser]:
    """FastAPI dependency enforcing RBAC roles server-side."""
    allowed = set(allowed_roles)

    def _dependency(
        user: Optional[AuthUser] = Depends(get_current_user_optional),
    ) -> AuthUser:
        settings = get_settings()
        if user is None:
            if settings.is_auth_enforced:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Authentication required.",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            return AuthUser(username="local-dev", role="admin", auth_mode="dev_bypass")

        if user.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions for this operation.",
            )
        return user

    return _dependency
