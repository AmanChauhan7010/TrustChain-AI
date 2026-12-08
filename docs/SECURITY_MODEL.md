# TrustChain AI — Security Model & Controls

## 1. Role-Based Access Control (RBAC)
- Roles: `analyst`, `auditor`, `admin`.
- Production enforcement (`APP_ENV=production` or `AUTH_REQUIRED=true`): unauthenticated requests to protected routes return `401 Unauthorized`; insufficient role permissions return `403 Forbidden`.
- Even when `AUTH_REQUIRED=false` in local development, supplying an explicit `Authorization: Bearer <token>` header or `tc_session` cookie triggers full cryptographic signature, expiration, revocation, and role verification.
- `LOCAL_DEMO_MODE` role switching (`/auth/demo-role`) is unconditionally disabled (`403`) whenever `APP_ENV=production`.

## 2. Credential & Session Security
- Passwords hashed with `PBKDF2-HMAC-SHA256` (`310,000` iterations, `16`-byte OS CSPRNG salt), verified via `hmac.compare_digest`.
- Session tokens use HMAC-SHA256 compact signed payloads (`sub`, `role`, `mode`, `iat`, `exp`, `jti`) checked against expiration and the `/auth/logout` revocation list (`_REVOKED_JTIS`).
- Cookies issued with `HttpOnly`, `SameSite=Lax`, and `Secure=True` in production.

## 3. Data, Workspace & Verification Boundaries
- **Workspace Isolation:** `DEMO-*`, synthetic benchmark cases, what-if overrides (`workspace_type="simulation"`), and fault injections (`workspace_type="fault_injection"`) write strictly to `data/trustchain_demo.db`, never `data/trustchain.db`. Explicit attempts to assign `DEMO-*` or synthetic cases to `live` return `400`.
- **Zero Client Verification Bypass:** `TrustedERPLedger.sanitize_and_authenticate_client_bundle` strips all client-supplied `is_independently_verified` flags and authenticates solely against server-side ERP records.
- **What-If Override Safety:** `DecisionOrchestrator.apply_overrides` strips `is_independently_verified=False` on modified sub-records and marks overridden fields as `VerificationStatus.UNVERIFIED` with `evidence_origin="SIMULATED_OVERRIDE"`.
- **Live Calibration Contamination Guard:** Demo, simulation, and fault-injection feedback cannot enter live recalibration (`POST /models/recalibrate`).

## 4. Document & API Hardening
- Allowed uploads restricted to `.pdf`, `.txt`, `.json`, `.csv` with `MAX_UPLOAD_SIZE_MB=10` and `MAX_REQUEST_BODY_BYTES=12582912` (`413` over ceiling).
- Path traversal blocked via `resolve_within_directory`.
- Prompt-injection patterns sanitized and flagged (`injection_warnings`), without truncating legitimate evidence fields.
- Scanned image-only PDFs lacking extractable text are flagged (`SCANNED_IMAGE_ONLY_PDF_NO_OCR`, `UNSUPPORTED_FORMAT`) and routed to `MANUAL_REVIEW`.
- Sliding-window rate limiting (`429`), security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `CSP`, `Cache-Control: no-store` on `/auth/*`, `/decisions*`, `/audit*`), and sanitized HTTP 500 JSON responses (no Python stack traces or host paths exposed).
