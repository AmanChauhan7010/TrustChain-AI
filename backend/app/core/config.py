"""Application settings using Pydantic Settings."""

import os
from functools import lru_cache
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[3]
_IS_VERCEL = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))
_VERCEL_TMP = Path("/tmp/trustchain_runtime")


class Settings(BaseSettings):
    """Typed environment-driven application settings."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_ENV: str = "development"
    APP_NAME: str = "TrustChain AI"
    LOG_LEVEL: str = "INFO"
    DATABASE_URL: str = (
        f"sqlite:///{_VERCEL_TMP / 'trustchain.db'}"
        if _IS_VERCEL
        else f"sqlite:///{ROOT_DIR / 'data' / 'trustchain.db'}"
    )
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"

    # Paths
    ROOT_PATH: Path = ROOT_DIR
    DATA_DIR: Path = ROOT_DIR / "data"
    RUNTIME_DATA_DIR: Path = _VERCEL_TMP if _IS_VERCEL else (ROOT_DIR / "data")
    SYNTHETIC_DATA_DIR: Path = ROOT_DIR / "data" / "synthetic"
    DEMO_CASES_DIR: Path = ROOT_DIR / "data" / "demo_cases"
    UPLOAD_DIR: Path = (_VERCEL_TMP / "uploads") if _IS_VERCEL else (ROOT_DIR / "data" / "uploads")
    MODELS_DIR: Path = ROOT_DIR / "models"
    CONFIGS_DIR: Path = ROOT_DIR / "configs"
    POLICIES_PATH: Path = ROOT_DIR / "configs" / "policies.yaml"
    REPORTS_DIR: Path = ROOT_DIR / "reports"

    # ML & NLP Models
    RANDOM_SEED: int = 42
    NLI_MODEL_NAME: str = "cross-encoder/nli-deberta-v3-xsmall"
    NLI_MODEL_REVISION: str = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    ENABLE_NLI_MODEL: bool = not _IS_VERCEL
    ENABLE_OFFLINE_FALLBACK: bool = True

    # Optional LLM Provider
    LLM_PROVIDER: str = "offline"
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"

    # Decision & Confidence Thresholds (justified via calibration risk-coverage curve)
    HIGH_CONFIDENCE_THRESHOLD: float = 0.86
    MODERATE_CONFIDENCE_THRESHOLD: float = 0.55
    RISK_APPROVE_MAX_PROB: float = 0.18
    RISK_REJECT_MIN_PROB: float = 0.75
    NLI_CONTRADICTION_THRESHOLD: float = 0.65
    MIN_RECALIBRATION_FEEDBACK_SAMPLES: int = 25

    # Upload Limits
    MAX_UPLOAD_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt", ".json", ".csv")

    # Authentication & Security Hardening
    AUTH_REQUIRED: bool = False
    AUTH_SECRET_KEY: str = ""
    AUTH_TOKEN_TTL_SECONDS: int = 28800
    LOCAL_DEMO_MODE: bool = _IS_VERCEL
    ADMIN_BOOTSTRAP_USER: str = ""
    ADMIN_BOOTSTRAP_PASSWORD: str = ""
    RATE_LIMIT_PER_MINUTE: int = 300
    MAX_REQUEST_BODY_BYTES: int = 12 * 1024 * 1024

    @property
    def is_auth_enforced(self) -> bool:
        return self.APP_ENV.lower() == "production" or self.AUTH_REQUIRED

    @property
    def is_local_demo_mode(self) -> bool:
        return self.LOCAL_DEMO_MODE and self.APP_ENV.lower() != "production"

    @property
    def cors_origin_list(self) -> List[str]:
        origins = [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]
        for env_key in ("VERCEL_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
            host = os.getenv(env_key, "").strip().removeprefix("https://").removeprefix("http://").rstrip("/")
            if host:
                origin = f"https://{host}"
                if origin not in origins:
                    origins.append(origin)
        return origins

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    writable_dirs = [settings.RUNTIME_DATA_DIR, settings.UPLOAD_DIR]
    if not _IS_VERCEL:
        writable_dirs.extend(
            [
                settings.DATA_DIR,
                settings.SYNTHETIC_DATA_DIR,
                settings.DEMO_CASES_DIR,
                settings.MODELS_DIR,
                settings.REPORTS_DIR,
            ]
        )
    for d in writable_dirs:
        d.mkdir(parents=True, exist_ok=True)
    return settings
