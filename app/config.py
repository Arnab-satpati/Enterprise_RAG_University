"""Centralized, Pydantic-validated application settings."""

import logging
import os
from urllib.parse import quote, urlunsplit

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"
_logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Load and validate environment variables from `.env`.

    - `extra="ignore"` lets `.env` keep legacy keys (`POSTGRES_URI`, `REDIS_URL`,
      old Groq keys, etc.) without failing startup.
    - Only Jina and Qdrant are required. LLM provider credentials are validated
      only for the selected provider, so free mode needs no OpenAI/Portkey keys.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- FREE MODE / LLM PROVIDER ---
    FREE_MODE: bool = False
    LLM_PROVIDER: str = "portkey"  # portkey | groq | gemini | openai
    LLM_PRIMARY_MODEL: str = "openai/gpt-oss-120b"
    LLM_FALLBACK_PROVIDER: str | None = None
    LLM_FALLBACK_MODEL: str | None = None
    GROQ_API_KEY: str | None = None
    GEMINI_API_KEY: str | None = None
    GEMINI_BASE_URL: str = GEMINI_OPENAI_BASE_URL

    # --- JINA AI (embeddings + reranker) ---
    JINA_API_KEY: str

    # --- OPENAI LLM (optional in free mode) ---
    OPENAI_API_KEY: str | None = None
    JUDGE_OPENAI_API_KEY: str | None = None

    # --- PORTKEY LLM GATEWAY (optional unless LLM_PROVIDER=portkey) ---
    PORTKEY_API_KEY: str | None = None
    PORTKEY_PRIMARY_SLUG: str = "marathon-api"
    PORTKEY_FALLBACK_SLUG: str = "anthropic-fallback"
    PORTKEY_PRIMARY_CONFIG_ID: str | None = None

    # --- QDRANT VECTOR DB ---
    QDRANT_URL: str = Field(validation_alias=AliasChoices("QDRANT_URL", "QDRANT_CLUSTER_ENDPOINT"))
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION: str = "enterprise_rag"

    # --- OPTIONAL PERSISTENCE (free mode falls back to in-memory) ---
    NEON_DB_URL: str | None = None
    UPSTASH_REDIS_REST_URL: str | None = None
    UPSTASH_REDIS_REST_TOKEN: str | None = None

    # --- API SAFETY ---
    API_KEY: str | None = Field(default=None, alias="RAG_API_KEY")
    RATE_LIMIT_PER_MINUTE: int = 20
    DAILY_REQUEST_CAP: int = 500
    MAX_OUTPUT_TOKENS: int = 1024
    STRICT_STARTUP: bool = False
    CORS_ORIGINS: str = ""
    UI_ACCESS_CODE: str | None = None
    APP_VERSION: str = "dev"

    # --- FEATURE FLAGS ---
    GUARDRAILS_ENABLED: bool = True
    ALLOW_LOCAL_EMBEDDING_FALLBACK: bool = False

    # --- EVAL JUDGE (OpenAI-compatible; free providers supported) ---
    JUDGE_PROVIDER: str | None = None
    JUDGE_MODEL: str | None = None
    JUDGE_BASE_URL: str | None = None
    JUDGE_API_KEY: str | None = None

    # --- OBSERVABILITY ---
    LOGFIRE_TOKEN: str | None = None
    LOGFIRE_BASE_URL: str | None = None  # e.g. https://logfire-eu.pydantic.dev for EU tokens
    LANGSMITH_TRACING: str = "true"
    LANGSMITH_API_KEY: str | None = None
    LANGSMITH_PROJECT: str = "rag_scale_test"
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"

    @field_validator("QDRANT_API_KEY", mode="before")
    @classmethod
    def _empty_qdrant_key_as_none(cls, v):
        """Treat empty QDRANT_API_KEY as unset so local Qdrant doesn't receive a blank header."""
        if v == "" or v is None:
            return None
        return v

    @field_validator("LLM_PROVIDER", mode="before")
    @classmethod
    def _normalize_provider(cls, v):
        return (v or "portkey").lower()

    @model_validator(mode="after")
    def _validate_selected_provider(self):
        provider = self.LLM_PROVIDER
        if provider == "portkey":
            if not self.PORTKEY_API_KEY:
                raise ValueError("LLM_PROVIDER=portkey requires PORTKEY_API_KEY")
            if not self.PORTKEY_PRIMARY_CONFIG_ID:
                raise ValueError("LLM_PROVIDER=portkey requires PORTKEY_PRIMARY_CONFIG_ID")
        elif provider == "groq":
            if not self.GROQ_API_KEY:
                raise ValueError("LLM_PROVIDER=groq requires GROQ_API_KEY")
        elif provider == "gemini":
            if not self.GEMINI_API_KEY:
                raise ValueError("LLM_PROVIDER=gemini requires GEMINI_API_KEY")
        elif provider == "openai":
            if not self.OPENAI_API_KEY:
                raise ValueError("LLM_PROVIDER=openai requires OPENAI_API_KEY")
        else:
            raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")

        if provider == "gemini" and self.LLM_PRIMARY_MODEL == "gemini-2.5-flash":
            _logger.warning(
                "LLM_PRIMARY_MODEL gemini-2.5-flash is retired; using "
                "models/gemini-3.5-flash-lite. Update the Render environment to match."
            )
            self.LLM_PRIMARY_MODEL = "models/gemini-3.5-flash-lite"

        return self

    @property
    def judge_provider(self) -> str:
        """Judge provider, defaulting to the main LLM provider."""
        return (self.JUDGE_PROVIDER or self.LLM_PROVIDER).lower()

    @property
    def judge_model(self) -> str:
        """Free-friendly judge model default per provider."""
        if self.JUDGE_MODEL:
            return self.JUDGE_MODEL
        defaults = {
            "groq": "openai/gpt-oss-120b",
            "gemini": "models/gemini-3.5-flash-lite",
            "openai": "gpt-4o-mini",
        }
        return defaults.get(self.judge_provider, self.LLM_PRIMARY_MODEL)

    @property
    def judge_base_url(self) -> str:
        """OpenAI-compatible base URL for the judge."""
        if self.JUDGE_BASE_URL:
            return self.JUDGE_BASE_URL
        return {
            "groq": GROQ_BASE_URL,
            "gemini": self.GEMINI_BASE_URL,
            "openai": OPENAI_BASE_URL,
        }.get(self.judge_provider, OPENAI_BASE_URL)

    @property
    def judge_api_key(self) -> str | None:
        """Dedicated judge key, falling back to the provider's key."""
        if self.JUDGE_API_KEY:
            return self.JUDGE_API_KEY
        return {
            "groq": self.GROQ_API_KEY,
            "gemini": self.GEMINI_API_KEY,
            "openai": self.JUDGE_OPENAI_API_KEY or self.OPENAI_API_KEY,
            "portkey": self.PORTKEY_API_KEY,
        }.get(self.judge_provider)

    @property
    def cors_origins(self) -> list[str]:
        """Parse comma-separated CORS origins into a list."""
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def postgres_uri(self) -> str | None:
        """LangGraph Postgres checkpointer URI (Neon), or None when unset.

        Serverless Postgres closes idle connections, so append TCP keepalive
        options to keep the connection pool healthy between requests.
        """
        if not self.NEON_DB_URL:
            return None
        base = self.NEON_DB_URL.rstrip("/")
        keepalive = "keepalives=1&keepalives_idle=30&keepalives_interval=10&keepalives_count=5"
        if "?" in base:
            return f"{base}&{keepalive}"
        return f"{base}?{keepalive}"

    @property
    def redis_url(self) -> str | None:
        """TLS Redis URL derived from Upstash REST credentials, or None when unset.

        Upstash exposes the same host for REST and TLS Redis. The REST token is
        used as the Redis password under the default username. The result is
        passed to `limits` for rate limiting and to the health checker.
        """
        if not self.UPSTASH_REDIS_REST_URL or not self.UPSTASH_REDIS_REST_TOKEN:
            return None
        host = self.UPSTASH_REDIS_REST_URL.replace("https://", "").rstrip("/")
        token = quote(self.UPSTASH_REDIS_REST_TOKEN, safe="")
        netloc = f"default:{token}@{host}"
        return urlunsplit(("rediss", netloc, "/0", "ssl_cert_reqs=required", ""))


# Singleton used across the app.
settings = Settings()


def apply_langchain_env():
    """Write LangSmith/LangChain settings to os.environ for automatic tracing.

    Tracing is only activated when both LANGSMITH_TRACING and LANGSMITH_API_KEY
    are set — enabling tracing without a key causes LangChain to emit 401 noise
    on every LangGraph step.
    """
    if settings.LANGSMITH_TRACING and settings.LANGSMITH_API_KEY:
        os.environ.setdefault("LANGCHAIN_TRACING_V2", settings.LANGSMITH_TRACING)
        os.environ.setdefault("LANGCHAIN_API_KEY", settings.LANGSMITH_API_KEY)
    if settings.LANGSMITH_PROJECT:
        os.environ.setdefault("LANGCHAIN_PROJECT", settings.LANGSMITH_PROJECT)
    if settings.LANGSMITH_ENDPOINT:
        os.environ.setdefault("LANGCHAIN_ENDPOINT", settings.LANGSMITH_ENDPOINT)


apply_langchain_env()
