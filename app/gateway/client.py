"""Provider-agnostic LLM gateway.

Supported providers (all OpenAI-compatible):
  - groq    : free tier, default model `openai/gpt-oss-120b`
  - gemini  : free tier, OpenAI-compatible endpoint (fallback/judge)
  - openai  : paid/optional
  - portkey : existing saved-config routing (optional)

`portkey_client` is kept as a legacy name for the primary sync client so
existing imports and tests keep working; it is no longer Portkey-specific.
"""

from __future__ import annotations

from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI, OpenAI

from app.config import GROQ_BASE_URL, OPENAI_BASE_URL, settings

PROVIDERS = {"portkey", "groq", "gemini", "openai"}


def _provider(provider: str | None = None) -> str:
    value = (provider or settings.LLM_PROVIDER or "portkey").lower()
    if value not in PROVIDERS:
        raise ValueError(f"Unsupported LLM provider: {value}")
    return value


def _api_key(provider: str) -> str | None:
    return {
        "groq": settings.GROQ_API_KEY,
        "gemini": settings.GEMINI_API_KEY,
        "openai": settings.OPENAI_API_KEY,
        "portkey": settings.PORTKEY_API_KEY,
    }.get(provider)


def _base_url(provider: str) -> str:
    if provider == "groq":
        return GROQ_BASE_URL
    if provider == "gemini":
        return settings.GEMINI_BASE_URL
    if provider == "openai":
        return OPENAI_BASE_URL
    if provider == "portkey":
        from portkey_ai import PORTKEY_GATEWAY_URL

        return PORTKEY_GATEWAY_URL
    raise ValueError(f"Unsupported LLM provider: {provider}")


def _default_headers(provider: str, feature: str) -> dict | None:
    """Portkey headers; None for direct providers."""
    if provider != "portkey":
        return None
    from portkey_ai import createHeaders

    if not settings.PORTKEY_PRIMARY_CONFIG_ID:
        raise ValueError(
            "PORTKEY_PRIMARY_CONFIG_ID is not set. "
            "Get the real pc-... ID from the Portkey dashboard or "
            "run: PYTHONPATH=. python scripts/list_portkey_configs.py"
        )
    return createHeaders(
        api_key=settings.PORTKEY_API_KEY,
        config_id=settings.PORTKEY_PRIMARY_CONFIG_ID,
        metadata={
            "feature": feature,
            "_user": "rag-system",
            "environment": "production",
        },
    )


def _model_for(provider: str, model: str, fallback: bool = False) -> str:
    """Prefix Portkey models with their saved-config slug; others are plain ids."""
    if provider == "portkey":
        slug = settings.PORTKEY_FALLBACK_SLUG if fallback else settings.PORTKEY_PRIMARY_SLUG
        return f"@{slug}/{model}"
    return model


def _build_sync_client(provider: str, feature: str) -> OpenAI:
    return OpenAI(
        api_key=_api_key(provider),
        base_url=_base_url(provider),
        default_headers=_default_headers(provider, feature),
    )


def _build_async_client(provider: str, feature: str) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=_api_key(provider),
        base_url=_base_url(provider),
        default_headers=_default_headers(provider, feature),
    )


def get_langchain_llm(
    feature: str = "rag",
    provider: str | None = None,
    model: str | None = None,
) -> ChatOpenAI:
    """Return a provider-backed ChatOpenAI for LangChain nodes."""
    selected = _provider(provider)
    return ChatOpenAI(
        api_key=_api_key(selected),
        base_url=_base_url(selected),
        model=_model_for(selected, model or settings.LLM_PRIMARY_MODEL),
        default_headers=_default_headers(selected, feature),
        max_tokens=settings.MAX_OUTPUT_TOKENS,
    )


def get_sync_client(feature: str = "rag") -> OpenAI:
    """Return the primary synchronous OpenAI-compatible client."""
    return _build_sync_client(_provider(), feature)


def get_async_openai_client(feature: str = "rag") -> AsyncOpenAI:
    """Return the primary asynchronous OpenAI-compatible client."""
    return _build_async_client(_provider(), feature)


# Legacy name kept for imports/tests; this is the primary provider's client.
portkey_client = get_sync_client("rag")


def primary_model() -> str:
    """Primary model id in provider-specific form (Portkey prefix included)."""
    return _model_for(_provider(), settings.LLM_PRIMARY_MODEL)


def token_kwargs(provider: str | None = None, max_tokens: int | None = None) -> dict:
    """Provider-appropriate token-limit keyword."""
    selected = _provider(provider)
    limit = max_tokens or settings.MAX_OUTPUT_TOKENS
    if selected == "groq":
        return {"max_completion_tokens": limit}
    return {"max_tokens": limit}


def _fallback_config() -> tuple[str, str, str] | None:
    """Resolve (provider, model, api_key) for the fallback, if fully configured."""
    if not settings.LLM_FALLBACK_MODEL:
        return None
    provider = _provider(settings.LLM_FALLBACK_PROVIDER or _infer_provider(settings.LLM_FALLBACK_MODEL))
    api_key = _api_key(provider)
    if not api_key:
        return None
    model = _model_for(provider, settings.LLM_FALLBACK_MODEL, fallback=True)
    return provider, model, api_key


def _infer_provider(model: str) -> str:
    if model.startswith("gemini"):
        return "gemini"
    if "gpt-oss" in model or model.startswith("llama") or model.startswith("mixtral"):
        return "groq"
    return "openai"


def chat_completion(
    messages: list[dict],
    *,
    feature: str = "rag",
    max_tokens: int | None = None,
    use_fallback: bool = True,
):
    """Synchronous chat completion with a primary -> fallback provider chain."""
    primary = _provider()
    client = _build_sync_client(primary, feature)
    try:
        return client.chat.completions.create(
            model=_model_for(primary, settings.LLM_PRIMARY_MODEL),
            messages=messages,
            **token_kwargs(primary, max_tokens),
        )
    except Exception as primary_error:
        fallback = _fallback_config() if use_fallback else None
        if not fallback:
            raise primary_error
        provider, model, api_key = fallback
        fallback_client = OpenAI(api_key=api_key, base_url=_base_url(provider))
        return fallback_client.chat.completions.create(
            model=model,
            messages=messages,
            **token_kwargs(provider, max_tokens),
        )


def extract_cache_status(response) -> str:
    """
    Pull x-portkey-cache-status from the response.

    The OpenAI SDK does not expose raw headers on parsed responses, so cache
    hit/miss tracking is best-effort. We inspect common attribute paths and
    fall back to 'MISS'.
    """
    for attr in ("_raw_response", "_response", "_http_response", "headers"):
        raw = getattr(response, attr, None)
        if raw is not None:
            headers = getattr(raw, "headers", None)
            if headers is not None:
                status = headers.get("x-portkey-cache-status", "")
                if status:
                    return status.upper()
    return "MISS"
