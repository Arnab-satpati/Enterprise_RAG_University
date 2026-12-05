import logfire
from nemoguardrails import LLMRails, RailsConfig

from app.config import settings
from app.gateway import get_langchain_llm
from app.guardrails.colang_rules import COLANG_CONTENT, RAIL_INDICATORS, YAML_CONTENT

_rails: LLMRails | None = None


def initialize_rails() -> None:
    """
    Build the NeMo LLMRails singleton at app startup.
    Uses the configured free-tier LLM and Gemini embeddings for intent matching.
    """
    global _rails

    if not settings.GUARDRAILS_ENABLED:
        _rails = None
        logfire.info("🛡️ Guardrails disabled (GUARDRAILS_ENABLED=false).")
        return

    if not settings.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is required for NeMo Guardrails embeddings.")

    guard_llm = get_langchain_llm(feature="guardrails")

    config = RailsConfig.from_content(colang_content=COLANG_CONTENT, yaml_content=YAML_CONTENT)
    config.core.embedding_search_provider.parameters.update(
        {
            "embedding_model": "gemini-embedding-001",
            "embedding_engine": "google",
            "embedding_parameters": {
                "api_key": settings.GEMINI_API_KEY,
                "output_dimensionality": 768,
            },
        }
    )

    _rails = LLMRails(config, llm=guard_llm)
    logfire.info(
        f"🛡️ NeMo Guardrails initialised ({settings.LLM_PRIMARY_MODEL}; Gemini embeddings)."
    )


def guard(message: str) -> tuple[bool, str | None]:
    """
    Run a user message through the NeMo rails gate.

    Returns:
        (True,  rail_response) — a rail fired; return this response immediately,
                                skip the RAG pipeline entirely.
        (False, None)          — message is clean; proceed to LangGraph.
    """
    if not settings.GUARDRAILS_ENABLED:
        return False, None

    if _rails is None:
        logfire.warning("⚠️ Guardrails not initialised — skipping gate.")
        return False, None

    with logfire.span("🛡️ Guardrails Check"):
        result = _rails.generate(messages=[{"role": "user", "content": message}])

        # NeMo returns {'role': 'assistant', 'content': '...'} — extract text
        content = result.get("content", "") if isinstance(result, dict) else str(result)

        fired = any(indicator in content for indicator in RAIL_INDICATORS)

        if fired:
            logfire.info(f"🛡️ Guardrails fired | query='{message[:80]}'")
            return True, content

        logfire.info("✅ Guardrails passed.")
        return False, None
