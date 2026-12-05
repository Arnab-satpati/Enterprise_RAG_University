from app.config import Settings


def test_retired_gemini_model_uses_available_flash_lite_with_warning(caplog):
    settings = Settings(
        _env_file=None,
        JINA_API_KEY="test-jina-key",
        QDRANT_URL="http://127.0.0.1:6333",
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="test-gemini-key",
        LLM_PRIMARY_MODEL="gemini-2.5-flash",
    )

    assert settings.LLM_PRIMARY_MODEL == "models/gemini-3.5-flash-lite"
    assert "gemini-2.5-flash is retired" in caplog.text
