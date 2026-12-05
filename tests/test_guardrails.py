import pytest

from app.config import settings
from app.guardrails import rails


def test_initialize_rails_uses_gemini_embeddings(monkeypatch):
    captured = {}

    class FakeRails:
        def __init__(self, config, llm):
            captured["config"] = config
            captured["llm"] = llm

    monkeypatch.setattr(settings, "GUARDRAILS_ENABLED", True)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(rails, "_rails", None)
    monkeypatch.setattr(rails, "get_langchain_llm", lambda feature: feature)
    monkeypatch.setattr(rails, "LLMRails", FakeRails)

    rails.initialize_rails()

    provider = captured["config"].core.embedding_search_provider.parameters
    assert provider["embedding_model"] == "gemini-embedding-001"
    assert provider["embedding_engine"] == "google"
    assert provider["embedding_parameters"] == {
        "api_key": "test-gemini-key",
        "output_dimensionality": 768,
    }


def test_initialize_rails_requires_gemini_key(monkeypatch):
    monkeypatch.setattr(settings, "GUARDRAILS_ENABLED", True)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    monkeypatch.setattr(rails, "_rails", None)
    monkeypatch.setattr(rails, "get_langchain_llm", lambda feature: pytest.fail("LLM must not be initialized"))

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is required"):
        rails.initialize_rails()


def test_disabled_guardrails_do_not_require_gemini_key(monkeypatch):
    monkeypatch.setattr(settings, "GUARDRAILS_ENABLED", False)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    monkeypatch.setattr(rails, "_rails", object())

    rails.initialize_rails()

    assert rails._rails is None
