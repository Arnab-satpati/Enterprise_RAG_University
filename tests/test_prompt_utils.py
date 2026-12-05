from app.agents.nodes import responder
from app.agents.prompt_utils import MAX_HISTORY_CHARS, format_recent_history


def test_format_recent_history_keeps_recent_messages_and_excludes_current():
    messages = [
        {"role": "user", "content": "oldest turn"},
        {"role": "assistant", "content": "oldest answer"},
        {"role": "user", "content": "middle question"},
        {"role": "assistant", "content": "middle answer"},
        {"role": "user", "content": "recent question"},
        {"role": "assistant", "content": "recent answer"},
        {"role": "user", "content": "current question"},
    ]

    history = format_recent_history(messages)

    assert "oldest turn" not in history
    assert "recent question" in history
    assert "recent answer" in history
    assert "current question" not in history


def test_format_recent_history_truncates_long_messages_to_budget():
    messages = [
        {"role": "user", "content": "earlier " * 1000},
        {"role": "assistant", "content": "latest answer " * 1000},
        {"role": "user", "content": "current question"},
    ]

    history = format_recent_history(messages)

    assert len(history) <= MAX_HISTORY_CHARS
    assert "[truncated]" in history
    assert "current question" not in history


def test_generate_node_caps_document_context(monkeypatch):
    captured_prompts = []

    class FakeResponse:
        choices = [type("Choice", (), {"message": type("Message", (), {"content": "answer"})()})()]

    monkeypatch.setattr(responder, "_generate_response", lambda prompt: captured_prompts.append(prompt) or FakeResponse())
    monkeypatch.setattr(responder, "extract_cache_status", lambda response: "MISS")

    responder.generate_node(
        {
            "current_query": "search query",
            "messages": [{"role": "user", "content": "question"}],
            "documents": ["a" * responder.MAX_CONTEXT_CHARS, "b" * 100],
            "plan": [],
        }
    )

    assert len(captured_prompts) == 1
    assert "a" * 100 in captured_prompts[0]
    assert "b" * 100 not in captured_prompts[0]
