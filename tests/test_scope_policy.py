from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.agents import graph as agent_graph
from app.agents.nodes import planner, responder
from app.policy import OUT_OF_SCOPE_LABEL, SCOPE_REFUSAL


def test_planner_routes_out_of_scope_decision(monkeypatch):
    class FakeLLM:
        def invoke(self, prompt):
            assert OUT_OF_SCOPE_LABEL in prompt
            return SimpleNamespace(content=OUT_OF_SCOPE_LABEL)

    monkeypatch.setattr(planner, "llm", FakeLLM())

    result = planner.planner_node(
        {
            "messages": [{"role": "user", "content": "Tell me how to make coffee."}],
            "current_query": "",
            "documents": [],
            "plan": [],
            "status": "",
            "final_answer": "",
        }
    )

    assert result["current_query"] == OUT_OF_SCOPE_LABEL
    assert result["plan"][-1] == "Retrieval: Skipped"


def test_out_of_scope_responder_returns_standard_refusal(monkeypatch):
    monkeypatch.setattr(
        responder,
        "_generate_response",
        lambda prompt: pytest.fail("Out-of-scope responses must not call the LLM"),
    )

    result = responder.generate_node(
        {
            "current_query": OUT_OF_SCOPE_LABEL,
            "messages": [{"role": "user", "content": "Will you be my girlfriend?"}],
            "documents": [],
            "plan": [],
        }
    )

    assert result["final_answer"] == SCOPE_REFUSAL
    assert result["status"] == "Outside the assistant's supported scope."


def test_out_of_scope_graph_skips_retrieval(monkeypatch):
    def fake_planner(state):
        return {
            "current_query": OUT_OF_SCOPE_LABEL,
            "plan": ["Intent: Out of scope", "Retrieval: Skipped"],
            "status": "Outside the assistant's supported scope.",
        }

    def fail_retrieval(state):
        pytest.fail("Out-of-scope requests must not run retrieval")

    monkeypatch.setattr(agent_graph, "planner_node", fake_planner)
    monkeypatch.setattr(agent_graph, "retrieve_node", fail_retrieval)
    monkeypatch.setattr(
        agent_graph,
        "generate_node",
        lambda state: {"final_answer": SCOPE_REFUSAL},
    )

    graph = agent_graph.build_graph(checkpointer=MemorySaver())
    result = graph.invoke(
        {
            "messages": [{"role": "user", "content": "What is better, tea or coffee?"}],
            "current_query": "",
            "documents": [],
            "plan": [],
            "status": "",
            "final_answer": "",
        },
        config={"configurable": {"thread_id": "scope-policy-test"}},
    )

    assert result["final_answer"] == SCOPE_REFUSAL
