import logfire

from app.agents.prompt_utils import format_recent_history
from app.agents.state import AgentState
from app.gateway import get_langchain_llm
from app.policy import OUT_OF_SCOPE_LABEL, SUPPORTED_TOPICS

# Portkey-backed LLM: fallback + cache + retry — same .invoke() interface as ChatOpenAI
llm = get_langchain_llm(feature="planner")


def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the ENTIRE conversation.
    """
    history = format_recent_history(state["messages"])

    user_message = state["messages"][-1]["content"] if state["messages"] else ""

    prompt = (
        f"Supported topics: {SUPPORTED_TOPICS}. Choose one outcome: "
        "CONVERSATIONAL for a greeting or an in-scope follow-up answerable from recent history; "
        f"{OUT_OF_SCOPE_LABEL} for anything unrelated to those topics; otherwise return a concise "
        "search query about a supported topic. Never classify unrelated everyday or personal "
        "requests as conversational. Return only the label or query.\n\n"
        f"Recent conversation:\n{history or '(none)'}\n\n"
        f"Latest message:\n{user_message}"
    )

    with logfire.span("🧠 Planner Decision"):
        decision = llm.invoke(prompt).content.strip()
        logfire.info(f"Intent identified: {decision}")

    if decision == OUT_OF_SCOPE_LABEL:
        return {
            "current_query": OUT_OF_SCOPE_LABEL,
            "status": "Outside the assistant's supported scope.",
            "plan": ["Intent: Out of scope", "Retrieval: Skipped"],
        }

    if decision == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"],
        }

    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"],
    }
