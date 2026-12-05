import logfire

from app.agents.prompt_utils import format_recent_history
from app.agents.state import AgentState
from app.gateway import get_langchain_llm

# Portkey-backed LLM: fallback + cache + retry — same .invoke() interface as ChatOpenAI
llm = get_langchain_llm(feature="planner")


def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the ENTIRE conversation.
    """
    history = format_recent_history(state["messages"])

    user_message = state["messages"][-1]["content"] if state["messages"] else ""

    prompt = (
        "Decide whether the latest message needs technical retrieval. Return exactly "
        "CONVERSATIONAL for a greeting or a question answerable from recent conversation; "
        "otherwise return a concise search query about Kubernetes, Intel, or networking. "
        "Return only the label or query.\n\n"
        f"Recent conversation:\n{history or '(none)'}\n\n"
        f"Latest message:\n{user_message}"
    )

    with logfire.span("🧠 Planner Decision"):
        decision = llm.invoke(prompt).content.strip()
        logfire.info(f"Intent identified: {decision}")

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
