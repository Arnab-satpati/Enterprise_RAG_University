import logfire
from tenacity import before_sleep_log, retry, stop_after_attempt, wait_exponential

from app.agents.prompt_utils import format_recent_history
from app.agents.state import AgentState
from app.gateway import chat_completion, extract_cache_status
from app.policy import OUT_OF_SCOPE_LABEL, SCOPE_REFUSAL, SUPPORTED_TOPICS

MAX_CONTEXT_CHARS = 20_000


def generate_node(state: AgentState):
    """
    Synthesizes a response using both Documentation Context AND Conversation History.
    Uses the provider-agnostic gateway client (not LangChain) so we can read the
    x-portkey-cache-status response header (when Portkey is used) and surface it in the UI.
    """
    query = state["current_query"]

    history_str = format_recent_history(state["messages"])

    user_msg = state["messages"][-1]["content"] if state["messages"] else ""

    if query == OUT_OF_SCOPE_LABEL:
        return {
            "final_answer": SCOPE_REFUSAL,
            "status": "Outside the assistant's supported scope.",
            "plan": state["plan"] + ["Intent: Out of scope", "Retrieval: Skipped"],
            "messages": [{"role": "assistant", "content": SCOPE_REFUSAL}],
        }

    if query == "CONVERSATIONAL":
        logfire.info("Generating conversational response using memory.")
        prompt = (
            f"You are an Enterprise IT Assistant focused on {SUPPORTED_TOPICS}. "
            "Answer only in-scope greetings and follow-ups using recent conversation. "
            f"If the latest message is unrelated to these topics, reply exactly: {SCOPE_REFUSAL}\n\n"
            f"Recent conversation:\n{history_str or '(none)'}\n\n"
            f"Latest message:\n{user_msg}"
        )
    else:
        logfire.info("Generating technical RAG response.")
        full_context = ""

        for doc in state["documents"]:
            separator = "\n\n" if full_context else ""
            if len(full_context) + len(separator) + len(doc) <= MAX_CONTEXT_CHARS:
                full_context += separator + doc
            else:
                logfire.warning("Context truncated to fit the model prompt budget.")
                break

        prompt = (
            f"You are a Senior Technical Architect focused on {SUPPORTED_TOPICS}. "
            "Answer only in-scope questions using the technical context provided. "
            "If the question is outside scope, use the standard refusal. If the context "
            "does not support an in-scope answer, say what information is missing.\n\n"
            f"Technical context:\n{full_context or '(no relevant documents found)'}\n\n"
            f"Recent conversation:\n{history_str or '(none)'}\n\n"
            f"User question:\n{user_msg}"
        )

    with logfire.span("✍️ LLM Synthesis"):
        try:
            response = _generate_response(prompt)
            content = response.choices[0].message.content
            cache_status = extract_cache_status(response)
            is_cache_hit = cache_status == "HIT"

            if is_cache_hit:
                logfire.info("⚡ Gateway Cache Hit — response served from Portkey cache.")
                plan_update = state["plan"] + ["Cache: Hit ⚡"]
                status = "Cache hit — instant response."
            else:
                logfire.info("✅ Response synthesised via LLM.")
                plan_update = state["plan"]
                status = "Response generated."

            return {
                "final_answer": content,
                "status": status,
                "plan": plan_update,
                "messages": [{"role": "assistant", "content": content}],
            }

        except Exception as e:
            logfire.error(f"LLM Generation failed after retries: {e}")
            raise e


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    reraise=True,
    before_sleep=before_sleep_log(logfire, "warning"),
)
def _generate_response(prompt: str):
    """Call the LLM gateway with retry logic and optional provider fallback."""
    return chat_completion(
        [{"role": "user", "content": prompt}],
        feature="responder",
    )
