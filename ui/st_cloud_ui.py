import os
import time
import uuid

import logfire
import requests
import streamlit as st

from ui.document_manager import render_document_manager


def _secret(key: str, default: str = "") -> str:
    """Read from Streamlit secrets first, then environment variables."""
    try:
        value = st.secrets.get(key)
    except Exception:
        value = None
    return str(value if value is not None else os.getenv(key, default))


BACKEND_URL = _secret("BACKEND_URL", "https://university-rag-api.onrender.com").rstrip("/")
RAG_API_KEY = _secret("RAG_API_KEY")
UI_ACCESS_CODE = _secret("UI_ACCESS_CODE")
LOGFIRE_TOKEN = _secret("LOGFIRE_TOKEN")

try:
    logfire.configure(token=LOGFIRE_TOKEN or None)
    logfire.instrument_requests()  # propagates trace context to the FastAPI backend
    LOGFIRE_STATUS = "Connected & Tracing"
except Exception:
    LOGFIRE_STATUS = "Standby (No Token)"

st.set_page_config(
    page_title="Enterprise Agentic RAG",
    page_icon="🤖",
    layout="wide",
)

AI_AVATAR = "🤖"
USER_AVATAR = "👤"

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    logfire.info(f"✨ New User Session Created: {st.session_state.session_id}")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "authenticated" not in st.session_state:
    st.session_state.authenticated = not bool(UI_ACCESS_CODE)

if UI_ACCESS_CODE and not st.session_state.authenticated:
    st.title("🔐 University RAG Assistant")
    st.caption("Enter the access code shared by your course administrator.")
    with st.form("access_gate"):
        code = st.text_input("Access code", type="password")
        submitted = st.form_submit_button("Enter", type="primary")
    if submitted:
        if code == UI_ACCESS_CODE:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Invalid access code.")
    st.stop()

with st.sidebar:
    st.title("📚 Document RAG")
    st.markdown("---")
    st.caption(f"Backend: `{BACKEND_URL}`")
    render_document_manager(BACKEND_URL, RAG_API_KEY, st.session_state.session_id)

    st.markdown("---")
    st.success(f"Logfire: {LOGFIRE_STATUS}")
    st.info(f"Memory ID: {st.session_state.thread_id[:8]}")

    if st.button("🗑️ Clear History & Memory", width="stretch", type="primary"):
        logfire.warning(f"🗑️ Memory Wipe Triggered for thread: {st.session_state.thread_id}")
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

    if UI_ACCESS_CODE:
        if st.button("Log out", width="stretch"):
            st.session_state.authenticated = False
            st.rerun()

st.title("🤖 Personal Document RAG Assistant")

for message in st.session_state.messages:
    avatar = AI_AVATAR if message["role"] == "assistant" else USER_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask about your documentation..."):
    with logfire.span("💬 User Chat Interaction", user_query=prompt, session_id=st.session_state.session_id):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=AI_AVATAR):
            data = {}
            with st.status("🔍 Agent is thinking...", expanded=True) as status:
                try:
                    headers = {
                        "Content-Type": "application/json",
                        "X-User-Id": st.session_state.session_id,
                    }
                    if RAG_API_KEY:
                        headers["Authorization"] = f"Bearer {RAG_API_KEY}"

                    with logfire.span("📡 Calling RAG Backend"):
                        response = requests.post(
                            f"{BACKEND_URL}/query",
                            json={"q": prompt, "thread_id": st.session_state.thread_id},
                            headers=headers,
                            timeout=120,
                        )

                        if response.status_code == 429:
                            detail = response.json().get("message", "Daily request cap reached.")
                            status.update(label="⏳ Daily limit reached", state="error")
                            st.warning(detail)
                            st.stop()

                        if response.status_code != 200:
                            status.update(label="❌ Backend error", state="error")
                            st.error(f"Backend Error: {response.status_code} - {response.text[:300]}")
                            st.stop()

                        data = response.json()

                    steps = data.get("thought_process", [])
                    for step in steps:
                        st.markdown(f"⚙️ {step}", unsafe_allow_html=False)

                    status.update(label="✅ Answer Synthesized", state="complete", expanded=False)

                except requests.exceptions.ConnectionError:
                    logfire.error("❌ UI-Backend Connection Failed")
                    status.update(label="❌ Connection Failed", state="error")
                    st.error(f"Backend offline at `{BACKEND_URL}`.")
                    st.stop()
                except Exception as e:
                    logfire.error(f"❌ UI-Backend request failed: {e}")
                    status.update(label="❌ Request Failed", state="error")
                    st.error("The backend request failed. Please try again.")
                    st.stop()

            answer_placeholder = st.empty()
            full_answer = data.get("answer", "No response.")

            curr_text = ""
            for char in full_answer:
                curr_text += char
                answer_placeholder.markdown(curr_text + "▌")
                time.sleep(0.005)
            answer_placeholder.markdown(full_answer)

            sources = data.get("sources", [])
            if sources:
                with st.expander(f"📄 Retrieved Context ({len(sources)} chunks)"):
                    for i, source in enumerate(sources):
                        st.caption(f"Chunk {i + 1}")
                        st.info(source)
            else:
                st.caption("ℹ️ No context retrieved — conversational response.")

            st.session_state.messages.append({"role": "assistant", "content": full_answer})
            logfire.info("✅ Chat cycle completed successfully.")
