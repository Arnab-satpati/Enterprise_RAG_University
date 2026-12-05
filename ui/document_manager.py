import requests
import streamlit as st

SUPPORTED_UPLOAD_TYPES = ["pdf", "txt", "html", "htm", "docx", "pptx"]
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def _request_headers(api_key: str, user_id: str) -> dict[str, str]:
    headers = {"X-User-Id": user_id}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _load_documents(backend_url: str, headers: dict[str, str]) -> list[dict]:
    response = requests.get(f"{backend_url}/documents", headers=headers, timeout=30)
    response.raise_for_status()
    return response.json()["documents"]


def render_document_manager(backend_url: str, api_key: str, user_id: str) -> None:
    """Render upload, list, and delete controls for the current app session."""
    headers = _request_headers(api_key, user_id)
    documents_key = f"uploaded_documents:{user_id}"
    error_key = f"uploaded_documents_error:{user_id}"

    with st.sidebar.expander("📚 Your documents", expanded=False):
        st.caption("Uploads are private to this session, replace same-name files, and expire after 7 days.")
        files = st.file_uploader(
            "Add documents",
            type=SUPPORTED_UPLOAD_TYPES,
            accept_multiple_files=True,
            key=f"document_upload:{user_id}",
        )
        if st.button("Upload selected files", disabled=not files, key=f"upload_documents:{user_id}"):
            for uploaded_file in files:
                if uploaded_file.size > MAX_UPLOAD_BYTES:
                    st.error(f"Could not upload {uploaded_file.name}: documents must be 10 MB or smaller.")
                    continue
                try:
                    response = requests.post(
                        f"{backend_url}/documents",
                        headers=headers,
                        files={
                            "file": (
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                uploaded_file.type or "application/octet-stream",
                            )
                        },
                        timeout=180,
                    )
                    response.raise_for_status()
                    result = response.json()["document"]
                    st.success(f"Uploaded {result['filename']} ({result['chunks']} chunks).")
                except requests.HTTPError as e:
                    detail = e.response.text[:250] if e.response is not None else str(e)
                    st.error(f"Could not upload {uploaded_file.name}: {detail}")
                except requests.RequestException as e:
                    st.error(f"Could not upload {uploaded_file.name}: {e}")

        try:
            st.session_state[documents_key] = _load_documents(backend_url, headers)
            st.session_state[error_key] = None
        except requests.RequestException as e:
            if documents_key not in st.session_state:
                st.session_state[documents_key] = []
            st.session_state[error_key] = f"Could not load documents: {e}"

        if st.session_state.get(error_key):
            st.warning(st.session_state[error_key])

        for document in st.session_state[documents_key]:
            left, right = st.columns([4, 1])
            left.caption(
                f"{document['filename']} · {document['chunks']} chunks · expires {document['expires_at'][:10]}"
            )
            if right.button("Delete", key=f"delete_document:{user_id}:{document['document_id']}"):
                try:
                    response = requests.delete(
                        f"{backend_url}/documents/{document['document_id']}",
                        headers=headers,
                        timeout=30,
                    )
                    response.raise_for_status()
                    st.session_state[documents_key] = [
                        current
                        for current in st.session_state[documents_key]
                        if current["document_id"] != document["document_id"]
                    ]
                    st.success(f"Deleted {document['filename']}.")
                except requests.HTTPError as e:
                    detail = e.response.text[:250] if e.response is not None else str(e)
                    st.error(f"Could not delete {document['filename']}: {detail}")
                except requests.RequestException as e:
                    st.error(f"Could not delete {document['filename']}: {e}")
