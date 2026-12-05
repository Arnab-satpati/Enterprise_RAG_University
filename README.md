# Document-grounded RAG (Free University Pilot)

A production-grade RAG system built with **LangGraph**, **Groq free tier** (OpenAI-compatible),
**Jina AI Embeddings/Reranker**, and **Qdrant Cloud**. It distinguishes between technical
"True Data" and random "Noisy Data" using semantic re-ranking, history-aware planning, and
NeMo Guardrails for input/output safety. Users can also upload a private session knowledge
base, so answers are no longer limited to the built-in Kubernetes and enterprise corpus.

The recommended deployment is **100% free and requires no credit card**: a new GitHub
repository, **Render free web service** (API), Streamlit Community Cloud (UI), Qdrant
Cloud, Jina, and Groq. AWS/GCP/Hugging Face paid plans are not used on the live path.

## Key Features

- **Agentic Intelligence**: LangGraph for cyclic reasoning, multi-step planning, and conversation memory.
- **Guardrails**: NeMo blocks jailbreaks, credential disclosure, and unsafe cyber requests before retrieval.
- **LLM Gateway**: Provider-agnostic routing with Groq primary and Gemini fallback; Portkey remains optional.
- **Document Search**: Qdrant searches the shared corpus and only the current session's private uploads.
- **Jina AI Embeddings**: `jina-embeddings-v3` (1024-dim) via Jina API; local `mxbai` fallback is optional and disabled in the production image.
- **Document Uploads**: PDF, HTML, TXT, DOCX, and PPTX files up to 10 MB can be uploaded, replaced, and deleted from the UI; uploads expire after 7 days.
- **Document Parsing**: PDF, HTML, TXT, DOCX, and PPTX are parsed by the API — no external OCR service.
- **Observability**: Full trace nesting with **Pydantic Logfire** and **LangSmith** across every agent node.
- **Metrics**: Prometheus `/metrics` endpoint with custom RAG and guardrails counters.
- **Synchronous `/query`**: The LangGraph pipeline runs directly inside the `/query` endpoint and returns the final answer.
- **API Safety**: Bearer auth, per-IP rate limiting, per-user daily cap, CORS allowlist, and thread namespacing.
- **Evaluation Suite**: RAGAS-powered eval pipeline (6 metrics) with a Streamlit demo app, headless runner, and threshold gates.
- **Free Deployment**: Render free web service API + Streamlit Cloud UI + GitHub Actions.

---

## Agent Intelligence Flow

```mermaid
graph TD
    User((User)) --> UI[Streamlit UI]
    UI --> API[FastAPI /query]
    API --> Guard{NeMo Guardrails}
    Guard -->|Blocked| UI
    Guard -->|Pass| Planner{Planner Node}
    Planner -->|Conversational| Responder[Responder Node]
    Planner -->|Technical| Retriever[Retriever Node]
    Retriever --> Reranker[Jina AI Reranker API]
    Reranker --> Responder
    Responder --> UI
    Responder -.-> Memory[(LangGraph MemorySaver)]
```

---

## Project Structure

```text
├── app/
│   ├── agents/
│   │   └── nodes/       # Planner, Retriever, Responder LangGraph nodes
│   ├──     gateway/         # Provider-agnostic LLM gateway (Groq primary, Gemini fallback)
│   ├── guardrails/      # NeMo Guardrails input/output filtering
│   ├── ingestion/
│   │   ├── chunking/    # Paragraph-based text splitter (1500 char max)
│   │   └── loaders/     # Local parsers — PDF (pypdf), HTML, TXT, DOCX, PPTX
│   ├── services/
│   │   └── retrieval/   # Jina AI embeddings + Qdrant search + Jina AI reranking
│   ├── config.py        # Centralized environment variable management
│   └── main.py          # FastAPI entrypoint — guardrails gate + /query endpoint
├── evals/               # RAGAS evaluation suite + Streamlit 3-tab demo
├── ui/                  # Streamlit chat interface with reasoning step transparency
├── processed_data/      # Auto-generated — parsed & chunked JSON output per document
├── DOCS/                # Architectural and operational guides
├── DATA/                # Sample datasets (True vs Noisy documentation)
├── Dockerfile           # Slim production image for Render (PORT-aware)
└── requirements-prod.txt # Runtime-only deps (no torch/streamlit)
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Orchestration | LangChain + LangGraph |
| LLMs | Groq `openai/gpt-oss-120b` + Gemini `gemini-2.5-flash` fallback (free tiers); optional Portkey/OpenAI |
| Guardrails | NeMo Guardrails |
| Vector DB | Qdrant Cloud |
| Reranking | Jina AI Reranker API (`jina-reranker-v3`) |
| Embeddings | Jina AI `jina-embeddings-v3` (1024-dim); optional local mxbai fallback |
| Document Parsing | pypdf + pdfplumber (local, no OCR service) |
| Observability | Pydantic Logfire + LangSmith |
| Evaluation | RAGAS + custom Tool Correctness (Jaccard) |
| API hosting | Render free web service (Docker) |
| UI hosting | Streamlit Community Cloud |
| CI/CD | GitHub Actions |

---

## Getting Started

### 1. Install dependencies

```powershell
python -m venv tenvv
.\tenvv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

Create a `.env` file with the following keys (free mode):

```env
# Free LLM providers
FREE_MODE = true
LLM_PROVIDER = groq
LLM_PRIMARY_MODEL = openai/gpt-oss-120b
LLM_FALLBACK_PROVIDER = gemini
LLM_FALLBACK_MODEL = gemini-2.5-flash
GROQ_API_KEY = "..."
GEMINI_API_KEY = "..."

# Jina AI Embeddings + Reranker API
JINA_API_KEY = "..."

# Vector DB
QDRANT_API_KEY = "..."
QDRANT_URL = "https://your-cluster.cloud.qdrant.io:6333"

# Optional persistence (falls back to MemorySaver / in-memory limiter)
NEON_DB_URL = ""
UPSTASH_REDIS_REST_URL = ""
UPSTASH_REDIS_REST_TOKEN = ""

# API safety
RAG_API_KEY = ""                       # set in production to require bearer auth
RATE_LIMIT_PER_MINUTE = 20
DAILY_REQUEST_CAP = 500
ALLOW_LOCAL_EMBEDDING_FALLBACK = false # production image has no torch

# Observability
LOGFIRE_TOKEN = ""
LANGSMITH_API_KEY = ""
LANGSMITH_PROJECT = "enterprise_rag"
LANGSMITH_TRACING = true
LANGSMITH_ENDPOINT = https://api.smith.langchain.com

# Backend (for Streamlit UI / evals)
BACKEND_URL = "http://localhost:8000"
```

### 3. Run data ingestion

Parses all documents in `DATA/`, chunks them, saves metadata to `processed_data/`, and indexes vectors into Qdrant.

```powershell
python -m app.ingestion.processor DATA --wipe
```

> Pass `--wipe` to drop and recreate the Qdrant collection. Omit it to append to an existing collection.

### 4. Launch the app

The `/query` endpoint runs the LangGraph pipeline synchronously. Neon and Upstash are
optional; without them the API uses `MemorySaver` and in-memory rate limiting.

> **Tip:** You can verify all external connections before starting the server:
> ```bash
> python -m app.services.health.connection_checker
> ```

```powershell
# Terminal 1 — FastAPI backend
uvicorn app.main:app --reload --port 8000

# Terminal 2 — Streamlit UI
streamlit run ui/st_cloud_ui.py
```

### 5. Manage your documents

The Streamlit sidebar includes **Your documents**. Upload PDF, TXT, HTML, DOCX, or PPTX
files up to 10 MB each. Uploads are private to the current Streamlit session, replace a
same-name file for that session, and can be deleted from the sidebar. They expire after
7 days. Answers can use both the shared Qdrant corpus and the current session's uploads.

The API also exposes authenticated document management endpoints:

```powershell
curl -X POST "http://localhost:8000/documents" `
  -H "Authorization: Bearer $env:RAG_API_KEY" `
  -H "X-User-Id: demo-session-id" `
  -F "file=@notes.pdf"

curl "http://localhost:8000/documents" `
  -H "Authorization: Bearer $env:RAG_API_KEY" `
  -H "X-User-Id: demo-session-id"

curl -X DELETE "http://localhost:8000/documents/<document-id>" `
  -H "Authorization: Bearer $env:RAG_API_KEY" `
  -H "X-User-Id: demo-session-id"
```

Use the same session ID for document upload, listing, deletion, and `/query`. The
deployed UI generates this ID per app session; it is not an account identity.

### 6. Query the API

```powershell
curl -X POST "http://localhost:8000/query" `
  -H "Content-Type: application/json" `
  -H "Authorization: Bearer $env:RAG_API_KEY" `
  -H "X-User-Id: student-1" `
  -d '{"q": "How do I start Redis for a Kubernetes work queue?", "thread_id": "user-1"}'

# Response: {"question": "...", "answer": "...", "thought_process": [...], "status": "...", "sources": [...]}
```

### 7. Run the eval suite

```powershell
# Headless CLI runner (requires backend + BACKEND_URL/RAG_API_KEY)
python -m evals.run_evals --metrics --fail-under

# Or use the Streamlit demo
streamlit run evals/app.py
```

The judge defaults to Groq/Gemini free tiers. Configure `JUDGE_PROVIDER`, `JUDGE_MODEL`,
`JUDGE_BASE_URL`, and `JUDGE_API_KEY` to override.

### 7. Run tests locally

```powershell
# Lint + format checks
ruff check app tests evals scripts ui
ruff format --check app tests evals scripts ui

# Unit tests
$env:LOGFIRE_IGNORE_NO_CONFIG=1
pytest tests/
```

## Free Deployment (no credit card)

See **[SETUP_REQUIRED.md](SETUP_REQUIRED.md)** for the one-time human checklist. See
**[UNIVERSITY_PILOT_PACK.md](UNIVERSITY_PILOT_PACK.md)** for the demo script, access
instructions, evaluation commands, free-tier cost sheet, and privacy notes to share
with a university.

In short:

1. Create a new empty GitHub repository and push the `university-free-demo` branch.
2. Render reads `render.yaml` and deploys the FastAPI API as a free Docker web service.
3. Streamlit Community Cloud runs `ui/st_cloud_ui.py` and reads `BACKEND_URL`, `RAG_API_KEY`,
   and `UI_ACCESS_CODE` from its secrets.
4. Set runtime secrets in Render; GitHub holds only scheduled-workflow values.
5. Ingest the corpus once with `python -m app.ingestion.processor DATA --wipe`.
6. Nightly evals (`eval.yml`) and keepalive (`keepalive.yml`) run on GitHub Actions.

Hugging Face Docker Spaces now require a paid plan, so Render is the free replacement.
Render free services sleep after 15 idle minutes; open the API once before a demo.

Local parity with Docker: `docker compose -f docker-compose.free.yml up --build` (optional;
the live site does not require a local server).

---

*Built for High-Scale Enterprise Document Intelligence — deployed free for university pilots.*
