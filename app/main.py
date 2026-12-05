# ============================================================
# CRITICAL: logfire MUST be configured before ALL other imports
# so that spans from all modules are captured from the start.
# ============================================================
import logfire

from app.config import settings

# Logfire v2 EU tokens start with "pylf_v2_eu_" and must send spans to the
# EU endpoint. If no base URL is configured, infer it from the token prefix
# so the same .env works locally and inside Docker without manual overrides.
_logfire_base_url = settings.LOGFIRE_BASE_URL
if not _logfire_base_url and settings.LOGFIRE_TOKEN:
    if settings.LOGFIRE_TOKEN.startswith("pylf_v2_eu_"):
        _logfire_base_url = "https://logfire-eu.pydantic.dev"

if settings.LOGFIRE_TOKEN:
    logfire.configure(
        token=settings.LOGFIRE_TOKEN,
        advanced=logfire.AdvancedOptions(base_url=_logfire_base_url) if _logfire_base_url else None,
    )

# Now safe to import app modules - logfire is already active
import logging
import os
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel

from app.agents.graph import build_graph
from app.guardrails import guard, initialize_rails
from app.health import router as health_router
from app.ingestion.loaders import SUPPORTED_FILE_EXTENSIONS
from app.logging import set_request_id
from app.services.health.connection_checker import check_all_connections, log_connection_summary
from app.services.retrieval.document_service import (
    delete_user_document,
    ingest_user_document,
    list_user_documents,
)
from app.services.retrieval.qdrant_service import start_expired_document_cleanup

logger = logging.getLogger(__name__)

# Custom Prometheus metrics
RAG_REQUESTS_TOTAL = Counter(
    "rag_requests_total",
    "Total number of /query requests",
    ["status"],
)
RAG_REQUEST_DURATION = Histogram(
    "rag_request_duration_seconds",
    "Latency of /query requests in seconds",
)
GUARDRAILS_BLOCKS_TOTAL = Counter(
    "guardrails_blocks_total",
    "Number of requests blocked or allowed by guardrails",
    ["blocked"],
)

_security = HTTPBearer(auto_error=False)


def _init_rate_limiter():
    """Initialize rate limiting. Use Redis in production; fall back to in-memory storage locally."""
    from limits.storage import RedisStorage
    from slowapi import Limiter
    from slowapi.errors import RateLimitExceeded
    from slowapi.extension import _rate_limit_exceeded_handler
    from slowapi.util import get_remote_address

    if not settings.redis_url:
        app.state.limiter = Limiter(key_func=get_remote_address)
        app.state.rate_limiter_storage = "memory"
        app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
        logfire.info("🚦 Rate limiting initialized in-memory (Upstash not configured).")
        return True

    try:
        storage = RedisStorage(settings.redis_url)
        # `storage.check()` returns False silently on some failures; ping the
        # underlying Redis client so we only use Redis when it is really reachable.
        if not storage.check() or not storage.storage.ping():
            raise ConnectionError("Redis did not respond to ping")
        app.state.limiter = Limiter(key_func=get_remote_address, storage_uri=settings.redis_url)
        app.state.rate_limiter_storage = "redis"
        logfire.info("🚦 Rate limiting initialized via Redis.")
    except Exception as e:
        app.state.limiter = Limiter(key_func=get_remote_address)
        app.state.rate_limiter_storage = "memory"
        logfire.warning(f"⚠️ Redis unavailable ({e}); using in-memory rate limiting.")

    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    return True


def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(_security)):
    """
    Require a valid bearer token when RAG_API_KEY is configured.
    In development, omit RAG_API_KEY to disable authentication.
    """
    if not settings.API_KEY:
        # Development mode: no API key required.
        return None

    if not credentials or credentials.credentials != settings.API_KEY:
        logfire.warning("🔒 Unauthorized /query request: invalid or missing API key.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials


def _get_limiter_rule(times: int, seconds: int) -> str:
    """Convert times/seconds into a slowapi limit string, e.g. '20/minute'."""
    if seconds % 60 == 0:
        return f"{times}/{seconds // 60}minute"
    if seconds % 3600 == 0:
        return f"{times}/{seconds // 3600}hour"
    return f"{times}/{seconds}second"


class _AppLimiter:
    """
    Thin wrapper around the Limiter instance that is initialized at startup.
    Allows routes to be decorated at import time while the real limiter
    (Redis-backed or in-memory) is configured in startup_event.
    """

    def limit(self, rule_or_callable):
        def decorator(func):
            import functools

            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                limiter = getattr(app.state, "limiter", None)
                if limiter is None:
                    return func(*args, **kwargs)

                rule = rule_or_callable() if callable(rule_or_callable) else rule_or_callable
                # Build the slowapi wrapper at request time so the limiter
                # instance and storage backend are always current.
                return limiter.limit(rule)(func)(*args, **kwargs)

            return wrapper

        return decorator


app_limiter = _AppLimiter()


def rate_limit(times: int = None, seconds: int = None):
    """
    Decorator factory that applies slowapi rate limiting using the limiter
    initialized at startup. Falls back to a no-op if the limiter is missing.
    The rule is resolved at request time so settings can be overridden in tests.
    """

    def _resolve_rule() -> str:
        t = times or settings.RATE_LIMIT_PER_MINUTE
        s = seconds or 60
        return _get_limiter_rule(t, s)

    return app_limiter.limit(_resolve_rule)


MAX_DOCUMENT_UPLOAD_BYTES = 10 * 1024 * 1024


def _validate_user_id(user_id: str | None) -> str:
    if not user_id or not user_id.strip() or len(user_id) > 128:
        raise HTTPException(status_code=400, detail="A valid X-User-Id session header is required.")
    return user_id.strip()


def _safe_upload_filename(filename: str | None) -> str:
    normalized = (filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not normalized or len(normalized) > 255 or any(ord(character) < 32 for character in normalized):
        raise HTTPException(status_code=400, detail="A valid document filename is required.")
    extension = normalized.rsplit(".", 1)[-1].lower() if "." in normalized else ""
    if extension not in SUPPORTED_FILE_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_FILE_EXTENSIONS))
        raise HTTPException(status_code=415, detail=f"Unsupported document type. Supported types: {supported}.")
    return normalized


# Initialize FastAPI
app = FastAPI(title="Document RAG API", version=settings.APP_VERSION)
app.include_router(health_router)

if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )


@app.middleware("http")
async def security_headers(request: Request, call_next):
    """Add conservative security headers to every response."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response


# Per-user daily request cap (in-memory; one free HF Space instance).
_daily_lock = threading.Lock()
_daily_counts: dict[str, tuple[str, int]] = {}


def _check_daily_cap(user_id: str) -> bool:
    """Return False when the user has exceeded DAILY_REQUEST_CAP for today."""
    if settings.DAILY_REQUEST_CAP <= 0:
        return True
    today = datetime.now(timezone.utc).date().isoformat()
    with _daily_lock:
        day, count = _daily_counts.get(user_id, (today, 0))
        if day != today:
            day, count = today, 0
        if count >= settings.DAILY_REQUEST_CAP:
            _daily_counts[user_id] = (day, count)
            return False
        _daily_counts[user_id] = (day, count + 1)
        return True


# Expose Prometheus metrics at /metrics with default request instrumentation.
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


@app.on_event("startup")
def startup_event():
    initialize_rails()

    # Build the agent graph with the production checkpointer (Postgres by default).
    app.state.rag_agent = build_graph()

    app.state.rate_limiter_enabled = _init_rate_limiter()

    if settings.FREE_MODE:
        logfire.info(
            "🆓 Free mode enabled",
            provider=settings.LLM_PROVIDER,
            model=settings.LLM_PRIMARY_MODEL,
        )

    # Verify all external dependencies are reachable.
    connection_results = check_all_connections()
    all_healthy = log_connection_summary(connection_results)
    start_expired_document_cleanup()
    if settings.STRICT_STARTUP and not all_healthy:
        failed = [name for name, r in connection_results.items() if r.critical and not r.healthy]
        raise RuntimeError(f"STRICT_STARTUP enabled; failing critical services: {', '.join(failed)}")

    if not settings.API_KEY:
        logfire.warning("🔓 RAG_API_KEY is not set — /query is open to anyone. Set it in production.")


class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"


@app.get("/")
def home():
    return {"message": "Document-grounded RAG API is live."}


@app.get("/version")
def version():
    """Expose deploy metadata for CI/CD and the UI."""
    return {
        "version": settings.APP_VERSION,
        "free_mode": settings.FREE_MODE,
        "provider": settings.LLM_PROVIDER,
    }


@app.get("/graph")
def get_graph_image(_api_key: str = Depends(verify_api_key)):
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = app.state.rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}


@app.post("/query")
@rate_limit()
def query(
    request: Request,
    body: QueryRequest,
    _api_key: str = Depends(verify_api_key),
):
    """
    Runs the LangGraph RAG pipeline synchronously.
    Returns the final answer, thought process, status, and sources.
    """
    q = body.q
    user_id = request.headers.get("X-User-Id")
    if user_id is not None:
        user_id = _validate_user_id(user_id)
    thread_owner = user_id or "anonymous"
    if not _check_daily_cap(thread_owner):
        RAG_REQUESTS_TOTAL.labels(status="capped").inc()
        return JSONResponse(
            status_code=429,
            content={"status": "error", "message": "Daily request cap reached. Please try again tomorrow."},
        )

    raw_thread_id = body.thread_id or "default"
    thread_id = f"{thread_owner}:{raw_thread_id}"
    request_id = str(uuid.uuid4())
    set_request_id(request_id)

    start = time.perf_counter()
    with logfire.span("🔍 /query", request_id=request_id, thread_id=thread_id):
        # Gate: run guardrails synchronously so blocked requests never run the graph.
        rail_fired, rail_response = guard(q)
        if rail_fired:
            GUARDRAILS_BLOCKS_TOTAL.labels(blocked="true").inc()
            RAG_REQUESTS_TOTAL.labels(status="blocked").inc()
            RAG_REQUEST_DURATION.observe(time.perf_counter() - start)
            logfire.info("🛡️ Request blocked by guardrails", request_id=request_id, thread_id=thread_id)
            return {
                "question": q,
                "answer": rail_response,
                "thought_process": ["Intent: Guardrails Fired", "Retrieval: Skipped"],
                "status": "Blocked by guardrails.",
                "sources": [],
            }

        GUARDRAILS_BLOCKS_TOTAL.labels(blocked="false").inc()

        try:
            rag_agent = app.state.rag_agent
            initial_state = {
                "messages": [{"role": "user", "content": q}],
                "current_query": q,
                "documents": [],
                "plan": ["Start"],
                "status": "Initializing Graph...",
                "user_id": user_id,
            }
            config = {"configurable": {"thread_id": thread_id}}
            final_output = rag_agent.invoke(initial_state, config=config)

            RAG_REQUESTS_TOTAL.labels(status="success").inc()
            RAG_REQUEST_DURATION.observe(time.perf_counter() - start)
            logfire.info(
                "✅ RAG pipeline completed",
                request_id=request_id,
                thread_id=thread_id,
            )
            return {
                "question": q,
                "answer": final_output.get("final_answer"),
                "thought_process": final_output.get("plan"),
                "status": final_output.get("status"),
                "sources": final_output.get("documents", []),
            }
        except Exception as e:
            RAG_REQUESTS_TOTAL.labels(status="error").inc()
            RAG_REQUEST_DURATION.observe(time.perf_counter() - start)
            logfire.error(
                f"❌ RAG pipeline failed: {e}",
                request_id=request_id,
                thread_id=thread_id,
            )
            return JSONResponse(
                status_code=500,
                content={
                    "request_id": request_id,
                    "status": "error",
                    "message": "Failed to process request. Please try again later.",
                },
            )


@app.post("/documents")
@rate_limit(times=10, seconds=60)
def upload_document(
    request: Request,
    file: UploadFile = File(...),
    user_id: str | None = Header(default=None, alias="X-User-Id"),
    _api_key: str = Depends(verify_api_key),
):
    """Upload a private document for this app session, replacing a same-name upload."""
    owner_id = _validate_user_id(user_id)
    filename = _safe_upload_filename(file.filename)
    contents = file.file.read(MAX_DOCUMENT_UPLOAD_BYTES + 1)
    if len(contents) > MAX_DOCUMENT_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Documents must be 10 MB or smaller.")
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded document is empty.")

    extension = filename.rsplit(".", 1)[-1].lower()
    temp_path = None
    try:
        descriptor, temp_path = tempfile.mkstemp(suffix=f".{extension}")
        with os.fdopen(descriptor, "wb") as temporary_file:
            temporary_file.write(contents)
        document = ingest_user_document(
            file_path=temp_path,
            filename=filename,
            owner_id=owner_id,
            size_bytes=len(contents),
        )
        return {"document": document}
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        logfire.error(f"Document upload processing failed: {e}")
        logger.exception("Document upload processing failed.")
        raise HTTPException(status_code=500, detail="The document could not be processed.") from e
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


@app.get("/documents")
@rate_limit(times=60, seconds=60)
def get_user_documents(
    request: Request,
    user_id: str | None = Header(default=None, alias="X-User-Id"),
    _api_key: str = Depends(verify_api_key),
):
    """List unexpired documents owned by the requesting app session."""
    return {"documents": list_user_documents(_validate_user_id(user_id))}


@app.delete("/documents/{document_id}")
@rate_limit(times=30, seconds=60)
def remove_user_document(
    request: Request,
    document_id: uuid.UUID,
    user_id: str | None = Header(default=None, alias="X-User-Id"),
    _api_key: str = Depends(verify_api_key),
):
    """Delete one document only if it belongs to the requesting app session."""
    if not delete_user_document(_validate_user_id(user_id), str(document_id)):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True}
