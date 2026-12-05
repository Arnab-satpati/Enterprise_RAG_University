import threading
import time

import logfire
from qdrant_client import QdrantClient
from qdrant_client.http import models
from tenacity import before_sleep_log, retry, stop_after_attempt, wait_exponential

from app.config import settings
from app.services.retrieval.embedding import embed_query

# Initialize Qdrant Client
client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)
_cleanup_lock = threading.Lock()
_payload_index_lock = threading.Lock()
_last_expired_cleanup = 0.0
_cleanup_worker_started = False
_EXPIRED_CLEANUP_INTERVAL_SECONDS = 3600

_PRIVATE_DOCUMENT_INDEXES = {
    "owner_id": models.PayloadSchemaType.KEYWORD,
    "document_id": models.PayloadSchemaType.KEYWORD,
    "source_key": models.PayloadSchemaType.KEYWORD,
    "expires_at": models.PayloadSchemaType.FLOAT,
}


def _visibility_filter(user_id: str | None, now: float | None = None) -> models.Filter:
    """Include shared legacy points and this session's unexpired uploads only."""
    should: list[models.Condition] = [models.IsEmptyCondition(is_empty=models.PayloadField(key="owner_id"))]
    if user_id:
        current_time = now if now is not None else time.time()
        should.append(
            models.Filter(
                must=[
                    models.FieldCondition(key="owner_id", match=models.MatchValue(value=user_id)),
                    models.FieldCondition(key="expires_at", range=models.Range(gt=current_time)),
                ]
            )
        )
    return models.Filter(should=should)


def ensure_private_document_indexes() -> None:
    """Create indexes required by private-document filters on the shared collection."""
    with _payload_index_lock:
        if not client.collection_exists(settings.QDRANT_COLLECTION):
            return

        payload_schema = client.get_collection(settings.QDRANT_COLLECTION).payload_schema or {}
        for field_name, field_schema in _PRIVATE_DOCUMENT_INDEXES.items():
            index = payload_schema.get(field_name)
            if index is None:
                client.create_payload_index(
                    collection_name=settings.QDRANT_COLLECTION,
                    field_name=field_name,
                    field_schema=field_schema,
                    wait=True,
                )
            elif index.data_type != field_schema:
                raise RuntimeError(
                    f"Qdrant payload field {field_name!r} has index type {index.data_type!r}; "
                    f"expected {field_schema!r}."
                )


def delete_expired_user_documents(now: float | None = None, force: bool = False) -> None:
    """Delete expired uploads at most hourly; search filters hide them immediately."""
    global _last_expired_cleanup
    current_time = now if now is not None else time.time()
    with _cleanup_lock:
        if not force and current_time - _last_expired_cleanup < _EXPIRED_CLEANUP_INTERVAL_SECONDS:
            return
        try:
            if client.collection_exists(settings.QDRANT_COLLECTION):
                client.delete(
                    collection_name=settings.QDRANT_COLLECTION,
                    points_selector=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="expires_at",
                                range=models.Range(lte=current_time),
                            )
                        ]
                    ),
                    wait=True,
                )
            _last_expired_cleanup = current_time
        except Exception as e:
            logfire.error(f"Expired document cleanup failed: {e}")


def _expired_document_cleanup_worker() -> None:
    while True:
        time.sleep(_EXPIRED_CLEANUP_INTERVAL_SECONDS)
        delete_expired_user_documents(force=True)


def start_expired_document_cleanup() -> None:
    """Run an immediate cleanup and start a low-cost hourly expiry sweep."""
    global _cleanup_worker_started
    ensure_private_document_indexes()
    delete_expired_user_documents(force=True)
    with _cleanup_lock:
        if _cleanup_worker_started:
            return
        _cleanup_worker_started = True
        threading.Thread(
            target=_expired_document_cleanup_worker,
            name="expired-document-cleanup",
            daemon=True,
        ).start()


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    reraise=True,
    before_sleep=before_sleep_log(logfire, "warning"),
)
def _search_enterprise_knowledge(query: str, limit: int = 8, user_id: str | None = None):
    """Internal search with retry logic."""
    delete_expired_user_documents()
    query_vector = embed_query(query)

    # Using query_points - the modern standard for Qdrant
    response = client.query_points(
        collection_name=settings.QDRANT_COLLECTION,
        query=query_vector,
        limit=limit,
        with_payload=True,  # JSON
        query_filter=_visibility_filter(user_id),
    )

    results = []
    for res in response.points:
        results.append(
            {"content": res.payload.get("text", ""), "source": res.payload.get("source", "Unknown"), "score": res.score}
        )

    return results


def search_enterprise_knowledge(query: str, limit: int = 8, user_id: str | None = None):
    """
    Search shared and session-private knowledge-base documents.
    Uses the modern query_points interface. Retries transient failures
    and gracefully degrades to an empty result set on persistent failure.
    """
    try:
        return _search_enterprise_knowledge(query, limit=limit, user_id=user_id)
    except Exception as e:
        logfire.error(f"❌ Qdrant Search Failed after retries: {e}")
        return []
