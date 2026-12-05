import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import logfire
from qdrant_client.http import models

from app.config import settings
from app.ingestion.chunking.splitter import chunk_text
from app.ingestion.loaders import parse_document
from app.services.retrieval.embedding import embed_texts, get_embedding_dim
from app.services.retrieval.qdrant_service import (
    client,
    delete_expired_user_documents,
    ensure_private_document_indexes,
)

DOCUMENT_RETENTION_SECONDS = 7 * 24 * 60 * 60
MAX_DOCUMENT_TEXT_CHARS = 500_000
SCROLL_PAGE_SIZE = 256


def _owner_filter(
    owner_id: str,
    document_id: str | None = None,
    source_key: str | None = None,
    active_only: bool = False,
) -> models.Filter:
    conditions: list[models.Condition] = [
        models.FieldCondition(key="owner_id", match=models.MatchValue(value=owner_id))
    ]
    if document_id is not None:
        conditions.append(models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)))
    if source_key is not None:
        conditions.append(models.FieldCondition(key="source_key", match=models.MatchValue(value=source_key)))
    if active_only:
        conditions.append(models.FieldCondition(key="expires_at", range=models.Range(gt=time.time())))
    return models.Filter(must=conditions)


def _scroll_points(
    points_filter: models.Filter,
    with_payload: bool = True,
):
    offset = None
    while True:
        records, offset = client.scroll(
            collection_name=settings.QDRANT_COLLECTION,
            scroll_filter=points_filter,
            limit=SCROLL_PAGE_SIZE,
            offset=offset,
            with_payload=with_payload,
            with_vectors=False,
        )
        yield from records
        if offset is None:
            break


def _ensure_collection() -> None:
    if not client.collection_exists(settings.QDRANT_COLLECTION):
        dimension = get_embedding_dim()
        try:
            client.create_collection(
                collection_name=settings.QDRANT_COLLECTION,
                vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
            )
        except Exception:
            if not client.collection_exists(settings.QDRANT_COLLECTION):
                raise
    ensure_private_document_indexes()


def ingest_user_document(file_path: str, filename: str, owner_id: str, size_bytes: int) -> dict:
    """Parse, embed, and index one private document, replacing this user's same-name upload."""
    if not owner_id:
        raise ValueError("A user session is required to upload documents.")

    text = parse_document(file_path, filename).strip()
    if not text:
        raise ValueError("No readable text was found in the document.")
    if len(text) > MAX_DOCUMENT_TEXT_CHARS:
        raise ValueError(f"Extracted document text exceeds the {MAX_DOCUMENT_TEXT_CHARS:,}-character limit.")

    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("No readable text was found in the document.")

    embeddings = embed_texts(chunks)
    if len(embeddings) != len(chunks):
        raise RuntimeError("Embedding provider returned an incomplete result.")

    _ensure_collection()
    delete_expired_user_documents()

    source_key = Path(filename).name.casefold()
    existing_ids = [
        point.id
        for point in _scroll_points(
            _owner_filter(owner_id=owner_id, source_key=source_key),
            with_payload=False,
        )
    ]

    document_id = str(uuid.uuid4())
    uploaded_at = datetime.now(timezone.utc)
    expires_at = uploaded_at + timedelta(seconds=DOCUMENT_RETENTION_SECONDS)
    points = [
        models.PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "text": chunk,
                "source": filename,
                "source_key": source_key,
                "source_type": "user_upload",
                "owner_id": owner_id,
                "document_id": document_id,
                "uploaded_at": uploaded_at.isoformat(),
                "expires_at": expires_at.timestamp(),
                "size_bytes": size_bytes,
            },
        )
        for chunk, vector in zip(chunks, embeddings, strict=True)
    ]

    client.upsert(
        collection_name=settings.QDRANT_COLLECTION,
        points=points,
        wait=True,
    )
    if existing_ids:
        client.delete(
            collection_name=settings.QDRANT_COLLECTION,
            points_selector=existing_ids,
            wait=True,
        )

    logfire.info(f"Indexed {len(points)} private document chunks.")
    return {
        "document_id": document_id,
        "filename": filename,
        "chunks": len(points),
        "size_bytes": size_bytes,
        "uploaded_at": uploaded_at.isoformat(),
        "expires_at": expires_at.isoformat(),
    }


def list_user_documents(owner_id: str) -> list[dict]:
    """Return unique, unexpired uploads belonging to one user session."""
    if not client.collection_exists(settings.QDRANT_COLLECTION):
        return []
    ensure_private_document_indexes()
    delete_expired_user_documents()

    documents: dict[str, dict] = {}
    for point in _scroll_points(_owner_filter(owner_id=owner_id, active_only=True)):
        payload = point.payload or {}
        document_id = payload.get("document_id")
        if not document_id:
            continue
        document = documents.setdefault(
            document_id,
            {
                "document_id": document_id,
                "filename": payload.get("source", "Unknown"),
                "chunks": 0,
                "size_bytes": payload.get("size_bytes", 0),
                "uploaded_at": payload.get("uploaded_at", ""),
                "expires_at": datetime.fromtimestamp(payload["expires_at"], timezone.utc).isoformat()
                if payload.get("expires_at")
                else "",
            },
        )
        document["chunks"] += 1

    return sorted(documents.values(), key=lambda document: document["uploaded_at"], reverse=True)


def delete_user_document(owner_id: str, document_id: str) -> bool:
    """Delete one document only when it belongs to the requesting user session."""
    if not client.collection_exists(settings.QDRANT_COLLECTION):
        return False
    ensure_private_document_indexes()
    points_filter = _owner_filter(owner_id=owner_id, document_id=document_id)
    records, _ = client.scroll(
        collection_name=settings.QDRANT_COLLECTION,
        scroll_filter=points_filter,
        limit=1,
        with_payload=False,
        with_vectors=False,
    )
    if not records:
        return False
    client.delete(
        collection_name=settings.QDRANT_COLLECTION,
        points_selector=points_filter,
        wait=True,
    )
    return True
