import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.http import models

from app import main
from app.services.retrieval import document_service, qdrant_service


def test_search_filter_includes_shared_and_current_session_only():
    visibility_filter = qdrant_service._visibility_filter("session-a", now=100)

    assert len(visibility_filter.should) == 2
    assert isinstance(visibility_filter.should[0], models.IsEmptyCondition)
    user_filter = visibility_filter.should[1]
    assert isinstance(user_filter, models.Filter)
    assert user_filter.must[0].match.value == "session-a"
    assert user_filter.must[1].range.gt == 100

    shared_only_filter = qdrant_service._visibility_filter(None, now=100)
    assert len(shared_only_filter.should) == 1


def test_private_document_payload_indexes_are_created_when_missing(monkeypatch):
    class FakeQdrant:
        def __init__(self):
            self.payload_schema = {}
            self.created_indexes = []

        def collection_exists(self, collection_name):
            return True

        def get_collection(self, collection_name):
            return SimpleNamespace(payload_schema=self.payload_schema)

        def create_payload_index(self, collection_name, field_name, field_schema, wait):
            self.created_indexes.append((field_name, field_schema, wait))
            self.payload_schema[field_name] = SimpleNamespace(data_type=field_schema)

    fake_qdrant = FakeQdrant()
    monkeypatch.setattr(qdrant_service, "client", fake_qdrant)
    monkeypatch.setattr(qdrant_service.settings, "QDRANT_COLLECTION", "test-documents")

    qdrant_service.ensure_private_document_indexes()
    qdrant_service.ensure_private_document_indexes()

    assert fake_qdrant.created_indexes == [
        ("owner_id", models.PayloadSchemaType.KEYWORD, True),
        ("document_id", models.PayloadSchemaType.KEYWORD, True),
        ("source_key", models.PayloadSchemaType.KEYWORD, True),
        ("expires_at", models.PayloadSchemaType.FLOAT, True),
    ]


def test_qdrant_returns_shared_and_unexpired_current_session_documents():
    local_qdrant = QdrantClient(":memory:")
    local_qdrant.create_collection(
        "test-documents",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    point_ids = {name: str(uuid.uuid4()) for name in ("shared", "own", "other", "expired")}
    local_qdrant.upsert(
        "test-documents",
        points=[
            models.PointStruct(id=point_ids["shared"], vector=[1.0, 0.0], payload={"text": "shared"}),
            models.PointStruct(
                id=point_ids["own"],
                vector=[1.0, 0.0],
                payload={"text": "own", "owner_id": "session-a", "expires_at": 200.0},
            ),
            models.PointStruct(
                id=point_ids["other"],
                vector=[1.0, 0.0],
                payload={"text": "other", "owner_id": "session-b", "expires_at": 200.0},
            ),
            models.PointStruct(
                id=point_ids["expired"],
                vector=[1.0, 0.0],
                payload={"text": "expired", "owner_id": "session-a", "expires_at": 99.0},
            ),
        ],
        wait=True,
    )
    try:
        results = local_qdrant.query_points(
            "test-documents",
            query=[1.0, 0.0],
            query_filter=qdrant_service._visibility_filter("session-a", now=100.0),
            limit=10,
        )
    finally:
        local_qdrant.close()

    assert {point.id for point in results.points} == {point_ids["shared"], point_ids["own"]}


def test_expired_uploads_are_deleted_from_qdrant(monkeypatch):
    local_qdrant = QdrantClient(":memory:")
    collection_name = "test-expiry"
    local_qdrant.create_collection(
        collection_name,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    point_ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    local_qdrant.upsert(
        collection_name,
        points=[
            models.PointStruct(
                id=point_ids[0],
                vector=[1.0, 0.0],
                payload={"owner_id": "session-a", "expires_at": 99.0},
            ),
            models.PointStruct(
                id=point_ids[1],
                vector=[1.0, 0.0],
                payload={"owner_id": "session-a", "expires_at": 200.0},
            ),
        ],
        wait=True,
    )
    monkeypatch.setattr(qdrant_service, "client", local_qdrant)
    monkeypatch.setattr(qdrant_service.settings, "QDRANT_COLLECTION", collection_name)
    monkeypatch.setattr(qdrant_service, "_last_expired_cleanup", 0.0)

    try:
        qdrant_service.delete_expired_user_documents(now=100, force=True)
        remaining, _ = local_qdrant.scroll(collection_name, limit=10, with_payload=False)
    finally:
        local_qdrant.close()

    assert {point.id for point in remaining} == {point_ids[1]}


def test_delete_user_document_cannot_delete_another_session_upload(monkeypatch):
    local_qdrant = QdrantClient(":memory:")
    collection_name = "test-delete"
    local_qdrant.create_collection(
        collection_name,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    point_ids = {name: str(uuid.uuid4()) for name in ("own", "other", "other-doc")}
    local_qdrant.upsert(
        collection_name,
        points=[
            models.PointStruct(
                id=point_ids["own"],
                vector=[1.0, 0.0],
                payload={"owner_id": "session-a", "document_id": "doc-a"},
            ),
            models.PointStruct(
                id=point_ids["other"],
                vector=[1.0, 0.0],
                payload={"owner_id": "session-b", "document_id": "doc-other"},
            ),
            models.PointStruct(
                id=point_ids["other-doc"],
                vector=[1.0, 0.0],
                payload={"owner_id": "session-a", "document_id": "doc-b"},
            ),
        ],
        wait=True,
    )
    monkeypatch.setattr(document_service, "client", local_qdrant)
    monkeypatch.setattr(document_service.settings, "QDRANT_COLLECTION", collection_name)
    monkeypatch.setattr(document_service, "ensure_private_document_indexes", lambda: None)

    try:
        assert not document_service.delete_user_document("session-a", "doc-other")
        assert document_service.delete_user_document("session-a", "doc-a")
        remaining, _ = local_qdrant.scroll(collection_name, limit=10, with_payload=False)
    finally:
        local_qdrant.close()

    assert {point.id for point in remaining} == {point_ids["other"], point_ids["other-doc"]}


def test_upload_replaces_same_filename_for_same_session(monkeypatch, tmp_path):
    class FakeQdrant:
        def __init__(self):
            self.deleted = []
            self.upserted = []

        def collection_exists(self, collection_name):
            return True

        def scroll(self, **kwargs):
            owner, source_key = kwargs["scroll_filter"].must
            assert owner.match.value == "session-a"
            assert source_key.match.value == "guide.txt"
            return [SimpleNamespace(id="old-point")], None

        def upsert(self, **kwargs):
            self.upserted.extend(kwargs["points"])

        def delete(self, **kwargs):
            self.deleted.append(kwargs["points_selector"])

    fake_qdrant = FakeQdrant()
    monkeypatch.setattr(document_service, "client", fake_qdrant)
    monkeypatch.setattr(document_service, "embed_texts", lambda chunks: [[0.1] for _ in chunks])
    monkeypatch.setattr(document_service, "delete_expired_user_documents", lambda: None)
    monkeypatch.setattr(document_service, "ensure_private_document_indexes", lambda: None)

    file_path = tmp_path / "guide.txt"
    file_path.write_text("A document about custom knowledge bases.", encoding="utf-8")
    result = document_service.ingest_user_document(
        str(file_path),
        "guide.txt",
        "session-a",
        size_bytes=file_path.stat().st_size,
    )

    assert result["filename"] == "guide.txt"
    assert result["chunks"] == 1
    assert fake_qdrant.deleted == [["old-point"]]
    payload = fake_qdrant.upserted[0].payload
    assert payload["owner_id"] == "session-a"
    assert payload["source"] == "guide.txt"
    uploaded_at = datetime.fromisoformat(payload["uploaded_at"])
    expires_at = datetime.fromisoformat(result["expires_at"])
    assert expires_at - uploaded_at == timedelta(days=7)


def test_list_user_documents_groups_chunks_and_filters_by_session(monkeypatch):
    class FakeQdrant:
        def collection_exists(self, collection_name):
            return True

        def scroll(self, **kwargs):
            owner, expiry = kwargs["scroll_filter"].must
            assert owner.match.value == "session-a"
            assert expiry.range.gt == 100
            return [
                SimpleNamespace(
                    id="chunk-1",
                    payload={
                        "document_id": "doc-id",
                        "source": "notes.txt",
                        "uploaded_at": "2026-01-01T00:00:00+00:00",
                        "expires_at": 200,
                        "size_bytes": 100,
                    },
                ),
                SimpleNamespace(
                    id="chunk-2",
                    payload={
                        "document_id": "doc-id",
                        "source": "notes.txt",
                        "uploaded_at": "2026-01-01T00:00:00+00:00",
                        "expires_at": 200,
                        "size_bytes": 100,
                    },
                ),
            ], None

    monkeypatch.setattr(document_service, "client", FakeQdrant())
    monkeypatch.setattr(document_service, "delete_expired_user_documents", lambda: None)
    monkeypatch.setattr(document_service, "ensure_private_document_indexes", lambda: None)
    monkeypatch.setattr(document_service.time, "time", lambda: 100)

    documents = document_service.list_user_documents("session-a")

    assert documents == [
        {
            "document_id": "doc-id",
            "filename": "notes.txt",
            "chunks": 2,
            "size_bytes": 100,
            "uploaded_at": "2026-01-01T00:00:00+00:00",
            "expires_at": datetime.fromtimestamp(200, timezone.utc).isoformat(),
        }
    ]


def test_upload_endpoint_requires_session_id(auth_headers):
    client = TestClient(main.app)

    response = client.post(
        "/documents",
        files={"file": ("notes.txt", b"private notes", "text/plain")},
        headers=auth_headers,
    )

    assert response.status_code == 400
    assert "X-User-Id" in response.json()["detail"]


def test_upload_endpoint_rejects_unsupported_file_type(auth_headers):
    client = TestClient(main.app)

    response = client.post(
        "/documents",
        files={"file": ("program.exe", b"not a supported document", "application/octet-stream")},
        headers={**auth_headers, "X-User-Id": "session-a"},
    )

    assert response.status_code == 415


def test_upload_endpoint_enforces_size_limit(monkeypatch, auth_headers):
    monkeypatch.setattr(main, "MAX_DOCUMENT_UPLOAD_BYTES", 3)
    client = TestClient(main.app)

    response = client.post(
        "/documents",
        files={"file": ("notes.txt", b"four", "text/plain")},
        headers={**auth_headers, "X-User-Id": "session-a"},
    )

    assert response.status_code == 413


def test_upload_endpoint_uses_session_and_sanitizes_filename(monkeypatch, auth_headers):
    received = {}

    def fake_ingest(file_path, filename, owner_id, size_bytes):
        received.update(
            filename=filename,
            owner_id=owner_id,
            size_bytes=size_bytes,
            content=Path(file_path).read_bytes(),
        )
        return {
            "document_id": "doc-id",
            "filename": filename,
            "chunks": 1,
            "size_bytes": size_bytes,
        }

    monkeypatch.setattr(main, "ingest_user_document", fake_ingest)
    client = TestClient(main.app)

    response = client.post(
        "/documents",
        files={"file": ("../notes.txt", b"private notes", "text/plain")},
        headers={**auth_headers, "X-User-Id": "session-a"},
    )

    assert response.status_code == 200
    assert received == {
        "filename": "notes.txt",
        "owner_id": "session-a",
        "size_bytes": len(b"private notes"),
        "content": b"private notes",
    }


def test_upload_endpoint_logs_unexpected_processing_errors(monkeypatch, auth_headers, caplog):
    def fail_ingest(**kwargs):
        raise RuntimeError("Qdrant filter requires an index")

    monkeypatch.setattr(main, "ingest_user_document", fail_ingest)
    client = TestClient(main.app)

    response = client.post(
        "/documents",
        files={"file": ("notes.txt", b"private notes", "text/plain")},
        headers={**auth_headers, "X-User-Id": "session-a"},
    )

    assert response.status_code == 500
    assert "Document upload processing failed." in caplog.text
    assert "Qdrant filter requires an index" in caplog.text


def test_delete_endpoint_uses_requesting_session(monkeypatch, auth_headers):
    received = {}

    def fake_delete(owner_id, document_id):
        received.update(owner_id=owner_id, document_id=document_id)
        return False

    monkeypatch.setattr(main, "delete_user_document", fake_delete)
    client = TestClient(main.app)

    response = client.delete(
        "/documents/00000000-0000-0000-0000-000000000001",
        headers={**auth_headers, "X-User-Id": "session-b"},
    )

    assert response.status_code == 404
    assert received == {
        "owner_id": "session-b",
        "document_id": "00000000-0000-0000-0000-000000000001",
    }
