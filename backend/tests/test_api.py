import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


class FakeClient:
    async def close(self):
        pass


class FakeProvider:
    chat_model = "fake-chat"
    embedding_model = "fake-embed"

    def __init__(self):
        self.client = FakeClient()
        self.last_passages = []
        self.answer_calls = 0

    async def healthcheck(self):
        return True

    async def close(self):
        pass

    async def embed(self, texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append(
                [
                    float("retention" in lowered),
                    float("security" in lowered),
                    float("employee" in lowered),
                ]
            )
        return vectors

    async def answer(self, question, passages):
        self.answer_calls += 1
        self.last_passages = passages
        return "The policy retains employee records for seven years [1]."


class MemoryStore:
    def __init__(self):
        self.client = FakeVectorClient()
        self.points = []
        self.unavailable = False

    def close(self):
        pass

    def check_connection(self):
        if self.unavailable:
            raise httpx.ConnectError("unavailable")

    def upsert_chunks(self, document_id, filename, content_type, chunks, embeddings, **metadata):
        self.points.extend(
            (
                {
                    "document_id": document_id,
                    "filename": filename,
                    "content_type": content_type,
                    "chunk_index": index,
                    "text": chunk.text,
                    "section": chunk.section,
                    "page_number": chunk.page_number,
                    "char_start": chunk.char_start,
                    "char_end": chunk.char_end,
                    "content_hash": metadata.get("content_hash"),
                    "ingested_at": metadata.get("ingested_at"),
                    "updated_at": metadata.get("updated_at"),
                    "embedding_model": metadata.get("embedding_model"),
                },
                embedding,
            )
            for index, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True))
        )

    def search(self, embedding, limit, document_ids=None, filenames=None):
        ranked = sorted(
            (
                (payload, sum(a * b for a, b in zip(vector, embedding, strict=True)))
                for payload, vector in self.points
                if (not document_ids or payload["document_id"] in document_ids)
                and (not filenames or payload["filename"] in filenames)
            ),
            key=lambda result: result[1],
            reverse=True,
        )
        return ranked[:limit]

    def find_document_by_hash(self, content_hash):
        for document in self.list_documents():
            if document.get("content_hash") == content_hash:
                return document
        return None

    def list_documents(self):
        documents = {}
        for payload, _ in self.points:
            summary = documents.setdefault(
                payload["document_id"],
                {
                    "id": payload["document_id"],
                    "filename": payload["filename"],
                    "content_type": payload["content_type"],
                    "chunks": 0,
                    "content_hash": payload.get("content_hash"),
                    "ingested_at": payload.get("ingested_at"),
                    "updated_at": payload.get("updated_at"),
                    "embedding_model": payload.get("embedding_model"),
                    "duplicate": False,
                },
            )
            summary["chunks"] += 1
        return list(documents.values())

    def get_document_chunks(self, document_id, *, limit=50, offset=0):
        payloads = sorted(
            (payload for payload, _ in self.points if payload["document_id"] == document_id),
            key=lambda payload: payload["chunk_index"],
        )
        if not payloads:
            return None
        return {
            "document_id": document_id,
            "filename": payloads[0]["filename"],
            "total": len(payloads),
            "limit": limit,
            "offset": offset,
            "chunks": [
                {
                    "chunk_index": payload["chunk_index"],
                    "text": payload["text"],
                    "section": payload["section"],
                    "page_number": payload["page_number"],
                    "char_start": payload["char_start"],
                    "char_end": payload["char_end"],
                }
                for payload in payloads[offset : offset + limit]
            ],
        }

    def get_document(self, document_id):
        for document in self.list_documents():
            if document["id"] == document_id:
                return document
        return None

    def replace_document(self, document_id, filename, content_type, chunks, embeddings, **metadata):
        if self.get_document(document_id) is None:
            return False
        self.delete_document(document_id)
        self.upsert_chunks(document_id, filename, content_type, chunks, embeddings, **metadata)
        return True

    def delete_document(self, document_id):
        original_count = len(self.points)
        self.points = [
            (payload, vector)
            for payload, vector in self.points
            if payload["document_id"] != document_id
        ]
        return len(self.points) < original_count


class FakeVectorClient:
    def close(self):
        pass


def build_client():
    settings = Settings(
        qdrant_url="http://localhost:6333",
        qdrant_collection="test-knowledge",
        chunk_size=200,
        chunk_overlap=20,
    )
    store = MemoryStore()
    provider = FakeProvider()
    return TestClient(create_app(settings, provider, store)), provider


def test_upload_ask_and_delete_document():
    client, provider = build_client()

    with client:
        assert client.get("/api/health/live").json()["status"] == "ok"
        ready = client.get("/api/health/ready")
        assert ready.json()["status"] == "ready"
        assert ready.json()["components"]["vector_store"] == "connected"
        assert ready.headers["x-request-id"]
        client.app.state.rag.store.unavailable = True
        assert client.get("/api/health/ready").status_code == 503
        client.app.state.rag.store.unavailable = False
        uploaded = client.post(
            "/api/documents",
            files={
                "file": (
                    "policy.txt",
                    "The employee record retention period is seven years.",
                    "text/plain",
                )
            },
        )
        assert uploaded.status_code == 200
        document = uploaded.json()
        assert document["chunks"] == 1

        answer = client.post(
            "/api/ask", json={"question": "How long is employee record retention?"}
        )
        assert answer.status_code == 200
        result = answer.json()
        assert "[1]" in result["answer"]
        assert result["sources"][0]["filename"] == "policy.txt"
        assert provider.last_passages[0][1].startswith("The employee record")

        deleted = client.delete(f"/api/documents/{document['id']}")
        assert deleted.status_code == 204
        assert client.get("/api/documents").json() == []


def test_upload_rejects_unsupported_file_types():
    client, _ = build_client()

    with client:
        response = client.post(
            "/api/documents",
            files={"file": ("payload.exe", b"not a document", "application/octet-stream")},
        )

    assert response.status_code == 415


def test_ask_rejects_blank_question():
    client, _ = build_client()

    with client:
        response = client.post("/api/ask", json={"question": "   "})

    assert response.status_code == 422


def test_search_returns_ranked_passages_without_chat_call():
    client, provider = build_client()

    with client:
        client.post(
            "/api/documents",
            files={
                "file": (
                    "policy.txt",
                    "The employee record retention period is seven years.",
                    "text/plain",
                )
            },
        )
        client.post(
            "/api/documents",
            files={
                "file": (
                    "security.txt",
                    "Security incidents must be reported to the security team.",
                    "text/plain",
                )
            },
        )

        response = client.post(
            "/api/search", json={"query": "employee record retention", "top_k": 1}
        )
        assert response.status_code == 200
        result = response.json()
        assert result["query"] == "employee record retention"
        assert len(result["sources"]) == 1
        assert result["sources"][0]["filename"] == "policy.txt"
        assert result["sources"][0]["score"] > 0
        assert result["meets_threshold"] is True
        assert result["retrieval"]["returned"] == 1
        assert result["retrieval"]["abstained"] is False
        assert provider.answer_calls == 0

        filtered = client.post(
            "/api/search",
            json={"query": "security", "filenames": ["policy.txt"]},
        )
        assert filtered.status_code == 200
        assert all(source["filename"] == "policy.txt" for source in filtered.json()["sources"])


def test_search_reports_below_threshold_and_empty_index():
    client, provider = build_client()

    with client:
        empty = client.post("/api/search", json={"query": "anything"})
        assert empty.status_code == 200
        assert empty.json()["sources"] == []
        assert empty.json()["meets_threshold"] is False
        assert empty.json()["retrieval"]["top_score"] is None

        client.post(
            "/api/documents",
            files={
                "file": (
                    "policy.txt",
                    "The employee record retention period is seven years.",
                    "text/plain",
                )
            },
        )
        strict = client.post(
            "/api/search",
            json={"query": "security incident reporting"},
        )
        assert strict.status_code == 200
        # Near misses stay visible for retrieval tuning, flagged as below
        # the threshold instead of being hidden like /api/ask abstention.
        assert strict.json()["sources"]
        assert strict.json()["meets_threshold"] is False
        assert strict.json()["retrieval"]["abstained"] is True
        assert provider.answer_calls == 0


def test_search_rejects_blank_query():
    client, _ = build_client()

    with client:
        response = client.post("/api/search", json={"query": "   "})

    assert response.status_code == 422


def test_document_chunks_paginate_in_order_with_provenance():
    client, _ = build_client()
    paragraphs = "\n\n".join(
        f"Paragraph {index} explains retention rule number {index} in some detail."
        for index in range(12)
    )
    with client:
        uploaded = client.post(
            "/api/documents",
            files={"file": ("handbook.md", f"# Retention\n\n{paragraphs}", "text/markdown")},
        )
        assert uploaded.status_code == 200
        document = uploaded.json()
        assert document["chunks"] > 2

        first = client.get(f"/api/documents/{document['id']}/chunks", params={"limit": 2})
        assert first.status_code == 200
        page = first.json()
        assert page["document_id"] == document["id"]
        assert page["filename"] == "handbook.md"
        assert page["total"] == document["chunks"]
        assert page["limit"] == 2
        assert page["offset"] == 0
        assert [chunk["chunk_index"] for chunk in page["chunks"]] == [0, 1]
        assert page["chunks"][0]["char_start"] == 0
        assert page["chunks"][0]["char_end"] > page["chunks"][0]["char_start"]
        assert page["chunks"][0]["text"]

        rest = client.get(
            f"/api/documents/{document['id']}/chunks",
            params={"limit": 200, "offset": 2},
        ).json()
        assert [chunk["chunk_index"] for chunk in rest["chunks"]] == list(
            range(2, document["chunks"])
        )

        beyond = client.get(
            f"/api/documents/{document['id']}/chunks", params={"offset": 10_000}
        ).json()
        assert beyond["chunks"] == []
        assert beyond["total"] == document["chunks"]


def test_document_chunks_unknown_document_and_bad_pagination():
    client, _ = build_client()
    with client:
        missing = client.get("/api/documents/no-such-id/chunks")
        assert missing.status_code == 404
        assert missing.json()["detail"] == "Document not found."
        for params in ({"limit": 0}, {"limit": 201}, {"offset": -1}):
            response = client.get("/api/documents/any-id/chunks", params=params)
            assert response.status_code == 422


def test_stats_empty_corpus():
    client, _ = build_client()
    with client:
        response = client.get("/api/stats")
        assert response.status_code == 200
        stats = response.json()
        assert stats["documents"] == 0
        assert stats["total_chunks"] == 0
        assert stats["average_chunks_per_document"] == 0.0
        assert stats["min_chunks_per_document"] is None
        assert stats["max_chunks_per_document"] is None
        assert stats["documents_by_content_type"] == {}
        assert stats["embedding_models"] == []
        assert stats["oldest_ingested_at"] is None


def test_stats_after_upload_and_delete():
    client, _ = build_client()
    with client:
        uploaded = client.post(
            "/api/documents",
            files={"file": ("policy.txt", "Retention is seven years.", "text/plain")},
        )
        assert uploaded.status_code == 200
        stats = client.get("/api/stats").json()
        assert stats["documents"] == 1
        assert stats["total_chunks"] == uploaded.json()["chunks"]
        assert stats["documents_by_content_type"] == {"text/plain": 1}
        assert stats["chunks_by_content_type"] == {"text/plain": stats["total_chunks"]}
        assert stats["min_chunks_per_document"] == stats["max_chunks_per_document"]
        client.delete(f"/api/documents/{uploaded.json()['id']}")
        assert client.get("/api/stats").json()["documents"] == 0


def test_get_and_replace_document_keeps_id_and_reindexes():
    client, _ = build_client()
    with client:
        uploaded = client.post(
            "/api/documents",
            files={
                "file": (
                    "policy.txt",
                    "The employee record retention period is seven years.",
                    "text/plain",
                )
            },
        ).json()

        fetched = client.get(f"/api/documents/{uploaded['id']}")
        assert fetched.status_code == 200
        assert fetched.json()["filename"] == "policy.txt"
        assert fetched.json()["ingested_at"] == uploaded["ingested_at"]
        assert client.get("/api/documents/no-such-id").status_code == 404

        replaced = client.put(
            f"/api/documents/{uploaded['id']}",
            files={
                "file": (
                    "policy-v2.txt",
                    "Security incidents must be reported within one day.",
                    "text/plain",
                )
            },
        )
        assert replaced.status_code == 200
        body = replaced.json()
        assert body["id"] == uploaded["id"]
        assert body["filename"] == "policy-v2.txt"
        assert body["content_hash"] != uploaded["content_hash"]
        assert body["ingested_at"] == uploaded["ingested_at"]
        assert body["updated_at"] >= uploaded["updated_at"]
        assert body["duplicate"] is False

        # Old content is gone from the index; new content is searchable.
        chunks = client.get(f"/api/documents/{uploaded['id']}/chunks").json()
        assert "Security incidents" in chunks["chunks"][0]["text"]
        search = client.post("/api/search", json={"query": "security incidents reported"})
        assert search.json()["sources"][0]["document_id"] == uploaded["id"]
        assert len(client.get("/api/documents").json()) == 1


def test_replace_document_noop_conflict_and_unknown_id():
    client, _ = build_client()
    with client:
        first = client.post(
            "/api/documents",
            files={"file": ("a.txt", "Retention is seven years.", "text/plain")},
        ).json()
        second = client.post(
            "/api/documents",
            files={"file": ("b.txt", "Security reporting is mandatory.", "text/plain")},
        ).json()

        same = client.put(
            f"/api/documents/{first['id']}",
            files={"file": ("a.txt", "Retention is seven years.", "text/plain")},
        )
        assert same.status_code == 200
        assert same.json()["duplicate"] is True
        assert same.json()["updated_at"] == first["updated_at"]

        clash = client.put(
            f"/api/documents/{first['id']}",
            files={"file": ("copy.txt", "Security reporting is mandatory.", "text/plain")},
        )
        assert clash.status_code == 409
        assert "b.txt" in clash.json()["detail"]
        # The failed replace left the original document untouched.
        assert client.get(f"/api/documents/{first['id']}").json()["filename"] == "a.txt"
        assert client.get(f"/api/documents/{second['id']}").status_code == 200

        missing = client.put(
            "/api/documents/no-such-id",
            files={"file": ("x.txt", "Anything at all.", "text/plain")},
        )
        assert missing.status_code == 404
