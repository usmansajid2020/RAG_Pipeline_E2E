import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


class FakeClient:
    async def close(self):
        pass


class FakeProvider:
    def __init__(self):
        self.client = FakeClient()
        self.last_passages = []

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
        self.last_passages = passages
        return "The policy retains employee records for seven years [1]."


class MemoryStore:
    def __init__(self):
        self.client = FakeVectorClient()
        self.points = []
        self.unavailable = False

    def check_connection(self):
        if self.unavailable:
            raise httpx.ConnectError("unavailable")

    def upsert_chunks(self, document_id, filename, content_type, chunks, embeddings):
        self.points.extend(
            (
                {
                    "document_id": document_id,
                    "filename": filename,
                    "content_type": content_type,
                    "chunk_index": index,
                    "text": text,
                },
                embedding,
            )
            for index, (text, embedding) in enumerate(zip(chunks, embeddings, strict=True))
        )

    def search(self, embedding, limit):
        ranked = sorted(
            (
                (payload, sum(a * b for a, b in zip(vector, embedding, strict=True)))
                for payload, vector in self.points
            ),
            key=lambda result: result[1],
            reverse=True,
        )
        return ranked[:limit]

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
                },
            )
            summary["chunks"] += 1
        return list(documents.values())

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
        assert client.get("/api/health/live").json() == {"status": "ok"}
        assert client.get("/api/health/ready").json() == {
            "status": "ready",
            "vector_store": "connected",
        }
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
