import httpx

from app.chunking import TextChunk
from app.vector_store import InMemoryVectorStore, QdrantStore


def test_qdrant_rest_store_ingests_searches_lists_and_deletes():
    points = []
    collection = {"exists": False, "size": None}

    def respond(request):
        path = request.url.path
        if path == "/collections":
            return httpx.Response(200, json={"result": {"collections": []}})
        if path == "/collections/knowledge" and request.method == "GET":
            if not collection["exists"]:
                return httpx.Response(404, json={"status": {"error": "Not found"}})
            return httpx.Response(
                200,
                json={"result": {"config": {"params": {"vectors": {"size": collection["size"]}}}}},
            )
        if path == "/collections/knowledge/index" and request.method == "PUT":
            return httpx.Response(200, json={"result": True})
        if path == "/collections/knowledge" and request.method == "PUT":
            collection["exists"] = True
            collection["size"] = request.read()
            import json

            collection["size"] = json.loads(collection["size"])["vectors"]["size"]
            return httpx.Response(200, json={"result": True})
        if path == "/collections/knowledge/points" and request.method == "PUT":
            import json

            points.extend(json.loads(request.read())["points"])
            return httpx.Response(200, json={"result": {"status": "completed"}})
        if path.endswith("/points/query"):
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points": [{"payload": point["payload"], "score": 0.9} for point in points]
                    }
                },
            )
        if path.endswith("/points/scroll"):
            import json

            query = json.loads(request.read())
            found = points
            if "filter" in query:
                condition = query["filter"]["must"][0]
                match = condition["match"]
                values = match.get("any") or [match.get("value")]
                found = [
                    point for point in points if point["payload"].get(condition["key"]) in values
                ]
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points": [
                            {"id": point["id"], "payload": point["payload"]}
                            for point in found[: query["limit"]]
                        ],
                        "next_page_offset": None,
                    }
                },
            )
        if path.endswith("/points/delete"):
            import json

            body = json.loads(request.read())
            if "points" in body:
                points[:] = [point for point in points if point["id"] not in body["points"]]
            else:
                target = body["filter"]["must"][0]["match"]["any"][0]
                points[:] = [point for point in points if point["payload"]["document_id"] != target]
            return httpx.Response(200, json={"result": {"status": "completed"}})
        raise AssertionError(f"Unexpected Qdrant REST request: {request.method} {path}")

    client = httpx.Client(
        base_url="http://qdrant",
        transport=httpx.MockTransport(respond),
    )
    store = QdrantStore("http://qdrant", "knowledge", client=client)

    store.upsert_chunks(
        "doc-1",
        "guide.txt",
        "text/plain",
        [TextChunk("retention policy")],
        [[1.0, 0.0]],
        content_hash="abc123",
    )
    assert store.search([1.0, 0.0], 5) == [
        (
            {
                "document_id": "doc-1",
                "filename": "guide.txt",
                "content_type": "text/plain",
                "chunk_index": 0,
                "text": "retention policy",
                "section": None,
                "page_number": None,
                "char_start": 0,
                "char_end": 0,
                "content_hash": "abc123",
                "ingested_at": None,
                "updated_at": None,
                "embedding_model": None,
            },
            0.9,
        )
    ]
    assert store.list_documents() == [
        {
            "id": "doc-1",
            "filename": "guide.txt",
            "content_type": "text/plain",
            "chunks": 1,
            "content_hash": "abc123",
            "ingested_at": None,
            "updated_at": None,
            "embedding_model": None,
            "duplicate": False,
        }
    ]
    assert store.find_document_by_hash("abc123")["id"] == "doc-1"
    assert store.get_document_chunks("doc-1") == {
        "document_id": "doc-1",
        "filename": "guide.txt",
        "total": 1,
        "limit": 50,
        "offset": 0,
        "chunks": [
            {
                "chunk_index": 0,
                "text": "retention policy",
                "section": None,
                "page_number": None,
                "char_start": 0,
                "char_end": 0,
            }
        ],
    }
    assert store.get_document_chunks("missing") is None
    assert store.get_document("doc-1")["filename"] == "guide.txt"
    assert store.get_document("missing") is None
    assert store.replace_document(
        "doc-1",
        "guide-v2.txt",
        "text/plain",
        [TextChunk("updated retention policy"), TextChunk("second chunk")],
        [[1.0, 0.0], [0.0, 1.0]],
        content_hash="def456",
        ingested_at="2026-12-29T00:00:00+00:00",
        updated_at="2026-12-29T01:00:00+00:00",
    )
    replaced = store.get_document("doc-1")
    assert replaced["filename"] == "guide-v2.txt"
    assert replaced["chunks"] == 2
    assert replaced["content_hash"] == "def456"
    assert replaced["updated_at"] == "2026-12-29T01:00:00+00:00"
    assert store.find_document_by_hash("abc123") is None
    assert not store.replace_document(
        "missing", "x.txt", "text/plain", [TextChunk("nope")], [[1.0, 0.0]]
    )
    assert store.delete_document("doc-1")
    assert not store.delete_document("doc-1")
    store.close()


def test_in_memory_document_chunks_are_ordered_paginated_and_scoped():
    store = InMemoryVectorStore()
    store.upsert_chunks(
        "doc-1",
        "guide.txt",
        "text/plain",
        [
            TextChunk("first", section="Intro", char_start=0, char_end=5),
            TextChunk("second", section="Intro", char_start=6, char_end=12),
            TextChunk("third", section="Body", page_number=2, char_start=13, char_end=18),
        ],
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    )
    store.upsert_chunks("doc-2", "other.txt", "text/plain", [TextChunk("unrelated")], [[0.5, 0.5]])

    page = store.get_document_chunks("doc-1", limit=2, offset=1)
    assert page["total"] == 3
    assert page["filename"] == "guide.txt"
    assert [(chunk["chunk_index"], chunk["text"]) for chunk in page["chunks"]] == [
        (1, "second"),
        (2, "third"),
    ]
    assert page["chunks"][1]["page_number"] == 2
    assert store.get_document_chunks("doc-1", offset=99)["chunks"] == []
    assert store.get_document_chunks("missing") is None


def test_in_memory_replace_document_swaps_chunks_under_same_id():
    store = InMemoryVectorStore()
    store.upsert_chunks(
        "doc-1",
        "guide.txt",
        "text/plain",
        [TextChunk("old text")],
        [[1.0, 0.0]],
        content_hash="old",
        ingested_at="2026-12-29T00:00:00+00:00",
        updated_at="2026-12-29T00:00:00+00:00",
    )
    store.upsert_chunks("doc-2", "other.txt", "text/plain", [TextChunk("keep me")], [[0.5, 0.5]])

    assert store.replace_document(
        "doc-1",
        "guide.txt",
        "text/plain",
        [TextChunk("new text"), TextChunk("more new text")],
        [[0.0, 1.0], [1.0, 1.0]],
        content_hash="new",
        ingested_at="2026-12-29T00:00:00+00:00",
        updated_at="2026-12-29T02:00:00+00:00",
    )
    document = store.get_document("doc-1")
    assert document["chunks"] == 2
    assert document["content_hash"] == "new"
    assert document["updated_at"] == "2026-12-29T02:00:00+00:00"
    texts = [chunk["text"] for chunk in store.get_document_chunks("doc-1")["chunks"]]
    assert texts == ["new text", "more new text"]
    assert store.get_document("doc-2")["chunks"] == 1
    assert not store.replace_document(
        "missing", "x.txt", "text/plain", [TextChunk("nope")], [[1.0, 0.0]]
    )
