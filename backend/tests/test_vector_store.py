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
                            {"payload": point["payload"]} for point in found[: query["limit"]]
                        ],
                        "next_page_offset": None,
                    }
                },
            )
        if path.endswith("/points/delete"):
            import json

            target = json.loads(request.read())["filter"]["must"][0]["match"]["any"][0]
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
